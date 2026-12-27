# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight, zero-TensorFlow TFRecord and tf.train.Example codec."""

from __future__ import annotations

import dataclasses
import functools
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
  from waymax.dataloader import _proto_wire_c  # type: ignore[attr-defined]
except ImportError:
  _proto_wire_c = None

HAS_C_ACCELERATOR: bool = _proto_wire_c is not None

SLOT_FLAG_NONE: int = 0
SLOT_FLAG_WRAP_YAW: int = 1
SLOT_FLAG_DEINTERLEAVE_3: int = 2
SLOT_FLAG_TRANSPOSE_2D: int = 4

_DTYPE_TO_C_CODE: dict[np.dtype, int] = {
    np.dtype(np.float32): 0,
    np.dtype(np.int64): 1,
    np.dtype(np.int32): 2,
    np.dtype(np.bool_): 3,
    np.dtype(np.float64): 4,
}


@dataclasses.dataclass(frozen=True)
class FixedLenFeature:
  """Drop-in replacement for ``tf.io.FixedLenFeature``."""

  shape: tuple[int, ...] | list[int]
  dtype: np.dtype | type
  default_value: Any = None

  def __post_init__(self) -> None:
    object.__setattr__(self, 'shape', tuple(self.shape))
    object.__setattr__(self, 'dtype', np.dtype(self.dtype))


@dataclasses.dataclass(frozen=True)
class ArraySpec:
  """Lightweight tensor/array spec matching ``tf.TensorSpec``."""

  shape: tuple[int, ...]
  dtype: np.dtype


def _masked_crc32c(data: bytes) -> int:
  """Computes TFRecord masked CRC32C checksum."""
  try:
    import google_crc32c  # type: ignore[import-untyped]
    crc = google_crc32c.value(data)
  except ImportError:
    # Pure-Python fallback Castagnoli CRC32C (only used when writing records
    # if google-crc32c is absent).
    crc = _crc32c_pure(data)
  return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


_CRC32C_TABLE: list[int] | None = None


def _crc32c_pure(data: bytes) -> int:
  global _CRC32C_TABLE
  if _CRC32C_TABLE is None:
    table = []
    poly = 0x82F63B78
    for i in range(256):
      c = i
      for _ in range(8):
        c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
      table.append(c)
    _CRC32C_TABLE = table
  crc = 0xFFFFFFFF
  table = _CRC32C_TABLE
  for b in data:
    crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
  return crc ^ 0xFFFFFFFF


def _decode_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
  b = buf[pos]
  if b < 0x80:
    return b, pos + 1
  result = b & 0x7F
  shift = 7
  pos += 1
  while True:
    b = buf[pos]
    pos += 1
    result |= (b & 0x7F) << shift
    if b < 0x80:
      return result, pos
    shift += 7


def _encode_varint(val: int) -> bytes:
  if val < 0:
    val &= (1 << 64) - 1
  out = bytearray()
  while True:
    b = val & 0x7F
    val >>= 7
    if val:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


_NEG1_VARINT = b'\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01'
_NEG1_10_MV = memoryview(_NEG1_VARINT * 10)
_NEG1_100_MV = memoryview(_NEG1_VARINT * 100)
_NEG1_1000_MV = memoryview(_NEG1_VARINT * 1000)


def _decode_packed_int64(
    buf: bytes | memoryview, start: int, end: int
) -> np.ndarray:
  """Vectorized NumPy decoder for protobuf packed repeated int64 varints."""
  count = end - start
  if count == 0:
    return np.empty(0, dtype=np.int64)

  # Tiny payload fast path: avoid NumPy dispatch overhead on 1-80 elem fields.
  if count <= 128:
    bdata = buf[start:end] if isinstance(buf, bytes) else buf[start:end].tobytes()
    vals: list[int] = []
    pos = 0
    while pos < count:
      b = bdata[pos]
      pos += 1
      if b < 0x80:
        vals.append(b)
      else:
        res = b & 0x7F
        shift = 7
        while True:
          b = bdata[pos]
          pos += 1
          res |= (b & 0x7F) << shift
          if b < 0x80:
            break
          shift += 7
        vals.append(res - (1 << 64) if res >= (1 << 63) else res)
    return np.asarray(vals, dtype=np.int64)

  mv = buf if isinstance(buf, memoryview) else memoryview(buf)

  # Strip contiguous trailing -1 padding (10-byte 0xff*9 + 0x01) via zero-copy
  # memoryview comparisons; WOMD arrays commonly end with thousands of -1s.
  n_tail = 0
  if (
      count >= 10
      and mv[end - 1] == 0x01
      and mv[end - 2] == 0xFF
      and mv[end - 10] == 0xFF
  ):
    cur = end
    while cur - start >= 10000 and mv[cur - 10000 : cur] == _NEG1_1000_MV:
      cur -= 10000
      n_tail += 1000
    while cur - start >= 1000 and mv[cur - 1000 : cur] == _NEG1_100_MV:
      cur -= 1000
      n_tail += 100
    while cur - start >= 100 and mv[cur - 100 : cur] == _NEG1_10_MV:
      cur -= 100
      n_tail += 10
    while cur - start >= 10 and mv[cur - 10 : cur] == _NEG1_VARINT:
      cur -= 10
      n_tail += 1
    end = cur
    count = end - start
    if count == 0:
      return np.full(n_tail, -1, dtype=np.int64)

  arr = np.frombuffer(mv, dtype=np.uint8, count=count, offset=start)
  # Fast path 1: all single-byte non-negative varints (valid, type, state, etc.)
  if arr.max() < 0x80:
    if n_tail == 0:
      return arr.astype(np.int64)
    out = np.empty(count + n_tail, dtype=np.int64)
    out[:count] = arr
    out[count:] = -1
    return out

  # Vectorized boundary detection: last byte of every varint has MSB == 0.
  end_idx = np.flatnonzero(arr < 0x80)
  n = end_idx.shape[0]
  start_idx = np.empty(n, dtype=np.intp)
  start_idx[0] = 0
  start_idx[1:] = end_idx[:-1] + 1
  lengths = end_idx - start_idx + 1
  max_len = int(lengths.max())

  full_i64 = np.empty(n + n_tail, dtype=np.int64)
  if n_tail:
    full_i64[n:] = -1
  view_u64 = full_i64[:n].view(np.uint64)
  view_u64[:] = arr[start_idx] & 0x7F

  # Fast path 2: max 2-byte varints (common for lane/roadgraph IDs 0..16383).
  if max_len == 2:
    m = lengths == 2
    ms = start_idx[m]
    view_u64[m] |= arr[ms + 1].astype(np.uint64) << np.uint64(7)
    return full_i64

  # Fast path 3: interior -1 (10-byte 0xff*9 + 0x01) padding in WOMD arrays.
  if max_len == 10:
    is_10 = lengths == 10
    idx10 = start_idx[is_10]
    if idx10.size > 0:
      b_and = arr[idx10].copy()
      for b_off in range(1, 9):
        b_and &= arr[idx10 + b_off]
      if (
          b_and.min() == 0xFF
          and arr[idx10 + 9].min() == 0x01
          and arr[idx10 + 9].max() == 0x01
      ):
        view_u64[is_10] = np.uint64(0xFFFFFFFFFFFFFFFF)
        rem_pos = np.flatnonzero((lengths > 1) & (~is_10))
        if rem_pos.size > 0:
          rem_start = start_idx[rem_pos]
          rem_len = lengths[rem_pos]
          rem_max = int(rem_len.max())
          rem_out = view_u64[rem_pos]
          for k in range(1, rem_max):
            m = rem_len > k
            rem_out[m] |= (arr[rem_start[m] + k] & 0x7F).astype(
                np.uint64
            ) << np.uint64(7 * k)
          view_u64[rem_pos] = rem_out
        return full_i64

  # General multi-byte varint decode over only elements with length > 1.
  multi_pos = np.flatnonzero(lengths > 1)
  if multi_pos.size > 0:
    m_start = start_idx[multi_pos]
    m_len = lengths[multi_pos]
    m_out = view_u64[multi_pos]
    for k in range(1, max_len):
      m = m_len > k
      m_out[m] |= (arr[m_start[m] + k] & 0x7F).astype(np.uint64) << np.uint64(
          7 * k
      )
    view_u64[multi_pos] = m_out
  return full_i64


def _skip_field(buf: bytes | memoryview, pos: int, wire_type: int) -> int:
  if wire_type == 0:  # varint
    _, pos = _decode_varint(buf, pos)
    return pos
  if wire_type == 1:  # 64-bit
    return pos + 8
  if wire_type == 2:  # length-delimited
    length, pos = _decode_varint(buf, pos)
    return pos + length
  if wire_type == 5:  # 32-bit
    return pos + 4
  raise ValueError(f'Unsupported protobuf wire type: {wire_type}')


@dataclasses.dataclass(frozen=True)
class _CSingleSchema:
  """Precompiled C99 schema for flat single-record ``parse_example``."""

  capsule: Any
  keys: tuple[str, ...]
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[np.dtype, ...]
  defaults: tuple[Any, ...]


class _CompiledFeatureLookup(dict[bytes, tuple[str, FixedLenFeature]]):
  """Dict mapping UTF-8 key bytes to ``(name, spec)`` with optional C schema."""

  __slots__ = ('_c_schema',)

  def __init__(
      self,
      mapping: Mapping[bytes, tuple[str, FixedLenFeature]],
      c_schema: _CSingleSchema | None,
  ) -> None:
    super().__init__(mapping)
    self._c_schema = c_schema


def _build_c_single_schema(
    features: Mapping[str, FixedLenFeature],
) -> _CSingleSchema | None:
  if _proto_wire_c is None or not features:
    return None
  slot_specs: list[tuple[Any, ...]] = []
  keys: list[str] = []
  shapes: list[tuple[int, ...]] = []
  dtypes: list[np.dtype] = []
  defaults: list[Any] = []
  for out_idx, (k, spec) in enumerate(features.items()):
    dt = np.dtype(spec.dtype)
    code = _DTYPE_TO_C_CODE.get(dt)
    if code is None:
      return None
    n_elems = math.prod(spec.shape) if spec.shape else 1
    src_rows = 1 if n_elems > 0 else 0
    slot_specs.append((
        k.encode('utf-8'),
        out_idx,
        code,
        src_rows,
        src_rows,
        n_elems,
        n_elems,
        0,
        0,
    ))
    keys.append(k)
    shapes.append(tuple(spec.shape))
    dtypes.append(dt)
    defaults.append(spec.default_value)
  capsule = _proto_wire_c.compile_schema(tuple(slot_specs), len(keys))
  return _CSingleSchema(
      capsule=capsule,
      keys=tuple(keys),
      shapes=tuple(shapes),
      dtypes=tuple(dtypes),
      defaults=tuple(defaults),
  )


@functools.lru_cache(maxsize=64)
def _cached_c_single_schema(
    spec_key: tuple[tuple[str, tuple[int, ...], np.dtype, Any], ...],
) -> _CSingleSchema | None:
  features = {
      k: FixedLenFeature(shape=sh, dtype=dt, default_value=dv)
      for k, sh, dt, dv in spec_key
  }
  return _build_c_single_schema(features)


def compile_c_schema(
    slot_specs: Sequence[tuple[int | bytes, ...]],
    n_outputs: int,
) -> Any:
  """Compiles a low-level C99 schema capsule for ``parse_records_into``."""
  if _proto_wire_c is None:
    raise RuntimeError('C99 proto_wire accelerator is not available.')
  return _proto_wire_c.compile_schema(tuple(slot_specs), n_outputs)


def parse_records_into(
    schema_capsule: Any,
    records: Sequence[bytes | bytearray | memoryview],
    dsts: Sequence[np.ndarray],
    start_idx: int = 0,
    batch_size: int = 0,
) -> list[tuple[int, int]] | None:
  """Parses serialized ``tf.train.Example`` records directly into NumPy arrays."""
  if _proto_wire_c is None:
    raise RuntimeError('C99 proto_wire accelerator is not available.')
  return _proto_wire_c.parse_records_into(
      schema_capsule, records, dsts, start_idx, batch_size
  )


def compile_feature_lookup(
    features: Mapping[str, FixedLenFeature],
) -> dict[bytes, tuple[str, FixedLenFeature]]:
  """Pre-encodes feature keys to UTF-8 bytes for fast ``parse_example`` lookup."""
  raw_lookup = {k.encode('utf-8'): (k, spec) for k, spec in features.items()}
  return _CompiledFeatureLookup(raw_lookup, _build_c_single_schema(features))


def _parse_example_c(
    serialized: bytes | bytearray | memoryview,
    c_schema: _CSingleSchema,
) -> dict[str, np.ndarray]:
  dsts = [
      np.empty(sh, dtype=dt)
      for sh, dt in zip(c_schema.shapes, c_schema.dtypes, strict=True)
  ]
  missing = _proto_wire_c.parse_records_into(
      c_schema.capsule, (serialized,), dsts, 0, 0
  )
  if missing is not None:
    for _, slot_idx in missing:
      dv = c_schema.defaults[slot_idx]
      if dv is None:
        raise ValueError(
            f'Feature {c_schema.keys[slot_idx]!r} missing from serialized '
            'Example and has no default_value.'
        )
      dsts[slot_idx][...] = dv
  return dict(zip(c_schema.keys, dsts, strict=True))


def _parse_example_py(
    serialized: bytes | bytearray | memoryview,
    features: Mapping[str, FixedLenFeature],
    *,
    compiled_features: Mapping[bytes, tuple[str, FixedLenFeature]] | None = None,
) -> dict[str, np.ndarray]:
  """Pure-Python reference parser for serialized ``tf.train.Example``."""
  if isinstance(serialized, memoryview):
    mv = serialized
    raw: bytes | memoryview = serialized
    is_mv = True
  elif isinstance(serialized, bytes):
    raw = serialized
    mv = memoryview(serialized)
    is_mv = False
  else:
    raw = bytes(serialized)
    mv = memoryview(raw)
    is_mv = False

  lookup = (
      compiled_features
      if compiled_features is not None
      else compile_feature_lookup(features)
  )
  n_raw = len(raw)
  pos = 0
  out: dict[str, np.ndarray] = {}

  while pos < n_raw:
    tag, pos = _decode_varint(raw, pos)
    field_num = tag >> 3
    wire_type = tag & 7
    if field_num == 1 and wire_type == 2:
      f_len, pos = _decode_varint(raw, pos)
      f_end = pos + f_len
      while pos < f_end:
        etag, pos = _decode_varint(raw, pos)
        ewire = etag & 7
        if (etag >> 3) != 1 or ewire != 2:
          pos = _skip_field(raw, pos, ewire)
          continue
        elen, pos = _decode_varint(raw, pos)
        e_end = pos + elen
        key_bytes: bytes | None = None
        val_start = val_end = 0
        while pos < e_end:
          mtag, pos = _decode_varint(raw, pos)
          mfield = mtag >> 3
          mwire = mtag & 7
          if mwire != 2:
            pos = _skip_field(raw, pos, mwire)
            continue
          mlen, pos = _decode_varint(raw, pos)
          if mfield == 1:
            key_bytes = (
                raw[pos : pos + mlen].tobytes()
                if is_mv
                else raw[pos : pos + mlen]
            )
          elif mfield == 2:
            val_start = pos
            val_end = pos + mlen
          pos += mlen

        entry = lookup.get(key_bytes) if key_bytes is not None else None
        if entry is not None:
          key, spec = entry
          parsed_arr: np.ndarray | None = None
          vpos = val_start
          while vpos < val_end:
            vtag, vpos = _decode_varint(raw, vpos)
            vfield = vtag >> 3
            vwire = vtag & 7
            if vwire != 2:
              vpos = _skip_field(raw, vpos, vwire)
              continue
            vlen, vpos = _decode_varint(raw, vpos)
            vend = vpos + vlen
            if vfield == 2:  # FloatList
              lpos = vpos
              if lpos < vend:
                ltag, lpos = _decode_varint(raw, lpos)
                lfield = ltag >> 3
                lwire = ltag & 7
                if lfield == 1 and lwire == 2:  # packed float32 (zero-copy view when single chunk)
                  plen, lpos = _decode_varint(raw, lpos)
                  first = np.frombuffer(
                      mv, dtype='<f4', count=plen // 4, offset=lpos
                  )
                  lpos += plen
                  if lpos == vend:
                    parsed_arr = first
                  else:
                    chunks = [first]
                    while lpos < vend:
                      ctag, lpos = _decode_varint(raw, lpos)
                      cfield = ctag >> 3
                      cwire = ctag & 7
                      if cfield == 1 and cwire == 2:
                        cplen, lpos = _decode_varint(raw, lpos)
                        chunks.append(
                            np.frombuffer(
                                mv, dtype='<f4', count=cplen // 4, offset=lpos
                            )
                        )
                        lpos += cplen
                      elif cfield == 1 and cwire == 5:
                        chunks.append(
                            np.array(
                                [struct.unpack_from('<f', mv, lpos)[0]],
                                dtype=np.float32,
                            )
                        )
                        lpos += 4
                      else:
                        lpos = _skip_field(raw, lpos, cwire)
                    parsed_arr = np.concatenate(chunks)
                else:  # unpacked float32 or leading unknown field (may mix packed/unpacked)
                  chunks_u = []
                  lpos = vpos
                  while lpos < vend:
                    ctag, lpos = _decode_varint(raw, lpos)
                    cfield = ctag >> 3
                    cwire = ctag & 7
                    if cfield == 1 and cwire == 5:
                      chunks_u.append(
                          np.array(
                              [struct.unpack_from('<f', mv, lpos)[0]],
                              dtype=np.float32,
                          )
                      )
                      lpos += 4
                    elif cfield == 1 and cwire == 2:
                      cplen, lpos = _decode_varint(raw, lpos)
                      chunks_u.append(
                          np.frombuffer(
                              mv, dtype='<f4', count=cplen // 4, offset=lpos
                          )
                      )
                      lpos += cplen
                    else:
                      lpos = _skip_field(raw, lpos, cwire)
                  parsed_arr = (
                      np.concatenate(chunks_u)
                      if chunks_u
                      else np.empty(0, dtype=np.float32)
                  )
              else:
                parsed_arr = np.empty(0, dtype=np.float32)
            elif vfield == 3:  # Int64List
              lpos = vpos
              if lpos < vend:
                ltag, lpos = _decode_varint(raw, lpos)
                lfield = ltag >> 3
                lwire = ltag & 7
                if lfield == 1 and lwire == 2:  # packed varint int64
                  plen, lpos = _decode_varint(raw, lpos)
                  first_i = _decode_packed_int64(mv, lpos, lpos + plen)
                  lpos += plen
                  if lpos == vend:
                    parsed_arr = first_i
                  else:
                    chunks_i = [first_i]
                    while lpos < vend:
                      ctag, lpos = _decode_varint(raw, lpos)
                      cfield = ctag >> 3
                      cwire = ctag & 7
                      if cfield == 1 and cwire == 2:
                        cplen, lpos = _decode_varint(raw, lpos)
                        chunks_i.append(
                            _decode_packed_int64(mv, lpos, lpos + cplen)
                        )
                        lpos += cplen
                      elif cfield == 1 and cwire == 0:
                        v, lpos = _decode_varint(raw, lpos)
                        chunks_i.append(
                            np.array(
                                [v - (1 << 64) if v >= (1 << 63) else v],
                                dtype=np.int64,
                            )
                        )
                      else:
                        lpos = _skip_field(raw, lpos, cwire)
                    parsed_arr = np.concatenate(chunks_i)
                else:  # unpacked varint int64 or leading unknown field
                  chunks_i2 = []
                  lpos = vpos
                  while lpos < vend:
                    ctag, lpos = _decode_varint(raw, lpos)
                    cfield = ctag >> 3
                    cwire = ctag & 7
                    if cfield == 1 and cwire == 0:
                      v, lpos = _decode_varint(raw, lpos)
                      chunks_i2.append(
                          np.array(
                              [v - (1 << 64) if v >= (1 << 63) else v],
                              dtype=np.int64,
                          )
                      )
                    elif cfield == 1 and cwire == 2:
                      cplen, lpos = _decode_varint(raw, lpos)
                      chunks_i2.append(
                          _decode_packed_int64(mv, lpos, lpos + cplen)
                      )
                      lpos += cplen
                    else:
                      lpos = _skip_field(raw, lpos, cwire)
                  parsed_arr = (
                      np.concatenate(chunks_i2)
                      if chunks_i2
                      else np.empty(0, dtype=np.int64)
                  )
              else:
                parsed_arr = np.empty(0, dtype=np.int64)
            elif vfield == 1:  # BytesList
              vals_b = []
              lpos = vpos
              while lpos < vend:
                ltag, lpos = _decode_varint(raw, lpos)
                if (ltag >> 3) != 1 or (ltag & 7) != 2:
                  lpos = _skip_field(raw, lpos, ltag & 7)
                  continue
                blen, lpos = _decode_varint(raw, lpos)
                vals_b.append(
                    raw[lpos : lpos + blen].tobytes()
                    if is_mv
                    else raw[lpos : lpos + blen]
                )
                lpos += blen
              parsed_arr = np.asarray(vals_b, dtype=object)
            vpos = vend

          if parsed_arr is not None:
            out[key] = parsed_arr.astype(spec.dtype, copy=False).reshape(
                spec.shape
            )
    else:
      pos = _skip_field(raw, pos, wire_type)

  # Fill any missing features with default values.
  if len(out) < len(features):
    for key, spec in features.items():
      if key not in out:
        if spec.default_value is None:
          raise ValueError(
              f'Feature {key!r} missing from serialized Example and has no '
              'default_value.'
          )
        out[key] = np.full(spec.shape, spec.default_value, dtype=spec.dtype)

  return out


def parse_example(
    serialized: bytes | bytearray | memoryview,
    features: Mapping[str, FixedLenFeature],
    *,
    compiled_features: Mapping[bytes, tuple[str, FixedLenFeature]] | None = None,
) -> dict[str, np.ndarray]:
  """Parses a serialized ``tf.train.Example`` into a dict of NumPy arrays.

  Bit-exact equivalent to ``tf.io.parse_example(serialized, features)`` for
  ``FixedLenFeature`` fields of float32/float64/int32/int64/bool/bytes.
  Uses the optional GIL-releasing C99 accelerator when available.
  """
  if _proto_wire_c is not None and features:
    c_schema: _CSingleSchema | None = None
    if isinstance(compiled_features, _CompiledFeatureLookup):
      c_schema = compiled_features._c_schema
    elif compiled_features is None:
      try:
        spec_key = tuple(
            (k, spec.shape, spec.dtype, spec.default_value)
            for k, spec in features.items()
        )
        c_schema = _cached_c_single_schema(spec_key)
      except TypeError:
        c_schema = _build_c_single_schema(features)
    if c_schema is not None:
      try:
        return _parse_example_c(serialized, c_schema)
      except NotImplementedError:
        pass
  return _parse_example_py(
      serialized, features, compiled_features=compiled_features
  )


def encode_example(feature_dict: Mapping[str, np.ndarray]) -> bytes:
  """Encodes a dict of NumPy arrays into a serialized ``tf.train.Example``."""
  entries = bytearray()
  for key, arr in feature_dict.items():
    arr_np = np.asarray(arr)
    flat = arr_np.ravel()
    if np.issubdtype(arr_np.dtype, np.floating):
      payload = flat.astype('<f4', copy=False).tobytes()
      # FloatList: field 1 packed (tag = 0x0A)
      flist = b'\x0a' + _encode_varint(len(payload)) + payload
      # Feature: field 2 = FloatList (tag = 0x12)
      feat = b'\x12' + _encode_varint(len(flist)) + flist
    elif np.issubdtype(arr_np.dtype, np.integer) or arr_np.dtype == np.bool_:
      vals = flat.astype(np.int64, copy=False)
      if vals.size > 0 and int(vals.min()) >= 0 and int(vals.max()) < 128:
        payload = vals.astype(np.uint8).tobytes()
      else:
        buf = bytearray()
        for v in vals.tolist():
          buf.extend(_encode_varint(int(v)))
        payload = bytes(buf)
      # Int64List: field 1 packed (tag = 0x0A)
      ilist = b'\x0a' + _encode_varint(len(payload)) + payload
      # Feature: field 3 = Int64List (tag = 0x1A)
      feat = b'\x1a' + _encode_varint(len(ilist)) + ilist
    else:
      raise ValueError(f'Unsupported dtype {arr_np.dtype} for key {key!r}')

    key_bytes = key.encode('utf-8')
    # Map entry: field 1 = key (0x0A), field 2 = value (0x12)
    entry = (
        b'\x0a'
        + _encode_varint(len(key_bytes))
        + key_bytes
        + b'\x12'
        + _encode_varint(len(feat))
        + feat
    )
    # Features: field 1 = repeated map entry (0x0A)
    entries.extend(b'\x0a')
    entries.extend(_encode_varint(len(entry)))
    entries.extend(entry)

  # Example: field 1 = Features (0x0A)
  return b'\x0a' + _encode_varint(len(entries)) + bytes(entries)



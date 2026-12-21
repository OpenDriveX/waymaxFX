# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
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

"""Waymax data loading functions (zero-TensorFlow)."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import math
import queue
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from waymax import config as _config
from waymax.dataloader import (
    _pinned_host,
    dataloader_utils,
    proto_wire,
    tfrecord,
    womd_factories,
    womd_utils,
)
from waymax.datatypes import simulator_state

AUTOTUNE = dataloader_utils.AUTOTUNE


_UNUSED_SIM_STATE_SUFFIXES = (
    '/speed',
    '/vel_yaw',
    'traffic_light_state/past/timestamp_micros',
    'traffic_light_state/current/timestamp_micros',
    'traffic_light_state/future/timestamp_micros',
)
_BOOL_SIM_STATE_KEYS = frozenset({
    'roadgraph_samples/valid',
    'path_samples/valid',
    'path_samples/on_route',
    'state/past/valid',
    'state/current/valid',
    'state/future/valid',
    'traffic_light_state/past/valid',
    'traffic_light_state/current/valid',
    'traffic_light_state/future/valid',
})
_SIM_STATE_TIME_FIELDS = (
    'bbox_yaw',
    'height',
    'length',
    'timestamp_micros',
    'valid',
    'velocity_x',
    'velocity_y',
    'width',
    'x',
    'y',
    'z',
)
_SIM_TL_TIME_FIELDS = ('state', 'valid', 'id', 'x', 'y', 'z')
_PI_F32 = np.float32(np.pi)
_TWO_PI_F32 = np.float32(2.0 * np.pi)


@functools.lru_cache(maxsize=64)
def _compiled_womd_features(
    include_sdc_paths: bool,
    max_num_rg_points: int,
    num_paths: int | None,
    num_points_per_path: int | None,
):
  womd_features = womd_utils.get_features_description(
      include_sdc_paths=include_sdc_paths,
      max_num_rg_points=max_num_rg_points,
      num_paths=num_paths,
      num_points_per_path=num_points_per_path,
  )
  return womd_features, tfrecord.compile_feature_lookup(womd_features)


def preprocess_serialized_womd_data(
    serialized: bytes | memoryview, config: _config.DatasetConfig
) -> dict[str, np.ndarray]:
  """Parses serialized tf.train.Example bytes into a NumPy array dict."""
  womd_features, compiled = _compiled_womd_features(
      include_sdc_paths=config.include_sdc_paths,
      max_num_rg_points=config.max_num_rg_points,
      num_paths=config.num_paths,
      num_points_per_path=config.num_points_per_path,
  )

  deserialized = tfrecord.parse_example(
      serialized, womd_features, compiled_features=compiled
  )
  return preprocess_womd_example(
      deserialized,
      aggregate_timesteps=config.aggregate_timesteps,
      max_num_objects=config.max_num_objects,
  )


preprocess_serialized_womd_data._accepts_memoryview = True  # type: ignore[attr-defined]


_SLAB_DTYPES = (np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.bool_))
_SLAB_DTYPE_TO_IDX = {dt: i for i, dt in enumerate(_SLAB_DTYPES)}
_SLAB_ALIGN_ELEMS = (16, 16, 64)  # 64-byte alignment per field view.


class _SlabBatchDict(dict[str, np.ndarray]):
  """Internal SoA batch dict carrying backing 64B-aligned typed host slabs."""

  __slots__ = ('_slab_names', '_slab_slices', '_slabs')

  def __init__(
      self,
      items: Any,
      slabs: tuple[np.ndarray, np.ndarray, np.ndarray],
      slab_slices: tuple[tuple[int, int, int, tuple[int, ...]], ...],
      slab_names: tuple[str, ...],
  ):
    super().__init__(items)
    self._slabs = slabs
    self._slab_slices = slab_slices
    self._slab_names = slab_names


def _empty_aligned64(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
  """Allocates a 64-byte-aligned C-contiguous NumPy array for zero-copy DLPack."""
  dt = np.dtype(dtype)
  nelem = math.prod(shape) if shape else 1
  nbytes = nelem * dt.itemsize
  raw = np.empty(nbytes + 64, dtype=np.uint8)
  off = (-raw.ctypes.data) & 63
  return np.frombuffer(raw, dtype=dt, count=nelem, offset=off).reshape(shape)


def _make_sim_state_preprocess_fn(
    config: _config.DatasetConfig,
    *,
    soa_direct: bool = False,
    use_slabs: bool = False,
    pin_slabs: bool | None = None,
):
  """Builds a compact zero-copy-compatible parser for ``simulator_state_generator``.

  Skips features unused by ``simulator_state_from_womd_dict`` and pre-casts
  boolean/int32 fields before batch stacking to reduce host copies and H2D
  bandwidth while producing bit-exact ``SimulatorState`` outputs. When
  ``soa_direct=True`` and the C99 accelerator is active, de-interleaves 3-axis
  xyz/dir features and transposes traffic lights in-place during protobuf decode.
  """
  full_features = womd_utils.get_features_description(
      include_sdc_paths=config.include_sdc_paths,
      max_num_rg_points=config.max_num_rg_points,
      num_paths=config.num_paths,
      num_points_per_path=config.num_points_per_path,
  )
  compact_features: dict[str, tfrecord.FixedLenFeature] = {}
  for k, spec in full_features.items():
    if any(k.endswith(suffix) for suffix in _UNUSED_SIM_STATE_SUFFIXES):
      continue
    if k in _BOOL_SIM_STATE_KEYS:
      dt = np.bool_
    elif spec.dtype == np.int64:
      dt = np.int32
    else:
      dt = spec.dtype
    compact_features[k] = tfrecord.FixedLenFeature(
        spec.shape, dt, default_value=spec.default_value
    )
  compiled = tfrecord.compile_feature_lookup(compact_features)
  static_keys = tuple(
      k
      for k in compact_features
      if not k.startswith((
          'state/past/',
          'state/current/',
          'state/future/',
          'traffic_light_state/past/',
          'traffic_light_state/current/',
          'traffic_light_state/future/',
      ))
  )
  max_num_objects = config.max_num_objects

  if proto_wire.HAS_C_ACCELERATOR:
    out_names: list[str] = []
    out_shapes: list[tuple[int, ...]] = []
    out_dtypes: list[np.dtype] = []
    slot_specs: list[tuple[int | bytes, ...]] = []
    # Metadata per slot for rare missing-key default filling:
    # (key_str, out_idx, default_value, kind, slice_a, slice_b)
    slot_meta: list[tuple[str, int, Any, str, int, int]] = []
    yaw_out_idx = -1

    _DEINTERLEAVE_KEYS: dict[str, tuple[str, str, str]] = {
        'roadgraph_samples/xyz': (
            'roadgraph_samples/x',
            'roadgraph_samples/y',
            'roadgraph_samples/z',
        ),
        'roadgraph_samples/dir': (
            'roadgraph_samples/dir_x',
            'roadgraph_samples/dir_y',
            'roadgraph_samples/dir_z',
        ),
        'path_samples/xyz': (
            'path_samples/x',
            'path_samples/y',
            'path_samples/z',
        ),
    }

    for k in static_keys:
      spec = compact_features[k]
      out_idx = len(out_names)
      dt = np.dtype(spec.dtype)
      code = proto_wire._DTYPE_TO_C_CODE[dt]
      if (
          soa_direct
          and k in _DEINTERLEAVE_KEYS
          and dt == np.dtype(np.float32)
          and spec.shape
          and spec.shape[-1] == 3
      ):
        n_el = math.prod(spec.shape)
        src_rows = 1 if n_el > 0 else 0
        sub_shape = tuple(spec.shape[:-1])
        for sub_name in _DEINTERLEAVE_KEYS[k]:
          out_names.append(sub_name)
          out_shapes.append(sub_shape)
          out_dtypes.append(dt)
        slot_specs.append((
            k.encode('utf-8'),
            out_idx,
            code,
            src_rows,
            src_rows,
            n_el,
            n_el,
            0,
            0,
            proto_wire.SLOT_FLAG_DEINTERLEAVE_3,
        ))
        slot_meta.append((k, out_idx, spec.default_value, 'deinterleave3', 0, 0))
        continue
      if max_num_objects is not None and k.startswith('state/') and spec.shape:
        src_rows = spec.shape[0]
        copy_rows = min(src_rows, max_num_objects)
        row_len = math.prod(spec.shape[1:]) if len(spec.shape) > 1 else 1
        out_shape = (copy_rows, *spec.shape[1:])
      else:
        n_el = math.prod(spec.shape) if spec.shape else 1
        src_rows = 1 if n_el > 0 else 0
        copy_rows = src_rows
        row_len = n_el
        out_shape = tuple(spec.shape)
      out_names.append(k)
      out_shapes.append(out_shape)
      out_dtypes.append(dt)
      slot_specs.append((
          k.encode('utf-8'),
          out_idx,
          code,
          src_rows,
          copy_rows,
          row_len,
          row_len,
          0,
          0,
      ))
      slot_meta.append((k, out_idx, spec.default_value, 'full', 0, 0))

    for sf in _SIM_STATE_TIME_FIELDS:
      sp = compact_features[f'state/past/{sf}']
      sc = compact_features[f'state/current/{sf}']
      sfu = compact_features[f'state/future/{sf}']
      src_rows = sp.shape[0]
      copy_rows = (
          min(src_rows, max_num_objects)
          if max_num_objects is not None
          else src_rows
      )
      t_past, t_curr, t_fut = sp.shape[1], sc.shape[1], sfu.shape[1]
      t_all = t_past + t_curr + t_fut
      dt = np.dtype(sp.dtype)
      code = proto_wire._DTYPE_TO_C_CODE[dt]
      out_idx = len(out_names)
      if sf == 'bbox_yaw':
        yaw_out_idx = out_idx
      out_names.append(f'state/all/{sf}')
      out_shapes.append((copy_rows, t_all))
      out_dtypes.append(dt)
      slot_flag = (
          proto_wire.SLOT_FLAG_WRAP_YAW
          if sf == 'bbox_yaw'
          else proto_wire.SLOT_FLAG_NONE
      )
      for seg_name, seg_spec, seg_len, col_off in (
          (f'state/past/{sf}', sp, t_past, 0),
          (f'state/current/{sf}', sc, t_curr, t_past),
          (f'state/future/{sf}', sfu, t_fut, t_past + t_curr),
      ):
        slot_specs.append((
            seg_name.encode('utf-8'),
            out_idx,
            code,
            src_rows,
            copy_rows,
            seg_len,
            t_all,
            col_off,
            0,
            slot_flag,
        ))
        slot_meta.append((
            seg_name,
            out_idx,
            seg_spec.default_value,
            'state_col',
            col_off,
            col_off + seg_len,
        ))

    for tf in _SIM_TL_TIME_FIELDS:
      tp = compact_features[f'traffic_light_state/past/{tf}']
      tc = compact_features[f'traffic_light_state/current/{tf}']
      tfu = compact_features[f'traffic_light_state/future/{tf}']
      t_past, n_tls = tp.shape[0], tp.shape[1]
      t_curr, t_fut = tc.shape[0], tfu.shape[0]
      t_all = t_past + t_curr + t_fut
      dt = np.dtype(tp.dtype)
      code = proto_wire._DTYPE_TO_C_CODE[dt]
      out_idx = len(out_names)
      out_names.append(f'traffic_light_state/all/{tf}')
      out_shapes.append((n_tls, t_all) if soa_direct else (t_all, n_tls))
      out_dtypes.append(dt)
      for seg_name, seg_spec, t_off, t_len in (
          (f'traffic_light_state/past/{tf}', tp, 0, t_past),
          (f'traffic_light_state/current/{tf}', tc, t_past, t_curr),
          (f'traffic_light_state/future/{tf}', tfu, t_past + t_curr, t_fut),
      ):
        if soa_direct:
          slot_specs.append((
              seg_name.encode('utf-8'),
              out_idx,
              code,
              t_len,
              t_len,
              n_tls,
              t_all,
              t_off,
              0,
              proto_wire.SLOT_FLAG_TRANSPOSE_2D,
          ))
          slot_meta.append((
              seg_name,
              out_idx,
              seg_spec.default_value,
              'tl_col',
              t_off,
              t_off + t_len,
          ))
        else:
          n_el = t_len * n_tls
          slot_specs.append((
              seg_name.encode('utf-8'),
              out_idx,
              code,
              1 if n_el > 0 else 0,
              1 if n_el > 0 else 0,
              n_el,
              n_el,
              0,
              t_off * n_tls,
          ))
          slot_meta.append((
              seg_name,
              out_idx,
              seg_spec.default_value,
              'tl_row',
              t_off,
              t_off + t_len,
          ))

    c_schema = proto_wire.compile_c_schema(slot_specs, len(out_names))
    out_names_t = tuple(out_names)
    out_shapes_t = tuple(out_shapes)
    out_dtypes_t = tuple(out_dtypes)
    slot_meta_t = tuple(slot_meta)
    use_slabs = (
        soa_direct
        and use_slabs
        and all(dt in _SLAB_DTYPE_TO_IDX for dt in out_dtypes_t)
    )
    if use_slabs and pin_slabs is None:
      pin_slabs = _pinned_host.is_cuda_gpu_active(
          dataloader_utils.jax.devices()
      )
    pin_slabs_eff = bool(use_slabs and pin_slabs)
    out_slab_indices_t = (
        tuple(_SLAB_DTYPE_TO_IDX[dt] for dt in out_dtypes_t)
        if use_slabs
        else ()
    )
    out_nelems_t = tuple(math.prod(sh) if sh else 1 for sh in out_shapes_t)

    @functools.lru_cache(maxsize=32)
    def _slab_layout(
        bs: int, target_batch_dims: tuple[int, ...] = ()
    ) -> tuple[
        tuple[int, int, int],
        tuple[tuple[int, int, int], ...],
        tuple[tuple[int, int, int, tuple[int, ...]], ...],
    ]:
      offs = [0, 0, 0]
      raw_slices: list[tuple[int, int, int]] = []
      final_slices: list[tuple[int, int, int, tuple[int, ...]]] = []
      scale = bs if bs > 0 else 1
      for si, ne, sh in zip(
          out_slab_indices_t, out_nelems_t, out_shapes_t, strict=True
      ):
        start = offs[si]
        end = start + scale * ne
        align = _SLAB_ALIGN_ELEMS[si]
        offs[si] = (end + align - 1) & ~(align - 1)
        raw_slices.append((si, start, end))
        if target_batch_dims:
          fshape = (*target_batch_dims, *sh)
        elif bs > 0:
          fshape = (bs, *sh)
        else:
          fshape = sh
        final_slices.append((si, start, end, fshape))
      return (offs[0], offs[1], offs[2]), tuple(raw_slices), tuple(final_slices)

    def _alloc_slabs_and_dsts(
        bs: int,
    ) -> tuple[
        list[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | None
    ]:
      totals, raw_slices, _ = _slab_layout(bs)
      slabs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
      if pin_slabs_eff:
        slabs = _pinned_host.acquire_pinned_slabs(totals, _SLAB_DTYPES)
      if slabs is None:
        slab_bytes = sum(
            int(n) * int(dt.itemsize)
            for n, dt in zip(totals, _SLAB_DTYPES, strict=True)
        )
        # Unpinned >40 MiB slabs stall PJRT pageable bounce copies (2x-2.4x
        # slower than per-field arrays at B=64/128). Fall back cleanly to
        # per-field 64B-aligned arrays whenever pinning is unavailable.
        if slab_bytes > _pinned_host.MAX_UNPINNED_SLAB_BYTES:
          shape_prefix = (bs,) if bs > 0 else ()
          return [
              _empty_aligned64((*shape_prefix, *sh), dt)
              for sh, dt in zip(out_shapes_t, out_dtypes_t, strict=True)
          ], None
        slabs = (
            _empty_aligned64((totals[0],), _SLAB_DTYPES[0]),
            _empty_aligned64((totals[1],), _SLAB_DTYPES[1]),
            _empty_aligned64((totals[2],), _SLAB_DTYPES[2]),
        )
      dsts = [
          slabs[si][st:en].reshape((bs, *sh) if bs > 0 else sh)
          for (si, st, en), sh in zip(raw_slices, out_shapes_t, strict=True)
      ]
      return dsts, slabs

    def _wrap_yaw_inplace(yaw: np.ndarray) -> None:
      np.add(yaw, _PI_F32, out=yaw)
      np.remainder(yaw, _TWO_PI_F32, out=yaw)
      np.subtract(yaw, _PI_F32, out=yaw)

    def _fill_missing(
        dsts: list[np.ndarray],
        missing: list[tuple[int, int]],
        start_idx: int,
        batched: bool,
    ) -> None:
      for rec_off, slot_idx in missing:
        key_str, o_idx, dv, kind, a, b = slot_meta_t[slot_idx]
        if dv is None:
          raise ValueError(
              f'Feature {key_str!r} missing from serialized Example and has no '
              'default_value.'
          )
        if kind == 'deinterleave3':
          a0 = dsts[o_idx + 0][start_idx + rec_off] if batched else dsts[o_idx + 0]
          a1 = dsts[o_idx + 1][start_idx + rec_off] if batched else dsts[o_idx + 1]
          a2 = dsts[o_idx + 2][start_idx + rec_off] if batched else dsts[o_idx + 2]
          if np.ndim(dv) == 0:
            a0[...] = dv
            a1[...] = dv
            a2[...] = dv
          else:
            dv_arr = np.asarray(dv, dtype=a0.dtype)
            a0[...] = dv_arr[..., 0]
            a1[...] = dv_arr[..., 1]
            a2[...] = dv_arr[..., 2]
          continue
        arr = dsts[o_idx][start_idx + rec_off] if batched else dsts[o_idx]
        if kind == 'full':
          arr[...] = dv
          if o_idx == yaw_out_idx:
            _wrap_yaw_inplace(arr)
        elif kind == 'state_col':
          arr[:, a:b] = dv
          if o_idx == yaw_out_idx:
            _wrap_yaw_inplace(arr[:, a:b])
        elif kind == 'tl_col':
          if np.ndim(dv) == 0:
            arr[:, a:b] = dv
          else:
            arr[:, a:b] = np.swapaxes(np.asarray(dv, dtype=arr.dtype), -1, -2)
        else:
          arr[a:b, :] = dv

    def _acquire_dsts(
        bs: int, buffer_pool: queue.SimpleQueue[Any] | None
    ) -> tuple[
        list[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | None
    ]:
      if buffer_pool is not None:
        while True:
          try:
            cached = buffer_pool.get_nowait()
          except queue.Empty:
            break
          if use_slabs:
            if (
                isinstance(cached, tuple)
                and len(cached) == 2
                and len(cached[0]) == len(out_shapes_t)
                and cached[0][0].shape[0] == bs
            ):
              return cached[0], cached[1]
            if (
                isinstance(cached, list)
                and len(cached) == len(out_shapes_t)
                and cached[0].shape[0] == bs
            ):
              return cached, None
          elif (
              isinstance(cached, list)
              and len(cached) == len(out_shapes_t)
              and cached[0].shape[0] == bs
          ):
            return cached, None
      if use_slabs:
        return _alloc_slabs_and_dsts(bs)
      return [
          _empty_aligned64((bs, *sh), dt)
          if soa_direct
          else np.empty((bs, *sh), dtype=dt)
          for sh, dt in zip(out_shapes_t, out_dtypes_t, strict=True)
      ], None

    def _batch_filler(
        records: Sequence[bytes | memoryview],
        pool: ThreadPoolExecutor | None = None,
        num_workers: int = 1,
        buffer_pool: queue.SimpleQueue[Any] | None = None,
        target_batch_dims: tuple[int, ...] = (),
        return_raw_dsts: bool = False,
    ) -> Any:
      bs = len(records)
      dsts, slabs = _acquire_dsts(bs, buffer_pool)
      if pool is not None and num_workers > 1 and bs >= 2:
        n_chunks = min(num_workers, bs)
        base, rem = divmod(bs, n_chunks)
        futures: list[tuple[int, Any]] = []
        chunk_results: list[tuple[int, list[tuple[int, int]] | None]] = []
        all_done = False
        try:
          idx = 0
          for ci in range(n_chunks):
            sz = base + (1 if ci < rem else 0)
            futures.append((
                idx,
                pool.submit(
                    proto_wire.parse_records_into,
                    c_schema,
                    records[idx : idx + sz],
                    dsts,
                    idx,
                    bs,
                ),
            ))
            idx += sz
          for start_idx, fut in futures:
            chunk_results.append((start_idx, fut.result()))
          all_done = True
        finally:
          if not all_done and futures:
            for _, fut in futures:
              fut.cancel()
            concurrent.futures.wait([fut for _, fut in futures])
        for start_idx, missing in chunk_results:
          if missing is not None:
            _fill_missing(dsts, missing, start_idx, batched=True)
      else:
        missing = proto_wire.parse_records_into(c_schema, records, dsts, 0, bs)
        if missing is not None:
          _fill_missing(dsts, missing, 0, batched=True)
      if target_batch_dims:
        items = (
            (name, arr.reshape((*target_batch_dims, *sh)))
            for name, arr, sh in zip(
                out_names_t, dsts, out_shapes_t, strict=True
            )
        )
      else:
        items = zip(out_names_t, dsts, strict=True)
      if slabs is not None:
        _, _, final_slices = _slab_layout(bs, target_batch_dims)
        out_dict: dict[str, np.ndarray] = _SlabBatchDict(
            items, slabs, final_slices, out_names_t
        )
        raw_handle: Any = (dsts, slabs)
      else:
        out_dict = dict(items)
        raw_handle = dsts
      if return_raw_dsts:
        return out_dict, raw_handle
      return out_dict

    def _parse_and_aggregate_c(
        serialized: bytes | memoryview,
    ) -> dict[str, np.ndarray]:
      if use_slabs:
        dsts, slabs = _alloc_slabs_and_dsts(0)
      else:
        slabs = None
        dsts = [
            _empty_aligned64(sh, dt) if soa_direct else np.empty(sh, dtype=dt)
            for sh, dt in zip(out_shapes_t, out_dtypes_t, strict=True)
        ]
      missing = proto_wire.parse_records_into(
          c_schema, (serialized,), dsts, 0, 0
      )
      if missing is not None:
        _fill_missing(dsts, missing, 0, batched=False)
      if slabs is not None:
        _, _, final_slices = _slab_layout(0)
        return _SlabBatchDict(
            zip(out_names_t, dsts, strict=True),
            slabs,
            final_slices,
            out_names_t,
        )
      return dict(zip(out_names_t, dsts, strict=True))

    _parse_and_aggregate_c._accepts_memoryview = True  # type: ignore[attr-defined]
    _parse_and_aggregate_c._batch_filler = _batch_filler  # type: ignore[attr-defined]
    return _parse_and_aggregate_c

  def _parse_and_aggregate(
      serialized: bytes | memoryview,
  ) -> dict[str, np.ndarray]:
    parsed = tfrecord.parse_example(
        serialized, compact_features, compiled_features=compiled
    )
    out: dict[str, np.ndarray] = {}
    for k in static_keys:
      v = parsed[k]
      if max_num_objects is not None and k.startswith('state/'):
        v = v[:max_num_objects]
      out[k] = v
    for sf in _SIM_STATE_TIME_FIELDS:
      arr = np.concatenate(
          (
              parsed[f'state/past/{sf}'],
              parsed[f'state/current/{sf}'],
              parsed[f'state/future/{sf}'],
          ),
          axis=-1,
      )
      if max_num_objects is not None:
        arr = arr[:max_num_objects]
      out[f'state/all/{sf}'] = arr
    yaw = out['state/all/bbox_yaw']
    np.add(yaw, _PI_F32, out=yaw)
    np.remainder(yaw, _TWO_PI_F32, out=yaw)
    np.subtract(yaw, _PI_F32, out=yaw)
    for tf in _SIM_TL_TIME_FIELDS:
      out[f'traffic_light_state/all/{tf}'] = np.concatenate(
          (
              parsed[f'traffic_light_state/past/{tf}'],
              parsed[f'traffic_light_state/current/{tf}'],
              parsed[f'traffic_light_state/future/{tf}'],
          ),
          axis=-2,
      )
    return out

  _parse_and_aggregate._accepts_memoryview = True  # type: ignore[attr-defined]
  return _parse_and_aggregate


def preprocess_womd_example(
    example: dict[str, np.ndarray],
    aggregate_timesteps: bool,
    max_num_objects: int | None = None,
) -> dict[str, np.ndarray]:
  """Preprocesses dict of NumPy arrays keyed by str."""
  if aggregate_timesteps:
    processed = womd_utils.aggregate_time_tensors(example)
    pi = np.float32(np.pi)
    two_pi = np.float32(2.0 * np.pi)
    yaws = np.asarray(processed['state/all/bbox_yaw'], dtype=np.float32)
    processed['state/all/bbox_yaw'] = (yaws + pi) % two_pi - pi
  else:
    processed = example

  if max_num_objects is not None:
    return {
        k: v[:max_num_objects] if k.startswith('state/') else v
        for k, v in processed.items()
    }
  else:
    return processed


def _sim_state_with_paths(example):
  return womd_factories.simulator_state_from_womd_dict(
      example, include_sdc_paths=True
  )


def _sim_state_without_paths(example):
  return womd_factories.simulator_state_from_womd_dict(
      example, include_sdc_paths=False
  )


def _sim_state_soa_with_paths(example, distributed_devices=None):
  return womd_factories._assemble_sim_state_from_soa(
      example,
      include_sdc_paths=True,
      distributed_devices=distributed_devices,
  )


def _sim_state_soa_without_paths(example, distributed_devices=None):
  return womd_factories._assemble_sim_state_from_soa(
      example,
      include_sdc_paths=False,
      distributed_devices=distributed_devices,
  )


_sim_state_with_paths._mode_invariant = True  # type: ignore[attr-defined]
_sim_state_without_paths._mode_invariant = True  # type: ignore[attr-defined]
_sim_state_soa_with_paths._mode_invariant = True  # type: ignore[attr-defined]
_sim_state_soa_with_paths._direct_assembler = True  # type: ignore[attr-defined]
_sim_state_soa_without_paths._mode_invariant = True  # type: ignore[attr-defined]
_sim_state_soa_without_paths._direct_assembler = True  # type: ignore[attr-defined]


def _scenario_state_iterator(
    config: _config.DatasetConfig,
    *,
    num_workers: int | str | None = None,
    prefetch_size: int | str | None = None,
) -> Iterator[simulator_state.SimulatorState]:
  """Iterates SimulatorState batches from WOMD Scenario protos."""
  from waymax.dataloader import womd_scenario

  eff_workers = config.num_workers if num_workers is None else num_workers
  eff_prefetch = (
      config.prefetch_size if prefetch_size is None else prefetch_size
  )
  for state, _vc, _sids in womd_scenario.iter_scenario_batches(
      config.path,
      batch_dims=config.batch_dims,
      data_format=_config.DataFormat.SCENARIO_PROTO,
      max_num_objects=(
          128 if config.max_num_objects is None else int(config.max_num_objects)
      ),
      max_num_rg_points=int(config.max_num_rg_points),
      include_sdc_paths=bool(config.include_sdc_paths),
      num_paths=10 if config.num_paths is None else int(config.num_paths),
      num_points_per_path=(
          300
          if config.num_points_per_path is None
          else int(config.num_points_per_path)
      ),
      pad_last_batch=False,
      drop_remainder=bool(config.drop_remainder),
      return_scenario_ids=False,
      num_workers=eff_workers,
      prefetch_size=eff_prefetch,
      repeat=config.repeat,
      distributed=bool(config.distributed),
  ):
    yield state


def simulator_state_generator(
    config: _config.DatasetConfig,
    *,
    num_workers: int | str | None = None,
    prefetch_size: int | str | None = None,
) -> Iterator[simulator_state.SimulatorState]:
  """Wrapper for SimulatorState iterator."""
  data_fmt = config.data_format
  if data_fmt == _config.DataFormat.AUTO:
    from waymax.dataloader import womd_scenario

    data_fmt = womd_scenario.detect_tfrecord_format(config.path)
    config = dataclasses.replace(config, data_format=data_fmt)
  if data_fmt == _config.DataFormat.SCENARIO_PROTO:
    return _scenario_state_iterator(
        config, num_workers=num_workers, prefetch_size=prefetch_size
    )

  use_soa_direct = bool(
      config.aggregate_timesteps and proto_wire.HAS_C_ACCELERATOR
  )
  # Pack SoA fields into 3 contiguous typed slabs on single-device discrete
  # accelerators (GPU/TPU), using process-wide cached CUDA-pinned host memory
  # for zero-bounce PCIe DMA when available (and falling back to per-field
  # arrays above 40 MiB when unpinned). On CPU and unified-memory backends,
  # keep per-field 64B-aligned arrays for zero-copy DLPack without recycling.
  active_devices = dataloader_utils.jax.devices() if use_soa_direct else ()
  use_slabs = (
      use_soa_direct
      and not config.distributed
      and bool(active_devices)
      and active_devices[0].platform in ('gpu', 'tpu')
  )
  pin_slabs = use_slabs and _pinned_host.is_cuda_gpu_active(active_devices)
  if config.aggregate_timesteps:
    parse_and_preprocess = _make_sim_state_preprocess_fn(
        config,
        soa_direct=use_soa_direct,
        use_slabs=use_slabs,
        pin_slabs=pin_slabs,
    )
  else:
    parse_and_preprocess = functools.partial(
        preprocess_serialized_womd_data, config=config
    )
    parse_and_preprocess._accepts_memoryview = True  # type: ignore[attr-defined]
  if use_soa_direct:
    womd_dict_to_sim_state_func = (
        _sim_state_soa_with_paths
        if config.include_sdc_paths
        else _sim_state_soa_without_paths
    )
  else:
    womd_dict_to_sim_state_func = (
        _sim_state_with_paths
        if config.include_sdc_paths
        else _sim_state_without_paths
    )

  return dataloader_utils.get_data_generator(
      config,
      parse_and_preprocess,
      womd_dict_to_sim_state_func,
      num_workers=num_workers,
      prefetch_size=prefetch_size,
  )

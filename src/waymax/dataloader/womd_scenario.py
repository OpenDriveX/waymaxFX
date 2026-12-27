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

"""Native WOMD ``Scenario`` protobuf dataloader with compact GPU unpack.

Provides:
  - Wire-tag format detection (`detect_tfrecord_format`) distinguishing WOMD
    ``Scenario`` protobufs from ``tf.train.Example`` TFRecords automatically.
  - High-throughput GIL-free C99 ``pread`` + persistent pthread worker pool
    (`_womd_scenario_c.ScenarioReader`) with zero-page-fault per-worker read
    buffers and dynamic work stealing.
  - Compact pinned host slab transfer + single-FFI CUDA GPU unpack
    (`_cuda_kernels.unpack_scenario_batch_cuda`), reducing PCIe H2D volume by
    ~3.7x while overlapping CPU decode, PCIe DMA, GPU unpack, and downstream
    GPU evaluation via a 2-stage background pipeline.
  - Pure-Python protobuf fallback when the optional C99 extension is absent
    (e.g., Windows or source-only installs) and dense host fallback on CPU/TPU.
"""

from __future__ import annotations

import atexit
import functools
import glob
import math
import os
import queue
import struct
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import jax
import jax.dlpack as _jdlpack
import jax.numpy as jnp
import numpy as np

from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import hardware as _hardware
from waymax.dataloader import _pinned_host, dataloader_utils, tfrecord
from waymax.datatypes import (
    object_state,
    roadgraph,
    route,
    simulator_state,
    traffic_lights,
)

try:
  from waymax.dataloader import _womd_scenario_c  # type: ignore[attr-defined]

  HAS_C_SCENARIO_DECODER = True
except ImportError:
  _womd_scenario_c = None
  HAS_C_SCENARIO_DECODER = False

_MAX_T = 91
_PI_F32 = np.float32(np.pi)
_TWO_PI_F32 = np.float32(2.0 * np.pi)

# Slab allocation bucket alignment (keeps distinct XLA FFI unpack shapes to ~2-3
# across an entire 44k-scenario validation split while minimizing DMA waste).
_F32_BUCKET_ELEMS = 4 * 1024 * 1024   # 16 MiB f32 buckets
_I32_BUCKET_ELEMS = 1 * 1024 * 1024   # 4 MiB i32 buckets
_U8_BUCKET_ELEMS = 4 * 1024 * 1024    # 4 MiB u8 buckets


def resolve_scenario_paths(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> list[str]:
  """Resolves a file, directory, glob, ``@N`` sharded pattern, or sequence."""
  if isinstance(path, (str, os.PathLike)):
    raw = os.fspath(path)
    if '@' in os.path.basename(raw):
      return list(dataloader_utils.generate_sharded_filenames(raw))
    if os.path.isdir(raw):
      tfrecs = sorted(
          os.path.join(raw, name)
          for name in os.listdir(raw)
          if 'tfrecord' in name and os.path.isfile(os.path.join(raw, name))
      )
      if tfrecs:
        return tfrecs
      return sorted(
          os.path.join(raw, name)
          for name in os.listdir(raw)
          if os.path.isfile(os.path.join(raw, name))
      )
    if any(ch in raw for ch in '*?['):
      matched = sorted(glob.glob(raw))
      if not matched:
        raise FileNotFoundError(f'No files matched pattern: {raw!r}')
      return matched
    return [raw]

  resolved: list[str] = []
  for item in path:
    resolved.extend(resolve_scenario_paths(item))
  return resolved


def _read_varint(buf: bytes | memoryview, pos: int, end: int) -> tuple[int, int]:
  val = 0
  shift = 0
  while pos < end:
    b = buf[pos]
    pos += 1
    val |= (b & 0x7F) << shift
    if not (b & 0x80):
      return val, pos
    shift += 7
    if shift >= 64:
      break
  return val, pos


def _skip_wire_field(buf: bytes | memoryview, pos: int, end: int, wt: int) -> int:
  if wt == 0:
    _, pos = _read_varint(buf, pos, end)
    return pos
  if wt == 1:
    return min(pos + 8, end)
  if wt == 2:
    ln, pos = _read_varint(buf, pos, end)
    return min(pos + ln, end)
  if wt == 5:
    return min(pos + 4, end)
  return end


def detect_record_format(payload: bytes | memoryview) -> _config.DataFormat:
  """Sniffs protobuf wire tags of a single TFRecord payload.

  WOMD ``Scenario`` protos carry top-level fields such as ``tracks`` (fn=2),
  ``scenario_id`` (fn=5), ``sdc_track_index`` (fn=6), ``dynamic_map_states``
  (fn=7), ``map_features`` (fn=8), ``current_time_index`` (fn=10), and
  ``tracks_to_predict`` (fn=11), whereas ``tf.train.Example`` contains only
  field 1 (``Features``, wire type 2).
  """
  end = len(payload)
  pos = 0
  seen_fn1_wt2 = False
  steps = 0
  while pos < end and steps < 64:
    tag, pos = _read_varint(payload, pos, end)
    fn = tag >> 3
    wt = tag & 7
    if fn in (2, 4, 5, 6, 7, 8, 10, 11) and wt in (0, 1, 2, 5):
      return _config.DataFormat.SCENARIO_PROTO
    if fn == 1 and wt == 1:
      return _config.DataFormat.SCENARIO_PROTO
    if fn == 1 and wt == 2:
      seen_fn1_wt2 = True
      ln, next_pos = _read_varint(payload, pos, end)
      # If field 1 is packed doubles (timestamps_seconds), length is a multiple
      # of 8 and inner bytes don't start with tf.train.Features entry tag 0x0A.
      if ln > 0 and next_pos + ln <= end and payload[next_pos] != 0x0A:
        return _config.DataFormat.SCENARIO_PROTO
      pos = min(next_pos + ln, end)
    else:
      pos = _skip_wire_field(payload, pos, end, wt)
    steps += 1
  if seen_fn1_wt2:
    return _config.DataFormat.TFRECORD
  return _config.DataFormat.TFRECORD


def detect_tfrecord_format(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> _config.DataFormat:
  """Detects whether TFRecord file(s) store WOMD Scenario or tf.train.Example."""
  paths = resolve_scenario_paths(path)
  for p in paths:
    if not os.path.isfile(p) or os.path.getsize(p) < 16:
      continue
    with open(p, 'rb') as f:
      hdr = f.read(12)
      if len(hdr) < 12:
        continue
      rlen = struct.unpack('<Q', hdr[:8])[0]
      payload = f.read(min(rlen, 65536))
      if payload:
        return detect_record_format(payload)
  return _config.DataFormat.TFRECORD


def _normalize_data_format(
    data_format: _config.DataFormat | str,
    paths: Sequence[str],
) -> _config.DataFormat:
  if isinstance(data_format, str):
    key = data_format.strip().upper()
    if key in ('AUTO',):
      fmt = _config.DataFormat.AUTO
    elif key in ('SCENARIO_PROTO', 'SCENARIO', 'WOMD_SCENARIO'):
      fmt = _config.DataFormat.SCENARIO_PROTO
    elif key in ('TFRECORD', 'TF_EXAMPLE', 'EXAMPLE'):
      fmt = _config.DataFormat.TFRECORD
    else:
      raise ValueError(f'Unsupported data_format: {data_format!r}')
  else:
    fmt = data_format
  if fmt == _config.DataFormat.AUTO:
    return detect_tfrecord_format(paths)
  return fmt


def _wrap_pi_f32(a: float) -> float:
  s = np.float32(np.float32(a) + _PI_F32)
  if s >= np.float32(0.0) and s < _TWO_PI_F32:
    return float(np.float32(s - _PI_F32))
  r = np.float32(math.fmod(float(s), float(_TWO_PI_F32)))
  if r < np.float32(0.0):
    r = np.float32(r + _TWO_PI_F32)
  return float(np.float32(r - _PI_F32))


def _decode_map_point_py(buf: bytes | memoryview, pos: int, end: int) -> tuple[float, float, float]:
  ln = end - pos
  if ln == 27 and buf[pos] == 0x09 and buf[pos + 9] == 0x11 and buf[pos + 18] == 0x19:
    x = struct.unpack_from('<d', buf, pos + 1)[0]
    y = struct.unpack_from('<d', buf, pos + 10)[0]
    z = struct.unpack_from('<d', buf, pos + 19)[0]
    return float(np.float32(x)), float(np.float32(y)), float(np.float32(z))
  x = y = z = 0.0
  p = pos
  while p < end:
    tag, p = _read_varint(buf, p, end)
    fn, wt = tag >> 3, tag & 7
    if fn == 1 and wt == 1 and p + 8 <= end:
      x = struct.unpack_from('<d', buf, p)[0]
      p += 8
    elif fn == 2 and wt == 1 and p + 8 <= end:
      y = struct.unpack_from('<d', buf, p)[0]
      p += 8
    elif fn == 3 and wt == 1 and p + 8 <= end:
      z = struct.unpack_from('<d', buf, p)[0]
      p += 8
    else:
      p = _skip_wire_field(buf, p, end, wt)
  return float(np.float32(x)), float(np.float32(y)), float(np.float32(z))


def _ts_sec_to_i32_us(sec: float) -> np.int32:
  """Converts seconds float64 to signed 32-bit microseconds matching C."""
  us = sec * 1e6
  if not math.isfinite(us) or us < -9.0e18 or us > 9.0e18:
    return np.int32(0)
  v = math.floor(us + 0.5) if us >= 0.0 else math.ceil(us - 0.5)
  return np.int32(np.uint32(v & 0xFFFFFFFF))


def _decode_scenario_py(
    buf: bytes | memoryview,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    num_paths: int,
    pts_per_path: int,
) -> tuple[list[np.ndarray | None], str]:
  """Pure-Python fallback decoder matching ``_womd_scenario_c`` semantics."""
  end = len(buf)
  pos = 0
  tracks: list[dict[str, Any]] = []
  feats: list[dict[str, Any]] = []
  tls: list[dict[str, Any]] = []
  tl_map: dict[int, int] = {}
  ts_us = np.arange(_MAX_T, dtype=np.int32) * np.int32(100000)
  n_ts = 0
  tl_t = 0
  sdc_idx = 0
  cur_t = 10
  ooi_ids: set[int] = set()
  ttp_set: set[int] = set()
  sid = ''

  while pos < end:
    tag, pos = _read_varint(buf, pos, end)
    fn, wt = tag >> 3, tag & 7
    if fn == 8 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      sp = pos
      fid = -1
      wm_type = -1
      f_px: list[float] = []
      f_py: list[float] = []
      f_pz: list[float] = []
      while sp < sub_end:
        stag, sp = _read_varint(buf, sp, sub_end)
        sfn, swt = stag >> 3, stag & 7
        if sfn == 1 and swt == 0:
          v, sp = _read_varint(buf, sp, sub_end)
          fid = int(v & 0x7FFFFFFF)
        elif sfn in (3, 4, 5, 7, 8, 9, 10) and swt == 2:
          mln, sp = _read_varint(buf, sp, sub_end)
          mend = min(sp + mln, sub_end)
          mp = sp
          subtype = 0
          if sfn == 7:
            wm_type = 17
          elif sfn == 8:
            wm_type = 18
          elif sfn == 9:
            wm_type = 19
          elif sfn == 10:
            wm_type = 20
          while mp < mend:
            mtag, mp = _read_varint(buf, mp, mend)
            mfn, mwt = mtag >> 3, mtag & 7
            is_pt = False
            if sfn == 3 and mfn == 2 and mwt == 0:
              subtype, mp = _read_varint(buf, mp, mend)
            elif sfn == 3 and mfn == 8 and mwt == 2:
              is_pt = True
            elif sfn in (4, 5) and mfn == 1 and mwt == 0:
              subtype, mp = _read_varint(buf, mp, mend)
            elif (
                (sfn in (4, 5, 7) and mfn == 2 and mwt == 2)
                or (sfn in (8, 9, 10) and mfn == 1 and mwt == 2)
            ):
              is_pt = True
            else:
              mp = _skip_wire_field(buf, mp, mend, mwt)
            if is_pt:
              pln, mp = _read_varint(buf, mp, mend)
              pend = min(mp + pln, mend)
              px, py, pz = _decode_map_point_py(buf, mp, pend)
              f_px.append(px)
              f_py.append(py)
              f_pz.append(pz)
              mp = pend
          if sfn == 3:
            wm_type = subtype if 0 <= subtype <= 3 else 2
          elif sfn == 4:
            wm_type = 5 + (subtype if 0 <= subtype <= 8 else 0)
          elif sfn == 5:
            wm_type = 14 + (subtype if 0 <= subtype <= 2 else 1)
          sp = mend
        else:
          sp = _skip_wire_field(buf, sp, sub_end, swt)
      if wm_type >= 0 and f_px:
        prio = 0 if wm_type in (15, 16) else (1 if 1 <= wm_type <= 3 else 2)
        feats.append({
            'id': fid,
            'wm_type': wm_type,
            'prio': prio,
            'px': np.asarray(f_px, dtype=np.float32),
            'py': np.asarray(f_py, dtype=np.float32),
            'pz': np.asarray(f_pz, dtype=np.float32),
            'order': len(feats),
        })
      pos = sub_end
    elif fn == 2 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      sp = pos
      tr = {
          'id': 0,
          'type': 0,
          'x': np.full(_MAX_T, -1.0, dtype=np.float32),
          'y': np.full(_MAX_T, -1.0, dtype=np.float32),
          'z': np.full(_MAX_T, -1.0, dtype=np.float32),
          'vx': np.zeros(_MAX_T, dtype=np.float32),
          'vy': np.zeros(_MAX_T, dtype=np.float32),
          'yaw': np.zeros(_MAX_T, dtype=np.float32),
          'len': np.full(_MAX_T, -1.0, dtype=np.float32),
          'wid': np.full(_MAX_T, -1.0, dtype=np.float32),
          'hgt': np.full(_MAX_T, -1.0, dtype=np.float32),
          'valid': np.zeros(_MAX_T, dtype=np.bool_),
          'any_valid': False,
      }
      t_idx = 0
      while sp < sub_end:
        stag, sp = _read_varint(buf, sp, sub_end)
        sfn, swt = stag >> 3, stag & 7
        if sfn == 1 and swt == 0:
          v, sp = _read_varint(buf, sp, sub_end)
          tr['id'] = int(v & 0x7FFFFFFF)
        elif sfn == 2 and swt == 0:
          v, sp = _read_varint(buf, sp, sub_end)
          tr['type'] = int(v)
        elif sfn == 3 and swt == 2:
          sln, sp = _read_varint(buf, sp, sub_end)
          send = min(sp + sln, sub_end)
          if t_idx < _MAX_T:
            op = sp
            cx = cy = cz = 0.0
            ol = ow = oh = oy = ovx = ovy = 0.0
            ok = False
            while op < send:
              otag, op = _read_varint(buf, op, send)
              ofn, owt = otag >> 3, otag & 7
              if ofn == 2 and owt == 1 and op + 8 <= send:
                cx = struct.unpack_from('<d', buf, op)[0]; op += 8
              elif ofn == 3 and owt == 1 and op + 8 <= send:
                cy = struct.unpack_from('<d', buf, op)[0]; op += 8
              elif ofn == 4 and owt == 1 and op + 8 <= send:
                cz = struct.unpack_from('<d', buf, op)[0]; op += 8
              elif ofn == 5 and owt == 5 and op + 4 <= send:
                ol = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 6 and owt == 5 and op + 4 <= send:
                ow = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 7 and owt == 5 and op + 4 <= send:
                oh = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 8 and owt == 5 and op + 4 <= send:
                oy = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 9 and owt == 5 and op + 4 <= send:
                ovx = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 10 and owt == 5 and op + 4 <= send:
                ovy = struct.unpack_from('<f', buf, op)[0]; op += 4
              elif ofn == 11 and owt == 0:
                v, op = _read_varint(buf, op, send)
                ok = v != 0
              else:
                op = _skip_wire_field(buf, op, send, owt)
            if ok:
              tr['x'][t_idx] = np.float32(cx)
              tr['y'][t_idx] = np.float32(cy)
              tr['z'][t_idx] = np.float32(cz)
              tr['len'][t_idx] = np.float32(ol)
              tr['wid'][t_idx] = np.float32(ow)
              tr['hgt'][t_idx] = np.float32(oh)
              tr['yaw'][t_idx] = np.float32(_wrap_pi_f32(oy))
              tr['vx'][t_idx] = np.float32(ovx)
              tr['vy'][t_idx] = np.float32(ovy)
              tr['valid'][t_idx] = True
              tr['any_valid'] = True
          t_idx += 1
          sp = send
        else:
          sp = _skip_wire_field(buf, sp, sub_end, swt)
      tracks.append(tr)
      pos = sub_end
    elif fn == 7 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      if tl_t < _MAX_T:
        sp = pos
        while sp < sub_end:
          stag, sp = _read_varint(buf, sp, sub_end)
          sfn, swt = stag >> 3, stag & 7
          if sfn == 1 and swt == 2:
            lln, sp = _read_varint(buf, sp, sub_end)
            lend = min(sp + lln, sub_end)
            lp = sp
            lid = -1
            st = 0
            sx = sy = sz = 0.0
            while lp < lend:
              ltag, lp = _read_varint(buf, lp, lend)
              lfn, lwt = ltag >> 3, ltag & 7
              if lfn == 1 and lwt == 0:
                v, lp = _read_varint(buf, lp, lend)
                lid = int(v & 0x7FFFFFFF)
              elif lfn == 2 and lwt == 0:
                v, lp = _read_varint(buf, lp, lend)
                st = int(v)
              elif lfn == 3 and lwt == 2:
                pln, lp = _read_varint(buf, lp, lend)
                pend = min(lp + pln, lend)
                sx, sy, sz = _decode_map_point_py(buf, lp, pend)
                lp = pend
              else:
                lp = _skip_wire_field(buf, lp, lend, lwt)
            if lid >= 0:
              slot = tl_map.get(lid, -1)
              if slot < 0 and len(tls) < max_tl:
                slot = len(tls)
                tl_map[lid] = slot
                tls.append({
                    'lane_id': lid,
                    'x': np.zeros(_MAX_T, dtype=np.float32),
                    'y': np.zeros(_MAX_T, dtype=np.float32),
                    'z': np.zeros(_MAX_T, dtype=np.float32),
                    'state': np.zeros(_MAX_T, dtype=np.int32),
                    'valid': np.zeros(_MAX_T, dtype=np.bool_),
                })
              if slot >= 0:
                tls[slot]['x'][tl_t] = sx
                tls[slot]['y'][tl_t] = sy
                tls[slot]['z'][tl_t] = sz
                tls[slot]['state'][tl_t] = st
                tls[slot]['valid'][tl_t] = True
            sp = lend
          else:
            sp = _skip_wire_field(buf, sp, sub_end, swt)
      tl_t += 1
      pos = sub_end
    elif fn == 1 and wt == 1 and pos + 8 <= end:
      if n_ts < _MAX_T:
        ts_us[n_ts] = _ts_sec_to_i32_us(struct.unpack_from('<d', buf, pos)[0])
        n_ts += 1
      pos += 8
    elif fn == 1 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      while pos + 8 <= sub_end:
        if n_ts < _MAX_T:
          ts_us[n_ts] = _ts_sec_to_i32_us(struct.unpack_from('<d', buf, pos)[0])
          n_ts += 1
        pos += 8
      pos = sub_end
    elif fn == 4 and wt == 0:
      v, pos = _read_varint(buf, pos, end)
      ooi_ids.add(int(v & 0x7FFFFFFF))
    elif fn == 4 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      while pos < sub_end:
        v, pos = _read_varint(buf, pos, sub_end)
        ooi_ids.add(int(v & 0x7FFFFFFF))
    elif fn == 5 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      sid = bytes(buf[pos:sub_end]).decode('utf-8', errors='replace')
      pos = sub_end
    elif fn == 6 and wt == 0:
      v, pos = _read_varint(buf, pos, end)
      sdc_idx = int(v)
    elif fn == 10 and wt == 0:
      v, pos = _read_varint(buf, pos, end)
      cur_t = int(v)
    elif fn == 11 and wt == 2:
      ln, pos = _read_varint(buf, pos, end)
      sub_end = min(pos + ln, end)
      sp = pos
      while sp < sub_end:
        stag, sp = _read_varint(buf, sp, sub_end)
        sfn, swt = stag >> 3, stag & 7
        if sfn == 1 and swt == 0:
          v, sp = _read_varint(buf, sp, sub_end)
          ttp_set.add(int(v))
        else:
          sp = _skip_wire_field(buf, sp, sub_end, swt)
      pos = sub_end
    else:
      pos = _skip_wire_field(buf, pos, end, wt)

  n_tracks = len(tracks)
  if sdc_idx < 0 or sdc_idx >= n_tracks:
    sdc_idx = 0
  if cur_t < 0 or cur_t >= _MAX_T:
    cur_t = 10
  sdc_x0 = sdc_y0 = np.float32(0.0)
  if n_tracks > 0:
    if tracks[sdc_idx]['valid'][cur_t]:
      sdc_x0 = tracks[sdc_idx]['x'][cur_t]
      sdc_y0 = tracks[sdc_idx]['y'][cur_t]
    else:
      for t in range(_MAX_T):
        if tracks[sdc_idx]['valid'][t]:
          sdc_x0 = tracks[sdc_idx]['x'][t]
          sdc_y0 = tracks[sdc_idx]['y'][t]
          break

  if max_obj <= 0:
    chosen = []
  elif n_tracks <= max_obj:
    chosen = list(range(n_tracks))
  else:
    ord_list: list[tuple[float, int]] = []
    for i in range(n_tracks):
      if i == sdc_idx:
        continue
      d2 = 1e18
      if tracks[i]['valid'][cur_t]:
        dx = float(tracks[i]['x'][cur_t] - sdc_x0)
        dy = float(tracks[i]['y'][cur_t] - sdc_y0)
        d2 = dx * dx + dy * dy
      elif tracks[i]['any_valid']:
        for t in range(_MAX_T):
          if tracks[i]['valid'][t]:
            dx = float(tracks[i]['x'][t] - sdc_x0)
            dy = float(tracks[i]['y'][t] - sdc_y0)
            d2 = 1e8 + dx * dx + dy * dy
            break
      ord_list.append((d2, i))
    ord_list.sort()
    chosen = [sdc_idx] + [i for _, i in ord_list[: max(0, max_obj - 1)]]

  for f in feats:
    dx = f['px'] - sdc_x0
    dy = f['py'] - sdc_y0
    d2 = dx * dx + dy * dy
    not_nan = ~np.isnan(d2)
    f['min_dist2'] = float(np.min(d2[not_nan])) if np.any(not_nan) else float('inf')
  feats.sort(key=lambda f: (f['prio'], f['min_dist2'], f['order']))

  o_x = np.full((max_obj, _MAX_T), -1.0, dtype=np.float32)
  o_y = np.full((max_obj, _MAX_T), -1.0, dtype=np.float32)
  o_z = np.full((max_obj, _MAX_T), -1.0, dtype=np.float32)
  o_vx = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_vy = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_yaw = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_len = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_wid = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_hgt = np.zeros((max_obj, _MAX_T), dtype=np.float32)
  o_valid = np.zeros((max_obj, _MAX_T), dtype=np.bool_)
  o_ts = np.broadcast_to(ts_us[None, :], (max_obj, _MAX_T)).copy()

  m_ids = np.full(max_obj, -1, dtype=np.int32)
  m_types = np.zeros(max_obj, dtype=np.int32)
  m_is_sdc = np.zeros(max_obj, dtype=np.bool_)
  m_is_mod = np.zeros(max_obj, dtype=np.bool_)
  m_is_val = np.zeros(max_obj, dtype=np.bool_)
  m_ooi = np.zeros(max_obj, dtype=np.bool_)

  for slot, ti in enumerate(chosen):
    tr = tracks[ti]
    m_ids[slot] = tr['id']
    m_types[slot] = tr['type']
    m_is_sdc[slot] = ti == sdc_idx
    m_is_mod[slot] = ti in ttp_set
    m_is_val[slot] = tr['any_valid']
    m_ooi[slot] = tr['id'] in ooi_ids
    v = tr['valid']
    if np.any(v):
      o_len[slot, :] = np.float32(np.sum(tr['len'][v], dtype=np.float32) / np.float32(np.sum(v)))
      o_wid[slot, :] = np.float32(np.sum(tr['wid'][v], dtype=np.float32) / np.float32(np.sum(v)))
      o_hgt[slot, :] = np.float32(np.sum(tr['hgt'][v], dtype=np.float32) / np.float32(np.sum(v)))
    o_x[slot] = tr['x']
    o_y[slot] = tr['y']
    o_z[slot] = tr['z']
    o_vx[slot] = tr['vx']
    o_vy[slot] = tr['vy']
    o_yaw[slot] = tr['yaw']
    o_valid[slot] = v

  rg_x = np.zeros(max_rg, dtype=np.float32)
  rg_y = np.zeros(max_rg, dtype=np.float32)
  rg_z = np.zeros(max_rg, dtype=np.float32)
  rg_dx = np.zeros(max_rg, dtype=np.float32)
  rg_dy = np.zeros(max_rg, dtype=np.float32)
  rg_dz = np.zeros(max_rg, dtype=np.float32)
  rg_type = np.full(max_rg, -1, dtype=np.int32)
  rg_id = np.full(max_rg, -1, dtype=np.int32)
  rg_valid = np.zeros(max_rg, dtype=np.bool_)

  rg_cur = 0
  for f in feats:
    if rg_cur >= max_rg:
      break
    cnt = len(f['px'])
    rem = max_rg - rg_cur
    step = 1
    if cnt > rem:
      if rem < 2:
        break
      step = (cnt + rem - 1) // rem
    sub_x = f['px'][::step][:rem]
    sub_y = f['py'][::step][:rem]
    sub_z = f['pz'][::step][:rem]
    w = len(sub_x)
    if w <= 0:
      continue
    sl = slice(rg_cur, rg_cur + w)
    rg_x[sl] = sub_x
    rg_y[sl] = sub_y
    rg_z[sl] = sub_z
    rg_type[sl] = f['wm_type']
    rg_id[sl] = f['id']
    rg_valid[sl] = True
    if w >= 2:
      ddx = sub_x[1:] - sub_x[:-1]
      ddy = sub_y[1:] - sub_y[:-1]
      ddz = sub_z[1:] - sub_z[:-1]
      nrm = np.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
      ok = nrm > np.float32(1e-6)
      rg_dx[rg_cur : rg_cur + w - 1] = np.where(ok, ddx / np.where(ok, nrm, np.float32(1.0)), np.float32(0.0))
      rg_dy[rg_cur : rg_cur + w - 1] = np.where(ok, ddy / np.where(ok, nrm, np.float32(1.0)), np.float32(0.0))
      rg_dz[rg_cur : rg_cur + w - 1] = np.where(ok, ddz / np.where(ok, nrm, np.float32(1.0)), np.float32(0.0))
      rg_dx[rg_cur + w - 1] = rg_dx[rg_cur + w - 2]
      rg_dy[rg_cur + w - 1] = rg_dy[rg_cur + w - 2]
      rg_dz[rg_cur + w - 1] = rg_dz[rg_cur + w - 2]
    rg_cur += w

  tl_x = np.zeros((max_tl, _MAX_T), dtype=np.float32)
  tl_y = np.zeros((max_tl, _MAX_T), dtype=np.float32)
  tl_z = np.zeros((max_tl, _MAX_T), dtype=np.float32)
  tl_state = np.zeros((max_tl, _MAX_T), dtype=np.int32)
  tl_id = np.full((max_tl, _MAX_T), -1, dtype=np.int32)
  tl_valid = np.zeros((max_tl, _MAX_T), dtype=np.bool_)
  for i, tl in enumerate(tls[:max_tl]):
    tl_x[i] = tl['x']
    tl_y[i] = tl['y']
    tl_z[i] = tl['z']
    tl_state[i] = tl['state']
    tl_valid[i] = tl['valid']
    tl_id[i] = np.where(tl['valid'], np.int32(tl['lane_id']), np.int32(-1))

  if num_paths > 0 and pts_per_path > 0:
    p_x = np.full((num_paths, pts_per_path), -1.0, dtype=np.float32)
    p_y = np.full((num_paths, pts_per_path), -1.0, dtype=np.float32)
    p_z = np.full((num_paths, pts_per_path), -1.0, dtype=np.float32)
    p_id = np.full((num_paths, pts_per_path), -1, dtype=np.int32)
    p_valid = np.zeros((num_paths, pts_per_path), dtype=np.bool_)
    p_arc = np.full((num_paths, pts_per_path), -1.0, dtype=np.float32)
    p_on_route = np.zeros((num_paths, 1), dtype=np.bool_)
    if n_tracks > 0:
      sdc = tracks[sdc_idx]
      p_cur = 0
      arc = np.float32(0.0)
      has_prev = False
      px_prev = py_prev = pz_prev = np.float32(0.0)
      for t in range(_MAX_T):
        if p_cur >= pts_per_path:
          break
        if not sdc['valid'][t]:
          continue
        cx, cy, cz = sdc['x'][t], sdc['y'][t], sdc['z'][t]
        if has_prev:
          dx = np.float32(cx - px_prev)
          dy = np.float32(cy - py_prev)
          dz = np.float32(cz - pz_prev)
          seg = np.float32(math.sqrt(float(np.float32(dx * dx + dy * dy))))
          seg_f = float(seg)
          if math.isnan(seg_f):
            n_sub = 1
          elif seg_f > 3.5:
            n_sub = 8
          else:
            n_sub = max(1, min(8, math.ceil(float(np.float32(seg / np.float32(0.5))))))
          step_arc = np.float32(seg / np.float32(n_sub))
          for s_i in range(1, n_sub + 1):
            if p_cur >= pts_per_path:
              break
            a = np.float32(np.float32(s_i) / np.float32(n_sub))
            arc = np.float32(arc + step_arc)
            p_x[0, p_cur] = np.float32(px_prev + a * dx)
            p_y[0, p_cur] = np.float32(py_prev + a * dy)
            p_z[0, p_cur] = np.float32(pz_prev + a * dz)
            p_id[0, p_cur] = 1
            p_valid[0, p_cur] = True
            p_arc[0, p_cur] = arc
            p_cur += 1
        else:
          p_x[0, p_cur] = cx
          p_y[0, p_cur] = cy
          p_z[0, p_cur] = cz
          p_id[0, p_cur] = 1
          p_valid[0, p_cur] = True
          p_arc[0, p_cur] = np.float32(0.0)
          p_on_route[0, 0] = True
          p_cur += 1
          has_prev = True
        px_prev, py_prev, pz_prev = cx, cy, cz

      p_idx = 1
      for f in feats:
        if p_idx >= num_paths:
          break
        if f['wm_type'] < 1 or f['wm_type'] > 3 or len(f['px']) < 2:
          continue
        n_cp = min(len(f['px']), pts_per_path)
        l_arc = np.float32(0.0)
        for k in range(n_cp):
          if k > 0:
            dx = np.float32(f['px'][k] - f['px'][k - 1])
            dy = np.float32(f['py'][k] - f['py'][k - 1])
            l_arc = np.float32(l_arc + np.float32(math.sqrt(float(np.float32(dx * dx + dy * dy)))))
          p_x[p_idx, k] = f['px'][k]
          p_y[p_idx, k] = f['py'][k]
          p_z[p_idx, k] = f['pz'][k]
          p_id[p_idx, k] = f['id']
          p_valid[p_idx, k] = True
          p_arc[p_idx, k] = l_arc
        p_idx += 1
    p_arrs: list[np.ndarray | None] = [p_x, p_y, p_z, p_id, p_valid, p_arc, p_on_route]
  else:
    p_arrs = [None] * 7

  arrs: list[np.ndarray | None] = [
      o_x, o_y, o_z, o_vx, o_vy, o_yaw, o_len, o_wid, o_hgt, o_valid, o_ts,
      m_ids, m_types, m_is_sdc, m_is_mod, m_is_val, m_ooi,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_type, rg_id, rg_valid,
      tl_x, tl_y, tl_z, tl_state, tl_id, tl_valid,
      *p_arrs,
  ]
  return arrs, sid


@functools.lru_cache(maxsize=32)
def _make_gpu_unpack_fn(
    batch_shape: tuple[int, ...],
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
):
  eff_np = num_paths if include_sdc_paths else 0
  eff_pp = pts_per_path if include_sdc_paths else 0

  @jax.jit
  def _unpack(
      slab_f32: jax.Array, slab_i32: jax.Array, slab_u8: jax.Array
  ) -> simulator_state.SimulatorState:
    arrs = _ck.unpack_scenario_batch_cuda(
        slab_f32,
        slab_i32,
        slab_u8,
        batch_shape=batch_shape,
        max_obj=max_obj,
        max_rg=max_rg,
        max_tl=max_tl,
        num_paths=eff_np,
        pts_per_path=eff_pp,
    )
    log_traj = object_state.Trajectory(
        x=arrs[0],
        y=arrs[1],
        z=arrs[2],
        vel_x=arrs[3],
        vel_y=arrs[4],
        yaw=arrs[5],
        length=arrs[6],
        width=arrs[7],
        height=arrs[8],
        valid=arrs[9],
        timestamp_micros=arrs[10],
    )
    sim_arrs = _ck.reset_sim_traj_cuda(
        arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], arrs[5],
        arrs[9], arrs[10], arrs[6], arrs[7], arrs[8],
        init_steps=1,
        zero_fill=True,
    )
    sim_traj = object_state.Trajectory(
        x=sim_arrs[0],
        y=sim_arrs[1],
        z=sim_arrs[2],
        vel_x=sim_arrs[3],
        vel_y=sim_arrs[4],
        yaw=sim_arrs[5],
        valid=sim_arrs[6],
        timestamp_micros=sim_arrs[7],
        length=sim_arrs[8],
        width=sim_arrs[9],
        height=sim_arrs[10],
    )
    meta = object_state.ObjectMetadata(
        ids=arrs[11],
        object_types=arrs[12],
        is_sdc=arrs[13],
        is_modeled=arrs[14],
        is_valid=arrs[15],
        objects_of_interest=arrs[16],
        is_controlled=jnp.zeros_like(arrs[13]),
    )
    rg = roadgraph.RoadgraphPoints(
        x=arrs[17],
        y=arrs[18],
        z=arrs[19],
        dir_x=arrs[20],
        dir_y=arrs[21],
        dir_z=arrs[22],
        types=arrs[23],
        ids=arrs[24],
        valid=arrs[25],
    )
    tl = traffic_lights.TrafficLights(
        x=arrs[26],
        y=arrs[27],
        z=arrs[28],
        state=arrs[29],
        lane_ids=arrs[30],
        valid=arrs[31],
    )
    paths = (
        route.Paths(
            x=arrs[32],
            y=arrs[33],
            z=arrs[34],
            ids=arrs[35],
            valid=arrs[36],
            arc_length=arrs[37],
            on_route=arrs[38],
        )
        if include_sdc_paths
        else None
    )
    return simulator_state.SimulatorState(
        timestep=jnp.zeros(batch_shape, dtype=jnp.int32),
        roadgraph_points=rg,
        sim_trajectory=sim_traj,
        log_trajectory=log_traj,
        log_traffic_light=tl,
        object_metadata=meta,
        sdc_paths=paths,
    )

  return _unpack


_STATIC_ZERO_CACHE: dict[tuple[tuple[int, ...], Any, Any], jax.Array] = {}
_RAW_DLPACK_TO_BUF: Any = None
_RAW_DLPACK_CHECKED: bool = False


def _get_raw_dlpack_to_buf() -> Any:
  global _RAW_DLPACK_TO_BUF, _RAW_DLPACK_CHECKED
  if not _RAW_DLPACK_CHECKED:
    _RAW_DLPACK_CHECKED = True
    try:
      from jax._src.lib import _jax as _jax_lib  # type: ignore[import-not-found]

      _RAW_DLPACK_TO_BUF = getattr(
          _jax_lib, 'dlpack_managed_tensor_to_buffer', None
      )
    except Exception:  # noqa: BLE001
      _RAW_DLPACK_TO_BUF = None
  return _RAW_DLPACK_TO_BUF


def _get_static_zeros(
    shape: tuple[int, ...], dtype: Any, device: jax.Device | None
) -> jax.Array:
  key = (shape, dtype, device)
  arr = _STATIC_ZERO_CACHE.get(key)
  if arr is None:
    arr = jnp.zeros(shape, dtype=dtype)
    if device is not None:
      arr = jax.device_put(arr, device)
    if len(_STATIC_ZERO_CACHE) < 128:
      _STATIC_ZERO_CACHE[key] = arr
  return arr


def _wrap_host_array_for_device(
    arr: np.ndarray,
    device: jax.Device | None,
    is_cpu_dev: bool,
    cpu_dl_dev: jax.Device | None = None,
) -> jax.Array:
  """Wraps a C-contiguous 64B-aligned host ndarray zero-copy on CPU via DLPack."""
  if is_cpu_dev and arr.flags.c_contiguous and (arr.ctypes.data & 63) == 0:
    raw_fn = _get_raw_dlpack_to_buf()
    if raw_fn is not None and cpu_dl_dev is not None:
      try:
        return raw_fn(arr.__dlpack__(), cpu_dl_dev, None, False, 1, None)
      except Exception:  # noqa: BLE001, S110
        pass
    try:
      return _jdlpack.from_dlpack(arr, copy=False)
    except Exception:  # noqa: BLE001, S110
      pass
  if device is not None:
    return jax.device_put(arr, device)
  return jnp.asarray(arr)


def _build_sim_state_from_dense_host(
    bufs: Sequence[np.ndarray | None],
    batch_shape: tuple[int, ...],
    include_sdc_paths: bool,
    device: jax.Device | None = None,
) -> simulator_state.SimulatorState:
  """Converts 39 or 50 dense host arrays (leading flat B) into a SimulatorState."""
  is_cpu_dev = (
      device is not None and getattr(device, 'platform', '') == 'cpu'
  ) or (device is None and jax.default_backend() == 'cpu')
  cpu_dl_dev: jax.Device | None = None
  if is_cpu_dev:
    cpu_dl_dev = device if device is not None else jax.devices('cpu')[0]

  def _rs(arr: np.ndarray, tail: tuple[int, ...]) -> jax.Array:
    return _wrap_host_array_for_device(
        arr.reshape((*batch_shape, *tail)), device, is_cpu_dev, cpu_dl_dev
    )

  obj_tail = bufs[0].shape[1:]  # type: ignore[union-attr]
  m_tail = bufs[11].shape[1:]   # type: ignore[union-attr]
  rg_tail = bufs[17].shape[1:]  # type: ignore[union-attr]
  tl_tail = bufs[26].shape[1:]  # type: ignore[union-attr]

  log_traj = object_state.Trajectory(
      x=_rs(bufs[0], obj_tail),     # type: ignore[arg-type]
      y=_rs(bufs[1], obj_tail),     # type: ignore[arg-type]
      z=_rs(bufs[2], obj_tail),     # type: ignore[arg-type]
      vel_x=_rs(bufs[3], obj_tail), # type: ignore[arg-type]
      vel_y=_rs(bufs[4], obj_tail), # type: ignore[arg-type]
      yaw=_rs(bufs[5], obj_tail),   # type: ignore[arg-type]
      length=_rs(bufs[6], obj_tail),# type: ignore[arg-type]
      width=_rs(bufs[7], obj_tail), # type: ignore[arg-type]
      height=_rs(bufs[8], obj_tail),# type: ignore[arg-type]
      valid=_rs(bufs[9], obj_tail), # type: ignore[arg-type]
      timestamp_micros=_rs(bufs[10], obj_tail),  # type: ignore[arg-type]
  )
  if len(bufs) >= 50 and bufs[39] is not None:
    sim_traj = object_state.Trajectory(
        x=_rs(bufs[39], obj_tail),     # type: ignore[arg-type]
        y=_rs(bufs[40], obj_tail),     # type: ignore[arg-type]
        z=_rs(bufs[41], obj_tail),     # type: ignore[arg-type]
        vel_x=_rs(bufs[42], obj_tail), # type: ignore[arg-type]
        vel_y=_rs(bufs[43], obj_tail), # type: ignore[arg-type]
        yaw=_rs(bufs[44], obj_tail),   # type: ignore[arg-type]
        length=_rs(bufs[45], obj_tail),# type: ignore[arg-type]
        width=_rs(bufs[46], obj_tail), # type: ignore[arg-type]
        height=_rs(bufs[47], obj_tail),# type: ignore[arg-type]
        valid=_rs(bufs[48], obj_tail), # type: ignore[arg-type]
        timestamp_micros=_rs(bufs[49], obj_tail),  # type: ignore[arg-type]
    )
  else:
    sim_traj = jax.tree.map(
        lambda x: jnp.zeros_like(x).at[..., 0:1].set(x[..., 0:1]),
        log_traj,
    )
  meta = object_state.ObjectMetadata(
      ids=_rs(bufs[11], m_tail),                # type: ignore[arg-type]
      object_types=_rs(bufs[12], m_tail),       # type: ignore[arg-type]
      is_sdc=_rs(bufs[13], m_tail),             # type: ignore[arg-type]
      is_modeled=_rs(bufs[14], m_tail),         # type: ignore[arg-type]
      is_valid=_rs(bufs[15], m_tail),           # type: ignore[arg-type]
      objects_of_interest=_rs(bufs[16], m_tail),# type: ignore[arg-type]
      is_controlled=_get_static_zeros((*batch_shape, *m_tail), jnp.bool_, device),
  )
  rg = roadgraph.RoadgraphPoints(
      x=_rs(bufs[17], rg_tail),     # type: ignore[arg-type]
      y=_rs(bufs[18], rg_tail),     # type: ignore[arg-type]
      z=_rs(bufs[19], rg_tail),     # type: ignore[arg-type]
      dir_x=_rs(bufs[20], rg_tail), # type: ignore[arg-type]
      dir_y=_rs(bufs[21], rg_tail), # type: ignore[arg-type]
      dir_z=_rs(bufs[22], rg_tail), # type: ignore[arg-type]
      types=_rs(bufs[23], rg_tail), # type: ignore[arg-type]
      ids=_rs(bufs[24], rg_tail),   # type: ignore[arg-type]
      valid=_rs(bufs[25], rg_tail), # type: ignore[arg-type]
  )
  tl = traffic_lights.TrafficLights(
      x=_rs(bufs[26], tl_tail),     # type: ignore[arg-type]
      y=_rs(bufs[27], tl_tail),     # type: ignore[arg-type]
      z=_rs(bufs[28], tl_tail),     # type: ignore[arg-type]
      state=_rs(bufs[29], tl_tail), # type: ignore[arg-type]
      lane_ids=_rs(bufs[30], tl_tail), # type: ignore[arg-type]
      valid=_rs(bufs[31], tl_tail), # type: ignore[arg-type]
  )
  paths = None
  if include_sdc_paths and bufs[32] is not None:
    p_tail = bufs[32].shape[1:]
    pr_tail = bufs[38].shape[1:]  # type: ignore[union-attr]
    paths = route.Paths(
        x=_rs(bufs[32], p_tail),     # type: ignore[arg-type]
        y=_rs(bufs[33], p_tail),     # type: ignore[arg-type]
        z=_rs(bufs[34], p_tail),     # type: ignore[arg-type]
        ids=_rs(bufs[35], p_tail),   # type: ignore[arg-type]
        valid=_rs(bufs[36], p_tail), # type: ignore[arg-type]
        arc_length=_rs(bufs[37], p_tail),  # type: ignore[arg-type]
        on_route=_rs(bufs[38], pr_tail),   # type: ignore[arg-type]
    )
  return simulator_state.SimulatorState(
      timestep=_get_static_zeros(batch_shape, jnp.int32, device),
      roadgraph_points=rg,
      sim_trajectory=sim_traj,
      log_trajectory=log_traj,
      log_traffic_light=tl,
      object_metadata=meta,
      sdc_paths=paths,
  )


def _round_up_bucket(used: int, step: int) -> int:
  if used <= 0:
    return step
  return ((used + step - 1) // step) * step


def _alloc_compact_slabs(
    cap_f32: int, cap_i32: int, cap_u8: int, pin: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  if pin:
    pinned = _pinned_host.acquire_pinned_slabs(
        (cap_f32, cap_i32, cap_u8),
        (np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.uint8)),
    )
    if pinned is not None:
      return pinned
  return (
      np.empty((cap_f32,), dtype=np.float32),
      np.empty((cap_i32,), dtype=np.int32),
      np.empty((cap_u8,), dtype=np.uint8),
  )


def _resolve_scenario_workers(
    num_workers: int | str | None,
    hw: _hardware.HardwareProfile,
    is_gpu: bool,
) -> int:
  if (
      num_workers is not None
      and not _hardware.is_auto(num_workers)
      and not (isinstance(num_workers, int) and num_workers in (0, -1))
  ):
    return max(1, min(64, int(num_workers)))
  cores = max(1, int(hw.effective_cores))
  if HAS_C_SCENARIO_DECODER:
    # Single-phase lock-free C99 pread pthread pool (~10 MiB/worker); leave
    # generous headroom on shared multi-core hosts while saturating I/O.
    ram_cap = max(2, int(hw.available_ram_gib // 2))
    core_cap = max(1, int(cores * (0.75 if is_gpu else 0.65))) if cores >= 16 else cores
    return max(1, min(32, core_cap, ram_cap))
  return max(1, min(16, cores))


def _iter_compact_gpu_batches(
    paths: Sequence[str],
    *,
    batch_shape: tuple[int, ...],
    flat_b: int,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
    pad_last_batch: bool,
    drop_remainder: bool,
    return_scenario_ids: bool,
    max_scenarios: int | None,
    num_workers: int,
    prefetch_size: int,
    device: jax.Device,
) -> Iterator[tuple[simulator_state.SimulatorState, int, tuple[str, ...] | None]]:
  eff_np = num_paths if include_sdc_paths else 0
  eff_pp = pts_per_path if include_sdc_paths else 0
  unpack_fn = _make_gpu_unpack_fn(
      batch_shape, max_obj, max_rg, max_tl, include_sdc_paths, eff_np, eff_pp
  )

  # Adaptive initial slab capacity + bucket steps scaled to flat_b.
  f32_step = min(_F32_BUCKET_ELEMS, max(256 * 1024, flat_b * 32 * 1024))
  i32_step = min(_I32_BUCKET_ELEMS, max(64 * 1024, flat_b * 4 * 1024))
  u8_step = min(_U8_BUCKET_ELEMS, max(128 * 1024, flat_b * 16 * 1024))

  init_f32 = _round_up_bucket(max(f32_step, int(flat_b * 150_000)), f32_step)
  init_i32 = _round_up_bucket(max(i32_step, int(flat_b * 3_500)), i32_step)
  init_u8 = _round_up_bucket(max(u8_step, int(flat_b * 14_000)), u8_step)

  pin = _pinned_host.is_cuda_gpu_active([device])
  n_slots = max(2, min(3, prefetch_size + 1))
  slot_pool: queue.SimpleQueue[tuple[np.ndarray, np.ndarray, np.ndarray]] = (
      queue.SimpleQueue()
  )
  for _ in range(n_slots):
    slot_pool.put(_alloc_compact_slabs(init_f32, init_i32, init_u8, pin))

  q_decoded: queue.Queue[Any] = queue.Queue(maxsize=max(1, n_slots - 1))
  q_gpu: queue.Queue[Any] = queue.Queue(maxsize=1)
  q_empty_exc = queue.Empty
  q_full_exc = queue.Full
  stop_ev = threading.Event()
  sentinel = object()
  errors: list[BaseException] = []

  def _put_or_stop(q: queue.Queue[Any], val: Any) -> bool:
    while not stop_ev.is_set():
      try:
        q.put(val, timeout=0.05)
        return True
      except q_full_exc:
        continue
    return False

  def _get_or_stop(q: queue.Queue[Any]) -> Any:
    while not stop_ev.is_set():
      try:
        return q.get(timeout=0.05)
      except q_empty_exc:
        continue
    return sentinel

  def _decode_worker() -> None:
    reader = None
    try:
      reader = _womd_scenario_c.ScenarioReader(
          list(paths),
          int(max_obj),
          int(max_rg),
          int(max_tl),
          int(eff_np),
          int(eff_pp),
          int(num_workers),
          -1 if max_scenarios is None else int(max_scenarios),
      )
      while not stop_ev.is_set():
        slabs = _get_or_stop(slot_pool)
        if slabs is sentinel or stop_ev.is_set():
          break
        sf, si, su = slabs
        try:
          vc, uf, ui, uu, sids = reader.next_batch_compact(
              flat_b, sf, si, su, bool(pad_last_batch), bool(return_scenario_ids)
          )
        except BufferError as exc:
          msg = str(exc)
          if not msg.startswith('SLAB_TOO_SMALL:'):
            raise
          parts = [int(x) for x in msg.split(':', 1)[1].split(',')]
          vc, need_f, need_i, need_u = parts[0], parts[1], parts[2], parts[3]
          new_f = max(sf.shape[0], _round_up_bucket(int(need_f * 1.15) + 1024, f32_step))
          new_i = max(si.shape[0], _round_up_bucket(int(need_i * 1.15) + 1024, i32_step))
          new_u = max(su.shape[0], _round_up_bucket(int(need_u * 1.15) + 1024, u8_step))
          del sf, si, su, slabs
          sf, si, su = _alloc_compact_slabs(new_f, new_i, new_u, pin)
          slabs = (sf, si, su)
          uf, ui, uu = reader.repack_compact(sf, si, su)
          sids = reader.last_sids(vc) if return_scenario_ids else None
        if vc == 0:
          break
        if drop_remainder and vc < flat_b:
          break
        if not _put_or_stop(
            q_decoded,
            (slabs, vc, uf, ui, uu, tuple(sids) if sids is not None else None),
        ):
          break
    except BaseException as exc:  # noqa: BLE001
      errors.append(exc)
      stop_ev.set()
    finally:
      if reader is not None:
        reader.close()
      _put_or_stop(q_decoded, sentinel)

  def _h2d_unpack_worker() -> None:
    try:
      while not stop_ev.is_set():
        item = _get_or_stop(q_decoded)
        if item is sentinel or stop_ev.is_set():
          break
        slabs, vc, uf, ui, uu, sids = item
        sf, si, su = slabs
        bf = min(sf.shape[0], _round_up_bucket(uf, f32_step))
        bi = min(si.shape[0], _round_up_bucket(ui, i32_step))
        bu = min(su.shape[0], _round_up_bucket(uu, u8_step))
        # Async DMA from pinned slabs -> GPU, then immediately enqueue GPU
        # unpack so unpack overlaps with host sync; synchronize only the 3
        # compact device buffers before recycling the pinned host slab.
        df = jax.device_put(sf[:bf], device)
        di = jax.device_put(si[:bi], device)
        du = jax.device_put(su[:bu], device)
        if pad_last_batch or vc == flat_b:
          state = unpack_fn(df, di, du)
        else:
          tail_shape = _tail_batch_shape(batch_shape, vc)
          tail_unpack = _make_gpu_unpack_fn(
              tail_shape, max_obj, max_rg, max_tl, include_sdc_paths, eff_np, eff_pp
          )
          state = tail_unpack(df, di, du)
        df.block_until_ready()
        di.block_until_ready()
        du.block_until_ready()
        del df, di, du
        if not _put_or_stop(slot_pool, slabs):
          break
        if not _put_or_stop(q_gpu, (state, vc, sids)):
          break
    except BaseException as exc:  # noqa: BLE001
      errors.append(exc)
      stop_ev.set()
    finally:
      _put_or_stop(q_gpu, sentinel)

  t_dec = threading.Thread(target=_decode_worker, daemon=True)
  t_h2d = threading.Thread(target=_h2d_unpack_worker, daemon=True)
  t_dec.start()
  t_h2d.start()
  try:
    while True:
      item = _get_or_stop(q_gpu)
      if item is sentinel:
        break
      yield item
    if errors:
      raise errors[0]
  finally:
    stop_ev.set()
    # Unblock threads immediately if consumer exited early (e.g., break / close).
    for q in (q_gpu, q_decoded):
      while True:
        try:
          q.get_nowait()
        except q_empty_exc:
          break
    t_dec.join(timeout=5.0)
    t_h2d.join(timeout=5.0)


def _tail_batch_shape(batch_shape: tuple[int, ...], vc: int) -> tuple[int, ...]:
  """Computes a valid leading shape with product == ``vc`` for unpadded tails."""
  if len(batch_shape) <= 1:
    return (vc,)
  inner = math.prod(batch_shape[1:])
  if inner > 0 and vc % inner == 0:
    return (vc // inner, *batch_shape[1:])
  return (vc,)


def _dense_buffer_specs(
    flat_b: int,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
    include_sim_traj: bool = False,
) -> list[tuple[tuple[int, ...], Any] | None]:
  specs: list[tuple[tuple[int, ...], Any] | None] = [
      ((flat_b, max_obj, _MAX_T), np.float32),  # 0: x
      ((flat_b, max_obj, _MAX_T), np.float32),  # 1: y
      ((flat_b, max_obj, _MAX_T), np.float32),  # 2: z
      ((flat_b, max_obj, _MAX_T), np.float32),  # 3: vx
      ((flat_b, max_obj, _MAX_T), np.float32),  # 4: vy
      ((flat_b, max_obj, _MAX_T), np.float32),  # 5: yaw
      ((flat_b, max_obj, _MAX_T), np.float32),  # 6: len
      ((flat_b, max_obj, _MAX_T), np.float32),  # 7: wid
      ((flat_b, max_obj, _MAX_T), np.float32),  # 8: hgt
      ((flat_b, max_obj, _MAX_T), np.bool_),    # 9: valid
      ((flat_b, max_obj, _MAX_T), np.int32),    # 10: ts
      ((flat_b, max_obj), np.int32),            # 11: m_ids
      ((flat_b, max_obj), np.int32),            # 12: m_types
      ((flat_b, max_obj), np.bool_),            # 13: m_is_sdc
      ((flat_b, max_obj), np.bool_),            # 14: m_is_mod
      ((flat_b, max_obj), np.bool_),            # 15: m_is_val
      ((flat_b, max_obj), np.bool_),            # 16: m_ooi
      ((flat_b, max_rg), np.float32),           # 17: rg_x
      ((flat_b, max_rg), np.float32),           # 18: rg_y
      ((flat_b, max_rg), np.float32),           # 19: rg_z
      ((flat_b, max_rg), np.float32),           # 20: rg_dx
      ((flat_b, max_rg), np.float32),           # 21: rg_dy
      ((flat_b, max_rg), np.float32),           # 22: rg_dz
      ((flat_b, max_rg), np.int32),             # 23: rg_type
      ((flat_b, max_rg), np.int32),             # 24: rg_id
      ((flat_b, max_rg), np.bool_),             # 25: rg_valid
      ((flat_b, max_tl, _MAX_T), np.float32),   # 26: tl_x
      ((flat_b, max_tl, _MAX_T), np.float32),   # 27: tl_y
      ((flat_b, max_tl, _MAX_T), np.float32),   # 28: tl_z
      ((flat_b, max_tl, _MAX_T), np.int32),     # 29: tl_state
      ((flat_b, max_tl, _MAX_T), np.int32),     # 30: tl_id
      ((flat_b, max_tl, _MAX_T), np.bool_),     # 31: tl_valid
  ]
  if include_sdc_paths and num_paths > 0 and pts_per_path > 0:
    specs.extend([
        ((flat_b, num_paths, pts_per_path), np.float32),
        ((flat_b, num_paths, pts_per_path), np.float32),
        ((flat_b, num_paths, pts_per_path), np.float32),
        ((flat_b, num_paths, pts_per_path), np.int32),
        ((flat_b, num_paths, pts_per_path), np.bool_),
        ((flat_b, num_paths, pts_per_path), np.float32),
        ((flat_b, num_paths, 1), np.bool_),
    ])
  else:
    specs.extend([None] * 7)
  if include_sim_traj:
    specs.extend(specs[:11])
  return specs


_SLAB_POOL_CONFIGURED = False


def _ensure_slab_pool_configured() -> None:
  global _SLAB_POOL_CONFIGURED
  if _SLAB_POOL_CONFIGURED or not HAS_C_SCENARIO_DECODER:
    return
  _SLAB_POOL_CONFIGURED = True
  set_lim = getattr(_womd_scenario_c, 'set_aligned_slab_pool_limit', None)
  clear_fn = getattr(_womd_scenario_c, 'clear_aligned_slab_pool', None)
  if clear_fn is not None:
    atexit.register(clear_fn)
  if set_lim is None:
    return
  override = os.environ.get('WAYMAX_SLAB_POOL_MIB', '').strip()
  limit_mib: int | None = None
  if override:
    try:
      limit_mib = max(0, int(override))
    except ValueError:
      limit_mib = None
  if limit_mib is None:
    try:
      avail_gib = float(_hardware.detect_hardware().available_ram_gib)
    except Exception:  # noqa: BLE001
      avail_gib = 16.0
    # Cap recycled host slab cache to ~4% of available RAM (64..768 MiB).
    limit_mib = min(768, max(64, int(avail_gib * 1024.0 * 0.04)))
  set_lim(limit_mib * (1024 * 1024))


def _alloc_dense_host_buffers(
    flat_b: int,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
    *,
    include_sim_traj: bool = False,
) -> list[np.ndarray | None]:
  _ensure_slab_pool_configured()
  specs = _dense_buffer_specs(
      flat_b,
      max_obj,
      max_rg,
      max_tl,
      include_sdc_paths,
      num_paths,
      pts_per_path,
      include_sim_traj=include_sim_traj,
  )
  alloc_fn = (
      getattr(_womd_scenario_c, 'alloc_aligned_slab', None)
      if HAS_C_SCENARIO_DECODER
      else None
  )
  if alloc_fn is not None:
    offsets: list[int] = []
    cur = 0
    for sp in specs:
      if sp is None:
        offsets.append(-1)
        continue
      shape, dt = sp
      nbytes = math.prod(shape) * np.dtype(dt).itemsize
      cur = (cur + 63) & ~63
      offsets.append(cur)
      cur += nbytes
    total_bytes = max(64, (cur + 63) & ~63)
    slab = alloc_fn(total_bytes)
    raw = np.frombuffer(slab, dtype=np.uint8)
    bufs: list[np.ndarray | None] = []
    for sp, off in zip(specs, offsets):
      if sp is None:
        bufs.append(None)
      else:
        shape, dt = sp
        nbytes = math.prod(shape) * np.dtype(dt).itemsize
        bufs.append(raw[off : off + nbytes].view(dt).reshape(shape))
    return bufs
  return [
      np.empty(sp[0], dtype=sp[1]) if sp is not None else None for sp in specs
  ]


def _pad_tail_dense_bufs(
    bufs: Sequence[np.ndarray | None],
    start: int,
    sub_vc: int,
    flat_b: int,
) -> list[np.ndarray | None]:
  """Pads a short trailing slice ``[start:start+sub_vc]`` up to ``flat_b``."""
  out: list[np.ndarray | None] = []
  for arr in bufs:
    if arr is None:
      out.append(None)
      continue
    dst = np.empty((flat_b, *arr.shape[1:]), dtype=arr.dtype)
    dst[:sub_vc] = arr[start : start + sub_vc]
    dst[sub_vc:] = arr[start + sub_vc - 1 : start + sub_vc]
    out.append(dst)
  return out


def _iter_dense_c_batches(
    paths: Sequence[str],
    *,
    batch_shape: tuple[int, ...],
    flat_b: int,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
    pad_last_batch: bool,
    drop_remainder: bool,
    return_scenario_ids: bool,
    max_scenarios: int | None,
    num_workers: int,
    device: jax.Device | None,
) -> Iterator[tuple[simulator_state.SimulatorState, int, tuple[str, ...] | None]]:
  eff_np = num_paths if include_sdc_paths else 0
  eff_pp = pts_per_path if include_sdc_paths else 0
  has_aligned_slab = hasattr(_womd_scenario_c, 'alloc_aligned_slab')
  # Super-batch small CPU batch sizes (e.g., B=4 or B=16) so all C worker
  # threads run at full parallel efficiency, then yield zero-copy aligned
  # flat_b slices from a 1-deep background prefetcher.
  target_super = max(flat_b, min(64, ((64 + flat_b - 1) // flat_b) * flat_b))
  if max_scenarios is not None and max_scenarios > 0:
    target_super = min(
        target_super,
        max(flat_b, ((max_scenarios + flat_b - 1) // flat_b) * flat_b),
    )
  use_prefetch = target_super > flat_b or (
      max_scenarios is None or max_scenarios > flat_b
  )

  if not use_prefetch:
    reader = _womd_scenario_c.ScenarioReader(
        list(paths),
        int(max_obj),
        int(max_rg),
        int(max_tl),
        int(eff_np),
        int(eff_pp),
        int(num_workers),
        -1 if max_scenarios is None else int(max_scenarios),
    )
    try:
      while True:
        bufs = _alloc_dense_host_buffers(
            flat_b,
            max_obj,
            max_rg,
            max_tl,
            include_sdc_paths,
            eff_np,
            eff_pp,
            include_sim_traj=has_aligned_slab,
        )
        vc, sids = reader.next_batch_dense(
            flat_b, bufs, bool(pad_last_batch), bool(return_scenario_ids)
        )
        if vc == 0:
          break
        if drop_remainder and vc < flat_b:
          break
        if pad_last_batch or vc == flat_b:
          use_bufs = bufs
          out_shape = batch_shape
        else:
          use_bufs = [b[:vc] if b is not None else None for b in bufs]
          out_shape = _tail_batch_shape(batch_shape, vc)
        state = _build_sim_state_from_dense_host(
            use_bufs, out_shape, include_sdc_paths, device=device
        )
        yield state, vc, tuple(sids) if sids is not None else None
    finally:
      reader.close()
    return

  q_ready: queue.Queue[Any] = queue.Queue(maxsize=2)
  q_empty_exc = queue.Empty
  q_full_exc = queue.Full
  stop_ev = threading.Event()
  sentinel = object()
  errors: list[BaseException] = []

  def _put_or_stop(val: Any) -> bool:
    while not stop_ev.is_set():
      try:
        q_ready.put(val, timeout=0.05)
        return True
      except q_full_exc:
        continue
    return False

  def _get_or_stop() -> Any:
    while not stop_ev.is_set():
      try:
        return q_ready.get(timeout=0.05)
      except q_empty_exc:
        continue
    return sentinel

  def _producer() -> None:
    reader = None
    try:
      reader = _womd_scenario_c.ScenarioReader(
          list(paths),
          int(max_obj),
          int(max_rg),
          int(max_tl),
          int(eff_np),
          int(eff_pp),
          int(num_workers),
          -1 if max_scenarios is None else int(max_scenarios),
      )
      pad_c = bool(pad_last_batch and target_super == flat_b)
      while not stop_ev.is_set():
        bufs = _alloc_dense_host_buffers(
            target_super,
            max_obj,
            max_rg,
            max_tl,
            include_sdc_paths,
            eff_np,
            eff_pp,
            include_sim_traj=has_aligned_slab,
        )
        vc, sids = reader.next_batch_dense(
            target_super, bufs, pad_c, bool(return_scenario_ids)
        )
        if vc == 0:
          break
        if not _put_or_stop((bufs, vc, sids, pad_c)):
          break
        if vc < target_super:
          break
    except BaseException as exc:  # noqa: BLE001
      errors.append(exc)
      stop_ev.set()
    finally:
      if reader is not None:
        reader.close()
      _put_or_stop(sentinel)

  t_prod = threading.Thread(target=_producer, daemon=True)
  t_prod.start()
  try:
    while True:
      item = _get_or_stop()
      if item is sentinel:
        break
      bufs, vc, sids, was_padded = item
      if target_super == flat_b:
        if drop_remainder and vc < flat_b:
          break
        if was_padded or vc == flat_b:
          use_bufs = bufs
          out_shape = batch_shape
        else:
          use_bufs = [b[:vc] if b is not None else None for b in bufs]
          out_shape = _tail_batch_shape(batch_shape, vc)
        state = _build_sim_state_from_dense_host(
            use_bufs, out_shape, include_sdc_paths, device=device
        )
        yield state, vc, tuple(sids) if sids is not None else None
        continue

      off = 0
      while off < vc:
        sub_vc = min(flat_b, vc - off)
        if drop_remainder and sub_vc < flat_b:
          break
        if sub_vc == flat_b:
          use_bufs = [
              b[off : off + flat_b] if b is not None else None for b in bufs
          ]
          out_shape = batch_shape
        elif pad_last_batch:
          use_bufs = _pad_tail_dense_bufs(bufs, off, sub_vc, flat_b)
          out_shape = batch_shape
        else:
          use_bufs = [
              b[off : off + sub_vc] if b is not None else None for b in bufs
          ]
          out_shape = _tail_batch_shape(batch_shape, sub_vc)
        sub_sids = (
            tuple(sids[off : off + sub_vc]) if sids is not None else None
        )
        state = _build_sim_state_from_dense_host(
            use_bufs, out_shape, include_sdc_paths, device=device
        )
        yield state, sub_vc, sub_sids
        off += sub_vc
    if errors:
      raise errors[0]
  finally:
    stop_ev.set()
    while True:
      try:
        q_ready.get_nowait()
      except q_empty_exc:
        break
    t_prod.join(timeout=5.0)


def _iter_python_fallback_batches(
    paths: Sequence[str],
    *,
    batch_shape: tuple[int, ...],
    flat_b: int,
    max_obj: int,
    max_rg: int,
    max_tl: int,
    include_sdc_paths: bool,
    num_paths: int,
    pts_per_path: int,
    pad_last_batch: bool,
    drop_remainder: bool,
    return_scenario_ids: bool,
    max_scenarios: int | None,
    device: jax.Device | None,
) -> Iterator[tuple[simulator_state.SimulatorState, int, tuple[str, ...] | None]]:
  eff_np = num_paths if include_sdc_paths else 0
  eff_pp = pts_per_path if include_sdc_paths else 0
  emitted = 0
  batch_arrs: list[list[np.ndarray | None]] = []
  batch_sids: list[str] = []

  def _flush() -> tuple[simulator_state.SimulatorState, int, tuple[str, ...] | None]:
    vc = len(batch_arrs)
    items = list(batch_arrs)
    if pad_last_batch and vc < flat_b:
      items.extend([items[-1]] * (flat_b - vc))
    stacked: list[np.ndarray | None] = []
    for k in range(39):
      if items[0][k] is None:
        stacked.append(None)
      else:
        stacked.append(np.stack([it[k] for it in items], axis=0))  # type: ignore[arg-type]
    out_shape = (
        batch_shape
        if (pad_last_batch or vc == flat_b)
        else _tail_batch_shape(batch_shape, vc)
    )
    state = _build_sim_state_from_dense_host(
        stacked, out_shape, include_sdc_paths, device=device
    )
    sids_out = tuple(batch_sids) if return_scenario_ids else None
    batch_arrs.clear()
    batch_sids.clear()
    return state, vc, sids_out

  for emitted, payload in enumerate(tfrecord.iter_tfrecord_bytes(paths)):
    if max_scenarios is not None and emitted >= max_scenarios:
      break
    arrs, sid = _decode_scenario_py(
        payload, max_obj, max_rg, max_tl, eff_np, eff_pp
    )
    batch_arrs.append(arrs)
    batch_sids.append(sid)
    if len(batch_arrs) == flat_b:
      yield _flush()

  if batch_arrs and not drop_remainder:
    yield _flush()


def iter_scenario_batches(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    batch_dims: tuple[int | str, ...] | str = 'auto',
    data_format: _config.DataFormat | str = _config.DataFormat.AUTO,
    max_num_objects: int = 128,
    max_num_rg_points: int = 30000,
    max_num_tls: int = 16,
    include_sdc_paths: bool = True,
    num_paths: int = 10,
    num_points_per_path: int = 300,
    pad_last_batch: bool = True,
    drop_remainder: bool = False,
    return_scenario_ids: bool = False,
    max_scenarios: int | None = None,
    num_workers: int | str | None = 'auto',
    prefetch_size: int | str | None = 'auto',
    repeat: int | None = 1,
    distributed: bool = False,
) -> Iterator[tuple[simulator_state.SimulatorState, int, tuple[str, ...] | None]]:
  """Iterates over WOMD ``Scenario`` or ``tf.train.Example`` batches cleanly.

  Yields ``(state, valid_count, scenario_ids)`` triples where:
    - ``state`` is a standard Waymax ``SimulatorState`` with leading shape
      ``batch_dims`` (supporting e.g. ``()``, ``(512,)``, or ``(512, 1)``).
    - ``valid_count`` is the number of real (unpadded) scenarios in the batch.
    - ``scenario_ids`` is a ``tuple[str, ...]`` of length ``valid_count`` when
      ``return_scenario_ids=True``, else ``None``.
  """
  paths = resolve_scenario_paths(path)
  if not paths:
    return

  hw = _hardware.detect_hardware(use_cache=True)
  resolved_batch_dims = _hardware.resolve_batch_dims(
      batch_dims,
      hardware=hw,
      distributed=distributed,
      max_num_objects=max_num_objects,
      max_num_rg_points=max_num_rg_points,
      include_sdc_paths=include_sdc_paths,
      num_paths=num_paths if include_sdc_paths else None,
      num_points_per_path=num_points_per_path if include_sdc_paths else None,
  )
  flat_b = math.prod(resolved_batch_dims) if resolved_batch_dims else 1

  fmt = _normalize_data_format(data_format, paths)
  if fmt == _config.DataFormat.TFRECORD:
    # Delegate tf.train.Example streams to the standard zero-TF dataloader.
    from waymax.dataloader import womd_dataloader

    # Preserve all resolved paths (including explicit file lists, globs, dirs).
    if isinstance(path, (str, os.PathLike)) and (
        len(paths) == 1 or '@' in os.path.basename(os.fspath(path))
    ):
      cfg_path: Any = os.fspath(path)
    else:
      cfg_path = tuple(paths) if len(paths) > 1 else paths[0]
    cfg = _config.DatasetConfig(
        path=cfg_path,
        data_format=_config.DataFormat.TFRECORD,
        repeat=repeat,
        batch_dims=resolved_batch_dims,
        include_sdc_paths=include_sdc_paths,
        aggregate_timesteps=True,
        max_num_rg_points=max_num_rg_points,
        max_num_objects=max_num_objects,
        num_paths=num_paths if include_sdc_paths else None,
        num_points_per_path=num_points_per_path if include_sdc_paths else None,
        drop_remainder=drop_remainder,
        distributed=distributed,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
    )
    emitted = 0
    for st in womd_dataloader.simulator_state_generator(cfg):
      b_cur = math.prod(st.shape) if st.shape else 1
      if max_scenarios is not None:
        rem = max_scenarios - emitted
        if rem <= 0:
          break
        vc = min(b_cur, rem)
      else:
        vc = b_cur
      emitted += vc
      yield st, vc, None
    return

  # Multi-host JAX process sharding (matches dataloader_utils).
  proc_count = jax.process_count()
  proc_index = jax.process_index()
  if proc_count > 1:
    paths = paths[proc_index::proc_count]
    if not paths:
      return

  devices = jax.devices()
  active_dev = devices[0] if devices else None
  is_cuda = bool(active_dev is not None and _ck.is_available() and not distributed)
  eff_workers = _resolve_scenario_workers(num_workers, hw, is_gpu=is_cuda)
  eff_prefetch = _hardware.resolve_prefetch_size(
      prefetch_size, hardware=hw, batch_dims=resolved_batch_dims
  )

  n_repeats = None if repeat is None else max(0, int(repeat))
  ep = 0
  total_emitted = 0
  while n_repeats is None or ep < n_repeats:
    rem_max = None if max_scenarios is None else max(0, max_scenarios - total_emitted)
    if rem_max == 0:
      break
    ep += 1
    if HAS_C_SCENARIO_DECODER and is_cuda and active_dev is not None:
      gen = _iter_compact_gpu_batches(
          paths,
          batch_shape=resolved_batch_dims,
          flat_b=flat_b,
          max_obj=max_num_objects,
          max_rg=max_num_rg_points,
          max_tl=max_num_tls,
          include_sdc_paths=include_sdc_paths,
          num_paths=num_paths,
          pts_per_path=num_points_per_path,
          pad_last_batch=pad_last_batch,
          drop_remainder=drop_remainder,
          return_scenario_ids=return_scenario_ids,
          max_scenarios=rem_max,
          num_workers=eff_workers,
          prefetch_size=eff_prefetch,
          device=active_dev,
      )
    elif HAS_C_SCENARIO_DECODER:
      gen = _iter_dense_c_batches(
          paths,
          batch_shape=resolved_batch_dims,
          flat_b=flat_b,
          max_obj=max_num_objects,
          max_rg=max_num_rg_points,
          max_tl=max_num_tls,
          include_sdc_paths=include_sdc_paths,
          num_paths=num_paths,
          pts_per_path=num_points_per_path,
          pad_last_batch=pad_last_batch,
          drop_remainder=drop_remainder,
          return_scenario_ids=return_scenario_ids,
          max_scenarios=rem_max,
          num_workers=eff_workers,
          device=active_dev if not distributed else None,
      )
    else:
      gen = _iter_python_fallback_batches(
          paths,
          batch_shape=resolved_batch_dims,
          flat_b=flat_b,
          max_obj=max_num_objects,
          max_rg=max_num_rg_points,
          max_tl=max_num_tls,
          include_sdc_paths=include_sdc_paths,
          num_paths=num_paths,
          pts_per_path=num_points_per_path,
          pad_last_batch=pad_last_batch,
          drop_remainder=drop_remainder,
          return_scenario_ids=return_scenario_ids,
          max_scenarios=rem_max,
          device=active_dev if not distributed else None,
      )
    yielded_any = False
    for item in gen:
      yielded_any = True
      total_emitted += item[1]
      yield item
    if not yielded_any:
      break

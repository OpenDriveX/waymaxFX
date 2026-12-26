# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (https://github.com/waymo-research/waymax/blob/main/LICENSE).

"""Comprehensive property-based regression tests for all mined waymaxFX bugs.

Uses the zero-dependency micro-framework in ``tests/_prop_testing.py`` (no
Hypothesis, PyTorch, or extra dependencies). Every CPU-testable bug in the
mined catalog is tagged explicitly with ``[WAYMAXFX-BUG-XX]`` and verified via
randomized multi-trial universal invariants with automatic counterexample
shrinking.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import gc
import importlib
import importlib.util
import io
import itertools
import math
import os
import queue
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import tomllib
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests._prop_testing import (
  booleans,
  composite,
  floats,
  forall,
  integers,
  lists,
  ndarrays,
  sampled_from,
)

import waymax
from waymax import _cpu_kernels as _cpuk
from waymax import _cuda_kernels as _ck
from waymax import agents, config, datatypes, dynamics, env, hardware, metrics, mode, rewards
from waymax import tracking as _tracking
from waymax.dataloader import (
  _pinned_host,
  dataloader_utils,
  proto_wire,
  tfrecord,
  womd_dataloader,
  womd_scenario,
  womd_utils,
)
from waymax.datatypes import pose2d as _pose2d
from waymax.datatypes import roadgraph as _rg_dt
from waymax.dynamics import abstract_dynamics as _abstract_dyn
from waymax.env import planning_agent_environment as _pae
from waymax.env import planning_agent_types as _pat
from waymax.env import session as _session
from waymax.env.wrappers import brax_wrapper, dm_env_wrapper
from waymax.metrics import imitation as _imitation_metrics
from waymax.metrics import metric_factory as _metric_factory
from waymax.metrics import overlap as _overlap_metrics
from waymax.metrics import roadgraph as _rg_metrics
from waymax.metrics import route as _route_metrics
from waymax.utils import geometry

_rollout = importlib.import_module('waymax.env.rollout')

_HAS_CUDA = _ck.is_available()
_IS_LINUX = sys.platform.startswith('linux')
_REPO_ROOT = Path(__file__).resolve().parent.parent

_ALL7_METRICS = (
    'offroad',
    'overlap',
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
)


# ---------------------------------------------------------------------------
# Section 0: Shared compact builders & FP64 reference oracles
# ---------------------------------------------------------------------------


def _make_compact_state(
    *,
    batch_shape: tuple[int, ...] = (),
    N: int = 4,
    T: int = 16,
    P: int = 32,
    M: int = 3,
    L: int = 16,
    seed: int = 0,
    include_paths: bool = True,
    is_sdc_override: np.ndarray | None = None,
    timestep_val: int = 5,
) -> datatypes.SimulatorState:
  """Builds a valid, compact synthetic SimulatorState for fast fuzzing."""
  rng = np.random.default_rng(seed)
  t_arr = np.arange(T, dtype=np.float32) * np.float32(0.1)
  shape_nt = (*batch_shape, N, T)
  shape_n = (*batch_shape, N)
  flat_b = math.prod(batch_shape) if batch_shape else 1

  x = np.zeros((flat_b, N, T), dtype=np.float32)
  y = np.zeros((flat_b, N, T), dtype=np.float32)
  z = np.zeros((flat_b, N, T), dtype=np.float32)
  vx = np.zeros((flat_b, N, T), dtype=np.float32)
  vy = np.zeros((flat_b, N, T), dtype=np.float32)
  yaw = np.zeros((flat_b, N, T), dtype=np.float32)
  length = np.full((flat_b, N, T), 4.5, dtype=np.float32)
  width = np.full((flat_b, N, T), 2.0, dtype=np.float32)
  height = np.full((flat_b, N, T), 1.6, dtype=np.float32)
  valid = np.ones((flat_b, N, T), dtype=np.bool_)
  ts = np.broadcast_to(
      (np.arange(T, dtype=np.int32) * 100_000)[None, None, :], (flat_b, N, T)
  ).copy()

  for b in range(flat_b):
    for n in range(N):
      v0 = float(rng.uniform(1.5, 10.0))
      th = float(rng.uniform(-0.2, 0.2))
      x0 = float(n * 8.0 + rng.uniform(-0.5, 0.5))
      y0 = float((n - 1) * 3.5 + b * 0.4)
      vx[b, n] = v0 * math.cos(th)
      vy[b, n] = v0 * math.sin(th)
      yaw[b, n] = th
      x[b, n] = x0 + vx[b, n] * t_arr
      y[b, n] = y0 + vy[b, n] * t_arr

  log_traj = datatypes.Trajectory(
      x=jnp.asarray(x.reshape(shape_nt)),
      y=jnp.asarray(y.reshape(shape_nt)),
      z=jnp.asarray(z.reshape(shape_nt)),
      vel_x=jnp.asarray(vx.reshape(shape_nt)),
      vel_y=jnp.asarray(vy.reshape(shape_nt)),
      yaw=jnp.asarray(yaw.reshape(shape_nt)),
      valid=jnp.asarray(valid.reshape(shape_nt)),
      timestamp_micros=jnp.asarray(ts.reshape(shape_nt)),
      length=jnp.asarray(length.reshape(shape_nt)),
      width=jnp.asarray(width.reshape(shape_nt)),
      height=jnp.asarray(height.reshape(shape_nt)),
  )
  sim_traj = jax.tree.map(lambda a: jnp.array(a, copy=True), log_traj)

  if is_sdc_override is not None:
    is_sdc_np = np.asarray(is_sdc_override, dtype=np.bool_).reshape(shape_n)
  else:
    is_sdc_np = np.zeros((flat_b, N), dtype=np.bool_)
    if N > 0:
      is_sdc_np[:, 0] = True
    is_sdc_np = is_sdc_np.reshape(shape_n)

  meta = datatypes.ObjectMetadata(
      ids=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), shape_n),
      object_types=jnp.ones(shape_n, dtype=jnp.int32),
      is_sdc=jnp.asarray(is_sdc_np),
      is_modeled=jnp.asarray(is_sdc_np),
      is_valid=jnp.ones(shape_n, dtype=jnp.bool_),
      objects_of_interest=jnp.asarray(is_sdc_np),
      is_controlled=jnp.zeros(shape_n, dtype=jnp.bool_),
  )

  rg_x = np.zeros((flat_b, P), dtype=np.float32)
  rg_y = np.zeros((flat_b, P), dtype=np.float32)
  rg_z = np.zeros((flat_b, P), dtype=np.float32)
  rg_dx = np.zeros((flat_b, P), dtype=np.float32)
  rg_dy = np.zeros((flat_b, P), dtype=np.float32)
  rg_dz = np.zeros((flat_b, P), dtype=np.float32)
  rg_ids = np.full((flat_b, P), -1, dtype=np.int32)
  rg_types = np.full((flat_b, P), -1, dtype=np.int32)
  rg_valid = np.zeros((flat_b, P), dtype=np.bool_)
  if P >= 4:
    half = P // 2
    xs1 = np.linspace(-10.0, 120.0, half, dtype=np.float32)
    rg_x[:, :half] = xs1
    rg_y[:, :half] = -10.0
    rg_dx[:, :half] = 1.0
    rg_ids[:, :half] = 100
    rg_types[:, :half] = int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY)
    rg_valid[:, :half] = True

    rem = P - half
    xs2 = np.linspace(120.0, -10.0, rem, dtype=np.float32)
    rg_x[:, half:] = xs2
    rg_y[:, half:] = 16.0
    rg_dx[:, half:] = -1.0
    rg_ids[:, half:] = 101
    rg_types[:, half:] = int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY)
    rg_valid[:, half:] = True
  elif P >= 1:
    rg_x[:, 0] = 0.0
    rg_y[:, 0] = -10.0
    rg_dx[:, 0] = 1.0
    rg_ids[:, 0] = 100
    rg_types[:, 0] = int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY)
    rg_valid[:, 0] = True

  shape_p = (*batch_shape, P)
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(rg_x.reshape(shape_p)),
      y=jnp.asarray(rg_y.reshape(shape_p)),
      z=jnp.asarray(rg_z.reshape(shape_p)),
      dir_x=jnp.asarray(rg_dx.reshape(shape_p)),
      dir_y=jnp.asarray(rg_dy.reshape(shape_p)),
      dir_z=jnp.asarray(rg_dz.reshape(shape_p)),
      types=jnp.asarray(rg_types.reshape(shape_p)),
      ids=jnp.asarray(rg_ids.reshape(shape_p)),
      valid=jnp.asarray(rg_valid.reshape(shape_p)),
  )

  tl_shape = (*batch_shape, 1, T)
  tl = datatypes.TrafficLights(
      x=jnp.zeros(tl_shape, dtype=jnp.float32),
      y=jnp.zeros(tl_shape, dtype=jnp.float32),
      z=jnp.zeros(tl_shape, dtype=jnp.float32),
      state=jnp.zeros(tl_shape, dtype=jnp.int32),
      lane_ids=jnp.full(tl_shape, -1, dtype=jnp.int32),
      valid=jnp.zeros(tl_shape, dtype=jnp.bool_),
  )

  paths = None
  if include_paths:
    px = np.zeros((flat_b, M, L), dtype=np.float32)
    py = np.zeros((flat_b, M, L), dtype=np.float32)
    pz = np.zeros((flat_b, M, L), dtype=np.float32)
    pids = np.zeros((flat_b, M, L), dtype=np.int32)
    pvalid = np.ones((flat_b, M, L), dtype=np.bool_)
    parc = np.zeros((flat_b, M, L), dtype=np.float32)
    pon = np.zeros((flat_b, M, 1), dtype=np.bool_)
    if M > 0 and L > 0:
      xs_p = np.linspace(0.0, 80.0, L, dtype=np.float32)
      for m in range(M):
        px[:, m, :] = xs_p
        py[:, m, :] = float((m - 1) * 3.5)
        pids[:, m, :] = 500 + m
        parc[:, m, :] = xs_p
        pon[:, m, 0] = m == 0
    shape_ml = (*batch_shape, M, L)
    shape_m1 = (*batch_shape, M, 1)
    paths = datatypes.Paths(
        x=jnp.asarray(px.reshape(shape_ml)),
        y=jnp.asarray(py.reshape(shape_ml)),
        z=jnp.asarray(pz.reshape(shape_ml)),
        ids=jnp.asarray(pids.reshape(shape_ml)),
        valid=jnp.asarray(pvalid.reshape(shape_ml)),
        arc_length=jnp.asarray(parc.reshape(shape_ml)),
        on_route=jnp.asarray(pon.reshape(shape_m1)),
    )

  return datatypes.SimulatorState(
      sim_trajectory=sim_traj,
      log_trajectory=log_traj,
      log_traffic_light=tl,
      object_metadata=meta,
      timestep=jnp.asarray(min(timestep_val, max(0, T - 1)), dtype=jnp.int32),
      roadgraph_points=rg,
      sdc_paths=paths,
  )


def _fp64_point_in_polygon(qx: float, qy: float, verts: np.ndarray) -> bool:
  """Ray-casting point-in-polygon in float64 for simple closed polygons."""
  inside = False
  n = len(verts)
  j = n - 1
  for i in range(n):
    xi, yi = float(verts[i, 0]), float(verts[i, 1])
    xj, yj = float(verts[j, 0]), float(verts[j, 1])
    if ((yi > qy) != (yj > qy)) and (qx < (xj - xi) * (qy - yi) / (yj - yi) + xi):
      inside = not inside
    j = i
  return inside


def _fp64_polygon_sdf(queries_xy: np.ndarray, verts_ccw: np.ndarray) -> np.ndarray:
  """Exact FP64 signed distance to a simple closed CCW polygon (inside < 0, outside > 0)."""
  v = np.asarray(verts_ccw, dtype=np.float64)
  n = len(v)
  out = np.empty(len(queries_xy), dtype=np.float64)
  for qi, (qx, qy) in enumerate(np.asarray(queries_xy, dtype=np.float64)):
    min_d2 = float('inf')
    for i in range(n):
      p0 = v[i]
      p1 = v[(i + 1) % n]
      sx, sy = p1[0] - p0[0], p1[1] - p0[1]
      l2 = sx * sx + sy * sy
      if l2 <= 1e-20:
        dx, dy = qx - p0[0], qy - p0[1]
      else:
        t = min(1.0, max(0.0, ((qx - p0[0]) * sx + (qy - p0[1]) * sy) / l2))
        dx = (qx - p0[0]) - t * sx
        dy = (qy - p0[1]) - t * sy
      d2 = dx * dx + dy * dy
      min_d2 = min(min_d2, d2)
    d = math.sqrt(min_d2)
    out[qi] = -d if _fp64_point_in_polygon(qx, qy, v) else d
  return out


def _fp64_bicycle_ode(
    x0: float, y0: float, v0: float, yaw0: float, accel: float, kappa: float, dt: float,
    n_steps: int = 200,
) -> tuple[float, float]:
  """High-accuracy FP64 composite Simpson/RK4 integration of continuous bicycle ODE."""
  h = dt / n_steps
  x = float(x0)
  y = float(y0)
  for k in range(n_steps):
    t_a = k * h
    t_m = (k + 0.5) * h
    t_b = (k + 1.0) * h
    va = v0 + accel * t_a
    vm = v0 + accel * t_m
    vb = v0 + accel * t_b
    sa = v0 * t_a + 0.5 * accel * t_a * t_a
    sm = v0 * t_m + 0.5 * accel * t_m * t_m
    sb = v0 * t_b + 0.5 * accel * t_b * t_b
    tha = yaw0 + kappa * sa
    thm = yaw0 + kappa * sm
    thb = yaw0 + kappa * sb
    x += (h / 6.0) * (va * math.cos(tha) + 4.0 * vm * math.cos(thm) + vb * math.cos(thb))
    y += (h / 6.0) * (va * math.sin(tha) + 4.0 * vm * math.sin(thm) + vb * math.sin(thb))
  return x, y


def _enc_varint(v: int) -> bytes:
  out = bytearray()
  v &= (1 << 64) - 1
  while True:
    b = v & 0x7F
    v >>= 7
    if v:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


def _enc_len(fn: int, payload: bytes) -> bytes:
  return _enc_varint((fn << 3) | 2) + _enc_varint(len(payload)) + payload


def _enc_varint_field(fn: int, val: int) -> bytes:
  return _enc_varint((fn << 3) | 0) + _enc_varint(val)


def _enc_f64_field(fn: int, val: float) -> bytes:
  return _enc_varint((fn << 3) | 1) + struct.pack('<d', float(val))


def _enc_f32_field(fn: int, val: float) -> bytes:
  return _enc_varint((fn << 3) | 5) + struct.pack('<f', float(val))


def _enc_map_point(x: float, y: float, z: float) -> bytes:
  return _enc_f64_field(1, x) + _enc_f64_field(2, y) + _enc_f64_field(3, z)


def _make_scenario_proto(
    seed: int = 0,
    *,
    scenario_id: str | None = None,
    map_before_tracks: bool = False,
    interleave_map: bool = False,
    sdc_x0: float = 0.0,
    n_tracks: int = 3,
    n_rg_pts_per_feat: int = 12,
) -> bytes:
  """Builds a compact WOMD Scenario protobuf record with controllable wire order."""
  rng = np.random.default_rng(seed)
  sid = scenario_id if scenario_id is not None else f'prop_scen_{seed:04d}'
  header_parts = [
      _enc_len(5, sid.encode('utf-8')),
      _enc_len(1, b''.join(struct.pack('<d', t * 0.1) for t in range(91))),
      _enc_varint_field(10, 10),
      _enc_varint_field(6, 0),
      _enc_varint_field(4, 101),
  ]

  track_parts: list[bytes] = []
  for ti in range(n_tracks):
    t_body = [_enc_varint_field(1, 100 + ti), _enc_varint_field(2, 1)]
    x0 = float(sdc_x0 + ti * 12.0 + rng.uniform(-0.3, 0.3))
    y0 = float((ti % 2) * 3.5)
    vx = float(4.0 + ti * 0.5)
    for t in range(91):
      st = (
          _enc_f64_field(2, x0 + vx * t * 0.1)
          + _enc_f64_field(3, y0)
          + _enc_f64_field(4, 0.5)
          + _enc_f32_field(5, 4.5)
          + _enc_f32_field(6, 2.0)
          + _enc_f32_field(7, 1.5)
          + _enc_f32_field(8, 0.0)
          + _enc_f32_field(9, vx)
          + _enc_f32_field(10, 0.0)
          + _enc_varint_field(11, 1)
      )
      t_body.append(_enc_len(3, st))
    track_parts.append(_enc_len(2, b''.join(t_body)))

  ttp_parts = [_enc_len(11, _enc_varint_field(1, 0))]

  map_parts: list[bytes] = []
  # Road edge near origin (1, 0) and another near sdc_x0
  for ei, (x_base, ey) in enumerate(((1.0, -4.0), (sdc_x0, 6.0))):
    re_pts = [_enc_varint_field(1, 1)]
    for k in range(n_rg_pts_per_feat):
      re_pts.append(_enc_len(2, _enc_map_point(x_base + k * 2.0, ey, 0.5)))
    mf = _enc_varint_field(1, 200 + ei) + _enc_len(5, b''.join(re_pts))
    map_parts.append(_enc_len(8, mf))
  # Lane feature near sdc_x0
  ln_pts = [_enc_varint_field(2, 2)]
  for k in range(n_rg_pts_per_feat):
    ln_pts.append(_enc_len(8, _enc_map_point(sdc_x0 + k * 2.0, 0.0, 0.5)))
  map_parts.append(_enc_len(8, _enc_varint_field(1, 300) + _enc_len(3, b''.join(ln_pts))))

  tl_parts: list[bytes] = []
  for _t in range(91):
    ls = (
        _enc_varint_field(1, 300)
        + _enc_varint_field(2, 6)
        + _enc_len(3, _enc_map_point(sdc_x0 + 20.0, 0.0, 0.5))
    )
    tl_parts.append(_enc_len(7, _enc_len(1, ls)))

  if interleave_map:
    return b''.join([
        *header_parts,
        map_parts[0],
        *track_parts,
        *ttp_parts,
        *map_parts[1:],
        *tl_parts,
    ])
  if map_before_tracks:
    return b''.join([*header_parts, *map_parts, *track_parts, *ttp_parts, *tl_parts])
  return b''.join([*header_parts, *track_parts, *ttp_parts, *map_parts, *tl_parts])


@functools.lru_cache(maxsize=64)
def _make_minimal_womd_tfexample_bytes(
    seed: int = 0,
    *,
    max_num_rg_points: int = 32,
    include_sdc_paths: bool = False,
    yaw_override: float | None = None,
    omit_keys: tuple[str, ...] = (),
) -> bytes:
  """Encodes a tiny valid WOMD tf.train.Example record for fast dataloader tests."""
  rng = np.random.default_rng(seed)
  feats = womd_utils.get_features_description(
      include_sdc_paths=include_sdc_paths,
      max_num_rg_points=max_num_rg_points,
      num_paths=4 if include_sdc_paths else None,
      num_points_per_path=16 if include_sdc_paths else None,
  )
  omit_set = set(omit_keys)
  data: dict[str, np.ndarray] = {}
  for k, spec in feats.items():
    if k in omit_set:
      continue
    if k == 'state/is_sdc':
      arr = np.zeros(spec.shape, dtype=spec.dtype)
      arr[0] = 1
    elif k == 'state/id':
      arr = np.arange(math.prod(spec.shape), dtype=spec.dtype).reshape(spec.shape) + seed * 1000
    elif k.endswith('/valid'):
      arr = np.ones(spec.shape, dtype=spec.dtype)
    elif k.endswith('/bbox_yaw') and yaw_override is not None:
      arr = np.full(spec.shape, yaw_override, dtype=np.float32)
    elif np.issubdtype(spec.dtype, np.floating):
      arr = rng.uniform(-5.0, 5.0, size=spec.shape).astype(np.float32)
    else:
      arr = np.zeros(spec.shape, dtype=spec.dtype)
    data[k] = arr
  return tfrecord.encode_example(data)


# ---------------------------------------------------------------------------
# Section 1: Roadgraph Datatypes & Top-K Selection (BUG-01, BUG-06, BUG-36)
# ---------------------------------------------------------------------------


@composite
def _strat_roadgraph_int32_topk(draw):
  prefix = draw(sampled_from(((), (2,))))
  P = draw(sampled_from((8, 16)))
  topk = draw(sampled_from((1, P // 2, P)))
  all_invalid = draw(booleans())
  edge_i32 = (
      -(2**31),
      -(2**24) - 1,
      -(2**24) - 3,
      -1,
      0,
      1,
      (2**24) + 1,
      (2**24) + 5,
      (2**31) - 1,
  )
  shape = (*prefix, P)
  x = draw(ndarrays(np.float32, shape, min_value=-500.0, max_value=500.0))
  y = draw(ndarrays(np.float32, shape, min_value=-500.0, max_value=500.0))
  z = draw(ndarrays(np.float32, shape, min_value=-10.0, max_value=10.0))
  dx = draw(ndarrays(np.float32, shape, min_value=-1.0, max_value=1.0))
  dy = draw(ndarrays(np.float32, shape, min_value=-1.0, max_value=1.0))
  dz = draw(ndarrays(np.float32, shape, min_value=-1.0, max_value=1.0))
  ids = draw(ndarrays(np.int32, shape, special=edge_i32))
  types_arr = draw(ndarrays(np.int32, shape, special=edge_i32))
  if all_invalid:
    valid = np.zeros(shape, dtype=np.bool_)
  else:
    valid = draw(ndarrays(np.bool_, shape))
  ref = draw(ndarrays(np.float32, (*prefix, 2), min_value=-500.0, max_value=500.0))
  return x, y, z, dx, dy, dz, ids, types_arr, valid, ref, topk


@forall(data=_strat_roadgraph_int32_topk(), trials=12)
def test_bug01_filter_topk_preserves_int32_bit_exact(data):
  """[WAYMAXFX-BUG-01] filter_topk_roadgraph_points preserves native dtypes & full int32 precision."""
  x, y, z, dx, dy, dz, ids, types_arr, valid, ref, topk = data
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(x),
      y=jnp.asarray(y),
      z=jnp.asarray(z),
      dir_x=jnp.asarray(dx),
      dir_y=jnp.asarray(dy),
      dir_z=jnp.asarray(dz),
      types=jnp.asarray(types_arr),
      ids=jnp.asarray(ids),
      valid=jnp.asarray(valid),
  )
  ref_j = jnp.asarray(ref)
  out = datatypes.filter_topk_roadgraph_points(rg, ref_j, topk)

  assert out.ids.dtype == jnp.int32
  assert out.types.dtype == jnp.int32
  assert out.valid.dtype == jnp.bool_
  assert out.x.dtype == jnp.float32

  if topk == rg.num_points:
    for f_out, f_in in zip(jax.tree.leaves(out), jax.tree.leaves(rg)):
      np.testing.assert_array_equal(np.asarray(f_out), np.asarray(f_in))
    return

  sq = _rg_dt._squared_l2_2d(ref_j, rg.x, rg.y)
  vdist = jnp.where(rg.valid, sq, jnp.inf)
  top_idx = _rg_dt._topk_smallest_indices(vdist, topk)

  for f_out, f_in in zip(jax.tree.leaves(out), jax.tree.leaves(rg)):
    expected = jnp.take_along_axis(f_in, top_idx, axis=-1)
    assert f_out.dtype == f_in.dtype
    np.testing.assert_array_equal(np.asarray(f_out), np.asarray(expected))


_JIT_FILTER_TOPK = jax.jit(datatypes.filter_topk_roadgraph_points, static_argnums=(2,))


@composite
def _strat_circle_tie_roadgraph(draw):
  prefix = draw(sampled_from(((), (2,))))
  P = 16
  topk = draw(sampled_from((4, 8)))
  cx = draw(floats(-5e3, 5e3, width=32))
  cy = draw(floats(-5e3, 5e3, width=32))
  radius = draw(floats(0.5, 500.0, width=32))
  seed = draw(integers(0, 100_000))
  return prefix, P, topk, cx, cy, radius, seed


@forall(cfg=_strat_circle_tie_roadgraph(), trials=8)
def test_bug06_filter_topk_eager_vs_jit_bit_identical(cfg):
  """[WAYMAXFX-BUG-06] Eager vs jax.jit filter_topk_roadgraph_points bit-identical on circle ties."""
  prefix, P, topk, cx, cy, radius, seed = cfg
  rng = np.random.default_rng(seed)
  angles = rng.uniform(-np.pi, np.pi, size=(*prefix, P))
  x = (cx + radius * np.cos(angles)).astype(np.float32)
  y = (cy + radius * np.sin(angles)).astype(np.float32)
  # Perturb half the points by +/- 1 ULP to create tight FMA contraction tie races.
  flip = rng.integers(-1, 2, size=x.shape, dtype=np.int32)
  x = (x.view(np.int32) + flip).view(np.float32)
  shape = (*prefix, P)
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(x),
      y=jnp.asarray(y),
      z=jnp.zeros(shape, dtype=jnp.float32),
      dir_x=jnp.ones(shape, dtype=jnp.float32),
      dir_y=jnp.zeros(shape, dtype=jnp.float32),
      dir_z=jnp.zeros(shape, dtype=jnp.float32),
      types=jnp.ones(shape, dtype=jnp.int32),
      ids=jnp.broadcast_to(jnp.arange(P, dtype=jnp.int32), shape),
      valid=jnp.ones(shape, dtype=jnp.bool_),
  )
  ref = jnp.broadcast_to(jnp.array([cx, cy], dtype=jnp.float32), (*prefix, 2))
  eager_out = datatypes.filter_topk_roadgraph_points(rg, ref, topk)
  jit_out = _JIT_FILTER_TOPK(rg, ref, topk)
  for le, lj in zip(jax.tree.leaves(eager_out), jax.tree.leaves(jit_out)):
    np.testing.assert_array_equal(np.asarray(le), np.asarray(lj))


@composite
def _strat_topk_adversarial_distances(draw):
  use_f64 = draw(booleans())
  P = draw(sampled_from((16, 260)))
  topk = draw(sampled_from((1, min(P, 255), min(P, 256))))
  batched = draw(booleans())
  mock_gpu = draw(booleans())
  all_nan = draw(booleans())
  shape = (2, P) if batched else (P,)
  seed = draw(integers(0, 100_000))
  return use_f64, shape, topk, mock_gpu, all_nan, seed


_JIT_TOPK_IDX = jax.jit(_rg_dt._topk_smallest_indices, static_argnums=(1,))


@forall(case=_strat_topk_adversarial_distances(), trials=16)
def test_bug36_topk_smallest_indices_ieee_total_order_and_nan_last(case):
  """[WAYMAXFX-BUG-36] _topk_smallest_indices IEEE total order & +/-NaN strictly last."""
  use_f64, shape, topk, mock_gpu, all_nan, seed = case
  rng = np.random.default_rng(seed)
  dt = np.float64 if use_f64 else np.float32
  pos_nan = (
      np.uint64(0x7FF8000000000000).view(np.float64)
      if use_f64
      else np.uint32(0x7FC00000).view(np.float32)
  )
  neg_nan = (
      np.uint64(0xFFF8000000000000).view(np.float64)
      if use_f64
      else np.uint32(0xFFC00000).view(np.float32)
  )
  if all_nan:
    arr = np.where(rng.integers(0, 2, size=shape) == 0, pos_nan, neg_nan).astype(dt)
  else:
    arr = rng.uniform(-5.0, 5.0, size=shape).astype(dt)
    # Inject exact ties, +/-0.0, +/-inf, +NaN, -NaN including at index 0.
    specials = [neg_nan, pos_nan, dt(-np.inf), dt(np.inf), dt(-0.0), dt(0.0), dt(1.0), dt(1.0)]
    flat = arr.reshape(-1, shape[-1])
    for row in flat:
      row[0] = neg_nan if rng.integers(0, 2) == 0 else pos_nan
      for pos in rng.choice(shape[-1], size=min(shape[-1], 8), replace=False):
        row[pos] = specials[int(rng.integers(0, len(specials)))]

  with jax.enable_x64(use_f64):
    dist = jnp.asarray(arr, dtype=jnp.float64 if use_f64 else jnp.float32)
    idx_ref = jnp.broadcast_to(jnp.arange(shape[-1], dtype=jnp.int32), shape)
    _, expected_full = jax.lax.sort_key_val(dist, idx_ref, dimension=-1, is_stable=True)
    expected = np.asarray(expected_full[..., :topk])

    ctx = (
        mock.patch.object(jax, 'default_backend', return_value='gpu')
        if mock_gpu
        else contextlib.nullcontext()
    )
    with ctx:
      got_eager = np.asarray(_rg_dt._topk_smallest_indices(dist, topk))
      if not mock_gpu:
        got_jit = np.asarray(_JIT_TOPK_IDX(dist, topk))
        np.testing.assert_array_equal(got_jit, expected)
      np.testing.assert_array_equal(got_eager, expected)


# ---------------------------------------------------------------------------
# Section 2: Geometry, SE(2), & OBB SAT (BUG-02, BUG-05, BUG-14, BUG-54, BUG-71)
# ---------------------------------------------------------------------------


_JIT_INVERT_SE2 = jax.jit(geometry.invert_se2)
_JIT_POSE_FROM_XFORM = jax.jit(_pose2d.ObjectPose2D.from_transformation)
_JIT_POSE_FROM_CY = jax.jit(_pose2d.ObjectPose2D.from_center_and_yaw)
_JIT_COMBINE_POSE = jax.jit(_pose2d.combine_two_object_pose_2d)
_JIT_XFORM_TRAJ = jax.jit(geometry.transform_trajectories)


@forall(
    prefix=sampled_from(((), (3,), (2, 2))),
    tx=floats(-1e7, 1e7, special=(0.0, 1e6, -1e6, 1e7, -1e7), width=32),
    ty=floats(-1e7, 1e7, special=(0.0, 1e6, -1e6, 1e7, -1e7), width=32),
    pose_yaw=floats(-math.pi, math.pi, width=32),
    vx=floats(-1.0, 1.0, special=(1e-4, -1e-4, 0.01, -0.01, 0.5), width=32),
    vy=floats(-1.0, 1.0, special=(1e-4, -1e-4, 0.01, -0.01, 0.5), width=32),
    yaw=floats(-math.pi, math.pi, width=32),
    trials=30,
)
def test_bug02_transform_trajectories_vel_translation_invariant(
    prefix, tx, ty, pose_yaw, vx, vy, yaw
):
  """[WAYMAXFX-BUG-02] transform_trajectories velocity rotation is invariant to 1e7 m translations."""
  c = np.float32(math.cos(pose_yaw))
  s = np.float32(math.sin(pose_yaw))
  mat_single = np.array(
      [[c, -s, np.float32(tx)], [s, c, np.float32(ty)], [0.0, 0.0, 1.0]],
      dtype=np.float32,
  )
  mat_zero = mat_single.copy()
  mat_zero[:2, 2] = 0.0
  pose_m = jnp.broadcast_to(jnp.asarray(mat_single), (*prefix, 3, 3))
  pose_m0 = jnp.broadcast_to(jnp.asarray(mat_zero), (*prefix, 3, 3))
  pose_y = jnp.full(prefix, pose_yaw, dtype=jnp.float32)

  traj_1 = np.array([1.2, -3.4, 4.5, 2.0, yaw, vx, vy], dtype=np.float32)
  traj = jnp.broadcast_to(jnp.asarray(traj_1), (*prefix, 2, 7))

  out = _JIT_XFORM_TRAJ(traj, pose_m, pose_y)
  out0 = _JIT_XFORM_TRAJ(traj, pose_m0, pose_y)

  np.testing.assert_array_equal(np.asarray(out[..., 5:7]), np.asarray(out0[..., 5:7]))

  rot64 = np.array([[float(c), -float(s)], [float(s), float(c)]], dtype=np.float64)
  v_ref = rot64 @ np.array([float(np.float32(vx)), float(np.float32(vy))], dtype=np.float64)
  v_norm = float(np.linalg.norm(v_ref))
  tol = 1e-6 * v_norm + 1e-7
  np.testing.assert_allclose(np.asarray(out[..., 0, 5:7]), np.broadcast_to(v_ref, (*prefix, 2)), atol=tol, rtol=0.0)


@forall(
    prefix=sampled_from(((), (3,), (2, 2))),
    tx=floats(-1e6, 1e6, special=(0.0, 1e5, -1e5, 1e6, -1e6), width=32),
    ty=floats(-1e6, 1e6, special=(0.0, 1e5, -1e5, 1e6, -1e6), width=32),
    yaw=floats(-math.pi, math.pi, width=32),
    tx2=floats(-1e6, 1e6, special=(0.0, 5e5, -5e5), width=32),
    ty2=floats(-1e6, 1e6, special=(0.0, -5e5, 5e5), width=32),
    yaw2=floats(-math.pi, math.pi, width=32),
    trials=25,
)
def test_bug05_invert_se2_and_object_pose_precision(prefix, tx, ty, yaw, tx2, ty2, yaw2):
  """[WAYMAXFX-BUG-05] Analytical invert_se2 & ObjectPose2D maintain accuracy at ||t|| = 1e6."""
  c, s = np.float32(math.cos(yaw)), np.float32(math.sin(yaw))
  m_np = np.array(
      [[c, -s, np.float32(tx)], [s, c, np.float32(ty)], [0.0, 0.0, 1.0]],
      dtype=np.float32,
  )
  m = jnp.broadcast_to(jnp.asarray(m_np), (*prefix, 3, 3))
  inv_m = _JIT_INVERT_SE2(m)

  np.testing.assert_array_equal(
      np.asarray(inv_m[..., 2, :]),
      np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (*prefix, 3)),
  )

  m64 = np.asarray(m, dtype=np.float64)
  inv64 = np.asarray(inv_m, dtype=np.float64)
  prod = inv64 @ m64
  eye = np.broadcast_to(np.eye(3, dtype=np.float64), (*prefix, 3, 3))
  t_norm = math.hypot(float(tx), float(ty))
  np.testing.assert_allclose(prod[..., :2, :2], eye[..., :2, :2], atol=1e-6, rtol=0.0)
  np.testing.assert_allclose(
      prod[..., :2, 2], 0.0, atol=max(1e-5, 2e-6 * t_norm), rtol=0.0
  )

  obj_prefix = (*prefix, 2)
  m_obj = jnp.broadcast_to(jnp.asarray(m_np), (*obj_prefix, 3, 3))
  dyaw_obj = jnp.full(obj_prefix, yaw, dtype=jnp.float32)
  p1 = _JIT_POSE_FROM_XFORM(m_obj, dyaw_obj)
  expected_xy = -np.swapaxes(m64[..., :2, :2], -1, -2) @ m64[..., :2, 2:3]
  np.testing.assert_allclose(
      np.asarray(p1.original_xy),
      np.broadcast_to(expected_xy[..., np.newaxis, :, 0], (*obj_prefix, 2)),
      atol=max(1e-5, 1e-6 * t_norm),
      rtol=0.0,
  )

  p_src = _JIT_POSE_FROM_CY(
      jnp.broadcast_to(jnp.array([tx, ty], dtype=jnp.float32), (*obj_prefix, 2)),
      jnp.full(obj_prefix, yaw, dtype=jnp.float32),
  )
  p_dst = _JIT_POSE_FROM_CY(
      jnp.broadcast_to(jnp.array([tx2, ty2], dtype=jnp.float32), (*obj_prefix, 2)),
      jnp.full(obj_prefix, yaw2, dtype=jnp.float32),
  )
  comb = _JIT_COMBINE_POSE(p_src, p_dst)
  np.testing.assert_array_equal(
      np.asarray(comb.matrix[..., 2, :]),
      np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (*obj_prefix, 3)),
  )
  assert np.all(np.isfinite(np.asarray(comb.original_xy)))


_JIT_HAS_OVERLAP = waymax.jit(geometry.has_overlap)
_JIT_ONE_TO_ALL_OV_F = waymax.jit(
    functools.partial(geometry.compute_one_to_all_overlaps, allow_degenerate=False)
)
_JIT_ONE_TO_ALL_OV_T = waymax.jit(
    functools.partial(geometry.compute_one_to_all_overlaps, allow_degenerate=True)
)
_JIT_CORNERS_BBOXES = jax.jit(geometry.corners_from_bboxes)
_JIT_CORNERS_BBOX = jax.jit(geometry.corners_from_bbox)
_JIT_UPSTREAM_4C_OV = jax.jit(geometry._upstream_4corner_overlap)
_OV_METRIC = _overlap_metrics.OverlapMetric()
_JIT_OV_SDC = waymax.jit(_OV_METRIC.compute_sdc)
_JIT_OV_ALL = waymax.jit(_OV_METRIC.compute)


@forall(
    cx=floats(-1e3, 1e3, width=32),
    cy=floats(-1e3, 1e3, width=32),
    yaw=floats(-math.pi, math.pi, width=32),
    l_a=sampled_from((0.0, -1.0, -4.5, 2.0, 4.5)),
    w_a=sampled_from((0.0, -1.0, -2.0, 1.5, 2.0)),
    l_b=sampled_from((0.0, -1.0, 3.0, 6.0)),
    w_b=sampled_from((0.0, -1.0, 2.0, 4.0)),
    trials=30,
)
def test_bug14_obb_sat_degenerate_touching_and_negative_extents(cx, cy, yaw, l_a, w_a, l_b, w_b):
  """[WAYMAXFX-BUG-14] OBB SAT rejects zero-area/touching boxes and matches abs(extent)."""
  box_a = jnp.array([cx, cy, l_a, w_a, yaw], dtype=jnp.float32)
  box_b = jnp.array([cx, cy, l_b, w_b, yaw + 0.3], dtype=jnp.float32)
  ov = bool(_JIT_HAS_OVERLAP(box_a, box_b))

  if l_a == 0.0 or w_a == 0.0 or l_b == 0.0 or w_b == 0.0:
    assert ov is False
    ov_one = bool(_JIT_ONE_TO_ALL_OV_F(box_a, box_b[jnp.newaxis, :])[0])
    assert ov_one is False
    if l_b != 0.0 and w_b != 0.0:
      ov_deg = bool(_JIT_ONE_TO_ALL_OV_T(box_a, box_b[jnp.newaxis, :])[0])
      assert ov_deg is True
  else:
    box_a_abs = jnp.array([cx, cy, abs(l_a), abs(w_a), yaw], dtype=jnp.float32)
    box_b_abs = jnp.array([cx, cy, abs(l_b), abs(w_b), yaw + 0.3], dtype=jnp.float32)
    assert ov == bool(_JIT_HAS_OVERLAP(box_a_abs, box_b_abs))

  la_pos = max(1.0, abs(l_a))
  lb_pos = max(1.0, abs(l_b))
  touch_a = jnp.array([0.0, 0.0, la_pos, 2.0, 0.0], dtype=jnp.float32)
  touch_b = jnp.array([0.5 * (la_pos + lb_pos), 0.0, lb_pos, 2.0, 0.0], dtype=jnp.float32)
  assert bool(_JIT_HAS_OVERLAP(touch_a, touch_b)) is False


@forall(
    prefix=sampled_from(((), (4,), (2, 3))),
    seed=integers(0, 100_000),
    trials=30,
)
def test_bug54_corners_from_bboxes_fp32_eval_order_bitexact(prefix, seed):
  """[WAYMAXFX-BUG-54] corners_from_bbox(es) 0-ULP bit-identical to upstream eval order."""
  rng = np.random.default_rng(seed)
  shape = (*prefix, 5)
  cx = rng.uniform(-2e4, 2e4, size=prefix).astype(np.float32)
  cy = rng.uniform(-2e4, 2e4, size=prefix).astype(np.float32)
  length = rng.uniform(0.0, 12.0, size=prefix).astype(np.float32)
  width = rng.uniform(0.0, 4.0, size=prefix).astype(np.float32)
  yaw = rng.uniform(-np.pi, np.pi, size=prefix).astype(np.float32)
  bboxes = jnp.asarray(np.stack([cx, cy, length, width, yaw], axis=-1).reshape(shape))

  got = np.asarray(_JIT_CORNERS_BBOXES(bboxes))
  # Upstream Waymax exact evaluation order: local offsets first, center translation last.
  hl = bboxes[..., 2] * 0.5
  hw = bboxes[..., 3] * 0.5
  c, s = jnp.cos(bboxes[..., 4]), jnp.sin(bboxes[..., 4])
  lc, ls, wc, ws = hl * c, hl * s, hw * c, hw * s
  ref_x = jnp.stack(
      [(lc + ws) + bboxes[..., 0], (lc - ws) + bboxes[..., 0],
       (-lc - ws) + bboxes[..., 0], (-lc + ws) + bboxes[..., 0]],
      axis=-1,
  )
  ref_y = jnp.stack(
      [(ls - wc) + bboxes[..., 1], (ls + wc) + bboxes[..., 1],
       (-ls + wc) + bboxes[..., 1], (-ls - wc) + bboxes[..., 1]],
      axis=-1,
  )
  ref = np.asarray(jnp.stack([ref_x, ref_y], axis=-1))
  np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

  if prefix == ():
    got1 = np.asarray(_JIT_CORNERS_BBOX(bboxes))
    np.testing.assert_array_equal(got1.view(np.uint32), got.view(np.uint32))


@forall(
    shift=floats(5e3, 2e4, special=(5e3, 1e4, 2e4), width=32),
    gap=floats(-1e-3, 1e-3, special=(0.0, 1e-5, -1e-5, 1e-4, -1e-4), width=32),
    yaw=floats(-math.pi, math.pi, width=32),
    special_case=sampled_from(('normal', 'zero_w', 'neg_ext', 'nan_coord')),
    trials=25,
)
def test_bug71_algo_exact_4corner_vs_math_exact_analytical_overlap(
    shift, gap, yaw, special_case
):
  """[WAYMAXFX-BUG-71] algo_exact uses 4-corner global SAT; math_exact uses translation-invariant SAT."""
  l_val = 4.0
  w_val = 2.0
  if special_case == 'zero_w':
    w_val = 0.0
  elif special_case == 'neg_ext':
    l_val = -4.0
    w_val = -2.0

  dx_local = abs(l_val) + gap
  bx = shift + dx_local * math.cos(yaw)
  by = shift + dx_local * math.sin(yaw)
  ax = float('nan') if special_case == 'nan_coord' else shift
  ay = shift

  st = _make_compact_state(batch_shape=(), N=2, T=2, P=4, include_paths=False, timestep_val=0)
  x = jnp.array([[ax, ax], [bx, bx]], dtype=jnp.float32)
  y = jnp.array([[ay, ay], [by, by]], dtype=jnp.float32)
  l_arr = jnp.full((2, 2), l_val, dtype=jnp.float32)
  w_arr = jnp.full((2, 2), w_val, dtype=jnp.float32)
  yaw_arr = jnp.full((2, 2), yaw, dtype=jnp.float32)
  traj = st.sim_trajectory.replace(x=x, y=y, length=l_arr, width=w_arr, yaw=yaw_arr)
  st = st.replace(sim_trajectory=traj)

  box_a = jnp.array([ax, ay, l_val, w_val, yaw], dtype=jnp.float32)
  box_b = jnp.array([bx, by, l_val, w_val, yaw], dtype=jnp.float32)
  with mode.precision_mode('algo_exact'):
    got_algo = float(_JIT_OV_SDC(st).value)
    ref_algo = float(bool(_JIT_UPSTREAM_4C_OV(box_a, box_b)))
    assert got_algo == ref_algo
    if special_case in ('zero_w', 'nan_coord'):
      assert got_algo == 0.0

  with mode.precision_mode('math_exact'):
    got_math = float(_JIT_OV_SDC(st).value)
    ref_math = float(bool(_JIT_HAS_OVERLAP(box_a, box_b)))
    assert got_math == ref_math
    if special_case in ('zero_w', 'nan_coord'):
      assert got_math == 0.0


# ---------------------------------------------------------------------------
# Section 3: Dynamics Models (BUG-07, BUG-10, BUG-55, BUG-57)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=8)
def _cached_bicycle_math_fn(dt: float):
  dyn = dynamics.InvertibleBicycleModel(dt=dt, max_accel=6.0, max_steering=0.3)

  @waymax.jit
  def _eval(a_vec, traj):
    act = datatypes.Action(data=a_vec[jnp.newaxis, :], valid=jnp.ones((1, 1), dtype=jnp.bool_))
    upd = dyn.compute_update(act, traj)

    def _loss(av):
      u = dyn.compute_update(
          datatypes.Action(data=av[jnp.newaxis, :], valid=jnp.ones((1, 1), dtype=jnp.bool_)),
          traj,
      )
      return u.x[0, 0] + u.y[0, 0] + u.yaw[0, 0] + u.vel_x[0, 0] + u.vel_y[0, 0]

    return upd.x[0, 0], upd.y[0, 0], jax.grad(_loss)(a_vec)

  return _eval


@forall(
    v0=floats(0.0, 40.0, special=(0.0, 0.2, 1.0, 15.0, 40.0), width=32),
    accel=floats(-6.0, 6.0, special=(0.0, -6.0, 6.0, -3.5), width=32),
    kappa=floats(-0.3, 0.3, special=(0.0, 1e-5, -1e-5, 1e-3, 1e-2, 0.02, -0.3, 0.3), width=32),
    yaw0=floats(-math.pi, math.pi, width=32),
    dt=sampled_from((0.05, 0.1, 0.25, 0.5)),
    trials=30,
)
def test_bug07_bicycle_math_exact_ode_and_finite_grad(v0, accel, kappa, yaw0, dt):
  """[WAYMAXFX-BUG-07] math_exact InvertibleBicycleModel matches continuous ODE with finite grad."""
  vx0 = np.float32(v0 * math.cos(yaw0))
  vy0 = np.float32(v0 * math.sin(yaw0))
  speed_f32 = float(np.sqrt(np.float32(vx0) ** 2 + np.float32(vy0) ** 2))
  x0, y0 = 12.5, -7.25
  traj = datatypes.Trajectory(
      x=jnp.array([[x0]], dtype=jnp.float32),
      y=jnp.array([[y0]], dtype=jnp.float32),
      z=jnp.zeros((1, 1), dtype=jnp.float32),
      vel_x=jnp.array([[vx0]], dtype=jnp.float32),
      vel_y=jnp.array([[vy0]], dtype=jnp.float32),
      yaw=jnp.array([[yaw0]], dtype=jnp.float32),
      valid=jnp.ones((1, 1), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((1, 1), dtype=jnp.int32),
      length=jnp.full((1, 1), 4.5, dtype=jnp.float32),
      width=jnp.full((1, 1), 2.0, dtype=jnp.float32),
      height=jnp.full((1, 1), 1.5, dtype=jnp.float32),
  )
  eval_fn = _cached_bicycle_math_fn(dt)
  with mode.precision_mode('math_exact'):
    ux, uy, g = eval_fn(jnp.array([accel, kappa], dtype=jnp.float32), traj)
    ref_x, ref_y = _fp64_bicycle_ode(x0, y0, speed_f32, float(np.float32(yaw0)), float(np.float32(accel)), float(np.float32(kappa)), dt)
    assert abs(float(ux) - ref_x) < 1e-4
    assert abs(float(uy) - ref_y) < 1e-4
    assert np.all(np.isfinite(np.asarray(g)))


@functools.lru_cache(maxsize=4)
def _cached_bicycle_algo_fn(normalize: bool):
  dyn = dynamics.InvertibleBicycleModel(
      dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=normalize
  )

  @waymax.jit
  def _upd_and_ref(act, traj, raw_a):
    upd = dyn.compute_update(act, traj)
    eff_a = jnp.clip(raw_a, -1.0 if normalize else -6.0, 1.0 if normalize else 6.0)
    if normalize:
      eff_a = eff_a * 6.0
    t = 0.1
    ref_x = traj.x + traj.vel_x * t + 0.5 * eff_a * jnp.cos(traj.yaw) * (t**2)
    ref_y = traj.y + traj.vel_y * t + 0.5 * eff_a * jnp.sin(traj.yaw) * (t**2)
    return upd.x, upd.y, ref_x, ref_y

  return _upd_and_ref


@forall(
    x0=floats(-1e4, 1e4, width=32),
    y0=floats(-1e4, 1e4, width=32),
    vx0=floats(-20.0, 20.0, width=32),
    vy0=floats(-20.0, 20.0, width=32),
    yaw0=floats(-math.pi, math.pi, width=32),
    accel=floats(-6.0, 6.0, width=32),
    steering=floats(-0.3, 0.3, width=32),
    normalize=booleans(),
    trials=30,
)
def test_bug55_bicycle_algo_exact_0ulp_eval_order(
    x0, y0, vx0, vy0, yaw0, accel, steering, normalize
):
  """[WAYMAXFX-BUG-55] algo_exact InvertibleBicycleModel matches upstream FP32 eval order at 0 ULP."""
  traj = datatypes.Trajectory(
      x=jnp.array([[x0]], dtype=jnp.float32),
      y=jnp.array([[y0]], dtype=jnp.float32),
      z=jnp.zeros((1, 1), dtype=jnp.float32),
      vel_x=jnp.array([[vx0]], dtype=jnp.float32),
      vel_y=jnp.array([[vy0]], dtype=jnp.float32),
      yaw=jnp.array([[yaw0]], dtype=jnp.float32),
      valid=jnp.ones((1, 1), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((1, 1), dtype=jnp.int32),
      length=jnp.full((1, 1), 4.5, dtype=jnp.float32),
      width=jnp.full((1, 1), 2.0, dtype=jnp.float32),
      height=jnp.full((1, 1), 1.5, dtype=jnp.float32),
  )
  raw_a = accel / 6.0 if normalize else accel
  raw_s = steering / 0.3 if normalize else steering
  act = datatypes.Action(
      data=jnp.array([[raw_a, raw_s]], dtype=jnp.float32),
      valid=jnp.ones((1, 1), dtype=jnp.bool_),
  )
  with mode.precision_mode('algo_exact'):
    ux, uy, ref_x, ref_y = _cached_bicycle_algo_fn(normalize)(
        act, traj, jnp.array([[raw_a]], dtype=jnp.float32)
    )
  np.testing.assert_array_equal(np.asarray(ux).view(np.uint32), np.asarray(ref_x).view(np.uint32))
  np.testing.assert_array_equal(np.asarray(uy).view(np.uint32), np.asarray(ref_y).view(np.uint32))


@functools.lru_cache(maxsize=4)
def _cached_delta_upd_fn(use_local: bool):
  dyn = dynamics.DeltaLocal() if use_local else dynamics.DeltaGlobal()

  @waymax.jit
  def _upd(act, traj):
    return dyn.compute_update(act, traj)

  return _upd


@forall(
    yaw0=floats(-math.pi, math.pi, special=(3.0, -3.0, 3.14, -3.14, 0.0), width=32),
    dyaw=floats(-math.pi, math.pi, special=(0.5, -0.5, 1.0, -1.0, 3.1, -3.1), width=32),
    dx=floats(-2.0, 2.0, width=32),
    dy=floats(-2.0, 2.0, width=32),
    use_local=booleans(),
    trials=30,
)
def test_bug10_delta_global_local_wraps_yaw_in_math_exact(yaw0, dyaw, dx, dy, use_local):
  """[WAYMAXFX-BUG-10] DeltaGlobal & DeltaLocal wrap yaw into [-pi, pi) in math_exact."""
  upd_fn = _cached_delta_upd_fn(use_local)
  traj = datatypes.Trajectory(
      x=jnp.zeros((1, 1), dtype=jnp.float32),
      y=jnp.zeros((1, 1), dtype=jnp.float32),
      z=jnp.zeros((1, 1), dtype=jnp.float32),
      vel_x=jnp.zeros((1, 1), dtype=jnp.float32),
      vel_y=jnp.zeros((1, 1), dtype=jnp.float32),
      yaw=jnp.array([[yaw0]], dtype=jnp.float32),
      valid=jnp.ones((1, 1), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((1, 1), dtype=jnp.int32),
      length=jnp.full((1, 1), 4.5, dtype=jnp.float32),
      width=jnp.full((1, 1), 2.0, dtype=jnp.float32),
      height=jnp.full((1, 1), 1.5, dtype=jnp.float32),
  )
  act = datatypes.Action(
      data=jnp.array([[dx, dy, dyaw]], dtype=jnp.float32),
      valid=jnp.ones((1, 1), dtype=jnp.bool_),
  )
  with mode.precision_mode('math_exact'):
    cur = traj
    acc_yaw = float(np.float32(yaw0))
    for _ in range(4):
      upd = upd_fn(act, cur)
      got_yaw = float(upd.yaw[0, 0])
      acc_yaw += float(np.float32(dyaw))
      assert -math.pi - 1e-6 <= got_yaw < math.pi + 1e-6
      assert abs(math.cos(got_yaw) - math.cos(acc_yaw)) < 1e-4
      assert abs(math.sin(got_yaw) - math.sin(acc_yaw)) < 1e-4
      cur = cur.replace(x=upd.x, y=upd.y, yaw=upd.yaw, vel_x=upd.vel_x, vel_y=upd.vel_y)


@jax.jit
def _jit_bug57_grad(upd, sim_t, log_t, is_ctrl):
  def _fn(vx_in, vy_in):
    t_in = sim_t.replace(vel_x=vx_in, vel_y=vy_in)
    out = _abstract_dyn.apply_trajectory_update_to_state(
        upd, t_in, log_t, is_ctrl, timestep=0, use_fallback=False
    )
    return jnp.sum(out.x + out.y + out.yaw + out.vel_x + out.vel_y)

  return jax.grad(_fn, argnums=(0, 1))(sim_t.vel_x, sim_t.vel_y)


@forall(
    vx=floats(-10.0, 10.0, special=(0.0, -0.0), width=32),
    vy=floats(-10.0, 10.0, special=(0.0, -0.0), width=32),
    upd_valid=booleans(),
    trials=25,
)
def test_bug57_apply_trajectory_update_no_fallback_arctan2_grad(vx, vy, upd_valid):
  """[WAYMAXFX-BUG-57] use_fallback=False skips fallback arctan2(0,0) keeping jax.grad finite."""
  st = _make_compact_state(batch_shape=(), N=3, T=4, P=4, include_paths=False, timestep_val=0)
  sim_t = st.sim_trajectory.replace(
      vel_x=jnp.array([[0.0, 0.0, 0.0, 0.0], [vx, vx, vx, vx], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
      vel_y=jnp.array([[0.0, 0.0, 0.0, 0.0], [vy, vy, vy, vy], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
  )
  upd = datatypes.TrajectoryUpdate(
      x=jnp.ones((3, 1), dtype=jnp.float32),
      y=jnp.ones((3, 1), dtype=jnp.float32),
      yaw=jnp.zeros((3, 1), dtype=jnp.float32),
      vel_x=jnp.ones((3, 1), dtype=jnp.float32),
      vel_y=jnp.zeros((3, 1), dtype=jnp.float32),
      valid=jnp.full((3, 1), upd_valid, dtype=jnp.bool_),
  )
  is_ctrl = jnp.array([True, True, False], dtype=jnp.bool_)
  gx, gy = _jit_bug57_grad(upd, sim_t, st.log_trajectory, is_ctrl)
  assert np.all(np.isfinite(np.asarray(gx)))
  assert np.all(np.isfinite(np.asarray(gy)))
  assert float(gx[0, 0]) == 1.0
  assert float(gy[0, 0]) == 1.0


# ---------------------------------------------------------------------------
# Section 4: Roadgraph SDF, Route, Overlap Metrics, & Mode
# (BUG-03, BUG-08, BUG-09, BUG-11, BUG-12, BUG-13, BUG-17, BUG-27, BUG-28,
#  BUG-37, BUG-45, BUG-51, BUG-81)
# ---------------------------------------------------------------------------


_PROG_METRIC = _route_metrics.ProgressionMetric()


@waymax.jit
def _jit_prog_val_and_grad(st, sim_x, sim_y):
  def _f(sx, sy):
    s_cur = st.replace(sim_trajectory=st.sim_trajectory.replace(x=sx, y=sy))
    return _PROG_METRIC.compute(s_cur).value

  res = _PROG_METRIC.compute(st.replace(sim_trajectory=st.sim_trajectory.replace(x=sim_x, y=sim_y)))
  gx, gy = jax.grad(_f, argnums=(0, 1))(sim_x, sim_y)
  return res.value, res.valid, gx, gy


@forall(
    scenario_kind=sampled_from(('stationary', 'goal_reached', 'mid_route', 'invalid_sdc', 'no_on_route', 'all_invalid_paths')),
    prec=sampled_from(('algo_exact', 'math_exact')),
    offset=floats(-1.0, 1.0, width=32),
    trials=30,
)
def test_bug03_progression_metric_finite_value_and_grad(scenario_kind, prec, offset):
  """[WAYMAXFX-BUG-03] ProgressionMetric is finite with NaN-free jax.grad at 0/0 boundaries."""
  st = _make_compact_state(batch_shape=(), N=2, T=5, P=4, M=2, L=8, include_paths=True, timestep_val=2)
  lx = st.log_trajectory.x
  ly = st.log_trajectory.y
  sv = st.sim_trajectory.valid
  paths = st.sdc_paths
  assert paths is not None

  if scenario_kind == 'stationary':
    lx = lx.at[0, :].set(10.0)
    ly = ly.at[0, :].set(0.0)
    sx, sy = lx, ly
  elif scenario_kind == 'goal_reached':
    lx = lx.at[0, 0].set(0.0).at[0, -1].set(40.0)
    ly = ly.at[0, :].set(0.0)
    sx = lx.at[0, 2].set(40.0)
    sy = ly
  elif scenario_kind == 'invalid_sdc':
    sx, sy = lx, ly
    sv = sv.at[0, :].set(False)
  elif scenario_kind == 'no_on_route':
    sx, sy = lx, ly
    paths = paths.replace(on_route=jnp.zeros_like(paths.on_route))
  elif scenario_kind == 'all_invalid_paths':
    sx, sy = lx, ly
    paths = paths.replace(valid=jnp.zeros_like(paths.valid))
  else:
    lx = lx.at[0, 0].set(0.0).at[0, -1].set(40.0)
    ly = ly.at[0, :].set(0.0)
    sx = lx.at[0, 2].set(20.0 + offset)
    sy = ly.at[0, 2].set(offset * 0.2)

  st2 = st.replace(
      log_trajectory=st.log_trajectory.replace(x=lx, y=ly),
      sim_trajectory=st.sim_trajectory.replace(x=sx, y=sy, valid=sv),
      sdc_paths=paths,
  )
  with mode.precision_mode(prec):
    v_j, ok_j, gx, gy = _jit_prog_val_and_grad(st2, st2.sim_trajectory.x, st2.sim_trajectory.y)
    val = float(v_j)
    is_v = bool(ok_j)
    assert math.isfinite(val)
    if scenario_kind in ('stationary', 'goal_reached'):
      assert is_v is True and val == 1.0
    elif scenario_kind in ('invalid_sdc', 'no_on_route', 'all_invalid_paths'):
      assert is_v is False and val == 0.0
    assert np.all(np.isfinite(np.asarray(gx)))
    assert np.all(np.isfinite(np.asarray(gy)))


def _make_ccw_l_polygon(rot: float, tx: float, ty: float, notch: float) -> np.ndarray:
  """Simple non-convex CCW L-shaped polygon with a sharp 270-deg reflex corner."""
  base = np.array([
      [0.0, 0.0],
      [12.0, 0.0],
      [12.0, notch],
      [notch, notch],
      [notch, 12.0],
      [0.0, 12.0],
  ], dtype=np.float64)
  c, s = math.cos(rot), math.sin(rot)
  r = np.array([[c, -s], [s, c]], dtype=np.float64)
  return (base @ r.T) + np.array([tx, ty], dtype=np.float64)


def _polygon_to_roadgraph(
    verts: np.ndarray,
    *,
    z_val: float = 0.0,
    rg_id: int = 10,
    extra_iso: tuple[float, float, float] | None = None,
    dup_interior_eps: float | None = None,
) -> datatypes.RoadgraphPoints:
  """Converts closed CCW vertices into Waymax RoadgraphPoints (with closing vertex)."""
  pts = list(verts)
  if dup_interior_eps is not None:
    # Insert a degenerate (0 or sub-epsilon) duplicate right after interior vertex 3 (reflex corner).
    p3 = pts[3]
    pts.insert(4, np.array([p3[0] + dup_interior_eps, p3[1]], dtype=np.float64))
  pts.append(pts[0])  # closing vertex
  arr = np.asarray(pts, dtype=np.float32)
  P = len(arr)
  dx = np.zeros(P, dtype=np.float32)
  dy = np.zeros(P, dtype=np.float32)
  for i in range(P - 1):
    vx, vy = arr[i + 1, 0] - arr[i, 0], arr[i + 1, 1] - arr[i, 1]
    nrm = math.hypot(float(vx), float(vy))
    if nrm > 1e-6:
      dx[i], dy[i] = vx / nrm, vy / nrm
  dx[-1], dy[-1] = dx[-2], dy[-2]

  xs, ys, zs = arr[:, 0], arr[:, 1], np.full(P, z_val, dtype=np.float32)
  ids = np.full(P, rg_id, dtype=np.int32)
  types_a = np.full(P, int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY), dtype=np.int32)
  valid = np.ones(P, dtype=np.bool_)

  if extra_iso is not None:
    ix, iy, iz = extra_iso
    xs = np.concatenate([xs, np.array([ix], dtype=np.float32)])
    ys = np.concatenate([ys, np.array([iy], dtype=np.float32)])
    zs = np.concatenate([zs, np.array([iz], dtype=np.float32)])
    dx = np.concatenate([dx, np.array([1.0], dtype=np.float32)])
    dy = np.concatenate([dy, np.array([0.0], dtype=np.float32)])
    ids = np.concatenate([ids, np.array([rg_id + 99], dtype=np.int32)])
    types_a = np.concatenate([types_a, np.array([int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY)], dtype=np.int32)])
    valid = np.concatenate([valid, np.array([True], dtype=np.bool_)])

  return datatypes.RoadgraphPoints(
      x=jnp.asarray(xs),
      y=jnp.asarray(ys),
      z=jnp.asarray(zs),
      dir_x=jnp.asarray(dx),
      dir_y=jnp.asarray(dy),
      dir_z=jnp.zeros_like(jnp.asarray(xs)),
      types=jnp.asarray(types_a),
      ids=jnp.asarray(ids),
      valid=jnp.asarray(valid),
  )


_JIT_COMPUTE_SD = waymax.jit(
    _rg_metrics.compute_signed_distance_to_nearest_road_edge_point
)
_JIT_IS_OFFROAD = waymax.jit(_rg_metrics.is_offroad)
_JIT_SD_1D_ALGO = jax.jit(_rg_metrics._signed_dist_block_algo_exact)
_JIT_SD_B_ALGO = jax.jit(_rg_metrics._signed_dist_batched_algo_exact)
_JIT_SD_1D_MATH = jax.jit(_rg_metrics._signed_dist_block_math_exact)
_JIT_SD_B_MATH = jax.jit(_rg_metrics._signed_dist_batched_math_exact)


@forall(
    rot=floats(-math.pi, math.pi, width=32),
    tx=floats(-50.0, 50.0, width=32),
    ty=floats(-50.0, 50.0, width=32),
    notch=floats(4.0, 8.0, width=32),
    num_q=sampled_from((6, 20)),
    seed=integers(0, 100_000),
    trials=12,
)
def test_bug08_math_exact_nonconvex_polygon_sdf_and_isolated_edge(
    rot, tx, ty, notch, num_q, seed
):
  """[WAYMAXFX-BUG-08] math_exact SDF matches FP64 non-convex CCW polygon SDF (concave/seam/iso)."""
  verts = _make_ccw_l_polygon(rot, tx, ty, notch)
  verts_f32_as_f64 = verts.astype(np.float32).astype(np.float64)
  rg = _polygon_to_roadgraph(verts)
  rng = np.random.default_rng(seed)

  # Sample queries around reflex corner, closing seam, interior, and exterior.
  q_local = rng.uniform(-3.0, 15.0, size=(num_q, 2))
  # Explicitly target near reflex corner (notch, notch) and seam (0, 0).
  q_local[0] = [notch - 0.5, notch - 0.5]  # strictly inside near reflex corner
  q_local[1] = [notch + 0.5, notch + 0.5]  # strictly outside in reflex pocket
  q_local[2] = [0.5, 0.5]                  # inside near closing seam
  q_local[3] = [-0.5, -0.5]                # outside near closing seam
  c, s = math.cos(rot), math.sin(rot)
  r = np.array([[c, -s], [s, c]], dtype=np.float64)
  q_xy = ((q_local @ r.T) + np.array([tx, ty])).astype(np.float32)
  q_xyz = np.concatenate([q_xy, np.zeros((num_q, 1), dtype=np.float32)], axis=-1)

  ref = _fp64_polygon_sdf(q_xy.astype(np.float64), verts_f32_as_f64)
  with mode.precision_mode('math_exact'):
    got_1d = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg, 2.0))
    edge_mask = rg.valid & datatypes.is_road_edge(rg.types)
    got_batched = np.asarray(
        _JIT_SD_B_MATH(
            jnp.asarray(q_xy[:, 0])[None, :],
            jnp.asarray(q_xy[:, 1])[None, :],
            jnp.zeros((1, num_q), dtype=jnp.float32),
            rg.x[None, :],
            rg.y[None, :],
            rg.z[None, :],
            edge_mask[None, :],
            rg.dir_x[None, :],
            rg.dir_y[None, :],
            rg.ids[None, :],
            2.0,
        )[0]
    )

  np.testing.assert_allclose(got_1d, got_batched, atol=1e-6, rtol=0.0)
  away = np.abs(ref) > 1e-3
  assert np.all(np.sign(got_1d[away]) == np.sign(ref[away]))
  np.testing.assert_allclose(got_1d[away], ref[away], atol=1e-4, rtol=0.0)

  # Isolated single-point road edge far away competes accurately for a query next to it.
  rg_iso = _polygon_to_roadgraph(verts, extra_iso=(500.0, 500.0, 0.0))
  q_iso = jnp.array([[500.0, 499.0, 0.0], [500.0, 501.0, 0.0]], dtype=jnp.float32)
  with mode.precision_mode('math_exact'):
    sd_iso = np.asarray(_JIT_COMPUTE_SD(q_iso, rg_iso, 2.0))
  # dir=(1,0) => outward right-hand normal=(0,-1), so y=499 is +1.0 (offroad) and y=501 is -1.0.
  np.testing.assert_allclose(sd_iso, np.array([1.0, -1.0], dtype=np.float32), atol=1e-5)


@forall(
    shift_x=floats(1.5e4, 1e6, special=(1.5e4, 1e5, 5e5, 1e6), width=32),
    shift_y=floats(1.5e4, 1e6, special=(1.5e4, 1e5, 5e5, 1e6), width=32),
    angle=floats(0.2, 1.3, width=32),
    offset=floats(0.05, 2.0, special=(0.05, 0.1, 0.5, 2.0), width=32),
    side=sampled_from((-1.0, 1.0)),
    num_q=sampled_from((4, 20)),
    trials=30,
)
def test_bug11_math_exact_roadgraph_sdf_utm_no_cancellation(
    shift_x, shift_y, angle, offset, side, num_q
):
  """[WAYMAXFX-BUG-11] math_exact roadgraph SDF avoids FP32 cancellation at UTM shifts up to 1e6."""
  c, s = math.cos(angle), math.sin(angle)
  p0 = np.array([shift_x, shift_y], dtype=np.float32)
  p1 = np.array([shift_x + 20.0 * c, shift_y + 20.0 * s], dtype=np.float32)
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray([p0[0], p1[0]], dtype=jnp.float32),
      y=jnp.asarray([p0[1], p1[1]], dtype=jnp.float32),
      z=jnp.zeros((2,), dtype=jnp.float32),
      dir_x=jnp.full((2,), c, dtype=jnp.float32),
      dir_y=jnp.full((2,), s, dtype=jnp.float32),
      dir_z=jnp.zeros((2,), dtype=jnp.float32),
      types=jnp.full((2,), int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY), dtype=jnp.int32),
      ids=jnp.full((2,), 7, dtype=jnp.int32),
      valid=jnp.ones((2,), dtype=jnp.bool_),
  )
  # Query along segment midpoint shifted by exact right-hand normal n=(sy, -sx)/|s|.
  sx64 = float(p1[0]) - float(p0[0])
  sy64 = float(p1[1]) - float(p0[1])
  l64 = math.hypot(sx64, sy64)
  nx64, ny64 = sy64 / l64, -sx64 / l64
  mid_x = float(p0[0]) + 0.5 * sx64 + side * offset * nx64
  mid_y = float(p0[1]) + 0.5 * sy64 + side * offset * ny64
  qx_f32 = np.float32(mid_x)
  qy_f32 = np.float32(mid_y)
  q_xyz = np.broadcast_to(
      np.array([qx_f32, qy_f32, 0.0], dtype=np.float32), (num_q, 3)
  ).copy()

  # FP64 reference evaluated on the exact float32-quantized coordinates.
  rx64 = float(qx_f32) - float(p0[0])
  ry64 = float(qy_f32) - float(p0[1])
  t64 = min(1.0, max(0.0, (rx64 * sx64 + ry64 * sy64) / (l64 * l64)))
  vx64 = rx64 - t64 * sx64
  vy64 = ry64 - t64 * sy64
  dot64 = vx64 * nx64 + vy64 * ny64
  ref_sd = math.hypot(vx64, vy64) * (1.0 if dot64 > 0 else (-1.0 if dot64 < 0 else 0.0))

  with mode.precision_mode('math_exact'):
    got_1d = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg, 2.0))
    edge_mask = rg.valid & datatypes.is_road_edge(rg.types)
    got_b = np.asarray(
        _JIT_SD_B_MATH(
            jnp.asarray(q_xyz[:, 0])[None, :],
            jnp.asarray(q_xyz[:, 1])[None, :],
            jnp.asarray(q_xyz[:, 2])[None, :],
            rg.x[None, :],
            rg.y[None, :],
            rg.z[None, :],
            edge_mask[None, :],
            rg.dir_x[None, :],
            rg.dir_y[None, :],
            rg.ids[None, :],
            2.0,
        )[0]
    )

  assert abs(float(got_1d[0]) - ref_sd) < 1e-5
  assert np.sign(float(got_1d[0])) == np.sign(ref_sd)
  np.testing.assert_array_equal(got_1d, got_b)


@forall(
    eps=sampled_from((0.0, 1e-7, 1e-6)),
    rot=floats(-math.pi, math.pi, width=32),
    num_q=sampled_from((6, 20)),
    trials=12,
)
def test_bug12_degenerate_interior_segment_preserves_closed_ring_sdf(eps, rot, num_q):
  """[WAYMAXFX-BUG-12] Degenerate <=1e-6 interior segment does not corrupt closed-polygon ring wrap."""
  verts = _make_ccw_l_polygon(rot, 5.0, -3.0, 6.0)
  rg_clean = _polygon_to_roadgraph(verts, dup_interior_eps=None)
  rg_dup = _polygon_to_roadgraph(verts, dup_interior_eps=eps)

  c, s = math.cos(rot), math.sin(rot)
  r = np.array([[c, -s], [s, c]], dtype=np.float64)
  base_q = np.array([
      [5.5, 5.5], [6.5, 6.5], [0.4, 0.4], [-0.4, -0.4],
      [6.0 - 0.3, 6.0 + 0.3], [6.0 + 0.3, 6.0 - 0.3],
  ], dtype=np.float64)
  q_local = np.vstack([base_q] * ((num_q + len(base_q) - 1) // len(base_q)))[:num_q]
  q_xy = ((q_local @ r.T) + np.array([5.0, -3.0])).astype(np.float32)
  q_xyz = np.concatenate([q_xy, np.zeros((num_q, 1), dtype=np.float32)], axis=-1)

  with mode.precision_mode('math_exact'):
    sd_clean = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg_clean, 2.0))
    sd_dup_1d = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg_dup, 2.0))
    em = rg_dup.valid & datatypes.is_road_edge(rg_dup.types)
    sd_dup_b = np.asarray(
        _JIT_SD_B_MATH(
            jnp.asarray(q_xyz[:, 0])[None, :],
            jnp.asarray(q_xyz[:, 1])[None, :],
            jnp.asarray(q_xyz[:, 2])[None, :],
            rg_dup.x[None, :],
            rg_dup.y[None, :],
            rg_dup.z[None, :],
            em[None, :],
            rg_dup.dir_x[None, :],
            rg_dup.dir_y[None, :],
            rg_dup.ids[None, :],
            2.0,
        )[0]
    )

  np.testing.assert_allclose(sd_dup_1d, sd_clean, atol=1e-5, rtol=0.0)
  np.testing.assert_allclose(sd_dup_b, sd_clean, atol=1e-5, rtol=0.0)
  assert np.all(np.sign(sd_dup_1d) == np.sign(sd_clean))


@forall(
    layout=sampled_from(('open_open', 'open_closed')),
    num_q=sampled_from((6, 20)),
    shift=floats(-20.0, 20.0, width=32),
    trials=25,
)
def test_bug13_noncontiguous_same_id_runs_zero_cross_gap_wrap(layout, num_q, shift):
  """[WAYMAXFX-BUG-13] Non-contiguous same-ID road-edge runs match distinct-ID runs."""
  if layout == 'open_open':
    # Run 1: (0,0)->(5,0)->(5,5); gap (valid=False); Run 2: (10,5)->(0,5)->(0,0) (meets (0,0)!)
    pts = np.array([
        [0, 0], [5, 0], [5, 5],
        [99, 99],  # invalid gap
        [10, 5], [0, 5], [0, 0],
    ], dtype=np.float32) + shift
    valid = np.array([True, True, True, False, True, True, True], dtype=np.bool_)
    ids_same = np.array([42, 42, 42, 42, 42, 42, 42], dtype=np.int32)
    ids_diff = np.array([42, 42, 42, 0, 43, 43, 43], dtype=np.int32)
  else:
    # Run 1: open line; gap; Run 2: closed square sharing same ID.
    pts = np.array([
        [0, 0], [4, 0],
        [99, 99],  # invalid gap
        [0, 0], [10, 0], [10, 10], [0, 10], [0, 0],
    ], dtype=np.float32) + shift
    valid = np.array([True, True, False, True, True, True, True, True], dtype=np.bool_)
    ids_same = np.full(len(pts), 42, dtype=np.int32)
    ids_diff = np.array([42, 42, 0, 43, 43, 43, 43, 43], dtype=np.int32)

  def _mk_rg(ids_a):
    P = len(pts)
    return datatypes.RoadgraphPoints(
        x=jnp.asarray(pts[:, 0]),
        y=jnp.asarray(pts[:, 1]),
        z=jnp.zeros(P, dtype=jnp.float32),
        dir_x=jnp.ones(P, dtype=jnp.float32),
        dir_y=jnp.zeros(P, dtype=jnp.float32),
        dir_z=jnp.zeros(P, dtype=jnp.float32),
        types=jnp.full(P, int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY), dtype=jnp.int32),
        ids=jnp.asarray(ids_a),
        valid=jnp.asarray(valid),
    )

  rg_same = _mk_rg(ids_same)
  rg_diff = _mk_rg(ids_diff)
  base_q = np.array([
      [-0.3, -0.3], [0.3, 0.3], [-0.3, 0.3], [0.3, -0.3], [2.0, -0.5], [2.0, 0.5]
  ], dtype=np.float32) + shift
  q_xy = np.vstack([base_q] * ((num_q + 5) // 6))[:num_q]
  q_xyz = np.concatenate([q_xy, np.zeros((num_q, 1), dtype=np.float32)], axis=-1)

  with mode.precision_mode('math_exact'):
    sd_same_1d = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg_same, 2.0))
    sd_diff_1d = np.asarray(_JIT_COMPUTE_SD(jnp.asarray(q_xyz), rg_diff, 2.0))
    em = rg_same.valid & datatypes.is_road_edge(rg_same.types)
    sd_same_b = np.asarray(
        _JIT_SD_B_MATH(
            jnp.asarray(q_xyz[:, 0])[None, :],
            jnp.asarray(q_xyz[:, 1])[None, :],
            jnp.asarray(q_xyz[:, 2])[None, :],
            rg_same.x[None, :],
            rg_same.y[None, :],
            rg_same.z[None, :],
            em[None, :],
            rg_same.dir_x[None, :],
            rg_same.dir_y[None, :],
            rg_same.ids[None, :],
            2.0,
        )[0]
    )

  np.testing.assert_allclose(sd_same_1d, sd_diff_1d, atol=1e-6, rtol=0.0)
  np.testing.assert_allclose(sd_same_b, sd_diff_1d, atol=1e-6, rtol=0.0)


@forall(
    z_stretch=sampled_from((0.3, 0.7, 1.3, 1.7, 2.0, 3.0)),
    num_q=sampled_from((4, 20)),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug27_non_pow2_z_stretch_0ulp_parity_block_vs_batched(z_stretch, num_q, seed):
  """[WAYMAXFX-BUG-27] Non-power-of-two z_stretch matches pass-1 sz bit-for-bit across block/batched."""
  rng = np.random.default_rng(seed)
  P = 24
  p0x = jnp.asarray(rng.uniform(-20.0, 20.0, size=P).astype(np.float32))
  p0y = jnp.asarray(rng.uniform(-20.0, 20.0, size=P).astype(np.float32))
  p0z = jnp.asarray(rng.uniform(-5.0, 5.0, size=P).astype(np.float32))
  dir_x = jnp.ones(P, dtype=jnp.float32)
  dir_y = jnp.zeros(P, dtype=jnp.float32)
  ids = jnp.asarray(np.repeat(np.arange(4, dtype=np.int32), 6))
  # Mix valid multi-segment and isolated single points.
  edge_mask_np = np.ones(P, dtype=np.bool_)
  edge_mask_np[[5, 11, 17, 22]] = False
  edge_mask = jnp.asarray(edge_mask_np)
  qx = jnp.asarray(rng.uniform(-20.0, 20.0, size=num_q).astype(np.float32))
  qy = jnp.asarray(rng.uniform(-20.0, 20.0, size=num_q).astype(np.float32))
  qz = jnp.asarray(rng.uniform(-5.0, 5.0, size=num_q).astype(np.float32))

  sd_1d = np.asarray(
      _JIT_SD_1D_MATH(qx, qy, qz, p0x, p0y, p0z, edge_mask, dir_x, dir_y, ids, z_stretch)
  )
  sd_b = np.asarray(
      _JIT_SD_B_MATH(
          qx[None, :],
          qy[None, :],
          qz[None, :],
          p0x[None, :],
          p0y[None, :],
          p0z[None, :],
          edge_mask[None, :],
          dir_x[None, :],
          dir_y[None, :],
          ids[None, :],
          z_stretch,
      )[0]
  )
  np.testing.assert_allclose(sd_1d, sd_b, atol=0.0, rtol=0.0)


@forall(
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug28_optimization_barrier_parity_and_hlo(seed):
  """[WAYMAXFX-BUG-28] optimization_barrier preserves 0-ULP parity Q<=16 vs Q>16 & emits opt-barrier."""
  rng = np.random.default_rng(seed)
  P = 32
  Q = 24
  p0x = jnp.asarray(rng.uniform(-30.0, 30.0, size=P).astype(np.float32))
  p0y = jnp.asarray(rng.uniform(-30.0, 30.0, size=P).astype(np.float32))
  p0z = jnp.asarray(rng.uniform(-3.0, 3.0, size=P).astype(np.float32))
  dir_x = jnp.ones(P, dtype=jnp.float32)
  dir_y = jnp.zeros(P, dtype=jnp.float32)
  ids = jnp.asarray(np.repeat(np.arange(4, dtype=np.int32), 8))
  em = jnp.ones(P, dtype=jnp.bool_)
  qx = jnp.asarray(rng.uniform(-30.0, 30.0, size=Q).astype(np.float32))
  qy = jnp.asarray(rng.uniform(-30.0, 30.0, size=Q).astype(np.float32))
  qz = jnp.asarray(rng.uniform(-3.0, 3.0, size=Q).astype(np.float32))

  full_1d = np.asarray(_JIT_SD_1D_MATH(qx, qy, qz, p0x, p0y, p0z, em, dir_x, dir_y, ids, 2.0))
  # Compare Q=24 (>16, with optimization_barrier) against 8-wide aligned slices Q=16 and Q=8 (<=16).
  part_16 = np.asarray(
      _JIT_SD_1D_MATH(qx[:16], qy[:16], qz[:16], p0x, p0y, p0z, em, dir_x, dir_y, ids, 2.0)
  )
  part_8 = np.asarray(
      _JIT_SD_1D_MATH(qx[16:], qy[16:], qz[16:], p0x, p0y, p0z, em, dir_x, dir_y, ids, 2.0)
  )
  np.testing.assert_array_equal(full_1d, np.concatenate([part_16, part_8]))

  if seed % 7 == 0:
    # Check lowered HLO emits optimization_barrier for Q > 16.
    hlo = jax.jit(_rg_metrics._argmin_math_1d).lower(
        qx, qy, qz, p0x, p0y, p0z, em, ids, jnp.float32(2.0)
    ).as_text()
    assert 'optimization_barrier' in hlo or 'opt-barrier' in hlo


@forall(
    base=integers(50, 400),
    prec=sampled_from(('algo_exact', 'math_exact')),
    q_sign=sampled_from((-1.0, 1.0)),
    trials=4,
)
def test_bug37_windowed_roadgraph_overflow_maps_to_global_zero(base, prec, q_sign):
  """[WAYMAXFX-BUG-37] Windowed roadgraph SDF maps all-+inf overflow winners to global index 0."""
  P = _rg_metrics._ROAD_EDGE_WINDOW_SIZE + 512  # > 8192 -> triggers windowing for Q > 16
  Q = 20
  p0x = np.zeros(P, dtype=np.float32)
  p0y = np.zeros(P, dtype=np.float32)
  p0z = np.zeros(P, dtype=np.float32)
  dir_x = np.zeros(P, dtype=np.float32)
  dir_y = np.zeros(P, dtype=np.float32)
  ids = np.zeros(P, dtype=np.int32)
  types_a = np.zeros(P, dtype=np.int32)
  valid = np.zeros(P, dtype=np.bool_)

  # Opposite tangents at index 0 vs start = base - 1.
  dir_x[0], dir_y[0] = 1.0, 0.0
  start = base - 1
  dir_x[start], dir_y[start] = -1.0, 0.0

  # Active road edges in [base, base + 16).
  for k in range(16):
    idx = base + k
    p0x[idx] = float(k * 2.0)
    p0y[idx] = 0.0
    dir_x[idx] = 1.0
    ids[idx] = 55
    types_a[idx] = int(datatypes.MapElementIds.ROAD_EDGE_BOUNDARY)
    valid[idx] = True

  qx = np.full(Q, q_sign * 1e20, dtype=np.float32)
  qy = np.full(Q, q_sign * 1e20, dtype=np.float32)
  qz = np.zeros(Q, dtype=np.float32)
  # Include normal query too.
  qx[-1], qy[-1] = 4.0, 1.5

  p0x_j, p0y_j, p0z_j = jnp.asarray(p0x), jnp.asarray(p0y), jnp.asarray(p0z)
  dx_j, dy_j, ids_j = jnp.asarray(dir_x), jnp.asarray(dir_y), jnp.asarray(ids)
  em_j = jnp.asarray(valid) & datatypes.is_road_edge(jnp.asarray(types_a))
  qx_j, qy_j, qz_j = jnp.asarray(qx), jnp.asarray(qy), jnp.asarray(qz)

  # Unwindowed reference: evaluate single query slice (Q=1 <= 16 -> no windowing).
  if prec == 'algo_exact':
    got_1d = np.asarray(
        _JIT_SD_1D_ALGO(qx_j, qy_j, qz_j, p0x_j, p0y_j, p0z_j, em_j, dx_j, dy_j, ids_j, 2.0)
    )
    got_b = np.asarray(
        _JIT_SD_B_ALGO(
            qx_j[None, :], qy_j[None, :], qz_j[None, :],
            p0x_j[None, :], p0y_j[None, :], p0z_j[None, :],
            em_j[None, :], dx_j[None, :], dy_j[None, :], ids_j[None, :], 2.0,
        )[0]
    )
    ref_0 = np.asarray(
        _JIT_SD_1D_ALGO(
            qx_j[:1], qy_j[:1], qz_j[:1], p0x_j, p0y_j, p0z_j, em_j, dx_j, dy_j, ids_j, 2.0
        )
    )[0]
  else:
    got_1d = np.asarray(
        _JIT_SD_1D_MATH(qx_j, qy_j, qz_j, p0x_j, p0y_j, p0z_j, em_j, dx_j, dy_j, ids_j, 2.0)
    )
    got_b = np.asarray(
        _JIT_SD_B_MATH(
            qx_j[None, :], qy_j[None, :], qz_j[None, :],
            p0x_j[None, :], p0y_j[None, :], p0z_j[None, :],
            em_j[None, :], dx_j[None, :], dy_j[None, :], ids_j[None, :], 2.0,
        )[0]
    )
    ref_0 = np.asarray(
        _JIT_SD_1D_MATH(
            qx_j[:1], qy_j[:1], qz_j[:1], p0x_j, p0y_j, p0z_j, em_j, dx_j, dy_j, ids_j, 2.0
        )
    )[0]

  np.testing.assert_array_equal(got_1d, got_b)
  assert np.sign(got_1d[0]) == np.sign(ref_0)
  np.testing.assert_array_equal(got_1d[0], ref_0)


@forall(
    cx=floats(-2.0, 14.0, width=32),
    cy=floats(-2.0, 14.0, width=32),
    seed=integers(0, 100_000),
    trials=6,
)
def test_bug45_mixed_f64_f32_4corner_math_exact_under_x64(cx, cy, seed):
  """[WAYMAXFX-BUG-45] Mixed float64/float32 4-corner math_exact SDF & is_offroad succeed under x64."""
  del seed
  verts = _make_ccw_l_polygon(0.3, 0.0, 0.0, 6.0)
  rg_base = _polygon_to_roadgraph(verts)
  cx_f, cy_f = float(cx), float(cy)

  results_sd: dict[tuple[bool, bool], np.ndarray] = {}
  with jax.enable_x64(True), mode.precision_mode('math_exact'):
    for q_f64 in (False, True):
      for rg_f64 in (False, True):
        corners = np.array(
            [
                [cx_f - 1.0, cy_f - 0.5, 0.0],
                [cx_f + 1.0, cy_f - 0.5, 0.0],
                [cx_f + 1.0, cy_f + 0.5, 0.0],
                [cx_f - 1.0, cy_f + 0.5, 0.0],
            ],
            dtype=np.float64 if q_f64 else np.float32,
        )
        rg_dt = jnp.float64 if rg_f64 else jnp.float32
        q_dt = jnp.float64 if q_f64 else jnp.float32
        rg = rg_base.replace(
            x=rg_base.x.astype(rg_dt),
            y=rg_base.y.astype(rg_dt),
            z=rg_base.z.astype(rg_dt),
            dir_x=rg_base.dir_x.astype(rg_dt),
            dir_y=rg_base.dir_y.astype(rg_dt),
            dir_z=rg_base.dir_z.astype(rg_dt),
        )
        q = jnp.asarray(corners, dtype=q_dt)
        sd_1d = _JIT_COMPUTE_SD(q, rg, 2.0)
        expected_dt = jnp.float64 if (q_f64 or rg_f64) else jnp.float32
        assert sd_1d.dtype == expected_dt
        results_sd[(q_f64, rg_f64)] = np.asarray(sd_1d, dtype=np.float64)

        # Batched is_offroad on 1-agent trajectory (4 corners) exercises _argmin_math_batched too.
        traj = datatypes.Trajectory(
            x=jnp.full((1, 1, 1), cx_f, dtype=q_dt),
            y=jnp.full((1, 1, 1), cy_f, dtype=q_dt),
            z=jnp.zeros((1, 1, 1), dtype=q_dt),
            vel_x=jnp.zeros((1, 1, 1), dtype=q_dt),
            vel_y=jnp.zeros((1, 1, 1), dtype=q_dt),
            yaw=jnp.zeros((1, 1, 1), dtype=q_dt),
            valid=jnp.ones((1, 1, 1), dtype=jnp.bool_),
            timestamp_micros=jnp.zeros((1, 1, 1), dtype=jnp.int32),
            length=jnp.full((1, 1, 1), 2.0, dtype=q_dt),
            width=jnp.full((1, 1, 1), 1.0, dtype=q_dt),
            height=jnp.full((1, 1, 1), 1.5, dtype=q_dt),
        )
        rg_b = jax.tree.map(lambda a: a[None, :], rg)
        off = _JIT_IS_OFFROAD(traj, rg_b)
        assert off.dtype == jnp.bool_
        assert bool(off[0, 0]) == bool(np.any(np.asarray(sd_1d) > 0.0))

  ref_f64 = results_sd[(True, True)]
  for combo in ((False, False), (False, True), (True, False)):
    np.testing.assert_allclose(results_sd[combo], ref_f64, atol=1e-4, rtol=1e-4)


_JIT_ROUTE_MIN_SQ = waymax.jit(_route_metrics._compute_sdc_paths_min_sq)
_JIT_PROG_ONLY = waymax.jit(_PROG_METRIC.compute)


@forall(
    qx=floats(-10.0, 50.0, special=(10.0, 20.0, 30.0, 40.0), width=32),
    qy=floats(-10.0, 10.0, special=(0.0, 3.0, -3.0), width=32),
    num_pts=sampled_from((1, 2, 7)),
    trials=25,
)
def test_bug09_route_metrics_math_exact_poly_ids_and_arc_interp(qx, qy, num_pts):
  """[WAYMAXFX-BUG-09] math_exact route metrics respect poly_ids/gaps/isolated pts & linear arc interp."""
  # Construct a path with two discontinuous segments (id=1 at x in [0,10], id=2 at x in [30,40]),
  # an invalid gap, and an isolated valid vertex at index P-1.
  if num_pts == 1:
    px = np.array([15.0], dtype=np.float32)
    py = np.array([0.0], dtype=np.float32)
    pids = np.array([1], dtype=np.int32)
    pvalid = np.array([True], dtype=np.bool_)
    parc = np.array([5.0], dtype=np.float32)
  elif num_pts == 2:
    # Different IDs -> two isolated vertices, MUST NOT bridge [0, 40]!
    px = np.array([0.0, 40.0], dtype=np.float32)
    py = np.array([0.0, 0.0], dtype=np.float32)
    pids = np.array([1, 2], dtype=np.int32)
    pvalid = np.array([True, True], dtype=np.bool_)
    parc = np.array([0.0, 40.0], dtype=np.float32)
  else:
    px = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 25.0], dtype=np.float32)
    py = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0], dtype=np.float32)
    pids = np.array([1, 1, 1, 2, 2, 3, 4], dtype=np.int32)
    # Index 2 invalid, index 5 invalid, index 6 is an isolated valid vertex at P-1.
    pvalid = np.array([True, True, False, True, True, False, True], dtype=np.bool_)
    parc = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32)

  # Exact FP64 distance to union of valid same-ID segments and isolated valid vertices.
  best_d2 = float('inf')
  best_arc = 0.0
  for k in range(num_pts):
    if not pvalid[k]:
      continue
    # Isolated vertex distance
    d2 = (float(qx) - float(px[k])) ** 2 + (float(qy) - float(py[k])) ** 2
    if d2 < best_d2:
      best_d2 = d2
      best_arc = float(parc[k])
    if k + 1 < num_pts and pvalid[k + 1] and pids[k] == pids[k + 1]:
      sx = float(px[k + 1]) - float(px[k])
      sy = float(py[k + 1]) - float(py[k])
      l2 = sx * sx + sy * sy
      if l2 > 1e-10:
        t = min(1.0, max(0.0, ((float(qx) - float(px[k])) * sx + (float(qy) - float(py[k])) * sy) / l2))
        dx = (float(qx) - float(px[k])) - t * sx
        dy = (float(qy) - float(py[k])) - t * sy
        sd2 = dx * dx + dy * dy
        if sd2 < best_d2:
          best_d2 = sd2
          best_arc = float(parc[k]) + t * (float(parc[k + 1]) - float(parc[k]))

  paths = datatypes.Paths(
      x=jnp.asarray(px)[None, :],
      y=jnp.asarray(py)[None, :],
      z=jnp.zeros((1, num_pts), dtype=jnp.float32),
      ids=jnp.asarray(pids)[None, :],
      valid=jnp.asarray(pvalid)[None, :],
      arc_length=jnp.asarray(parc)[None, :],
      on_route=jnp.ones((1, 1), dtype=jnp.bool_),
  )
  with mode.precision_mode('math_exact'):
    got_sq = float(_JIT_ROUTE_MIN_SQ(jnp.float32(qx), jnp.float32(qy), paths)[0])
    assert abs(math.sqrt(got_sq) - math.sqrt(best_d2)) < 1e-4

    # Check linear arc_length interpolation in ProgressionMetric on segment [0, 10] when num_pts == 7.
    if num_pts == 7:
      st = _make_compact_state(batch_shape=(), N=1, T=3, P=4, M=1, L=7, include_paths=True, timestep_val=1)
      lx = jnp.array([[0.0, 5.0, 10.0]], dtype=jnp.float32)
      ly = jnp.zeros((1, 3), dtype=jnp.float32)
      sx = jnp.array([[0.0, qx, 10.0]], dtype=jnp.float32)
      sy = jnp.array([[0.0, qy, 0.0]], dtype=jnp.float32)
      st2 = st.replace(
          log_trajectory=st.log_trajectory.replace(x=lx, y=ly),
          sim_trajectory=st.sim_trajectory.replace(x=sx, y=sy),
          sdc_paths=paths,
      )
      prog = float(_JIT_PROG_ONLY(st2).value)
      expected_prog = 1.0 if abs(best_arc - 10.0) < 1e-5 else best_arc / 10.0
      assert abs(prog - expected_prog) < 1e-3


@forall(
    N=sampled_from((3, 6)),
    shift=floats(5e3, 1.5e4, width=32),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug81_overlap_compute_bypasses_cuda_ffi_in_math_exact(N, shift, seed):
  """[WAYMAXFX-BUG-81] OverlapMetric.compute_overlap bypasses algo_exact CUDA FFI in math_exact."""
  rng = np.random.default_rng(seed)
  st = _make_compact_state(batch_shape=(), N=N, T=2, P=4, include_paths=False, timestep_val=0)
  xs = shift + rng.uniform(-3.0, 3.0, size=(N, 2)).astype(np.float32)
  ys = shift + rng.uniform(-3.0, 3.0, size=(N, 2)).astype(np.float32)
  yaws = rng.uniform(-np.pi, np.pi, size=(N, 2)).astype(np.float32)
  st = st.replace(sim_trajectory=st.sim_trajectory.replace(x=jnp.asarray(xs), y=jnp.asarray(ys), yaw=jnp.asarray(yaws)))

  with (
      mode.precision_mode('math_exact'),
      mock.patch.object(_ck, 'is_available', return_value=True),
      mock.patch.object(
          _ck, 'overlap_any_all_cuda', side_effect=AssertionError('must not call CUDA FFI in math_exact')
      ),
      mock.patch.object(
          _ck, 'overlap_sdc_algo_cuda', side_effect=AssertionError('must not call CUDA FFI in math_exact')
      ),
  ):
    all_res = _JIT_OV_ALL(st)
    sdc_res = _JIT_OV_SDC(st)
    assert float(all_res.value[0]) == float(sdc_res.value)
    assert bool(all_res.valid[0]) == bool(sdc_res.valid)


@waymax.jit
def _bug17_free_fn(x):
  return x + (1.0 if mode.is_math_exact() else 0.0)


class _Bug17Holder:
  def __init__(self, bias: float) -> None:
    self.bias = bias

  @waymax.jit
  def eval_fn(self, x):
    return x + self.bias + (10.0 if mode.is_math_exact() else 0.0)


_BUG17_H1 = _Bug17Holder(1.0)
_BUG17_H2 = _Bug17Holder(2.0)


def _get_bug17_dm_env():
  st = _make_compact_state(batch_shape=(), N=2, T=8, P=4, include_paths=False, timestep_val=0)
  vx = jnp.full((2, 8), 20.0, dtype=jnp.float32)
  vy = jnp.zeros((2, 8), dtype=jnp.float32)
  yaw = jnp.zeros((2, 8), dtype=jnp.float32)
  st = st.replace(
      log_trajectory=st.log_trajectory.replace(vel_x=vx, vel_y=vy, yaw=yaw),
      sim_trajectory=st.sim_trajectory.replace(vel_x=vx, vel_y=vy, yaw=yaw),
  )

  def _inf_gen():
    while True:
      yield st

  env_cfg = config.EnvironmentConfig(
      max_num_objects=2, init_steps=2, compute_reward=False,
      metrics=config.MetricsConfig(metrics_to_run=('offroad',)),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(dt=0.5), env_cfg)
  return dm_env_wrapper.DMEnvWrapper(_inf_gen(), pae)


_BUG17_DM_ENV_CACHE: list[Any] = []


@forall(
    seq=lists(sampled_from(('algo_exact', 'math_exact')), min_size=3, max_size=6),
    bad_mode=sampled_from(('fast', 'exact', 'fp32', 'math', 'algo', '')),
    x_in=floats(-10.0, 10.0, width=32),
    trials=12,
)
def test_bug17_mode_jit_cache_isolation_and_config_validation(seq, bad_mode, x_in):
  """[WAYMAXFX-BUG-17] Mode switches never reuse stale JIT executables; invalid precision_mode raises."""
  # 1. Fail-fast EnvironmentConfig.precision_mode validation.
  with pytest.raises(ValueError):
    config.EnvironmentConfig(precision_mode=bad_mode)

  # 2. Free function & bound methods @waymax.jit across dynamic mode toggles.
  for m_name in seq:
    with mode.precision_mode(m_name):
      exp_flag = 1.0 if m_name == 'math_exact' else 0.0
      x32 = np.float32(x_in)
      assert float(_bug17_free_fn(jnp.float32(x_in))) == float(x32 + np.float32(exp_flag))
      assert float(_BUG17_H1.eval_fn(jnp.float32(x_in))) == float((x32 + np.float32(1.0)) + np.float32(10.0 * exp_flag))
      assert float(_BUG17_H2.eval_fn(jnp.float32(x_in))) == float((x32 + np.float32(2.0)) + np.float32(10.0 * exp_flag))

  # 3. DMEnvWrapper mode isolation under InvertibleBicycleModel curvature step.
  if not _BUG17_DM_ENV_CACHE:
    _BUG17_DM_ENV_CACHE.append(_get_bug17_dm_env())
  dm_env = _BUG17_DM_ENV_CACHE[0]
  act_arr = jnp.array([0.0, 0.25], dtype=jnp.float32)

  results_y: dict[str, float] = {}
  for m_name in seq:
    with mode.precision_mode(m_name):
      dm_env.reset()
      dm_env.step(act_arr)
      y_val = float(dm_env.simulation_state.sim_trajectory.y[0, 2])
      if m_name in results_y:
        assert y_val == results_y[m_name]
      else:
        results_y[m_name] = y_val
  if 'algo_exact' in results_y and 'math_exact' in results_y:
    assert abs(results_y['math_exact'] - results_y['algo_exact']) > 0.1


_BUG51_IMPORT_STMTS = (
    'import waymax',
    'import waymax.hardware',
    'import waymax.config',
    'import waymax.mode',
    'import waymax; import waymax.hardware; _ = waymax.__all__',
)


@forall(
    x_val=floats(-50.0, 50.0, width=32),
    trials=2,
)
def test_bug51_zero_jax_import_contract_and_lazy_jit(x_val):
  """[WAYMAXFX-BUG-51] Importing waymax / waymax.hardware never loads jax; waymax.jit is lazy."""
  env_sub = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
  x32 = float(np.float32(x_val))
  expected = float(np.float32(x32) + np.float32(1.0))
  for idx, import_stmt in enumerate(_BUG51_IMPORT_STMTS):
    # Every import statement verifies zero-JAX import contract & lazy decoration;
    # trigger actual JIT invocation on first & last statements to test lazy JAX load cleanly.
    trigger_jit = idx in (0, len(_BUG51_IMPORT_STMTS) - 1)
    tail = (
        'import numpy as np\n'
        f'res = f(np.float32({x32!r}))\n'
        f"assert 'jax' in sys.modules and float(res) == {expected!r}\n"
        if trigger_jit
        else ''
    )
    code = (
        f'{import_stmt}\n'
        'import sys\n'
        "assert 'jax' not in sys.modules, f'jax eagerly imported'\n"
        'import waymax\n'
        'for sym in waymax.__all__:\n'
        '  assert hasattr(waymax, sym), f"missing {sym}"\n'
        "assert 'jax' not in sys.modules\n"
        '@waymax.jit\n'
        'def f(x): return x + np.float32(1.0)\n'
        "assert 'jax' not in sys.modules\n"
        + tail
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=env_sub,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f'stmt={import_stmt!r} stderr={proc.stderr}\nstdout={proc.stdout}'


# ---------------------------------------------------------------------------
# Section 5: Agents (IDM), Environments, Wrappers, & Rollouts
# (BUG-26, BUG-30, BUG-31, BUG-32, BUG-33, BUG-34, BUG-35, BUG-56, BUG-62,
#  BUG-73, BUG-79, BUG-80, BUG-82, BUG-90, BUG-92)
# ---------------------------------------------------------------------------


def _idm_4d_reference_accel(
    policy: agents.IDMRoutePolicy,
    obj_curr: datatypes.Trajectory,
    cur_speed: jax.Array,
) -> np.ndarray:
  """Brute-force 4D pairwise-SAT reference oracle for lookahead_from_current_position=True."""
  num_obj = obj_curr.num_objects
  num_pts = max(0, int(policy.additional_headway_points))
  dist = float(policy.additional_lookahead_distance)
  spacings = jnp.linspace(0.0, dist, num=num_pts + 1, endpoint=True)
  x = obj_curr.x[..., 0]
  y = obj_curr.y[..., 0]
  l_arr = obj_curr.length[..., 0]
  w_arr = obj_curr.width[..., 0]
  yaw = obj_curr.yaw[..., 0]
  speed = obj_curr.speed[..., 0]
  valid = obj_curr.valid[..., 0]
  cx, sx = jnp.cos(yaw), jnp.sin(yaw)

  # Build (N, L, 5) headway probe boxes matching _add_headway_waypoints semantics.
  px = cx[:, None] * spacings[None, :] + x[:, None]
  py = sx[:, None] * spacings[None, :] + y[:, None]
  px = px.at[:, 0].set(x)
  py = py.at[:, 0].set(y)
  probes = jnp.stack([
      px,
      py,
      jnp.broadcast_to(l_arr[:, None], (num_obj, num_pts + 1)),
      jnp.broadcast_to(w_arr[:, None], (num_obj, num_pts + 1)),
      jnp.broadcast_to(yaw[:, None], (num_obj, num_pts + 1)),
  ], axis=-1)
  targets = jnp.stack([x, y, l_arr, w_arr, yaw], axis=-1)[:, None, :]
  coll = geometry.compute_pairwise_overlaps_two_sets(probes, targets)  # (N, N, L)
  self_mask = jnp.eye(num_obj, dtype=jnp.bool_)[:, :, None]
  coll = coll & valid[:, None, None] & valid[None, :, None] & (~self_mask)

  any_coll_t = jnp.any(coll, axis=-2)  # (N, L)
  dists_t = jnp.sqrt((x[:, None] - px) ** 2 + (y[:, None] - py) ** 2)
  lead_dist = jnp.min(jnp.where(any_coll_t, dists_t, jnp.inf), axis=-1)
  lead_dist = jnp.where(jnp.isfinite(lead_dist), lead_dist, -1.0)

  sp_tiled = jnp.broadcast_to(speed[None, :, None], coll.shape)
  v_at = jnp.where(coll & jnp.isfinite(sp_tiled), sp_tiled, jnp.inf)
  v_t = jnp.min(v_at, axis=-2)
  m_t = jnp.isfinite(v_t)
  has_v = jnp.any(m_t, axis=-1)
  k_v = jnp.argmax(m_t, axis=-1)
  lead_vel = jnp.where(has_v, v_t[jnp.arange(num_obj), k_v], -1.0)

  s_star = policy.min_spacing_s0 + jnp.maximum(
      0.0,
      cur_speed * policy.safe_time_headway
      + cur_speed * (cur_speed - lead_vel) / (2.0 * jnp.sqrt(policy.max_accel * policy.max_decel)),
  )
  s_star = jnp.where((lead_dist == -1.0) | (lead_vel == -1.0), 0.0, s_star)
  lead_dist_safe = jnp.where(lead_dist == 0.0, 0.1, lead_dist)
  return (
      policy.max_accel * (1.0 - (cur_speed / policy.desired_vel) ** policy.delta - (s_star / lead_dist_safe) ** 2)
  )


@functools.lru_cache(maxsize=16)
def _cached_idm_eval_fns(pts: int, lookahead: float):
  pol = agents.IDMRoutePolicy(
      lookahead_from_current_position=True,
      additional_lookahead_points=pts,
      additional_lookahead_distance=lookahead,
  )

  @jax.jit
  def _got(cur_traj):
    return pol._get_accel(cur_traj, cur_traj.xyz[..., 0, :], cur_traj.speed[..., 0], cur_traj)

  @jax.jit
  def _ref(cur_traj):
    return _idm_4d_reference_accel(pol, cur_traj, cur_traj.speed[..., 0])

  return _got, _ref


@forall(
    scenario=sampled_from(('near_parallel_grazing', 'utm_grazing', 'random_mixed', 'degenerate_ext')),
    pts=sampled_from((0, 10, 35)),
    lookahead=sampled_from((-5.0, 10.0)),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug34_idm_headway_sat_matches_4d_reference(scenario, pts, lookahead, seed):
  """[WAYMAXFX-BUG-34] IDMRoutePolicy._get_accel matches exact 4D SAT on grazing/UTM/negative lookahead."""
  rng = np.random.default_rng(seed)
  N = 4
  x = np.zeros((N, 1), dtype=np.float32)
  y = np.zeros((N, 1), dtype=np.float32)
  yaw = np.zeros((N, 1), dtype=np.float32)
  l_arr = np.full((N, 1), 4.0, dtype=np.float32)
  w_arr = np.full((N, 1), 2.0, dtype=np.float32)
  vx = np.full((N, 1), 8.0, dtype=np.float32)
  vy = np.zeros((N, 1), dtype=np.float32)

  if scenario == 'near_parallel_grazing':
    x[:, 0] = [0.0, 5.0, -4.0, 8.0]
    y[:, 0] = [0.0, np.float32(2.0 + 1e-7), 0.0, np.float32(-2.0 - 1e-7)]
    yaw[:, 0] = [0.0, np.float32(1.79e-7), 0.0, np.float32(-1.79e-7)]
  elif scenario == 'utm_grazing':
    lat_off = float(rng.uniform(-2e-4, 2e-4))
    x[:, 0] = [5000.0, 5006.0, 4997.0, 5003.0]
    y[:, 0] = [5000.0, np.float32(5002.0 + lat_off), 5000.0, np.float32(4998.0 - lat_off)]
    yaw[:, 0] = [0.0, 1e-4, 0.0, -1e-4]
  elif scenario == 'degenerate_ext':
    x[:, 0] = [0.0, 2.0, 4.0, -2.0]
    l_arr[:, 0] = [4.0, 0.0, -4.0, 4.0]
    w_arr[:, 0] = [2.0, 2.0, -2.0, 0.0]
  else:
    x[:, 0] = rng.uniform(-10.0, 10.0, size=N).astype(np.float32)
    y[:, 0] = rng.uniform(-5.0, 5.0, size=N).astype(np.float32)
    yaw[:, 0] = rng.uniform(-np.pi, np.pi, size=N).astype(np.float32)
    vx[:, 0] = rng.uniform(0.0, 15.0, size=N).astype(np.float32)

  cur_traj = datatypes.Trajectory(
      x=jnp.asarray(x),
      y=jnp.asarray(y),
      z=jnp.zeros((N, 1), dtype=jnp.float32),
      vel_x=jnp.asarray(vx),
      vel_y=jnp.asarray(vy),
      yaw=jnp.asarray(yaw),
      valid=jnp.ones((N, 1), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((N, 1), dtype=jnp.int32),
      length=jnp.asarray(l_arr),
      width=jnp.asarray(w_arr),
      height=jnp.full((N, 1), 1.5, dtype=jnp.float32),
  )
  got_fn, ref_fn = _cached_idm_eval_fns(pts, lookahead)
  got = np.asarray(got_fn(cur_traj))
  ref = np.asarray(ref_fn(cur_traj))
  np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


@functools.lru_cache(maxsize=8)
def _cached_idm_bug35_fn(use_cur: bool, pts: int):
  pol = agents.IDMRoutePolicy(
      lookahead_from_current_position=use_cur,
      max_lookahead=6,
      additional_lookahead_points=pts,
      additional_lookahead_distance=15.0 if use_cur else 6.0,
  )

  @jax.jit
  def _got(log_traj, cur_traj):
    return pol._get_accel(log_traj, cur_traj.xyz[..., 0, :], cur_traj.speed[..., 0], cur_traj)

  return pol, _got


@forall(
    v_ego=floats(4.0, 15.0, width=32),
    v_fin=floats(0.0, 12.0, width=32),
    cfg=sampled_from((('cur', 10), ('cur', 35), ('log', 5))),
    trials=20,
)
def test_bug35_idm_inf_speed_earlier_collision_uses_later_finite_speed(v_ego, v_fin, cfg):
  """[WAYMAXFX-BUG-35] Earlier +inf-speed collision gives lead_dist; later finite collision gives lead_vel."""
  mode_name, pts = cfg
  # Ego at x=0 heading +x; Partner A at x=5 with vx=+inf; Partner B at x=12 with finite v_fin.
  N = 3
  T = 6
  t_grid = np.arange(T, dtype=np.float32)
  log_x = np.stack([t_grid * 2.0, np.full(T, 5.0), np.full(T, 12.0)], axis=0).astype(np.float32)
  log_y = np.zeros((N, T), dtype=np.float32)
  cur_x = np.array([[0.0], [5.0], [12.0]], dtype=np.float32)
  cur_vx = np.array([[v_ego], [np.inf], [v_fin]], dtype=np.float32)
  cur_vy = np.zeros((N, 1), dtype=np.float32)

  log_traj = datatypes.Trajectory(
      x=jnp.asarray(log_x),
      y=jnp.asarray(log_y),
      z=jnp.zeros((N, T), dtype=jnp.float32),
      vel_x=jnp.broadcast_to(jnp.asarray(cur_vx), (N, T)),
      vel_y=jnp.zeros((N, T), dtype=jnp.float32),
      yaw=jnp.zeros((N, T), dtype=jnp.float32),
      valid=jnp.ones((N, T), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((N, T), dtype=jnp.int32),
      length=jnp.full((N, T), 4.0, dtype=jnp.float32),
      width=jnp.full((N, T), 2.0, dtype=jnp.float32),
      height=jnp.full((N, T), 1.5, dtype=jnp.float32),
  )
  cur_traj = datatypes.Trajectory(
      x=jnp.asarray(cur_x),
      y=jnp.zeros((N, 1), dtype=jnp.float32),
      z=jnp.zeros((N, 1), dtype=jnp.float32),
      vel_x=jnp.asarray(cur_vx),
      vel_y=jnp.asarray(cur_vy),
      yaw=jnp.zeros((N, 1), dtype=jnp.float32),
      valid=jnp.ones((N, 1), dtype=jnp.bool_),
      timestamp_micros=jnp.zeros((N, 1), dtype=jnp.int32),
      length=jnp.full((N, 1), 4.0, dtype=jnp.float32),
      width=jnp.full((N, 1), 2.0, dtype=jnp.float32),
      height=jnp.full((N, 1), 1.5, dtype=jnp.float32),
  )

  use_cur = mode_name == 'cur'
  pol, got_fn = _cached_idm_bug35_fn(use_cur, pts)
  got = float(got_fn(log_traj, cur_traj)[0])
  # Free-road acceleration (when lead_vel wrongly falls back to -1) is strictly higher.
  free_accel = pol.max_accel * (1.0 - (v_ego / pol.desired_vel) ** pol.delta)
  assert got < free_accel - 0.05
  if use_cur:
    _, ref_fn = _cached_idm_eval_fns(pts, 15.0)
    ref = float(ref_fn(cur_traj)[0])
    assert abs(got - ref) < 1e-5


_BUG26_PAE = _pae.PlanningAgentEnvironment(
    dynamics.StateDynamics(),
    config.EnvironmentConfig(
        max_num_objects=5,
        init_steps=2,
        metrics=config.MetricsConfig(metrics_to_run=('log_divergence', 'sdc_progression')),
    ),
)
_JIT_BUG26_METRICS = jax.jit(_BUG26_PAE.metrics)


@forall(
    batched=booleans(),
    sdc_pair=sampled_from(((0, 2), (1, 3), (2, 4), (0, 1, 4), ())),
    diverge=booleans(),
    seed=integers(0, 100_000),
    trials=12,
)
def test_bug26_multi_sdc_selector_consistency_log_div_and_progression(
    batched, sdc_pair, diverge, seed
):
  """[WAYMAXFX-BUG-26] Multi-SDC masks use consistent argmax(is_sdc) for log_divergence & progression."""
  N = 5
  bshape = (2,) if batched else ()
  is_sdc = np.zeros((*bshape, N), dtype=np.bool_)
  for idx in sdc_pair:
    is_sdc[..., idx] = True

  st = _make_compact_state(
      batch_shape=bshape, N=N, T=6, P=8, M=2, L=10,
      seed=seed, include_paths=True, is_sdc_override=is_sdc, timestep_val=3,
  )
  if diverge:
    st = st.replace(
        sim_trajectory=st.sim_trajectory.replace(x=st.sim_trajectory.x + 1.5)
    )
  m_multi = _JIT_BUG26_METRICS(st)

  if not sdc_pair:
    np.testing.assert_array_equal(np.asarray(m_multi['log_divergence'].valid), False)
    return

  first_sdc = min(sdc_pair)
  single_sdc = np.zeros((*bshape, N), dtype=np.bool_)
  single_sdc[..., first_sdc] = True
  st_single = st.replace(object_metadata=st.object_metadata.replace(is_sdc=jnp.asarray(single_sdc)))
  m_single = _JIT_BUG26_METRICS(st_single)

  if not diverge:
    np.testing.assert_allclose(np.asarray(m_multi['log_divergence'].value), 0.0, atol=0.0)
  np.testing.assert_array_equal(
      np.asarray(m_multi['log_divergence'].value), np.asarray(m_single['log_divergence'].value)
  )
  np.testing.assert_array_equal(
      np.asarray(m_multi['sdc_progression'].value), np.asarray(m_single['sdc_progression'].value)
  )
  np.testing.assert_array_equal(
      np.asarray(m_multi['sdc_progression'].valid), np.asarray(m_single['sdc_progression'].valid)
  )


@forall(
    custom_val=floats(-10.0, 10.0, special=(0.0, 7.5, -3.25), width=32),
    trials=2,
)
def test_bug30_overridden_reward_metrics_not_bypassed_in_rollout_and_brax(custom_val):
  """[WAYMAXFX-BUG-30] Subclass & instance overrides of reward/metrics/reward_from_metrics honored."""
  N, T = 2, 5
  st = _make_compact_state(batch_shape=(), N=N, T=T, P=8, include_paths=False, timestep_val=0)
  dyn = dynamics.DeltaGlobal()

  for env_kind in ('base', 'planning'):
    is_plan = env_kind == 'planning'
    env_cfg = config.EnvironmentConfig(
        max_num_objects=N,
        init_steps=2,
        controlled_object=config.ObjectType.SDC if is_plan else config.ObjectType.VALID,
        compute_reward=True,
        metrics=config.MetricsConfig(metrics_to_run=('overlap',)),
        rewards=config.LinearCombinationRewardConfig(rewards={'overlap': -1.0}),
    )
    base_cls = _pae.PlanningAgentEnvironment if is_plan else env.BaseEnvironment
    rew_shape = () if is_plan else (N,)

    for override_kind in ('sub_reward', 'inst_reward', 'sub_metrics', 'inst_metrics', 'sub_rfm'):
      if override_kind == 'sub_reward':
        class _SubEnv(base_cls):
          _rs = rew_shape

          def reward(self, state, action):
            return jnp.full(state.shape + self._rs, custom_val, dtype=jnp.float32)

        e = _SubEnv(dyn, env_cfg)
      elif override_kind == 'sub_metrics':
        class _SubEnv(base_cls):
          def metrics(self, state):
            m = super().metrics(state)
            return {
                k: metrics.MetricResult.create_and_validate(
                    jnp.full_like(v.value, 99.0), jnp.ones_like(v.valid)
                )
                for k, v in m.items()
            }

        e = _SubEnv(dyn, env_cfg)
      elif override_kind == 'sub_rfm':
        class _SubEnv(base_cls):
          _rs = rew_shape

          def reward_from_metrics(self, state, action, raw_metrics=None):
            return jnp.full(state.shape + self._rs, custom_val + 1.0, dtype=jnp.float32)

        e = _SubEnv(dyn, env_cfg)
      else:
        e = base_cls(dyn, env_cfg)
        if override_kind == 'inst_reward':
          e.reward = lambda state, action, _rs=rew_shape: jnp.full(
              state.shape + _rs, custom_val, dtype=jnp.float32
          )
        else:
          orig_m = e.metrics
          e.metrics = lambda state, _om=orig_m: {
              k: metrics.MetricResult.create_and_validate(
                  jnp.full_like(v.value, 99.0), jnp.ones_like(v.valid)
              )
              for k, v in _om(state).items()
          }

      # Verify rollout() (both intermediate scan steps and final padding step).
      s0 = e.reset(st)
      act = datatypes.Action(
          data=jnp.zeros(e.action_spec().data.shape, dtype=jnp.float32),
          valid=jnp.ones(e.action_spec().valid.shape, dtype=jnp.bool_),
      )
      const_actor = agents.actor_core.actor_core_factory(
          init=lambda rng, state: None,
          select_action=lambda params, state, a_state, rng, _a=act: agents.actor_core.WaymaxActorOutput(
              actor_state=None, action=_a, is_controlled=jnp.ones(N, dtype=jnp.bool_)
          ),
      )
      out = _rollout.rollout(st, const_actor, e, rng=jax.random.PRNGKey(0), rollout_num_steps=1)
      for step_i in range(2):
        st_i = jax.tree.map(lambda a, _i=step_i: a[_i], out.state)
        act_i = jax.tree.map(lambda a, _i=step_i: a[_i], out.action)
        expected_r = np.asarray(e.reward(st_i, act_i))
        np.testing.assert_array_equal(np.asarray(out.reward[step_i]), expected_r)

      # Verify BraxWrapper.step() matches wrapper.reward() bit-exact.
      bw = brax_wrapper.BraxWrapper(e, dyn, env_cfg)
      ts0 = bw.reset(st)
      ts1 = bw.step(ts0, act)
      np.testing.assert_array_equal(np.asarray(ts1.reward), np.asarray(bw.reward(ts0.state, act)))

      # Overriding metrics() MUST NOT alter reward() relative to an unoverridden env!
      if override_kind in ('sub_metrics', 'inst_metrics'):
        plain_e = base_cls(dyn, env_cfg)
        np.testing.assert_array_equal(np.asarray(ts1.reward), np.asarray(plain_e.reward(s0, act)))


@forall(
    env_kind=sampled_from(('base', 'planning')),
    patch_kind=sampled_from(('subclass', 'instance')),
    bonus=floats(-5.0, 5.0, special=(3.5, -2.25), width=32),
    trials=4,
)
def test_bug31_linear_combination_reward_subclass_not_bypassed(env_kind, patch_kind, bonus):
  """[WAYMAXFX-BUG-31] LinearCombinationReward subclass/instance compute() is never bypassed."""
  N, T = 2, 4
  st = _make_compact_state(batch_shape=(), N=N, T=T, P=8, include_paths=False, timestep_val=0)
  is_plan = env_kind == 'planning'
  env_cfg = config.EnvironmentConfig(
      max_num_objects=N,
      init_steps=2,
      controlled_object=config.ObjectType.SDC if is_plan else config.ObjectType.VALID,
      compute_reward=True,
      metrics=config.MetricsConfig(metrics_to_run=('overlap',)),
      rewards=config.LinearCombinationRewardConfig(rewards={'overlap': -1.0}),
  )
  dyn = dynamics.DeltaGlobal()
  e = (
      _pae.PlanningAgentEnvironment(dyn, env_cfg)
      if is_plan
      else env.BaseEnvironment(dyn, env_cfg)
  )
  if patch_kind == 'subclass':
    class _CustomLinReward(rewards.LinearCombinationReward):
      def compute(self, simulator_state, action, agent_mask):
        return super().compute(simulator_state, action, agent_mask) + bonus

    e._reward_function = _CustomLinReward(env_cfg.rewards)
  else:
    orig_compute = e._reward_function.compute
    e._reward_function.compute = lambda s, a, m: orig_compute(s, a, m) + bonus

  s0 = e.reset(st)
  act = datatypes.Action(
      data=jnp.zeros(e.action_spec().data.shape, dtype=jnp.float32),
      valid=jnp.ones(e.action_spec().valid.shape, dtype=jnp.bool_),
  )
  raw_m = e.metrics(s0)
  agent_mask = datatypes.get_control_mask(s0.object_metadata, env_cfg.controlled_object)
  direct_multi = e._reward_function.compute(s0, act, agent_mask)
  expected = (
      datatypes.select_by_onehot(direct_multi, s0.object_metadata.is_sdc, keepdims=False)
      if is_plan
      else direct_multi
  )
  np.testing.assert_array_equal(np.asarray(e.reward(s0, act)), np.asarray(expected))
  np.testing.assert_array_equal(
      np.asarray(e.reward_from_metrics(s0, act, raw_metrics=raw_m)), np.asarray(expected)
  )
  bw = brax_wrapper.BraxWrapper(e, dyn, env_cfg)
  ts1 = bw.step(bw.reset(st), act)
  np.testing.assert_array_equal(np.asarray(ts1.reward), np.asarray(expected))


@functools.lru_cache(maxsize=8)
def _cached_bug32_runners(dyn_kind: str):
  dyn_map = {
      'bicycle': dynamics.InvertibleBicycleModel(),
      'state': dynamics.StateDynamics(),
      'delta_global': dynamics.DeltaGlobal(),
      'delta_local': dynamics.DeltaLocal(),
  }
  env_cfg = config.EnvironmentConfig(max_num_objects=4, init_steps=2, compute_reward=False)
  pae = _pae.PlanningAgentEnvironment(dyn_map[dyn_kind], env_cfg)
  step_fn = jax.jit(pae.step)
  ref_fn = jax.jit(
      lambda s, a: _abstract_dyn.apply_trajectory_update_to_state(
          pae._planning_agent_dynamics.compute_update(a, s.current_sim_trajectory),
          s.sim_trajectory,
          s.log_trajectory,
          s.object_metadata.is_sdc,
          s.timestep,
          allow_object_injection=env_cfg.allow_new_objects_after_warmup,
      )
  )
  return pae, step_fn, ref_fn


@forall(
    dyn_kind=sampled_from(('bicycle', 'state', 'delta_global', 'delta_local')),
    seed=integers(0, 100_000),
    trials=8,
)
def test_bug32_planning_env_step_multi_sdc_matches_full_dynamics(dyn_kind, seed):
  """[WAYMAXFX-BUG-32] PlanningAgentEnvironment._step with 0/1/multi-SDC matches full compute_update."""
  B, N, T = 3, 4, 5
  is_sdc = np.array(
      [[False, False, False, False], [True, False, False, False], [True, False, True, False]],
      dtype=np.bool_,
  )
  st = _make_compact_state(
      batch_shape=(B,), N=N, T=T, P=4, seed=seed, include_paths=False,
      is_sdc_override=is_sdc, timestep_val=1,
  )
  lx = st.log_trajectory.x.at[:, 0, :].set(100.0).at[:, 2, :].set(500.0)
  st = st.replace(log_trajectory=st.log_trajectory.replace(x=lx))

  pae, step_fn, ref_fn = _cached_bug32_runners(dyn_kind)
  s0 = pae.reset(st)
  act_dim = pae.action_spec().data.shape[0]
  rng = np.random.default_rng(seed)
  act = datatypes.Action(
      data=jnp.asarray(rng.uniform(-0.2, 0.2, size=(B, act_dim)).astype(np.float32)),
      valid=jnp.ones((B, 1), dtype=jnp.bool_),
  )
  got_next = step_fn(s0, act)
  ref_traj = ref_fn(s0, act)
  for a, b in zip(jax.tree.leaves(got_next.sim_trajectory), jax.tree.leaves(ref_traj)):
    if np.issubdtype(np.asarray(a).dtype, np.floating):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)
    else:
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@forall(
    N=sampled_from((3, 6)),
    kind=sampled_from(('sub_delta', 'sub_state', 'inst_patch', 'sub_pad')),
    trials=15,
)
def test_bug33_custom_dynamics_receives_full_num_objects(N, kind):
  """[WAYMAXFX-BUG-33] Custom DynamicsModel/PlanningAgentDynamics always receives full num_objects."""
  seen_n: list[int] = []
  st = _make_compact_state(batch_shape=(), N=N, T=4, P=4, include_paths=False, timestep_val=0)
  env_cfg = config.EnvironmentConfig(max_num_objects=N, init_steps=2, compute_reward=False)

  if kind == 'sub_delta':
    class _CustomDelta(dynamics.DeltaGlobal):
      def compute_update(self, action, trajectory):
        seen_n.append(trajectory.num_objects)
        return super().compute_update(action, trajectory)

    pae = _pae.PlanningAgentEnvironment(_CustomDelta(), env_cfg)
  elif kind == 'sub_state':
    class _CustomState(dynamics.StateDynamics):
      def compute_update(self, action, trajectory):
        seen_n.append(trajectory.num_objects)
        return super().compute_update(action, trajectory)

    pae = _pae.PlanningAgentEnvironment(_CustomState(), env_cfg)
  elif kind == 'inst_patch':
    d = dynamics.DeltaGlobal()
    orig = d.compute_update

    def _patched(action, trajectory):
      seen_n.append(trajectory.num_objects)
      return orig(action, trajectory)

    d.compute_update = _patched
    pae = _pae.PlanningAgentEnvironment(d, env_cfg)
  else:
    class _CustomPAD(_pat.PlanningAgentDynamics):
      def compute_update(self, action, trajectory):
        seen_n.append(trajectory.num_objects)
        return super().compute_update(action, trajectory)

    pae = _pae.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    pae._planning_agent_dynamics = _CustomPAD(dynamics.DeltaGlobal())

  s0 = pae.reset(st)
  act_dim = pae.action_spec().data.shape[0]
  act = datatypes.Action(
      data=jnp.zeros((act_dim,), dtype=jnp.float32),
      valid=jnp.ones((1,), dtype=jnp.bool_),
  )
  pae.step(s0, act)
  assert seen_n == [N]


_BUG56_PAE = _pae.PlanningAgentEnvironment(
    dynamics.StateDynamics(),
    config.EnvironmentConfig(
        max_num_objects=3, init_steps=1,
        metrics=config.MetricsConfig(metrics_to_run=('log_divergence',)),
    ),
)
_JIT_BUG56_GOT = jax.jit(lambda s: _BUG56_PAE.metrics(s)['log_divergence'])
_JIT_BUG56_REF = jax.jit(
    lambda s: datatypes.select_by_onehot(
        _imitation_metrics.LogDivergenceMetric().compute(s),
        s.object_metadata.is_sdc,
        keepdims=False,
    )
)


@forall(
    dx=floats(-1e30, 1e30, special=(0.0, 1e-20, 1.5, 2e19, -2e19, 1e30, -1e30), width=32),
    dy=floats(-1e30, 1e30, special=(0.0, 1e-20, -2.5, 2e19, -2e19, 1e30, -1e30), width=32),
    sdc_valid=booleans(),
    trials=25,
)
def test_bug56_log_divergence_0ulp_parity_and_no_overflow(dx, dy, sdc_valid):
  """[WAYMAXFX-BUG-56] SDC log_divergence matches LogDivergenceMetric at 0 ULP without overflow."""
  st = _make_compact_state(batch_shape=(), N=3, T=3, P=4, include_paths=False, timestep_val=1)
  lx = st.log_trajectory.x.at[0, 1].set(0.0)
  ly = st.log_trajectory.y.at[0, 1].set(0.0)
  sx = st.sim_trajectory.x.at[0, 1].set(np.float32(dx))
  sy = st.sim_trajectory.y.at[0, 1].set(np.float32(dy))
  sv = st.sim_trajectory.valid.at[0, 1].set(sdc_valid)
  st2 = st.replace(
      log_trajectory=st.log_trajectory.replace(x=lx, y=ly),
      sim_trajectory=st.sim_trajectory.replace(x=sx, y=sy, valid=sv),
  )
  got = _JIT_BUG56_GOT(st2)
  ref = _JIT_BUG56_REF(st2)

  np.testing.assert_array_equal(
      np.asarray(got.value).view(np.uint32), np.asarray(ref.value).view(np.uint32)
  )
  assert bool(got.valid) == bool(ref.valid)
  if float(dx) ** 2 + float(dy) ** 2 <= float(np.finfo(np.float32).max) * 0.5:
    assert math.isfinite(float(got.value))


@functools.lru_cache(maxsize=4)
def _cached_bug62_pae(init_steps: int):
  env_cfg = config.EnvironmentConfig(
      max_num_objects=2,
      init_steps=init_steps,
      metrics=config.MetricsConfig(metrics_to_run=('kinematic_infeasibility',)),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.StateDynamics(), env_cfg)
  pae_all7 = _pae.PlanningAgentEnvironment(
      dynamics.StateDynamics(),
      config.EnvironmentConfig(
          max_num_objects=2,
          init_steps=init_steps,
          metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
      ),
  )
  return pae, jax.jit(pae.metrics), pae_all7


@forall(
    t_off=integers(-1, 2),
    seed=integers(0, 100_000),
    trials=4,
)
def test_bug62_kinematic_infeasibility_warmup_mask_and_ffi_attr(t_off, seed):
  """[WAYMAXFX-BUG-62] kinematic_infeasibility masked for t <= init_steps-1 and forwarded to FFI."""
  B, N, T = 2, 2, 10
  for init_steps in (1, 3, 5):
    t_val = max(1, min(T - 1, init_steps - 1 + t_off))
    base_st = _make_compact_state(
        batch_shape=(B,), N=N, T=T, P=8, M=2, L=8, seed=seed, include_paths=True, timestep_val=t_val
    )
    vx = base_st.sim_trajectory.vel_x.at[:, 0, t_val - 1].set(2.0).at[:, 0, t_val].set(50.0)
    _, jit_m, pae_all7 = _cached_bug62_pae(init_steps)

    for batched_ts in (False, True):
      ts = jnp.full((B,), t_val, dtype=jnp.int32) if batched_ts else jnp.asarray(t_val, dtype=jnp.int32)
      st = base_st.replace(sim_trajectory=base_st.sim_trajectory.replace(vel_x=vx), timestep=ts)

      got = jit_m(st)['kinematic_infeasibility']
      if t_val <= init_steps - 1:
        np.testing.assert_array_equal(np.asarray(got.value), np.zeros(B, dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(got.valid), np.zeros(B, dtype=np.bool_))
      else:
        np.testing.assert_array_equal(np.asarray(got.value), np.ones(B, dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(got.valid), np.ones(B, dtype=np.bool_))

      captured: dict[str, Any] = {}

      def _fake_all7(*args, _cap=captured, **kwargs):
        del args
        _cap.update(kwargs)
        return tuple(
            jnp.zeros((B,), dtype=jnp.float32 if i % 2 == 0 else jnp.bool_) for i in range(14)
        )

      with (
          mock.patch.object(_ck, 'is_available', return_value=True),
          mock.patch.object(_ck, 'metrics_all7_sdc_algo_cuda', side_effect=_fake_all7),
      ):
        pae_all7.metrics(st)
      assert captured.get('init_steps') == init_steps


@forall(
    subset=sampled_from((
        _ALL7_METRICS,
        ('offroad',),
        ('overlap', 'log_divergence'),
        ('sdc_wrongway', 'sdc_progression'),
    )),
    trials=12,
)
def test_bug79_roadgraph_none_eligibility_returns_false_cleanly(subset):
  """[WAYMAXFX-BUG-79] state.roadgraph_points=None returns eligible=False without AttributeError."""
  st = _make_compact_state(batch_shape=(2,), N=2, T=4, P=4, M=2, L=4, include_paths=True)
  st_no_rg = st.replace(roadgraph_points=None)
  with mock.patch.object(_ck, 'is_available', return_value=True):
    ok_all7, *_ = _pae._can_use_fused_all7_sdc_cuda(subset, st_no_rg)
    ok_sub, *_ = _pae._check_fused_sdc_cuda_eligibility(subset, st_no_rg, require_all7=False)
    ok_cpu, *_ = _pae._check_fused_sdc_cpu_eligibility(subset, st_no_rg, require_all7=False)
  assert ok_all7 is False
  assert ok_sub is False
  assert ok_cpu is False


@forall(
    act_val=floats(-0.5, 0.5, width=32),
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug80_bicycle_step_cuda_shape_and_dtype_guards(act_val, seed):
  """[WAYMAXFX-BUG-80] bicycle_step_sdc_inplace_cuda & scatter_step_inplace_cuda enforce exact shape & dtype guards."""
  N, T = 2, 4
  env_cfg = config.EnvironmentConfig(max_num_objects=N, init_steps=2, compute_reward=False)
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)

  class _ForbidFFIError(RuntimeError):
    pass

  class _ScatterFallbackSentinel(Exception):
    pass

  for bshape in ((4,), (2, 2), (3, 2)):
    for bad_case in ('bcast_1_2', 'bcast_2', 'f64_act', 'f64_sim_y', 'int_valid', 'int_is_sdc'):
      with jax.enable_x64(bad_case in ('f64_act', 'f64_sim_y')):
        st = _make_compact_state(
            batch_shape=bshape, N=N, T=T, P=4, seed=seed, include_paths=False, timestep_val=1
        )
        s0 = pae.reset(st)

        act_data = jnp.full((*bshape, 2), act_val, dtype=jnp.float32)
        act_valid = jnp.ones((*bshape, 1), dtype=jnp.bool_)
        if bad_case == 'bcast_1_2':
          act_data = jnp.full((1, 2), act_val, dtype=jnp.float32)
        elif bad_case == 'bcast_2':
          act_data = jnp.full((2,), act_val, dtype=jnp.float32)
        elif bad_case == 'f64_act':
          act_data = jnp.full((*bshape, 2), act_val, dtype=jnp.float64)
        elif bad_case == 'f64_sim_y':
          s0 = s0.replace(sim_trajectory=s0.sim_trajectory.replace(y=s0.sim_trajectory.y.astype(jnp.float64)))
        elif bad_case == 'int_valid':
          s0 = s0.replace(sim_trajectory=s0.sim_trajectory.replace(valid=s0.sim_trajectory.valid.astype(jnp.int32)))
        elif bad_case == 'int_is_sdc':
          s0 = s0.replace(object_metadata=s0.object_metadata.replace(is_sdc=s0.object_metadata.is_sdc.astype(jnp.int32)))

        act = datatypes.Action(data=act_data, valid=act_valid)

        with (
            mock.patch.object(_ck, 'is_available', return_value=True),
            mock.patch.object(
                _ck, 'bicycle_step_sdc_inplace_cuda',
                side_effect=_ForbidFFIError('bicycle_step_sdc_inplace_cuda must not be called'),
            ),
            mock.patch.object(
                _ck, 'scatter_step_inplace_cuda',
                side_effect=(
                    _ScatterFallbackSentinel()
                    if bad_case in ('bcast_1_2', 'bcast_2')
                    else _ForbidFFIError('scatter_step_inplace_cuda must not be called')
                ),
            ),
        ):
          if bad_case in ('bcast_1_2', 'bcast_2'):
            # Broadcastable action bypasses bicycle_step_sdc_inplace_cuda and reaches scatter_step fallback.
            with pytest.raises(_ScatterFallbackSentinel):
              pae.step(s0, act)
          elif bad_case in ('f64_act', 'f64_sim_y', 'int_valid'):
            # Invalid float64/int32 dtypes bypass both CUDA FFI sites and fail TrajectoryUpdate.validate().
            with pytest.raises(AssertionError):
              pae.step(s0, act)
          else:
            # int_is_sdc bypasses both bicycle_step_sdc_inplace_cuda AND scatter_step_inplace_cuda cleanly.
            out_int = pae.step(s0, act)
            assert out_int.shape == bshape

        if bad_case in ('bcast_1_2', 'bcast_2'):
          # Pure JAX fallback on broadcastable actions matches explicitly broadcast action bit-exact.
          out_bcast = pae.step(s0, act)
          ref_act = datatypes.Action(
              data=jnp.broadcast_to(act_data, (*bshape, 2)), valid=act_valid
          )
          out_ref = pae.step(s0, ref_act)
          assert out_bcast.shape == bshape
          np.testing.assert_array_equal(
              np.asarray(out_bcast.sim_trajectory.x), np.asarray(out_ref.sim_trajectory.x)
          )
          np.testing.assert_array_equal(
              np.asarray(out_bcast.sim_trajectory.y), np.asarray(out_ref.sim_trajectory.y)
          )
        elif bad_case in ('f64_sim_y', 'int_valid'):
          # Also directly verify apply_trajectory_update_to_state rejects non-f32/non-bool without FFI.
          y_dt = jnp.float64 if bad_case == 'f64_sim_y' else jnp.float32
          upd = datatypes.TrajectoryUpdate(
              x=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
              y=jnp.zeros((*bshape, N, 1), dtype=y_dt),
              yaw=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
              vel_x=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
              vel_y=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
              valid=jnp.ones((*bshape, N, 1), dtype=jnp.bool_),
          )
          ref_t = (
              s0.log_trajectory.replace(y=s0.log_trajectory.y.astype(jnp.float64))
              if bad_case == 'f64_sim_y'
              else s0.log_trajectory
          )
          with (
              mock.patch.object(_ck, 'is_available', return_value=True),
              mock.patch.object(
                  _ck, 'scatter_step_inplace_cuda',
                  side_effect=_ForbidFFIError('scatter_step_inplace_cuda must not be called'),
              ),
          ):
            res_u = _abstract_dyn.apply_trajectory_update_to_state(
                upd, s0.sim_trajectory, ref_t, s0.object_metadata.is_sdc, 1
            )
            if bad_case == 'f64_sim_y':
              assert res_u.y.dtype == jnp.float64
            else:
              assert res_u.shape == (*bshape, N, T)


@forall(
    bshape_ts=sampled_from((((2, 2), (2, 1)), ((4,), (2,)), ((2, 2), (1, 2)))),
    site=sampled_from(('metrics', 'step', 'overlap_sdc', 'scatter')),
    trials=12,
)
def test_bug90_malformed_broadcastable_timestep_rejected_without_ffi(bshape_ts, site):
  """[WAYMAXFX-BUG-90] Malformed non-scalar broadcastable timestep shapes never launch FFI."""
  bshape, ts_shape = bshape_ts
  N, T = 2, 5
  st = _make_compact_state(batch_shape=bshape, N=N, T=T, P=8, M=2, L=6, include_paths=True)
  bad_ts = jnp.ones(ts_shape, dtype=jnp.int32)
  st_bad = st.replace(timestep=bad_ts)
  env_cfg = config.EnvironmentConfig(
      max_num_objects=N, init_steps=2,
      metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)

  s0_reset = pae.reset(st) if site == 'step' else None

  def _forbid(*_a, **_kw):
    raise AssertionError('FFI must not be invoked on malformed timestep shape')

  with (
      mock.patch.object(_ck, 'is_available', return_value=True),
      mock.patch.object(_ck, 'metrics_all7_sdc_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'metrics_sdc_subset_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'bicycle_step_sdc_inplace_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'overlap_sdc_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'scatter_step_inplace_cuda', side_effect=_forbid),
  ):
    if site == 'metrics':
      ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st_bad)
      assert ok is False
      with pytest.raises((ValueError, TypeError, IndexError)):
        pae.metrics(st_bad)
    elif site == 'step':
      assert s0_reset is not None
      s0_bad = s0_reset.replace(timestep=bad_ts)
      act = datatypes.Action(
          data=jnp.zeros((*bshape, 2), dtype=jnp.float32),
          valid=jnp.ones((*bshape, 1), dtype=jnp.bool_),
      )
      with pytest.raises((ValueError, TypeError, IndexError)):
        pae.step(s0_bad, act)
    elif site == 'overlap_sdc':
      with pytest.raises((ValueError, TypeError, IndexError)):
        _overlap_metrics.OverlapMetric().compute_sdc(st_bad)
    else:
      upd = datatypes.TrajectoryUpdate(
          x=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
          y=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
          yaw=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
          vel_x=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
          vel_y=jnp.zeros((*bshape, N, 1), dtype=jnp.float32),
          valid=jnp.ones((*bshape, N, 1), dtype=jnp.bool_),
      )
      with pytest.raises((ValueError, TypeError, IndexError)):
        _abstract_dyn.apply_trajectory_update_to_state(
            upd, st_bad.sim_trajectory, st_bad.log_trajectory,
            st_bad.object_metadata.is_sdc, bad_ts,
        )


@forall(
    bshape=sampled_from(((), (3,), (2, 2))),
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug73_vmap_evaluate_expert_rollout_axis_layout(bshape, seed):
  """[WAYMAXFX-BUG-73] evaluate_expert_rollout & jax.vmap axis layouts match across batch dims."""
  N, T, steps = 3, 6, 2
  st = _make_compact_state(batch_shape=bshape, N=N, T=T, P=8, M=2, L=6, seed=seed, include_paths=True)
  env_cfg = config.EnvironmentConfig(
      max_num_objects=N, init_steps=2,
      metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)
  out_native = _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=steps)
  for k in _ALL7_METRICS:
    assert out_native.metrics[k].value.shape == (steps, *bshape)
  assert out_native.final_sdc_x.shape == bshape

  with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
    out_jax = _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=steps)
  for k in _ALL7_METRICS:
    np.testing.assert_allclose(
        np.asarray(out_native.metrics[k].value), np.asarray(out_jax.metrics[k].value), atol=1e-4
    )

  if bshape == (3,):
    st_vmap = st.replace(timestep=jnp.full((3,), int(st.timestep), dtype=jnp.int32))
    vmap_out = jax.vmap(
        lambda s: _rollout.evaluate_expert_rollout(s, pae, rollout_num_steps=steps)
    )(st_vmap)
    for k in _ALL7_METRICS:
      assert vmap_out.metrics[k].value.shape == (3, steps)
      np.testing.assert_allclose(
          np.asarray(vmap_out.metrics[k].value),
          np.asarray(out_native.metrics[k].value).T,
          atol=1e-5,
      )


@forall(
    max_obj=sampled_from((4, 8)),
    actual_obj=sampled_from((2, 6)),
    disable_cpu=booleans(),
    trials=10,
)
def test_bug82_evaluate_expert_rollout_asserts_max_num_objects(max_obj, actual_obj, disable_cpu):
  """[WAYMAXFX-BUG-82] evaluate_expert_rollout raises AssertionError on max_num_objects mismatch."""
  st = _make_compact_state(batch_shape=(2,), N=actual_obj, T=8, P=8, M=2, L=6, include_paths=True)
  env_cfg = config.EnvironmentConfig(
      max_num_objects=max_obj, init_steps=2,
      metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)
  ctx = (
      mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'})
      if disable_cpu
      else contextlib.nullcontext()
  )
  with ctx, pytest.raises(AssertionError):
    _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=2)


class _Bug92PerObjSpeedMetric(metrics.AbstractMetric):
  def compute(self, simulator_state: datatypes.SimulatorState) -> metrics.MetricResult:
    cur = datatypes.dynamic_slice(
        simulator_state.sim_trajectory, simulator_state.timestep, 1, axis=-1
    )
    return metrics.MetricResult.create_and_validate(cur.speed[..., 0], cur.valid[..., 0])


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug92_custom_registered_metric_shape_preserved_in_evaluate_rollout_metrics(seed):
  """[WAYMAXFX-BUG-92] Custom registered metric preserves native (steps, B, N) shape without over-reduction."""
  metric_name = '_prop_bug92_per_obj_speed'
  _metric_factory.register_metric(metric_name, _Bug92PerObjSpeedMetric())
  try:
    B, N, T = 2, 4, 8
    req = ('offroad', 'overlap', metric_name)
    env_cfg = config.EnvironmentConfig(
        max_num_objects=N, init_steps=2, metrics=config.MetricsConfig(metrics_to_run=req)
    )
    pae = _pae.PlanningAgentEnvironment(dynamics.StateDynamics(), env_cfg)
    for include_paths in (False, True):
      st = _make_compact_state(
          batch_shape=(B,), N=N, T=T, P=8, M=2, L=6, seed=seed, include_paths=include_paths
      )
      for disable_cpu in (False, True):
        ctx = (
            mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'})
            if disable_cpu
            else contextlib.nullcontext()
        )
        with ctx:
          res = _rollout.evaluate_rollout_metrics(
              st, pae, start_step=2, rollout_num_steps=3, metrics_to_run=req
          )
        assert res[metric_name].value.shape == (3, B, N)
        assert res['offroad'].value.shape == (3, B)
        for k_i, t_step in enumerate((2, 3, 4)):
          step_m = pae.metrics(st.replace(timestep=jnp.asarray(t_step, dtype=jnp.int32)))
          np.testing.assert_allclose(
              np.asarray(res[metric_name].value[k_i]),
              np.asarray(step_m[metric_name].value),
              atol=1e-6,
              rtol=1e-6,
          )
          np.testing.assert_array_equal(
              np.asarray(res['offroad'].value[k_i]), np.asarray(step_m['offroad'].value)
          )
  finally:
    _metric_factory._METRICS_REGISTRY.pop(metric_name, None)


# ---------------------------------------------------------------------------
# Section 6: CUDA/CPU FFI Guards, AD Detection, ClosedLoopSession, & Native CPU
# (BUG-60, BUG-63, BUG-64, BUG-65, BUG-66, BUG-69, BUG-93, BUG-94, BUG-97,
#  BUG-98, BUG-99, BUG-100, BUG-101, BUG-103, BUG-105, BUG-106)
# ---------------------------------------------------------------------------


@forall(
    ww_bad=floats(0.5, 10.0, width=32).filter(lambda v: abs(v - 3.5) > 0.1),
    or_bad=integers(1, 20).filter(lambda v: v != 5),
    or_rel_bad=integers(1, 10).filter(lambda v: v != 2),
    seed=integers(0, 100_000),
    trials=4,
)
def test_bug60_cuda_ffi_backend_env_threshold_and_vmap_guards(ww_bad, or_bad, or_rel_bad, seed):
  """[WAYMAXFX-BUG-60] CUDA FFI rejects ROCm/non-CUDA/disable-env/math_exact/thresholds/bad dims & preserves vmap."""
  # 1. Exhaustive backend & env guards (including ROCm rejection and positive CUDA detection).
  with mock.patch.object(jax, 'default_backend', return_value='cpu'):
    assert _ck._is_cuda_backend() is False
  with mock.patch.object(jax, 'default_backend', return_value='tpu'):
    assert _ck._is_cuda_backend() is False
  for pv_rocm in ('rocm 6.2', 'ROCm 6.0', 'cuda-rocm'):
    fake_rocm = types.SimpleNamespace(client=types.SimpleNamespace(platform_version=pv_rocm))
    with (
        mock.patch.object(jax, 'default_backend', return_value='gpu'),
        mock.patch.object(jax, 'devices', return_value=[fake_rocm]),
    ):
      assert _ck._is_cuda_backend() is False
  fake_cuda = types.SimpleNamespace(client=types.SimpleNamespace(platform_version='cuda 12080'))
  with (
      mock.patch.object(jax, 'default_backend', return_value='gpu'),
      mock.patch.object(jax, 'devices', return_value=[fake_cuda]),
  ):
    assert _ck._is_cuda_backend() is True
  with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CUDA_KERNELS': '1'}):
    assert _ck.is_available() is False
  with (
      mock.patch.object(jax, 'default_backend', return_value='gpu'),
      mock.patch.object(jax, 'devices', return_value=[]),
  ):
    assert _ck._is_cuda_backend() is False

  # 2. Exhaustive metric registry / threshold / mode / shape eligibility guards.
  st = _make_compact_state(batch_shape=(2,), N=2, T=4, P=8, M=2, L=4, seed=seed, include_paths=True)
  with mock.patch.object(_ck, 'is_available', return_value=True):
    # Positive baseline: eligible in default algo_exact with unmodified metrics.
    ok_base, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
    assert ok_base is True

    with mode.precision_mode('math_exact'):
      ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
      assert ok is False

    orig_ww = _metric_factory._METRICS_REGISTRY['sdc_wrongway']
    mod_ww = _rg_metrics.WrongWayMetric()
    mod_ww.WRONG_WAY_THRES = float(ww_bad)
    _metric_factory._METRICS_REGISTRY['sdc_wrongway'] = mod_ww
    try:
      ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
      assert ok is False
    finally:
      _metric_factory._METRICS_REGISTRY['sdc_wrongway'] = orig_ww

    orig_or = _metric_factory._METRICS_REGISTRY['sdc_off_route']
    for attr_name, bad_val in (
        ('MAX_DISTANCE_TO_ROUTE_PATH', int(or_bad)),
        ('MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH', int(or_rel_bad)),
    ):
      mod_or = _route_metrics.OffRouteMetric()
      setattr(mod_or, attr_name, bad_val)
      _metric_factory._METRICS_REGISTRY['sdc_off_route'] = mod_or
      try:
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
      finally:
        _metric_factory._METRICS_REGISTRY['sdc_off_route'] = orig_or

    st_bigp = _make_compact_state(batch_shape=(1,), N=2, T=4, P=4, M=129, L=2, seed=seed, include_paths=True)
    ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st_bigp)
    assert ok is False

    st_t1 = _make_compact_state(batch_shape=(1,), N=2, T=1, P=4, M=2, L=2, seed=seed, include_paths=True)
    ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st_t1)
    assert ok is False

  # 3. jax.vmap over PlanningAgentEnvironment.{reset,step,metrics} parity.
  cfg_e = config.EnvironmentConfig(
      max_num_objects=2, init_steps=2, metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap'))
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg_e)
  st_v = st.replace(timestep=jnp.zeros((2,), dtype=jnp.int32))
  s_b = pae.reset(st)
  s_v = jax.vmap(pae.reset)(st_v)
  np.testing.assert_array_equal(np.asarray(s_b.sim_trajectory.x), np.asarray(s_v.sim_trajectory.x))
  act = datatypes.Action(
      data=jnp.full((2, 2), 0.1, dtype=jnp.float32),
      valid=jnp.ones((2, 1), dtype=jnp.bool_),
  )
  sn_b = pae.step(s_b, act)
  sn_v = jax.vmap(pae.step)(s_v, act)
  np.testing.assert_allclose(
      np.asarray(sn_b.sim_trajectory.x), np.asarray(sn_v.sim_trajectory.x), atol=1e-6
  )
  m_b = pae.metrics(sn_b)
  m_v = jax.vmap(pae.metrics)(sn_v)
  np.testing.assert_array_equal(np.asarray(m_b['offroad'].value), np.asarray(m_v['offroad'].value))
  np.testing.assert_array_equal(np.asarray(m_b['overlap'].value), np.asarray(m_v['overlap'].value))


_BUG63_SITES_AND_LEAVES = (
    ('pae_metrics', 'sim_y'),
    ('pae_metrics', 'rg_dir_y'),
    ('pae_metrics', 'sp_arc'),
    ('pae_step', 'sim_y'),
    ('pae_step', 'act_data'),
    ('abstract_dyn', 'upd_y'),
    ('roadgraph', 'qy'),
    ('overlap_sdc', 'sim_width'),
    ('overlap_all', 'sim_yaw'),
    ('init_overlap', 'log_length'),
    ('idm', 'vel_y'),
    ('proj_traj', 'qy'),
)


def _run_bug63_site(st: datatypes.SimulatorState, site: str, leaf: str) -> None:
  from waymax.agents import waypoint_following_agent as _wfa

  def _forbid(*_a, **_kw):
    raise AssertionError(f'CUDA FFI must not be invoked under AD at {site}/{leaf}')

  patches = [
      mock.patch.object(_ck, 'is_available', return_value=True),
      mock.patch.object(_ck, 'metrics_all7_sdc_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'metrics_sdc_subset_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'bicycle_step_sdc_inplace_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'scatter_step_inplace_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'offroad_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'overlap_sdc_algo_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'overlap_any_all_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'idm_lead_cuda', side_effect=_forbid),
      mock.patch.object(_ck, 'project_traj_cuda', side_effect=_forbid),
  ]
  with contextlib.ExitStack() as stack:
    for p in patches:
      stack.enter_context(p)

    if site == 'pae_metrics':
      pae = _pae.PlanningAgentEnvironment(
          dynamics.StateDynamics(),
          config.EnvironmentConfig(
              max_num_objects=3, init_steps=2,
              metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
          ),
      )
      if leaf == 'sim_y':
        g = jax.grad(lambda v: jnp.sum(pae.metrics(st.replace(sim_trajectory=st.sim_trajectory.replace(y=v)))['log_divergence'].value))(st.sim_trajectory.y)
      elif leaf == 'rg_dir_y':
        g = jax.grad(lambda v: jnp.sum(pae.metrics(st.replace(roadgraph_points=st.roadgraph_points.replace(dir_y=v)))['offroad'].value))(st.roadgraph_points.dir_y)
      else:
        assert st.sdc_paths is not None
        g = jax.grad(lambda v: jnp.sum(pae.metrics(st.replace(sdc_paths=st.sdc_paths.replace(arc_length=v)))['sdc_progression'].value))(st.sdc_paths.arc_length)
    elif site == 'pae_step':
      pae = _pae.PlanningAgentEnvironment(
          dynamics.InvertibleBicycleModel(),
          config.EnvironmentConfig(max_num_objects=3, init_steps=2, compute_reward=False),
      )
      s0 = _pat.PlanningAgentSimulatorState(**st, sim_agent_actor_states=[])
      act_d = jnp.full((2, 2), 0.1, dtype=jnp.float32)
      act_v = jnp.ones((2, 1), dtype=jnp.bool_)
      if leaf == 'sim_y':
        g = jax.grad(lambda v: jnp.sum(pae.step(s0.replace(sim_trajectory=s0.sim_trajectory.replace(y=v)), datatypes.Action(act_d, act_v)).sim_trajectory.y))(s0.sim_trajectory.y)
      else:
        g = jax.grad(lambda v: jnp.sum(pae.step(s0, datatypes.Action(v, act_v)).sim_trajectory.x))(act_d)
    elif site == 'abstract_dyn':
      upd = datatypes.TrajectoryUpdate(
          x=jnp.ones((2, 3, 1), dtype=jnp.float32),
          y=jnp.ones((2, 3, 1), dtype=jnp.float32),
          yaw=jnp.zeros((2, 3, 1), dtype=jnp.float32),
          vel_x=jnp.ones((2, 3, 1), dtype=jnp.float32),
          vel_y=jnp.zeros((2, 3, 1), dtype=jnp.float32),
          valid=jnp.ones((2, 3, 1), dtype=jnp.bool_),
      )
      g = jax.grad(lambda v: jnp.sum(_abstract_dyn.apply_trajectory_update_to_state(upd.replace(y=v), st.sim_trajectory, st.log_trajectory, st.object_metadata.is_sdc, 1).y))(upd.y)
    elif site == 'roadgraph':
      rg0 = jax.tree.map(lambda a: a[0], st.roadgraph_points)
      q = jnp.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]], dtype=jnp.float32)
      g = jax.grad(lambda v: jnp.sum(_rg_metrics.compute_signed_distance_to_nearest_road_edge_point(q.at[:, 1].set(v), rg0)))(q[:, 1])
    elif site == 'overlap_sdc':
      ov = _overlap_metrics.OverlapMetric()
      g = jax.grad(lambda v: jnp.sum(ov.compute_sdc(st.replace(sim_trajectory=st.sim_trajectory.replace(width=v))).value))(st.sim_trajectory.width)
    elif site == 'overlap_all':
      ov = _overlap_metrics.OverlapMetric()
      cur = datatypes.dynamic_slice(st.sim_trajectory, 1, 1, axis=-1)
      g = jax.grad(lambda v: jnp.sum(ov.compute_overlap(cur.replace(yaw=v)).value))(cur.yaw)
    elif site == 'init_overlap':
      _, g = jax.jvp(lambda v: _pat._initialized_overlap(st.log_trajectory.replace(length=v)).astype(jnp.float32), (st.log_trajectory.length,), (jnp.ones_like(st.log_trajectory.length),))
    elif site == 'idm':
      pol = agents.IDMRoutePolicy(additional_lookahead_points=5)
      st0 = jax.tree.map(lambda a: a[0] if getattr(a, 'ndim', 0) > 0 else a, st)
      cur = st0.current_sim_trajectory
      g = jax.grad(lambda v: jnp.sum(pol._get_accel(st0.log_trajectory, cur.xyz[..., 0, :], cur.replace(vel_y=v).speed[..., 0], cur.replace(vel_y=v))))(cur.vel_y)
    else:
      st0 = jax.tree.map(lambda a: a[0] if getattr(a, 'ndim', 0) > 0 else a, st)
      xy = jnp.zeros((3, 1, 2), dtype=jnp.float32)
      g = jax.grad(lambda v: jnp.sum(_wfa._project_to_a_trajectory(xy.at[..., 1].set(v), st0.log_trajectory)[0]))(xy[..., 1])

    assert np.all(np.isfinite(np.asarray(g))), f'Non-finite grad at {site}/{leaf}'


@forall(
    shift=floats(0.5, 3.0, width=32),
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug63_partial_input_ad_disables_cuda_ffi_across_all_7_sites(shift, seed):
  """[WAYMAXFX-BUG-63] Partial-input jax.grad w.r.t. non-x float leaves disables CUDA FFI at all 7 sites."""
  st = _make_compact_state(
      batch_shape=(2,), N=3, T=4, P=4, M=1, L=4, seed=seed, include_paths=True, timestep_val=2
  )
  # Offset sim_trajectory so log_divergence > 0 (avoids d/dy sqrt(0) = NaN).
  sh_f = jnp.float32(shift)
  st = st.replace(
      sim_trajectory=st.sim_trajectory.replace(
          x=st.sim_trajectory.x + sh_f, y=st.sim_trajectory.y + sh_f
      )
  )
  for site, leaf in _BUG63_SITES_AND_LEAVES:
    _run_bug63_site(st, site, leaf)


def _run_bug64_idm(st_idm: datatypes.SimulatorState, cur_idm: datatypes.Trajectory, pts: int) -> None:
  pol = agents.IDMRoutePolicy(additional_lookahead_points=pts)
  g = jax.grad(
      lambda vx: jnp.sum(
          pol._get_accel(
              st_idm.log_trajectory,
              cur_idm.xyz[..., 0, :],
              cur_idm.replace(vel_x=vx).speed[..., 0],
              cur_idm.replace(vel_x=vx),
          )
      )
  )(cur_idm.vel_x)
  assert np.all(np.isfinite(np.asarray(g)))
  # Verify genuine float64 preservation across BOTH packed (<=32) and scan (>32) IDM paths!
  with jax.enable_x64(True):
    cur64 = cur_idm.replace(
        x=cur_idm.x.astype(jnp.float64),
        y=cur_idm.y.astype(jnp.float64),
        vel_x=cur_idm.vel_x.astype(jnp.float64),
        vel_y=cur_idm.vel_y.astype(jnp.float64),
        length=cur_idm.length.astype(jnp.float64),
        width=cur_idm.width.astype(jnp.float64),
        yaw=cur_idm.yaw.astype(jnp.float64),
    )
    with mock.patch.object(datatypes.Trajectory, 'validate', lambda self: None):
      out_x64 = pol._get_accel(
          st_idm.log_trajectory, cur64.xyz[..., 0, :], cur64.speed[..., 0], cur64
      )
    assert out_x64.dtype == jnp.float64
    assert np.all(np.isfinite(np.asarray(out_x64)))


@forall(
    qy_shift=floats(-2.0, 2.0, width=32),
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug64_pure_jax_tuple_reduce_ad_fallback_and_x64(qy_shift, seed):
  """[WAYMAXFX-BUG-64] Mixed-dtype tuple jax.lax.reduce paths fall back cleanly under AD & x64."""
  P = 12
  p0x = jnp.linspace(0.0, 20.0, P, dtype=jnp.float32)
  p0y = jnp.zeros(P, dtype=jnp.float32)
  p0z = jnp.zeros(P, dtype=jnp.float32)
  em = jnp.ones(P, dtype=jnp.bool_)
  ids = jnp.ones(P, dtype=jnp.int32)
  qx = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
  qy = jnp.array([1.5, 2.5, 3.5, 4.5], dtype=jnp.float32) + jnp.float32(qy_shift)
  qz = jnp.zeros(4, dtype=jnp.float32)

  st_route = _make_compact_state(batch_shape=(), N=2, T=4, P=4, M=2, L=6, seed=seed, include_paths=True)
  st_idm = _make_compact_state(batch_shape=(), N=3, T=4, P=4, seed=seed, include_paths=False, timestep_val=0)
  cur_idm = st_idm.current_sim_trajectory

  for mock_gpu in (False, True):
    ctx = (
        mock.patch.object(jax, 'default_backend', return_value='gpu')
        if mock_gpu
        else contextlib.nullcontext()
    )
    with ctx:
      for target in ('rg_algo_4c', 'rg_math_4c', 'route_min_sq', 'idm_packed', 'idm_scan'):
        if target == 'rg_algo_4c':
          _, g = jax.jvp(
              lambda v: _rg_metrics._argmin_algo_1d(qx, v, qz, p0x, p0y, p0z, em, 2.0).astype(jnp.float32),
              (qy,),
              (jnp.ones_like(qy),),
          )
          assert np.all(np.isfinite(np.asarray(g)))
        elif target == 'rg_math_4c':
          _, g = jax.jvp(
              lambda v: _rg_metrics._argmin_math_1d(qx, v, qz, p0x, p0y, p0z, em, ids, 2.0).astype(jnp.float32),
              (qy,),
              (jnp.ones_like(qy),),
          )
          assert np.all(np.isfinite(np.asarray(g)))
        elif target == 'route_min_sq':
          assert st_route.sdc_paths is not None
          g = jax.grad(
              lambda y_in: jnp.sum(
                  _route_metrics._compute_sdc_paths_min_sq_and_idx(
                      jnp.float32(5.0), y_in, st_route.sdc_paths
                  )[0]
              )
          )(jnp.float32(1.0 + qy_shift))
          assert np.isfinite(float(g))
        else:
          _run_bug64_idm(st_idm, cur_idm, 8 if target == 'idm_packed' else 35)


@forall(
    offset=integers(1, 100_000),
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug65_x64_int64_and_float64_reject_cuda_ffi_no_truncation(offset, seed):
  """[WAYMAXFX-BUG-65] int64 timestamps/ids & float64 fields bypass CUDA FFI without 32-bit truncation."""
  from waymax.agents import waypoint_following_agent as _wfa

  big_ts = (1 << 40) + offset
  with jax.enable_x64(True):
    st = _make_compact_state(
        batch_shape=(2,), N=3, T=5, P=8, M=2, L=6, seed=seed, include_paths=True, timestep_val=1
    )

    for site in (
        'abstract_dyn_ts64',
        'rg_id64',
        'pae_metrics_f64',
        'pae_step_ts64',
        'overlap_f64',
        'idm_f64',
        'proj_f64',
    ):
      def _forbid(*_a, _s=site, **_kw):
        raise AssertionError(f'CUDA FFI must reject 64-bit input at {_s}')

      with (
          mock.patch.object(_ck, 'is_available', return_value=True),
          mock.patch.object(_ck, 'scatter_step_inplace_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'offroad_algo_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'metrics_all7_sdc_algo_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'metrics_sdc_subset_algo_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'bicycle_step_sdc_inplace_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'overlap_sdc_algo_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'overlap_any_all_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'idm_lead_cuda', side_effect=_forbid),
          mock.patch.object(_ck, 'project_traj_cuda', side_effect=_forbid),
      ):
        if site == 'abstract_dyn_ts64':
          ts64 = jnp.full((2, 3, 5), big_ts, dtype=jnp.int64)
          sim_t = st.sim_trajectory.replace(timestamp_micros=ts64)
          ref_t = st.log_trajectory.replace(timestamp_micros=ts64)
          upd = datatypes.TrajectoryUpdate(
              x=jnp.zeros((2, 3, 1), dtype=jnp.float32),
              y=jnp.zeros((2, 3, 1), dtype=jnp.float32),
              yaw=jnp.zeros((2, 3, 1), dtype=jnp.float32),
              vel_x=jnp.zeros((2, 3, 1), dtype=jnp.float32),
              vel_y=jnp.zeros((2, 3, 1), dtype=jnp.float32),
              valid=jnp.ones((2, 3, 1), dtype=jnp.bool_),
          )
          out = _abstract_dyn.apply_trajectory_update_to_state(
              upd, sim_t, ref_t, st.object_metadata.is_sdc, 1
          )
          assert out.timestamp_micros.dtype == jnp.int64
          assert int(out.timestamp_micros[0, 0, 2]) == big_ts
        elif site == 'rg_id64':
          rg0 = jax.tree.map(lambda a: a[0], st.roadgraph_points)
          rg64 = rg0.replace(ids=rg0.ids.astype(jnp.int64) + big_ts)
          q = jnp.array([[1.0, 2.0, 0.0]], dtype=jnp.float32)
          sd = _rg_metrics.compute_signed_distance_to_nearest_road_edge_point(q, rg64)
          assert np.all(np.isfinite(np.asarray(sd)))
        elif site == 'pae_metrics_f64':
          st64 = st.replace(sim_trajectory=st.sim_trajectory.replace(y=st.sim_trajectory.y.astype(jnp.float64)))
          ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st64)
          assert ok is False
          pae_all = _pae.PlanningAgentEnvironment(
              dynamics.StateDynamics(),
              config.EnvironmentConfig(
                  max_num_objects=3, init_steps=2,
                  metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
              ),
          )
          # Pure-JAX fallback computes float64 log_divergence (not truncated to float32 by FFI),
          # triggering MetricResult.validate()'s float32 dtype assertion cleanly without FFI.
          with pytest.raises(AssertionError, match='float64'):
            pae_all.metrics(st64)
          pae_sub = _pae.PlanningAgentEnvironment(
              dynamics.StateDynamics(),
              config.EnvironmentConfig(
                  max_num_objects=3, init_steps=2,
                  metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap')),
              ),
          )
          m_sub = pae_sub.metrics(st64)
          assert m_sub['offroad'].value.shape == (2,)
          assert m_sub['overlap'].value.shape == (2,)
        elif site == 'pae_step_ts64':
          ts64 = jnp.full((2, 3, 5), big_ts, dtype=jnp.int64)
          st64 = _pat.PlanningAgentSimulatorState(
              **st.replace(
                  sim_trajectory=st.sim_trajectory.replace(timestamp_micros=ts64),
                  log_trajectory=st.log_trajectory.replace(timestamp_micros=ts64),
              ),
              sim_agent_actor_states=[],
          )
          pae = _pae.PlanningAgentEnvironment(
              dynamics.InvertibleBicycleModel(),
              config.EnvironmentConfig(max_num_objects=3, init_steps=2, compute_reward=False),
          )
          act = datatypes.Action(
              data=jnp.zeros((2, 2), dtype=jnp.float32),
              valid=jnp.ones((2, 1), dtype=jnp.bool_),
          )
          out_st = pae.step(st64, act)
          assert out_st.sim_trajectory.timestamp_micros.dtype == jnp.int64
          assert int(out_st.sim_trajectory.timestamp_micros[0, 0, 2]) == big_ts
        elif site == 'overlap_f64':
          st64 = st.replace(sim_trajectory=st.sim_trajectory.replace(y=st.sim_trajectory.y.astype(jnp.float64)))
          ov_m = _overlap_metrics.OverlapMetric()
          res_sdc = ov_m.compute_sdc(st64)
          assert res_sdc.value.shape == (2,)
          cur64 = datatypes.dynamic_slice(st64.sim_trajectory, 1, 1, axis=-1)
          res_all = ov_m.compute_overlap(cur64)
          assert res_all.value.shape == (2, 3)
        elif site == 'idm_f64':
          # Cast non-x fields (y, length, width, vel_y) to float64 and verify idm_lead_cuda is bypassed!
          st0 = jax.tree.map(lambda a: a[0] if getattr(a, 'ndim', 0) > 0 else a, st)
          cur = st0.current_sim_trajectory
          cur64 = cur.replace(
              y=cur.y.astype(jnp.float64),
              length=cur.length.astype(jnp.float64),
              width=cur.width.astype(jnp.float64),
              vel_y=cur.vel_y.astype(jnp.float64),
          )
          for pts in (4, 35):
            pol = agents.IDMRoutePolicy(additional_lookahead_points=pts)
            # Without bypassing validate(), float64 Trajectory raises AssertionError before FFI.
            with pytest.raises(AssertionError):
              pol._get_accel(st0.log_trajectory, cur64.xyz[..., 0, :], cur64.speed[..., 0], cur64)
            # Bypassing validate() exercises idm_policy.py's explicit float32 FFI dtype guard directly!
            with mock.patch.object(datatypes.Trajectory, 'validate', lambda self: None):
              out = pol._get_accel(st0.log_trajectory, cur64.xyz[..., 0, :], cur64.speed[..., 0], cur64)
            assert out.dtype == jnp.float64
            assert np.all(np.isfinite(np.asarray(out)))
        else:
          st0 = jax.tree.map(lambda a: a[0] if getattr(a, 'ndim', 0) > 0 else a, st)
          xy64 = jnp.zeros((3, 1, 2), dtype=jnp.float64)
          proj, _, _ = _wfa._project_to_a_trajectory(xy64, st0.log_trajectory)
          assert proj.dtype == jnp.float64


@forall(
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug66_zero_sized_dims_bypass_cuda_ffi_cleanly(seed):
  """[WAYMAXFX-BUG-66] Zero-sized P/B/N/T/M/L dims bypass CUDA FFI cleanly."""
  for empty_dim in ('P0', 'N0', 'T0', 'M0', 'L0', 'B0'):
    def _forbid(*_a, _ed=empty_dim, **_kw):
      raise AssertionError(f'CUDA FFI must not be launched for empty dim {_ed}')

    with (
        mock.patch.object(_ck, 'is_available', return_value=True),
        mock.patch.object(_ck, 'offroad_algo_cuda', side_effect=_forbid),
        mock.patch.object(_ck, 'metrics_all7_sdc_algo_cuda', side_effect=_forbid),
        mock.patch.object(_ck, 'metrics_sdc_subset_algo_cuda', side_effect=_forbid),
    ):
      if empty_dim == 'P0':
        st = _make_compact_state(batch_shape=(2,), N=2, T=4, P=0, M=2, L=4, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
        rg0 = jax.tree.map(lambda a: a[0], st.roadgraph_points)
        with pytest.raises((ValueError, TypeError)):
          _rg_metrics.compute_signed_distance_to_nearest_road_edge_point(
              jnp.zeros((2, 3), dtype=jnp.float32), rg0
          )
      elif empty_dim == 'N0':
        st = _make_compact_state(batch_shape=(2,), N=0, T=4, P=4, M=2, L=4, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
      elif empty_dim == 'T0':
        st = _make_compact_state(batch_shape=(2,), N=2, T=0, P=4, M=2, L=4, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
      elif empty_dim == 'M0':
        st = _make_compact_state(batch_shape=(2,), N=2, T=4, P=4, M=0, L=4, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
      elif empty_dim == 'L0':
        st = _make_compact_state(batch_shape=(2,), N=2, T=4, P=4, M=2, L=0, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st)
        assert ok is False
      else:
        # B=0 paired with P=0 bypasses CUDA FFI; B=0 with P>0 works cleanly on CPU native & pure JAX.
        st_b0p0 = _make_compact_state(batch_shape=(0,), N=2, T=4, P=0, M=2, L=4, seed=seed, include_paths=True)
        ok, *_ = _pae._check_fused_sdc_cuda_eligibility(_ALL7_METRICS, st_b0p0)
        assert ok is False
        st_b0 = _make_compact_state(batch_shape=(0,), N=2, T=4, P=4, M=2, L=4, seed=seed, include_paths=True)
        pae = _pae.PlanningAgentEnvironment(
            dynamics.StateDynamics(),
            config.EnvironmentConfig(
                max_num_objects=2, init_steps=2,
                metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
            ),
        )
        with mock.patch.object(_ck, 'is_available', return_value=False):
          out_cpu = pae.metrics(st_b0)
          with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
            out_jax = pae.metrics(st_b0)
        for k in _ALL7_METRICS:
          assert out_cpu[k].value.shape == (0,)
          assert out_jax[k].value.shape == (0,)


@forall(
    act_val=floats(0.15, 0.4, width=32),
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug69_enclosing_ad_trace_detection_under_grad_lax_scan(act_val, seed):
  """[WAYMAXFX-BUG-69] _has_active_ad_trace/_has_ad_tracer detect enclosing AD inside grad(lax.scan)."""
  scan_len = 2
  st = _make_compact_state(batch_shape=(2,), N=2, T=6, P=4, M=1, L=4, seed=seed, include_paths=True)
  env_cfg = config.EnvironmentConfig(
      max_num_objects=2, init_steps=2,
      metrics=config.MetricsConfig(metrics_to_run=('log_divergence', 'overlap')),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)
  s0 = pae.reset(st)
  seen_active: list[bool] = []
  seen_cpu_ok: list[bool] = []

  def _loss(act_seq):
    def _body(s, a):
      seen_active.append(_ck._has_active_ad_trace())
      seen_cpu_ok.append(_cpuk.can_use_cpu_ffi(s.sim_trajectory.x))
      s_next = pae.step(s, datatypes.Action(data=a, valid=jnp.ones((2, 1), dtype=jnp.bool_)))
      m = pae.metrics(s_next)
      return s_next, m['log_divergence'].value

    _, vals = jax.lax.scan(_body, s0, act_seq)
    return jnp.sum(vals)

  act_seq = jnp.full((scan_len, 2, 2), act_val, dtype=jnp.float32)
  g = jax.jit(jax.grad(_loss))(act_seq)
  assert np.all(np.isfinite(np.asarray(g)))
  assert seen_active and all(seen_active)
  assert seen_cpu_ok and not any(seen_cpu_ok)

  def _exp_loss(lx):
    res = _rollout.evaluate_expert_rollout(
        st.replace(log_trajectory=st.log_trajectory.replace(x=lx)),
        pae,
        rollout_num_steps=scan_len,
    )
    return jnp.sum(res.final_sdc_x)

  g_exp = jax.grad(_exp_loss)(st.log_trajectory.x)
  assert np.all(np.isfinite(np.asarray(g_exp)))


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug93_closed_loop_session_state_immutability_and_cow(seed):
  """[WAYMAXFX-BUG-93] Exposed ClosedLoopSession.state & input scenario remain immutable across steps."""
  B, N, T = 2, 3, 10
  st = _make_compact_state(batch_shape=(B,), N=N, T=T, P=12, M=2, L=6, seed=seed, include_paths=True)
  orig_log_x = np.array(st.log_trajectory.x, copy=True)
  env_cfg = config.EnvironmentConfig(max_num_objects=N, init_steps=2, compute_reward=False)
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)

  for disable_cpu in (False, True):
    ctx = (
        mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'})
        if disable_cpu
        else contextlib.nullcontext()
    )
    with ctx:
      for n_steps in (2, 4):
        sess = _session.ClosedLoopSession(pae)
        sess.reset(st)
        assert sess.using_native_cpu == (not disable_cpu and _cpuk.is_available())
        s_before = sess.state
        # Populate host _npy_value cache explicitly via np.asarray.
        before_x_copy = np.array(np.asarray(s_before.sim_trajectory.x), copy=True)
        for k in range(n_steps):
          act = np.full((B, 2), 0.5 + 0.1 * k, dtype=np.float32)
          sess.step(act)
        s_after = sess.state

        # Snapshot s_before & caller's input scenario MUST remain bit-identical!
        np.testing.assert_array_equal(np.asarray(s_before.sim_trajectory.x), before_x_copy)
        np.testing.assert_array_equal(np.asarray(st.log_trajectory.x), orig_log_x)
        # Subsequent snapshot s_after MUST reflect updated timesteps!
        assert not np.array_equal(np.asarray(s_after.sim_trajectory.x), before_x_copy)
        sess.close()


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug94_prefilled_nonsdc_mid_episode_state_and_metrics_masked(seed):
  """[WAYMAXFX-BUG-94] Mid-episode ClosedLoopSession masks t > sess.timestep when _prefilled_nonsdc=True."""
  B, N, T = 2, 2, 7
  st = _make_compact_state(batch_shape=(B,), N=N, T=T, P=4, M=1, L=4, seed=seed, include_paths=True)
  # Place future non-SDC (n=1) at (-1.0, -1.0) with valid=True so leaking future non-SDC
  # overlaps the unstepped SDC placeholder at (-1.0, -1.0)!
  env_cfg = config.EnvironmentConfig(
      max_num_objects=N, init_steps=2,
      metrics=config.MetricsConfig(metrics_to_run=('overlap', 'offroad')),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)
  with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
    for k_steps in (1, 2):
      sess = _session.ClosedLoopSession(pae)
      sess.reset(st)
      for _ in range(k_steps):
        sess.step(np.zeros((B, 2), dtype=np.float32))
      t_cur = sess.timestep
      # Simulate _prefilled_nonsdc=True with future non-SDC trajectories filled at (-1, -1).
      sim_t = sess._state.sim_trajectory
      future_mask = jnp.arange(T, dtype=jnp.int32) > t_cur
      pref_x = sim_t.x.at[:, 1, :].set(jnp.where(future_mask, jnp.float32(-1.0), sim_t.x[:, 1, :]))
      pref_y = sim_t.y.at[:, 1, :].set(jnp.where(future_mask, jnp.float32(-1.0), sim_t.y[:, 1, :]))
      pref_v = sim_t.valid.at[:, 1, :].set(jnp.where(future_mask, True, sim_t.valid[:, 1, :]))
      sess._state = sess._state.replace(sim_trajectory=sim_t.replace(x=pref_x, y=pref_y, valid=pref_v))
      sess._prefilled_nonsdc = True

      snap = sess.state
      assert not bool(np.any(np.asarray(snap.sim_trajectory.valid[:, :, t_cur + 1 :])))
      np.testing.assert_array_equal(np.asarray(snap.sim_trajectory.x[:, :, t_cur + 1 :]), -1.0)

      # Evaluating metrics extending past t_cur MUST NOT leak overlap at (-1, -1)!
      res = sess.evaluate_metrics(
          metrics_to_run=('overlap',), start_step=t_cur + 1, rollout_num_steps=2
      )
      np.testing.assert_array_equal(np.asarray(res['overlap'].value), 0.0)
      np.testing.assert_array_equal(np.asarray(res['overlap'].valid), False)
      sess.close()


@forall(
    shape=sampled_from(((2,), (2, 3), (1, 4, 2))),
    dt_str=sampled_from(('float32', 'int32', 'bool')),
    trials=25,
)
def test_bug97_jax_to_torch_blocks_before_from_dlpack(shape, dt_str):
  """[WAYMAXFX-BUG-97] _jax_to_torch calls arr.block_until_ready() strictly before from_dlpack."""
  events: list[str] = []
  arr_real = jnp.zeros(shape, dtype=getattr(jnp, dt_str))

  class _SpyArr:
    def block_until_ready(self):
      events.append('block_until_ready')
      return arr_real.block_until_ready()

  class _FakeTorch:
    @staticmethod
    def from_dlpack(x):
      events.append('from_dlpack')
      return x

    @staticmethod
    def from_numpy(x):
      events.append('from_numpy')
      return x

  _session._jax_to_torch(_SpyArr(), _FakeTorch)  # type: ignore[arg-type]
  assert events == ['block_until_ready', 'from_dlpack']


_BUG98_SESS_CACHE: list[Any] = []


@forall(
    non_contig=booleans(),
    is_f64=booleans(),
    target=sampled_from(('step', 'ref_xy')),
    trials=8,
)
def test_bug98_pytorch_cuda_stream_synced_before_from_dlpack(non_contig, is_f64, target):
  """[WAYMAXFX-BUG-98] Importing PyTorch CUDA tensor syncs current_stream before jnp.from_dlpack."""
  events: list[tuple[Any, ...]] = []

  class _FakeStream:
    def __init__(self, dev):
      self.dev = dev

    def synchronize(self):
      events.append(('sync', self.dev))

  class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, contig: bool = True):
      self._arr = arr
      self.is_cuda = True
      self.device = 'cuda:0'
      self.dtype = 'f64' if arr.dtype == np.float64 else 'f32'
      self._contig = contig
      self.shape = arr.shape

    def detach(self):
      return self

    def to(self, *, dtype=None):
      if dtype == 'f32':
        return _FakeTensor(self._arr.astype(np.float32), contig=self._contig)
      return self

    def is_contiguous(self):
      return self._contig

    def contiguous(self):
      return _FakeTensor(np.ascontiguousarray(self._arr), contig=True)

  fake_torch = types.SimpleNamespace(
      Tensor=_FakeTensor,
      float32='f32',
      cuda=types.SimpleNamespace(current_stream=lambda dev: _FakeStream(dev)),
  )

  def _fake_from_dlpack(t):
    events.append(('from_dlpack', t.is_contiguous(), t.dtype))
    return jnp.asarray(t._arr)

  st = _make_compact_state(batch_shape=(2,), N=2, T=5, P=8, include_paths=False)
  with (
      mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}),
      mock.patch.dict(sys.modules, {'torch': fake_torch}),
      mock.patch.object(jnp, 'from_dlpack', side_effect=_fake_from_dlpack),
  ):
    if not _BUG98_SESS_CACHE:
      pae = _pae.PlanningAgentEnvironment(
          dynamics.InvertibleBicycleModel(),
          config.EnvironmentConfig(max_num_objects=2, init_steps=2, compute_reward=False),
      )
      _BUG98_SESS_CACHE.append(_session.ClosedLoopSession(pae))
    sess = _BUG98_SESS_CACHE[0]
    sess.reset(st)
    dt = np.float64 if is_f64 else np.float32
    t = _FakeTensor(np.zeros((2, 2), dtype=dt), contig=not non_contig)
    if target == 'step':
      sess.step(t)
      assert events[0] == ('sync', 'cuda:0')
      assert events[1][0] == 'from_dlpack' and events[1][1] is True
    else:
      out = sess._convert_ref_xy_to_jax(t)
      assert out.dtype == jnp.float32
      assert events == [('sync', 'cuda:0'), ('from_dlpack', True, 'f32')]
    sess.close()


@forall(
    src_kind=sampled_from(('np', 'jax', 'fake_torch')),
    dt_name=sampled_from(('float64', 'float32', 'float16', 'int64')),
    non_contig=booleans(),
    disable_cpu=booleans(),
    bad_shape=sampled_from((None, (2, 3), (3, 2), (2,))),
    trials=20,
)
def test_bug99_roadgraph_topk_ref_xy_dtype_cast_and_shape_validation(
    src_kind, dt_name, non_contig, disable_cpu, bad_shape
):
  """[WAYMAXFX-BUG-99] roadgraph_topk casts ref_xy to float32, validates shape, matches filter_topk."""
  B, N, T, P, K = 2, 2, 4, 16, 6
  st = _make_compact_state(batch_shape=(B,), N=N, T=T, P=P, include_paths=False)
  pae = _pae.PlanningAgentEnvironment(
      dynamics.InvertibleBicycleModel(),
      config.EnvironmentConfig(max_num_objects=N, init_steps=2, compute_reward=False),
  )

  class _FakeCpuTensor:
    def __init__(self, arr: np.ndarray):
      self._arr = arr
      self.is_cuda = False
      self.dtype = str(arr.dtype)
      self.shape = arr.shape

    def detach(self):
      return self

    def to(self, *, dtype=None):
      if dtype == 'float32':
        return _FakeCpuTensor(self._arr.astype(np.float32))
      return self

    def cpu(self):
      return self

    def numpy(self):
      return self._arr

  fake_torch = types.SimpleNamespace(Tensor=_FakeCpuTensor, float32='float32')
  dt = getattr(np, dt_name)
  shape = (B, 2) if bad_shape is None else bad_shape
  arr = np.arange(math.prod(shape), dtype=dt).reshape(shape)
  if non_contig and arr.ndim == 2:
    big = np.zeros((shape[0] * 2, shape[1] * 2), dtype=dt)
    big[::2, ::2] = arr
    arr = big[::2, ::2]

  if src_kind == 'fake_torch':
    ref_in: Any = _FakeCpuTensor(arr)
  elif src_kind == 'jax':
    with jax.enable_x64(dt_name in ('float64', 'int64')):
      ref_in = jnp.asarray(arr)
  else:
    ref_in = arr

  ctx_cpu = (
      mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'})
      if disable_cpu
      else contextlib.nullcontext()
  )
  ctx_torch = (
      mock.patch.dict(sys.modules, {'torch': fake_torch})
      if src_kind == 'fake_torch'
      else contextlib.nullcontext()
  )
  with ctx_cpu, ctx_torch:
    sess = _session.ClosedLoopSession(pae)
    sess.reset(st)
    if bad_shape is not None:
      with pytest.raises(ValueError, match='ref_xy shape'):
        sess.roadgraph_topk(K, ref_xy=ref_in, as_torch=False)
    else:
      got = sess.roadgraph_topk(K, ref_xy=ref_in, as_torch=False)
      ref = datatypes.filter_topk_roadgraph_points(
          st.roadgraph_points, jnp.asarray(arr, dtype=jnp.float32), K
      )
      for lg, lr in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
        np.testing.assert_array_equal(np.asarray(lg), np.asarray(lr))
    sess.close()


@forall(
    seeds=lists(integers(0, 100_000), min_size=4, max_size=5, unique=True),
    trials=2,
)
def test_bug100_cross_device_jax_inputs_auto_transfer_two_cpu_devices(seeds):
  """[WAYMAXFX-BUG-100] ClosedLoopSession auto-transfers cross-device inputs and updates _jax_device across reset()."""
  # Subprocess with 2 genuine distinct JAX CPU devices (cpu:0 vs cpu:1), exercising
  # both directions (cpu:0 <-> cpu:1) and reusing the SAME sessions across reset() device switches.
  code = f"""
import os, numpy as np, jax, jax.numpy as jnp
from waymax import config, dynamics, datatypes
from waymax.env import planning_agent_environment as pae_mod, session as sess_mod

devs = jax.devices('cpu')
assert len(devs) == 2, f'expected 2 cpu devices, got {{devs}}'
d0, d1 = devs[0], devs[1]

def mk_state(seed):
  rng = np.random.default_rng(seed)
  B, N, T, P = 2, 2, 6, 12
  x = rng.uniform(0, 20, (B, N, T)).astype(np.float32)
  y = rng.uniform(-5, 5, (B, N, T)).astype(np.float32)
  z = np.zeros((B, N, T), np.float32)
  vx = np.full((B, N, T), 5.0, np.float32)
  vy = np.zeros((B, N, T), np.float32)
  yaw = np.zeros((B, N, T), np.float32)
  l = np.full((B, N, T), 4.5, np.float32)
  w = np.full((B, N, T), 2.0, np.float32)
  h = np.full((B, N, T), 1.5, np.float32)
  v = np.ones((B, N, T), np.bool_)
  ts = np.zeros((B, N, T), np.int32)
  traj = datatypes.Trajectory(
      x=jnp.asarray(x), y=jnp.asarray(y), z=jnp.asarray(z),
      vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy), yaw=jnp.asarray(yaw),
      valid=jnp.asarray(v), timestamp_micros=jnp.asarray(ts),
      length=jnp.asarray(l), width=jnp.asarray(w), height=jnp.asarray(h),
  )
  is_sdc = jnp.array([[True, False], [True, False]])
  meta = datatypes.ObjectMetadata(
      ids=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N)),
      object_types=jnp.ones((B, N), jnp.int32),
      is_sdc=is_sdc, is_modeled=is_sdc, is_valid=jnp.ones((B, N), jnp.bool_),
      objects_of_interest=is_sdc, is_controlled=jnp.zeros((B, N), jnp.bool_),
  )
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(rng.uniform(-10, 30, (B, P)).astype(np.float32)),
      y=jnp.asarray(rng.uniform(-10, 10, (B, P)).astype(np.float32)),
      z=jnp.zeros((B, P), jnp.float32),
      dir_x=jnp.ones((B, P), jnp.float32), dir_y=jnp.zeros((B, P), jnp.float32),
      dir_z=jnp.zeros((B, P), jnp.float32),
      types=jnp.full((B, P), 15, jnp.int32),
      ids=jnp.broadcast_to(jnp.arange(P, dtype=jnp.int32), (B, P)),
      valid=jnp.ones((B, P), jnp.bool_),
  )
  tl = datatypes.TrafficLights(
      x=jnp.zeros((B, 1, T), jnp.float32), y=jnp.zeros((B, 1, T), jnp.float32),
      z=jnp.zeros((B, 1, T), jnp.float32), state=jnp.zeros((B, 1, T), jnp.int32),
      lane_ids=jnp.full((B, 1, T), -1, jnp.int32), valid=jnp.zeros((B, 1, T), jnp.bool_),
  )
  return datatypes.SimulatorState(
      sim_trajectory=traj, log_trajectory=traj, log_traffic_light=tl,
      object_metadata=meta, timestep=jnp.asarray(0, jnp.int32), roadgraph_points=rg,
  )

env = pae_mod.PlanningAgentEnvironment(
    dynamics.InvertibleBicycleModel(),
    config.EnvironmentConfig(max_num_objects=2, init_steps=2, compute_reward=False),
)
s_coloc = sess_mod.ClosedLoopSession(env)
s_cross = sess_mod.ClosedLoopSession(env)
for seed in {list(seeds)!r}:
  # Switch the SAME reused sessions back and forth between cpu:0 and cpu:1 via reset()!
  for state_dev, input_dev in ((d0, d1), (d1, d0)):
    st = jax.tree.map(lambda a, _dev=state_dev: jax.device_put(a, _dev), mk_state(seed))
    s_coloc.reset(st)
    s_cross.reset(st)
    assert s_coloc._jax_device == state_dev, f'coloc device mismatch: {{s_coloc._jax_device}} != {{state_dev}}'
    assert s_cross._jax_device == state_dev, f'cross device mismatch: {{s_cross._jax_device}} != {{state_dev}}'
    rng = np.random.default_rng(seed + (100 if state_dev == d0 else 200))
    a_raw = rng.uniform(-0.2, 0.2, (2, 2)).astype(np.float32)
    a_same = jax.device_put(a_raw, state_dev)
    a_other = jax.device_put(a_raw, input_dev)
    s_coloc.step(a_same)
    s_cross.step(a_other)
    act_same = datatypes.Action(data=a_same, valid=jax.device_put(jnp.ones((2, 1), jnp.bool_), state_dev))
    act_other = datatypes.Action(data=a_other, valid=jax.device_put(jnp.ones((2, 1), jnp.bool_), input_dev))
    s_coloc.step(act_same)
    s_cross.step(act_other)
    np.testing.assert_array_equal(
        np.asarray(s_coloc.state.sim_trajectory.x), np.asarray(s_cross.state.sim_trajectory.x)
    )
    np.testing.assert_array_equal(
        np.asarray(s_coloc.state.sim_trajectory.y), np.asarray(s_cross.state.sim_trajectory.y)
    )
    ref_np = rng.uniform(-5, 5, (2, 2)).astype(np.float32)
    rg_c = s_coloc.roadgraph_topk(4, ref_xy=jax.device_put(ref_np, state_dev), as_torch=False)
    rg_x = s_cross.roadgraph_topk(4, ref_xy=jax.device_put(ref_np, input_dev), as_torch=False)
    np.testing.assert_array_equal(np.asarray(rg_c.ids), np.asarray(rg_x.ids))
s_coloc.close()
s_cross.close()
"""
  env_sub = dict(
      os.environ,
      CUDA_VISIBLE_DEVICES='',
      JAX_PLATFORMS='cpu',
      WAYMAX_DISABLE_CPU_KERNELS='1',
      XLA_FLAGS='--xla_force_host_platform_device_count=2',
  )
  proc = subprocess.run(
      [sys.executable, '-c', code],
      env=env_sub,
      capture_output=True,
      text=True,
      timeout=45,
      check=False,
  )
  assert proc.returncode == 0, f'stderr={proc.stderr}\nstdout={proc.stdout}'


_BUG101_SESS_CACHE: list[Any] = []


@forall(
    ops=lists(
        sampled_from(('hist_jax', 'rg_jax', 'step_metrics', 'jax_write', 'direct_sync', 'reset')),
        min_size=4,
        max_size=8,
    ),
    trials=15,
)
def test_bug101_interleaved_jax_and_direct_cuda_stream_sync_tokens(ops):
  """[WAYMAXFX-BUG-101] _sync_jax_for_direct drains _jax_read_token, refreshes _sim_ptrs on _jax_dirty, reset/close clear state."""
  st = _make_compact_state(batch_shape=(2,), N=2, T=6, P=8, include_paths=False)
  blocked: list[Any] = []
  orig_block = jax.block_until_ready

  def _spy_block(x):
    blocked.append(x)
    return orig_block(x)

  with (
      mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}),
      mock.patch.object(jax, 'block_until_ready', side_effect=_spy_block),
      mock.patch.object(_session, '_cuda_ptr', side_effect=lambda a: id(a)),
  ):
    if not _BUG101_SESS_CACHE:
      pae = _pae.PlanningAgentEnvironment(
          dynamics.InvertibleBicycleModel(),
          config.EnvironmentConfig(
              max_num_objects=2, init_steps=2,
              metrics=config.MetricsConfig(metrics_to_run=('offroad',)),
          ),
      )
      _BUG101_SESS_CACHE.append(_session.ClosedLoopSession(pae))
    sess = _BUG101_SESS_CACHE[0]
    sess.reset(st)
    for op in ops:
      if op == 'hist_jax':
        _, valid_j = sess.history_window(3, as_torch=False)
        assert sess._jax_read_token is valid_j
      elif op == 'rg_jax':
        rg_out = sess.roadgraph_topk(4, as_torch=False)
        assert sess._jax_read_token is rg_out.valid
      elif op == 'step_metrics':
        m = sess.step_metrics()
        assert sess._jax_read_token is m['offroad'].valid
      elif op == 'jax_write':
        sess._jax_dirty = True
      elif op == 'direct_sync':
        had_tok = sess._jax_read_token is not None
        was_dirty = sess._jax_dirty
        blocked.clear()
        sess._sync_jax_for_direct()
        assert sess._jax_read_token is None
        assert sess._jax_dirty is False
        if had_tok:
          assert len(blocked) >= 1
        if was_dirty:
          assert len(sess._sim_ptrs) == 11
      elif op == 'reset':
        sess._direct_active = True
        sess._jax_dirty = True
        sess.reset(st)
        assert sess._direct_active is False
        assert sess._jax_dirty is False
        assert sess._jax_read_token is None
    sess.close()
    assert sess._direct_active is False
    assert sess._jax_dirty is False
    assert sess._jax_read_token is None


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug103_closed_loop_session_reused_across_different_horizons(seed):
  """[WAYMAXFX-BUG-103] Reused ClosedLoopSession.history_window clamps dynamically to current T."""
  B, N = 2, 2
  pae = _pae.PlanningAgentEnvironment(
      dynamics.InvertibleBicycleModel(),
      config.EnvironmentConfig(max_num_objects=N, init_steps=2, compute_reward=False),
  )
  for disable_cpu in (False, True):
    ctx = (
        mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'})
        if disable_cpu
        else contextlib.nullcontext()
    )
    with ctx:
      for T1, T2 in ((10, 16), (16, 10)):
        st1 = _make_compact_state(batch_shape=(B,), N=N, T=T1, P=8, seed=seed, include_paths=False)
        st2 = _make_compact_state(batch_shape=(B,), N=N, T=T2, P=8, seed=seed + 1, include_paths=False)
        for hist_len in (3, 5):
          reused = _session.ClosedLoopSession(pae)
          reused.reset(st1)
          assert reused.using_native_cpu == (not disable_cpu and _cpuk.is_available())
          reused.history_window(hist_len)
          reused.reset(st2)
          assert reused.using_native_cpu == (not disable_cpu and _cpuk.is_available())

          fresh = _session.ClosedLoopSession(pae)
          fresh.reset(st2)

          steps_to_run = T2 - 2
          act = np.full((B, 2), 0.1, dtype=np.float32)
          for _ in range(steps_to_run):
            reused.step(act)
            fresh.step(act)
            v1, m1 = reused.history_window(hist_len)
            v2, m2 = fresh.history_window(hist_len)
            np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
            np.testing.assert_array_equal(np.asarray(m1), np.asarray(m2))
          reused.close()
          fresh.close()


@functools.lru_cache(maxsize=8)
def _cached_bug105_pae_and_jax_fns(allow_inj: bool, prec: str):
  env_cfg = config.EnvironmentConfig(
      max_num_objects=3,
      init_steps=2,
      allow_new_objects_after_warmup=allow_inj,
      precision_mode=prec,
      metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
  )
  pae = _pae.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), env_cfg)

  @jax.jit
  def _jit_expert_jax(s):
    with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
      return _rollout.evaluate_expert_rollout(s, pae, rollout_num_steps=3)

  @jax.jit
  def _jit_rollout_metrics_jax(s):
    with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
      return _rollout.evaluate_rollout_metrics(
          s, pae, start_step=2, rollout_num_steps=3, metrics_to_run=_ALL7_METRICS
      )

  sess_jax = _session.ClosedLoopSession(pae)
  return pae, _jit_expert_jax, _jit_rollout_metrics_jax, sess_jax


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug105_native_cpu_parity_multi_sdc_zero_sdc_b_thresholds(seed):
  """[WAYMAXFX-BUG-105] Native CPU evaluate_expert_rollout/evaluate_rollout_metrics/ClosedLoopSession match pure JAX."""
  if not _cpuk.is_available():
    pytest.skip('_cpu_eval_c not compiled')
  N, T, P = 3, 6, 8

  for B in (4, 16):
    rng = np.random.default_rng(seed + B)
    # Pack all 4 SDC cardinalities (normal, 0-SDC, multi-SDC, all-SDC) into every batch!
    is_sdc = np.zeros((B, N), dtype=np.bool_)
    is_sdc[0, 0] = True                  # normal single SDC
    # row 1: 0 SDC (all False)
    is_sdc[2, 0] = True
    is_sdc[2, 2] = True                  # multi-SDC
    is_sdc[3, :] = True                  # all-SDC
    for b in range(4, B):
      is_sdc[b, :] = rng.random(N) < 0.35

    st = _make_compact_state(
        batch_shape=(B,), N=N, T=T, P=P, M=2, L=6,
        seed=seed, include_paths=True, is_sdc_override=is_sdc,
    )
    # Also build a 0-SDC + single-SDC batch (<= 1 SDC/row) so native CpuSession activates!
    is_sdc_le1 = np.zeros((B, N), dtype=np.bool_)
    for b in range(B):
      if b % 3 != 1:
        is_sdc_le1[b, b % N] = True
    st_le1 = st.replace(object_metadata=st.object_metadata.replace(is_sdc=jnp.asarray(is_sdc_le1)))

    for allow_inj in (False, True):
      for prec in ('algo_exact', 'math_exact'):
        pae, jit_expert_jax, jit_rm_jax, sess_jax = _cached_bug105_pae_and_jax_fns(allow_inj, prec)
        with mode.precision_mode(prec):
          # 1. evaluate_expert_rollout parity (B < 16 two-phase AND B >= 16 L2-hot single-phase).
          out_cpu = _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=3)
          out_jax = jit_expert_jax(st)

          for k in _ALL7_METRICS:
            np.testing.assert_array_equal(
                np.asarray(out_cpu.metrics[k].valid), np.asarray(out_jax.metrics[k].valid)
            )
            np.testing.assert_allclose(
                np.asarray(out_cpu.metrics[k].value),
                np.asarray(out_jax.metrics[k].value),
                atol=1e-4,
                rtol=1e-4,
            )
          np.testing.assert_allclose(
              np.asarray(out_cpu.final_sdc_x), np.asarray(out_jax.final_sdc_x), atol=1e-4
          )

          # 2. evaluate_rollout_metrics parity on multi-SDC / 0-SDC batch.
          rm_cpu = _rollout.evaluate_rollout_metrics(
              st, pae, start_step=2, rollout_num_steps=3, metrics_to_run=_ALL7_METRICS
          )
          rm_jax = jit_rm_jax(st)
          for k in _ALL7_METRICS:
            np.testing.assert_array_equal(
                np.asarray(rm_cpu[k].valid), np.asarray(rm_jax[k].valid)
            )
            np.testing.assert_allclose(
                np.asarray(rm_cpu[k].value),
                np.asarray(rm_jax[k].value),
                atol=1e-4,
                rtol=1e-4,
            )

          # 3a. Multi-SDC ClosedLoopSession MUST cleanly fall back to JAX without leaking Py_buffers.
          sess_jax.reset(st)
          assert sess_jax.using_native_cpu is False
          sess_jax.step(np.zeros((B, 2), dtype=np.float32))
          sess_jax.close()

          # 3b. 0-SDC + single-SDC ClosedLoopSession runs native CPU & matches pure JAX!
          sess_cpu = _session.ClosedLoopSession(pae)
          sess_cpu.reset(st_le1)
          assert sess_cpu.using_native_cpu is True
          act = np.full((B, 2), 0.15, dtype=np.float32)
          sess_cpu.step(act)
          m_sess_cpu = sess_cpu.evaluate_metrics(
              metrics_to_run=_ALL7_METRICS, start_step=2, rollout_num_steps=1
          )
          with mock.patch.dict(os.environ, {'WAYMAX_DISABLE_CPU_KERNELS': '1'}):
            sess_jax.reset(st_le1)
            assert sess_jax.using_native_cpu is False
            sess_jax.step(act)
            m_sess_jax = sess_jax.evaluate_metrics(
                metrics_to_run=_ALL7_METRICS, start_step=2, rollout_num_steps=1
            )
          for k in _ALL7_METRICS:
            np.testing.assert_array_equal(
                np.asarray(m_sess_cpu[k].valid), np.asarray(m_sess_jax[k].valid)
            )
            np.testing.assert_allclose(
                np.asarray(m_sess_cpu[k].value),
                np.asarray(m_sess_jax[k].value),
                atol=1e-4,
                rtol=1e-4,
            )
          sess_cpu.close()
          sess_jax.close()


@forall(
    seq=lists(sampled_from(('1', '4', '2', '8', '1', '64', '999', '0', 'abc')), min_size=4, max_size=7),
    trials=4,
)
def test_bug106_runtime_waymax_cpu_threads_resize_no_deadlock(seq):
  """[WAYMAXFX-BUG-106] Runtime WAYMAX_CPU_THREADS mutations resize CpuThreadPool cleanly without deadlock."""
  if not _cpuk.is_available():
    pytest.skip('_cpu_eval_c not compiled')
  ext = _cpuk.get_ext()
  assert ext is not None
  st = _make_compact_state(batch_shape=(4,), N=2, T=7, P=8, M=2, L=6, include_paths=True)
  pae = _pae.PlanningAgentEnvironment(
      dynamics.InvertibleBicycleModel(),
      config.EnvironmentConfig(
          max_num_objects=2, init_steps=2,
          metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
      ),
  )
  orig_env = os.environ.get('WAYMAX_CPU_THREADS')
  try:
    os.environ['WAYMAX_CPU_THREADS'] = '1'
    assert _cpuk.is_available()
    ref = _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=2)
    for val in seq:
      os.environ['WAYMAX_CPU_THREADS'] = val
      assert _cpuk.is_available()
      got_n = int(ext.get_num_threads())
      if val.isdigit() and int(val) >= 1:
        assert got_n == min(64, int(val))
      else:
        assert 1 <= got_n <= 64
      cur = _rollout.evaluate_expert_rollout(st, pae, rollout_num_steps=2)
      np.testing.assert_array_equal(
          np.asarray(cur.final_sdc_x), np.asarray(ref.final_sdc_x)
      )
  finally:
    if orig_env is None:
      os.environ.pop('WAYMAX_CPU_THREADS', None)
    else:
      os.environ['WAYMAX_CPU_THREADS'] = orig_env
    _cpuk.is_available()


# ---------------------------------------------------------------------------
# Section 7: Dataloader, C99 Protobuf/Scenario Decoders, & Pinned Host Pool
# (BUG-04, BUG-15, BUG-16, BUG-18, BUG-19, BUG-20, BUG-21, BUG-22, BUG-23,
#  BUG-24, BUG-25, BUG-29, BUG-38, BUG-39, BUG-44, BUG-46, BUG-47, BUG-48,
#  BUG-49, BUG-53, BUG-58, BUG-59, BUG-75, BUG-76, BUG-77, BUG-78, BUG-83,
#  BUG-84, BUG-85, BUG-86, BUG-91, BUG-102, BUG-107)
# ---------------------------------------------------------------------------


def _mock_rlimit_memlock(soft: int, hard: int):
  """Cross-platform sys.modules mock for POSIX resource.getrlimit."""
  fake_res = types.SimpleNamespace(
      RLIMIT_MEMLOCK=8,
      RLIM_INFINITY=-1,
      getrlimit=lambda _r: (soft, hard),
  )
  return mock.patch.dict(sys.modules, {'resource': fake_res})


def _make_unpacked_example_bytes(entries: Sequence[tuple[str, str, np.ndarray]]) -> bytes:
  """Encodes unpacked FloatList (wire 5) or unpacked Int64List (wire 0) tf.train.Example."""
  parts = bytearray()
  for name, kind, arr in entries:
    flat = np.asarray(arr).ravel()
    if kind == 'float':
      payload = b''.join(b'\x0d' + struct.pack('<f', float(v)) for v in flat.tolist())
      ftag = b'\x12'
    else:
      payload = b''.join(b'\x08' + proto_wire._encode_varint(int(v)) for v in flat.tolist())
      ftag = b'\x1a'
    kb = name.encode('utf-8')
    feat = ftag + proto_wire._encode_varint(len(payload)) + payload
    ent = (
        b'\x0a' + proto_wire._encode_varint(len(kb)) + kb
        + b'\x12' + proto_wire._encode_varint(len(feat)) + feat
    )
    parts.extend(b'\x0a' + proto_wire._encode_varint(len(ent)) + ent)
  return b'\x0a' + proto_wire._encode_varint(len(parts)) + bytes(parts)


@forall(
    shuf_seed=integers(0, (1 << 31) - 1),
    sharded=booleans(),
    buf_size=sampled_from((1, 2, 4)),
    trials=15,
)
def test_bug04_tf_examples_dataset_typed_prng_and_global_rng_untouched(
    tmp_path: Path, shuf_seed, sharded, buf_size
):
  """[WAYMAXFX-BUG-04] Shuffled tf_examples_dataset works with typed PRNG keys & leaves random.getstate() untouched."""
  td = tmp_path / f'b04_{shuf_seed}_{int(sharded)}_{buf_size}'
  td.mkdir(parents=True, exist_ok=True)
  recs = [tfrecord.encode_example({'v': np.array([i], dtype=np.int64)}) for i in range(6)]
  if sharded:
    tfrecord.write_tfrecord(str(td / 'data-00000-of-00002'), recs[:3])
    tfrecord.write_tfrecord(str(td / 'data-00001-of-00002'), recs[3:])
    path_spec = str(td / 'data@2')
  else:
    p = str(td / 'single.tfrecord')
    tfrecord.write_tfrecord(p, recs)
    path_spec = p

  feats = {'v': tfrecord.FixedLenFeature((1,), np.int64)}
  pre = lambda raw: tfrecord.parse_example(raw, feats)

  rng_state_before = random.getstate()
  with mock.patch.object(jax.random, 'PRNGKey', side_effect=jax.random.key):
    ds1 = dataloader_utils.tf_examples_dataset(
        path=path_spec,
        data_format=config.DataFormat.TFRECORD,
        preprocess_fn=pre,
        shuffle_seed=shuf_seed,
        shuffle_buffer_size=buf_size,
        repeat=1,
        batch_dims=(),
        num_workers=1,
        prefetch_size=1,
    )
    out1 = [int(x['v'][0]) for x in ds1.as_numpy_iterator()]
    ds2 = dataloader_utils.tf_examples_dataset(
        path=path_spec,
        data_format=config.DataFormat.TFRECORD,
        preprocess_fn=pre,
        shuffle_seed=shuf_seed,
        shuffle_buffer_size=buf_size,
        repeat=1,
        batch_dims=(),
        num_workers=1,
        prefetch_size=1,
    )
    out2 = [int(x['v'][0]) for x in ds2.as_numpy_iterator()]

  assert random.getstate() == rng_state_before
  assert isinstance(ds1._shuffle_seed, int)
  assert out1 == out2
  assert sorted(out1) == list(range(6))


def _make_tiny_batched_pre_fn():
  """Tiny 2-feature C99 _batch_filler preprocess_fn (~60B/record) for fast pipeline tests."""
  cap = proto_wire.compile_c_schema(
      [
          (b'x', 0, 0, 1, 1, 4, 4, 0, 0, 0),
          (b'y', 1, 0, 1, 1, 4, 4, 0, 0, 0),
      ],
      2,
  )

  def _batch_filler(
      records,
      pool=None,
      num_workers=1,
      buffer_pool=None,
      target_batch_dims=(),
      return_raw_dsts=False,
  ):
    del pool, num_workers
    bs = len(records)
    dsts = None
    if buffer_pool is not None:
      while True:
        try:
          cand = buffer_pool.get_nowait()
        except queue.Empty:
          break
        if isinstance(cand, list) and len(cand) == 2 and cand[0].shape[0] == bs:
          dsts = cand
          break
    if dsts is None:
      dsts = [np.empty((bs, 4), dtype=np.float32), np.empty((bs, 4), dtype=np.float32)]
    proto_wire.parse_records_into(cap, records, dsts, 0, bs)
    sh = (*target_batch_dims, 4) if target_batch_dims else (bs, 4)
    out = {'x': dsts[0].reshape(sh), 'y': dsts[1].reshape(sh)}
    return (out, dsts) if return_raw_dsts else out

  def _pre(raw):
    return _batch_filler((raw,))

  _pre._accepts_memoryview = True  # type: ignore[attr-defined]
  _pre._batch_filler = _batch_filler  # type: ignore[attr-defined]
  return _pre


def _bug24_inv_post(ex):
  return ex['x']


_bug24_inv_post._mode_invariant = True  # type: ignore[attr-defined]


def _bug25_drop_post(ex):
  return ex['x'][..., 0]


@forall(
    corrupt_kind=sampled_from(('bad_proto', 'missing_key')),
    bad_idx=sampled_from((0, 2, 3)),
    num_workers=sampled_from((2, 4)),
    trials=4,
)
def test_bug15_multithreaded_mmap_decode_error_raises_value_error_not_buffer_error(
    tmp_path: Path, corrupt_kind, bad_idx, num_workers
):
  """[WAYMAXFX-BUG-15] Corrupt/missing record in multithreaded mmap batch raises ValueError, never BufferError."""
  td = tmp_path / f'b15_{corrupt_kind}_{bad_idx}_{num_workers}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  tf_path = str(td / 'corrupt.tfrecord')
  valid_rec = _make_minimal_womd_tfexample_bytes(seed=1, max_num_rg_points=16)
  if corrupt_kind == 'bad_proto':
    bad_rec = b'\x0a\xff\xff\xff\xff\xff\xff\xff\xff\xff\x02'
  else:
    bad_rec = _make_minimal_womd_tfexample_bytes(
        seed=2, max_num_rg_points=16, omit_keys=('state/current/x',)
    )
  recs = [valid_rec] * 4
  recs[bad_idx] = bad_rec
  tfrecord.write_tfrecord(tf_path, recs)

  cfg = config.DatasetConfig(
      path=tf_path,
      data_format=config.DataFormat.TFRECORD,
      max_num_objects=16,
      max_num_rg_points=16,
      include_sdc_paths=False,
      batch_dims=(4,),
      repeat=1,
      num_workers=num_workers,
      prefetch_size=1,
  )
  gen = womd_dataloader.simulator_state_generator(cfg)
  try:
    with pytest.raises(ValueError) as exc_info:
      next(gen)
    assert not isinstance(exc_info.value, BufferError)
  finally:
    gen.close()
  if os.path.exists('/proc/self/maps'):
    assert tf_path not in Path('/proc/self/maps').read_text(encoding='utf-8')


@forall(
    copy_rows=integers(1, 3),
    tail_rows=integers(1, 3),
    bad_vlen=sampled_from((0, 11, 12, 16)),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug16_c_verify_remaining_varints_rejects_overlong_in_skipped_tail(
    copy_rows, tail_rows, bad_vlen, seed
):
  """[WAYMAXFX-BUG-16] C99 verify_remaining_varints rejects >10B varints in skipped tail rows."""
  if not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('C99 proto_wire accelerator not available')
  rng = np.random.default_rng(seed)
  src_rows = copy_rows + tail_rows
  head_vals = rng.integers(-10_000, 10_000, size=copy_rows, dtype=np.int64)
  payload = bytearray()
  for v in head_vals.tolist():
    payload.extend(proto_wire._encode_varint(int(v)))
  # Build skipped tail rows: valid 10-byte -1 varints vs illegal >10-byte varint.
  for ti in range(tail_rows):
    if bad_vlen > 0 and ti == tail_rows - 1:
      payload.extend(b'\x80' * (bad_vlen - 1) + b'\x00')
    else:
      payload.extend(b'\xff' * 9 + b'\x01')  # valid 10-byte -1

  ilist = b'\x0a' + proto_wire._encode_varint(len(payload)) + bytes(payload)
  feat = b'\x1a' + proto_wire._encode_varint(len(ilist)) + ilist
  ent = b'\x0a\x01k\x12' + proto_wire._encode_varint(len(feat)) + feat
  fmsg = b'\x0a' + proto_wire._encode_varint(len(ent)) + ent
  raw = b'\x0a' + proto_wire._encode_varint(len(fmsg)) + fmsg

  cap = proto_wire.compile_c_schema([(b'k', 0, 1, src_rows, copy_rows, 1, 1, 0, 0)], 1)
  dst = [np.empty((copy_rows,), dtype=np.int64)]
  if bad_vlen > 0:
    with pytest.raises(ValueError):
      proto_wire.parse_records_into(cap, (raw,), dst, 0, 0)
  else:
    assert proto_wire.parse_records_into(cap, (raw,), dst, 0, 0) is None
    np.testing.assert_array_equal(dst[0], head_vals)


@forall(
    prefetch_size=sampled_from((1, 2)),
    raise_in_producer=booleans(),
    trials=10,
)
def test_bug18_examples_dataset_full_queue_early_close_or_exc_no_deadlock(
    tmp_path: Path, prefetch_size, raise_in_producer
):
  """[WAYMAXFX-BUG-18] ExamplesDataset never deadlocks when prefetch queue is full on close or producer error."""
  td = tmp_path / f'b18_{prefetch_size}_{int(raise_in_producer)}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  p = str(td / 'recs.tfrecord')
  tfrecord.write_tfrecord(
      p, [tfrecord.encode_example({'v': np.array([i], dtype=np.int64)}) for i in range(6)]
  )
  calls = [0]

  def _pre(raw: bytes) -> dict[str, np.ndarray]:
    calls[0] += 1
    if raise_in_producer and calls[0] >= prefetch_size + 3:
      raise RuntimeError('simulated producer failure on full queue')
    return tfrecord.parse_example(raw, {'v': tfrecord.FixedLenFeature((1,), np.int64)})

  ds = tfrecord.ExamplesDataset(
      files=[p],
      preprocess_fn=_pre,
      repeat=None,
      batch_dims=(1,),
      num_workers=1,
      prefetch_size=prefetch_size,
  )
  t0 = time.monotonic()
  it = ds.as_numpy_iterator()
  _ = next(it)
  time.sleep(0.05)  # Allow producer to fill prefetch queue completely.
  if raise_in_producer:
    with pytest.raises(RuntimeError, match='simulated producer failure'):
      for _ in range(prefetch_size + 6):
        next(it)
  it.close()
  assert time.monotonic() - t0 < 3.0


@forall(
    vals=lists(
        floats(
            -1e6,
            1e6,
            allow_nan=True,
            allow_infinity=True,
            special=(
                0.0,
                -0.0,
                math.pi,
                -math.pi,
                2.0 * math.pi,
                -2.0 * math.pi,
                float(np.nextafter(np.float32(math.pi), np.float32(math.inf))),
                float(np.nextafter(np.float32(-math.pi), np.float32(-math.inf))),
                float(np.nextafter(np.float32(-math.pi), np.float32(0.0))),
                -1e-7,
                1e-7,
                -1e-20,
                -1e6,
                1e6,
            ),
            width=32,
        ),
        min_size=4,
        max_size=24,
    ),
    unpacked=booleans(),
    missing_default=sampled_from((4.5, -5.0, 10.0, -math.pi - 0.5)),
    trials=30,
)
def test_bug19_c_wrap_yaw_ieee754_bitexact_and_missing_default_wrapped(
    vals, unpacked, missing_default
):
  """[WAYMAXFX-BUG-19] C99 SLOT_FLAG_WRAP_YAW matches NumPy float32 bit-exact & wraps missing defaults."""
  if not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('C99 proto_wire accelerator not available')
  arr = np.asarray(vals, dtype=np.float32)
  n = len(arr)
  if unpacked:
    raw = _make_unpacked_example_bytes([('y', 'float', arr)])
  else:
    raw = proto_wire.encode_example({'y': arr})

  cap = proto_wire.compile_c_schema(
      [(b'y', 0, 0, 1, 1, n, n, 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW)], 1
  )
  dst = [np.empty((n,), dtype=np.float32)]
  assert proto_wire.parse_records_into(cap, (raw,), dst, 0, 0) is None
  got = dst[0]
  pi32 = np.float32(np.pi)
  two_pi32 = np.float32(2.0 * np.pi)
  with np.errstate(invalid='ignore'):
    ref = np.float32((arr + pi32) % two_pi32 - pi32)

  nan_m = np.isnan(ref)
  assert np.array_equal(np.isnan(got), nan_m)
  fin_m = ~nan_m
  np.testing.assert_array_equal(got[fin_m].view(np.uint32), ref[fin_m].view(np.uint32))

  # Missing state/current/bbox_yaw default outside [-pi, pi) MUST also be wrapped in _fill_missing.
  cfg = config.DatasetConfig(
      path='unused',
      max_num_objects=4,
      max_num_rg_points=8,
      include_sdc_paths=False,
      aggregate_timesteps=True,
  )
  orig_desc = womd_utils.get_features_description

  def _desc_with_yaw_default(**kw):
    d = dict(orig_desc(**kw))
    sp = d['state/current/bbox_yaw']
    d['state/current/bbox_yaw'] = tfrecord.FixedLenFeature(
        sp.shape, sp.dtype, default_value=float(missing_default)
    )
    return d

  raw_missing = _make_minimal_womd_tfexample_bytes(
      seed=0, max_num_rg_points=8, omit_keys=('state/current/bbox_yaw',)
  )
  with mock.patch.object(womd_utils, 'get_features_description', side_effect=_desc_with_yaw_default):
    pre_fn = womd_dataloader._make_sim_state_preprocess_fn(cfg, soa_direct=True)
    out = pre_fn(raw_missing)
  yaw_cur = out['state/all/bbox_yaw'][:, 10]
  exp_def = np.float32((np.float32(missing_default) + pi32) % two_pi32 - pi32)
  np.testing.assert_array_equal(yaw_cur.view(np.uint32), np.full_like(yaw_cur, exp_def).view(np.uint32))


class _Bug20UnhashablePost:
  __hash__ = None  # type: ignore[assignment]

  def __init__(self, scale: float) -> None:
    self.scale = scale

  def __call__(self, ex: dict[str, jax.Array]) -> jax.Array:
    return ex['val'] + (jnp.float32(1000.0 * self.scale) if mode.is_math_exact() else jnp.float32(0.0))


@forall(
    distributed=booleans(),
    hashable=booleans(),
    seq=lists(sampled_from(('algo_exact', 'math_exact')), min_size=3, max_size=5),
    trials=8,
)
def test_bug20_mid_iteration_precision_mode_toggle_custom_postprocess(
    tmp_path: Path, distributed, hashable, seq
):
  """[WAYMAXFX-BUG-20] Toggling precision_mode between next(gen) calls takes immediate effect."""
  td = tmp_path / f'b20_{int(distributed)}_{int(hashable)}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  p = str(td / 'seq.tfrecord')
  tfrecord.write_tfrecord(
      p, [tfrecord.encode_example({'val': np.array([float(i)], dtype=np.float32)}) for i in range(16)]
  )
  feats = {'val': tfrecord.FixedLenFeature((1,), np.float32)}
  pre = lambda raw: tfrecord.parse_example(raw, feats)
  if hashable:
    post: Any = lambda ex: ex['val'] + (jnp.float32(1000.0) if mode.is_math_exact() else jnp.float32(0.0))
  else:
    post = _Bug20UnhashablePost(1.0)

  cfg = config.DatasetConfig(
      path=p,
      data_format=config.DataFormat.TFRECORD,
      batch_dims=(2,),
      repeat=None,
      distributed=distributed,
      num_workers=1,
      prefetch_size=2,
  )
  gen = dataloader_utils.get_data_generator(cfg, pre, post)
  try:
    for step_i, m_name in enumerate(seq):
      with mode.precision_mode(m_name):
        got = np.asarray(next(gen)).ravel()
      expected_offset = 1000.0 if m_name == 'math_exact' else 0.0
      # Records are [0,1], [2,3], ...; every element has exact mode offset applied.
      base = np.array([float(2 * step_i), float(2 * step_i + 1)], dtype=np.float32)
      np.testing.assert_allclose(got, base + expected_offset, atol=1e-4)
  finally:
    gen.close()


_BUG21_ELF_VERIFIED: list[bool] = []


@forall(
    yaws=lists(floats(-1e6, 1e6, special=(1e6, -1e6, 100.0, -100.0), width=32), min_size=4, max_size=8),
    trials=10,
)
def test_bug21_linux_elf_proto_wire_c_links_libm_and_ld_bind_now(yaws):
  """[WAYMAXFX-BUG-21] Linux _proto_wire_c.so records DT_NEEDED libm, resolves fmodf under LD_BIND_NOW=1."""
  if not _IS_LINUX or not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('Linux C accelerator not active')
  if not _BUG21_ELF_VERIFIED:
    so_path = proto_wire._proto_wire_c.__file__
    assert so_path and so_path.endswith('.so')
    if shutil.which('readelf'):
      out = subprocess.check_output(['readelf', '-d', so_path], text=True)
      assert 'libm.so' in out
      assert 'RPATH' not in out and 'RUNPATH' not in out
    if shutil.which('ldd'):
      proc = subprocess.run(['ldd', '-r', so_path], capture_output=True, text=True, check=False)
      combined = proc.stdout + '\n' + proc.stderr
      bad = [ln for ln in combined.splitlines() if 'undefined symbol:' in ln and 'Py' not in ln]
      assert bad == [], f'Unresolved symbols: {bad}'
    code = (
        'import numpy as np\n'
        'from waymax.dataloader import proto_wire\n'
        'arr = np.array([1e6, -1e6, 100.0, -100.0, 3.1415927, -3.1415927], dtype=np.float32)\n'
        'raw = proto_wire.encode_example({"y": arr})\n'
        'cap = proto_wire.compile_c_schema([(b"y", 0, 0, 1, 1, len(arr), len(arr), 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW)], 1)\n'
        'dst = [np.empty(len(arr), dtype=np.float32)]\n'
        'assert proto_wire.parse_records_into(cap, (raw,), dst, 0, 0) is None\n'
        'assert np.all(np.isfinite(dst[0]))\n'
    )
    env_sub = dict(os.environ, LD_BIND_NOW='1', CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
    proc = subprocess.run(
        [sys.executable, '-c', code], env=env_sub, capture_output=True, text=True, timeout=15, check=False
    )
    assert proc.returncode == 0, f'stderr={proc.stderr}'
    _BUG21_ELF_VERIFIED.append(True)

  # Exercise fmodf wrap_yaw path across randomized extreme float32 arrays.
  arr = np.asarray(yaws, dtype=np.float32)
  raw = proto_wire.encode_example({'y': arr})
  cap = proto_wire.compile_c_schema(
      [(b'y', 0, 0, 1, 1, len(arr), len(arr), 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW)], 1
  )
  dst = [np.empty((len(arr),), dtype=np.float32)]
  assert proto_wire.parse_records_into(cap, (raw,), dst, 0, 0) is None
  assert np.all(np.isfinite(dst[0]))


@forall(
    shuf_seed=sampled_from((None, 7, 12345)),
    n_files=sampled_from((1, 2)),
    trials=8,
)
def test_bug22_examples_dataset_early_close_joins_producer_and_unmaps(
    tmp_path: Path, shuf_seed, n_files
):
  """[WAYMAXFX-BUG-22] ExamplesDataset early close() joins producer thread & releases all mmaps."""
  td = tmp_path / f'b22_{shuf_seed}_{n_files}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  rec = tfrecord.encode_example({
      'x': np.arange(4, dtype=np.float32),
      'y': np.arange(4, dtype=np.float32),
  })
  paths = []
  for fi in range(n_files):
    fp = str(td / f'shard_{fi}.tfrecord')
    tfrecord.write_tfrecord(fp, [rec] * 6)
    paths.append(fp)

  pre = _make_tiny_batched_pre_fn()
  ds = tfrecord.ExamplesDataset(
      files=paths,
      preprocess_fn=pre,
      shuffle_seed=shuf_seed,
      shuffle_buffer_size=4,
      repeat=None,
      batch_dims=(2,),
      num_workers=2,
      prefetch_size=2,
  )
  before_threads = set(threading.enumerate())
  it = ds.as_numpy_iterator()
  _ = next(it)
  it.close()
  after_threads = set(threading.enumerate()) - before_threads
  assert not any(t.is_alive() for t in after_threads)
  if os.path.exists('/proc/self/maps'):
    maps_txt = Path('/proc/self/maps').read_text(encoding='utf-8')
    for fp in paths:
      assert fp not in maps_txt
  for fp in paths:
    os.unlink(fp)


@forall(
    shuf_seed=sampled_from((None, 42)),
    n_consume=sampled_from((2, 3)),
    trials=6,
)
def test_bug23_get_data_generator_gpu_prefetch_worker_early_close_joins_and_unmaps(
    tmp_path: Path, shuf_seed, n_consume
):
  """[WAYMAXFX-BUG-23] get_data_generator early close() joins _device_prefetch_worker & releases mmaps."""
  td = tmp_path / f'b23_{shuf_seed}_{n_consume}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'recs.tfrecord')
  rec = tfrecord.encode_example({
      'x': np.arange(4, dtype=np.float32),
      'y': np.arange(4, dtype=np.float32),
  })
  tfrecord.write_tfrecord(fp, [rec] * 8)

  cfg = config.DatasetConfig(
      path=fp,
      include_sdc_paths=False,
      batch_dims=(2,),
      shuffle_seed=shuf_seed,
      shuffle_buffer_size=4,
      repeat=None,
      num_workers=2,
      prefetch_size=2,
  )
  fake_gpu = types.SimpleNamespace(platform='gpu')
  before_threads = set(threading.enumerate())
  with (
      mock.patch.object(dataloader_utils.jax, 'devices', return_value=[fake_gpu]),
      mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=False),
  ):
    gen = dataloader_utils.get_data_generator(cfg, _make_tiny_batched_pre_fn(), _bug24_inv_post)
    for _ in range(n_consume):
      _ = next(gen)
    gen.close()
  after_threads = set(threading.enumerate()) - before_threads
  assert not any(t.is_alive() for t in after_threads)
  if os.path.exists('/proc/self/maps'):
    assert fp not in Path('/proc/self/maps').read_text(encoding='utf-8')


@forall(
    n_batches=sampled_from((4, 5)),
    trials=6,
)
def test_bug24_distributed_host_buffer_recycle_waits_on_prev_sync_before_put(
    tmp_path: Path, n_batches
):
  """[WAYMAXFX-BUG-24] Distributed GPU recycling awaits block_until_ready(prev_sync) before recycle_pool.put."""
  td = tmp_path / f'b24_{n_batches}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'dist.tfrecord')
  rec = tfrecord.encode_example({
      'x': np.arange(4, dtype=np.float32),
      'y': np.arange(4, dtype=np.float32),
  })
  tfrecord.write_tfrecord(fp, [rec] * 10)

  cfg = config.DatasetConfig(
      path=fp,
      include_sdc_paths=False,
      batch_dims=(2,),
      distributed=True,
      repeat=None,
      num_workers=1,
      prefetch_size=1,
  )
  pre = _make_tiny_batched_pre_fn()
  events: list[tuple[str, int]] = []
  sharded_to_buf_ptr: dict[int, int] = {}
  synced_buf_ptrs: set[int] = set()
  submitted_buf_ptrs: set[int] = set()
  orig_dev_put = jax.device_put
  orig_block = jax.block_until_ready

  def _spy_dev_put(x, *a, **kw):
    buf_ptr = int(x['x'].ctypes.data) if isinstance(x, dict) and 'x' in x else 0
    res = orig_dev_put(x, *a, **kw)
    if buf_ptr:
      sharded_to_buf_ptr[id(res)] = buf_ptr
      submitted_buf_ptrs.add(buf_ptr)
    return res

  def _spy_block(x):
    if id(x) in sharded_to_buf_ptr:
      bp = sharded_to_buf_ptr[id(x)]
      synced_buf_ptrs.add(bp)
      events.append(('sync_sharded', bp))
    return orig_block(x)

  orig_sq = queue.SimpleQueue

  class _SpyQueue(orig_sq):  # type: ignore[valid-type, misc]
    def put(self, item, *a, **kw):
      ptrs = {int(arr.ctypes.data) for arr in item if isinstance(arr, np.ndarray)} if isinstance(item, list) else set()
      for bp in ptrs & submitted_buf_ptrs:
        assert bp in synced_buf_ptrs, 'Host buffer recycled before block_until_ready(prev_sync)!'
        synced_buf_ptrs.discard(bp)
        submitted_buf_ptrs.discard(bp)
        events.append(('recycle_synced_put', bp))
      return super().put(item, *a, **kw)

  fake_gpu = types.SimpleNamespace(platform='gpu')
  with (
      mock.patch.object(dataloader_utils.jax, 'devices', return_value=[fake_gpu]),
      mock.patch.object(dataloader_utils.jax, 'device_put', side_effect=_spy_dev_put),
      mock.patch.object(dataloader_utils.jax, 'block_until_ready', side_effect=_spy_block),
      mock.patch.object(dataloader_utils.queue, 'SimpleQueue', _SpyQueue),
  ):
    gen = dataloader_utils.get_data_generator(cfg, pre, _bug24_inv_post)
    for _ in range(n_batches):
      _ = next(gen)
    gen.close()

  assert not submitted_buf_ptrs
  syncs = [e for e in events if e[0] == 'sync_sharded']
  recycles = [e for e in events if e[0] == 'recycle_synced_put']
  assert len(syncs) >= n_batches
  assert len(recycles) >= n_batches - 1


@forall(
    distributed=booleans(),
    n_batches=sampled_from((3, 4)),
    trials=6,
)
def test_bug25_custom_postprocess_skips_host_buffer_recycling(tmp_path: Path, distributed, n_batches):
  """[WAYMAXFX-BUG-25] Custom postprocess_fn (not _mode_invariant) never uses host-buffer recycling."""
  td = tmp_path / f'b25_{int(distributed)}_{n_batches}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'drop.tfrecord')
  rec = tfrecord.encode_example({
      'x': np.arange(4, dtype=np.float32),
      'y': np.arange(4, dtype=np.float32),
  })
  tfrecord.write_tfrecord(fp, [rec] * 10)

  cfg = config.DatasetConfig(
      path=fp,
      include_sdc_paths=False,
      batch_dims=(2,),
      distributed=distributed,
      repeat=None,
      num_workers=1,
      prefetch_size=2,
  )
  pre = _make_tiny_batched_pre_fn()
  fake_gpu = types.SimpleNamespace(platform='gpu')
  with (
      mock.patch.object(dataloader_utils.jax, 'devices', return_value=[fake_gpu]),
      mock.patch.object(
          tfrecord.ExamplesDataset,
          '_iter_with_recycle',
          side_effect=AssertionError('must not recycle for custom postprocess_fn'),
      ),
  ):
    gen = dataloader_utils.get_data_generator(cfg, pre, _bug25_drop_post)
    outs = [np.asarray(next(gen)) for _ in range(n_batches)]
    gen.close()
  assert len(outs) == n_batches
  for o in outs:
    assert np.all(np.isfinite(o))


@forall(
    n_triples=sampled_from((1, 5, 16, 23)),
    t_rows=integers(1, 5),
    n_cols=integers(1, 6),
    col_off=integers(0, 2),
    seed=integers(0, 100_000),
    trials=20,
)
def test_bug29_c_deinterleave3_and_transpose2d_bounds_and_packed_unpacked_parity(
    n_triples, t_rows, n_cols, col_off, seed
):
  """[WAYMAXFX-BUG-29] C99 DEINTERLEAVE_3 & TRANSPOSE_2D reject invalid specs/bounds & match packed/unpacked."""
  if not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('C99 proto_wire accelerator not available')
  rng = np.random.default_rng(seed)
  xyz = rng.standard_normal((n_triples, 3)).astype(np.float32)
  tl_f = rng.standard_normal((t_rows, n_cols)).astype(np.float32)
  tl_i = rng.integers(-50, 500, size=(t_rows, n_cols), dtype=np.int64)
  stride = col_off + t_rows + 1

  raw_p = proto_wire.encode_example({'xyz': xyz, 'tl_f': tl_f, 'tl_i': tl_i})
  raw_u = _make_unpacked_example_bytes([('xyz', 'float', xyz), ('tl_f', 'float', tl_f), ('tl_i', 'int', tl_i)])

  cap = proto_wire.compile_c_schema(
      [
          (b'xyz', 0, 0, 1, 1, n_triples * 3, n_triples * 3, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3),
          (b'tl_f', 3, 0, t_rows, t_rows, n_cols, stride, col_off, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
          (b'tl_i', 4, 2, t_rows, t_rows, n_cols, stride, col_off, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
      ],
      5,
  )
  dst_p = [
      np.empty((n_triples,), dtype=np.float32),
      np.empty((n_triples,), dtype=np.float32),
      np.empty((n_triples,), dtype=np.float32),
      np.full((n_cols, stride), -7.0, dtype=np.float32),
      np.full((n_cols, stride), -7, dtype=np.int32),
  ]
  dst_u = [d.copy() for d in dst_p]
  assert proto_wire.parse_records_into(cap, (raw_p,), dst_p, 0, 0) is None
  assert proto_wire.parse_records_into(cap, (raw_u,), dst_u, 0, 0) is None
  for a, b in zip(dst_p, dst_u, strict=True):
    np.testing.assert_array_equal(a, b)
  np.testing.assert_array_equal(dst_p[0], xyz[:, 0])
  np.testing.assert_array_equal(dst_p[1], xyz[:, 1])
  np.testing.assert_array_equal(dst_p[2], xyz[:, 2])
  np.testing.assert_array_equal(dst_p[3][:, col_off : col_off + t_rows], tl_f.T)
  np.testing.assert_array_equal(dst_p[4][:, col_off : col_off + t_rows], tl_i.T.astype(np.int32))

  # Negative / bounds validation checks — deterministically verify ALL 8 error modes!
  for bad_case in (
      'flag_combo_deint_wrap',
      'flag_combo_trans_wrap',
      'deint_bad_out_idx',
      'deint_bad_row_len',
      'deint_bad_dt',
      'trans_small_stride',
      'undersized_dst',
      'i64_on_deint',
  ):
    with pytest.raises(ValueError):
      if bad_case == 'flag_combo_deint_wrap':
        proto_wire.compile_c_schema(
            [(b'xyz', 0, 0, 1, 1, 6, 6, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3 | proto_wire.SLOT_FLAG_WRAP_YAW)], 3
        )
      elif bad_case == 'flag_combo_trans_wrap':
        proto_wire.compile_c_schema(
            [(b'tl_f', 0, 0, 2, 2, 2, 2, 0, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D | proto_wire.SLOT_FLAG_WRAP_YAW)], 1
        )
      elif bad_case == 'deint_bad_out_idx':
        proto_wire.compile_c_schema([(b'xyz', 0, 0, 1, 1, 6, 6, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)], 2)
      elif bad_case == 'deint_bad_row_len':
        proto_wire.compile_c_schema([(b'xyz', 0, 0, 1, 1, 7, 7, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)], 3)
      elif bad_case == 'deint_bad_dt':
        proto_wire.compile_c_schema([(b'xyz', 0, 2, 1, 1, 6, 6, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)], 3)
      elif bad_case == 'trans_small_stride':
        proto_wire.compile_c_schema([(b'tl_f', 0, 0, 3, 3, 2, 2, 0, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D)], 1)
      elif bad_case == 'undersized_dst':
        small = [np.empty((max(0, n_triples - 1),), dtype=np.float32)] * 3 + dst_p[3:]
        proto_wire.parse_records_into(cap, (raw_p,), small, 0, 0)
      else:
        bad_raw = proto_wire.encode_example({'xyz': np.arange(n_triples * 3, dtype=np.int64)})
        proto_wire.parse_records_into(cap, (bad_raw,), dst_p, 0, 0)


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug38_cpu_and_unified_memory_disable_slabs_and_preserve_immutability(
    tmp_path: Path, seed
):
  """[WAYMAXFX-BUG-38] CPU and unified-memory backends disable 3-slab packing/recycling & keep batches immutable."""
  from waymax.dataloader import womd_factories

  for platform_kind in ('cpu', 'metal', 'rocm_unified'):
    td = tmp_path / f'b38_{platform_kind}_{seed}_{time.time_ns()}'
    td.mkdir(parents=True, exist_ok=True)
    fp = str(td / 'uni.tfrecord')
    recs = [_make_minimal_womd_tfexample_bytes(seed=seed + i, max_num_rg_points=8) for i in range(4)]
    tfrecord.write_tfrecord(fp, recs)

    cfg = config.DatasetConfig(
        path=fp,
        max_num_objects=8,
        max_num_rg_points=8,
        include_sdc_paths=False,
        batch_dims=(2,),
        repeat=2,
        num_workers=2,
        prefetch_size=2,
    )
    ctx_dev = (
        contextlib.nullcontext()
        if platform_kind == 'cpu'
        else mock.patch.object(
            dataloader_utils.jax,
            'devices',
            return_value=[types.SimpleNamespace(platform=platform_kind)],
        )
    )
    orig_assemble = womd_factories._assemble_sim_state_from_soa
    observed_slabs: list[Any] = []
    observed_sync: list[Any] = []

    def _spy_assemble(
        example,
        *args,
        _orig=orig_assemble,
        _obs_slabs=observed_slabs,
        _obs_sync=observed_sync,
        **kwargs,
    ):
      _obs_slabs.append(getattr(example, '_slabs', None))
      out, sync_obj = _orig(example, *args, **kwargs)
      _obs_sync.append(sync_obj)
      return out, sync_obj

    with (
        ctx_dev,
        mock.patch.object(womd_factories, '_assemble_sim_state_from_soa', side_effect=_spy_assemble),
        mock.patch.object(
            tfrecord.ExamplesDataset,
            '_iter_with_recycle',
            side_effect=AssertionError(f'must not recycle on {platform_kind} backend'),
        ),
    ):
      batches = list(womd_dataloader.simulator_state_generator(cfg))
    assert len(batches) == 4
    if proto_wire.HAS_C_ACCELERATOR:
      assert len(observed_slabs) == 4 and all(s is None for s in observed_slabs)
      assert len(observed_sync) == 4 and all(s is None for s in observed_sync)
    snaps = [jax.tree.map(lambda a: np.array(a, copy=True), b) for b in batches]
    gc.collect()
    for b, s in zip(batches, snaps, strict=True):
      for la, lb in zip(jax.tree.leaves(b), jax.tree.leaves(s), strict=True):
        np.testing.assert_array_equal(np.asarray(la), lb)


@forall(
    n_triples=sampled_from((0, 1, 7, 8, 17, 64)),
    overlap_kind=sampled_from(('partial_dst', 'identical_dst', 'src_overlaps_dst')),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug39_c_deinterleave3_overlapping_views_match_sequential_scalar(
    n_triples, overlap_kind, seed
):
  """[WAYMAXFX-BUG-39] C99 deinterleave_3_f32 handles overlapping/identical dst and src views cleanly."""
  if not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('C99 proto_wire accelerator not available')
  rng = np.random.default_rng(seed)
  xyz = rng.standard_normal((n_triples, 3)).astype(np.float32)
  raw = proto_wire.encode_example({'xyz': xyz})

  cap = proto_wire.compile_c_schema(
      [(b'xyz', 0, 0, 1, 1, n_triples * 3, n_triples * 3, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)],
      3,
  )
  if overlap_kind == 'partial_dst':
    backing = np.zeros((n_triples + 6,), dtype=np.float32)
    ref_b = backing.copy()
    d0, d1, d2 = backing[0:n_triples], backing[2 : 2 + n_triples], backing[4 : 4 + n_triples]
    r0, r1, r2 = ref_b[0:n_triples], ref_b[2 : 2 + n_triples], ref_b[4 : 4 + n_triples]
    assert proto_wire.parse_records_into(cap, (raw,), (d0, d1, d2), 0, 0) is None
    for i in range(n_triples):
      r0[i] = xyz[i, 0]
      r1[i] = xyz[i, 1]
      r2[i] = xyz[i, 2]
    np.testing.assert_array_equal(backing, ref_b)
  elif overlap_kind == 'identical_dst':
    backing = np.zeros((n_triples,), dtype=np.float32)
    ref_b = backing.copy()
    assert proto_wire.parse_records_into(cap, (raw,), (backing, backing, backing), 0, 0) is None
    for i in range(n_triples):
      ref_b[i] = xyz[i, 2]
    np.testing.assert_array_equal(backing, ref_b)
  else:
    # Embed raw protobuf bytes AND destination float32 slices inside the exact same bytearray!
    raw_bytes = xyz.tobytes()
    hdr_idx = raw.find(raw_bytes) if n_triples > 0 else 0
    pad_len = ((max(len(raw), n_triples * 12) + 64 + 3) // 4) * 4
    buf = bytearray(pad_len)
    buf[: len(raw)] = raw
    ref_buf = bytearray(buf)
    # Place d0/d1/d2 overlapping the payload region at aligned offsets!
    base_off = (hdr_idx // 4) * 4 if hdr_idx >= 0 else 0
    arr_view = np.frombuffer(buf, dtype=np.float32)
    ref_view = np.frombuffer(ref_buf, dtype=np.float32)
    i0 = base_off // 4
    d0 = arr_view[i0 : i0 + n_triples]
    d1 = arr_view[i0 + 1 : i0 + 1 + n_triples]
    d2 = arr_view[i0 + 2 : i0 + 2 + n_triples]
    r0 = ref_view[i0 : i0 + n_triples]
    r1 = ref_view[i0 + 1 : i0 + 1 + n_triples]
    r2 = ref_view[i0 + 2 : i0 + 2 + n_triples]
    # Note: scalar loop reads src[3*i..3*i+2] and writes d0[i], d1[i], d2[i] in lockstep.
    mv_rec = memoryview(buf)[: len(raw)]
    try:
      assert proto_wire.parse_records_into(cap, (mv_rec,), (d0, d1, d2), 0, 0) is None
    finally:
      mv_rec.release()
    if n_triples > 0:
      src_ref = np.frombuffer(ref_buf, dtype=np.float32, offset=hdr_idx, count=n_triples * 3)
      for i in range(n_triples):
        v0, v1, v2 = src_ref[3 * i], src_ref[3 * i + 1], src_ref[3 * i + 2]
        r0[i] = v0
        r1[i] = v1
        r2[i] = v2
    np.testing.assert_array_equal(arr_view, ref_view)


@forall(
    prefetch_size=sampled_from((2, 3)),
    seed=integers(0, 100_000),
    trials=4,
)
def test_bug44_h2d_sync_on_single_close_post_exc_and_empty_devices(tmp_path: Path, prefetch_size, seed):
  """[WAYMAXFX-BUG-44] H2D sync strictly precedes slab release/reuse across close/exc/take_count; empty devices() safe."""
  td = tmp_path / f'b44_{prefetch_size}_{seed}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)

  # 1. Empty jax.devices(): simulator_state_generator MUST succeed cleanly with ZERO IndexError!
  fp_womd = str(td / 'womd.tfrecord')
  tfrecord.write_tfrecord(
      fp_womd, [_make_minimal_womd_tfexample_bytes(seed=seed + i, max_num_rg_points=8) for i in range(4)]
  )
  cfg_womd = config.DatasetConfig(
      path=fp_womd,
      max_num_objects=8,
      max_num_rg_points=8,
      include_sdc_paths=False,
      batch_dims=(2,),
      repeat=1,
      num_workers=1,
      prefetch_size=prefetch_size,
  )
  with mock.patch.object(dataloader_utils.jax, 'devices', return_value=[]):
    gen_empty = womd_dataloader.simulator_state_generator(cfg_womd)
    st_empty = next(gen_empty)
    gen_empty.close()
  st_empty.validate()
  assert st_empty.shape == (2,)

  # 2. Strict H2D sync-before-release/reuse ordering for single_close, mid_prefetch_close, & post_exc.
  fp = str(td / 'b44.tfrecord')
  rec = tfrecord.encode_example({
      'x': np.arange(4, dtype=np.float32),
      'y': np.arange(4, dtype=np.float32),
  })
  tfrecord.write_tfrecord(fp, [rec] * 16)
  cfg = config.DatasetConfig(
      path=fp,
      max_num_objects=8,
      max_num_rg_points=8,
      include_sdc_paths=False,
      batch_dims=(2,),
      repeat=None,
      num_workers=1,
      prefetch_size=prefetch_size,
  )

  for case in ('single_close', 'mid_prefetch_close', 'post_exc'):
    base_pre = _make_tiny_batched_pre_fn()
    lock = threading.Lock()
    events: list[tuple[str, int]] = []
    next_slab_id = [0]
    allocated_ids: set[int] = set()
    released_ids: set[int] = set()
    sync_to_sid: dict[int, int] = {}

    def _tracked_batch_filler(
        records,
        pool=None,
        num_workers=1,
        buffer_pool=None,
        target_batch_dims=(),
        return_raw_dsts=False,
        _base=base_pre._batch_filler,
        _lock=lock,
        _events=events,
        _next_id=next_slab_id,
        _alloc=allocated_ids,
    ):
      bs = len(records)
      reused = None
      if buffer_pool is not None:
        while True:
          try:
            cand = buffer_pool.get_nowait()
          except queue.Empty:
            break
          if isinstance(cand, tuple) and len(cand) == 2 and isinstance(cand[0], list) and cand[0][0].shape[0] == bs:
            reused = cand
            break
      if reused is not None:
        dsts, sid = reused
        with _lock:
          _events.append(('reuse', sid))
        out, _ = _base(
            records,
            pool=pool,
            num_workers=num_workers,
            buffer_pool=None,
            target_batch_dims=target_batch_dims,
            return_raw_dsts=True,
        )
        out = dict(out)
        out['_sid'] = sid
        return (out, (dsts, sid)) if return_raw_dsts else out
      out, dsts = _base(
          records,
          pool=pool,
          num_workers=num_workers,
          buffer_pool=None,
          target_batch_dims=target_batch_dims,
          return_raw_dsts=True,
      )
      with _lock:
        sid = _next_id[0]
        _next_id[0] += 1
        _alloc.add(sid)
        _events.append(('alloc', sid))
      out = dict(out)
      out['_sid'] = sid
      return (out, (dsts, sid)) if return_raw_dsts else out

    def _tracked_pre(raw, _bf=_tracked_batch_filler):
      return _bf((raw,))

    _tracked_pre._accepts_memoryview = True  # type: ignore[attr-defined]
    _tracked_pre._batch_filler = _tracked_batch_filler  # type: ignore[attr-defined]

    orig_block = jax.block_until_ready

    def _spy_block(x, _orig=orig_block, _lock=lock, _events=events, _s2s=sync_to_sid):
      res = _orig(x)
      with _lock:
        sid = _s2s.get(id(x), -1)
        _events.append(('sync', sid))
      return res

    def _spy_release(slab_tok, _lock=lock, _events=events, _rel=released_ids):
      with _lock:
        _rel.add(slab_tok)
        _events.append(('release', slab_tok))

    call_n = [0]

    def _post(ex, distributed_devices=None, _case=case, _cn=call_n, _lock=lock, _events=events, _s2s=sync_to_sid):
      del distributed_devices
      _cn[0] += 1
      if _case == 'post_exc' and _cn[0] == 2:
        raise RuntimeError('postprocess boom')
      sid = ex['_sid']
      arr = jnp.asarray(ex['x'])
      sync_h = jnp.asarray(ex['x'])
      with _lock:
        _s2s[id(sync_h)] = sid
        _events.append(('submit', sid))
      return arr, sync_h

    _post._mode_invariant = True  # type: ignore[attr-defined]
    _post._direct_assembler = True  # type: ignore[attr-defined]

    fake_gpu = types.SimpleNamespace(platform='gpu')
    with (
        mock.patch.object(dataloader_utils.jax, 'devices', return_value=[fake_gpu]),
        mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=False),
        mock.patch.object(_pinned_host, 'release_pinned_slabs', side_effect=_spy_release),
        mock.patch.object(dataloader_utils.jax, 'block_until_ready', side_effect=_spy_block),
    ):
      gen = dataloader_utils.get_data_generator(cfg, _tracked_pre, _post)
      if case == 'single_close':
        _ = next(gen)
        gen.close()
      elif case == 'mid_prefetch_close':
        _ = next(gen)
        _ = next(gen)
        gen.close()
      else:
        _ = next(gen)
        with pytest.raises(RuntimeError, match='postprocess boom'):
          next(gen)
        gen.close()

    # Every allocated buffer MUST be returned to global pool (zero leaks, including unused prefetched ones).
    assert allocated_ids and released_ids == allocated_ids, (
        f'case={case}: leaked slabs {allocated_ids - released_ids}'
    )
    # For EVERY H2D submission of slab `sid`, a ('sync', sid) MUST occur strictly BEFORE any subsequent ('reuse', sid) or ('release', sid)!
    submitted_indices = [(idx, sid) for idx, (ev, sid) in enumerate(events) if ev == 'submit']
    assert len(submitted_indices) >= (2 if case == 'mid_prefetch_close' else 1)
    for sub_idx, sid in submitted_indices:
      next_sync = next(
          (i for i in range(sub_idx + 1, len(events)) if events[i] == ('sync', sid)),
          None,
      )
      assert next_sync is not None, f'case={case}: missing H2D sync for slab {sid}; events={events}'
      next_reuse_or_rel = next(
          (
              i
              for i in range(sub_idx + 1, len(events))
              if events[i][0] in ('reuse', 'release') and events[i][1] == sid
          ),
          None,
      )
      assert next_reuse_or_rel is not None and next_sync < next_reuse_or_rel, (
          f'case={case}: slab {sid} reused/released before H2D sync! events={events}'
      )

  # 3. take_count truncation returns every unused prefetched buffer cleanly (direct <=2 & threaded >2).
  for take_n in (1, 3):
    alloc_t: set[int] = set()
    next_t = [0]
    base_pre2 = _make_tiny_batched_pre_fn()

    def _bf_take(
        records,
        pool=None,
        num_workers=1,
        buffer_pool=None,
        target_batch_dims=(),
        return_raw_dsts=False,
        _b=base_pre2._batch_filler,
        _at=alloc_t,
        _nt=next_t,
    ):
      out, dsts = _b(
          records,
          pool=pool,
          num_workers=num_workers,
          buffer_pool=None,
          target_batch_dims=target_batch_dims,
          return_raw_dsts=True,
      )
      tid = _nt[0]
      _nt[0] += 1
      _at.add(tid)
      return (out, (dsts, tid)) if return_raw_dsts else out

    def _pre_take(raw, _bf=_bf_take):
      return _bf((raw,))

    _pre_take._accepts_memoryview = True  # type: ignore[attr-defined]
    _pre_take._batch_filler = _bf_take  # type: ignore[attr-defined]

    ds = tfrecord.ExamplesDataset(
        files=[fp],
        preprocess_fn=_pre_take,
        repeat=None,
        batch_dims=(2,),
        drop_remainder=True,
        num_workers=1,
        prefetch_size=prefetch_size,
    ).take(take_n)
    rpool: queue.SimpleQueue[Any] = queue.SimpleQueue()
    ds._recycle_pool = rpool
    yielded_tids: set[int] = set()
    for _, raw in ds._iter_with_recycle():
      assert raw is not None
      yielded_tids.add(raw[1])
      rpool.put(raw)
    assert len(yielded_tids) == take_n
    returned_tids: set[int] = set()
    while not rpool.empty():
      returned_tids.add(rpool.get_nowait()[1])
    assert returned_tids == alloc_t, f'take_n={take_n}: leaked unused prefetched buffers {alloc_t - returned_tids}'


@forall(
    sz0=sampled_from((512, 1024)),
    sz1=sampled_from((256, 512)),
    sz2=sampled_from((128, 256)),
    trials=10,
)
def test_bug46_pinned_host_live_bytes_rollback_on_exceptions(sz0, sz1, sz2):
  """[WAYMAXFX-BUG-46] _LIVE_BYTES & prior slots roll back cleanly on np.empty/cudaHostRegister exceptions."""
  ph = _pinned_host
  dts = (np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.bool_))
  byte_sizes = (sz0 * 4, sz1 * 4, sz2 * 1)
  orig_disabled, orig_shut = ph._PINNING_DISABLED, ph._SHUTTING_DOWN

  for fail_mode in ('np_empty_oom', 'reg_exc_0', 'reg_exc_1', 'reg_exc_2'):
    reg_calls: list[int] = []
    unreg_calls: list[int] = []
    fail_idx = {'reg_exc_0': 0, 'reg_exc_1': 1, 'reg_exc_2': 2}.get(fail_mode, -1)

    class _FakeCudart:
      def cudaHostRegister(self, ptr, sz, flags, _rc=reg_calls, _fi=fail_idx):
        del sz, flags
        if len(_rc) == _fi:
          raise RuntimeError(f'boom at slot {_fi}')
        _rc.append(int(ptr.value))
        return 0

      def cudaHostUnregister(self, ptr, _uc=unreg_calls):
        _uc.append(int(ptr.value))
        return 0

    try:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = False
      ph._SHUTTING_DOWN = False
      with (
          mock.patch.object(ph, '_load_cudart', return_value=_FakeCudart()),
          mock.patch.object(ph, '_compute_budget_bytes', return_value=10 * 1024 * 1024),
      ):
        if fail_mode == 'np_empty_oom':
          with (
              mock.patch.object(ph.np, 'empty', side_effect=MemoryError('oom')),
              pytest.raises(MemoryError),
          ):
            ph.acquire_pinned_slabs((sz0, sz1, sz2), dts)
          assert ph._LIVE_BYTES == 0
        else:
          with pytest.raises(RuntimeError, match='boom'):
            ph.acquire_pinned_slabs((sz0, sz1, sz2), dts)
          assert len(reg_calls) == fail_idx
          assert ph._LIVE_BYTES == sum(byte_sizes[:fail_idx])
          assert len(ph._IDLE_ORDER) == fail_idx
          ph.clear_pinned_slab_pool()
          assert len(unreg_calls) == fail_idx
          assert ph._LIVE_BYTES == 0
    finally:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = orig_disabled
      ph._SHUTTING_DOWN = orig_shut


@forall(
    avail_mib=sampled_from((50, 200, 639, 640, 1024, 12 * 1024, 64 * 1024)),
    cg_mib=sampled_from((None, 200, 1024, 32 * 1024)),
    memlock_mib=sampled_from((-1, 32, 256, 2048)),
    trials=30,
)
def test_bug47_pinned_host_budget_respects_cgroup_10pct_and_floor(avail_mib, cg_mib, memlock_mib):
  """[WAYMAXFX-BUG-47] _compute_budget_bytes respects cgroup RAM, 10% cap, memlock//2, and 64MiB floor."""
  ph = _pinned_host
  mib = 1024 * 1024
  meminfo = f'MemTotal: {avail_mib * 2 * 1024} kB\nMemAvailable: {avail_mib * 1024} kB\n'
  cg_ret = (None, None, None) if cg_mib is None else (None, cg_mib * mib, cg_mib * mib)
  soft_lim = -1 if memlock_mib < 0 else memlock_mib * mib

  with (
      mock.patch('builtins.open', return_value=io.StringIO(meminfo)),
      mock.patch.object(hardware, '_detect_cgroup_limits', return_value=cg_ret),
      _mock_rlimit_memlock(soft_lim, soft_lim),
  ):
    got = ph._compute_budget_bytes()

  eff_avail = avail_mib * mib if cg_mib is None else min(avail_mib * mib, cg_mib * mib)
  if (soft_lim >= 0 and soft_lim < ph._MIN_PINNED_BUDGET_BYTES) or (
      (eff_avail // 10) < ph._MIN_PINNED_BUDGET_BYTES
  ):
    expected = 0
  else:
    expected = min(ph._DEFAULT_MAX_PINNED_BYTES, eff_avail // 10)
    if soft_lim >= 0:
      expected = min(expected, soft_lim // 2)
  assert got == expected


@forall(
    active_kib=integers(20, 50),
    idle_kib=integers(20, 40),
    trials=15,
)
def test_bug48_pinned_host_doomed_acquire_no_eviction_and_atomic_live_bytes(active_kib, idle_kib):
  """[WAYMAXFX-BUG-48] Doomed acquire leaves idle slots untouched & detach decrements _LIVE_BYTES atomically."""
  ph = _pinned_host
  kib = 1024
  budget = (active_kib + idle_kib + 20) * kib
  unreg_calls: list[int] = []

  class _FakeCudart:
    def cudaHostRegister(self, ptr, sz, flags):
      del ptr, sz, flags
      return 0

    def cudaHostUnregister(self, ptr):
      unreg_calls.append(int(ptr.value))
      return 0

  orig_disabled, orig_shut = ph._PINNING_DISABLED, ph._SHUTTING_DOWN
  try:
    ph.clear_pinned_slab_pool()
    ph._PINNING_DISABLED = False
    ph._SHUTTING_DOWN = False
    with (
        mock.patch.object(ph, '_load_cudart', return_value=_FakeCudart()),
        mock.patch.object(ph, '_compute_budget_bytes', return_value=budget),
    ):
      s_act = ph._acquire_one_slot(active_kib * kib)
      s_idl = ph._acquire_one_slot(idle_kib * kib)
      assert s_act is not None and s_idl is not None
      ph._return_slot(s_idl)
      assert len(ph._IDLE_ORDER) == 1
      assert ph._LIVE_BYTES == (active_kib + idle_kib) * kib

      # Doomed request: active + doomed > budget -> MUST NOT evict s_idl!
      doomed_sz = (budget - active_kib * kib) + 4 * kib
      assert ph._acquire_one_slot(doomed_sz) is None
      assert len(ph._IDLE_ORDER) == 1
      assert len(unreg_calls) == 0
      assert ph._LIVE_BYTES == (active_kib + idle_kib) * kib

      # Feasible request requiring eviction: active + req <= budget -> evicts s_idl cleanly!
      feas_sz = (idle_kib + 10) * kib
      s_new = ph._acquire_one_slot(feas_sz)
      assert s_new is not None
      assert len(ph._IDLE_ORDER) == 0
      assert len(unreg_calls) == 1
      assert ph._LIVE_BYTES == active_kib * kib + feas_sz

      s_act.unregister()
      s_new.unregister()
      assert ph._LIVE_BYTES == 0
  finally:
    ph.clear_pinned_slab_pool()
    ph._PINNING_DISABLED = orig_disabled
    ph._SHUTTING_DOWN = orig_shut


@forall(
    mod_name=sampled_from(('jaxlib._jax', 'jax._src.lib', 'unittest.mock', 'builtins')),
    extra_suffix=integers(0, 9999),
    trials=20,
)
def test_bug49_is_cuda_gpu_active_strict_positive_cuda_check(mod_name, extra_suffix):
  """[WAYMAXFX-BUG-49] is_cuda_gpu_active strictly requires real jax/jaxlib GPU with 'cuda' and not 'rocm'."""
  assert _pinned_host.is_cuda_gpu_active([]) is False
  pv_cases = (
      'cuda 12080',
      'CUDA 13.0',
      f'cuda {extra_suffix}',
      '',
      'metal 1.0',
      'hip 6.0',
      'rocm 6.2',
      'cuda-rocm',
      'sycl 2025',
      None,
      123,
  )
  for platform in ('gpu', 'cpu', 'tpu', 'metal'):
    for pv in pv_cases:
      fake_cls = type(
          '_FakeDev',
          (),
          {
              '__module__': mod_name,
              'platform': platform,
              'client': types.SimpleNamespace(platform_version=pv),
          },
      )
      got = _pinned_host.is_cuda_gpu_active([fake_cls()])
      expected = (
          platform == 'gpu'
          and mod_name.startswith(('jaxlib', 'jax'))
          and isinstance(pv, str)
          and 'cuda' in pv.lower()
          and 'rocm' not in pv.lower()
      )
      assert got is expected, f'mod={mod_name}, plat={platform}, pv={pv!r}: got={got} expected={expected}'


@forall(
    has_resource=booleans(),
    soft_kib=sampled_from((64, 16 * 1024, 128 * 1024, 2 * 1024 * 1024)),
    trials=20,
)
def test_bug53_pinned_host_resource_missing_windows_and_tight_memlock(has_resource, soft_kib):
  """[WAYMAXFX-BUG-53] _compute_budget_bytes degrades cleanly without stdlib resource & respects tight RLIMIT_MEMLOCK."""
  mib = 1024 * 1024
  meminfo_8g = f'MemTotal: {8 * 1024 * 1024} kB\nMemAvailable: {8 * 1024 * 1024} kB\n'
  res_ctx = (
      _mock_rlimit_memlock(soft_kib * 1024, soft_kib * 1024)
      if has_resource
      else mock.patch.dict(sys.modules, {'resource': None})
  )
  with (
      mock.patch('builtins.open', return_value=io.StringIO(meminfo_8g)),
      mock.patch.object(hardware, '_detect_cgroup_limits', return_value=(None, None, None)),
      res_ctx,
  ):
    got = _pinned_host._compute_budget_bytes()
  ram_b = (8 * 1024 * mib) // 10
  if not has_resource:
    assert got == ram_b
  else:
    soft_b = soft_kib * 1024
    if soft_b < _pinned_host._MIN_PINNED_BUDGET_BYTES:
      assert got == 0
    else:
      assert got == min(ram_b, soft_b // 2)


@forall(
    bs=sampled_from((4, 32, 128, 256)),
    budget_mult=sampled_from((0, 1, 2, 4, 10)),
    res_prefetch=sampled_from((1, 2, 4, 8)),
    trials=25,
)
def test_bug58_large_pinned_slab_prefetch_bounded_by_pin_budget(bs, budget_mult, res_prefetch):
  """[WAYMAXFX-BUG-58] effective_dataset_prefetch is bounded by pin_budget // est_batch_bytes for >64 MiB batches."""
  cfg = config.DatasetConfig(
      path='unused',
      batch_dims=(bs,),
      max_num_objects=128,
      max_num_rg_points=30000,
      include_sdc_paths=True,
      num_paths=45,
      num_points_per_path=800,
      distributed=False,
      prefetch_size=res_prefetch,
  )
  sc_bytes = hardware.estimate_scenario_host_bytes(
      max_num_objects=cfg.max_num_objects,
      max_num_rg_points=cfg.max_num_rg_points,
      include_sdc_paths=cfg.include_sdc_paths,
      num_paths=cfg.num_paths,
      num_points_per_path=cfg.num_points_per_path,
  )
  est_bytes = bs * sc_bytes
  pin_budget = budget_mult * est_bytes
  captured: dict[str, Any] = {}

  def _fake_ds(*_a, **kw):
    captured['prefetch_size'] = kw['prefetch_size']
    return types.SimpleNamespace(as_numpy_iterator=lambda: iter(()))

  def _fake_direct(ex, distributed_devices=None):
    del distributed_devices
    return ex

  _fake_direct._direct_assembler = True  # type: ignore[attr-defined]
  _fake_direct._mode_invariant = False  # type: ignore[attr-defined]

  with (
      mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=True),
      mock.patch.object(_pinned_host, '_compute_budget_bytes', return_value=pin_budget),
      mock.patch.object(hardware, 'resolve_prefetch_size', return_value=res_prefetch),
      mock.patch.object(dataloader_utils, 'tf_examples_dataset', side_effect=_fake_ds),
  ):
    list(dataloader_utils.get_data_generator(cfg, lambda x: {}, _fake_direct))

  got_pf = captured['prefetch_size']
  if pin_budget > 0 and est_bytes > 64 * 1024 * 1024:
    max_triples = max(2, int(pin_budget // est_bytes))
    expected_pf = max(1, min(res_prefetch, max_triples - 2, 2))
    assert got_pf == expected_pf
    assert 1 <= got_pf <= 2
  else:
    assert got_pf == res_prefetch


@forall(
    n_triples=sampled_from((0, 1, 7, 15, 16, 17, 53)),
    n_elems=sampled_from((1, 7, 8, 16, 33)),
    seed=integers(0, 100_000),
    trials=25,
)
def test_bug59_c_simd_avx2_bmi2_avx512_bitexact_vs_python_oracle(n_triples, n_elems, seed):
  """[WAYMAXFX-BUG-59] C99 SIMD yaw wrap, multi-byte varints, bools, 3-way deinterleave, and 2D transpose match Python bit-exact."""
  if not proto_wire.HAS_C_ACCELERATOR:
    pytest.skip('C99 proto_wire accelerator not available')
  rng = np.random.default_rng(seed)

  # 1. Float32 yaws spanning Sterbenz & non-Sterbenz ranges + edge values.
  edge_yaws = [0.0, -0.0, math.pi, -math.pi, -1e-20, -math.pi - 1e-20, 100.0, -100.0, float('nan'), float('inf')]
  yaws = np.empty((n_elems,), dtype=np.float32)
  for i in range(n_elems):
    yaws[i] = edge_yaws[i] if i < len(edge_yaws) else float(rng.uniform(-10.0, 10.0))

  # 2. Mixed 1B/2B/3B/8B/10B int64 varints + -1 runs + bool values (0, 1, 2..127, -1).
  edge_i64 = [0, 1, 127, 128, 16383, 16384, 2_000_000, 1_550_000_000_000_000, -1, -2, -1, -1]
  i64s = np.array([edge_i64[i % len(edge_i64)] for i in range(n_elems)], dtype=np.int64)
  edge_bools = [0, 1, 2, 42, 127, 128, -1, 0]
  bvals = np.array([edge_bools[i % len(edge_bools)] for i in range(n_elems)], dtype=np.int64)

  # 3. 3-way deinterleave (non-16-multiple tails) + 2D transposed int32 & bool.
  xyz = rng.standard_normal((n_triples, 3)).astype(np.float32)
  t_rows, t_cols = 4, 5
  t_i32 = rng.choice([-1, 0, 1, 127, 128, 16384], size=(t_rows, t_cols)).astype(np.int64)
  t_bool = rng.choice([0, 1, 3, 127, -1], size=(t_rows, t_cols)).astype(np.int64)

  raw = proto_wire.encode_example({
      'yaw': yaws, 'i64': i64s, 'i32': i64s, 'b': bvals,
      'xyz': xyz, 'ti': t_i32, 'tb': t_bool,
  })
  cap = proto_wire.compile_c_schema(
      [
          (b'yaw', 0, 0, 1, 1, n_elems, n_elems, 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW),
          (b'i64', 1, 1, 1, 1, n_elems, n_elems, 0, 0, 0),
          (b'i32', 2, 2, 1, 1, n_elems, n_elems, 0, 0, 0),
          (b'b', 3, 3, 1, 1, n_elems, n_elems, 0, 0, 0),
          (b'xyz', 4, 0, 1, 1, n_triples * 3, n_triples * 3, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3),
          (b'ti', 7, 2, t_rows, t_rows, t_cols, t_rows + 2, 1, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
          (b'tb', 8, 3, t_rows, t_rows, t_cols, t_rows + 2, 1, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
      ],
      9,
  )
  dsts = [
      np.empty((n_elems,), dtype=np.float32),
      np.empty((n_elems,), dtype=np.int64),
      np.empty((n_elems,), dtype=np.int32),
      np.empty((n_elems,), dtype=np.bool_),
      np.empty((n_triples,), dtype=np.float32),
      np.empty((n_triples,), dtype=np.float32),
      np.empty((n_triples,), dtype=np.float32),
      np.zeros((t_cols, t_rows + 2), dtype=np.int32),
      np.zeros((t_cols, t_rows + 2), dtype=np.bool_),
  ]
  assert proto_wire.parse_records_into(cap, (raw,), dsts, 0, 0) is None

  # Pure-Python reference check.
  py_out = proto_wire._parse_example_py(
      raw,
      {
          'i64': tfrecord.FixedLenFeature((n_elems,), np.int64),
          'i32': tfrecord.FixedLenFeature((n_elems,), np.int32),
          'b': tfrecord.FixedLenFeature((n_elems,), np.bool_),
      },
  )
  pi32, two_pi32 = np.float32(np.pi), np.float32(2.0 * np.pi)
  with np.errstate(invalid='ignore'):
    ref_yaw = np.float32((yaws + pi32) % two_pi32 - pi32)
  assert np.array_equal(np.isnan(dsts[0]), np.isnan(ref_yaw))
  fm = ~np.isnan(ref_yaw)
  np.testing.assert_array_equal(dsts[0][fm].view(np.uint32), ref_yaw[fm].view(np.uint32))
  np.testing.assert_array_equal(dsts[1], py_out['i64'])
  np.testing.assert_array_equal(dsts[2], py_out['i32'])
  np.testing.assert_array_equal(dsts[3], py_out['b'])
  np.testing.assert_array_equal(dsts[4], xyz[:, 0])
  np.testing.assert_array_equal(dsts[5], xyz[:, 1])
  np.testing.assert_array_equal(dsts[6], xyz[:, 2])
  np.testing.assert_array_equal(dsts[7][:, 1 : 1 + t_rows], t_i32.T.astype(np.int32))
  np.testing.assert_array_equal(dsts[8][:, 1 : 1 + t_rows], (t_bool != 0).T)


@forall(
    n_rec=integers(0, 3),
    use_c=booleans(),
    trials=10,
)
def test_bug75_iter_scenario_batches_infinite_repeat_drop_remainder_terminates(
    tmp_path: Path, n_rec, use_c
):
  """[WAYMAXFX-BUG-75] repeat=None + drop_remainder=True terminates immediately when dataset_len < batch_size."""
  td = tmp_path / f'b75_{n_rec}_{int(use_c)}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'small.tfrecord')
  tfrecord.write_tfrecord(fp, [_make_scenario_proto(i) for i in range(n_rec)])
  with mock.patch.object(womd_scenario, 'HAS_C_SCENARIO_DECODER', bool(use_c and womd_scenario.HAS_C_SCENARIO_DECODER)):
    out = list(
        womd_scenario.iter_scenario_batches(
            fp,
            batch_dims=(4,),
            data_format=config.DataFormat.SCENARIO_PROTO,
            max_num_objects=4,
            max_num_rg_points=32,
            max_num_tls=2,
            include_sdc_paths=False,
            repeat=None,
            drop_remainder=True,
            pad_last_batch=False,
            num_workers=1,
        )
    )
  assert out == []


@forall(
    batch_sz=sampled_from((1, 2, 3)),
    pad_last=booleans(),
    tiny_cap=sampled_from((16, 64)),
    trials=12,
)
def test_bug76_compact_slab_overflow_repack_preserves_counts_and_sids(
    tmp_path: Path, batch_sz, pad_last, tiny_cap
):
  """[WAYMAXFX-BUG-76] SLAB_TOO_SMALL + repack_compact + last_sids preserve exact scenario IDs & counts."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')
  td = tmp_path / f'b76_{batch_sz}_{int(pad_last)}_{tiny_cap}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'sc.tfrecord')
  sids_in = [f'sid_{batch_sz}_{i}' for i in range(4)]
  tfrecord.write_tfrecord(fp, [_make_scenario_proto(i, scenario_id=s) for i, s in enumerate(sids_in)])

  rdr = womd_scenario._womd_scenario_c.ScenarioReader([fp], 8, 64, 4, 4, 16, 2, -1)
  try:
    sf = np.empty((tiny_cap,), dtype=np.float32)
    si = np.empty((tiny_cap,), dtype=np.int32)
    su = np.empty((tiny_cap,), dtype=np.uint8)
    with pytest.raises(BufferError) as exc_info:
      rdr.next_batch_compact(batch_sz, sf, si, su, pad_last, True)
    msg = str(exc_info.value)
    assert msg.startswith('SLAB_TOO_SMALL:')
    vc, req_f, req_i, req_u = (int(x) for x in msg.split(':', 1)[1].split(','))
    assert vc == batch_sz
    sf2 = np.empty((req_f,), dtype=np.float32)
    si2 = np.empty((req_i,), dtype=np.int32)
    su2 = np.empty((req_u,), dtype=np.uint8)
    uf, ui, uu = rdr.repack_compact(sf2, si2, su2)
    assert (uf, ui, uu) == (req_f, req_i, req_u)
    got_sids = tuple(rdr.last_sids(vc))
    assert got_sids == tuple(sids_in[:vc])
  finally:
    rdr.close()


@forall(
    spec_kind=sampled_from(('list_str', 'tuple_str', 'list_path', 'glob', 'dir', 'at_shard')),
    fmt_kind=sampled_from(('tfrecord', 'scenario')),
    k_shards=sampled_from((2, 3)),
    trials=12,
)
def test_bug77_multifile_sequences_globs_dirs_yield_all_shards(
    tmp_path: Path, spec_kind, fmt_kind, k_shards
):
  """[WAYMAXFX-BUG-77] Multi-file lists/tuples/Paths/globs/dirs/@N yield all K shards without dropping paths[1:]."""
  td = tmp_path / f'b77_{spec_kind}_{fmt_kind}_{k_shards}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  paths: list[str] = []
  for ki in range(k_shards):
    fname = f'sh-{ki:05d}-of-{k_shards:05d}' if spec_kind == 'at_shard' else f'sh_{ki}.tfrecord'
    fp = str(td / fname)
    if fmt_kind == 'tfrecord':
      tfrecord.write_tfrecord(fp, [_make_minimal_womd_tfexample_bytes(seed=ki, max_num_rg_points=8)])
    else:
      tfrecord.write_tfrecord(fp, [_make_scenario_proto(ki, scenario_id=f'shard_{ki}')])
    paths.append(fp)

  if spec_kind == 'list_str':
    path_arg: Any = list(paths)
  elif spec_kind == 'tuple_str':
    path_arg = tuple(paths)
  elif spec_kind == 'list_path':
    path_arg = [Path(p) for p in paths]
  elif spec_kind == 'glob':
    path_arg = str(td / 'sh_*.tfrecord')
  elif spec_kind == 'dir':
    path_arg = str(td)
  else:
    path_arg = str(td / f'sh@{k_shards}')

  batches = list(
      womd_scenario.iter_scenario_batches(
          path_arg,
          batch_dims=(1,),
          data_format=config.DataFormat.AUTO,
          max_num_objects=8,
          max_num_rg_points=8,
          max_num_tls=2,
          include_sdc_paths=False,
          drop_remainder=False,
          pad_last_batch=False,
          repeat=1,
          num_workers=1,
          prefetch_size=1,
      )
  )
  assert sum(vc for _, vc, _ in batches) == k_shards


@forall(
    vc_frac=floats(0.05, 0.99, width=32),
    seed=integers(0, 100_000),
    trials=6,
)
def test_bug78_tail_batch_shape_and_unpadded_multidim_tails_validate(
    tmp_path: Path, vc_frac, seed
):
  """[WAYMAXFX-BUG-78] _tail_batch_shape preserves math.prod == vc & unpadded multi-dim tails validate across C/Py/GPU paths."""
  # 1. Mathematical invariant across all multi-dim & 1D batch_shapes.
  for batch_shape in ((4, 2), (2, 3, 2), (3, 4), (5,)):
    flat_b = math.prod(batch_shape)
    vc = max(1, min(flat_b - 1, round(vc_frac * flat_b)))
    ts = womd_scenario._tail_batch_shape(batch_shape, vc)
    assert math.prod(ts) == vc
    if len(batch_shape) > 1 and vc % math.prod(batch_shape[1:]) == 0:
      assert ts[1:] == batch_shape[1:]
    else:
      assert ts == (vc,)

  # 2. End-to-end unpadded tail validation across BOTH divisible ((4,2), vc=4 -> (2,2))
  #    and indivisible ((4,2), vc=5 -> (5,)) tails on BOTH C dense & Python fallback, plus mocked GPU unpack.
  for batch_shape, vc, exp_shape in (
      ((4, 2), 4, (2, 2)),
      ((4, 2), 5, (5,)),
      ((2, 3, 2), 6, (1, 3, 2)),
      ((2, 3, 2), 7, (7,)),
  ):
    td = tmp_path / f'b78_{vc}_{seed}_{time.time_ns()}'
    td.mkdir(parents=True, exist_ok=True)
    fp = str(td / 'tail.tfrecord')
    tfrecord.write_tfrecord(fp, [_make_scenario_proto(seed + i) for i in range(vc)])
    for use_c in (False, True):
      with mock.patch.object(
          womd_scenario,
          'HAS_C_SCENARIO_DECODER',
          bool(use_c and womd_scenario.HAS_C_SCENARIO_DECODER),
      ):
        res = list(
            womd_scenario.iter_scenario_batches(
                fp,
                batch_dims=batch_shape,
                data_format=config.DataFormat.SCENARIO_PROTO,
                max_num_objects=4,
                max_num_rg_points=32,
                max_num_tls=2,
                include_sdc_paths=False,
                pad_last_batch=False,
                drop_remainder=False,
                num_workers=1,
            )
        )
      assert len(res) == 1
      assert res[0][1] == vc
      assert res[0][0].shape == exp_shape
      res[0][0].validate()

    # Also verify mocked GPU compact unpadded tail path passes exact tail_shape to _make_gpu_unpack_fn.
    if womd_scenario.HAS_C_SCENARIO_DECODER and batch_shape == (4, 2):
      seen_unpack_shapes: list[tuple[int, ...]] = []

      def _fake_make_unpack(b_sh, *_a, _seen=seen_unpack_shapes, **_kw):
        _seen.append(tuple(b_sh))
        return lambda df, di, du, _sh=tuple(b_sh): _sh

      with (
          mock.patch.object(womd_scenario, '_make_gpu_unpack_fn', side_effect=_fake_make_unpack),
          mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=False),
      ):
        gpu_res = list(
            womd_scenario._iter_compact_gpu_batches(
                [fp],
                batch_shape=batch_shape,
                flat_b=math.prod(batch_shape),
                max_obj=4,
                max_rg=32,
                max_tl=2,
                include_sdc_paths=False,
                num_paths=0,
                pts_per_path=0,
                pad_last_batch=False,
                drop_remainder=False,
                return_scenario_ids=False,
                max_scenarios=None,
                num_workers=1,
                prefetch_size=1,
                device=jax.devices()[0],
            )
        )
      assert len(gpu_res) == 1
      assert gpu_res[0][0] == exp_shape
      assert gpu_res[0][1] == vc
      assert exp_shape in seen_unpack_shapes


@forall(
    sdc_x0=floats(500.0, 5000.0, special=(1000.0, 2500.0), width=32),
    seed=integers(0, 100_000),
    trials=10,
)
def test_bug83_out_of_order_map_feature_before_track_wire_order_invariant(
    tmp_path: Path, sdc_x0, seed
):
  """[WAYMAXFX-BUG-83] C99 Scenario roadgraph selection is wire-order invariant & matches _decode_scenario_py."""
  td = tmp_path / f'b83_{seed}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  variants = [
      _make_scenario_proto(seed, sdc_x0=float(sdc_x0), map_before_tracks=False, interleave_map=False),
      _make_scenario_proto(seed, sdc_x0=float(sdc_x0), map_before_tracks=True, interleave_map=False),
      _make_scenario_proto(seed, sdc_x0=float(sdc_x0), map_before_tracks=False, interleave_map=True),
  ]
  decoded = []
  for vi, raw in enumerate(variants):
    fp = str(td / f'v_{vi}.tfrecord')
    tfrecord.write_tfrecord(fp, [raw])
    st_c, _, _ = next(
        womd_scenario.iter_scenario_batches(
            fp,
            batch_dims=(1,),
            data_format=config.DataFormat.SCENARIO_PROTO,
            max_num_objects=4,
            max_num_rg_points=24,
            max_num_tls=2,
            include_sdc_paths=False,
            num_workers=1,
        )
    )
    decoded.append(st_c)
    st_py, _, _ = next(
        womd_scenario._iter_python_fallback_batches(
            [fp],
            batch_shape=(1,),
            flat_b=1,
            max_obj=4,
            max_rg=24,
            max_tl=2,
            include_sdc_paths=False,
            num_paths=0,
            pts_per_path=0,
            pad_last_batch=True,
            drop_remainder=False,
            return_scenario_ids=False,
            max_scenarios=1,
            device=None,
        )
    )
    np.testing.assert_array_equal(
        np.asarray(st_c.roadgraph_points.ids), np.asarray(st_py.roadgraph_points.ids)
    )
    np.testing.assert_array_equal(
        np.asarray(st_c.roadgraph_points.x), np.asarray(st_py.roadgraph_points.x)
    )
  for vi in (1, 2):
    np.testing.assert_array_equal(
        np.asarray(decoded[vi].roadgraph_points.ids), np.asarray(decoded[0].roadgraph_points.ids)
    )


@forall(
    num_workers=sampled_from((1, 2, 4)),
    seed=integers(0, 100_000),
    trials=10,
)
def test_bug84_scenario_reader_next_batch_dense_phase3_worker_error_propagates(
    tmp_path: Path, num_workers, seed
):
  """[WAYMAXFX-BUG-84] Phase-3 worker pread failure in next_batch_dense raises RuntimeError."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')
  td = tmp_path / f'b84_{num_workers}_{seed}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'trunc.tfrecord')
  r0 = _make_scenario_proto(seed)
  r1 = _make_scenario_proto(seed + 1)
  tfrecord.write_tfrecord(fp, [r0, r1])
  rec0_total = 12 + len(r0) + 4

  rdr = womd_scenario._womd_scenario_c.ScenarioReader([fp], 4, 32, 2, 0, 0, num_workers, -1)
  try:
    bufs = womd_scenario._alloc_dense_host_buffers(1, 4, 32, 2, False, 0, 0, include_sim_traj=False)
    vc, _ = rdr.next_batch_dense(1, bufs, True, False)
    assert vc == 1
    # Truncate shard file after record 2's 12-byte header so gather_batch_spans succeeds
    # against cached cur_shard.size, while phase-3 worker pread_full fails!
    os.truncate(fp, rec0_total + 12)
    with pytest.raises(RuntimeError, match='ScenarioReader dense error'):
      rdr.next_batch_dense(1, bufs, True, False)
  finally:
    rdr.close()


_BUG85_SUBPROC_DONE: list[bool] = []


@forall(
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug85_scenario_reader_init_error_and_thread_cleanup_no_leak(tmp_path: Path, seed):
  """[WAYMAXFX-BUG-85] Partial pthread_create failures, bad init args, & open/close leave zero leaked threads or UAF."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')

  td = tmp_path / f'b85_{seed}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'ok.tfrecord')
  tfrecord.write_tfrecord(fp, [_make_scenario_proto(seed)])

  # 1. Deterministically verify invalid init args AND healthy open/close across num_workers in (1, 2, 4).
  for num_workers in (1, 2, 4):
    with pytest.raises(TypeError):
      womd_scenario._womd_scenario_c.ScenarioReader([123], 4, 16, 2, 0, 0, num_workers, -1)
    with pytest.raises(TypeError):
      womd_scenario._womd_scenario_c.ScenarioReader(12345, 4, 16, 2, 0, 0, num_workers, -1)
    r = womd_scenario._womd_scenario_c.ScenarioReader([fp], 4, 16, 2, 0, 0, num_workers, -1)
    r.close()
    del r
  gc.collect()

  # 2. Genuine partial pthread_create failure injection (0 <= k < num_workers - 1 started threads)
  #    via an isolated LD_PRELOAD interposer compiled inside tmp_path (zero stray files).
  if not _BUG85_SUBPROC_DONE:
    cc_bin = shutil.which('cc') or shutil.which('gcc')
    if _IS_LINUX and cc_bin is not None:
      c_src = td / 'fail_pthread.c'
      so_out = td / 'libfail_pthread.so'
      c_src.write_text(
          """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>

static atomic_int g_armed = 0;
static atomic_int g_remaining = -1;
static atomic_int g_failed_count = 0;

void waymax_test_arm_pthread_fail(int succeed_count) {
  atomic_store(&g_remaining, succeed_count);
  atomic_store(&g_failed_count, 0);
  atomic_store(&g_armed, 1);
}
void waymax_test_disarm_pthread_fail(void) {
  atomic_store(&g_armed, 0);
}
int waymax_test_get_pthread_fail_count(void) {
  return atomic_load(&g_failed_count);
}

int pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                   void *(*start_routine)(void *), void *arg) {
  static int (*real_pthread_create)(pthread_t *, const pthread_attr_t *,
                                    void *(*)(void *), void *) = NULL;
  if (!real_pthread_create) {
    real_pthread_create = dlsym(RTLD_NEXT, "pthread_create");
  }
  if (atomic_load(&g_armed)) {
    int rem = atomic_fetch_sub(&g_remaining, 1);
    if (rem <= 0) {
      atomic_fetch_add(&g_failed_count, 1);
      return EAGAIN;
    }
  }
  return real_pthread_create(thread, attr, start_routine, arg);
}
""",
          encoding='utf-8',
      )
      comp = subprocess.run(
          [cc_bin, '-shared', '-fPIC', '-O2', str(c_src), '-o', str(so_out), '-ldl'],
          capture_output=True,
          text=True,
          timeout=20,
          check=False,
      )
      assert comp.returncode == 0, f'compile failed: {comp.stderr}'

      code = f"""
import ctypes, gc, os, time
from waymax.dataloader import _womd_scenario_c as c

lib = ctypes.CDLL({str(so_out)!r})
lib.waymax_test_arm_pthread_fail.argtypes = [ctypes.c_int]
lib.waymax_test_disarm_pthread_fail.argtypes = []
lib.waymax_test_get_pthread_fail_count.restype = ctypes.c_int

base_tasks = len(os.listdir('/proc/self/task'))

# Healthy lifecycle check across worker counts (1, 2, 4, 8).
for nw in (1, 2, 4, 8):
  r = c.ScenarioReader([{fp!r}], 4, 16, 2, 0, 0, nw, -1)
  r.close()
  del r
gc.collect()
assert len(os.listdir('/proc/self/task')) <= base_tasks

# Inject partial pthread_create failure after starting k threads for every 0 <= k < nw - 1!
for nw in (2, 4, 6):
  for fail_after_k in range(nw - 1):
    lib.waymax_test_arm_pthread_fail(fail_after_k)
    raised = False
    try:
      c.ScenarioReader([{fp!r}], 4, 16, 2, 0, 0, nw, -1)
    except RuntimeError as exc:
      assert 'Failed to start C worker thread' in str(exc), str(exc)
      raised = True
    finally:
      lib.waymax_test_disarm_pthread_fail()
    assert raised, f'Expected RuntimeError for nw={{nw}}, fail_after_k={{fail_after_k}}'
    assert lib.waymax_test_get_pthread_fail_count() == 1
    gc.collect()
    # Churn heap to catch any UAF if any already-started thread was leaked without joining.
    churn = [bytearray(4096) for _ in range(64)]
    for b in churn:
      b[:] = b'\\x5a' * 4096
    del churn
    gc.collect()
    time.sleep(0.01)
    cur_tasks = len(os.listdir('/proc/self/task'))
    assert cur_tasks <= base_tasks, (
        f'Leaked thread after partial pthread_create failure (nw={{nw}}, k={{fail_after_k}}): '
        f'{{cur_tasks}} > {{base_tasks}}'
    )
"""
      sub_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
      prev_preload = sub_env.get('LD_PRELOAD', '').strip()
      sub_env['LD_PRELOAD'] = f'{so_out}:{prev_preload}' if prev_preload else str(so_out)
      proc = subprocess.run(
          [sys.executable, '-c', code],
          env=sub_env,
          capture_output=True,
          text=True,
          timeout=20,
          check=False,
      )
      assert proc.returncode == 0, f'stderr={proc.stderr}\nstdout={proc.stdout}'
    else:
      code = f"""
import gc, os
from waymax.dataloader import _womd_scenario_c as c
base_tasks = len(os.listdir('/proc/self/task')) if os.path.isdir('/proc/self/task') else 0
for nw in (1, 2, 4, 8):
  r = c.ScenarioReader([{fp!r}], 4, 16, 2, 0, 0, nw, -1)
  r.close()
  del r
gc.collect()
if os.path.isdir('/proc/self/task'):
  assert len(os.listdir('/proc/self/task')) <= base_tasks
"""
      proc = subprocess.run(
          [sys.executable, '-c', code],
          env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'),
          capture_output=True,
          text=True,
          timeout=15,
          check=False,
      )
      assert proc.returncode == 0, f'stderr={proc.stderr}'
    _BUG85_SUBPROC_DONE.append(True)


@forall(
    num_workers=sampled_from((1, 2)),
    prefetch_size=sampled_from((1, 2)),
    raise_in_unpack=booleans(),
    trials=8,
)
def test_bug86_iter_compact_gpu_batches_early_close_and_exc_no_deadlock(
    tmp_path: Path, num_workers, prefetch_size, raise_in_unpack
):
  """[WAYMAXFX-BUG-86] _iter_compact_gpu_batches joins both worker threads cleanly on early close or error."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')
  td = tmp_path / f'b86_{num_workers}_{prefetch_size}_{int(raise_in_unpack)}_{time.time_ns()}'
  td.mkdir(parents=True, exist_ok=True)
  fp = str(td / 'many.tfrecord')
  tfrecord.write_tfrecord(fp, [_make_scenario_proto(i) for i in range(10)])

  calls = [0]

  def _fake_unpack(df, di, du):
    calls[0] += 1
    if raise_in_unpack and calls[0] == 2:
      raise RuntimeError('simulated unpack error')
    return (df.shape, di.shape, du.shape)

  before_threads = set(threading.enumerate())
  t0 = time.monotonic()
  with (
      mock.patch.object(womd_scenario, '_make_gpu_unpack_fn', return_value=_fake_unpack),
      mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=False),
  ):
    gen = womd_scenario._iter_compact_gpu_batches(
        [fp],
        batch_shape=(2,),
        flat_b=2,
        max_obj=4,
        max_rg=32,
        max_tl=2,
        include_sdc_paths=False,
        num_paths=0,
        pts_per_path=0,
        pad_last_batch=True,
        drop_remainder=False,
        return_scenario_ids=True,
        max_scenarios=None,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
        device=jax.devices()[0],
    )
    _ = next(gen)
    if raise_in_unpack:
      with pytest.raises(RuntimeError, match='simulated unpack error'):
        next(gen)
    gen.close()
  assert time.monotonic() - t0 < 3.0
  after_threads = set(threading.enumerate()) - before_threads
  assert not any(t.is_alive() for t in after_threads)


@forall(
    seed=integers(0, 100_000),
    trials=2,
)
def test_bug91_iter_compact_gpu_batches_survives_cleared_queue_global(tmp_path: Path, seed):
  """[WAYMAXFX-BUG-91] _iter_compact_gpu_batches closure-local queue.Empty/Full survive module shutdown."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')

  for n_recs in (6, 8):
    td = tmp_path / f'b91_{n_recs}_{seed}_{time.time_ns()}'
    td.mkdir(parents=True, exist_ok=True)
    fp = str(td / 'qshut.tfrecord')
    tfrecord.write_tfrecord(fp, [_make_scenario_proto(seed + i) for i in range(n_recs)])

    for prefetch_size in (1, 2):
      for drain_all in (False, True):
        thread_excs: list[tuple[Any, Any, Any]] = []
        orig_excepthook = threading.excepthook
        orig_q_mod = womd_scenario.queue
        before_threads = set(threading.enumerate())

        def _capture_hook(args, _out=thread_excs):
          _out.append((args.exc_type, args.exc_value, args.thread))

        threading.excepthook = _capture_hook
        try:
          with (
              mock.patch.object(
                  womd_scenario, '_make_gpu_unpack_fn', return_value=lambda df, di, du: df.shape
              ),
              mock.patch.object(_pinned_host, 'is_cuda_gpu_active', return_value=False),
          ):
            gen = womd_scenario._iter_compact_gpu_batches(
                [fp],
                batch_shape=(2,),
                flat_b=2,
                max_obj=4,
                max_rg=32,
                max_tl=2,
                include_sdc_paths=False,
                num_paths=0,
                pts_per_path=0,
                pad_last_batch=True,
                drop_remainder=False,
                return_scenario_ids=False,
                max_scenarios=None,
                num_workers=1,
                prefetch_size=prefetch_size,
                device=jax.devices()[0],
            )
            try:
              first = next(gen)
              assert first[1] == 2
              assert isinstance(first[0], tuple) and first[0][0] > 0

              # Simulate Python interpreter shutdown clearing module global `queue`!
              womd_scenario.queue = None  # type: ignore[assignment]
              time.sleep(0.08)  # Exercise 50ms timeout polling in both daemon threads.

              # Subsequent consumption while queue global is None MUST still work cleanly.
              second = next(gen)
              assert second[1] == 2

              if drain_all:
                rest = list(gen)
                assert 2 + len(rest) == n_recs // 2
                assert all(vc == 2 for _, vc, _ in rest)
              else:
                gen.close()
            finally:
              gen.close()
        finally:
          womd_scenario.queue = orig_q_mod
          threading.excepthook = orig_excepthook

        assert thread_excs == [], f'Unhandled daemon thread exceptions: {thread_excs}'
        new_threads = set(threading.enumerate()) - before_threads
        assert not any(t.is_alive() for t in new_threads), f'Unjoined worker threads: {new_threads}'


@forall(
    is_gpu=booleans(),
    cores=sampled_from((1, 4, 8, 16, 32, 72)),
    avail_ram_gib=sampled_from((1.0, 2.0, 4.0, 16.0, 128.0)),
    req_workers=sampled_from((None, 'auto', 0, -1, 3, 100)),
    trials=30,
)
def test_bug102_resolve_scenario_workers_ram_cap_and_core_headroom_cpu_and_gpu(
    is_gpu, cores, avail_ram_gib, req_workers
):
  """[WAYMAXFX-BUG-102] _resolve_scenario_workers applies RAM cap & core headroom on BOTH CPU and GPU."""
  hw = hardware.HardwareProfile(
      logical_cpus=cores * 2,
      physical_cores=cores,
      cgroup_cpu_limit=None,
      effective_cores=float(cores),
      total_ram_bytes=int(avail_ram_gib * hardware.GIB),
      available_ram_bytes=int(avail_ram_gib * hardware.GIB),
      cgroup_memory_limit_bytes=None,
      gpus=(),
      jax_gpu_available=is_gpu,
      c_accelerator_available=True,
      cpu_eval_accelerator_available=True,
  )
  with mock.patch.object(womd_scenario, 'HAS_C_SCENARIO_DECODER', True):
    got = womd_scenario._resolve_scenario_workers(req_workers, hw, is_gpu=is_gpu)

  if req_workers in (None, 'auto', 0, -1):
    ram_cap = max(2, int(avail_ram_gib // 2))
    core_cap = max(1, int(cores * (0.75 if is_gpu else 0.65))) if cores >= 16 else cores
    expected = max(1, min(32, core_cap, ram_cap))
    assert got == expected
  else:
    assert got == max(1, min(64, int(req_workers)))


@forall(
    sizes_kib=lists(integers(4, 24), min_size=5, max_size=10),
    seed=integers(0, 100_000),
    trials=10,
)
def test_bug107_aligned_slab_pool_alignment_lru_limits_and_threads(sizes_kib, seed):
  """[WAYMAXFX-BUG-107] alloc_aligned_slab enforces 64B alignment, nbytes>0, LRU byte/slot caps, non-aliasing, and thread safety."""
  if not womd_scenario.HAS_C_SCENARIO_DECODER:
    pytest.skip('_womd_scenario_c not available')
  cmod = womd_scenario._womd_scenario_c
  kib = 1024
  rng = np.random.default_rng(seed)

  for bad_nbytes in (0, -1, -4096):
    with pytest.raises(ValueError):
      cmod.alloc_aligned_slab(bad_nbytes)

  libc = ctypes.CDLL(None) if _IS_LINUX else None
  if libc is not None and hasattr(libc, 'posix_memalign') and hasattr(libc, 'free'):
    libc.posix_memalign.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    libc.posix_memalign.restype = ctypes.c_int
    libc.free.argtypes = [ctypes.c_void_p]

  def _claim_freed(sizes: Sequence[int]) -> list[ctypes.c_void_p]:
    ptrs: list[ctypes.c_void_p] = []
    if libc is None or not hasattr(libc, 'posix_memalign'):
      return ptrs
    for nb in sizes:
      for _ in range(8):
        p = ctypes.c_void_p()
        if libc.posix_memalign(ctypes.byref(p), 64, nb) == 0 and p.value:
          ctypes.memset(p, 0, nb)
          ptrs.append(p)
    return ptrs

  def _free_claimed(ptrs: list[ctypes.c_void_p]) -> None:
    if libc is not None:
      for p in ptrs:
        libc.free(p)

  try:
    cmod.clear_aligned_slab_pool()

    # 1. Alignment, exact length, cache hit reuse, and concurrent non-aliasing.
    cmod.set_aligned_slab_pool_limit(256 * kib)
    held: list[tuple[Any, np.ndarray, int, int, int]] = []
    for idx, sz in enumerate(sizes_kib):
      s = cmod.alloc_aligned_slab(sz * kib)
      arr = np.frombuffer(s, dtype=np.uint8)
      assert arr.nbytes == sz * kib
      assert (arr.ctypes.data % 64) == 0
      tag = (idx + 17 + (seed & 0x3F)) & 0xFF
      arr[:] = tag
      held.append((s, arr, arr.ctypes.data, arr.ctypes.data + arr.nbytes, tag))
    # Verify ZERO address-range overlap (non-aliasing) across all concurrently held slabs!
    intervals = sorted((lo, hi, tag, arr) for _, arr, lo, hi, tag in held)
    for (_, prev_hi, _, _), (cur_lo, _, _, _) in itertools.pairwise(intervals):
      assert prev_hi <= cur_lo, f'Concurrently held slabs aliased: prev_hi={prev_hi} > cur_lo={cur_lo}'
    for _, _, tag, arr in intervals:
      assert int(arr[0]) == tag and int(arr[-1]) == tag
    held.clear()
    gc.collect()

    # 2. Strict LRU byte-cap eviction (32 KiB limit):
    #    Release A (20 KiB), then B (8 KiB) -> both fit (28 <= 32).
    #    Release C (16 KiB) -> 28 + 16 = 44 > 32 -> evicts LRU A (20 KiB), keeps B (8 KiB) & C (16 KiB)!
    cmod.clear_aligned_slab_pool()
    cmod.set_aligned_slab_pool_limit(32 * kib)
    nonce_a = rng.integers(1, 255, size=64, dtype=np.uint8)
    nonce_b = rng.integers(1, 255, size=64, dtype=np.uint8)
    nonce_c = rng.integers(1, 255, size=64, dtype=np.uint8)

    sa = cmod.alloc_aligned_slab(20 * kib)
    va = np.frombuffer(sa, dtype=np.uint8)
    va[:64] = nonce_a
    addr_a = va.ctypes.data
    del va, sa

    sb = cmod.alloc_aligned_slab(8 * kib)
    vb = np.frombuffer(sb, dtype=np.uint8)
    vb[:64] = nonce_b
    addr_b = vb.ctypes.data
    del vb, sb

    # Oversized (> 32 KiB) bypasses cache without evicting A or B!
    s_over = cmod.alloc_aligned_slab(64 * kib)
    v_over = np.frombuffer(s_over, dtype=np.uint8)
    assert v_over.nbytes == 64 * kib and (v_over.ctypes.data % 64) == 0
    nonce_over = rng.integers(1, 255, size=64, dtype=np.uint8)
    v_over[:64] = nonce_over
    addr_over = v_over.ctypes.data
    del v_over, s_over

    # Verify B is STILL cached after oversized alloc/release (exact addr & nonce),
    # then release B again so B becomes MRU and A stays LRU.
    sb_chk = cmod.alloc_aligned_slab(8 * kib)
    vb_chk = np.frombuffer(sb_chk, dtype=np.uint8)
    assert vb_chk.ctypes.data == addr_b and np.array_equal(vb_chk[:64], nonce_b)
    del vb_chk, sb_chk

    # Release C (16 KiB): forces LRU eviction of A (20 KiB), retaining B (8 KiB) and C (16 KiB).
    sc = cmod.alloc_aligned_slab(16 * kib)
    vc = np.frombuffer(sc, dtype=np.uint8)
    vc[:64] = nonce_c
    addr_c = vc.ctypes.data
    del vc, sc

    # Claim freed posix_memalign chunks directly from libc (cannot touch slabs owned by pool!).
    claimed_bc = _claim_freed((20 * kib, 64 * kib))
    try:
      sb2 = cmod.alloc_aligned_slab(8 * kib)
      sc2 = cmod.alloc_aligned_slab(16 * kib)
      vb2 = np.frombuffer(sb2, dtype=np.uint8)
      vc2 = np.frombuffer(sc2, dtype=np.uint8)
      assert vb2.ctypes.data == addr_b and np.array_equal(vb2[:64], nonce_b)
      assert vc2.ctypes.data == addr_c and np.array_equal(vc2[:64], nonce_c)
      # A (20 KiB) was evicted & oversized 64 KiB bypassed cache -> neither can hit intact!
      sa2 = cmod.alloc_aligned_slab(20 * kib)
      va2 = np.frombuffer(sa2, dtype=np.uint8)
      assert not (va2.ctypes.data == addr_a and np.array_equal(va2[:64], nonce_a))
      so2 = cmod.alloc_aligned_slab(64 * kib)
      vo2 = np.frombuffer(so2, dtype=np.uint8)
      assert not (vo2.ctypes.data == addr_over and np.array_equal(vo2[:64], nonce_over))
      del vb2, vc2, va2, vo2, sb2, sc2, sa2, so2
    finally:
      _free_claimed(claimed_bc)

    # 3. Strict 16-slot cap (ALIGNED_POOL_MAX_SLOTS=16):
    #    Release 20 distinct sizes (k+1)*4096 -> MRU 16 (k=4..19) stay cached; LRU 4 (k=0..3) evicted!
    cmod.clear_aligned_slab_pool()
    cmod.set_aligned_slab_pool_limit(16 * 1024 * kib)
    saved_slots: list[tuple[int, int, np.ndarray]] = []
    for k in range(20):
      nb = (k + 1) * 4096
      s = cmod.alloc_aligned_slab(nb)
      v = np.frombuffer(s, dtype=np.uint8)
      nonce = rng.integers(1, 255, size=64, dtype=np.uint8)
      v[:64] = nonce
      saved_slots.append((nb, v.ctypes.data, nonce))
      del v, s
    claimed_lru = _claim_freed([nb for nb, _, _ in saved_slots[:4]])
    try:
      # Re-acquire all 16 MRU entries (k=4..19) simultaneously -> 16/16 cache hits untouched!
      mru_held = []
      for nb, exp_addr, exp_nonce in saved_slots[4:]:
        s = cmod.alloc_aligned_slab(nb)
        v = np.frombuffer(s, dtype=np.uint8)
        assert v.ctypes.data == exp_addr and np.array_equal(v[:64], exp_nonce)
        mru_held.append((s, v))
      # Re-acquire LRU entries (k=0..3) -> all 4 were evicted back to libc!
      for nb, old_addr, old_nonce in saved_slots[:4]:
        s = cmod.alloc_aligned_slab(nb)
        v = np.frombuffer(s, dtype=np.uint8)
        assert not (v.ctypes.data == old_addr and np.array_equal(v[:64], old_nonce))
        del v, s
      mru_held.clear()
    finally:
      _free_claimed(claimed_lru)

    # 4. Limit = 0 evicts everything and disables caching cleanly!
    cmod.set_aligned_slab_pool_limit(0)
    s0 = cmod.alloc_aligned_slab(4096)
    v0 = np.frombuffer(s0, dtype=np.uint8)
    nonce0 = rng.integers(1, 255, size=64, dtype=np.uint8)
    v0[:64] = nonce0
    addr0 = v0.ctypes.data
    del v0, s0
    claimed_0 = _claim_freed((4096,))
    try:
      s0_again = cmod.alloc_aligned_slab(4096)
      v0_again = np.frombuffer(s0_again, dtype=np.uint8)
      assert (v0_again.ctypes.data % 64) == 0
      assert not (v0_again.ctypes.data == addr0 and np.array_equal(v0_again[:64], nonce0))
      del v0_again, s0_again
    finally:
      _free_claimed(claimed_0)

    # 5. Concurrent multi-threaded alloc/hold/non-aliasing/write/verify/release.
    cmod.set_aligned_slab_pool_limit(512 * kib)
    errs: list[BaseException] = []

    def _worker(tid: int) -> None:
      try:
        for i in range(12):
          nb = ((tid + i) % 4 + 1) * 4096
          sl = cmod.alloc_aligned_slab(nb)
          v = np.frombuffer(sl, dtype=np.uint8)
          assert (v.ctypes.data % 64) == 0
          tag = (tid * 31 + i + 1) & 0xFF
          v[:] = tag
          assert int(v[0]) == tag and int(v[-1]) == tag
          del v, sl
      except BaseException as exc:  # noqa: BLE001
        errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=5.0)
    assert errs == []
  finally:
    cmod.clear_aligned_slab_pool()
    cmod.set_aligned_slab_pool_limit(64 * 1024 * 1024)


# ---------------------------------------------------------------------------
# Section 8: Hardware Probing, Config Validation, Build System, & Tracking
# (BUG-41, BUG-42, BUG-43, BUG-50, BUG-52, BUG-74, BUG-96, BUG-104)
# ---------------------------------------------------------------------------


def _make_hw_profile(
    *,
    physical_cores: int = 8,
    logical_cpus: int = 16,
    available_ram_gib: float = 64.0,
    total_ram_gib: float | None = None,
    cgroup_mem_gib: float | None = None,
    gpus: tuple[hardware.GpuDeviceInfo, ...] = (),
    jax_gpu_available: bool | None = None,
    c_accel: bool = True,
    cpu_eval_accel: bool = True,
    xla_mem_fraction: float | None = None,
    xla_preallocate: bool = True,
) -> hardware.HardwareProfile:
  tot_gib = available_ram_gib if total_ram_gib is None else total_ram_gib
  return hardware.HardwareProfile(
      logical_cpus=logical_cpus,
      physical_cores=physical_cores,
      cgroup_cpu_limit=None,
      effective_cores=float(physical_cores),
      total_ram_bytes=int(tot_gib * hardware.GIB),
      available_ram_bytes=int(available_ram_gib * hardware.GIB),
      cgroup_memory_limit_bytes=(
          None if cgroup_mem_gib is None else int(cgroup_mem_gib * hardware.GIB)
      ),
      gpus=gpus,
      jax_gpu_available=bool(gpus) if jax_gpu_available is None else jax_gpu_available,
      c_accelerator_available=c_accel,
      cpu_eval_accelerator_available=cpu_eval_accel,
      xla_mem_fraction=xla_mem_fraction,
      xla_preallocate=xla_preallocate,
  )


@forall(
    quota_cores=integers(1, 16),
    mem_gib=sampled_from((1, 4, 8)),
    missing_proc_cg=booleans(),
    trials=12,
)
def test_bug41_unreadable_cgroup_ancestor_never_crashes_hardware_probe(
    tmp_path: Path, quota_cores, mem_gib, missing_proc_cg
):
  """[WAYMAXFX-BUG-41] Unreadable 0o000 / PermissionError cgroup ancestors never crash _detect_cgroup_limits."""
  td = tmp_path / f'b41_{quota_cores}_{mem_gib}_{int(missing_proc_cg)}_{time.time_ns()}'
  root = td / 'cgroup_v2'
  restricted = root / 'restricted.slice'
  leaf = restricted / 'leaf.scope'
  leaf.mkdir(parents=True)
  (root / 'cpu.max').write_text(f'{quota_cores * 100000} 100000\n', encoding='utf-8')
  (root / 'memory.max').write_text(f'{mem_gib * hardware.GIB}\n', encoding='utf-8')
  proc_cg = td / 'proc_cgroup'
  if not missing_proc_cg:
    proc_cg.write_text('0::/restricted.slice/leaf.scope\n', encoding='utf-8')

  restricted.chmod(0o000)
  try:
    dirs = hardware._ancestor_dirs(root, '/restricted.slice/leaf.scope')
    assert root in dirs
    cpu_lim, mem_lim, _ = hardware._detect_cgroup_limits(
        proc_cgroup_path=proc_cg,
        cgroup_root=root,
        host_total_ram_bytes=128 * hardware.GIB,
    )
    if not missing_proc_cg:
      assert cpu_lim is not None and abs(cpu_lim - float(quota_cores)) < 1e-6
      assert mem_lim == mem_gib * hardware.GIB
  finally:
    restricted.chmod(0o700)

  # Even under root (where chmod 000 stays traversable), explicit PermissionError on Path.is_dir is caught.
  with mock.patch.object(Path, 'is_dir', side_effect=PermissionError('denied')):
    assert hardware._ancestor_dirs(Path('/sys/fs/cgroup'), '/a/b/c') == []
    assert hardware._detect_cgroup_limits(proc_cgroup_path=proc_cg, cgroup_root=root) == (
        None,
        None,
        None,
    )


@forall(
    bad_tot=sampled_from(('nan', '-nan', 'inf', '-inf', '0', '-24576', 'N/A')),
    bad_free=sampled_from(('nan', '-nan', 'inf', '-inf', '-10', 'N/A')),
    good_tot=integers(1024, 81920),
    good_free=integers(0, 81920),
    trials=30,
)
def test_bug42_nvidia_smi_non_finite_or_invalid_vram_skipped_cleanly(
    bad_tot, bad_free, good_tot, good_free
):
  """[WAYMAXFX-BUG-42] _parse_nvidia_smi_output skips nan/inf/non-positive VRAM without raising."""
  stdout = (
      f'0, GPU-bad0, RTX 4090, {bad_tot}, 1000\n'
      f'1, GPU-bad1, RTX 4090, 24576, {bad_free}\n'
      f'2, GPU-good, A100, {good_tot}, {good_free}\n'
  )
  gpus = hardware._parse_nvidia_smi_output(stdout)
  assert len(gpus) == 1
  assert gpus[0].index == 2
  assert gpus[0].total_vram_bytes == good_tot * hardware.MIB
  assert gpus[0].free_vram_bytes == min(good_free, good_tot) * hardware.MIB


@forall(
    explicit_bs=integers(2, 32),
    trials=15,
)
def test_bug43_batch_dims_and_batch_size_validation_consistency(explicit_bs):
  """[WAYMAXFX-BUG-43] DatasetConfig, resolve_batch_dims, & recommend_runtime_config reject bad batch_dims & () conflicts."""
  gpu0 = hardware.GpuDeviceInfo(0, 'RTX 4090', 24 * hardware.GIB, 22 * hardware.GIB, 'GPU-0')
  hw = _make_hw_profile(gpus=(gpu0,))

  for bad_dims in (None, (None,), (2, None), b'auto', bytearray(b'ab'), 123):
    with pytest.raises(ValueError):
      config.DatasetConfig(path='x', batch_dims=bad_dims)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
      hardware.resolve_batch_dims(bad_dims, hardware=hw)  # type: ignore[arg-type]
    if bad_dims is not None:
      with pytest.raises(ValueError):
        hardware.recommend_runtime_config(hardware=hw, batch_dims=bad_dims)  # type: ignore[arg-type]

  # batch_dims=() paired with explicit batch_size != 1 MUST raise ValueError, while batch_size=1 succeeds.
  with pytest.raises(ValueError):
    hardware.recommend_runtime_config(hardware=hw, batch_dims=(), batch_size=explicit_bs)
  rec_ok = hardware.recommend_runtime_config(hardware=hw, batch_dims=(), batch_size=1)
  assert rec_ok.batch_dims == ()
  assert rec_ok.batch_size == 1


@forall(
    prealloc_env=sampled_from((None, 'true', '1', 'false', '0', 'no', 'off')),
    mem_frac_env=sampled_from((None, '0.35', '0.50', '0.90')),
    total_gib=sampled_from((16, 24, 80)),
    free_ratio=floats(0.2, 0.99, width=32),
    trials=30,
)
def test_bug50_xla_preallocate_vram_cap_and_detect_hardware_cache_key(
    prealloc_env, mem_frac_env, total_gib, free_ratio
):
  """[WAYMAXFX-BUG-50] effective_gpu_free_vram_bytes & detect_hardware cache honor XLA_PYTHON_CLIENT_PREALLOCATE."""
  tot_b = total_gib * hardware.GIB
  free_b = int(tot_b * free_ratio)
  gpu0 = hardware.GpuDeviceInfo(0, 'GPU', tot_b, free_b, 'GPU-0')

  prealloc_bool = (
      True
      if prealloc_env is None
      else prealloc_env.strip().lower() not in ('false', '0', 'no', 'off')
  )
  mem_frac = None if mem_frac_env is None else float(mem_frac_env)
  got_free = hardware.effective_gpu_free_vram_bytes((gpu0,), mem_frac, prealloc_bool)

  if mem_frac is not None:
    expected = min(free_b, int(tot_b * mem_frac))
  elif prealloc_bool:
    expected = min(free_b, int(tot_b * 0.75))
  else:
    expected = free_b
  assert got_free == expected

  # Cache key separation on XLA_PYTHON_CLIENT_PREALLOCATE with detect_hardware(use_cache=True).
  base_env = {'CUDA_VISIBLE_DEVICES': '', 'JAX_PLATFORMS': 'cpu'}
  env_on = {**base_env, 'XLA_PYTHON_CLIENT_PREALLOCATE': 'true'}
  env_off = {**base_env, 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'}
  hardware.clear_hardware_cache()
  try:
    p_on = hardware.detect_hardware(env=env_on, use_cache=True)
    p_off = hardware.detect_hardware(env=env_off, use_cache=True)
    assert p_on.xla_preallocate is True
    assert p_off.xla_preallocate is False
  finally:
    hardware.clear_hardware_cache()


_BUG52_SUBPROC_DONE: list[bool] = []


@forall(
    seed=integers(0, 100_000),
    trials=4,
)
def test_bug52_hardware_probe_zero_jax_dataloader_import_and_has_c_accel(seed):
  """[WAYMAXFX-BUG-52] Hardware probe never imports jax/dataloader; _has_c_accelerator handles sys.modules/OSError."""
  del seed
  for mod_state in ('pw_true', 'pw_false', 'c_none', 'disk_true', 'disk_false', 'disk_oserr'):
    if mod_state == 'pw_true':
      with mock.patch.dict(sys.modules, {'waymax.dataloader.proto_wire': types.SimpleNamespace(HAS_C_ACCELERATOR=True)}):
        assert hardware._has_c_accelerator() is True
    elif mod_state == 'pw_false':
      with mock.patch.dict(sys.modules, {'waymax.dataloader.proto_wire': types.SimpleNamespace(HAS_C_ACCELERATOR=False)}):
        assert hardware._has_c_accelerator() is False
    elif mod_state == 'c_none':
      with mock.patch.dict(
          sys.modules,
          {'waymax.dataloader.proto_wire': None, 'waymax.dataloader._proto_wire_c': None},
      ):
        sys.modules.pop('waymax.dataloader.proto_wire', None)
        assert hardware._has_c_accelerator() is False
    else:
      with mock.patch.dict(sys.modules, {}):
        sys.modules.pop('waymax.dataloader.proto_wire', None)
        sys.modules.pop('waymax.dataloader._proto_wire_c', None)
        if mod_state == 'disk_true':
          with mock.patch.object(Path, 'is_file', return_value=True):
            assert hardware._has_c_accelerator() is True
        elif mod_state == 'disk_false':
          with mock.patch.object(Path, 'is_file', return_value=False):
            assert hardware._has_c_accelerator() is False
        else:
          with mock.patch.object(Path, 'is_file', side_effect=OSError('io err')):
            assert hardware._has_c_accelerator() is False

  if not _BUG52_SUBPROC_DONE:
    code = (
        'import sys, waymax.hardware as hw\n'
        'p = hw.detect_hardware()\n'
        'rec = hw.recommend_runtime_config(hardware=p)\n'
        'assert "jax" not in sys.modules\n'
        'assert "waymax.dataloader" not in sys.modules\n'
        'assert rec.batch_size >= 1\n'
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f'stderr={proc.stderr}'
    _BUG52_SUBPROC_DONE.append(True)


def _load_setup_module_noop():
  """Loads repo setup.py without requiring setuptools installed or executing setup()."""
  setup_path = _REPO_ROOT / 'setup.py'
  spec = importlib.util.spec_from_file_location('_waymax_setup_probe', str(setup_path))
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  fake_st = types.ModuleType('setuptools')
  fake_st.Extension = lambda *a, **kw: (a, kw)  # type: ignore[attr-defined]
  fake_st.setup = lambda *a, **kw: None  # type: ignore[attr-defined]
  fake_cmd = types.ModuleType('setuptools.command')
  fake_be = types.ModuleType('setuptools.command.build_ext')

  class _FakeBuildExt:
    def run(self) -> None:
      pass

  fake_be.build_ext = _FakeBuildExt  # type: ignore[attr-defined]
  with mock.patch.dict(
      sys.modules,
      {
          'setuptools': fake_st,
          'setuptools.command': fake_cmd,
          'setuptools.command.build_ext': fake_be,
      },
  ):
    spec.loader.exec_module(mod)
  return mod


_SETUP_MOD_CACHE: list[Any] = []


@forall(
    seed=integers(0, 100_000),
    trials=3,
)
def test_bug74_setup_py_cuda_gencode_ffi_discovery_and_package_data(tmp_path: Path, seed):
  """[WAYMAXFX-BUG-74] setup.py discovers jaxlib FFI include (with/without jax), builds multi-arch gencodes, skips cleanly, and packages _cuda_kernels.cu."""
  if not _SETUP_MOD_CACHE:
    _SETUP_MOD_CACHE.append(_load_setup_module_noop())
  smod = _SETUP_MOD_CACHE[0]

  # 1. Structured TOML check: [tool.setuptools.package-data].waymax includes _cuda_kernels.cu.
  pyproj_data = tomllib.loads((_REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
  pkg_data = pyproj_data['tool']['setuptools']['package-data']['waymax']
  assert '_cuda_kernels.cu' in pkg_data

  # 2. _find_jax_ffi_include_dir handles env override, missing jaxlib venv fallback, and missing ffi.h cleanly.
  td = tmp_path / f'b74_{seed}_{time.time_ns()}'
  fake_inc = td / 'inc'
  (fake_inc / 'xla' / 'ffi' / 'api').mkdir(parents=True)
  (fake_inc / 'xla' / 'ffi' / 'api' / 'ffi.h').write_text('// ffi\n', encoding='utf-8')
  with mock.patch.dict(os.environ, {'WAYMAX_JAX_FFI_INCLUDE_DIR': str(fake_inc)}):
    assert smod._find_jax_ffi_include_dir() == str(fake_inc)

  # 2a. When jax is absent in sys.modules, discovers VIRTUAL_ENV/lib/python*/site-packages/jaxlib/include.
  empty_root = td / 'empty_root'
  empty_root.mkdir(parents=True)
  fake_venv = td / 'fake_venv'
  venv_inc = fake_venv / 'lib' / 'python3.13' / 'site-packages' / 'jaxlib' / 'include'
  (venv_inc / 'xla' / 'ffi' / 'api').mkdir(parents=True)
  (venv_inc / 'xla' / 'ffi' / 'api' / 'ffi.h').write_text('// venv ffi\n', encoding='utf-8')
  no_jax_mods = {'jax': None, 'jax.ffi': None}
  with (
      mock.patch.dict(sys.modules, no_jax_mods),
      mock.patch.object(smod, '_REPO_ROOT', str(empty_root)),
      mock.patch.object(smod.sys, 'prefix', str(empty_root)),
      mock.patch.dict(
          os.environ,
          {
              'WAYMAX_JAX_FFI_INCLUDE_DIR': '',
              'VIRTUAL_ENV': str(fake_venv),
              'CONDA_PREFIX': '',
              'PATH': str(empty_root / 'bin'),
          },
      ),
  ):
    assert smod._find_jax_ffi_include_dir() == str(venv_inc)

  # 2b. When jax is absent AND no root contains xla/ffi/api/ffi.h, returns None without raising.
  with (
      mock.patch.dict(sys.modules, no_jax_mods),
      mock.patch.object(smod, '_REPO_ROOT', str(empty_root)),
      mock.patch.object(smod.sys, 'prefix', str(empty_root)),
      mock.patch.dict(
          os.environ,
          {
              'WAYMAX_JAX_FFI_INCLUDE_DIR': str(empty_root),
              'VIRTUAL_ENV': str(empty_root),
              'CONDA_PREFIX': '',
              'PATH': str(empty_root / 'bin'),
          },
      ),
  ):
    assert smod._find_jax_ffi_include_dir() is None

  # 3. _WaymaxBuildExt._build_cuda_ffi gencode generation & skip guards (nvcc, ffi.h, skip env, non-Linux).
  builder = types.SimpleNamespace(build_lib=str(td / 'build_lib'), force=True, inplace=False)
  archs_cases = ('80,86,89,90+PTX', '80+PTX', '89,90', '75,80,90+PTX')
  for archs_spec in archs_cases:
    for skip_cuda, has_nvcc, has_ffi, fake_plat in (
        ('', True, True, 'linux'),
        ('0', True, True, 'linux'),
        ('1', True, True, 'linux'),
        ('true', True, True, 'linux'),
        ('', False, True, 'linux'),
        ('', True, False, 'linux'),
        ('', True, True, 'darwin'),
    ):
      captured_cmds: list[list[str]] = []
      env_patch = {
          'WAYMAX_SKIP_CUDA_BUILD': skip_cuda,
          'WAYMAX_CUDA_ARCHS': archs_spec,
          'WAYMAX_FORCE_CUDA_BUILD': '1',
      }
      with (
          mock.patch.dict(os.environ, env_patch),
          mock.patch.object(smod.sys, 'platform', fake_plat),
          mock.patch.object(smod, '_find_nvcc', return_value='/usr/bin/nvcc' if has_nvcc else None),
          mock.patch.object(smod, '_find_jax_ffi_include_dir', return_value=str(fake_inc) if has_ffi else None),
          mock.patch.object(smod.subprocess, 'run', side_effect=lambda cmd, _c=captured_cmds, **_kw: _c.append(cmd)),
      ):
        smod._WaymaxBuildExt._build_cuda_ffi(builder)

      should_skip = (skip_cuda in ('1', 'true')) or (not has_nvcc) or (not has_ffi) or (fake_plat != 'linux')
      if should_skip:
        assert captured_cmds == [], f'Expected skip for {(skip_cuda, has_nvcc, has_ffi, fake_plat)}'
      else:
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert f'-I{fake_inc}' in cmd
        for tok in archs_spec.split(','):
          if tok.endswith('+PTX'):
            cc = tok[:-4]
            assert f'arch=compute_{cc},code=sm_{cc}' in cmd
            assert f'arch=compute_{cc},code=compute_{cc}' in cmd
          else:
            assert f'arch=compute_{tok},code=sm_{tok}' in cmd


_BUG96_SUBPROC_DONE: list[bool] = []


@forall(
    v_int=integers(-100, 100),
    v_float=floats(-100.0, 100.0, allow_nan=True, allow_infinity=True, width=32),
    v_bool=booleans(),
    trials=10,
)
def test_bug96_trackio_hardening_remote_ban_10submod_sync_restore_and_flatten(
    tmp_path: Path, v_int, v_float, v_bool
):
  """[WAYMAXFX-BUG-96] tracking enforces enabled=False zero-import, bans remotes, syncs/restores 10 submodules, & flattens finite scalars."""
  # 1. flatten_numeric_metrics drops non-finite floats/strings/None & maps bool -> int.
  nested = {
      'grp': {
          'i': v_int,
          'f': float(v_float),
          'b': v_bool,
          's': 'ignored_str',
          'none': None,
          'inf': float('inf'),
          'nan': float('nan'),
      }
  }
  flat = _tracking.flatten_numeric_metrics(nested)
  assert flat['grp/i'] == v_int
  assert flat['grp/b'] == int(v_bool) and type(flat['grp/b']) is int
  assert 'grp/s' not in flat and 'grp/none' not in flat and 'grp/inf' not in flat and 'grp/nan' not in flat
  if math.isfinite(v_float):
    assert flat['grp/f'] == float(v_float)
  else:
    assert 'grp/f' not in flat

  # 2. Fake 10-submodule trackio pre-imported with stale_dir -> sync -> restore in finally!
  td = tmp_path / f'b96_{time.time_ns()}'
  stale_dir = (td / 'stale').resolve()
  target_dir = (td / 'target').resolve()
  submods: dict[str, Any] = {}
  seen_init: list[dict[str, Any]] = []
  seen_dirs_on_init: dict[str, Path] = {}
  finish_called: list[bool] = []

  for mname in _tracking._TRACKIO_DIR_MODULES:
    m = types.ModuleType(mname)
    m.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]
    m.MEDIA_DIR = stale_dir / 'media'  # type: ignore[attr-defined]
    m.ARTIFACTS_DIR = stale_dir / 'artifacts'  # type: ignore[attr-defined]
    submods[mname] = m

  def _fake_init(**kw):
    seen_init.append(kw)
    for mn, mod in submods.items():
      seen_dirs_on_init[mn] = mod.TRACKIO_DIR

  submods['trackio'].init = _fake_init
  submods['trackio'].log = lambda payload, step=0: None
  submods['trackio'].finish = lambda: finish_called.append(True)

  clean_remote_env = {k: '' for k in _tracking._REMOTE_ENV_VARS}
  with (
      mock.patch.dict(sys.modules, submods),
      mock.patch.dict(os.environ, {**clean_remote_env, 'TRACKIO_DIR': str(stale_dir)}),
  ):
    # ALL remote kwargs rejected BEFORE trackio.init.
    for bad_kw_key in ('space_id', 'bucket_id', 'dataset_id', 'server_url', 'webhook_url'):
      with pytest.raises(ValueError, match='Remote Trackio'):
        _tracking.log_eval_summary_trackio(
            nested, enabled=True, trackio_dir=target_dir, **{bad_kw_key: 'remote/target'}
        )
    # ALL remote env vars rejected BEFORE trackio.init.
    for bad_env_key in _tracking._REMOTE_ENV_VARS:
      with (
          mock.patch.dict(os.environ, {bad_env_key: 'https://remote.invalid'}),
          pytest.raises(ValueError, match='Remote Trackio'),
      ):
        _tracking.log_eval_summary_trackio(nested, enabled=True, trackio_dir=target_dir)
    assert seen_init == []

    # Valid local-only call syncs ALL 10 submodules and restores them in finally.
    out = _tracking.log_eval_summary_trackio(nested, enabled=True, trackio_dir=target_dir)
    assert out == flat
    assert len(seen_init) == 1 and finish_called == [True]
    for mn in _tracking._TRACKIO_DIR_MODULES:
      assert seen_dirs_on_init[mn] == target_dir
      assert submods[mn].TRACKIO_DIR == stale_dir
    assert os.environ['TRACKIO_DIR'] == str(stale_dir)

  # 3. Missing trackio raises actionable ImportError when enabled=True; returns None when enabled=False.
  none_mods = {mn: None for mn in _tracking._TRACKIO_DIR_MODULES}
  with (
      mock.patch.dict(sys.modules, none_mods),
      mock.patch.dict(os.environ, {**clean_remote_env, 'TRACKIO_DIR': str(stale_dir)}),
  ):
    assert _tracking.log_eval_summary_trackio(nested, enabled=False) is None
    with pytest.raises(ImportError, match=r'waymaxFX\[trackio\]'):
      _tracking.log_eval_summary_trackio(nested, enabled=True, trackio_dir=target_dir)
    assert os.environ['TRACKIO_DIR'] == str(stale_dir)

  # 4. Subprocess zero-import gate when enabled=False.
  if not _BUG96_SUBPROC_DONE:
    code = (
        'import sys\n'
        'from waymax import tracking\n'
        'assert tracking.log_eval_summary_trackio({"x": 1.0}, enabled=False) is None\n'
        'for forbidden in ("trackio", "jax", "torch"):\n'
        '  assert forbidden not in sys.modules, f"{forbidden} imported"\n'
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f'stderr={proc.stderr}'
    _BUG96_SUBPROC_DONE.append(True)


@forall(
    disable_val=sampled_from(('', '0', '1', 'true', 'yes', 'on')),
    bad_max_cpu_bs=sampled_from((0, -1, -8, True, False)),
    good_max_cpu_bs=sampled_from((1, 8, 16, 64)),
    manual_bs=sampled_from((None, 12, 40)),
    trials=20,
)
def test_bug104_hardware_cpu_kernels_cache_key_and_max_cpu_batch_size_validation(
    disable_val, bad_max_cpu_bs, good_max_cpu_bs, manual_bs
):
  """[WAYMAXFX-BUG-104] detect_hardware cache separates on WAYMAX_DISABLE_CPU_KERNELS; max_cpu_batch_size validated."""
  base_env = {'CUDA_VISIBLE_DEVICES': '', 'JAX_PLATFORMS': 'cpu'}
  hardware.clear_hardware_cache()
  try:
    p_en = hardware.detect_hardware(env={**base_env, 'WAYMAX_DISABLE_CPU_KERNELS': '0'}, use_cache=True)
    p_var = hardware.detect_hardware(
        env={**base_env, 'WAYMAX_DISABLE_CPU_KERNELS': disable_val}, use_cache=True
    )
    if disable_val in ('1', 'true', 'yes', 'on'):
      assert p_var.cpu_eval_accelerator_available is False
    else:
      assert p_var.cpu_eval_accelerator_available == p_en.cpu_eval_accelerator_available
  finally:
    hardware.clear_hardware_cache()

  # Non-positive or bool max_cpu_batch_size MUST raise ValueError!
  hw_big = _make_hw_profile(physical_cores=64, logical_cpus=128, available_ram_gib=128.0)
  with pytest.raises(ValueError):
    hardware.recommend_runtime_config(hardware=hw_big, max_cpu_batch_size=bad_max_cpu_bs)  # type: ignore[arg-type]

  # Positive max_cpu_batch_size caps auto batch size, tight cgroup RAM caps scaling, manual override wins.
  rec_cap = hardware.recommend_runtime_config(hardware=hw_big, max_cpu_batch_size=good_max_cpu_bs)
  assert rec_cap.batch_size <= good_max_cpu_bs

  hw_tight = _make_hw_profile(
      physical_cores=64, logical_cpus=128, available_ram_gib=1.5, total_ram_gib=2.0, cgroup_mem_gib=2.0
  )
  rec_tight = hardware.recommend_runtime_config(hardware=hw_tight)
  assert rec_tight.batch_size <= 16

  if manual_bs is not None:
    rec_man = hardware.recommend_runtime_config(
        hardware=hw_tight, batch_size=manual_bs, max_cpu_batch_size=good_max_cpu_bs
    )
    assert rec_man.batch_size == manual_bs

  # Fresh subprocess verifying zero jax / _cpu_eval_c / _cpu_kernels imports during detect_hardware().
  if disable_val == '' and manual_bs is None:
    code = (
        'import sys, waymax.hardware as hw\n'
        'p = hw.detect_hardware()\n'
        'for mod in ("jax", "waymax._cpu_eval_c", "waymax._cpu_kernels"):\n'
        '  assert mod not in sys.modules, f"{mod} imported"\n'
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f'stderr={proc.stderr}'

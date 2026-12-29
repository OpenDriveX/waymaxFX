# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (https://github.com/waymo-research/waymax/blob/main/LICENSE).

"""Live CUDA GPU property-based regression tests for waymaxFX CUDA kernels.

Covers all 9 physical CUDA/XLA-FFI bugs from the mined catalog using the
zero-dependency ``tests._prop_testing`` framework (``@forall``, composable
strategies, automatic shrinking):

  - [WAYMAXFX-BUG-61]: Non-aliased scatter copy guard (ensure_copy), shared-mem
    N <= 256 guard, and NaN-wins argmin parity (canonicalize_sq_for_argmin).
  - [WAYMAXFX-BUG-67]: idm_lead_kernel k == num_pts endpoint spacing 0-ULP
    parity with jnp.linspace(0.0, lookahead_dist, num_pts + 1, endpoint=True).
  - [WAYMAXFX-BUG-68]: metrics_all7_sdc_algo_kernel strictly selects first True
    is_sdc (or zeros if none) on 0-SDC and multi-SDC masks.
  - [WAYMAXFX-BUG-70]: Negative, zero, and positive lookahead_dist corridor
    AABB filter in idm_lead_kernel never prunes valid lead targets.
  - [WAYMAXFX-BUG-72]: CUDA FP32 instruction semantics parity vs XLA GPU
    (non-FMA, sqrt.approx.f32, div.approx.f32, reciprocal dt) near thresholds.
  - [WAYMAXFX-BUG-87]: CUDA unpack_paths_kernel unpacks all paths when
    num_paths > 255 without silently truncating slots >= 256.
  - [WAYMAXFX-BUG-88]: Unconditional __syncthreads() in eval_expert_all7_kernel
    and eval_rollout_metrics_sdc_algo_kernel across empty (cnt == 0) road-edge
    1024-pt chunks.
  - [WAYMAXFX-BUG-89]: Race-free concurrent multi-corner offroad and multi-warp
    multi-object overlap hits at identical rollout timesteps.
  - [WAYMAXFX-BUG-95]: CUDA rg_topk_kernel adversarial key ordering (-NaN, +NaN,
    -0.0, +0.0, +inf, ref_xy=NaN/1e30) and >2048-way tie-cap without smem overflow.

Cleanly skipped on CPU-only CI (``CUDA_VISIBLE_DEVICES=""`` / ``JAX_PLATFORMS=cpu``).
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests._prop_testing import (
    booleans,
    floats,
    forall,
    integers,
    sampled_from,
)

from waymax import _cuda_kernels as _ck
from waymax import agents, config, datatypes, dynamics, env
from waymax.agents import waypoint_following_agent as _wfa
from waymax.dataloader import tfrecord, womd_scenario
from waymax.dynamics import abstract_dynamics as _abstract_dyn
from waymax.metrics import overlap as _overlap_metrics
from waymax.metrics import roadgraph as _rg_metrics

_rollout = importlib.import_module('waymax.env.rollout')

_HAS_CUDA_GPU = _ck.is_available()

pytestmark = pytest.mark.skipif(not _HAS_CUDA_GPU, reason='requires CUDA GPU')

_ALL7_METRICS = (
    'offroad',
    'overlap',
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
)

_ARGMAX5_METRICS = (
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
)

_POS_NAN_F32 = np.uint32(0x7FC00000).view(np.float32)
_NEG_NAN_F32 = np.uint32(0xFFC00000).view(np.float32)


@contextlib.contextmanager
def _cuda_kernels_disabled() -> Iterator[None]:
  """Temporarily disables waymaxFX CUDA FFI to run pure-JAX XLA GPU oracles."""
  prev = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS')
  os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
  try:
    yield
  finally:
    if prev is None:
      os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
    else:
      os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev


def _ulp_diff_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Signed-magnitude float32 ULP distance for finite arrays of identical shape."""
  a32 = np.asarray(a, dtype=np.float32)
  b32 = np.asarray(b, dtype=np.float32)
  ai = a32.view(np.int32).astype(np.int64)
  bi = b32.view(np.int32).astype(np.int64)
  ai = np.where(ai < 0, (1 << 31) - ai - 1, ai)
  bi = np.where(bi < 0, (1 << 31) - bi - 1, bi)
  return np.abs(ai - bi)


_HLO_VERIFIED: set[tuple[int, tuple[Any, ...], str]] = set()


def _shape_sig(args: tuple[Any, ...]) -> tuple[Any, ...]:
  return tuple(
      (a.shape, str(a.dtype)) if hasattr(a, 'shape') and hasattr(a, 'dtype') else type(a).__name__
      for a in jax.tree_util.tree_leaves(args)
  )


def _make_cuda_and_jax_jits(fn: Any) -> tuple[Any, Any]:
  """Creates two distinct jitted wrappers so JAX never shares cache between CUDA & pure-JAX."""
  def _cuda_wrap(*args: Any, **kwargs: Any) -> Any:
    return fn(*args, **kwargs)

  def _jax_wrap(*args: Any, **kwargs: Any) -> Any:
    with _cuda_kernels_disabled():
      return fn(*args, **kwargs)

  return jax.jit(_cuda_wrap), jax.jit(_jax_wrap)


def _assert_cuda_hlo_contains(fn: Any, args: tuple[Any, ...], target: str) -> None:
  """Verifies a jitted callable actually lowered to the expected CUDA FFI target."""
  key = (id(fn), _shape_sig(args), target)
  if key in _HLO_VERIFIED:
    return
  hlo = fn.lower(*args).as_text()
  assert target in hlo, f'Expected CUDA FFI target {target!r} in lowered HLO.'
  _HLO_VERIFIED.add(key)


def _assert_hlo_excludes_waymax_ffi(fn: Any, args: tuple[Any, ...]) -> None:
  """Verifies a guarded fallback did NOT emit waymax CUDA FFI."""
  key = (id(fn), _shape_sig(args), '!waymax_')
  if key in _HLO_VERIFIED:
    return
  hlo = fn.lower(*args).as_text()
  assert 'waymax_' not in hlo, 'Unexpected waymax CUDA FFI custom_call in HLO.'
  _HLO_VERIFIED.add(key)


def _assert_pure_jax_hlo(fn: Any, args: tuple[Any, ...]) -> None:
  """Lowers a pure-JAX oracle with CUDA kernels disabled and verifies no FFI."""
  key = (id(fn), _shape_sig(args), '!waymax_pure')
  if key in _HLO_VERIFIED:
    return
  with _cuda_kernels_disabled():
    hlo = fn.lower(*args).as_text()
  assert 'waymax_' not in hlo, 'Unexpected waymax CUDA FFI custom_call in pure-JAX HLO.'
  _HLO_VERIFIED.add(key)


def _make_traj(
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
    vx: np.ndarray | None = None,
    vy: np.ndarray | None = None,
    yaw: np.ndarray | None = None,
    length: np.ndarray | None = None,
    width: np.ndarray | None = None,
    height: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    ts: np.ndarray | None = None,
) -> datatypes.Trajectory:
  shape = x.shape
  T = shape[-1]
  z_a = np.zeros(shape, dtype=np.float32) if z is None else z.astype(np.float32)
  vx_a = np.zeros(shape, dtype=np.float32) if vx is None else vx.astype(np.float32)
  vy_a = np.zeros(shape, dtype=np.float32) if vy is None else vy.astype(np.float32)
  yaw_a = np.zeros(shape, dtype=np.float32) if yaw is None else yaw.astype(np.float32)
  l_a = np.full(shape, 4.5, dtype=np.float32) if length is None else length.astype(np.float32)
  w_a = np.full(shape, 2.0, dtype=np.float32) if width is None else width.astype(np.float32)
  h_a = np.full(shape, 1.6, dtype=np.float32) if height is None else height.astype(np.float32)
  v_a = np.ones(shape, dtype=np.bool_) if valid is None else valid.astype(np.bool_)
  if ts is None:
    ts_row = np.arange(T, dtype=np.int32) * np.int32(100_000)
    ts_a = np.broadcast_to(ts_row, shape).copy()
  else:
    ts_a = ts.astype(np.int32)
  return datatypes.Trajectory(
      x=jnp.asarray(x, dtype=jnp.float32),
      y=jnp.asarray(y, dtype=jnp.float32),
      z=jnp.asarray(z_a, dtype=jnp.float32),
      vel_x=jnp.asarray(vx_a, dtype=jnp.float32),
      vel_y=jnp.asarray(vy_a, dtype=jnp.float32),
      yaw=jnp.asarray(yaw_a, dtype=jnp.float32),
      valid=jnp.asarray(v_a, dtype=jnp.bool_),
      timestamp_micros=jnp.asarray(ts_a, dtype=jnp.int32),
      length=jnp.asarray(l_a, dtype=jnp.float32),
      width=jnp.asarray(w_a, dtype=jnp.float32),
      height=jnp.asarray(h_a, dtype=jnp.float32),
  )


def _make_state(
    *,
    B: int,
    N: int,
    T: int,
    P: int,
    M: int = 3,
    L: int = 16,
    seed: int = 0,
    is_sdc_np: np.ndarray | None = None,
    timestep: int | np.ndarray = 5,
) -> datatypes.SimulatorState:
  """Builds a compact batched float32 SimulatorState on the active GPU."""
  rng = np.random.default_rng(seed)
  t_arr = np.arange(T, dtype=np.float32) * np.float32(0.1)

  x = np.zeros((B, N, T), dtype=np.float32)
  y = np.zeros((B, N, T), dtype=np.float32)
  z = np.zeros((B, N, T), dtype=np.float32)
  vx = np.zeros((B, N, T), dtype=np.float32)
  vy = np.zeros((B, N, T), dtype=np.float32)
  yaw = np.zeros((B, N, T), dtype=np.float32)
  length = np.full((B, N, T), 4.5, dtype=np.float32)
  width = np.full((B, N, T), 2.0, dtype=np.float32)
  height = np.full((B, N, T), 1.6, dtype=np.float32)
  valid = np.ones((B, N, T), dtype=np.bool_)

  for b in range(B):
    for n in range(N):
      spd = float(rng.uniform(2.0, 9.0))
      th = float(rng.uniform(-0.15, 0.15))
      x0 = float(n * 12.0 + rng.uniform(-0.8, 0.8))
      y0 = float((n - 1) * 4.5 + b * 0.5)
      vx[b, n] = spd * math.cos(th)
      vy[b, n] = spd * math.sin(th)
      yaw[b, n] = th
      x[b, n] = x0 + vx[b, n] * t_arr
      y[b, n] = y0 + vy[b, n] * t_arr
      length[b, n] = float(rng.uniform(3.8, 5.2))
      width[b, n] = float(rng.uniform(1.8, 2.3))

  log_traj = _make_traj(
      x=x, y=y, z=z, vx=vx, vy=vy, yaw=yaw,
      length=length, width=width, height=height, valid=valid,
  )
  sim_traj = jax.tree.map(lambda a: jnp.array(a, copy=True), log_traj)

  if is_sdc_np is None:
    is_sdc_np = np.zeros((B, N), dtype=np.bool_)
    if N > 0:
      is_sdc_np[:, 0] = True

  meta = datatypes.ObjectMetadata(
      ids=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N)),
      object_types=jnp.ones((B, N), dtype=jnp.int32),
      is_sdc=jnp.asarray(is_sdc_np, dtype=jnp.bool_),
      is_modeled=jnp.asarray(is_sdc_np, dtype=jnp.bool_),
      is_valid=jnp.ones((B, N), dtype=jnp.bool_),
      objects_of_interest=jnp.asarray(is_sdc_np, dtype=jnp.bool_),
      is_controlled=jnp.zeros((B, N), dtype=jnp.bool_),
  )

  rg_x = np.zeros((B, P), dtype=np.float32)
  rg_y = np.zeros((B, P), dtype=np.float32)
  rg_z = np.zeros((B, P), dtype=np.float32)
  rg_dx = np.zeros((B, P), dtype=np.float32)
  rg_dy = np.zeros((B, P), dtype=np.float32)
  rg_dz = np.zeros((B, P), dtype=np.float32)
  rg_ids = np.full((B, P), -1, dtype=np.int32)
  rg_types = np.full((B, P), -1, dtype=np.int32)
  rg_valid = np.zeros((B, P), dtype=np.bool_)

  half = max(1, P // 2)
  xs1 = np.linspace(-20.0, 140.0, half, dtype=np.float32)
  rg_x[:, :half] = xs1
  rg_y[:, :half] = -10.0
  rg_dx[:, :half] = 1.0
  rg_ids[:, :half] = 100
  rg_types[:, :half] = 15
  rg_valid[:, :half] = True

  rem = P - half
  if rem > 0:
    xs2 = np.linspace(140.0, -20.0, rem, dtype=np.float32)
    rg_x[:, half:] = xs2
    rg_y[:, half:] = 20.0
    rg_dx[:, half:] = -1.0
    rg_ids[:, half:] = 101
    rg_types[:, half:] = 15
    rg_valid[:, half:] = True

  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(rg_x),
      y=jnp.asarray(rg_y),
      z=jnp.asarray(rg_z),
      dir_x=jnp.asarray(rg_dx),
      dir_y=jnp.asarray(rg_dy),
      dir_z=jnp.asarray(rg_dz),
      types=jnp.asarray(rg_types),
      ids=jnp.asarray(rg_ids),
      valid=jnp.asarray(rg_valid),
  )

  tl = datatypes.TrafficLights(
      x=jnp.zeros((B, 2, T), dtype=jnp.float32),
      y=jnp.zeros((B, 2, T), dtype=jnp.float32),
      z=jnp.zeros((B, 2, T), dtype=jnp.float32),
      state=jnp.zeros((B, 2, T), dtype=jnp.int32),
      lane_ids=jnp.full((B, 2, T), -1, dtype=jnp.int32),
      valid=jnp.zeros((B, 2, T), dtype=jnp.bool_),
  )

  sp_x = np.zeros((B, M, L), dtype=np.float32)
  sp_y = np.zeros((B, M, L), dtype=np.float32)
  sp_z = np.zeros((B, M, L), dtype=np.float32)
  sp_ids = np.zeros((B, M, L), dtype=np.int32)
  sp_valid = np.ones((B, M, L), dtype=np.bool_)
  sp_arc = np.zeros((B, M, L), dtype=np.float32)
  sp_on_route = np.zeros((B, M, 1), dtype=np.bool_)

  path_xs = np.linspace(-5.0, 120.0, L, dtype=np.float32)
  for m in range(M):
    sp_x[:, m, :] = path_xs
    sp_y[:, m, :] = float(m * 4.0 - 4.0)
    sp_ids[:, m, :] = m + 1
    sp_arc[:, m, :] = path_xs - path_xs[0]
    sp_on_route[:, m, 0] = m == 0

  paths = datatypes.Paths(
      x=jnp.asarray(sp_x),
      y=jnp.asarray(sp_y),
      z=jnp.asarray(sp_z),
      ids=jnp.asarray(sp_ids),
      valid=jnp.asarray(sp_valid),
      arc_length=jnp.asarray(sp_arc),
      on_route=jnp.asarray(sp_on_route),
  )

  ts_arr = jnp.asarray(timestep, dtype=jnp.int32)
  return datatypes.SimulatorState(
      sim_trajectory=sim_traj,
      log_trajectory=log_traj,
      log_traffic_light=tl,
      object_metadata=meta,
      timestep=ts_arr,
      sdc_paths=paths,
      roadgraph_points=rg,
  )


# ---------------------------------------------------------------------------
# Protobuf wire encoders (self-contained for WAYMAXFX-BUG-87 Scenario unpack)
# ---------------------------------------------------------------------------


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


def _enc_object_state(
    x: float,
    y: float,
    z: float,
    length: float,
    width: float,
    height: float,
    yaw: float,
    vx: float,
    vy: float,
    valid: bool,
) -> bytes:
  if not valid:
    return _enc_f64_field(4, z) + _enc_varint_field(11, 0)
  return (
      _enc_f64_field(2, x)
      + _enc_f64_field(3, y)
      + _enc_f64_field(4, z)
      + _enc_f32_field(5, length)
      + _enc_f32_field(6, width)
      + _enc_f32_field(7, height)
      + _enc_f32_field(8, yaw)
      + _enc_f32_field(9, vx)
      + _enc_f32_field(10, vy)
      + _enc_varint_field(11, 1)
  )


def _make_many_lane_scenario_proto(
    *,
    seed: int,
    num_lanes: int,
    pts_per_lane: int,
) -> bytes:
  """Builds a WOMD Scenario proto with `num_lanes` (>= 260) valid lane polylines."""
  rng = np.random.default_rng(seed)
  parts: list[bytes] = [
      _enc_len(5, f'many_lanes_{seed}_{num_lanes}'.encode()),
      _enc_len(1, b''.join(struct.pack('<d', t * 0.1) for t in range(91))),
      _enc_varint_field(10, 10),
      _enc_varint_field(6, 0),
  ]

  sdc_x0 = float(rng.uniform(-50.0, 50.0))
  sdc_y0 = float(rng.uniform(-50.0, 50.0))
  sdc_vx = float(rng.uniform(2.0, 8.0))
  t_parts = [_enc_varint_field(1, 1), _enc_varint_field(2, 1)]
  for t in range(91):
    t_parts.append(
        _enc_len(
            3,
            _enc_object_state(
                x=sdc_x0 + sdc_vx * t * 0.1,
                y=sdc_y0,
                z=0.5,
                length=4.5,
                width=2.0,
                height=1.5,
                yaw=0.0,
                vx=sdc_vx,
                vy=0.0,
                valid=True,
            ),
        )
    )
  parts.append(_enc_len(2, b''.join(t_parts)))

  for li in range(num_lanes):
    # Strictly increasing distance from SDC guarantees deterministic ordering.
    base_x = sdc_x0 + float(li + 1) * 0.25
    base_y = sdc_y0 + float((li % 7) - 3) * 0.1
    base_z = float(0.5 + (li % 5) * 0.05)
    ln_pts = [_enc_varint_field(2, 1 + (li % 3))]
    for k in range(pts_per_lane):
      px = base_x + float(k) * float(rng.uniform(0.4, 1.5))
      py = base_y + float(k) * float(rng.uniform(-0.3, 0.3))
      ln_pts.append(_enc_len(8, _enc_map_point(px, py, base_z)))
    mf = _enc_varint_field(1, 500 + li) + _enc_len(3, b''.join(ln_pts))
    parts.append(_enc_len(8, mf))

  return b''.join(parts)


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-61] Non-aliased scatter copy guard, N <= 256 smem bound, NaN argmin
# ---------------------------------------------------------------------------

_SCATTER_CACHE: dict[tuple[bool, bool], tuple[Any, Any]] = {}
_SCATTER_SCAN_CACHE: dict[bool, tuple[Any, Any]] = {}


def _get_scatter_pair(allow_injection: bool, keep_input_live: bool) -> tuple[Any, Any]:
  key = (allow_injection, keep_input_live)
  if key not in _SCATTER_CACHE:
    def _body(sim_t, ref_t, upd, ctrl, ts):
      nxt = _abstract_dyn.apply_trajectory_update_to_state(
          trajectory_update=upd,
          sim_trajectory=sim_t,
          reference_trajectory=ref_t,
          is_controlled=ctrl,
          timestep=ts,
          allow_object_injection=allow_injection,
          use_fallback=False,
      )
      if keep_input_live:
        # Returning sim_t alongside nxt forces XLA to decline input_output_aliases!
        return sim_t, nxt
      return nxt

    _SCATTER_CACHE[key] = _make_cuda_and_jax_jits(_body)
  return _SCATTER_CACHE[key]


def _get_scatter_scan_pair(allow_injection: bool) -> tuple[Any, Any]:
  if allow_injection not in _SCATTER_SCAN_CACHE:
    def _scan_body(sim_t, ref_t, upds, ctrl, ts0):
      def _step(carry, step_inputs):
        upd_k, k = step_inputs
        nxt = _abstract_dyn.apply_trajectory_update_to_state(
            trajectory_update=upd_k,
            sim_trajectory=carry,
            reference_trajectory=ref_t,
            is_controlled=ctrl,
            timestep=ts0 + k,
            allow_object_injection=allow_injection,
            use_fallback=False,
        )
        return nxt, None

      final_t, _ = jax.lax.scan(
          _step, sim_t, (upds, jnp.arange(3, dtype=jnp.int32))
      )
      return final_t

    def _cuda_wrap(*args: Any) -> Any:
      return _scan_body(*args)

    def _jax_wrap(*args: Any) -> Any:
      with _cuda_kernels_disabled():
        return _scan_body(*args)

    _SCATTER_SCAN_CACHE[allow_injection] = (
        jax.jit(_cuda_wrap, donate_argnums=(0,)),
        jax.jit(_jax_wrap, donate_argnums=(0,)),
    )
  return _SCATTER_SCAN_CACHE[allow_injection]


@forall(
    trials=12,
    B=sampled_from((1, 4)),
    allow_injection=booleans(),
    scalar_ts=booleans(),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug61_scatter_non_aliased_copy_guard(
    B: int, allow_injection: bool, scalar_ts: bool, seed: int
) -> None:
  """[WAYMAXFX-BUG-61] scatter_step_inplace_cuda must copy non-aliased buffers.

  When input trajectories remain live (XLA declines input_output_aliases so
  src != dst), ensure_copy must preserve every un-updated timestep bit-for-bit
  and leave the live input untouched; donated multi-step scans must also match.
  """
  N, T = 16, 12
  rng = np.random.default_rng(seed)
  sim_x = rng.uniform(-50.0, 50.0, size=(B, N, T)).astype(np.float32)
  sim_y = rng.uniform(-50.0, 50.0, size=(B, N, T)).astype(np.float32)
  sim_z = rng.uniform(-2.0, 5.0, size=(B, N, T)).astype(np.float32)
  sim_vx = rng.uniform(-10.0, 10.0, size=(B, N, T)).astype(np.float32)
  sim_vy = rng.uniform(-10.0, 10.0, size=(B, N, T)).astype(np.float32)
  sim_yaw = rng.uniform(-math.pi, math.pi, size=(B, N, T)).astype(np.float32)
  sim_l = rng.uniform(2.0, 8.0, size=(B, N, T)).astype(np.float32)
  sim_w = rng.uniform(1.0, 3.0, size=(B, N, T)).astype(np.float32)
  sim_h = rng.uniform(1.0, 3.0, size=(B, N, T)).astype(np.float32)
  sim_v = rng.integers(0, 2, size=(B, N, T)).astype(np.bool_)
  sim_ts = rng.integers(0, 9_000_000, size=(B, N, T), dtype=np.int32)

  ref_x = rng.uniform(-50.0, 50.0, size=(B, N, T)).astype(np.float32)
  ref_y = rng.uniform(-50.0, 50.0, size=(B, N, T)).astype(np.float32)
  ref_vx = rng.uniform(-10.0, 10.0, size=(B, N, T)).astype(np.float32)
  ref_vy = rng.uniform(-10.0, 10.0, size=(B, N, T)).astype(np.float32)
  ref_yaw = rng.uniform(-math.pi, math.pi, size=(B, N, T)).astype(np.float32)
  ref_v = rng.integers(0, 2, size=(B, N, T)).astype(np.bool_)
  ref_ts = rng.integers(0, 9_000_000, size=(B, N, T), dtype=np.int32)

  sim_traj = _make_traj(
      x=sim_x, y=sim_y, z=sim_z, vx=sim_vx, vy=sim_vy, yaw=sim_yaw,
      length=sim_l, width=sim_w, height=sim_h, valid=sim_v, ts=sim_ts,
  )
  ref_traj = _make_traj(
      x=ref_x, y=ref_y, vx=ref_vx, vy=ref_vy, yaw=ref_yaw,
      valid=ref_v, ts=ref_ts,
  )
  upd = datatypes.TrajectoryUpdate(
      x=jnp.asarray(rng.uniform(-30.0, 30.0, size=(B, N, 1)), dtype=jnp.float32),
      y=jnp.asarray(rng.uniform(-30.0, 30.0, size=(B, N, 1)), dtype=jnp.float32),
      yaw=jnp.asarray(rng.uniform(-math.pi, math.pi, size=(B, N, 1)), dtype=jnp.float32),
      vel_x=jnp.asarray(rng.uniform(-8.0, 8.0, size=(B, N, 1)), dtype=jnp.float32),
      vel_y=jnp.asarray(rng.uniform(-8.0, 8.0, size=(B, N, 1)), dtype=jnp.float32),
      valid=jnp.ones((B, N, 1), dtype=jnp.bool_),
  )
  ctrl = jnp.asarray(rng.integers(0, 2, size=(B, N)).astype(np.bool_))
  ts = (
      jnp.int32(int(rng.integers(0, T - 3)))
      if scalar_ts
      else jnp.asarray(rng.integers(0, T - 3, size=(B,), dtype=np.int32))
  )

  # 1) Non-aliased path (input kept live -> src != dst -> ensure_copy active).
  fn_cuda_live, fn_jax_live = _get_scatter_pair(allow_injection, True)
  args = (sim_traj, ref_traj, upd, ctrl, ts)
  _assert_cuda_hlo_contains(fn_cuda_live, args, 'waymax_scatter_step_inplace_cuda')
  _assert_pure_jax_hlo(fn_jax_live, args)

  orig_cuda, nxt_cuda = fn_cuda_live(*args)
  with _cuda_kernels_disabled():
    orig_jax, nxt_jax = fn_jax_live(*args)

  for a, b in zip(
      jax.tree_util.tree_leaves(orig_cuda),
      jax.tree_util.tree_leaves(orig_jax),
      strict=True,
  ):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
  for a, b in zip(
      jax.tree_util.tree_leaves(nxt_cuda),
      jax.tree_util.tree_leaves(nxt_jax),
      strict=True,
  ):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  # 2) Aliased/direct path (input not returned alongside output).
  fn_cuda_dir, fn_jax_dir = _get_scatter_pair(allow_injection, False)
  nxt_cuda2 = fn_cuda_dir(*args)
  with _cuda_kernels_disabled():
    nxt_jax2 = fn_jax_dir(*args)
  for a, b in zip(
      jax.tree_util.tree_leaves(nxt_cuda2),
      jax.tree_util.tree_leaves(nxt_jax2),
      strict=True,
  ):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  # 3) Donated multi-step scan (donate_argnums=(0,), 3 consecutive steps).
  scan_upds = datatypes.TrajectoryUpdate(
      x=jnp.asarray(rng.uniform(-30.0, 30.0, size=(3, B, N, 1)), dtype=jnp.float32),
      y=jnp.asarray(rng.uniform(-30.0, 30.0, size=(3, B, N, 1)), dtype=jnp.float32),
      yaw=jnp.asarray(rng.uniform(-math.pi, math.pi, size=(3, B, N, 1)), dtype=jnp.float32),
      vel_x=jnp.asarray(rng.uniform(-8.0, 8.0, size=(3, B, N, 1)), dtype=jnp.float32),
      vel_y=jnp.asarray(rng.uniform(-8.0, 8.0, size=(3, B, N, 1)), dtype=jnp.float32),
      valid=jnp.ones((3, B, N, 1), dtype=jnp.bool_),
  )
  fn_cuda_scan, fn_jax_scan = _get_scatter_scan_pair(allow_injection)
  sim_traj_c = jax.tree.map(lambda a: jnp.array(a, copy=True), sim_traj)
  sim_traj_j = jax.tree.map(lambda a: jnp.array(a, copy=True), sim_traj)
  _assert_cuda_hlo_contains(
      fn_cuda_scan, (sim_traj_c, ref_traj, scan_upds, ctrl, ts), 'waymax_scatter_step_inplace_cuda'
  )
  _assert_pure_jax_hlo(fn_jax_scan, (sim_traj_j, ref_traj, scan_upds, ctrl, ts))
  scan_cuda = fn_cuda_scan(sim_traj_c, ref_traj, scan_upds, ctrl, ts)
  with _cuda_kernels_disabled():
    scan_jax = fn_jax_scan(sim_traj_j, ref_traj, scan_upds, ctrl, ts)
  for a, b in zip(
      jax.tree_util.tree_leaves(scan_cuda),
      jax.tree_util.tree_leaves(scan_jax),
      strict=True,
  ):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


_SMEM_OV_CACHE: dict[int, tuple[Any, Any]] = {}
_SMEM_IDM_CACHE: dict[int, tuple[Any, Any]] = {}


@forall(
    trials=8,
    N=sampled_from((256, 257, 280)),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug61_smem_n_gt_256_bound(N: int, seed: int) -> None:
  """[WAYMAXFX-BUG-61] Shared-memory kernels must cap N <= 256 without overflow.

  At N == 256, CUDA shared-memory kernels (overlap_any_all_cuda, idm_lead_cuda)
  execute and match pure-JAX; at N > 256, Python guards cleanly route to pure-JAX
  fallback without overflowing __shared__ [256] arrays, detecting collisions and
  lead targets for objects with index >= 256.
  """
  rng = np.random.default_rng(seed)
  B = 2
  # Spread objects on a grid so most are non-overlapping, then plant deliberate
  # overlaps and IDM lead targets involving indices >= 256 (and near 255).
  idx = np.arange(N, dtype=np.float32)
  x = np.broadcast_to((idx % 20) * 15.0, (B, N)).copy()
  y = np.broadcast_to((idx // 20) * 15.0, (B, N)).copy()
  x += rng.uniform(-0.3, 0.3, size=(B, N)).astype(np.float32)
  y += rng.uniform(-0.3, 0.3, size=(B, N)).astype(np.float32)
  yaw = np.zeros((B, N), dtype=np.float32)
  length = np.full((B, N), 4.5, dtype=np.float32)
  width = np.full((B, N), 2.0, dtype=np.float32)
  vx = rng.uniform(2.0, 12.0, size=(B, N)).astype(np.float32)
  vy = np.zeros((B, N), dtype=np.float32)
  valid = np.ones((B, N), dtype=np.bool_)

  # Plant a guaranteed overlap & lead target involving the tail index N - 1.
  hi = N - 1
  lo = int(rng.integers(0, min(32, N - 2)))
  x[0, hi] = x[0, lo] + 1.0
  y[0, hi] = y[0, lo]
  # Plant an ahead lead vehicle for hi at index hi - 1 (5m ahead along +x).
  x[1, hi - 1] = x[1, hi] + 5.0
  y[1, hi - 1] = y[1, hi]
  vx[1, hi - 1] = 3.0

  cur_traj = _make_traj(
      x=x[..., None], y=y[..., None], vx=vx[..., None], vy=vy[..., None],
      yaw=yaw[..., None], length=length[..., None], width=width[..., None],
      valid=valid[..., None],
  )
  log_traj = _make_traj(
      x=np.repeat(x[..., None], 2, axis=-1),
      y=np.repeat(y[..., None], 2, axis=-1),
      vx=np.repeat(vx[..., None], 2, axis=-1),
      vy=np.repeat(vy[..., None], 2, axis=-1),
      yaw=np.repeat(yaw[..., None], 2, axis=-1),
      length=np.repeat(length[..., None], 2, axis=-1),
      width=np.repeat(width[..., None], 2, axis=-1),
      valid=np.repeat(valid[..., None], 2, axis=-1),
  )

  # 1) OverlapMetric.compute_overlap
  if N not in _SMEM_OV_CACHE:
    ov_metric = _overlap_metrics.OverlapMetric()
    _SMEM_OV_CACHE[N] = _make_cuda_and_jax_jits(ov_metric.compute_overlap)
  fn_ov_cuda, fn_ov_jax = _SMEM_OV_CACHE[N]

  if N <= 256:
    _assert_cuda_hlo_contains(fn_ov_cuda, (cur_traj,), 'waymax_overlap_any_all_cuda')
  else:
    _assert_hlo_excludes_waymax_ffi(fn_ov_cuda, (cur_traj,))
  _assert_pure_jax_hlo(fn_ov_jax, (cur_traj,))

  ov_cuda = fn_ov_cuda(cur_traj)
  ov_jax = fn_ov_jax(cur_traj)

  np.testing.assert_array_equal(np.asarray(ov_cuda.value), np.asarray(ov_jax.value))
  np.testing.assert_array_equal(np.asarray(ov_cuda.valid), np.asarray(ov_jax.valid))
  assert float(np.asarray(ov_cuda.value)[0, hi]) == 1.0
  assert float(np.asarray(ov_cuda.value)[0, lo]) == 1.0

  # 2) IDMRoutePolicy._get_accel
  if N not in _SMEM_IDM_CACHE:
    pol = agents.IDMRoutePolicy(
        lookahead_from_current_position=True,
        additional_lookahead_points=10,
        additional_lookahead_distance=10.0,
    )
    _SMEM_IDM_CACHE[N] = _make_cuda_and_jax_jits(pol._get_accel)
  fn_idm_cuda, fn_idm_jax = _SMEM_IDM_CACHE[N]

  idm_args = (log_traj, cur_traj.xyz[..., 0, :], cur_traj.speed[..., 0], cur_traj)
  if N <= 256:
    _assert_cuda_hlo_contains(fn_idm_cuda, idm_args, 'waymax_idm_lead_cuda')
  else:
    _assert_hlo_excludes_waymax_ffi(fn_idm_cuda, idm_args)
  _assert_pure_jax_hlo(fn_idm_jax, idm_args)

  acc_cuda = fn_idm_cuda(*idm_args)
  acc_jax = fn_idm_jax(*idm_args)
  np.testing.assert_allclose(
      np.asarray(acc_cuda), np.asarray(acc_jax), atol=1e-5, rtol=0.0
  )


_NAN_OFFROAD_CACHE: dict[int, tuple[Any, Any]] = {}
_NAN_ARGMIN_MATH_CACHE: dict[int, tuple[Any, Any]] = {}
_NAN_PROJ_CACHE: dict[bool, tuple[Any, Any]] = {}


@forall(
    trials=14,
    Q=sampled_from((4, 7)),
    P=sampled_from((32, 300)),
    n_valid_nans=sampled_from((0, 1, 2)),
    use_neg_nan=booleans(),
    extrapolate_traj=booleans(),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug61_nan_wins_argmin_parity(
    Q: int,
    P: int,
    n_valid_nans: int,
    use_neg_nan: bool,
    extrapolate_traj: bool,
    seed: int,
) -> None:
  """[WAYMAXFX-BUG-61] CUDA argmin kernels must match jnp.argmin NaN-wins semantics.

  Verifies offroad_algo_cuda (both Q==4 and general Q!=4 kernels), argmin_math_cuda,
  and project_traj_cuda pick the earliest valid NaN index (matching jnp.argmin on
  single-NaN and canonical NumPy earliest-index semantics on multi-NaN), while
  completely ignoring NaNs inside invalid or non-road-edge slots.
  """
  rng = np.random.default_rng(seed)
  B = 2
  nan_val = _NEG_NAN_F32 if use_neg_nan else _POS_NAN_F32
  nan_in_valid_slot = n_valid_nans > 0

  qx = jnp.asarray(rng.uniform(-10.0, 10.0, size=(B, Q)), dtype=jnp.float32)
  qy = jnp.asarray(rng.uniform(-10.0, 10.0, size=(B, Q)), dtype=jnp.float32)
  qz = jnp.asarray(rng.uniform(-1.0, 1.0, size=(B, Q)), dtype=jnp.float32)

  px = np.linspace(-20.0, 20.0, P, dtype=np.float32)
  px = np.broadcast_to(px, (B, P)).copy()
  py = np.full((B, P), -5.0, dtype=np.float32) + rng.uniform(-0.5, 0.5, size=(B, P)).astype(np.float32)
  pz = np.zeros((B, P), dtype=np.float32)
  dx = np.ones((B, P), dtype=np.float32)
  dy = np.zeros((B, P), dtype=np.float32)
  ids = np.full((B, P), 42, dtype=np.int32)
  types = np.full((B, P), 15, dtype=np.int32)
  valid = np.ones((B, P), dtype=np.bool_)

  # Always inject NaNs in an invalid slot and a non-road-edge lane slot; they MUST be ignored.
  inv_idx = int(rng.integers(0, P // 4))
  lane_idx = int(rng.integers(P // 4, P // 2))
  px[:, inv_idx] = nan_val
  valid[:, inv_idx] = False
  py[:, lane_idx] = nan_val
  types[:, lane_idx] = 2  # LANE_SURFACE_STREET, not road edge

  earliest_nan_idx: list[int] = []
  if nan_in_valid_slot:
    for b in range(B):
      k1 = int(rng.integers(P // 2, P - 4))
      px[b, k1] = nan_val
      if n_valid_nans >= 2:
        k2 = int(rng.integers(k1 + 1, P - 1))
        py[b, k2] = nan_val
      earliest_nan_idx.append(k1)

  p0x_j = jnp.asarray(px)
  p0y_j = jnp.asarray(py)
  p0z_j = jnp.asarray(pz)
  dx_j = jnp.asarray(dx)
  dy_j = jnp.asarray(dy)
  ids_j = jnp.asarray(ids)
  types_j = jnp.asarray(types)
  valid_j = jnp.asarray(valid)

  # 1) offroad_algo_cuda (Q == 4 specialized AND Q != 4 general kernel)
  if Q not in _NAN_OFFROAD_CACHE:
    def _off_cuda(a, b, c, d, e, f, g, h, i, j, k):
      return _ck.offroad_algo_cuda(a, b, c, d, e, f, g, h, i, j, k, 2.0)

    def _off_jax(a, b, c, d, e, f, g, h, i, j, k):
      em = k & datatypes.is_road_edge(j)
      return _rg_metrics._signed_dist_batched_algo_exact(
          a, b, c, d, e, f, em, g, h, i, 2.0
      )

    _NAN_OFFROAD_CACHE[Q] = (jax.jit(_off_cuda), jax.jit(_off_jax))

  f_oc, f_oj = _NAN_OFFROAD_CACHE[Q]
  o_args = (qx, qy, qz, p0x_j, p0y_j, p0z_j, dx_j, dy_j, ids_j, types_j, valid_j)
  _assert_cuda_hlo_contains(f_oc, o_args, 'waymax_offroad_algo_cuda')
  _assert_pure_jax_hlo(f_oj, o_args)
  d_cuda = np.asarray(f_oc(*o_args))
  with _cuda_kernels_disabled():
    d_jax = np.asarray(f_oj(*o_args))

  np.testing.assert_array_equal(np.isnan(d_cuda), np.isnan(d_jax))
  if nan_in_valid_slot:
    assert np.all(np.isnan(d_cuda)), 'Valid road-edge NaN must win argmin and yield NaN distance'
  else:
    assert np.all(np.isfinite(d_cuda)), 'Invalid/non-edge NaN must be ignored'
    np.testing.assert_allclose(d_cuda, d_jax, atol=1e-5, rtol=0.0)

  # 2) argmin_math_cuda (segment argmin with NaN-wins tie-breaking)
  if Q not in _NAN_ARGMIN_MATH_CACHE:
    def _am_cuda(a, b, c, d, e, f, i, j, k):
      return _ck.argmin_math_cuda(a, b, c * 2.0, d, e, f, i, j, k, 2.0)

    def _am_jax(a, b, c, d, e, f, i, j, k):
      em = k & datatypes.is_road_edge(j)
      return jax.vmap(
          lambda qxi, qyi, qzi, xi, yi, zi, emi, idi: _rg_metrics._argmin_math_1d(
              qxi, qyi, qzi * 2.0, xi, yi, zi, emi, idi, 2.0
          )
      )(a, b, c, d, e, f, em, i)

    _NAN_ARGMIN_MATH_CACHE[Q] = (jax.jit(_am_cuda), jax.jit(_am_jax))

  f_mc, f_mj = _NAN_ARGMIN_MATH_CACHE[Q]
  m_args = (qx, qy, qz, p0x_j, p0y_j, p0z_j, ids_j, types_j, valid_j)
  _assert_cuda_hlo_contains(f_mc, m_args, 'waymax_argmin_math_cuda')
  _assert_pure_jax_hlo(f_mj, m_args)
  idx_cuda = np.asarray(f_mc(*m_args))
  with _cuda_kernels_disabled():
    idx_jax = np.asarray(f_mj(*m_args))
  if nan_in_valid_slot:
    if n_valid_nans == 1 or Q == 4:
      # Single-NaN or Q==4 canonical reducer matches XLA GPU pure-JAX bit-for-bit.
      np.testing.assert_array_equal(idx_cuda, idx_jax)
    for b in range(B):
      # CUDA canonicalize_sq_for_argmin deterministically picks the strictly earliest NaN index!
      assert np.all(idx_cuda[b] == earliest_nan_idx[b]), (
          f'Expected earliest NaN index {earliest_nan_idx[b]}, got {idx_cuda[b]}'
      )
  else:
    # All valid road-edge slots are finite; invalid/non-edge NaN slots must NEVER be chosen.
    em_np = valid & ((types == 15) | (types == 16))
    qx_np = np.asarray(qx, dtype=np.float64)
    qy_np = np.asarray(qy, dtype=np.float64)
    qz_np = np.asarray(qz, dtype=np.float64) * 2.0
    for b in range(B):
      for q in range(Q):
        ic = int(idx_cuda[b, q])
        ij = int(idx_jax[b, q])
        assert em_np[b, ic], f'CUDA picked invalid/non-edge slot {ic}'
        if ic != ij:
          # Shared polyline vertices (seg i at t=1 == seg i+1 at t=0) can differ by 1 ULP;
          # verify both indices attain the same point-to-segment squared distance!
          def _seg_d2(idx_s: int, _b: int = b, _q: int = q) -> float:
            ax = float(px[_b, idx_s])
            ay = float(py[_b, idx_s])
            az = float(pz[_b, idx_s]) * 2.0
            rx = float(qx_np[_b, _q]) - ax
            ry = float(qy_np[_b, _q]) - ay
            rz = float(qz_np[_b, _q]) - az
            if idx_s + 1 < P and em_np[_b, idx_s + 1] and ids[_b, idx_s + 1] == ids[_b, idx_s]:
              sx = float(px[_b, idx_s + 1]) - ax
              sy = float(py[_b, idx_s + 1]) - ay
              sz = float(pz[_b, idx_s + 1]) * 2.0 - az
              denom = sx * sx + sy * sy + sz * sz
              if denom > 0.0:
                t = max(0.0, min(1.0, (rx * sx + ry * sy + rz * sz) / denom))
                rx -= t * sx
                ry -= t * sy
                rz -= t * sz
            return rx * rx + ry * ry + rz * rz

          d2_c = _seg_d2(ic)
          d2_j = _seg_d2(ij)
          assert abs(d2_c - d2_j) <= 1e-4 * (1.0 + d2_j), (
              f'argmin_math mismatch: cuda idx={ic} (d2={d2_c}) vs jax idx={ij} (d2={d2_j})'
          )

  # 3) project_traj_cuda (_project_to_a_trajectory)
  T_tr = 40
  tx = np.broadcast_to(np.linspace(0.0, 20.0, T_tr, dtype=np.float32), (B, 4, T_tr)).copy()
  ty = np.zeros((B, 4, T_tr), dtype=np.float32)
  tyaw = np.broadcast_to(np.linspace(-1.0, 1.0, T_tr, dtype=np.float32), (B, 4, T_tr)).copy()
  tv = np.ones((B, 4, T_tr), dtype=np.bool_)
  # Invalid NaN slot must be ignored.
  tx[:, :, 3] = nan_val
  tv[:, :, 3] = False
  k_tr1 = -1
  if nan_in_valid_slot:
    k_tr1 = int(rng.integers(6, 20))
    tx[:, :, k_tr1] = nan_val
    if n_valid_nans >= 2:
      k_tr2 = int(rng.integers(k_tr1 + 1, T_tr - 1))
      ty[:, :, k_tr2] = nan_val
  traj_p = _make_traj(x=tx, y=ty, yaw=tyaw, valid=tv)
  q_xy = jnp.asarray(rng.uniform(0.0, 10.0, size=(B, 4, 1, 2)), dtype=jnp.float32)

  if extrapolate_traj not in _NAN_PROJ_CACHE:
    def _proj(xy, tr):
      return _wfa._project_to_a_trajectory(xy, tr, extrapolate_traj=extrapolate_traj)

    _NAN_PROJ_CACHE[extrapolate_traj] = _make_cuda_and_jax_jits(_proj)

  f_pc, f_pj = _NAN_PROJ_CACHE[extrapolate_traj]
  _assert_cuda_hlo_contains(f_pc, (q_xy, traj_p), 'waymax_project_traj_cuda')
  _assert_pure_jax_hlo(f_pj, (q_xy, traj_p))
  pxy_c, pyaw_c, pr_c = f_pc(q_xy, traj_p)
  with _cuda_kernels_disabled():
    pxy_j, pyaw_j, pr_j = f_pj(q_xy, traj_p)

  np.testing.assert_array_equal(np.isnan(np.asarray(pxy_c)), np.isnan(np.asarray(pxy_j)))
  if nan_in_valid_slot:
    assert np.all(np.isnan(np.asarray(pxy_c)))
    # CUDA strictly selects earliest NaN index k_tr1 for out_yaw.
    np.testing.assert_array_equal(
        np.asarray(pyaw_c)[..., 0],
        np.broadcast_to(tyaw[:, :, k_tr1], (B, 4)),
    )
    if n_valid_nans == 1:
      np.testing.assert_array_equal(np.asarray(pyaw_c), np.asarray(pyaw_j))
  else:
    np.testing.assert_allclose(np.asarray(pxy_c), np.asarray(pxy_j), atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(np.asarray(pyaw_c), np.asarray(pyaw_j), atol=1e-6, rtol=0.0)
  np.testing.assert_array_equal(np.asarray(pr_c), np.asarray(pr_j))


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-67] idm_lead_kernel endpoint spacing 0-ULP parity
# ---------------------------------------------------------------------------

_IDM67_CACHE: dict[tuple[int, float], tuple[Any, Any]] = {}


def _get_idm_pair(num_pts: int, lookahead_dist: float) -> tuple[Any, Any]:
  key = (int(num_pts), float(np.float32(lookahead_dist)))
  if key not in _IDM67_CACHE:
    pol = agents.IDMRoutePolicy(
        lookahead_from_current_position=True,
        additional_lookahead_points=key[0],
        additional_lookahead_distance=key[1],
    )

    def _run_lead_and_accel(log_t, cur_t):
      acc = pol._get_accel(
          log_t, cur_t.xyz[..., 0, :], cur_t.speed[..., 0], cur_t
      )
      return acc

    _IDM67_CACHE[key] = _make_cuda_and_jax_jits(_run_lead_and_accel)
  return _IDM67_CACHE[key]


_IDM_RAW_CACHE: dict[tuple[int, float], tuple[Any, Any]] = {}


def _get_idm_raw_pair(num_pts: int, lookahead_dist: float) -> tuple[Any, Any]:
  key = (int(num_pts), float(np.float32(lookahead_dist)))
  if key not in _IDM_RAW_CACHE:
    np_k, dist_f = key

    def _cuda_fn(x, y, length, width, yaw, speed, valid):
      return _ck.idm_lead_cuda(
          x, y, length, width, yaw, speed, valid,
          num_pts=np_k, lookahead_dist=dist_f,
      )

    def _jax_fn(x, y, length, width, yaw, speed, valid):
      spacings = jnp.linspace(0.0, dist_f, num=np_k + 1, endpoint=True)
      hl = 0.5 * jnp.abs(length)
      hw = 0.5 * jnp.abs(width)
      c_yaw = jnp.cos(yaw)
      s_yaw = jnp.sin(yaw)
      n = x.shape[-1]
      inf_k = jnp.int32(np_k + 1)
      xa, ya = x[..., :, None], y[..., :, None]
      hla, hwa = hl[..., :, None], hw[..., :, None]
      ca, sa = c_yaw[..., :, None], s_yaw[..., :, None]
      xb, yb = x[..., None, :], y[..., None, :]
      hlb, hwb = hl[..., None, :], hw[..., None, :]
      cb, sb = c_yaw[..., None, :], s_yaw[..., None, :]
      r_cc = jnp.abs(ca * cb + sa * sb)
      r_cs = jnp.abs(ca * sb - sa * cb)
      ra1 = hla + hlb * r_cc + hwb * r_cs
      ra2 = hwa + hlb * r_cs + hwb * r_cc
      rb1 = hlb + hla * r_cc + hwa * r_cs
      rb2 = hwb + hla * r_cs + hwa * r_cc
      pair_valid = (
          valid[..., :, None]
          & valid[..., None, :]
          & ~jnp.eye(n, dtype=jnp.bool_)
          & (hla > 0.0) & (hwa > 0.0) & (hlb > 0.0) & (hwb > 0.0)
      )
      k_first = jnp.full(pair_valid.shape, inf_k, dtype=jnp.int32)
      for k in range(np_k + 1):
        xk = xa if k == 0 else (ca * spacings[k] + xa)
        yk = ya if k == 0 else (sa * spacings[k] + ya)
        dx = xb - xk
        dy = yb - yk
        ov = (
            pair_valid
            & (jnp.abs(dx * ca + dy * sa) < ra1)
            & (jnp.abs(-dx * sa + dy * ca) < ra2)
            & (jnp.abs(dx * cb + dy * sb) < rb1)
            & (jnp.abs(-dx * sb + dy * cb) < rb2)
        )
        k_first = jnp.where((k_first == inf_k) & ov, jnp.int32(k), k_first)
      k_min_dist = jnp.min(k_first, axis=-1)
      sp_fin = jnp.isfinite(speed)[..., None, :]
      k_vel = jnp.where(sp_fin, k_first, inf_k)
      k_min_vel = jnp.min(k_vel, axis=-1)
      v_cand = jnp.where(
          k_vel == k_min_vel[..., None],
          jnp.where(sp_fin, speed[..., None, :], jnp.inf),
          jnp.inf,
      )
      best_v = jnp.min(v_cand, axis=-1)
      lead_vel = jnp.where((k_min_vel < inf_k) & jnp.isfinite(best_v), best_v, -1.0)
      k_safe = jnp.minimum(k_min_dist, jnp.int32(np_k))
      sk = spacings[k_safe]
      fx = jnp.where(k_safe == 0, x, c_yaw * sk + x)
      fy = jnp.where(k_safe == 0, y, s_yaw * sk + y)
      dx_d = x - fx
      dy_d = y - fy
      lead_dist = jnp.where(
          k_min_dist < inf_k, jnp.sqrt(dx_d * dx_d + dy_d * dy_d), -1.0
      )
      return lead_dist, lead_vel

    _IDM_RAW_CACHE[key] = (jax.jit(_cuda_fn), jax.jit(_jax_fn))
  return _IDM_RAW_CACHE[key]


# (num_pts, lookahead_dist) pairs where IEEE-754 float32
# float32(num_pts) * float32(dist / num_pts) drifts by -1 or +1 ULP from dist.
_DRIFT_PAIRS = (
    (3, 6.9),    # -1 ULP
    (3, 1.6),    # +1 ULP
    (7, 1.9),    # -1 ULP
    (7, 7.7),    # +1 ULP
    (10, 1.6),   # -1 ULP
    (10, 5.9),   # +1 ULP
    (15, 15.3),  # -1 ULP
    (15, 3.9),   # +1 ULP
    (29, 3.9),   # -1 ULP
    (29, 3.7),   # +1 ULP
)


@forall(
    trials=20,
    pair=sampled_from(_DRIFT_PAIRS),
    la=floats(2.0, 6.0, width=32),
    lb=floats(2.0, 6.0, width=32),
    partner_speed=floats(0.5, 25.0, width=32),
    yaw_rand=floats(-math.pi, math.pi, width=32),
)
def test_prop_gpu_bug67_idm_endpoint_spacing_zero_ulp(
    pair: tuple[int, float],
    la: float,
    lb: float,
    partner_speed: float,
    yaw_rand: float,
) -> None:
  """[WAYMAXFX-BUG-67] idm_lead_kernel k == num_pts spacing must be 0-ULP exact.

  For genuine IEEE-754 float32 drifting (num_pts, dist) pairs covering both -1
  and +1 ULP drift across num_pts in {3, 7, 10, 15, 29}, places partners on
  exact straddling sides of the k == num_pts probe boundary (so reverting either
  probe-loop endpoint spacing or lead_dist endpoint spacing fails deterministically)
  plus a rotated case, verifying 0-ULP parity with
  jnp.linspace(0.0, dist, num_pts + 1, endpoint=True)[-1].
  """
  num_pts, dist = pair
  dist_f = np.float32(dist)
  # Strictly enforce genuine IEEE-754 float32 multiplication drift (no escape hatch).
  naive_end = np.float32(np.float32(num_pts) * np.float32(dist_f / np.float32(num_pts)))
  assert naive_end != dist_f

  # 4 batch rows:
  #  b=0: partner strictly INSIDE k==num_pts boundary (must hit at k==num_pts;
  #       for -1 ULP drift, naive_end strictly misses!)
  #  b=1: partner AT exact float32 boundary where (xb - dist_f) >= ra1_g (must NOT hit;
  #       for +1 ULP drift, naive_end strictly false-hits!)
  #  b=2: partner strictly OUTSIDE by 1 ULP (must NOT hit)
  #  b=3: rotated ego at yaw_rand with partner grazing k==num_pts along heading
  B, N = 4, 2
  la_f = np.float32(la)
  lb_f = np.float32(lb)
  scale = min(1.0, 0.8 * float(dist_f) / 6.0)
  ra1_init = np.float32(scale * (0.5 * float(la_f) + 0.5 * float(lb_f)))
  xb_base = np.float32(dist_f + ra1_init)
  if naive_end < dist_f:
    # -1 ULP drift: xb_in hits exact dist_f (< ra1_g) and misses naive_end (>= ra1_g).
    ra1_g = np.float32(xb_base - naive_end)
    xb_in = xb_base
    xb_out = np.nextafter(xb_base, np.float32(np.inf))
    assert np.float32(xb_in - dist_f) < ra1_g
    assert np.float32(xb_in - naive_end) >= ra1_g
    assert np.float32(xb_out - dist_f) >= ra1_g
  else:
    # +1 ULP drift: xb_out misses exact dist_f (>= ra1_g) and false-hits naive_end (< ra1_g).
    ra1_g = np.float32(xb_base - dist_f)
    xb_out = xb_base
    xb_in = np.nextafter(xb_base, np.float32(-np.inf))
    assert np.float32(xb_in - dist_f) < ra1_g
    assert np.float32(xb_out - dist_f) >= ra1_g
    assert np.float32(xb_out - naive_end) < ra1_g
  # 0.5*ra1_g + 0.5*ra1_g == ra1_g bit-for-bit in IEEE-754 float32, and k == num_pts - 1
  # stays strictly out of range of xb_in so only k == num_pts can hit row 0.
  assert np.float32(np.float32(0.5) * ra1_g + np.float32(0.5) * ra1_g) == ra1_g
  sk_prev = np.float32(np.float32(num_pts - 1) * np.float32(dist_f / np.float32(num_pts)))
  assert np.float32(xb_in - sk_prev) >= ra1_g

  x = np.zeros((B, N), dtype=np.float32)
  y = np.zeros((B, N), dtype=np.float32)
  yaw = np.zeros((B, N), dtype=np.float32)
  length = np.empty((B, N), dtype=np.float32)
  length[:3, :] = ra1_g
  length[3, 0] = la_f
  length[3, 1] = lb_f
  width = np.full((B, N), 2.0, dtype=np.float32)
  speed = np.broadcast_to(
      np.array([np.float32(15.0), np.float32(partner_speed)], dtype=np.float32),
      (B, N),
  ).copy()
  valid = np.ones((B, N), dtype=np.bool_)

  x[0, 1] = xb_in
  x[1, 1] = xb_out
  x[2, 1] = np.nextafter(xb_out, np.float32(np.inf))

  c_r, s_r = np.float32(math.cos(yaw_rand)), np.float32(math.sin(yaw_rand))
  yaw[3, :] = np.float32(yaw_rand)
  # Place partner safely inside k==num_pts box AND strictly beyond k==num_pts-1 along heading.
  ra1_rot = np.float32(np.float32(0.5) * la_f + np.float32(0.5) * lb_f)
  step_f = float(dist_f) / float(num_pts)
  margin_rot = min(0.05 * float(ra1_rot), 0.35 * step_f)
  s_rot = np.float32(float(dist_f) + float(ra1_rot) - margin_rot)
  x[3, 1] = np.float32(c_r * s_rot)
  y[3, 1] = np.float32(s_r * s_rot)

  raw_cuda, raw_jax = _get_idm_raw_pair(num_pts, dist)
  r_args = (
      jnp.asarray(x), jnp.asarray(y), jnp.asarray(length), jnp.asarray(width),
      jnp.asarray(yaw), jnp.asarray(speed), jnp.asarray(valid),
  )
  _assert_cuda_hlo_contains(raw_cuda, r_args, 'waymax_idm_lead_cuda')
  ld_c, lv_c = raw_cuda(*r_args)
  with _cuda_kernels_disabled():
    ld_j, lv_j = raw_jax(*r_args)

  ld_cn, ld_jn = np.asarray(ld_c), np.asarray(ld_j)
  lv_cn, lv_jn = np.asarray(lv_c), np.asarray(lv_j)

  # Exact 0-ULP match on rows 0..2 (yaw=0 grazing boundary + endpoint distance!).
  np.testing.assert_array_equal(ld_cn[:3, 0], ld_jn[:3, 0])
  np.testing.assert_array_equal(lv_cn[:3, 0], lv_jn[:3, 0])
  # Row 0 MUST hit at k == num_pts with lead_dist == dist_f at 0 ULP!
  assert ld_cn[0, 0].view(np.uint32) == dist_f.view(np.uint32)
  assert lv_cn[0, 0] == np.float32(partner_speed)
  # Row 1 & 2 MUST NOT hit!
  assert ld_cn[1, 0] == np.float32(-1.0)
  assert ld_cn[2, 0] == np.float32(-1.0)
  # Row 3 (rotated heading): exact hit/miss agreement & <= 1 ULP on sqrt distance.
  np.testing.assert_array_equal(ld_cn[3] >= 0.0, ld_jn[3] >= 0.0)
  np.testing.assert_array_equal(lv_cn[3], lv_jn[3])
  if ld_cn[3, 0] >= 0.0:
    assert int(_ulp_diff_f32(ld_cn[3, 0], ld_jn[3, 0])) <= 1

  # Also verify end-to-end IDMRoutePolicy._get_accel matches pure-JAX!
  vx = speed * np.cos(yaw)
  vy = speed * np.sin(yaw)
  cur_t = _make_traj(
      x=x[..., None], y=y[..., None], vx=vx[..., None], vy=vy[..., None],
      yaw=yaw[..., None], length=length[..., None], width=width[..., None],
      valid=valid[..., None],
  )
  log_t = _make_traj(
      x=np.repeat(x[..., None], 2, axis=-1),
      y=np.repeat(y[..., None], 2, axis=-1),
      vx=np.repeat(vx[..., None], 2, axis=-1),
      vy=np.repeat(vy[..., None], 2, axis=-1),
      yaw=np.repeat(yaw[..., None], 2, axis=-1),
      length=np.repeat(length[..., None], 2, axis=-1),
      width=np.repeat(width[..., None], 2, axis=-1),
      valid=np.repeat(valid[..., None], 2, axis=-1),
  )
  pol_cuda, pol_jax = _get_idm_pair(num_pts, dist)
  _assert_cuda_hlo_contains(pol_cuda, (log_t, cur_t), 'waymax_idm_lead_cuda')
  _assert_pure_jax_hlo(pol_jax, (log_t, cur_t))
  acc_c = np.asarray(pol_cuda(log_t, cur_t))
  acc_j = np.asarray(pol_jax(log_t, cur_t))
  np.testing.assert_allclose(acc_c[:3], acc_j[:3], atol=1e-6, rtol=1e-6)
  np.testing.assert_allclose(acc_c[3], acc_j[3], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-68] metrics_all7_sdc_algo_kernel multi-SDC & 0-SDC selection
# ---------------------------------------------------------------------------

_MULTI_SDC_CACHE: dict[int, tuple[Any, Any]] = {}


@forall(
    trials=14,
    N=sampled_from((6, 36)),
    scalar_ts=booleans(),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug68_metrics_multi_sdc_first_true_selection(
    N: int, scalar_ts: bool, seed: int
) -> None:
  """[WAYMAXFX-BUG-68] metrics_all7_sdc_algo_kernel must break on first True is_sdc.

  Across 0-SDC, 1-SDC, and multi-SDC (>= 2 True indices, including last slot and
  non-zero first index) masks, CUDA must select strictly the first True SDC (or
  zeros if none) — never summing poses with += — matching pure-JAX
  _gather_sdc_traj_field on all 5 argmax-based metrics and matching single-SDC
  CUDA on offroad as well.
  """
  rng = np.random.default_rng(seed)
  B, T, P = 4, 16, 48
  is_sdc_np = np.zeros((B, N), dtype=np.bool_)
  single_sdc_np = np.zeros((B, N), dtype=np.bool_)

  # Row 0: 0 True bits (all False)
  # Row 1: 1 True bit at random index
  i1 = int(rng.integers(0, N))
  is_sdc_np[1, i1] = True
  single_sdc_np[1, i1] = True
  # Row 2: 2 True bits: first at random i2a < N - 1, second at N - 1
  i2a = int(rng.integers(0, N - 1))
  is_sdc_np[2, i2a] = True
  is_sdc_np[2, N - 1] = True
  single_sdc_np[2, i2a] = True
  # Row 3: 3 True bits at distinct sorted indices
  picks = sorted(rng.choice(N, size=3, replace=False).tolist())
  for p_idx in picks:
    is_sdc_np[3, p_idx] = True
  single_sdc_np[3, picks[0]] = True

  ts: int | np.ndarray = (
      int(rng.integers(2, T - 1))
      if scalar_ts
      else rng.integers(2, T - 1, size=(B,), dtype=np.int32)
  )
  state_multi = _make_state(
      B=B, N=N, T=T, P=P, M=3, L=20, seed=seed, is_sdc_np=is_sdc_np, timestep=ts
  )
  state_single = state_multi.replace(
      object_metadata=state_multi.object_metadata.replace(
          is_sdc=jnp.asarray(single_sdc_np, dtype=jnp.bool_)
      )
  )

  if N not in _MULTI_SDC_CACHE:
    pe = env.PlanningAgentEnvironment(
        dynamics.InvertibleBicycleModel(),
        config.EnvironmentConfig(
            max_num_objects=N,
            metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
            init_steps=2,
            precision_mode='algo_exact',
        ),
    )
    _MULTI_SDC_CACHE[N] = _make_cuda_and_jax_jits(pe.metrics)

  fn_cuda, fn_jax = _MULTI_SDC_CACHE[N]
  _assert_cuda_hlo_contains(fn_cuda, (state_multi,), 'waymax_metrics_all7_sdc_algo_cuda')
  _assert_pure_jax_hlo(fn_jax, (state_multi,))

  m_cuda_multi = fn_cuda(state_multi)
  m_cuda_single = fn_cuda(state_single)
  with _cuda_kernels_disabled():
    m_jax_multi = fn_jax(state_multi)

  # 1) All 5 argmax-based metrics must match pure-JAX _gather_sdc_traj_field on ALL rows
  #    (0 True, 1 True, 2 True, 3 True).
  for name in _ARGMAX5_METRICS:
    vc = np.asarray(m_cuda_multi[name].value)
    vj = np.asarray(m_jax_multi[name].value)
    mc = np.asarray(m_cuda_multi[name].valid)
    mj = np.asarray(m_jax_multi[name].valid)
    np.testing.assert_array_equal(mc, mj, err_msg=f'{name}.valid mismatch')
    np.testing.assert_allclose(vc, vj, atol=1e-5, rtol=0.0, err_msg=f'{name}.value mismatch')

  # 2) Multi-SDC CUDA MUST match single-SDC (first True bit only) CUDA bit-for-bit
  #    on offroad AND all 5 argmax metrics (proving zero += accumulation!).
  for name in ('offroad', *_ARGMAX5_METRICS):
    np.testing.assert_array_equal(
        np.asarray(m_cuda_multi[name].value),
        np.asarray(m_cuda_single[name].value),
        err_msg=f'Multi-SDC vs single-SDC mismatch on {name}.value',
    )
    np.testing.assert_array_equal(
        np.asarray(m_cuda_multi[name].valid),
        np.asarray(m_cuda_single[name].valid),
        err_msg=f'Multi-SDC vs single-SDC mismatch on {name}.valid',
    )

  # 3) Also check overlap_sdc_algo_cuda selects first True index (or 0/False if none).
  ov_v_multi, ov_m_multi = _ck.overlap_sdc_algo_cuda(
      state_multi.sim_trajectory.x,
      state_multi.sim_trajectory.y,
      state_multi.sim_trajectory.length,
      state_multi.sim_trajectory.width,
      state_multi.sim_trajectory.yaw,
      state_multi.sim_trajectory.valid,
      state_multi.object_metadata.is_sdc,
      state_multi.timestep,
  )
  assert bool(np.asarray(ov_m_multi)[0]) is False
  assert float(np.asarray(ov_v_multi)[0]) == 0.0
  assert bool(np.asarray(ov_m_multi)[2]) is True
  assert bool(np.asarray(ov_m_multi)[3]) is True


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-70] Negative / zero / positive lookahead_dist AABB corridor
# ---------------------------------------------------------------------------


@forall(
    trials=14,
    lookahead_dist=sampled_from((-25.0, -10.0, 0.0, 12.0)),
    num_pts=sampled_from((5, 10)),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug70_idm_negative_zero_positive_lookahead(
    lookahead_dist: float, num_pts: int, seed: int
) -> None:
  """[WAYMAXFX-BUG-70] Corridor AABB filter must never prune valid targets for any lookahead_dist.

  Covers lookahead_dist < 0 (including -10.0), == 0.0, and > 0.0 with partners
  behind, overlapping, and ahead of ego at arbitrary headings, asserting exact
  agreement with unpruned pure-JAX SAT.
  """
  rng = np.random.default_rng(seed)
  B, N = 3, 16
  x = rng.uniform(-30.0, 30.0, size=(B, N)).astype(np.float32)
  y = rng.uniform(-30.0, 30.0, size=(B, N)).astype(np.float32)
  yaw = rng.uniform(-math.pi, math.pi, size=(B, N)).astype(np.float32)
  length = rng.uniform(3.0, 5.5, size=(B, N)).astype(np.float32)
  width = rng.uniform(1.6, 2.4, size=(B, N)).astype(np.float32)
  speed = rng.uniform(0.0, 25.0, size=(B, N)).astype(np.float32)
  valid = rng.uniform(0.0, 1.0, size=(B, N)) > 0.1
  valid[:, :4] = True

  # Explicitly plant partners relative to ego (index 0) along ego's heading:
  #  j=1: strictly BEHIND ego (along = lookahead_dist * 0.6 when dist < 0, else -6.0)
  #  j=2: OVERLAPPING ego (along ~ 0.0)
  #  j=3: strictly AHEAD of ego (along = lookahead_dist * 0.6 when dist > 0, else +6.0)
  for b in range(B):
    c0, s0 = math.cos(float(yaw[b, 0])), math.sin(float(yaw[b, 0]))
    if lookahead_dist < 0.0:
      # Place j=1 strictly in the negative corridor [lookahead_dist, -(hla+hlb)-0.5]
      # that the buggy AABB filter pruned!
      s_behind = float(lookahead_dist) * (0.85 if abs(lookahead_dist) > 1.0 else 0.5)
      if b == 0:
        # Row 0: NO overlapping partner at k==0 so j=1 MUST be the sole detected lead!
        x[b, 2] = x[b, 0] + 500.0
        y[b, 2] = y[b, 0] + 500.0
        x[b, 3:] = x[b, 0] + 500.0
        y[b, 3:] = y[b, 0] + 500.0
      else:
        x[b, 2] = x[b, 0] + np.float32(c0 * 0.2)
        y[b, 2] = y[b, 0] + np.float32(s0 * 0.2)
      x[b, 1] = x[b, 0] + np.float32(c0 * s_behind)
      y[b, 1] = y[b, 0] + np.float32(s0 * s_behind)
      yaw[b, 1] = yaw[b, 0]
      speed[b, 1] = np.float32(4.25)
    elif lookahead_dist == 0.0:
      x[b, 2] = x[b, 0] + np.float32(c0 * 0.3)
      y[b, 2] = y[b, 0] + np.float32(s0 * 0.3)
    else:
      s_ahead = float(lookahead_dist) * 0.65
      x[b, 3] = x[b, 0] + np.float32(c0 * s_ahead)
      y[b, 3] = y[b, 0] + np.float32(s0 * s_ahead)
      yaw[b, 3] = yaw[b, 0]

  raw_cuda, raw_jax = _get_idm_raw_pair(num_pts, lookahead_dist)
  r_args = (
      jnp.asarray(x), jnp.asarray(y), jnp.asarray(length), jnp.asarray(width),
      jnp.asarray(yaw), jnp.asarray(speed), jnp.asarray(valid),
  )
  _assert_cuda_hlo_contains(raw_cuda, r_args, 'waymax_idm_lead_cuda')
  ld_c, lv_c = raw_cuda(*r_args)
  with _cuda_kernels_disabled():
    ld_j, lv_j = raw_jax(*r_args)

  ld_cn, ld_jn = np.asarray(ld_c), np.asarray(ld_j)
  lv_cn, lv_jn = np.asarray(lv_c), np.asarray(lv_j)

  np.testing.assert_array_equal(
      ld_cn >= 0.0,
      ld_jn >= 0.0,
      err_msg=f'Pruning mismatch for lookahead_dist={lookahead_dist}',
  )
  np.testing.assert_allclose(ld_cn, ld_jn, atol=1e-5, rtol=0.0)
  np.testing.assert_allclose(lv_cn, lv_jn, atol=1e-6, rtol=0.0)

  if lookahead_dist < 0.0:
    # Row 0 has ONLY j=1 behind ego in the negative corridor: MUST be detected!
    assert ld_cn[0, 0] >= 0.0, (
        f'Negative lookahead_dist={lookahead_dist} erroneously pruned partner behind ego!'
    )
    assert lv_cn[0, 0] == np.float32(4.25)


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-72] CUDA FP32 instruction semantics parity vs XLA GPU
# ---------------------------------------------------------------------------

_FP32_METRICS_CACHE: dict[str, tuple[Any, Any]] = {}


def _get_fp32_eval_pair() -> tuple[Any, Any, Any, Any]:
  if 'pair' not in _FP32_METRICS_CACHE:
    dyn = dynamics.InvertibleBicycleModel()
    pe = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=4,
            metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
            init_steps=2,
            precision_mode='algo_exact',
        ),
    )
    m_cuda, m_jax = _make_cuda_and_jax_jits(pe.metrics)
    e_cuda, e_jax = _make_cuda_and_jax_jits(
        lambda s: env.evaluate_expert_rollout(s, pe, dyn, rollout_num_steps=10)
    )
    _FP32_METRICS_CACHE['pair'] = (m_cuda, m_jax, e_cuda, e_jax)
  return _FP32_METRICS_CACHE['pair']


@forall(
    trials=16,
    ulp_offset=integers(-4, 4),
    base_spd=floats(2.0, 12.0, width=32),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug72_fp32_xla_instruction_parity(
    ulp_offset: int, base_spd: float, seed: int
) -> None:
  """[WAYMAXFX-BUG-72] Fused CUDA metrics must match XLA GPU FP32 semantics.

  Probes float32 trajectories hovering within +/-4 ULPs of kinematic
  infeasibility thresholds (10.4 + 1e-3, 0.3 + 1e-3), wrongway (3.5), off-route
  (5.0, 2.0), and arbitrary progression ratios, verifying near-0 ULP agreement
  and ZERO threshold boolean flips vs XLA GPU pure-JAX.
  """
  rng = np.random.default_rng(seed)
  B, N, T, P, M, L = 6, 4, 14, 32, 2, 16
  state = _make_state(B=B, N=N, T=T, P=P, M=M, L=L, seed=seed, timestep=4)

  sim_x = np.asarray(state.sim_trajectory.x).copy()
  sim_y = np.asarray(state.sim_trajectory.y).copy()
  sim_vx = np.asarray(state.sim_trajectory.vel_x).copy()
  sim_vy = np.asarray(state.sim_trajectory.vel_y).copy()
  sim_yaw = np.asarray(state.sim_trajectory.yaw).copy()
  log_x = np.asarray(state.log_trajectory.x).copy()
  log_y = np.asarray(state.log_trajectory.y).copy()
  sp_x = np.asarray(state.sdc_paths.x).copy()
  sp_y = np.asarray(state.sdc_paths.y).copy()
  sp_arc = np.asarray(state.sdc_paths.arc_length).copy()
  sp_on_route = np.asarray(state.sdc_paths.on_route).copy()

  def _nudge(val: np.float32, steps: int) -> np.float32:
    out = np.float32(val)
    direction = np.float32(np.inf if steps > 0 else -np.inf)
    for _ in range(abs(steps)):
      out = np.nextafter(out, direction)
    return out

  t0, t1 = 3, 4
  th = float(rng.uniform(-2.5, 2.5))
  c_t, s_t = math.cos(th), math.sin(th)
  v0 = np.float32(base_spd)

  # Row 0: |acc| hovering right on 10.4 + 1e-3 with dt=0.1 (reciprocal dt + sqrt.approx)
  target_dv = _nudge(np.float32((10.4 + 1e-3) * 0.1), ulp_offset)
  v1 = np.float32(v0 + target_dv)
  sim_vx[0, 0, t0] = np.float32(v0 * c_t)
  sim_vy[0, 0, t0] = np.float32(v0 * s_t)
  sim_yaw[0, 0, t0] = np.float32(th)
  sim_vx[0, 0, t1] = np.float32(v1 * c_t)
  sim_vy[0, 0, t1] = np.float32(v1 * s_t)
  sim_yaw[0, 0, t1] = np.float32(th)

  # Row 1: |steer| hovering right on 0.3 + 1e-3 (div.approx.f32 + non-FMA arc)
  arc_approx = float(v0) * 0.1
  dyaw_target = _nudge(np.float32((0.3 + 1e-3) * arc_approx), ulp_offset)
  th1 = th + float(dyaw_target)
  sim_vx[1, 0, t0] = np.float32(v0 * c_t)
  sim_vy[1, 0, t0] = np.float32(v0 * s_t)
  sim_yaw[1, 0, t0] = np.float32(th)
  sim_vx[1, 0, t1] = np.float32(v0 * math.cos(th1))
  sim_vy[1, 0, t1] = np.float32(v0 * math.sin(th1))
  sim_yaw[1, 0, t1] = np.float32(th1)

  # Row 2: sdc_wrongway hovering right on 3.5m (non-FMA dx^2+dy^2 + sqrt.approx.f32)
  # Diagonal offset so dx != 0 and dy != 0 (exposes FMA vs non-FMA rounding!)
  d_ww = _nudge(np.float32(3.5), ulp_offset)
  dx_ww = np.float32(d_ww * np.float32(0.6))
  dy_ww = np.float32(math.sqrt(max(0.0, float(d_ww) ** 2 - float(dx_ww) ** 2)))
  sp_x[2, :, :] = np.float32(10.0)
  sp_y[2, :, :] = np.float32(10.0)
  sim_x[2, 0, t1] = np.float32(np.float32(10.0) + dx_ww)
  sim_y[2, 0, t1] = np.float32(np.float32(10.0) + dy_ww)

  # Row 3: sdc_off_route absolute threshold d_on hovering right on 5.0m
  d_or5 = _nudge(np.float32(5.0), ulp_offset)
  dx_5 = np.float32(d_or5 * np.float32(0.8))
  dy_5 = np.float32(math.sqrt(max(0.0, float(d_or5) ** 2 - float(dx_5) ** 2)))
  sp_on_route[3, 0, 0] = True
  sp_on_route[3, 1, 0] = False
  sp_x[3, 0, :] = np.float32(20.0)
  sp_y[3, 0, :] = np.float32(20.0)
  sp_x[3, 1, :] = np.float32(500.0)
  sp_y[3, 1, :] = np.float32(500.0)
  sim_x[3, 0, t1] = np.float32(np.float32(20.0) + dx_5)
  sim_y[3, 0, t1] = np.float32(np.float32(20.0) + dy_5)

  # Row 4: sdc_off_route relative threshold (d_on - d_off) hovering right on 2.0m
  d_off = np.float32(rng.uniform(0.7, 2.1))
  d_on_rel = _nudge(np.float32(d_off + np.float32(2.0)), ulp_offset)
  sp_on_route[4, 0, 0] = True
  sp_on_route[4, 1, 0] = False
  sp_x[4, 0, :] = np.float32(30.0)
  sp_y[4, 0, :] = np.float32(30.0)
  sp_x[4, 1, :] = np.float32(30.0)
  sp_y[4, 1, :] = np.float32(30.0 + float(d_on_rel) + float(d_off))
  sim_x[4, 0, t1] = np.float32(30.0)
  sim_y[4, 0, t1] = np.float32(30.0 + float(d_on_rel))

  # Row 5: non-power-of-2 progression ratio & log_divergence diagonal distance
  arc_vals = np.linspace(0.3, 17.7, L, dtype=np.float32)
  sp_arc[5, 0, :] = arc_vals
  log_x[5, 0, t1] = np.float32(sim_x[5, 0, t1] + rng.uniform(-7.3, 7.3))
  log_y[5, 0, t1] = np.float32(sim_y[5, 0, t1] + rng.uniform(-7.3, 7.3))

  st_test = state.replace(
      sim_trajectory=state.sim_trajectory.replace(
          x=jnp.asarray(sim_x),
          y=jnp.asarray(sim_y),
          vel_x=jnp.asarray(sim_vx),
          vel_y=jnp.asarray(sim_vy),
          yaw=jnp.asarray(sim_yaw),
      ),
      log_trajectory=state.log_trajectory.replace(
          x=jnp.asarray(log_x),
          y=jnp.asarray(log_y),
      ),
      sdc_paths=state.sdc_paths.replace(
          x=jnp.asarray(sp_x),
          y=jnp.asarray(sp_y),
          arc_length=jnp.asarray(sp_arc),
          on_route=jnp.asarray(sp_on_route),
      ),
  )

  m_cuda_fn, m_jax_fn, e_cuda_fn, e_jax_fn = _get_fp32_eval_pair()
  _assert_cuda_hlo_contains(m_cuda_fn, (st_test,), 'waymax_metrics_all7_sdc_algo_cuda')
  _assert_pure_jax_hlo(m_jax_fn, (st_test,))

  m_c = m_cuda_fn(st_test)
  with _cuda_kernels_disabled():
    m_j = m_jax_fn(st_test)

  for name in _ALL7_METRICS:
    vc = np.asarray(m_c[name].value)
    vj = np.asarray(m_j[name].value)
    mc = np.asarray(m_c[name].valid)
    mj = np.asarray(m_j[name].valid)
    np.testing.assert_array_equal(mc, mj, err_msg=f'{name}.valid mismatch')
    if name in ('offroad', 'overlap', 'kinematic_infeasibility'):
      # Zero threshold boolean flips!
      np.testing.assert_array_equal(
          vc, vj, err_msg=f'Boolean threshold flip on {name}: cuda={vc} vs jax={vj}'
      )
    else:
      # Zero threshold flips (zero vs non-zero) on wrongway / off_route!
      if name in ('sdc_wrongway', 'sdc_off_route'):
        np.testing.assert_array_equal(
            vc > 0.0,
            vj > 0.0,
            err_msg=f'Threshold flip on {name}: cuda={vc} vs jax={vj}',
        )
      # Near-0 ULP match (<= 2 ULPs across XLA/PTX approx instructions).
      ulps = _ulp_diff_f32(vc, vj)
      assert int(np.max(ulps)) <= 2, (
          f'FP32 ULP drift on {name}: max_ulp={int(np.max(ulps))}, cuda={vc}, jax={vj}'
      )

  # Also verify whole-episode eval_expert_all7_cuda against XLA GPU pure-JAX lax.scan!
  _assert_cuda_hlo_contains(e_cuda_fn, (st_test,), 'waymax_eval_expert_all7_cuda')
  _assert_pure_jax_hlo(e_jax_fn, (st_test,))
  out_c = e_cuda_fn(st_test)
  with _cuda_kernels_disabled():
    out_j = e_jax_fn(st_test)

  for name in _ALL7_METRICS:
    vc = np.asarray(out_c.metrics[name].value)
    vj = np.asarray(out_j.metrics[name].value)
    np.testing.assert_array_equal(
        np.asarray(out_c.metrics[name].valid),
        np.asarray(out_j.metrics[name].valid),
    )
    if name in ('offroad', 'overlap', 'kinematic_infeasibility'):
      np.testing.assert_array_equal(vc, vj)
    else:
      np.testing.assert_allclose(vc, vj, atol=1e-5, rtol=0.0)
  np.testing.assert_allclose(
      np.asarray(out_c.final_sdc_x), np.asarray(out_j.final_sdc_x), atol=1e-5, rtol=0.0
  )
  np.testing.assert_allclose(
      np.asarray(out_c.final_sdc_y), np.asarray(out_j.final_sdc_y), atol=1e-5, rtol=0.0
  )


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-87] CUDA unpack_paths_kernel num_paths > 255 parity
# ---------------------------------------------------------------------------


@forall(
    trials=8,
    num_lanes=sampled_from((262, 270, 285)),
    num_paths=sampled_from((257, 260, 272)),
    pts_per_path=sampled_from((2, 4, 8)),
    batch_dims=sampled_from(((1,), (2,))),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug87_unpack_paths_gt_255(
    tmp_path: Path,
    num_lanes: int,
    num_paths: int,
    pts_per_path: int,
    batch_dims: tuple[int, ...],
    seed: int,
) -> None:
  """[WAYMAXFX-BUG-87] unpack_paths_kernel must unpack all path indices >= 256.

  With >= 262 lane features and num_paths > 255, verifies live GPU compact
  unpack (unpack_scenario_batch_cuda) writes every path slot up to num_paths - 1
  and matches BOTH CPU dense C decoding and pure-Python fallback bit-for-bit.
  """
  assert womd_scenario.HAS_C_SCENARIO_DECODER, 'C scenario decoder must be compiled'
  flat_b = math.prod(batch_dims)
  recs = [
      _make_many_lane_scenario_proto(
          seed=seed + i, num_lanes=num_lanes, pts_per_lane=max(2, pts_per_path)
      )
      for i in range(flat_b)
  ]
  tfrec_path = tmp_path / f'many_paths_{seed}_{num_lanes}_{num_paths}.tfrecord'
  tfrecord.write_tfrecord(str(tfrec_path), recs)

  max_rg = max(600, num_lanes * pts_per_path + 32)
  # 1) Live CUDA GPU compact unpack (iter_scenario_batches -> _iter_compact_gpu_batches)
  st_gpu, vc_gpu, _ = next(
      womd_scenario.iter_scenario_batches(
          str(tfrec_path),
          batch_dims=batch_dims,
          data_format='scenario_proto',
          max_num_objects=4,
          max_num_rg_points=max_rg,
          max_num_tls=1,
          include_sdc_paths=True,
          num_paths=num_paths,
          num_points_per_path=pts_per_path,
          num_workers=2,
      )
  )
  assert vc_gpu == flat_b
  assert st_gpu.sdc_paths is not None

  # Confirm the output actually resides on CUDA GPU!
  assert st_gpu.sdc_paths.x.devices().pop().platform == 'gpu'

  # 2) CPU dense C reference decoder
  cpu_dev = jax.devices('cpu')[0]
  st_cpu, vc_cpu, _ = next(
      womd_scenario._iter_dense_c_batches(
          [str(tfrec_path)],
          batch_shape=batch_dims,
          flat_b=flat_b,
          max_obj=4,
          max_rg=max_rg,
          max_tl=1,
          include_sdc_paths=True,
          num_paths=num_paths,
          pts_per_path=pts_per_path,
          pad_last_batch=True,
          drop_remainder=False,
          return_scenario_ids=False,
          max_scenarios=flat_b,
          num_workers=1,
          device=cpu_dev,
      )
  )
  assert vc_cpu == flat_b
  assert st_cpu.sdc_paths is not None

  # 3) Pure-Python reference decoder
  st_py, vc_py, _ = next(
      womd_scenario._iter_python_fallback_batches(
          [str(tfrec_path)],
          batch_shape=batch_dims,
          flat_b=flat_b,
          max_obj=4,
          max_rg=max_rg,
          max_tl=1,
          include_sdc_paths=True,
          num_paths=num_paths,
          pts_per_path=pts_per_path,
          pad_last_batch=True,
          drop_remainder=False,
          return_scenario_ids=False,
          max_scenarios=flat_b,
          device=cpu_dev,
      )
  )
  assert vc_py == flat_b
  assert st_py.sdc_paths is not None

  # Slots >= 256 MUST be populated (not silently truncated!).
  expected_valid_paths = min(num_paths, 1 + num_lanes)
  assert expected_valid_paths > 256
  gpu_valid = np.asarray(st_gpu.sdc_paths.valid)
  gpu_ids = np.asarray(st_gpu.sdc_paths.ids)
  assert np.all(gpu_valid[..., 256:expected_valid_paths, 0]), (
      'Paths at indices >= 256 were silently truncated by unpack_paths_kernel!'
  )
  assert np.all(gpu_ids[..., 256:expected_valid_paths, 0] >= 500)

  # Bit-for-bit parity against CPU dense C decoder & Python fallback on every path field!
  for field in ('x', 'y', 'z', 'ids', 'valid', 'arc_length', 'on_route'):
    g_arr = np.asarray(getattr(st_gpu.sdc_paths, field))
    c_arr = np.asarray(getattr(st_cpu.sdc_paths, field))
    p_arr = np.asarray(getattr(st_py.sdc_paths, field))
    if g_arr.dtype == np.float32:
      np.testing.assert_array_equal(g_arr, c_arr, err_msg=f'GPU vs CPU dense mismatch on {field}')
      np.testing.assert_allclose(g_arr, p_arr, atol=1e-5, rtol=0.0, err_msg=f'GPU vs Py mismatch on {field}')
    else:
      np.testing.assert_array_equal(g_arr, c_arr, err_msg=f'GPU vs CPU dense mismatch on {field}')
      np.testing.assert_array_equal(g_arr, p_arr, err_msg=f'GPU vs Py mismatch on {field}')


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-88] Unconditional __syncthreads() across empty cnt == 0 chunks
# ---------------------------------------------------------------------------

_BUG88_CACHE: dict[int, tuple[Any, Any, Any, Any]] = {}


@forall(
    trials=10,
    P=sampled_from((2048, 4096)),
    pattern=sampled_from((
        'empty_then_edges',
        'interleaved_empty',
        'chunk_boundary_edges',
        'all_empty',
        'empty_then_full_1024',
    )),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug88_eval_expert_and_rollout_empty_re_chunks(
    P: int, pattern: str, seed: int
) -> None:
  """[WAYMAXFX-BUG-88] Empty (cnt == 0) 1024-pt road-edge chunks must never race/deadlock.

  Exercises BOTH eval_expert_all7_kernel and eval_rollout_metrics_sdc_algo_kernel
  across P > 1024 roadgraphs with cnt == 0 chunks followed by active road-edge
  chunks (including full-1024 chunks), verifying deadlock-free, bit-exact parity
  with pure-JAX per-step evaluation across repeated launches.
  """
  rng = np.random.default_rng(seed)
  rollout_steps = 16
  B, N, T, init_steps = 8, 6, 26, 5
  state = _make_state(B=B, N=N, T=T, P=P, M=3, L=20, seed=seed, timestep=init_steps - 1)

  # Build adversarial roadgraph chunk layout where road edges only appear in
  # specific chunks AFTER >= 1 empty (cnt == 0) 1024-pt chunk!
  rg_x = np.zeros((B, P), dtype=np.float32)
  rg_y = np.zeros((B, P), dtype=np.float32)
  rg_z = np.zeros((B, P), dtype=np.float32)
  rg_dx = np.ones((B, P), dtype=np.float32)
  rg_dy = np.zeros((B, P), dtype=np.float32)
  rg_dz = np.zeros((B, P), dtype=np.float32)
  rg_ids = np.full((B, P), 10, dtype=np.int32)
  # Fill everything with valid non-road-edge lanes (type=2) or invalid slots -> cnt == 0!
  rg_types = np.full((B, P), 2, dtype=np.int32)
  rg_valid = rng.integers(0, 2, size=(B, P)).astype(np.bool_)

  def _place_edge_run(start: int, count: int, y_pos: float, dir_x: float, fid: int) -> None:
    end = min(P, start + count)
    n_pts = end - start
    if n_pts <= 0:
      return
    xs = np.linspace(-20.0, 120.0, n_pts, dtype=np.float32)
    rg_x[:, start:end] = xs
    rg_y[:, start:end] = np.float32(y_pos)
    rg_dx[:, start:end] = np.float32(dir_x)
    rg_dy[:, start:end] = np.float32(0.0)
    rg_ids[:, start:end] = fid
    rg_types[:, start:end] = 15
    rg_valid[:, start:end] = True

  # Position road edges close enough to SDC y ~ -4.5..0.5 that offroad toggles!
  edge_y = float(rng.uniform(-5.0, 1.0))
  if pattern == 'empty_then_edges':
    # Chunk 0..n-2 have cnt == 0; last chunk has the determining road edges!
    _place_edge_run(P - 512, 512, edge_y, 1.0, 501)
  elif pattern == 'interleaved_empty':
    # Chunk 0: edges far away; Chunk 1: cnt==0; Chunk 2 (or last): close edges!
    _place_edge_run(0, 64, -50.0, 1.0, 500)
    last_chunk = ((P - 1) // 1024) * 1024
    _place_edge_run(last_chunk + 16, 128, edge_y, 1.0, 502)
  elif pattern == 'chunk_boundary_edges':
    # Chunk 0: cnt==0; single road-edge points right at 1024-pt chunk boundaries!
    for idx_b in (1024, 2047, 2048, P - 1):
      if idx_b < P:
        _place_edge_run(idx_b, 1, edge_y, 1.0, 600 + idx_b)
  elif pattern == 'all_empty':
    # Every 1024-pt chunk has cnt == 0!
    pass
  elif pattern == 'empty_then_full_1024':
    # Chunk 0: cnt==0; Chunk 1: FULL 1024 road-edge points (kTileReCap exact limit!);
    # Chunk 2 (if present): cnt==0; Chunk 3 (if present): sparse edges!
    _place_edge_run(1024, 1024, edge_y, 1.0, 700)
    if P >= 4096:
      _place_edge_run(3072 + 12, 32, edge_y - 0.5, 1.0, 701)

  st_test = state.replace(
      roadgraph_points=datatypes.RoadgraphPoints(
          x=jnp.asarray(rg_x),
          y=jnp.asarray(rg_y),
          z=jnp.asarray(rg_z),
          dir_x=jnp.asarray(rg_dx),
          dir_y=jnp.asarray(rg_dy),
          dir_z=jnp.asarray(rg_dz),
          types=jnp.asarray(rg_types),
          ids=jnp.asarray(rg_ids),
          valid=jnp.asarray(rg_valid),
      )
  )

  if rollout_steps not in _BUG88_CACHE:
    dyn = dynamics.InvertibleBicycleModel()
    pe = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=N,
            metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
            init_steps=init_steps,
            precision_mode='algo_exact',
        ),
    )
    exp_cuda, exp_jax = _make_cuda_and_jax_jits(
        lambda s: env.evaluate_expert_rollout(s, pe, dyn, rollout_num_steps=rollout_steps)
    )
    rol_cuda, rol_jax = _make_cuda_and_jax_jits(
        lambda s: _rollout.evaluate_rollout_metrics(
            s, pe, start_step=init_steps, rollout_num_steps=rollout_steps
        )
    )
    _BUG88_CACHE[rollout_steps] = (exp_cuda, exp_jax, rol_cuda, rol_jax)

  exp_cuda, exp_jax, rol_cuda, rol_jax = _BUG88_CACHE[rollout_steps]
  _assert_cuda_hlo_contains(exp_cuda, (st_test,), 'waymax_eval_expert_all7_cuda')
  _assert_cuda_hlo_contains(rol_cuda, (st_test,), 'waymax_eval_rollout_metrics_sdc_algo_cuda')
  _assert_pure_jax_hlo(exp_jax, (st_test,))
  _assert_pure_jax_hlo(rol_jax, (st_test,))

  # Run twice to catch non-deterministic race conditions!
  out_exp_1 = exp_cuda(st_test)
  out_exp_2 = exp_cuda(st_test)
  out_rol_1 = rol_cuda(st_test)
  out_rol_2 = rol_cuda(st_test)
  with _cuda_kernels_disabled():
    ref_exp = exp_jax(st_test)
    ref_rol = rol_jax(st_test)

  for name in _ALL7_METRICS:
    e1 = np.asarray(out_exp_1.metrics[name].value)
    e2 = np.asarray(out_exp_2.metrics[name].value)
    er = np.asarray(ref_exp.metrics[name].value)
    np.testing.assert_array_equal(e1, e2, err_msg=f'Non-determinism in eval_expert {name}')
    np.testing.assert_array_equal(
        np.asarray(out_exp_1.metrics[name].valid),
        np.asarray(ref_exp.metrics[name].valid),
    )

    r1 = np.asarray(out_rol_1[name].value)
    r2 = np.asarray(out_rol_2[name].value)
    rr = np.asarray(ref_rol[name].value)
    np.testing.assert_array_equal(r1, r2, err_msg=f'Non-determinism in eval_rollout {name}')
    np.testing.assert_array_equal(
        np.asarray(out_rol_1[name].valid), np.asarray(ref_rol[name].valid)
    )

    if name in ('offroad', 'overlap', 'kinematic_infeasibility'):
      np.testing.assert_array_equal(e1, er, err_msg=f'eval_expert mismatch on {name}')
      np.testing.assert_array_equal(r1, rr, err_msg=f'eval_rollout mismatch on {name}')
    else:
      np.testing.assert_allclose(e1, er, atol=1e-5, rtol=0.0)
      np.testing.assert_allclose(r1, rr, atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-89] Concurrent multi-corner offroad & multi-warp overlap races
# ---------------------------------------------------------------------------

_BUG89_CACHE: dict[int, tuple[Any, Any, Any, Any]] = {}


@forall(
    trials=10,
    rollout_steps=sampled_from((24, 72)),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug89_concurrent_offroad_and_overlap_race_free(
    rollout_steps: int, seed: int
) -> None:
  """[WAYMAXFX-BUG-89] Concurrent corner offroad & multi-warp overlap hits must be race-free.

  Constructs trajectories spanning rollout_steps up to 72 (> 64, exercising both
  has0/has1 corner passes and multiple 32-bit words of s_ov_mask[4]) where:
    - 0, 1, 2, or all 4 SDC corners are simultaneously offroad at the same step s,
    - 0, 1, 2, 4, 8, or 16 non-SDC agents across ALL 8 warps simultaneously
      overlap the SDC at the same step s.
  Verifies deterministic, race-free bit-for-bit parity across repeated launches
  for BOTH eval_expert_all7_kernel and eval_rollout_metrics_sdc_algo_kernel.
  """
  rng = np.random.default_rng(seed)
  B, N, T, P, init_steps = 4, 18, 91, 128, 11
  state = _make_state(B=B, N=N, T=T, P=P, M=2, L=16, seed=seed, timestep=init_steps - 1)

  # Straight horizontal road edge along y = 0 pointing in +x direction:
  # Cross product cp = (qx - nx) * 0 - (qy - 0) * 1 = -qy.
  # So corners with qy < 0 have cp > 0 -> OFFROAD; corners with qy > 0 -> ONROAD!
  rg_x = np.broadcast_to(np.linspace(-20.0, 200.0, P, dtype=np.float32), (B, P)).copy()
  rg_y = np.zeros((B, P), dtype=np.float32)
  rg_z = np.zeros((B, P), dtype=np.float32)
  rg_dx = np.ones((B, P), dtype=np.float32)
  rg_dy = np.zeros((B, P), dtype=np.float32)
  rg_dz = np.zeros((B, P), dtype=np.float32)
  rg_ids = np.full((B, P), 1, dtype=np.int32)
  rg_types = np.full((B, P), 15, dtype=np.int32)
  rg_valid = np.ones((B, P), dtype=np.bool_)

  log_x = np.asarray(state.log_trajectory.x).copy()
  log_y = np.asarray(state.log_trajectory.y).copy()
  log_vx = np.asarray(state.log_trajectory.vel_x).copy()
  log_vy = np.asarray(state.log_trajectory.vel_y).copy()
  log_yaw = np.asarray(state.log_trajectory.yaw).copy()
  log_l = np.full((B, N, T), 4.0, dtype=np.float32)
  log_w = np.full((B, N, T), 2.0, dtype=np.float32)
  log_v = np.ones((B, N, T), dtype=np.bool_)

  # Move all non-SDC agents far away by default, then selectively pile up
  # multiple non-SDC agents across all 8 warps onto SDC at randomized timesteps!
  log_x[:, 1:, :] = 500.0
  log_y[:, 1:, :] = 500.0
  log_vx[:, 1:, :] = 0.0
  log_vy[:, 1:, :] = 0.0
  log_yaw[:, 1:, :] = 0.0

  # Constant-velocity SDC trajectory (so expert bicycle rollout tracks log_x/log_y tightly!)
  # with per-batch vertical offset choosing 0, 2, or 4 corners offroad, plus
  # per-step arbitrary sim_trajectory positions for eval_rollout_metrics!
  sim_x = log_x.copy()
  sim_y = log_y.copy()
  sim_vx = log_vx.copy()
  sim_vy = log_vy.copy()
  sim_yaw = log_yaw.copy()

  for b in range(B):
    # b=0: y=+3.0 (0 corners offroad); b=1: y=0.0 (2 corners offroad simultaneously);
    # b=2: y=-3.0 (all 4 corners offroad simultaneously); b=3: gentle diagonal crossing y=0
    y_base = (3.0, 0.0, -3.0, -1.5)[b]
    vy_b = 0.0 if b < 3 else 0.5
    vx_b = 2.0
    th_b = math.atan2(vy_b, vx_b)
    t_arr = np.arange(T, dtype=np.float32) * np.float32(0.1)
    log_x[b, 0, :] = 10.0 + vx_b * t_arr
    log_y[b, 0, :] = y_base + vy_b * t_arr
    log_vx[b, 0, :] = vx_b
    log_vy[b, 0, :] = vy_b
    log_yaw[b, 0, :] = th_b

    sim_x[b, 0, :] = log_x[b, 0, :]
    sim_vx[b, 0, :] = vx_b
    sim_vy[b, 0, :] = vy_b
    sim_yaw[b, 0, :] = th_b

    for s in range(rollout_steps):
      t = init_steps + s
      # For eval_rollout_metrics (arbitrary sim_trajectory), randomize exact corner-offroad count
      # at EVERY step s: 0 corners (y=+3), 1 corner (yaw=0.6, y=+1.6), 2 corners (y=0), 4 corners (y=-3)!
      mode_or = int(rng.integers(0, 4))
      if mode_or == 0:
        sim_y[b, 0, t] = np.float32(3.0)
        sim_yaw[b, 0, t] = np.float32(0.0)
      elif mode_or == 1:
        sim_y[b, 0, t] = np.float32(1.5)
        sim_yaw[b, 0, t] = np.float32(0.6)
      elif mode_or == 2:
        sim_y[b, 0, t] = np.float32(0.0)
        sim_yaw[b, 0, t] = np.float32(0.0)
      else:
        sim_y[b, 0, t] = np.float32(-3.0)
        sim_yaw[b, 0, t] = np.float32(0.0)

      # Pile up 0, 1, 2, 8, or 16 non-SDC agents spanning ALL 8 warps onto SDC!
      n_ov = int(rng.choice((0, 1, 2, 8, 16)))
      if n_ov > 0:
        # Choose agents spread across warps (j = 1..n_ov covers wid = 1..7 and wid = 0 via j=8,16).
        for j in range(1, min(N, 1 + n_ov)):
          log_x[b, j, t] = log_x[b, 0, t] + np.float32(rng.uniform(-0.3, 0.3))
          log_y[b, j, t] = log_y[b, 0, t] + np.float32(rng.uniform(-0.3, 0.3))
          sim_x[b, j, t] = sim_x[b, 0, t] + np.float32(rng.uniform(-0.3, 0.3))
          sim_y[b, j, t] = sim_y[b, 0, t] + np.float32(rng.uniform(-0.3, 0.3))

  st_test = state.replace(
      log_trajectory=_make_traj(
          x=log_x, y=log_y, vx=log_vx, vy=log_vy, yaw=log_yaw,
          length=log_l, width=log_w, valid=log_v,
      ),
      sim_trajectory=_make_traj(
          x=sim_x, y=sim_y, vx=sim_vx, vy=sim_vy, yaw=sim_yaw,
          length=log_l, width=log_w, valid=log_v,
      ),
      roadgraph_points=datatypes.RoadgraphPoints(
          x=jnp.asarray(rg_x), y=jnp.asarray(rg_y), z=jnp.asarray(rg_z),
          dir_x=jnp.asarray(rg_dx), dir_y=jnp.asarray(rg_dy), dir_z=jnp.asarray(rg_dz),
          types=jnp.asarray(rg_types), ids=jnp.asarray(rg_ids), valid=jnp.asarray(rg_valid),
      ),
  )

  if rollout_steps not in _BUG89_CACHE:
    dyn = dynamics.InvertibleBicycleModel()
    pe = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=N,
            metrics=config.MetricsConfig(metrics_to_run=_ALL7_METRICS),
            init_steps=init_steps,
            precision_mode='algo_exact',
        ),
    )
    exp_cuda, exp_jax = _make_cuda_and_jax_jits(
        lambda s: env.evaluate_expert_rollout(s, pe, dyn, rollout_num_steps=rollout_steps)
    )
    rol_cuda, rol_jax = _make_cuda_and_jax_jits(
        lambda s: _rollout.evaluate_rollout_metrics(
            s, pe, start_step=init_steps, rollout_num_steps=rollout_steps
        )
    )
    _BUG89_CACHE[rollout_steps] = (exp_cuda, exp_jax, rol_cuda, rol_jax)

  exp_cuda, exp_jax, rol_cuda, rol_jax = _BUG89_CACHE[rollout_steps]
  _assert_cuda_hlo_contains(exp_cuda, (st_test,), 'waymax_eval_expert_all7_cuda')
  _assert_cuda_hlo_contains(rol_cuda, (st_test,), 'waymax_eval_rollout_metrics_sdc_algo_cuda')
  _assert_pure_jax_hlo(exp_jax, (st_test,))
  _assert_pure_jax_hlo(rol_jax, (st_test,))

  with _cuda_kernels_disabled():
    ref_exp = exp_jax(st_test)
    ref_rol = rol_jax(st_test)

  # Repeat 3 GPU launches per trial to expose any shared-memory write race!
  for rep in range(3):
    out_exp = exp_cuda(st_test)
    out_rol = rol_cuda(st_test)
    for name in ('offroad', 'overlap'):
      np.testing.assert_array_equal(
          np.asarray(out_exp.metrics[name].value),
          np.asarray(ref_exp.metrics[name].value),
          err_msg=f'eval_expert {name} race/mismatch on rep={rep}',
      )
      np.testing.assert_array_equal(
          np.asarray(out_exp.metrics[name].valid),
          np.asarray(ref_exp.metrics[name].valid),
      )
      np.testing.assert_array_equal(
          np.asarray(out_rol[name].value),
          np.asarray(ref_rol[name].value),
          err_msg=f'eval_rollout {name} race/mismatch on rep={rep}',
      )
      np.testing.assert_array_equal(
          np.asarray(out_rol[name].valid),
          np.asarray(ref_rol[name].valid),
      )


# ---------------------------------------------------------------------------
# [WAYMAXFX-BUG-95] CUDA rg_topk_kernel adversarial keys & >2048-way tie-cap
# ---------------------------------------------------------------------------

_TOPK_CACHE: dict[int, tuple[Any, Any]] = {}

_TOPK_SHAPES = (
    (64, 1),
    (500, 100),
    (2048, 2000),
    (6000, 2000),
    (6000, 32),
    (6000, 2048),
)


@forall(
    trials=18,
    shape_pk=sampled_from(_TOPK_SHAPES),
    tie_closer_cnt=sampled_from((0, 7, 150)),
    seed=integers(0, 100_000),
)
def test_prop_gpu_bug95_rg_topk_adversarial_keys_and_tie_cap(
    shape_pk: tuple[int, int],
    tie_closer_cnt: int,
    seed: int,
) -> None:
  """[WAYMAXFX-BUG-95] CUDA rg_topk_kernel must match pure-JAX bit-for-bit on adversarial keys.

  Exercises every (P, K) shape across P <= 2048 and P > 2048 (up to K == 2048)
  across 6 simultaneous adversarial batch rows:
    row 0: >2048-way identical (0, 0) ties (3000+ tied points when P==6000) with
           optional strictly-closer points, exercising need_exact_tie_cap;
    row 1: all-invalid row (all +inf keys, >2048-way tie when P > 2048);
    row 2: -0.0 / +0.0, +inf / -inf, -NaN / +NaN / payload NaN mixed with invalid;
    row 3: ref_xy = (NaN, 0.0) (invalid +inf must sort strictly before valid NaN);
    row 4: ref_xy = (1e30, 1e30) (valid squared distance overflows to +inf);
    row 5: general randomized valid/invalid roadgraph with scattered ties & NaNs.
  """
  P, K = shape_pk
  rng = np.random.default_rng(seed)
  B = 6

  x = rng.uniform(-100.0, 100.0, size=(B, P)).astype(np.float32)
  y = rng.uniform(-100.0, 100.0, size=(B, P)).astype(np.float32)
  z = rng.uniform(-5.0, 5.0, size=(B, P)).astype(np.float32)
  dx = rng.uniform(-1.0, 1.0, size=(B, P)).astype(np.float32)
  dy = rng.uniform(-1.0, 1.0, size=(B, P)).astype(np.float32)
  dz = np.zeros((B, P), dtype=np.float32)
  types = rng.integers(0, 20, size=(B, P), dtype=np.int32)
  # Unique ascending ID per slot proves exact stable ascending-index tie-breaking!
  ids = np.broadcast_to(np.arange(P, dtype=np.int32), (B, P)).copy()
  valid = np.ones((B, P), dtype=np.bool_)
  ref_xy = rng.uniform(-20.0, 20.0, size=(B, 2)).astype(np.float32)

  # Row 0: massive tie at (0, 0) (> 2048 tied points whenever P == 6000!)
  ref_xy[0] = np.array([0.0, 0.0], dtype=np.float32)
  tie_n = min(P, max(3000, K + 100)) if P > 2048 else P
  x[0, :tie_n] = np.float32(0.0)
  y[0, :tie_n] = np.float32(0.0)
  # Optionally inject strictly closer points (ref_xy shifted to (10, 0), tied points at (15, 0))
  # so strict_lt_count > 0 AND need_exact_tie_cap == true simultaneously!
  n_lt = min(tie_closer_cnt, max(0, K - 1))
  if n_lt > 0 and tie_n > n_lt:
    ref_xy[0] = np.array([10.0, 0.0], dtype=np.float32)
    x[0, :tie_n] = np.float32(15.0)
    y[0, :tie_n] = np.float32(0.0)
    lt_indices = rng.choice(P, size=n_lt, replace=False)
    x[0, lt_indices] = np.float32(10.0) + rng.uniform(-1.0, 1.0, size=n_lt).astype(np.float32)
    y[0, lt_indices] = rng.uniform(-1.0, 1.0, size=n_lt).astype(np.float32)

  # Row 1: all-invalid row
  valid[1, :] = False

  # Row 2: adversarial IEEE-754 zoo: -0.0, +0.0, +inf, -inf, -NaN, +NaN, payload NaN, invalid
  ref_xy[2] = np.array([np.float32(-0.0), np.float32(0.0)], dtype=np.float32)
  payload_nan_pos = np.uint32(0x7FC01234).view(np.float32)
  payload_nan_neg = np.uint32(0xFFC05678).view(np.float32)
  special_x = np.array(
      [
          np.float32(-0.0),
          np.float32(0.0),
          np.float32(np.inf),
          np.float32(-np.inf),
          _NEG_NAN_F32,
          _POS_NAN_F32,
          payload_nan_pos,
          payload_nan_neg,
          np.float32(1.0),
          np.float32(-1.0),
      ],
      dtype=np.float32,
  )
  # Tile adversarial values across all P points, randomly marking ~20% invalid.
  x[2] = special_x[rng.integers(0, len(special_x), size=P)]
  y[2] = np.where(rng.integers(0, 2, size=P) == 0, np.float32(-0.0), np.float32(0.0))
  valid[2] = rng.uniform(0.0, 1.0, size=P) > 0.2

  # Row 3: ref_xy = (NaN, 0.0) -> all valid points produce NaN; invalid points have +inf!
  ref_xy[3] = np.array([_NEG_NAN_F32 if (seed & 1) else _POS_NAN_F32, np.float32(0.0)], dtype=np.float32)
  valid[3] = rng.uniform(0.0, 1.0, size=P) > 0.35

  # Row 4: ref_xy = (1e30, 1e30) -> finite valid points overflow d2 to +inf!
  ref_xy[4] = np.array([np.float32(1e30), np.float32(1e30)], dtype=np.float32)
  valid[4] = rng.uniform(0.0, 1.0, size=P) > 0.25
  # Also plant some NaNs in row 4 to ensure overflowed +inf still sorts before NaN!
  nan_slots = rng.choice(P, size=min(16, P // 4), replace=False)
  x[4, nan_slots] = _NEG_NAN_F32

  # Row 5: general random mix with discrete distance ties & scattered invalid/NaN slots
  x[5] = np.round(rng.uniform(-5.0, 5.0, size=P)).astype(np.float32)
  y[5] = np.round(rng.uniform(-5.0, 5.0, size=P)).astype(np.float32)
  valid[5] = rng.uniform(0.0, 1.0, size=P) > 0.15
  x[5, rng.choice(P, size=min(8, P // 4), replace=False)] = _POS_NAN_F32

  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(x), y=jnp.asarray(y), z=jnp.asarray(z),
      dir_x=jnp.asarray(dx), dir_y=jnp.asarray(dy), dir_z=jnp.asarray(dz),
      types=jnp.asarray(types), ids=jnp.asarray(ids), valid=jnp.asarray(valid),
  )
  ref_j = jnp.asarray(ref_xy)

  if K not in _TOPK_CACHE:
    _TOPK_CACHE[K] = _make_cuda_and_jax_jits(
        lambda r, q: datatypes.filter_topk_roadgraph_points(r, q, topk=K)
    )

  fn_cuda, fn_jax = _TOPK_CACHE[K]
  _assert_cuda_hlo_contains(fn_cuda, (rg, ref_j), 'waymax_rg_topk_cuda')
  _assert_pure_jax_hlo(fn_jax, (rg, ref_j))

  out_c = fn_cuda(rg, ref_j)
  with _cuda_kernels_disabled():
    out_j = fn_jax(rg, ref_j)

  # Bit-for-bit equality across ALL 9 fields (ids exact equality proves exact tie order!).
  for field in ('ids', 'types', 'valid', 'x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z'):
    ac = np.asarray(getattr(out_c, field))
    aj = np.asarray(getattr(out_j, field))
    if ac.dtype == np.float32:
      np.testing.assert_array_equal(
          np.isnan(ac), np.isnan(aj), err_msg=f'NaN mask mismatch on {field} (P={P}, K={K})'
      )
      non_nan = ~np.isnan(ac)
      np.testing.assert_array_equal(
          ac[non_nan].view(np.uint32),
          aj[non_nan].view(np.uint32),
          err_msg=f'Bitwise float32 mismatch on {field} (P={P}, K={K})',
      )
    else:
      np.testing.assert_array_equal(
          ac, aj, err_msg=f'Mismatch on {field} (P={P}, K={K})'
      )

  # Explicit structural invariants on adversarial rows:
  ids_c = np.asarray(out_c.ids)
  valid_c = np.asarray(out_c.valid)
  # Row 1 (all invalid): strictly ascending indices 0..K-1!
  np.testing.assert_array_equal(ids_c[1], np.arange(K, dtype=np.int32))
  # Row 3 (ref_xy = NaN): every invalid point (+inf) precedes every valid point (NaN)!
  n_inv_3 = int(np.sum(~valid[3]))
  expected_inv_prefix = min(K, n_inv_3)
  assert np.all(~valid_c[3, :expected_inv_prefix]), (
      'Invalid (+inf) points must strictly precede valid (NaN) points when ref_xy=NaN'
  )
  if expected_inv_prefix < K:
    assert np.all(valid_c[3, expected_inv_prefix:]), (
        'Remaining slots after all invalid (+inf) points must be valid (NaN) points'
    )
    # Valid NaN tail must be in strictly ascending original index order!
    tail_ids = ids_c[3, expected_inv_prefix:]
    assert np.all(tail_ids[:-1] < tail_ids[1:])

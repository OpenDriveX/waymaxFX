# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (https://github.com/waymo-research/waymax/blob/main/LICENSE).

"""Optional XLA FFI CUDA kernels for waymaxFX with transparent pure-JAX fallback.

Lazily loads ``libwaymax_cuda.so`` only when JAX's active backend is CUDA GPU.
Never initializes CUDA on CPU/TPU/ROCm, never imported by ``waymax.hardware``
or ``waymax.mode``, and automatically falls back to pure JAX under autodiff
(``jax.grad`` / ``jax.jvp`` / ``jax.vjp``).
"""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi

_LOCK = threading.RLock()
_INIT_DONE = False
_AVAILABLE = False
_LIB: Any = None

_TARGETS = (
    ('waymax_offroad_algo_cuda', 'WaymaxOffroadAlgoFfi'),
    ('waymax_argmin_math_cuda', 'WaymaxArgminMathFfi'),
    ('waymax_metrics_all7_sdc_algo_cuda', 'WaymaxMetricsAll7SdcAlgoFfi'),
    ('waymax_scatter_step_inplace_cuda', 'WaymaxScatterStepInplaceFfi'),
    ('waymax_idm_lead_cuda', 'WaymaxIdmLeadFfi'),
    ('waymax_project_traj_cuda', 'WaymaxProjectTrajFfi'),
    ('waymax_overlap_any_all_cuda', 'WaymaxOverlapAnyAllFfi'),
)


def _is_disabled_by_env() -> bool:
  val = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS', '').strip().lower()
  return val in ('1', 'true', 'yes', 'on')


def _is_cuda_backend() -> bool:
  if jax.default_backend() != 'gpu':
    return False
  try:
    dev = jax.devices()[0]
    pv = getattr(getattr(dev, 'client', None), 'platform_version', '')
    return isinstance(pv, str) and 'cuda' in pv.lower() and 'rocm' not in pv.lower()
  except Exception:  # noqa: BLE001
    return False


def is_available() -> bool:
  """Returns True iff CUDA FFI kernels are compiled, loaded, and registered."""
  global _INIT_DONE, _AVAILABLE, _LIB
  if _is_disabled_by_env():
    return False
  if not _is_cuda_backend():
    return False
  if _INIT_DONE:
    return _AVAILABLE
  with _LOCK:
    if _INIT_DONE:
      return _AVAILABLE
    _INIT_DONE = True
    so_path = Path(__file__).with_name('libwaymax_cuda.so')
    if not so_path.is_file():
      _AVAILABLE = False
      return False
    try:
      lib = ctypes.CDLL(str(so_path))
      for target_name, sym_name in _TARGETS:
        sym = getattr(lib, sym_name)
        ffi.register_ffi_target(
            target_name, ffi.pycapsule(sym), platform='CUDA'
        )
      _LIB = lib
      _AVAILABLE = True
    except Exception:  # noqa: BLE001
      _AVAILABLE = False
    return _AVAILABLE


def _is_ad_tracer(obj: Any) -> bool:
  if not isinstance(obj, jax.core.Tracer):
    return False
  tname = type(obj).__name__
  if (
      'JVP' in tname
      or 'Linearize' in tname
      or 'Grad' in tname
      or 'Tangent' in tname
  ):
    return True
  tr = getattr(obj, '_trace', None)
  if tr is not None:
    tr_name = type(tr).__name__
    if 'JVP' in tr_name or 'Linearize' in tr_name:
      return True
  for attr in ('val', 'primal'):
    inner = getattr(obj, attr, None)
    if inner is not None and inner is not obj and _is_ad_tracer(inner):
      return True
  return False


def _has_ad_tracer(arrays: tuple[Any, ...]) -> bool:
  """Returns True if any argument is traced for forward/reverse-mode autodiff."""
  return any(_is_ad_tracer(a) for a in arrays)


def can_use_cuda_ffi(*arrays: Any) -> bool:
  """Returns True iff CUDA FFI kernels are active and inputs are non-AD."""
  return is_available() and not _has_ad_tracer(arrays)


def _as_dtype(x: jax.Array, dtype: Any) -> jax.Array:
  return x if x.dtype == dtype else x.astype(dtype)


def offroad_algo_cuda(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    dir_x: jax.Array,
    dir_y: jax.Array,
    ids: jax.Array,
    types: jax.Array,
    valid: jax.Array,
    z_stretch: float = 2.0,
) -> jax.Array:
  """Exact upstream signed distance to nearest road edge via CUDA FFI."""
  is_available()
  call = ffi.ffi_call(
      'waymax_offroad_algo_cuda',
      jax.ShapeDtypeStruct(qx.shape, jnp.float32),
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(qx, jnp.float32),
      _as_dtype(qy, jnp.float32),
      _as_dtype(qz, jnp.float32),
      _as_dtype(p0x, jnp.float32),
      _as_dtype(p0y, jnp.float32),
      _as_dtype(p0z, jnp.float32),
      _as_dtype(dir_x, jnp.float32),
      _as_dtype(dir_y, jnp.float32),
      _as_dtype(ids, jnp.int32),
      _as_dtype(types, jnp.int32),
      _as_dtype(valid, jnp.bool_),
      z_stretch=np.float32(z_stretch),
  )


def argmin_math_cuda(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z_raw: jax.Array,
    ids: jax.Array,
    types: jax.Array,
    valid: jax.Array,
    z_stretch: float = 2.0,
) -> jax.Array:
  """Exact math_exact nearest road-edge segment/vertex index via CUDA FFI."""
  is_available()
  call = ffi.ffi_call(
      'waymax_argmin_math_cuda',
      jax.ShapeDtypeStruct(qx.shape, jnp.int32),
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(qx, jnp.float32),
      _as_dtype(qy, jnp.float32),
      _as_dtype(qz, jnp.float32),
      _as_dtype(p0x, jnp.float32),
      _as_dtype(p0y, jnp.float32),
      _as_dtype(p0z_raw, jnp.float32),
      _as_dtype(ids, jnp.int32),
      _as_dtype(types, jnp.int32),
      _as_dtype(valid, jnp.bool_),
      z_stretch=np.float32(z_stretch),
  )


def metrics_all7_sdc_algo_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_z: jax.Array,
    sim_vx: jax.Array,
    sim_vy: jax.Array,
    sim_yaw: jax.Array,
    sim_l: jax.Array,
    sim_w: jax.Array,
    sim_v: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_v: jax.Array,
    is_sdc: jax.Array,
    timestep: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
    init_steps: int = 1,
) -> tuple[jax.Array, ...]:
  """Fused single-kernel evaluation of all 7 standard SDC metrics (algo_exact)."""
  is_available()
  batch_shape = sim_x.shape[:-2]
  out_specs = tuple(
      jax.ShapeDtypeStruct(batch_shape, jnp.float32 if (i % 2 == 0) else jnp.bool_)
      for i in range(14)
  )
  ts_arr = _as_dtype(jnp.asarray(timestep), jnp.int32)
  call = ffi.ffi_call(
      'waymax_metrics_all7_sdc_algo_cuda',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(sim_x, jnp.float32),
      _as_dtype(sim_y, jnp.float32),
      _as_dtype(sim_z, jnp.float32),
      _as_dtype(sim_vx, jnp.float32),
      _as_dtype(sim_vy, jnp.float32),
      _as_dtype(sim_yaw, jnp.float32),
      _as_dtype(sim_l, jnp.float32),
      _as_dtype(sim_w, jnp.float32),
      _as_dtype(sim_v, jnp.bool_),
      _as_dtype(log_x, jnp.float32),
      _as_dtype(log_y, jnp.float32),
      _as_dtype(log_v, jnp.bool_),
      _as_dtype(is_sdc, jnp.bool_),
      ts_arr,
      _as_dtype(rg_x, jnp.float32),
      _as_dtype(rg_y, jnp.float32),
      _as_dtype(rg_z, jnp.float32),
      _as_dtype(rg_dx, jnp.float32),
      _as_dtype(rg_dy, jnp.float32),
      _as_dtype(rg_ids, jnp.int32),
      _as_dtype(rg_types, jnp.int32),
      _as_dtype(rg_valid, jnp.bool_),
      _as_dtype(sp_x, jnp.float32),
      _as_dtype(sp_y, jnp.float32),
      _as_dtype(sp_arc, jnp.float32),
      _as_dtype(sp_valid, jnp.bool_),
      _as_dtype(sp_on_route, jnp.bool_),
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
      init_steps=np.int32(init_steps),
  )


def scatter_step_inplace_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_z: jax.Array,
    sim_vx: jax.Array,
    sim_vy: jax.Array,
    sim_yaw: jax.Array,
    sim_v: jax.Array,
    sim_ts: jax.Array,
    sim_l: jax.Array,
    sim_w: jax.Array,
    sim_h: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_v: jax.Array,
    log_ts: jax.Array,
    upd_x: jax.Array,
    upd_y: jax.Array,
    upd_vx: jax.Array,
    upd_vy: jax.Array,
    upd_yaw: jax.Array,
    is_controlled: jax.Array,
    timestep: jax.Array,
    *,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """Fused 0-ULP in-place apply_trajectory_update_to_state via CUDA FFI."""
  is_available()
  out_specs = (
      jax.ShapeDtypeStruct(sim_x.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_y.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_z.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_vx.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_vy.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_yaw.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_v.shape, jnp.bool_),
      jax.ShapeDtypeStruct(sim_ts.shape, jnp.int32),
      jax.ShapeDtypeStruct(sim_l.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_w.shape, jnp.float32),
      jax.ShapeDtypeStruct(sim_h.shape, jnp.float32),
  )
  call = ffi.ffi_call(
      'waymax_scatter_step_inplace_cuda',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
      input_output_aliases={i: i for i in range(11)},
  )
  return call(
      _as_dtype(sim_x, jnp.float32),
      _as_dtype(sim_y, jnp.float32),
      _as_dtype(sim_z, jnp.float32),
      _as_dtype(sim_vx, jnp.float32),
      _as_dtype(sim_vy, jnp.float32),
      _as_dtype(sim_yaw, jnp.float32),
      _as_dtype(sim_v, jnp.bool_),
      _as_dtype(sim_ts, jnp.int32),
      _as_dtype(sim_l, jnp.float32),
      _as_dtype(sim_w, jnp.float32),
      _as_dtype(sim_h, jnp.float32),
      _as_dtype(log_x, jnp.float32),
      _as_dtype(log_y, jnp.float32),
      _as_dtype(log_vx, jnp.float32),
      _as_dtype(log_vy, jnp.float32),
      _as_dtype(log_yaw, jnp.float32),
      _as_dtype(log_v, jnp.bool_),
      _as_dtype(log_ts, jnp.int32),
      _as_dtype(upd_x, jnp.float32),
      _as_dtype(upd_y, jnp.float32),
      _as_dtype(upd_vx, jnp.float32),
      _as_dtype(upd_vy, jnp.float32),
      _as_dtype(upd_yaw, jnp.float32),
      _as_dtype(is_controlled, jnp.bool_),
      _as_dtype(jnp.asarray(timestep), jnp.int32),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def idm_lead_cuda(
    x: jax.Array,
    y: jax.Array,
    length: jax.Array,
    width: jax.Array,
    yaw: jax.Array,
    speed: jax.Array,
    valid: jax.Array,
    *,
    num_pts: int,
    lookahead_dist: float,
) -> tuple[jax.Array, jax.Array]:
  """Fused shared-memory IDM lead-vehicle headway SAT via CUDA FFI."""
  is_available()
  out_specs = (
      jax.ShapeDtypeStruct(x.shape, jnp.float32),
      jax.ShapeDtypeStruct(x.shape, jnp.float32),
  )
  call = ffi.ffi_call(
      'waymax_idm_lead_cuda',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(x, jnp.float32),
      _as_dtype(y, jnp.float32),
      _as_dtype(length, jnp.float32),
      _as_dtype(width, jnp.float32),
      _as_dtype(yaw, jnp.float32),
      _as_dtype(speed, jnp.float32),
      _as_dtype(valid, jnp.bool_),
      num_pts=np.int32(num_pts),
      lookahead_dist=np.float32(lookahead_dist),
  )


def project_traj_cuda(
    qx: jax.Array,
    qy: jax.Array,
    tx: jax.Array,
    ty: jax.Array,
    tyaw: jax.Array,
    tv: jax.Array,
    *,
    extrapolate_traj: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Warp-coalesced trajectory projection kernel for WaypointFollowingPolicy."""
  is_available()
  out_specs = (
      jax.ShapeDtypeStruct(qx.shape, jnp.float32),
      jax.ShapeDtypeStruct(qx.shape, jnp.float32),
      jax.ShapeDtypeStruct(qx.shape, jnp.float32),
      jax.ShapeDtypeStruct(qx.shape, jnp.bool_),
  )
  call = ffi.ffi_call(
      'waymax_project_traj_cuda',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(qx, jnp.float32),
      _as_dtype(qy, jnp.float32),
      _as_dtype(tx, jnp.float32),
      _as_dtype(ty, jnp.float32),
      _as_dtype(tyaw, jnp.float32),
      _as_dtype(tv, jnp.bool_),
      extrapolate_traj=np.int32(1 if extrapolate_traj else 0),
  )


def overlap_any_all_cuda(
    x: jax.Array,
    y: jax.Array,
    length: jax.Array,
    width: jax.Array,
    yaw: jax.Array,
    valid: jax.Array,
) -> jax.Array:
  """Shared-memory AABB-pruned all-pairs overlap indicator via CUDA FFI."""
  is_available()
  call = ffi.ffi_call(
      'waymax_overlap_any_all_cuda',
      jax.ShapeDtypeStruct(x.shape, jnp.bool_),
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  return call(
      _as_dtype(x, jnp.float32),
      _as_dtype(y, jnp.float32),
      _as_dtype(length, jnp.float32),
      _as_dtype(width, jnp.float32),
      _as_dtype(yaw, jnp.float32),
      _as_dtype(valid, jnp.bool_),
  )

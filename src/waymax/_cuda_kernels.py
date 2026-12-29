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
    ('waymax_metrics_sdc_subset_algo_cuda', 'WaymaxMetricsSdcSubsetAlgoFfi'),
    ('waymax_overlap_sdc_algo_cuda', 'WaymaxOverlapSdcAlgoFfi'),
    ('waymax_scatter_step_inplace_cuda', 'WaymaxScatterStepInplaceFfi'),
    ('waymax_idm_lead_cuda', 'WaymaxIdmLeadFfi'),
    ('waymax_project_traj_cuda', 'WaymaxProjectTrajFfi'),
    ('waymax_overlap_any_all_cuda', 'WaymaxOverlapAnyAllFfi'),
    ('waymax_unpack_scenario_batch_cuda', 'WaymaxUnpackScenarioBatchFfi'),
    ('waymax_reset_sim_traj_cuda', 'WaymaxResetSimTrajFfi'),
    ('waymax_bicycle_step_sdc_inplace_cuda', 'WaymaxBicycleStepSdcInplaceFfi'),
    ('waymax_state_step_sdc_inplace_cuda', 'WaymaxStateStepSdcInplaceFfi'),
    ('waymax_eval_expert_all7_cuda', 'WaymaxEvalExpertAll7Ffi'),
    ('waymax_eval_rollout_metrics_sdc_algo_cuda', 'WaymaxEvalRolloutMetricsSdcAlgoFfi'),
    ('waymax_rg_topk_cuda', 'WaymaxRgTopkCudaFfi'),
    ('waymax_reset_sim_traj_prefill_nonsdc_cuda', 'WaymaxResetSimTrajPrefillNonsdcFfi'),
    ('waymax_slice_window_cuda', 'WaymaxSliceWindowFfi'),
    ('waymax_rg_topk_sdc_cuda', 'WaymaxRgTopkSdcFfi'),
    ('waymax_bicycle_step_sdc_only_cuda', 'WaymaxBicycleStepSdcOnlyFfi'),
    ('waymax_state_step_sdc_only_cuda', 'WaymaxStateStepSdcOnlyFfi'),
    ('waymax_bicycle_step_compact_cuda', 'WaymaxBicycleStepCompactFfi'),
    ('waymax_state_step_compact_cuda', 'WaymaxStateStepCompactFfi'),
    ('waymax_slice_window_compact_cuda', 'WaymaxSliceWindowCompactFfi'),
    ('waymax_materialize_sim_compact_cuda', 'WaymaxMaterializeSimCompactFfi'),
    ('waymax_build_rg_grid_cuda', 'WaymaxBuildRgGridFfi'),
    ('waymax_rg_topk_grid_cuda', 'WaymaxRgTopkGridFfi'),
    ('waymax_rg_topk_grid_sdc_cuda', 'WaymaxRgTopkGridSdcFfi'),
    ('waymax_eval_rollout_metrics_compact_cuda', 'WaymaxEvalRolloutMetricsCompactFfi'),
)

_METRIC_NAME_TO_BIT: dict[str, int] = {
    'offroad': 1 << 0,
    'overlap': 1 << 1,
    'log_divergence': 1 << 2,
    'kinematic_infeasibility': 1 << 3,
    'sdc_wrongway': 1 << 4,
    'sdc_progression': 1 << 5,
    'sdc_off_route': 1 << 6,
}

_ROUTE_METRIC_MASK = (1 << 4) | (1 << 5) | (1 << 6)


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
      _bind_direct_symbols(lib)
      _LIB = lib
      _AVAILABLE = True
    except Exception:  # noqa: BLE001
      _AVAILABLE = False
    return _AVAILABLE


def _bind_direct_symbols(lib: Any) -> None:
  """Configures ctypes signatures for zero-overhead direct CUDA stream entrypoints."""
  c_vp, c_i32, c_i64, c_f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_float
  specs: tuple[tuple[str, int, tuple[Any, ...]], ...] = (
      ('WaymaxDirectBicycleStepSdc', 20, (c_i32,) * 4 + (c_f32,) * 3 + (c_i32,) * 2),
      ('WaymaxDirectStateStepSdc', 20, (c_i32,) * 5),
      ('WaymaxDirectSliceWindow', 9, (c_i32,) * 5),
      ('WaymaxDirectEvalRolloutMetricsSdc', 40, (c_i32,) * 9 + (c_f32,) * 3 + (c_i32,) * 2),
      ('WaymaxDirectStreamSync', 0, ()),
      ('WaymaxDirectBicycleStepSdcOnly', 15, (c_i32,) * 4 + (c_f32,) * 3 + (c_i32,) * 2),
      ('WaymaxDirectStateStepSdcOnly', 15, (c_i32,) * 5),
      ('WaymaxDirectGatherSdcXy', 4, (c_i32,) * 4),
      ('WaymaxDirectRgTopk', 19, (c_i32,) * 3),
      ('WaymaxDirectInitCompactSdc', 13, (c_i32,) * 5),
      ('WaymaxDirectBicycleStepCompact', 6, (c_i32,) * 5 + (c_f32,) * 3 + (c_i32,) * 2),
      ('WaymaxDirectStateStepCompact', 6, (c_i32,) * 6),
      ('WaymaxDirectSliceWindowCompact', 13, (c_i32,) * 7),
      ('WaymaxDirectSliceWindowCompactToHost', 13, (c_i64,) * 2 + (c_i32,) * 7),
      ('WaymaxDirectBuildRgGrid', 12, (c_i32,) * 5),
      ('WaymaxDirectRgTopkGrid', 24, (c_i32,) * 5),
      ('WaymaxDirectEvalRolloutMetricsCompact', 41, (c_i32,) * 10 + (c_f32,) * 3 + (c_i32,) * 2),
  )
  for name, n_ptrs, scalars in specs:
    fn = getattr(lib, name, None)
    if fn is not None:
      fn.argtypes = [c_i32, c_vp, *([c_vp] * n_ptrs), *scalars]
      fn.restype = c_i32

  explicit_specs: tuple[tuple[str, list[Any]], ...] = (
      ('WaymaxDirectAllocDevice', [c_i32, c_i64, ctypes.POINTER(c_vp)]),
      ('WaymaxDirectFreeDevice', [c_i32, c_vp]),
      ('WaymaxDirectCreateStream', [c_i32, ctypes.POINTER(c_vp)]),
      ('WaymaxDirectDestroyStream', [c_i32, c_vp]),
      ('WaymaxDirectMemcpyD2HAndSync', [c_i32, c_vp, c_vp, c_vp, c_i64]),
      (
          'WaymaxDirectRgTopkGridToHost',
          [
              c_i32, c_vp,
              *([c_vp] * 14),
              c_i32,
              *([c_vp] * 4),
              c_i64, c_i64,
              c_i32, c_i32, c_i32, c_i32, c_i32,
          ],
      ),
  )
  for name, argtypes in explicit_specs:
    fn = getattr(lib, name, None)
    if fn is not None:
      fn.argtypes = argtypes
      fn.restype = c_i32


def get_direct_lib() -> Any:
  """Returns the loaded ``libwaymax_cuda.so`` ctypes handle if available, else None."""
  return _LIB if is_available() else None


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


def _has_active_ad_trace() -> bool:
  """Returns True if any enclosing JAX trace is an AD (JVP/Linearize) trace."""
  try:
    from jax._src import core as _jcore

    tr = getattr(_jcore.trace_ctx, 'trace', None)
    depth = 0
    while tr is not None and depth < 32:
      tname = type(tr).__name__
      if 'JVP' in tname or 'Linearize' in tname or 'Grad' in tname:
        return True
      tr = getattr(tr, 'parent_trace', None)
      depth += 1
  except Exception:  # noqa: BLE001
    return False
  return False


def _has_ad_tracer(arrays: tuple[Any, ...]) -> bool:
  """Returns True if any argument or enclosing JAX trace is under autodiff."""
  return _has_active_ad_trace() or any(_is_ad_tracer(a) for a in arrays)


def can_use_cuda_ffi(*arrays: Any) -> bool:
  """Returns True iff CUDA FFI kernels are active and inputs are non-AD."""
  return is_available() and not _has_ad_tracer(arrays)


def _as_dtype(x: jax.Array, dtype: Any) -> jax.Array:
  return x if x.dtype == dtype else x.astype(dtype)


_SIM11_DTYPES = (jnp.float32,) * 6 + (jnp.bool_, jnp.int32) + (jnp.float32,) * 3
_LOG7_DTYPES = (jnp.float32,) * 5 + (jnp.bool_, jnp.int32)
_SIM9_DTYPES = (jnp.float32,) * 8 + (jnp.bool_,)
_RG8_DTYPES = (jnp.float32,) * 5 + (jnp.int32, jnp.int32, jnp.bool_)
_RG9_DTYPES = (jnp.float32,) * 6 + (jnp.int32, jnp.int32, jnp.bool_)
_SP5_DTYPES = (jnp.float32,) * 3 + (jnp.bool_, jnp.bool_)


def _specs(shape: tuple[int, ...], dtypes: tuple[Any, ...]) -> tuple[jax.ShapeDtypeStruct, ...]:
  return tuple(jax.ShapeDtypeStruct(shape, dt) for dt in dtypes)


def _metric14_specs(shape: tuple[int, ...]) -> tuple[jax.ShapeDtypeStruct, ...]:
  return tuple(
      jax.ShapeDtypeStruct(shape, jnp.float32 if (i % 2 == 0) else jnp.bool_)
      for i in range(14)
  )


def _dummy_sp5(
    batch_shape: tuple[int, ...],
    sp_x: jax.Array | None,
    sp_y: jax.Array | None,
    sp_arc: jax.Array | None,
    sp_valid: jax.Array | None,
    sp_on_route: jax.Array | None,
) -> tuple[bool, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
  if sp_x is not None:
    return True, (sp_x, sp_y, sp_arc, sp_valid, sp_on_route)  # type: ignore[return-value]
  z_f = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.float32)
  z_b = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.bool_)
  return False, (z_f, z_f, z_f, z_b, z_b)


def _call_ffi(
    target: str,
    out_specs: Any,
    args: tuple[Any, ...],
    dtypes: tuple[Any, ...],
    *,
    alias_count: int = 0,
    **attrs: Any,
) -> Any:
  is_available()
  kw: dict[str, Any] = {'has_side_effect': False, 'vmap_method': 'broadcast_all'}
  if alias_count:
    kw['input_output_aliases'] = {i: i for i in range(alias_count)}
  casted = (_as_dtype(a, dt) for a, dt in zip(args, dtypes, strict=True))
  return ffi.ffi_call(target, out_specs, **kw)(*casted, **attrs)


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
  return _call_ffi(
      'waymax_offroad_algo_cuda',
      jax.ShapeDtypeStruct(qx.shape, jnp.float32),
      (qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y, ids, types, valid),
      (jnp.float32,) * 8 + (jnp.int32, jnp.int32, jnp.bool_),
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
  return _call_ffi(
      'waymax_argmin_math_cuda',
      jax.ShapeDtypeStruct(qx.shape, jnp.int32),
      (qx, qy, qz, p0x, p0y, p0z_raw, ids, types, valid),
      (jnp.float32,) * 6 + (jnp.int32, jnp.int32, jnp.bool_),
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
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc, jnp.asarray(timestep),
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
  )
  dtypes = _SIM9_DTYPES + (jnp.float32, jnp.float32, jnp.bool_, jnp.bool_, jnp.int32) + _RG8_DTYPES + _SP5_DTYPES
  return _call_ffi(
      'waymax_metrics_all7_sdc_algo_cuda',
      _metric14_specs(sim_x.shape[:-2]),
      args,
      dtypes,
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
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_x, log_y, log_vx, log_vy, log_yaw, log_v, log_ts,
      upd_x, upd_y, upd_vx, upd_vy, upd_yaw, is_controlled, jnp.asarray(timestep),
  )
  dtypes = _SIM11_DTYPES + _LOG7_DTYPES + (jnp.float32,) * 5 + (jnp.bool_, jnp.int32)
  return _call_ffi(
      'waymax_scatter_step_inplace_cuda',
      _specs(sim_x.shape, _SIM11_DTYPES),
      args,
      dtypes,
      alias_count=11,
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
  return _call_ffi(
      'waymax_idm_lead_cuda',
      _specs(x.shape, (jnp.float32, jnp.float32)),
      (x, y, length, width, yaw, speed, valid),
      (jnp.float32,) * 6 + (jnp.bool_,),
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
  return _call_ffi(
      'waymax_project_traj_cuda',
      _specs(qx.shape, (jnp.float32, jnp.float32, jnp.float32, jnp.bool_)),
      (qx, qy, tx, ty, tyaw, tv),
      (jnp.float32,) * 5 + (jnp.bool_,),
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
  return _call_ffi(
      'waymax_overlap_any_all_cuda',
      jax.ShapeDtypeStruct(x.shape, jnp.bool_),
      (x, y, length, width, yaw, valid),
      (jnp.float32,) * 5 + (jnp.bool_,),
  )


def unpack_scenario_batch_cuda(
    slab_f32: jax.Array,
    slab_i32: jax.Array,
    slab_u8: jax.Array,
    *,
    batch_shape: tuple[int, ...],
    max_obj: int,
    max_rg: int,
    max_tl: int,
    num_paths: int,
    pts_per_path: int,
) -> tuple[jax.Array, ...]:
  """Unpacks compact WOMD Scenario slabs into 39 dense SimulatorState arrays."""
  flat_b = int(np.prod(batch_shape)) if batch_shape else 1
  out_specs = (
      *_specs((*batch_shape, max_obj, 91), (jnp.float32,) * 9 + (jnp.bool_, jnp.int32)),
      *_specs((*batch_shape, max_obj), (jnp.int32, jnp.int32) + (jnp.bool_,) * 4),
      *_specs((*batch_shape, max_rg), _RG9_DTYPES),
      *_specs((*batch_shape, max_tl, 91), (jnp.float32,) * 3 + (jnp.int32, jnp.int32, jnp.bool_)),
      *_specs((*batch_shape, num_paths, pts_per_path), (jnp.float32,) * 3 + (jnp.int32, jnp.bool_, jnp.float32)),
      jax.ShapeDtypeStruct((*batch_shape, num_paths, 1), jnp.bool_),
  )
  return _call_ffi(
      'waymax_unpack_scenario_batch_cuda',
      out_specs,
      (slab_f32, slab_i32, slab_u8),
      (jnp.float32, jnp.int32, jnp.uint8),
      B=np.int32(flat_b),
      max_obj=np.int32(max_obj),
      max_rg=np.int32(max_rg),
      max_tl=np.int32(max_tl),
      num_paths=np.int32(num_paths),
      pts_per_path=np.int32(pts_per_path),
  )


def reset_sim_traj_cuda(
    lx: jax.Array,
    ly: jax.Array,
    lz: jax.Array,
    lvx: jax.Array,
    lvy: jax.Array,
    lyaw: jax.Array,
    lv: jax.Array,
    lts: jax.Array,
    ll: jax.Array,
    lw: jax.Array,
    lh: jax.Array,
    *,
    init_steps: int,
    zero_fill: bool = False,
) -> tuple[jax.Array, ...]:
  """Fused 1-pass sim_trajectory initialization/reset via CUDA FFI."""
  return _call_ffi(
      'waymax_reset_sim_traj_cuda',
      _specs(lx.shape, _SIM11_DTYPES),
      (lx, ly, lz, lvx, lvy, lyaw, lv, lts, ll, lw, lh),
      _SIM11_DTYPES,
      init_steps=np.int32(init_steps),
      zero_fill=np.int32(1 if zero_fill else 0),
  )


def bicycle_step_sdc_inplace_cuda(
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
    act_data: jax.Array,
    is_sdc: jax.Array,
    timestep: jax.Array,
    *,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """Fused SDC InvertibleBicycleModel compute_update + in-place scatter."""
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_x, log_y, log_vx, log_vy, log_yaw, log_v, log_ts,
      act_data, is_sdc, jnp.asarray(timestep),
  )
  return _call_ffi(
      'waymax_bicycle_step_sdc_inplace_cuda',
      _specs(sim_x.shape, _SIM11_DTYPES),
      args,
      _SIM11_DTYPES + _LOG7_DTYPES + (jnp.float32, jnp.bool_, jnp.int32),
      alias_count=11,
      dt=np.float32(dt),
      max_accel=np.float32(max_accel),
      max_steering=np.float32(max_steering),
      normalize_actions=np.int32(1 if normalize_actions else 0),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def eval_expert_all7_cuda(
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_v: jax.Array,
    is_sdc: jax.Array,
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
    *,
    init_steps: int,
    rollout_steps: int,
    allow_injection: bool,
    dyn_dt: float,
    dyn_max_accel: float,
    dyn_max_steering: float,
    dyn_normalize_actions: bool,
    kim_dt: float,
    kim_max_acc: float,
    kim_max_steer: float,
) -> tuple[jax.Array, ...]:
  """Whole-episode fused expert bicycle rollout + all 7 standard SDC metrics."""
  batch_shape = log_x.shape[:-2]
  # Keep rollout_steps trailing in the FFI output so vmap(evaluate_expert_rollout)
  # with vmap_method='broadcast_all' maps the leading axis cleanly and device
  # writes are coalesced across steps; moveaxis restores (rollout_steps, *batch).
  out_specs = (
      *_metric14_specs((*batch_shape, rollout_steps)),
      *_specs(batch_shape, (jnp.float32,) * 6 + (jnp.bool_,)),
  )
  args = (
      log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v, is_sdc,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
  )
  raw = _call_ffi(
      'waymax_eval_expert_all7_cuda',
      out_specs,
      args,
      _SIM9_DTYPES + (jnp.bool_,) + _RG8_DTYPES + _SP5_DTYPES,
      init_steps=np.int32(init_steps),
      rollout_steps=np.int32(rollout_steps),
      allow_injection=np.int32(1 if allow_injection else 0),
      dyn_dt=np.float32(dyn_dt),
      dyn_max_accel=np.float32(dyn_max_accel),
      dyn_max_steering=np.float32(dyn_max_steering),
      dyn_norm=np.int32(1 if dyn_normalize_actions else 0),
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
  )
  return tuple(jnp.moveaxis(o, -1, 0) for o in raw[:14]) + raw[14:]


def metrics_sdc_subset_algo_cuda(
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
    sp_x: jax.Array | None,
    sp_y: jax.Array | None,
    sp_arc: jax.Array | None,
    sp_valid: jax.Array | None,
    sp_on_route: jax.Array | None,
    *,
    metric_mask: int,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
    init_steps: int = 1,
) -> tuple[jax.Array, ...]:
  """Fused single-kernel evaluation of any bitmask subset of the 7 standard SDC metrics."""
  batch_shape = sim_x.shape[:-2]
  has_sp, sp_args = _dummy_sp5(batch_shape, sp_x, sp_y, sp_arc, sp_valid, sp_on_route)
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc, jnp.asarray(timestep),
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      *sp_args,
  )
  dtypes = _SIM9_DTYPES + (jnp.float32, jnp.float32, jnp.bool_, jnp.bool_, jnp.int32) + _RG8_DTYPES + _SP5_DTYPES
  return _call_ffi(
      'waymax_metrics_sdc_subset_algo_cuda',
      _metric14_specs(batch_shape),
      args,
      dtypes,
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
      init_steps=np.int32(init_steps),
      metric_mask=np.int32(metric_mask),
      has_sdc_paths=np.int32(1 if has_sp else 0),
  )


def overlap_sdc_algo_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_l: jax.Array,
    sim_w: jax.Array,
    sim_yaw: jax.Array,
    sim_v: jax.Array,
    is_sdc: jax.Array,
    timestep: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """1-warp-per-scenario exact 4-corner SDC overlap check via CUDA FFI."""
  return _call_ffi(
      'waymax_overlap_sdc_algo_cuda',
      _specs(sim_x.shape[:-2], (jnp.float32, jnp.bool_)),
      (sim_x, sim_y, sim_l, sim_w, sim_yaw, sim_v, is_sdc, jnp.asarray(timestep)),
      (jnp.float32,) * 5 + (jnp.bool_, jnp.bool_, jnp.int32),
  )


def state_step_sdc_inplace_cuda(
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
    act_data: jax.Array,
    is_sdc: jax.Array,
    timestep: jax.Array,
    *,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """Fused SDC StateDynamics step + in-place scatter via CUDA FFI."""
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_x, log_y, log_vx, log_vy, log_yaw, log_v, log_ts,
      act_data, is_sdc, jnp.asarray(timestep),
  )
  return _call_ffi(
      'waymax_state_step_sdc_inplace_cuda',
      _specs(sim_x.shape, _SIM11_DTYPES),
      args,
      _SIM11_DTYPES + _LOG7_DTYPES + (jnp.float32, jnp.bool_, jnp.int32),
      alias_count=11,
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def eval_rollout_metrics_sdc_algo_cuda(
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
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array | None,
    sp_y: jax.Array | None,
    sp_arc: jax.Array | None,
    sp_valid: jax.Array | None,
    sp_on_route: jax.Array | None,
    *,
    start_step: int,
    rollout_steps: int,
    init_steps: int,
    metric_mask: int,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
) -> tuple[jax.Array, ...]:
  """Model-agnostic whole-episode fused SDC metrics over ``sim_trajectory``."""
  batch_shape = sim_x.shape[:-2]
  has_sp, sp_args = _dummy_sp5(batch_shape, sp_x, sp_y, sp_arc, sp_valid, sp_on_route)
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      *sp_args,
  )
  dtypes = _SIM9_DTYPES + (jnp.float32, jnp.float32, jnp.bool_, jnp.bool_) + _RG8_DTYPES + _SP5_DTYPES
  raw = _call_ffi(
      'waymax_eval_rollout_metrics_sdc_algo_cuda',
      _metric14_specs((*batch_shape, rollout_steps)),
      args,
      dtypes,
      start_step=np.int32(start_step),
      rollout_steps=np.int32(rollout_steps),
      init_steps=np.int32(init_steps),
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
      metric_mask=np.int32(metric_mask),
      has_sdc_paths=np.int32(1 if has_sp else 0),
  )
  return tuple(jnp.moveaxis(o, -1, 0) for o in raw)


def rg_topk_cuda(
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_dz: jax.Array,
    rg_types: jax.Array,
    rg_ids: jax.Array,
    rg_valid: jax.Array,
    ref_xy: jax.Array,
    *,
    topk: int,
) -> tuple[jax.Array, ...]:
  """Exact stable top-k closest roadgraph selection + 9-field gather via NVIDIA CUB."""
  return _call_ffi(
      'waymax_rg_topk_cuda',
      _specs((*rg_x.shape[:-1], int(topk)), _RG9_DTYPES),
      (rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid, ref_xy),
      _RG9_DTYPES + (jnp.float32,),
      topk=np.int32(topk),
  )


def reset_sim_traj_prefill_nonsdc_cuda(
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_v: jax.Array,
    log_ts: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_h: jax.Array,
    is_sdc: jax.Array,
    *,
    init_steps: int,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """1-pass coalesced reset prefilling deterministic non-SDC trajectories + sdc_idx."""
  out_specs = (*_specs(log_x.shape, _SIM11_DTYPES), jax.ShapeDtypeStruct(log_x.shape[:-2], jnp.int32))
  return _call_ffi(
      'waymax_reset_sim_traj_prefill_nonsdc_cuda',
      out_specs,
      (log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_v, log_ts, log_l, log_w, log_h, is_sdc),
      _SIM11_DTYPES + (jnp.bool_,),
      init_steps=np.int32(init_steps),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def slice_window_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_yaw: jax.Array,
    sim_vx: jax.Array,
    sim_vy: jax.Array,
    sim_l: jax.Array,
    sim_v: jax.Array,
    w_start: jax.Array,
    *,
    hist_len: int,
) -> tuple[jax.Array, jax.Array]:
  """Coalesced history-window extraction [B, 6, N, H] + [B, N, H] via CUDA FFI."""
  batch_shape, num_objects, h = sim_x.shape[:-2], sim_x.shape[-2], int(hist_len)
  out_specs = (
      jax.ShapeDtypeStruct((*batch_shape, 6, num_objects, h), jnp.float32),
      jax.ShapeDtypeStruct((*batch_shape, num_objects, h), jnp.bool_),
  )
  return _call_ffi(
      'waymax_slice_window_cuda',
      out_specs,
      (sim_x, sim_y, sim_yaw, sim_vx, sim_vy, sim_l, sim_v, jnp.asarray(w_start)),
      (jnp.float32,) * 6 + (jnp.bool_, jnp.int32),
      H=np.int32(h),
  )


def rg_topk_sdc_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_dz: jax.Array,
    rg_types: jax.Array,
    rg_ids: jax.Array,
    rg_valid: jax.Array,
    *,
    topk: int,
) -> tuple[jax.Array, ...]:
  """Fused SDC xy gather + exact top-k roadgraph selection + 9-field gather via CUDA FFI."""
  return _call_ffi(
      'waymax_rg_topk_sdc_cuda',
      _specs((*rg_x.shape[:-1], int(topk)), _RG9_DTYPES),
      (sim_x, sim_y, sdc_idx, jnp.asarray(t_cur), rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid),
      (jnp.float32, jnp.float32, jnp.int32, jnp.int32) + _RG9_DTYPES,
      topk=np.int32(topk),
  )


def bicycle_step_sdc_only_cuda(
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
    log_v: jax.Array,
    log_ts: jax.Array,
    act_data: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    *,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """1-thread-per-scenario in-place SDC-only InvertibleBicycleModel step via CUDA FFI."""
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_v, log_ts, act_data, sdc_idx, jnp.asarray(t_cur),
  )
  return _call_ffi(
      'waymax_bicycle_step_sdc_only_cuda',
      _specs(sim_x.shape, _SIM11_DTYPES),
      args,
      _SIM11_DTYPES + (jnp.bool_, jnp.int32, jnp.float32, jnp.int32, jnp.int32),
      alias_count=11,
      dt=np.float32(dt),
      max_accel=np.float32(max_accel),
      max_steering=np.float32(max_steering),
      normalize_actions=np.int32(1 if normalize_actions else 0),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def state_step_sdc_only_cuda(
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
    log_v: jax.Array,
    log_ts: jax.Array,
    act_data: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    *,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """1-thread-per-scenario in-place SDC-only StateDynamics step via CUDA FFI."""
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_v, log_ts, act_data, sdc_idx, jnp.asarray(t_cur),
  )
  return _call_ffi(
      'waymax_state_step_sdc_only_cuda',
      _specs(sim_x.shape, _SIM11_DTYPES),
      args,
      _SIM11_DTYPES + (jnp.bool_, jnp.int32, jnp.float32, jnp.int32, jnp.int32),
      alias_count=11,
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def bicycle_step_compact_cuda(
    sdc_f32: jax.Array,
    sdc_v: jax.Array,
    log_v: jax.Array,
    act_data: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    *,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
) -> tuple[jax.Array, jax.Array]:
  """Compact in-place SDC InvertibleBicycleModel step via CUDA FFI (2 tiny buffers)."""
  out_specs = (
      jax.ShapeDtypeStruct(sdc_f32.shape, jnp.float32),
      jax.ShapeDtypeStruct(sdc_v.shape, jnp.bool_),
  )
  return _call_ffi(
      'waymax_bicycle_step_compact_cuda',
      out_specs,
      (sdc_f32, sdc_v, log_v, act_data, sdc_idx, jnp.asarray(t_cur)),
      (jnp.float32, jnp.bool_, jnp.bool_, jnp.float32, jnp.int32, jnp.int32),
      alias_count=2,
      dt=np.float32(dt),
      max_accel=np.float32(max_accel),
      max_steering=np.float32(max_steering),
      normalize_actions=np.int32(1 if normalize_actions else 0),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def state_step_compact_cuda(
    sdc_f32: jax.Array,
    sdc_v: jax.Array,
    log_v: jax.Array,
    act_data: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    *,
    allow_injection: bool,
) -> tuple[jax.Array, jax.Array]:
  """Compact in-place SDC StateDynamics step via CUDA FFI (2 tiny buffers)."""
  out_specs = (
      jax.ShapeDtypeStruct(sdc_f32.shape, jnp.float32),
      jax.ShapeDtypeStruct(sdc_v.shape, jnp.bool_),
  )
  return _call_ffi(
      'waymax_state_step_compact_cuda',
      out_specs,
      (sdc_f32, sdc_v, log_v, act_data, sdc_idx, jnp.asarray(t_cur)),
      (jnp.float32, jnp.bool_, jnp.bool_, jnp.float32, jnp.int32, jnp.int32),
      alias_count=2,
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def slice_window_compact_cuda(
    sdc_f32: jax.Array,
    sdc_v: jax.Array,
    sdc_idx: jax.Array,
    non_sdc_first_inv: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_yaw: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_l: jax.Array,
    log_v: jax.Array,
    w_start: jax.Array,
    *,
    hist_len: int,
    init_steps: int,
    allow_injection: bool,
) -> tuple[jax.Array, jax.Array]:
  """Coalesced compact history-window extraction [B, 6, N, H] + [B, N, H] via CUDA FFI."""
  batch_shape, num_objects, h = log_x.shape[:-2], log_x.shape[-2], int(hist_len)
  out_specs = (
      jax.ShapeDtypeStruct((*batch_shape, 6, num_objects, h), jnp.float32),
      jax.ShapeDtypeStruct((*batch_shape, num_objects, h), jnp.bool_),
  )
  return _call_ffi(
      'waymax_slice_window_compact_cuda',
      out_specs,
      (
          sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
          log_x, log_y, log_yaw, log_vx, log_vy, log_l, log_v,
          jnp.asarray(w_start),
      ),
      (jnp.float32, jnp.bool_, jnp.int32, jnp.int32)
      + (jnp.float32,) * 6
      + (jnp.bool_, jnp.int32),
      H=np.int32(h),
      init_steps=np.int32(init_steps),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def materialize_sim_compact_cuda(
    sdc_f32: jax.Array,
    sdc_v: jax.Array,
    sdc_idx: jax.Array,
    non_sdc_first_inv: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_v: jax.Array,
    log_ts: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_h: jax.Array,
    t_cur: jax.Array,
    *,
    init_steps: int,
    allow_injection: bool,
) -> tuple[jax.Array, ...]:
  """Lazily materializes full 11-array sim_trajectory from compact SDC buffers."""
  return _call_ffi(
      'waymax_materialize_sim_compact_cuda',
      _specs(log_x.shape, _SIM11_DTYPES),
      (
          sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
          log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_v, log_ts,
          log_l, log_w, log_h, jnp.asarray(t_cur),
      ),
      (jnp.float32, jnp.bool_, jnp.int32, jnp.int32) + _SIM11_DTYPES + (jnp.int32,),
      init_steps=np.int32(init_steps),
      allow_injection=np.int32(1 if allow_injection else 0),
  )


def build_rg_grid_cuda(
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sdc_f32: jax.Array,
    sdc_idx: jax.Array,
    *,
    init_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds exact 2-bucket 32x32+OOB+NaN spatial roadgraph grid via CUDA FFI."""
  batch_shape, p_pts = rg_x.shape[:-1], int(rg_x.shape[-1])
  out_specs = (
      jax.ShapeDtypeStruct((*batch_shape, p_pts, 4), jnp.float32),
      jax.ShapeDtypeStruct((*batch_shape, 2, 1027), jnp.int32),
      jax.ShapeDtypeStruct((*batch_shape, 2), jnp.float32),
  )
  return _call_ffi(
      'waymax_build_rg_grid_cuda',
      out_specs,
      (rg_x, rg_y, rg_z, rg_types, rg_valid, sdc_f32, sdc_idx),
      (jnp.float32, jnp.float32, jnp.float32, jnp.int32, jnp.bool_, jnp.float32, jnp.int32),
      init_steps=np.int32(init_steps),
  )


def rg_topk_grid_cuda(
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_dz: jax.Array,
    rg_types: jax.Array,
    rg_ids: jax.Array,
    rg_valid: jax.Array,
    grid_pts: jax.Array,
    grid_offs: jax.Array,
    grid_meta: jax.Array,
    ref_xy: jax.Array,
    *,
    topk: int,
) -> tuple[jax.Array, ...]:
  """Certified-exact 2D-grid top-k roadgraph selection with custom ref_xy."""
  return _call_ffi(
      'waymax_rg_topk_grid_cuda',
      _specs((*rg_x.shape[:-1], int(topk)), _RG9_DTYPES),
      (
          rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid,
          grid_pts, grid_offs, grid_meta, ref_xy,
      ),
      _RG9_DTYPES + (jnp.float32, jnp.int32, jnp.float32, jnp.float32),
      topk=np.int32(topk),
  )


def rg_topk_grid_sdc_cuda(
    sdc_f32: jax.Array,
    sdc_idx: jax.Array,
    t_cur: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_dz: jax.Array,
    rg_types: jax.Array,
    rg_ids: jax.Array,
    rg_valid: jax.Array,
    grid_pts: jax.Array,
    grid_offs: jax.Array,
    grid_meta: jax.Array,
    *,
    topk: int,
) -> tuple[jax.Array, ...]:
  """Certified-exact 2D-grid top-k roadgraph selection around compact SDC position."""
  return _call_ffi(
      'waymax_rg_topk_grid_sdc_cuda',
      _specs((*rg_x.shape[:-1], int(topk)), _RG9_DTYPES),
      (
          sdc_f32, sdc_idx, jnp.asarray(t_cur),
          rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid,
          grid_pts, grid_offs, grid_meta,
      ),
      (jnp.float32, jnp.int32, jnp.int32)
      + _RG9_DTYPES
      + (jnp.float32, jnp.int32, jnp.float32),
      topk=np.int32(topk),
  )


def eval_rollout_metrics_compact_cuda(
    sdc_f32: jax.Array,
    sdc_v: jax.Array,
    sdc_idx: jax.Array,
    non_sdc_first_inv: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_yaw: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_v: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    grid_pts: jax.Array | None,
    grid_offs: jax.Array | None,
    grid_meta: jax.Array | None,
    sp_x: jax.Array | None,
    sp_y: jax.Array | None,
    sp_arc: jax.Array | None,
    sp_valid: jax.Array | None,
    sp_on_route: jax.Array | None,
    *,
    start_step: int,
    rollout_steps: int,
    init_steps: int,
    allow_injection: bool,
    metric_mask: int,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
) -> tuple[jax.Array, ...]:
  """Compact + 2D-grid whole-episode fused SDC metrics via CUDA FFI."""
  batch_shape = log_x.shape[:-2]
  has_sp, sp_args = _dummy_sp5(batch_shape, sp_x, sp_y, sp_arc, sp_valid, sp_on_route)
  has_grid = grid_pts is not None and grid_offs is not None and grid_meta is not None
  if has_grid:
    g_args = (grid_pts, grid_offs, grid_meta)
  else:
    g_args = (
        jnp.zeros((1,), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.int32),
        jnp.zeros((1,), dtype=jnp.float32),
    )
  args = (
      sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
      log_x, log_y, log_z, log_yaw, log_l, log_w, log_v,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      *g_args,
      *sp_args,
  )
  dtypes = (
      (jnp.float32, jnp.bool_, jnp.int32, jnp.int32)
      + (jnp.float32,) * 6
      + (jnp.bool_,)
      + _RG8_DTYPES
      + (jnp.float32, jnp.int32, jnp.float32)
      + _SP5_DTYPES
  )
  raw = _call_ffi(
      'waymax_eval_rollout_metrics_compact_cuda',
      _metric14_specs((*batch_shape, rollout_steps)),
      args,
      dtypes,
      start_step=np.int32(start_step),
      rollout_steps=np.int32(rollout_steps),
      init_steps=np.int32(init_steps),
      allow_injection=np.int32(1 if allow_injection else 0),
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
      metric_mask=np.int32(metric_mask),
      has_sdc_paths=np.int32(1 if has_sp else 0),
      has_rg_grid=np.int32(1 if has_grid else 0),
  )
  return tuple(jnp.moveaxis(o, -1, 0) for o in raw)

# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (https://github.com/waymo-research/waymax/blob/main/LICENSE).

"""Optional multi-threaded C++17/AVX2 CPU kernels & XLA CPU FFI for waymaxFX.

Lazily loads ``waymax._cpu_eval_c`` ONLY when JAX's active backend is CPU and
``WAYMAX_DISABLE_CPU_KERNELS`` is not set. Never initializes CUDA, never
imported by ``waymax.hardware`` or ``waymax.mode``, adapts thread count cleanly
to host hardware without overconsuming CPUs (overridable via
``WAYMAX_CPU_THREADS``), and automatically falls back to pure JAX under
autodiff (``jax.grad`` / ``jax.jvp`` / ``jax.vjp``).
"""

from __future__ import annotations

import atexit
import os
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi

from waymax import _cuda_kernels as _ck
from waymax import hardware as _hardware

_LOCK = threading.RLock()
_INIT_DONE = False
_AVAILABLE = False
_FFI_AVAILABLE = False
_EXT: Any = None
_LAST_THREADS_ENV: str | None = None


def _is_disabled_by_env() -> bool:
  val = os.environ.get('WAYMAX_DISABLE_CPU_KERNELS', '').strip().lower()
  return val in ('1', 'true', 'yes', 'on')


def _is_cpu_backend() -> bool:
  return jax.default_backend() == 'cpu'


def _resolve_cpu_threads() -> int:
  override = os.environ.get('WAYMAX_CPU_THREADS', '').strip()
  if override:
    try:
      n = int(override)
      if n >= 1:
        return min(64, n)
    except ValueError:
      pass
  try:
    hw = _hardware.detect_hardware()
    cores = max(1, int(hw.effective_cores))
  except Exception:  # noqa: BLE001
    cores = max(1, int(os.cpu_count() or 1))
  # Cap auto pool at 32 threads (exact divisor of bs=64, single-socket NUMA
  # locality on dual-socket Xeon hosts, and ample headroom for custom models).
  return min(32, max(1, int(cores * 0.75)))


def is_available() -> bool:
  """Returns True iff the native CPU engine is enabled, loaded, and active."""
  global _INIT_DONE, _AVAILABLE, _FFI_AVAILABLE, _EXT, _LAST_THREADS_ENV
  if _is_disabled_by_env():
    return False
  if not _is_cpu_backend():
    return False
  cur_env = os.environ.get('WAYMAX_CPU_THREADS', '').strip()
  if _INIT_DONE:
    if _AVAILABLE and _EXT is not None and cur_env != _LAST_THREADS_ENV:
      with _LOCK:
        if cur_env != _LAST_THREADS_ENV and _EXT is not None:
          _EXT.set_num_threads(_resolve_cpu_threads())
          _LAST_THREADS_ENV = cur_env
    return _AVAILABLE
  with _LOCK:
    if _INIT_DONE:
      return _AVAILABLE
    _INIT_DONE = True
    try:
      from waymax import _cpu_eval_c as ext  # type: ignore[import-not-found]

      ext.set_num_threads(_resolve_cpu_threads())
      _LAST_THREADS_ENV = cur_env
      atexit.register(ext.shutdown_pool)
      caps = ext.ffi_capsules()
      ffi_ok = False
      if isinstance(caps, dict) and caps:
        for name, cap in caps.items():
          ffi.register_ffi_target(name, cap, platform='cpu')
        ffi_ok = True
      _EXT = ext
      _FFI_AVAILABLE = ffi_ok
      _AVAILABLE = True
    except Exception:  # noqa: BLE001
      _EXT = None
      _FFI_AVAILABLE = False
      _AVAILABLE = False
    return _AVAILABLE


def get_ext() -> Any:
  """Returns the loaded ``waymax._cpu_eval_c`` module if enabled on CPU."""
  return _EXT if is_available() else None


def can_use_cpu_ffi(*arrays: Any) -> bool:
  """Returns True iff CPU XLA FFI can safely run for the given array inputs."""
  if not is_available() or not _FFI_AVAILABLE:
    return False
  return not _ck._has_ad_tracer(arrays)


def _call_cpu_ffi(
    target: str,
    out_specs: Any,
    args: tuple[Any, ...],
    dtypes: tuple[Any, ...],
    **attrs: Any,
) -> Any:
  is_available()
  casted = (_ck._as_dtype(a, dt) for a, dt in zip(args, dtypes, strict=True))
  return ffi.ffi_call(target, out_specs, has_side_effect=False, vmap_method='broadcast_all')(
      *casted, **attrs
  )


def eval_expert_all7_cpu(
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
    sp_ids: jax.Array,
    *,
    init_steps: int,
    rollout_steps: int,
    allow_injection: bool,
    dyn_dt: float,
    dyn_max_accel: float,
    dyn_max_steering: float,
    dyn_normalize_actions: bool,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
    math_exact: bool = False,
) -> tuple[jax.Array, ...]:
  """Fused whole-episode expert rollout + all-7 metrics via XLA CPU FFI."""
  batch_shape = log_x.shape[:-2]
  out_specs = (
      *_ck._metric14_specs((*batch_shape, int(rollout_steps))),
      *_ck._specs(batch_shape, (jnp.float32,) * 6 + (jnp.bool_,)),
  )
  args = (
      log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v, is_sdc,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route, sp_ids,
  )
  raw = _call_cpu_ffi(
      'waymax_eval_expert_all7_cpu',
      out_specs,
      args,
      _ck._SIM9_DTYPES + (jnp.bool_,) + _ck._RG8_DTYPES + _ck._SP5_DTYPES + (jnp.int32,),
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
      math_exact=np.int32(1 if math_exact else 0),
  )
  return (*(jnp.moveaxis(o, -1, 0) for o in raw[:14]), *raw[14:])


def eval_rollout_metrics_sdc_cpu(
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
    sp_ids: jax.Array | None,
    *,
    start_step: int,
    rollout_steps: int,
    init_steps: int,
    metric_mask: int,
    kim_dt: float = 0.1,
    kim_max_acc: float = 10.4,
    kim_max_steer: float = 0.3,
    math_exact: bool = False,
) -> tuple[jax.Array, ...]:
  """Model-agnostic whole-episode fused SDC metrics via XLA CPU FFI."""
  batch_shape = sim_x.shape[:-2]
  has_sp, sp_args = _ck._dummy_sp5(batch_shape, sp_x, sp_y, sp_arc, sp_valid, sp_on_route)
  sp_ids_arg = sp_ids if has_sp else jnp.zeros((*batch_shape, 1, 1), dtype=jnp.int32)
  args = (
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      *sp_args, sp_ids_arg,
  )
  dtypes = _ck._SIM9_DTYPES + (jnp.float32, jnp.float32, jnp.bool_, jnp.bool_) + _ck._RG8_DTYPES + _ck._SP5_DTYPES + (jnp.int32,)
  raw = _call_cpu_ffi(
      'waymax_eval_rollout_metrics_cpu',
      _ck._metric14_specs((*batch_shape, int(rollout_steps))),
      args,
      dtypes,
      start_step=np.int32(start_step),
      rollout_steps=np.int32(rollout_steps),
      init_steps=np.int32(init_steps),
      metric_mask=np.int32(metric_mask),
      has_sdc_paths=np.int32(1 if has_sp else 0),
      kim_dt=np.float32(kim_dt),
      kim_max_acc=np.float32(kim_max_acc),
      kim_max_steer=np.float32(kim_max_steer),
      math_exact=np.int32(1 if math_exact else 0),
  )
  return tuple(jnp.moveaxis(o, -1, 0) for o in raw)


__all__ = [
    'can_use_cpu_ffi',
    'eval_expert_all7_cpu',
    'eval_rollout_metrics_sdc_cpu',
    'get_ext',
    'is_available',
]

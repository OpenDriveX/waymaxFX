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


def _as_dtype(arr: jax.Array, dtype: Any) -> jax.Array:
  return arr if arr.dtype == dtype else arr.astype(dtype)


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
  is_available()
  batch_shape = log_x.shape[:-2]
  step_shape = (*batch_shape, int(rollout_steps))
  out_specs = (
      *(
          jax.ShapeDtypeStruct(
              step_shape, jnp.float32 if (i % 2 == 0) else jnp.bool_
          )
          for i in range(14)
      ),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.float32),
      jax.ShapeDtypeStruct(batch_shape, jnp.bool_),
  )
  call = ffi.ffi_call(
      'waymax_eval_expert_all7_cpu',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  raw = call(
      _as_dtype(log_x, jnp.float32),
      _as_dtype(log_y, jnp.float32),
      _as_dtype(log_z, jnp.float32),
      _as_dtype(log_vx, jnp.float32),
      _as_dtype(log_vy, jnp.float32),
      _as_dtype(log_yaw, jnp.float32),
      _as_dtype(log_l, jnp.float32),
      _as_dtype(log_w, jnp.float32),
      _as_dtype(log_v, jnp.bool_),
      _as_dtype(is_sdc, jnp.bool_),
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
      _as_dtype(sp_ids, jnp.int32),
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
  is_available()
  batch_shape = sim_x.shape[:-2]
  step_shape = (*batch_shape, int(rollout_steps))
  out_specs = tuple(
      jax.ShapeDtypeStruct(step_shape, jnp.float32 if (i % 2 == 0) else jnp.bool_)
      for i in range(14)
  )
  has_sp = sp_x is not None
  if not has_sp:
    sp_x = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.float32)
    sp_y = sp_x
    sp_arc = sp_x
    sp_valid = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.bool_)
    sp_on_route = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.bool_)
    sp_ids = jnp.zeros((*batch_shape, 1, 1), dtype=jnp.int32)
  call = ffi.ffi_call(
      'waymax_eval_rollout_metrics_cpu',
      out_specs,
      has_side_effect=False,
      vmap_method='broadcast_all',
  )
  raw = call(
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
      _as_dtype(rg_x, jnp.float32),
      _as_dtype(rg_y, jnp.float32),
      _as_dtype(rg_z, jnp.float32),
      _as_dtype(rg_dx, jnp.float32),
      _as_dtype(rg_dy, jnp.float32),
      _as_dtype(rg_ids, jnp.int32),
      _as_dtype(rg_types, jnp.int32),
      _as_dtype(rg_valid, jnp.bool_),
      _as_dtype(sp_x, jnp.float32),
      _as_dtype(sp_y, jnp.float32),  # type: ignore[arg-type]
      _as_dtype(sp_arc, jnp.float32),  # type: ignore[arg-type]
      _as_dtype(sp_valid, jnp.bool_),  # type: ignore[arg-type]
      _as_dtype(sp_on_route, jnp.bool_),  # type: ignore[arg-type]
      _as_dtype(sp_ids, jnp.int32),  # type: ignore[arg-type]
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

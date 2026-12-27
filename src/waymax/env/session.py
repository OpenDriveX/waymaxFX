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

"""Zero-overhead closed-loop session for external custom models (PyTorch/JAX/CPU).

External models (such as PyTorch policies or Python-loop controllers) cannot be
traced inside ``jax.lax.scan``. Calling ``jax.jit(env.step)`` 80 times per batch
from Python pays two large penalties per step:
  1. Without buffer donation, copying all 11 ``sim_trajectory`` tensors
     (~240 MiB at BS=512) on every step.
  2. Even with buffer donation, flattening/unflattening a 52-leaf
     ``SimulatorState`` PyTree through XLA's Python dispatcher (~230 us/step).

:class:`ClosedLoopSession` eliminates both penalties while preserving 0-ULP
bit-exact parity with :class:`~waymax.env.PlanningAgentEnvironment`:
  - On CUDA GPU (``algo_exact``, float32, built-in ``InvertibleBicycleModel`` or
    ``StateDynamics``, no reactive sim agents), ``step()``, ``history_window()``,
    and ``evaluate_metrics(as_torch=True)`` dispatch directly onto PyTorch's
    active CUDA stream with zero host synchronizations across the entire episode,
    zero 240 MiB copies, and zero PyTree dispatch overhead.
  - On CPU, ``math_exact``, float64, reactive sim agents, or custom dynamics,
    transparently falls back to exact JAX execution (donating only the session's
    private ``sim_trajectory`` buffers so the caller's input scenario is never
    mutated).
  - Has zero hard dependency on PyTorch (uses duck-typed
    ``__cuda_array_interface__`` and ``sys.modules.get('torch')`` only when
    PyTorch tensors are passed or ``as_torch=True`` is requested).
"""

from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Sequence
from typing import Any

import jax
import numpy as np
from jax import numpy as jnp

from waymax import _cpu_kernels as _cpuk
from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, dynamics
from waymax import metrics as _metrics
from waymax import mode as _mode
from waymax.dataloader import womd_scenario as _womd_sc
from waymax.env import abstract_environment
from waymax.env import planning_agent_environment as _pae
from waymax.env import typedefs as types
from waymax.env.rollout import evaluate_rollout_metrics as _evaluate_rollout_metrics
from waymax.metrics import comfort as _comfort_metrics
from waymax.metrics import imitation as _imitation_metrics
from waymax.metrics import metric_factory as _metric_factory
from waymax.metrics import overlap as _overlap_metrics
from waymax.metrics import roadgraph as _roadgraph_metrics
from waymax.metrics import route as _route_metrics

_STD_METRIC_ORDER = _pae._STD_ALL7_ORDER
_RG_DICT_KEYS = ('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'ids', 'types', 'valid')
_F32, _I32, _B = jnp.float32, jnp.int32, jnp.bool_


def _vps(ptrs: Sequence[int]) -> list[ctypes.c_void_p]:
  return [ctypes.c_void_p(p) for p in ptrs]


def _log7_args(t: datatypes.Trajectory) -> tuple[jax.Array, ...]:
  return (t.x, t.y, t.vel_x, t.vel_y, t.yaw, t.valid, t.timestamp_micros)


def _rg_ok(rg: Any) -> bool:
  return (
      rg is not None
      and rg.num_points > 0
      and all(a.dtype == _F32 for a in (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.dir_z))
      and rg.ids.dtype == _I32
      and rg.types.dtype == _I32
      and rg.valid.dtype == _B
  )


def _sp_ok(sp: Any, *, check_ids: bool = False) -> bool:
  return (
      sp is not None
      and sp.num_paths > 0
      and sp.num_points_per_path > 0
      and all(a.dtype == _F32 for a in (sp.x, sp.y, sp.arc_length))
      and sp.valid.dtype == _B
      and sp.on_route.dtype == _B
      and (not check_ids or sp.ids.dtype == _I32)
  )


def _log_is_sdc_ok(log_t: datatypes.Trajectory, is_sdc: jax.Array) -> bool:
  return (
      all(
          a.dtype == _F32
          for a in (
              log_t.x, log_t.y, log_t.z, log_t.vel_x, log_t.vel_y,
              log_t.yaw, log_t.length, log_t.width, log_t.height,
          )
      )
      and log_t.valid.dtype == _B
      and log_t.timestamp_micros.dtype == _I32
      and is_sdc.dtype == _B
  )


def _cuda_ptr(arr: Any) -> int | None:
  """Extracts raw CUDA device pointer if ``arr`` is C-contiguous on CUDA."""
  cai = getattr(arr, '__cuda_array_interface__', None)
  if cai is None:
    return None
  strides = cai.get('strides')
  if strides is not None:
    shape = cai['shape']
    itemsize = np.dtype(cai['typestr']).itemsize
    expected = itemsize
    for dim, st in zip(reversed(shape), reversed(strides)):
      if dim > 1 and st != expected:
        return None
      expected *= max(1, dim)
  data = cai.get('data')
  if not data or not data[0]:
    return None
  return int(data[0])


def _get_torch_if_loaded() -> Any | None:
  return sys.modules.get('torch')


def _get_torch_required() -> Any:
  mod = sys.modules.get('torch')
  if mod is not None:
    return mod
  import torch  # type: ignore[import-not-found]

  return torch


def _jax_to_torch(arr: jax.Array, torch_mod: Any) -> Any:
  try:
    # Ensure producer JAX GPU kernels complete before PyTorch's stream reads
    # the exported DLPack buffer (required for non-default PyTorch streams).
    arr.block_until_ready()
    return torch_mod.from_dlpack(arr)
  except Exception:  # noqa: BLE001
    return torch_mod.from_numpy(np.asarray(arr))


def _prepare_aligned_layout(
    specs: Sequence[tuple[tuple[int, ...], Any]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[np.dtype, ...], int]:
  """Precomputes 64-byte-aligned slab offsets and dtypes for repeated allocations."""
  shapes: list[tuple[int, ...]] = []
  offsets: list[int] = []
  dtypes: list[np.dtype] = []
  cur = 0
  for shape, dt_in in specs:
    dt = np.dtype(dt_in)
    nbytes = math.prod(shape) * dt.itemsize
    cur = (cur + 63) & ~63
    shapes.append(shape)
    offsets.append(cur)
    dtypes.append(dt)
    cur += nbytes
  return tuple(shapes), tuple(offsets), tuple(dtypes), max(64, (cur + 63) & ~63)


def _alloc_aligned_views_precomputed(
    shapes: Sequence[tuple[int, ...]],
    offsets: Sequence[int],
    dtypes: Sequence[np.dtype],
    total_bytes: int,
    alloc_fn: Any,
) -> list[np.ndarray]:
  if alloc_fn is not None:
    slab = alloc_fn(total_bytes)
    return [
        np.ndarray(sh, dtype=dt, buffer=slab, offset=off)
        for sh, off, dt in zip(shapes, offsets, dtypes)
    ]
  return [np.empty(sh, dtype=dt) for sh, dt in zip(shapes, dtypes)]


def _alloc_aligned_host_views(
    specs: Sequence[tuple[tuple[int, ...], Any]],
) -> list[np.ndarray]:
  """Carves 64-byte-aligned C-contiguous host views from one recycled slab."""
  alloc_fn = (
      getattr(_womd_sc._womd_scenario_c, 'alloc_aligned_slab', None)
      if _womd_sc.HAS_C_SCENARIO_DECODER
      else None
  )
  if alloc_fn is not None:
    _womd_sc._ensure_slab_pool_configured()
  shapes, offsets, dtypes, total_bytes = _prepare_aligned_layout(specs)
  return _alloc_aligned_views_precomputed(
      shapes, offsets, dtypes, total_bytes, alloc_fn
  )


def _as_c_host_array(arr: Any, dtype: Any | None = None) -> np.ndarray:
  np_arr = np.asarray(arr)
  if dtype is not None and np_arr.dtype != dtype:
    np_arr = np_arr.astype(dtype, copy=False)
  if not np_arr.flags.c_contiguous:
    np_arr = np.ascontiguousarray(np_arr)
  return np_arr


class ClosedLoopSession:
  """Stateful high-throughput closed-loop session for external custom models.

  Example (PyTorch custom model)::

    session = waymax.env.ClosedLoopSession(env)
    for batch_state, valid_count, _ in iter_scenario_batches(path):
      session.reset(batch_state)
      for _ in range(80):
        hist_vals, hist_valid = session.history_window(11, as_torch=True)
        action_t = my_pytorch_model(hist_vals, hist_valid)  # CUDA float32 [B, 2]
        session.step(action_t)
      metrics_t = session.evaluate_metrics(as_torch=True)
  """

  def __init__(
      self,
      env: abstract_environment.AbstractEnvironment,
      state: datatypes.SimulatorState | None = None,
  ) -> None:
    self._env = env
    self._state: Any = None
    self._t: int = 0
    self._init_steps: int = int(
        getattr(getattr(env, 'config', None), 'init_steps', 1)
    )
    self._batch_shape: tuple[int, ...] = ()
    self._ts_shape: tuple[int, ...] = ()
    self._B: int = 0
    self._N: int = 0
    self._T: int = 0
    self._P: int = 0
    self._M_paths: int = 0
    self._L_pts: int = 0
    self._device_id: int = 0
    self._jax_device: Any = None

    self._direct_active: bool = False
    self._prefilled_nonsdc: bool = False
    self._direct_lib: Any = None
    self._cpu_active: bool = False
    self._cpu_sess: Any = None
    self._cpu_math_exact: int = 0
    self._cpu_host_refs: tuple[Any, ...] = ()
    self._cpu_jax_device: Any = None
    self._cpu_dlpack_fn: Any = None
    self._cpu_slab_alloc_fn: Any = None
    self._cpu_hw_layout_key: tuple[Any, ...] = ()
    self._cpu_hw_layout: tuple[Any, ...] | None = None
    self._cpu_rg_layout_key: tuple[Any, ...] = ()
    self._cpu_rg_layout: tuple[Any, ...] | None = None
    self._cpu_exp_act_shape: tuple[int, ...] = ()
    self._dyn_kind: str = ''  # 'bicycle' or 'state'
    self._dyn_params: tuple[float, float, float, int, int] = (0.1, 6.0, 0.3, 0, 1)
    self._dirty: bool = False
    self._jax_dirty: bool = False
    self._jax_read_token: Any = None
    self._last_stream: int = 0
    self._state_exposed: bool = False
    self._gpu_i32_cache: dict[int, jax.Array] = {}
    # Hold references to temporary GPU buffers passed to async direct CUDA
    # launches until the stream is synchronized (prevents allocator reuse).
    self._in_flight_refs: list[Any] = []

    # Cached raw device pointers (valid for lifetime of current self._state).
    self._sim_ptrs: tuple[int, ...] = ()
    self._log_ptrs: tuple[int, ...] = ()
    self._is_sdc_ptr: int = 0
    self._sdc_idx_arr: Any = None
    self._sdc_idx_ptr: int = 0
    self._rg_ptrs: tuple[int, ...] = ()
    self._rg_dz_ptr: int = 0
    self._sp_ptrs: tuple[int, ...] = ()

    # Lazily compiled JAX helpers (mode-isolated per precision mode).
    self._jit_reset = _mode.mode_aware_jit(env.reset)
    self._jit_prefill_reset = self._make_prefill_reset(
        self._init_steps,
        bool(getattr(getattr(env, 'config', None), 'allow_new_objects_after_warmup', True)),
    )
    self._jit_mask_after_t = self._make_mask_after_t()
    self._jit_step_nodonate = _mode.mode_aware_jit(env.step)
    self._jit_step_donate_sim = self._make_donate_sim_step(env)
    self._jit_metrics = _mode.mode_aware_jit(env.metrics)
    self._jit_eval_rollout_cache: dict[tuple[Any, ...], Any] = {}
    self._jit_hist_win_cache: dict[int, Any] = {}
    self._jit_rg_topk_cache: dict[tuple[int, bool], Any] = {}
    self._jit_jax_step_cache: dict[tuple[Any, ...], Any] = {}
    self._jit_cuda_hist_win_cache: dict[int, Any] = {}
    self._jit_cuda_rg_topk_cache: dict[tuple[int, bool], Any] = {}

    if state is not None:
      self.reset(state)

  @staticmethod
  def _make_prefill_reset(init_steps: int, allow_injection: bool):
    def _fn(log_traj: datatypes.Trajectory, is_sdc: jax.Array):
      return _ck.reset_sim_traj_prefill_nonsdc_cuda(
          *_pae._sim11_args(log_traj),
          is_sdc,
          init_steps=init_steps,
          allow_injection=allow_injection,
      )

    return jax.jit(_fn)

  @staticmethod
  def _make_mask_after_t():
    def _fn(sim_traj: datatypes.Trajectory, t_cur: jax.Array):
      keep = jnp.arange(sim_traj.num_timesteps, dtype=jnp.int32) <= t_cur
      f32_m1 = jnp.float32(-1.0)
      return _pae._traj_from_11(
          tuple(
              jnp.where(keep, arr, f32_m1 if arr.dtype == jnp.float32 else (False if arr.dtype == jnp.bool_ else jnp.int32(-1)))
              for arr in _pae._sim11_args(sim_traj)
          )
      )

    return jax.jit(_fn)

  @staticmethod
  def _make_donate_sim_step(env: abstract_environment.AbstractEnvironment):
    def _fn(sim_traj, state_shell, action, rng):
      st = state_shell.replace(sim_trajectory=sim_traj)
      return env.step(st, action, rng)

    return _mode.mode_aware_jit(_fn, donate_argnums=(0,))

  def _active_math_exact(self) -> int:
    env_prec = getattr(getattr(self._env, 'config', None), 'precision_mode', None)
    return 1 if _mode.is_math_exact(env_prec) else 0

  @property
  def env(self) -> abstract_environment.AbstractEnvironment:
    return self._env

  @property
  def timestep(self) -> int:
    return self._t

  @property
  def is_done(self) -> bool:
    return self._state is not None and self._t >= self._T - 1

  @property
  def using_direct_cuda(self) -> bool:
    return self._direct_active

  @property
  def using_native_cpu(self) -> bool:
    return self._cpu_active

  @property
  def batch_shape(self) -> tuple[int, ...]:
    return self._batch_shape

  def sync(self) -> None:
    """Synchronizes pending direct-CUDA stream operations if any."""
    if self._dirty and self._direct_lib is not None:
      err = int(
          self._direct_lib.WaymaxDirectStreamSync(
              int(self._device_id), ctypes.c_void_p(self._last_stream)
          )
      )
      if err != 0:
        raise RuntimeError(f'WaymaxDirectStreamSync failed with CUDA error {err}')
      self._dirty = False
      self._in_flight_refs.clear()

  def _refresh_sim_ptrs(self, sim_t: datatypes.Trajectory) -> bool:
    s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
    if any(p is None for p in s_ptrs):
      self._direct_active = False
      return False
    self._sim_ptrs = tuple(int(p) for p in s_ptrs)  # type: ignore[arg-type]
    return True

  def _sync_jax_for_direct(self) -> None:
    """Orders direct-CUDA stream ops after pending async JAX-stream ops."""
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    if not self._jax_dirty or self._state is None:
      return
    jax.block_until_ready(self._state.sim_trajectory)
    self._refresh_sim_ptrs(self._state.sim_trajectory)
    self._jax_dirty = False

  def _ensure_on_jax_device(self, arr: jax.Array) -> jax.Array:
    """Transfers ``arr`` onto ``self._jax_device`` if on a different device."""
    if self._jax_device is None:
      return arr
    devs = arr.devices()
    if not devs or next(iter(devs)) != self._jax_device:
      return jax.device_put(arr, self._jax_device)
    return arr

  def _convert_ref_xy_to_jax(self, ref_xy: Any) -> jax.Array:
    """Converts external ``ref_xy`` to float32 ``jax.Array`` on session device."""
    torch_mod = _get_torch_if_loaded()
    if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
      ref_t = ref_xy.detach()
      if ref_t.dtype != torch_mod.float32:
        ref_t = ref_t.to(dtype=torch_mod.float32)
      if ref_t.is_cuda:
        if not ref_t.is_contiguous():
          ref_t = ref_t.contiguous()
        torch_mod.cuda.current_stream(ref_t.device).synchronize()
        ref_j = jnp.from_dlpack(ref_t)
      else:
        ref_j = jnp.asarray(ref_t.numpy(), dtype=jnp.float32)
    elif isinstance(ref_xy, jax.Array) and ref_xy.dtype == jnp.float32:
      ref_j = ref_xy
    else:
      ref_j = jnp.asarray(ref_xy, dtype=jnp.float32)
    ref_j = self._ensure_on_jax_device(ref_j)
    exp_ref_shape = (*self._batch_shape, 2)
    if tuple(ref_j.shape) != exp_ref_shape:
      raise ValueError(
          f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_j.shape)}'
      )
    return ref_j

  def _gpu_i32(self, val: int) -> jax.Array:
    """Returns a cached device int32 scalar avoiding per-step H2D transfers."""
    v = int(val)
    arr = self._gpu_i32_cache.get(v)
    if arr is not None:
      return arr
    arr = (
        jax.device_put(np.int32(v), self._jax_device)
        if self._jax_device is not None
        else jnp.int32(v)
    )
    if -64 <= v <= 512:
      self._gpu_i32_cache[v] = arr
    return arr

  def _make_ts(self) -> jax.Array:
    if not self._ts_shape:
      return jnp.asarray(self._t, dtype=jnp.int32)
    return jnp.full(self._ts_shape, self._t, dtype=jnp.int32)

  def _wrap_cpu_jax(self, arr: np.ndarray) -> jax.Array:
    dl_fn = self._cpu_dlpack_fn
    cpu_dev = self._cpu_jax_device
    if (
        dl_fn is not None
        and cpu_dev is not None
        and arr.flags.c_contiguous
        and (arr.ctypes.data & 63) == 0
    ):
      try:
        return dl_fn(arr.__dlpack__(), cpu_dev, None, False, 1, None)
      except Exception:  # noqa: BLE001, S110
        pass
    return _womd_sc._wrap_host_array_for_device(arr, cpu_dev, True, cpu_dev)

  def _wrap_cpu_jax_aligned(self, arr: np.ndarray) -> jax.Array:
    dl_fn = self._cpu_dlpack_fn
    cpu_dev = self._cpu_jax_device
    if dl_fn is not None and cpu_dev is not None:
      return dl_fn(arr.__dlpack__(), cpu_dev, None, False, 1, None)
    return _womd_sc._wrap_host_array_for_device(arr, cpu_dev, True, cpu_dev)

  def _materialize_cpu_state(self) -> datatypes.SimulatorState:
    assert self._cpu_sess is not None and self._state is not None
    full_shape = (*self._batch_shape, self._N, self._T)
    dts = (np.float32,) * 6 + (np.bool_, np.int32) + (np.float32,) * 3
    views = _alloc_aligned_host_views([(full_shape, dt) for dt in dts])
    self._cpu_sess.materialize_sim(views)
    sim_traj = _pae._traj_from_11(tuple(self._wrap_cpu_jax(v) for v in views))
    return _pae.PlanningAgentSimulatorState(
        sim_trajectory=sim_traj,
        log_trajectory=self._state.log_trajectory,
        log_traffic_light=self._state.log_traffic_light,
        object_metadata=self._state.object_metadata,
        timestep=self._make_ts(),
        roadgraph_points=self._state.roadgraph_points,
        sdc_paths=self._state.sdc_paths,
        sim_agent_actor_states=[],
    )

  def _close_cpu_session(self, *, materialize: bool = False) -> None:
    if materialize and self._cpu_active:
      self._state = self._materialize_cpu_state()
    self._cpu_active = False
    if self._cpu_sess is not None:
      self._cpu_sess.close()
    self._cpu_host_refs = ()

  def _snapshot_state(self, *, expose: bool) -> datatypes.SimulatorState:
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    if self._cpu_active:
      return self._materialize_cpu_state()
    self.sync()
    cur_ts = self._make_ts()
    if self._prefilled_nonsdc and self._t < self._T - 1:
      masked_sim = self._jit_mask_after_t(self._state.sim_trajectory, jnp.int32(self._t))
      self._jax_read_token = masked_sim.valid
      return self._state.replace(sim_trajectory=masked_sim, timestep=cur_ts)
    self._state = self._state.replace(timestep=cur_ts)
    if expose:
      self._state_exposed = True
    return self._state

  def _clone_private_sim_trajectory(self) -> None:
    """Clones sim_trajectory before in-place CUDA writes if previously exposed."""
    if not self._state_exposed or self._state is None:
      return
    self.sync()
    cloned_sim = jax.tree.map(lambda a: jnp.array(a, copy=True), self._state.sim_trajectory)
    jax.block_until_ready(cloned_sim)
    self._state = self._state.replace(sim_trajectory=cloned_sim)
    self._state_exposed = False
    self._jax_dirty = False
    self._jax_read_token = None
    self._refresh_sim_ptrs(cloned_sim)

  @property
  def state(self) -> datatypes.SimulatorState:
    """Returns an up-to-date Waymax ``SimulatorState`` (syncing stream once)."""
    return self._snapshot_state(expose=True)

  def _env_supports_native(self, *, platform: str) -> Any:
    handle = _cpuk.get_ext() if platform == 'cpu' else _ck.get_direct_lib()
    if handle is None:
      return None
    env = self._env
    if (
        type(env) is not _pae.PlanningAgentEnvironment
        or type(env).reset is not _pae.PlanningAgentEnvironment.reset
        or type(env).step is not _pae.PlanningAgentEnvironment.step
        or 'reset' in env.__dict__
        or 'step' in env.__dict__
        or bool(env._sim_agent_actors)
        or type(env._planning_agent_dynamics) is not _pae.PlanningAgentDynamics
        or 'compute_update' in env._planning_agent_dynamics.__dict__
    ):
      return None

    with _pae._precision_ctx(env.config.precision_mode):
      is_math = _mode.is_math_exact()
    if platform == 'cpu':
      self._cpu_math_exact = 1 if is_math else 0
    elif is_math:
      return None

    wdyn = env._planning_agent_dynamics.wrapped_dynamics
    if 'compute_update' in wdyn.__dict__:
      return None
    allow_inj = 1 if bool(env.config.allow_new_objects_after_warmup) else 0
    if type(wdyn) is dynamics.InvertibleBicycleModel:
      self._dyn_kind = 'bicycle'
      self._dyn_params = (
          float(wdyn._dt), float(wdyn._max_accel), float(wdyn._max_steering),
          1 if bool(wdyn._normalize_actions) else 0, allow_inj,
      )
    elif type(wdyn) is dynamics.StateDynamics:
      self._dyn_kind = 'state'
      self._dyn_params = (0.1, 0.0, 0.0, 0, allow_inj)
    else:
      return None
    if platform == 'cuda':
      self._direct_lib = handle
    return handle

  def _env_supports_cpu_ext(self) -> Any:
    return self._env_supports_native(platform='cpu')

  def _env_supports_direct_cuda(self) -> bool:
    return bool(self._env_supports_native(platform='cuda'))

  def _check_cpu_session_metric_mask(
      self, req_metrics: Sequence[str]
  ) -> tuple[bool, int, tuple[str, ...], float, float, float]:
    """Checks metric registry & geometry availability for CpuSession metrics."""
    fail = (False, 0, (), 0.1, 10.4, 0.3)
    env = self._env
    if (
        type(env) is not _pae.PlanningAgentEnvironment
        or type(env).metrics is not _pae.PlanningAgentEnvironment.metrics
        or 'metrics' in env.__dict__
    ):
      return fail
    mask = 0
    custom_names: list[str] = []
    reg = _metric_factory._METRICS_REGISTRY
    for name in req_metrics:
      if (bit := _ck._METRIC_NAME_TO_BIT.get(name)) is not None:
        mask |= bit
      else:
        custom_names.append(name)
    if mask == 0:
      return False, 0, tuple(custom_names), 0.1, 10.4, 0.3
    if (
        ((mask & 0x01) and self._P <= 0)
        or ((mask & 0x08) and self._T < 2)
        or ((mask & _ck._ROUTE_METRIC_MASK) and (self._M_paths <= 0 or self._L_pts <= 0))
    ):
      return fail
    expected = (
        (0x01, 'offroad', _roadgraph_metrics.OffroadMetric),
        (0x02, 'overlap', _overlap_metrics.OverlapMetric),
        (0x04, 'log_divergence', _imitation_metrics.LogDivergenceMetric),
        (0x20, 'sdc_progression', _route_metrics.ProgressionMetric),
    )
    if any((mask & b) and type(reg.get(k)) is not cls for b, k, cls in expected):
      return fail
    kim_dt, kim_max_acc, kim_max_steer = 0.1, 10.4, 0.3
    if mask & 0x08:
      m_km = reg.get('kinematic_infeasibility')
      if type(m_km) is not _comfort_metrics.KinematicsInfeasibilityMetric:
        return fail
      kim_dt, kim_max_acc, kim_max_steer = float(m_km._dt), float(m_km._max_acc), float(m_km._max_steering)
    if mask & 0x10:
      m_ww = reg.get('sdc_wrongway')
      if type(m_ww) is not _roadgraph_metrics.WrongWayMetric or m_ww.WRONG_WAY_THRES != 3.5:
        return fail
    if mask & 0x40:
      m_of = reg.get('sdc_off_route')
      if (
          type(m_of) is not _route_metrics.OffRouteMetric
          or m_of.MAX_DISTANCE_TO_ROUTE_PATH != 5
          or m_of.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH != 2
      ):
        return fail
    return True, mask, tuple(custom_names), kim_dt, kim_max_acc, kim_max_steer

  def _cache_cuda_pointers(
      self, st: Any, *, sdc_idx_arr: Any = None, already_synced: bool = False
  ) -> bool:
    sim_t, log_t = st.sim_trajectory, st.log_trajectory
    if (
        self._B <= 0
        or sim_t.num_objects <= 0
        or sim_t.num_timesteps <= 0
        or not _log_is_sdc_ok(sim_t, st.object_metadata.is_sdc)
        or not _log_is_sdc_ok(log_t, st.object_metadata.is_sdc)
    ):
      return False

    if not already_synced:
      jax.block_until_ready(sim_t)
    s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
    l_ptrs = tuple(_cuda_ptr(a) for a in _log7_args(log_t))
    is_sdc_p = _cuda_ptr(st.object_metadata.is_sdc)
    if any(p is None for p in s_ptrs) or any(p is None for p in l_ptrs) or is_sdc_p is None:
      return False
    if s_ptrs[0] == l_ptrs[0]:
      sim_t = jax.tree.map(jnp.array, sim_t)
      jax.block_until_ready(sim_t)
      self._state = st.replace(sim_trajectory=sim_t)
      s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
      if any(p is None for p in s_ptrs) or s_ptrs[0] == l_ptrs[0]:
        return False

    devs = list(sim_t.x.devices())
    self._jax_device = devs[0] if devs else None
    self._device_id = int(getattr(devs[0], 'local_hardware_id', devs[0].id)) if devs else 0
    self._sim_ptrs = tuple(int(p) for p in s_ptrs)  # type: ignore[arg-type]
    self._log_ptrs = tuple(int(p) for p in l_ptrs)  # type: ignore[arg-type]
    self._is_sdc_ptr = int(is_sdc_p)
    self._sdc_idx_arr = sdc_idx_arr
    self._sdc_idx_ptr = int(_cuda_ptr(sdc_idx_arr) or 0) if sdc_idx_arr is not None else 0

    rg = st.roadgraph_points
    self._rg_ptrs, self._rg_dz_ptr, self._P = (), 0, 0
    if _rg_ok(rg):
      rg_arrs = (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid)
      jax.block_until_ready((*rg_arrs, rg.dir_z))
      rg_p, dz_p = tuple(_cuda_ptr(a) for a in rg_arrs), _cuda_ptr(rg.dir_z)
      if all(p is not None for p in rg_p) and dz_p is not None:
        self._rg_ptrs = tuple(int(p) for p in rg_p)  # type: ignore[arg-type]
        self._rg_dz_ptr = int(dz_p)
        self._P = int(rg.num_points)

    sp = st.sdc_paths
    self._sp_ptrs, self._M_paths, self._L_pts = (), 0, 0
    if _sp_ok(sp):
      sp_arrs = (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route)
      jax.block_until_ready(sp_arrs)
      sp_p = tuple(_cuda_ptr(a) for a in sp_arrs)
      if all(p is not None for p in sp_p):
        self._sp_ptrs = tuple(int(p) for p in sp_p)  # type: ignore[arg-type]
        self._M_paths, self._L_pts = int(sp.num_paths), int(sp.num_points_per_path)

    return True

  def _check_direct_cuda_eligibility(self, st: Any) -> bool:
    if not self._env_supports_direct_cuda():
      return False
    return self._cache_cuda_pointers(st, sdc_idx_arr=None)

  def reset(
      self,
      state: datatypes.SimulatorState,
      rng: jax.Array | None = None,
  ) -> ClosedLoopSession:
    """Resets the session onto a new scenario or batch without mutating ``state``."""
    self.sync()
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    self._dirty = False
    self._jax_dirty = False
    self._jax_device = None
    self._last_stream = 0
    self._state_exposed = False
    self._prefilled_nonsdc = False
    self._direct_active = False
    self._cpu_active = False
    self._close_cpu_session()
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0

    if rng is None and (cpu_ext := self._env_supports_cpu_ext()) is not None:
      log_t, is_sdc = state.log_trajectory, state.object_metadata.is_sdc
      batch_shape = tuple(state.shape)
      b_flat = math.prod(batch_shape) if batch_shape else 1
      if (
          b_flat > 0
          and not isinstance(log_t.x, jax.core.Tracer)
          and log_t.num_objects == int(self._env.config.max_num_objects)
          and log_t.num_objects > 0
          and log_t.num_timesteps >= self._init_steps >= 1
          and _log_is_sdc_ok(log_t, is_sdc)
      ):
        log_bufs = tuple(_as_c_host_array(a) for a in _pae._sim11_args(log_t))
        is_sdc_np = _as_c_host_array(is_sdc)
        rg, sp = state.roadgraph_points, state.sdc_paths
        rg_bufs = (
            tuple(
                _as_c_host_array(a)
                for a in (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.dir_z, rg.ids, rg.types, rg.valid)
            )
            if _rg_ok(rg)
            else None
        )
        sp_bufs = (
            tuple(
                _as_c_host_array(a)
                for a in (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route, sp.ids)
            )
            if _sp_ok(sp, check_ids=True)
            else None
        )
        p_pts = int(rg.num_points) if rg_bufs is not None else 0
        m_paths, l_pts = (int(sp.num_paths), int(sp.num_points_per_path)) if sp_bufs is not None else (0, 0)

        if self._cpu_sess is None:
          self._cpu_sess = cpu_ext.CpuSession()
        dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
        if self._cpu_sess.reset(
            log_bufs, is_sdc_np, rg_bufs, sp_bufs,
            int(b_flat), int(log_t.num_objects), int(log_t.num_timesteps),
            p_pts, m_paths, l_pts, int(self._init_steps),
            0 if self._dyn_kind == 'bicycle' else 1, int(norm_act), int(allow_inj),
            int(self._cpu_math_exact), float(dt), float(max_acc), float(max_steer),
        ):
          self._state, self._batch_shape, self._ts_shape = state, batch_shape, ()
          self._B, self._N, self._T = b_flat, int(log_t.num_objects), int(log_t.num_timesteps)
          self._P, self._M_paths, self._L_pts = p_pts, m_paths, l_pts
          self._t = self._init_steps - 1
          self._cpu_host_refs = (log_bufs, is_sdc_np, rg_bufs, sp_bufs)
          devs = list(log_t.x.devices())
          self._cpu_jax_device = devs[0] if devs else jax.devices('cpu')[0]
          self._cpu_dlpack_fn = _womd_sc._get_raw_dlpack_to_buf()
          if _womd_sc.HAS_C_SCENARIO_DECODER:
            _womd_sc._ensure_slab_pool_configured()
            self._cpu_slab_alloc_fn = getattr(_womd_sc._womd_scenario_c, 'alloc_aligned_slab', None)
          else:
            self._cpu_slab_alloc_fn = None
          self._cpu_exp_act_shape = (*batch_shape, 2 if self._dyn_kind == 'bicycle' else 5)
          self._cpu_active = True
          return self

    if rng is None and self._env_supports_direct_cuda():
      log_t, is_sdc = state.log_trajectory, state.object_metadata.is_sdc
      batch_shape = tuple(state.shape)
      b_flat = math.prod(batch_shape) if batch_shape else 1
      if (
          b_flat > 0
          and log_t.num_objects == int(self._env.config.max_num_objects)
          and log_t.num_objects > 0
          and log_t.num_timesteps >= self._init_steps >= 1
          and _log_is_sdc_ok(log_t, is_sdc)
          and hasattr(log_t.x, '__cuda_array_interface__')
      ):
        u12 = self._jit_prefill_reset(log_t, is_sdc)
        sdc_idx = u12[11]
        if not np.any(np.asarray(sdc_idx) == -2):
          st = _pae.PlanningAgentSimulatorState(
              sim_trajectory=_pae._traj_from_11(u12),
              log_trajectory=log_t,
              log_traffic_light=state.log_traffic_light,
              object_metadata=state.object_metadata,
              timestep=jnp.asarray(self._init_steps - 1, dtype=jnp.int32),
              roadgraph_points=state.roadgraph_points,
              sdc_paths=state.sdc_paths,
              sim_agent_actor_states=[],
          )
          self._state, self._batch_shape, self._ts_shape = st, batch_shape, ()
          self._B, self._N, self._T = b_flat, int(log_t.num_objects), int(log_t.num_timesteps)
          self._t = self._init_steps - 1
          if (
              self._cache_cuda_pointers(st, sdc_idx_arr=sdc_idx, already_synced=True)
              and self._sdc_idx_ptr != 0
          ):
            self._direct_active = True
            self._prefilled_nonsdc = True
            return self

    st = self._jit_reset(state) if rng is None else self._jit_reset(state, rng)
    self._state = st
    self._batch_shape = tuple(st.shape)
    self._ts_shape = tuple(st.timestep.shape)
    self._B = math.prod(self._batch_shape) if self._batch_shape else 1
    self._N = int(st.sim_trajectory.num_objects)
    self._T = int(st.sim_trajectory.num_timesteps)
    ts_np = np.asarray(st.timestep)
    self._t = int(ts_np.flat[0]) if ts_np.size > 0 else (self._init_steps - 1)
    st_devs = list(st.sim_trajectory.x.devices())
    self._jax_device = st_devs[0] if st_devs else None
    self._direct_active = self._check_direct_cuda_eligibility(st)
    return self

  def _ensure_stream_order(self, stream_ptr: int) -> None:
    if self._dirty and stream_ptr != self._last_stream:
      self.sync()

  def _begin_direct_torch_stream(self) -> tuple[Any, Any, Any, int]:
    torch_mod = _get_torch_required()
    dev = torch_mod.device('cuda', self._device_id)
    cur_stream = torch_mod.cuda.current_stream(dev)
    stream_ptr = int(cur_stream.cuda_stream)
    self._sync_jax_for_direct()
    self._ensure_stream_order(stream_ptr)
    return torch_mod, dev, cur_stream, stream_ptr

  @staticmethod
  def _check_cuda_err(op: str, err: int) -> None:
    if err != 0:
      raise RuntimeError(f'{op} failed with CUDA error {err}')

  def _alloc_cpu_cached(self, kind: str, key: Any, specs: Sequence[tuple[tuple[int, ...], Any]]) -> tuple[list[np.ndarray], Any]:
    k_attr, l_attr = f'_cpu_{kind}_layout_key', f'_cpu_{kind}_layout'
    if getattr(self, k_attr) != key or getattr(self, l_attr) is None:
      setattr(self, l_attr, _prepare_aligned_layout(specs))
      setattr(self, k_attr, key)
    shapes, offsets, dtypes, total_bytes = getattr(self, l_attr)
    alloc_fn = self._cpu_slab_alloc_fn
    return _alloc_aligned_views_precomputed(shapes, offsets, dtypes, total_bytes, alloc_fn), alloc_fn

  def _wrap_cpu_outs(self, outs: Sequence[np.ndarray], alloc_fn: Any, *, as_torch: bool) -> list[Any]:
    if as_torch:
      torch_mod = _get_torch_required()
      return [torch_mod.from_numpy(a) for a in outs]
    wrap = self._wrap_cpu_jax_aligned if alloc_fn is not None else self._wrap_cpu_jax
    return [wrap(a) for a in outs]

  def step(
      self,
      action: Any,
      rng: jax.Array | None = None,
  ) -> ClosedLoopSession:
    """Advances the episode by 1 step.

    ``action`` may be a PyTorch CUDA ``Tensor``, ``jax.Array``, ``np.ndarray``,
    or :class:`~waymax.datatypes.Action` of shape ``(*batch_shape, action_dim)``.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')

    if self._cpu_active:
      if rng is not None or self._active_math_exact() != self._cpu_math_exact:
        self._close_cpu_session(materialize=True)
      else:
        act_raw = action.data if isinstance(action, datatypes.Action) else action
        if (
            isinstance(act_raw, np.ndarray)
            and act_raw.dtype == np.float32
            and act_raw.shape == self._cpu_exp_act_shape
            and act_raw.flags.c_contiguous
        ):
          self._cpu_sess.step(act_raw)
          self._t += 1
          return self
        if (
            isinstance(act_raw, jax.Array)
            and act_raw.dtype == jnp.float32
            and act_raw.shape == self._cpu_exp_act_shape
            and (mv := memoryview(act_raw)).c_contiguous
        ):
          self._cpu_sess.step(mv)
          self._t += 1
          return self
        if hasattr(act_raw, 'shape') and tuple(act_raw.shape) == self._cpu_exp_act_shape:
          torch_mod = _get_torch_if_loaded()
          arr_in = (
              act_raw.detach().cpu().numpy()
              if (torch_mod is not None and isinstance(act_raw, torch_mod.Tensor))
              else act_raw
          )
          self._cpu_sess.step(_as_c_host_array(arr_in, np.float32))
          self._t += 1
          return self
        self._close_cpu_session(materialize=True)

    def _launch_ptr(ptr: int, ref: Any) -> ClosedLoopSession:
      self._sync_jax_for_direct()
      self._ensure_stream_order(0)
      self._launch_direct_step(0, ptr)
      self._in_flight_refs.append(ref)
      return self

    if self._direct_active and rng is None and self._active_math_exact() == 0:
      act_raw = action.data if isinstance(action, datatypes.Action) else action
      exp_dim = 2 if self._dyn_kind == 'bicycle' else 5
      if hasattr(act_raw, 'shape') and tuple(act_raw.shape) == (*self._batch_shape, exp_dim):
        if self._state_exposed:
          self._clone_private_sim_trajectory()
        if self._direct_active:
          torch_mod = _get_torch_if_loaded()
          if torch_mod is not None and isinstance(act_raw, torch_mod.Tensor):
            orig_act = act_raw
            if not act_raw.is_cuda or act_raw.device.index != self._device_id:
              act_raw = act_raw.detach().to(
                  device=torch_mod.device('cuda', self._device_id), dtype=torch_mod.float32
              )
            else:
              act_raw = act_raw.detach()
              if act_raw.dtype != torch_mod.float32:
                act_raw = act_raw.to(torch_mod.float32)
            if not act_raw.is_contiguous():
              act_raw = act_raw.contiguous()
            cur_stream = torch_mod.cuda.current_stream(act_raw.device)
            stream_ptr = int(cur_stream.cuda_stream)
            self._sync_jax_for_direct()
            self._ensure_stream_order(stream_ptr)
            act_raw.record_stream(cur_stream)
            self._launch_direct_step(stream_ptr, int(act_raw.data_ptr()))
            if act_raw is not orig_act:
              self._in_flight_refs.append(act_raw)
            return self
          if isinstance(act_raw, jax.Array) and act_raw.dtype == jnp.float32:
            act_raw = self._ensure_on_jax_device(act_raw)
            if self._prefilled_nonsdc and self._sdc_idx_arr is not None:
              self.sync()
              dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
              step_key = (self._dyn_kind, dt, max_acc, max_steer, norm_act, allow_inj)
              step_fn = self._jit_jax_step_cache.get(step_key)
              if step_fn is None:
                if self._dyn_kind == 'bicycle':
                  def _jstep(*args, _dt=dt, _ma=max_acc, _ms=max_steer, _na=bool(norm_act), _ai=bool(allow_inj)):
                    return _ck.bicycle_step_sdc_only_cuda(
                        *args, dt=_dt, max_accel=_ma, max_steering=_ms,
                        normalize_actions=_na, allow_injection=_ai,
                    )
                else:
                  def _jstep(*args, _ai=bool(allow_inj)):
                    return _ck.state_step_sdc_only_cuda(*args, allow_injection=_ai)
                step_fn = jax.jit(_jstep, donate_argnums=tuple(range(11)))
                self._jit_jax_step_cache[step_key] = step_fn

              sim_t, log_t = self._state.sim_trajectory, self._state.log_trajectory
              u11 = step_fn(
                  *_pae._sim11_args(sim_t), log_t.valid, log_t.timestamp_micros,
                  act_raw, self._sdc_idx_arr, self._gpu_i32(self._t),
              )
              self._state = self._state.replace(sim_trajectory=_pae._traj_from_11(u11))
              self._t += 1
              self._jax_dirty = True
              return self
            act_raw.block_until_ready()
            if (act_ptr := _cuda_ptr(act_raw)) is not None:
              return _launch_ptr(act_ptr, act_raw)
          elif (
              hasattr(act_raw, '__cuda_array_interface__')
              and np.dtype(act_raw.__cuda_array_interface__['typestr']) == np.float32
              and (act_ptr := _cuda_ptr(act_raw)) is not None
          ):
            return _launch_ptr(act_ptr, act_raw)
          elif isinstance(act_raw, np.ndarray) and self._jax_device is not None:
            act_j = jax.device_put(
                np.ascontiguousarray(act_raw, dtype=np.float32), self._jax_device
            )
            act_j.block_until_ready()
            if (act_ptr := _cuda_ptr(act_j)) is not None:
              return _launch_ptr(act_ptr, act_j)

    # Fallback path (CPU, math_exact, reactive sim agents, custom dynamics, or
    # non-CUDA / non-float32 / all-object action).
    self.sync()
    if self._direct_active:
      # Sync current timestep (and mask future prefilled non-SDC slots if needed)
      # before falling back to JAX env.step.
      cur_ts = self._make_ts()
      if self._prefilled_nonsdc and self._t < self._T - 1:
        masked_sim = self._jit_mask_after_t(
            self._state.sim_trajectory, jnp.int32(self._t)
        )
        self._state = self._state.replace(sim_trajectory=masked_sim, timestep=cur_ts)
        self._prefilled_nonsdc = False
      else:
        self._state = self._state.replace(timestep=cur_ts)

    if isinstance(action, datatypes.Action):
      wm_act = (
          jax.tree.map(self._ensure_on_jax_device, action)
          if self._jax_device is not None
          else action
      )
    else:
      torch_mod = _get_torch_if_loaded()
      if torch_mod is not None and isinstance(action, torch_mod.Tensor):
        if action.is_cuda:
          act_t = action.detach().contiguous()
          torch_mod.cuda.current_stream(act_t.device).synchronize()
          act_j = jnp.from_dlpack(act_t)
        else:
          act_j = jnp.asarray(action.detach().numpy())
      else:
        act_j = jnp.asarray(action)
      act_j = self._ensure_on_jax_device(act_j)
      if (
          isinstance(self._env, _pae.PlanningAgentEnvironment)
          and act_j.shape[:-1] == (*self._batch_shape, self._N)
      ):
        act_j = datatypes.select_by_onehot(
            act_j, self._state.object_metadata.is_sdc, keepdims=False
        )
      wm_act = datatypes.Action(
          data=act_j,
          valid=self._ensure_on_jax_device(
              jnp.ones((*act_j.shape[:-1], 1), dtype=jnp.bool_)
          ),
      )

    if not self._state_exposed and not self._direct_active:
      # Donate ONLY the session's private sim_trajectory buffers!
      # Pass sim_trajectory=None in state_shell so XLA sees no aliased leaf.
      sim_traj = self._state.sim_trajectory
      state_shell = self._state.replace(sim_trajectory=None)
      self._state = self._jit_step_donate_sim(sim_traj, state_shell, wm_act, rng)
    else:
      self._state = self._jit_step_nodonate(self._state, wm_act, rng)
      self._state_exposed = False
      if self._direct_active:
        # Refresh direct CUDA pointers since JAX step allocated new sim buffers.
        self._jax_dirty = False
        self._jax_read_token = None
        self._direct_active = self._check_direct_cuda_eligibility(self._state)

    self._t += 1
    return self

  def _launch_direct_step(self, stream_ptr: int, act_ptr: int) -> None:
    lib, sp, lp = self._direct_lib, self._sim_ptrs, self._log_ptrs
    dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
    sdc_only = self._prefilled_nonsdc and self._sdc_idx_ptr != 0
    ptr_args = (
        (*sp, lp[5], lp[6], act_ptr, self._sdc_idx_ptr)
        if sdc_only
        else (*sp, *lp, act_ptr, self._is_sdc_ptr)
    )
    dims = (int(self._B), int(self._N), int(self._T), int(self._t))
    if self._dyn_kind == 'bicycle':
      fn = lib.WaymaxDirectBicycleStepSdcOnly if sdc_only else lib.WaymaxDirectBicycleStepSdc
      scalars = (*dims, float(dt), float(max_acc), float(max_steer), int(norm_act), int(allow_inj))
    else:
      fn = lib.WaymaxDirectStateStepSdcOnly if sdc_only else lib.WaymaxDirectStateStepSdc
      scalars = (*dims, int(allow_inj))
    err = int(fn(int(self._device_id), ctypes.c_void_p(stream_ptr), *_vps(ptr_args), *scalars))
    self._check_cuda_err('WaymaxDirect step', err)
    self._t += 1
    self._dirty = True
    self._last_stream = stream_ptr

  def history_window(
      self,
      hist_len: int = 11,
      *,
      as_torch: bool = False,
  ) -> tuple[Any, Any]:
    """Extracts the most recent ``hist_len`` simulated steps for all agents.

    Returns ``(vals, valid)`` where:
      - ``vals`` has shape ``(*batch_shape, 6, N, hist_len)`` float32
        containing ``(x, y, yaw, vel_x, vel_y, length)``.
      - ``valid`` has shape ``(*batch_shape, N, hist_len)`` bool.
    Timesteps outside ``[0, T - 1]`` are clamped to ``[0, T - 1]``.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    hist_len = int(hist_len)
    if hist_len < 1:
      raise ValueError(f'hist_len must be >= 1, got {hist_len}')
    w_start = self._t - hist_len + 1

    if self._cpu_active:
      outs, alloc_fn = self._alloc_cpu_cached(
          'hw',
          (self._batch_shape, self._N, hist_len),
          (((*self._batch_shape, 6, self._N, hist_len), np.float32), ((*self._batch_shape, self._N, hist_len), np.bool_)),
      )
      self._cpu_sess.history_window(hist_len, outs[0], outs[1])
      return tuple(self._wrap_cpu_outs(outs, alloc_fn, as_torch=as_torch))

    if self._direct_active and as_torch:
      torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()
      vals = torch_mod.empty((*self._batch_shape, 6, self._N, hist_len), dtype=torch_mod.float32, device=dev)
      valid = torch_mod.empty((*self._batch_shape, self._N, hist_len), dtype=torch_mod.bool, device=dev)
      sp = self._sim_ptrs
      in_ptrs = (sp[0], sp[1], sp[5], sp[3], sp[4], sp[8], sp[6], int(vals.data_ptr()), int(valid.data_ptr()))
      self._check_cuda_err(
          'WaymaxDirectSliceWindow',
          int(self._direct_lib.WaymaxDirectSliceWindow(
              int(self._device_id), ctypes.c_void_p(stream_ptr), *_vps(in_ptrs),
              int(self._B), int(self._N), int(self._T), int(hist_len), int(w_start),
          )),
      )
      self._dirty, self._last_stream = True, stream_ptr
      return vals, valid

    if self._direct_active and not as_torch:
      self.sync()
      cwin_fn = self._jit_cuda_hist_win_cache.get(hist_len)
      if cwin_fn is None:
        @jax.jit
        def _cslice_win(
            sx: jax.Array,
            sy: jax.Array,
            syaw: jax.Array,
            svx: jax.Array,
            svy: jax.Array,
            sl: jax.Array,
            sv: jax.Array,
            ws: jax.Array,
            _h: int = hist_len,
        ):
          return _ck.slice_window_cuda(
              sx, sy, syaw, svx, svy, sl, sv, ws, hist_len=_h
          )

        cwin_fn = _cslice_win
        self._jit_cuda_hist_win_cache[hist_len] = cwin_fn
      sim_t = self._state.sim_trajectory
      vals_j, valid_j = cwin_fn(
          sim_t.x,
          sim_t.y,
          sim_t.yaw,
          sim_t.vel_x,
          sim_t.vel_y,
          sim_t.length,
          sim_t.valid,
          self._gpu_i32(w_start),
      )
      self._jax_read_token = valid_j
      return vals_j, valid_j

    self.sync()
    win_fn = self._jit_hist_win_cache.get(hist_len)
    if win_fn is None:
      @jax.jit
      def _slice_win(
          sx: jax.Array,
          sy: jax.Array,
          syaw: jax.Array,
          svx: jax.Array,
          svy: jax.Array,
          sl: jax.Array,
          sv: jax.Array,
          ws: jax.Array,
          _h: int = hist_len,
      ):
        t_max = sx.shape[-1] - 1
        idx = jnp.clip(jnp.arange(_h, dtype=jnp.int32) + ws, 0, t_max)
        vals = jnp.stack(
            [
                jnp.take(sx, idx, axis=-1),
                jnp.take(sy, idx, axis=-1),
                jnp.take(syaw, idx, axis=-1),
                jnp.take(svx, idx, axis=-1),
                jnp.take(svy, idx, axis=-1),
                jnp.take(sl, idx, axis=-1),
            ],
            axis=-3,
        )
        return vals, jnp.take(sv, idx, axis=-1)

      win_fn = _slice_win
      self._jit_hist_win_cache[hist_len] = win_fn

    sim_t = self._state.sim_trajectory
    vals_j, valid_j = win_fn(
        sim_t.x,
        sim_t.y,
        sim_t.yaw,
        sim_t.vel_x,
        sim_t.vel_y,
        sim_t.length,
        sim_t.valid,
        jnp.int32(w_start),
    )
    if as_torch:
      torch_mod = _get_torch_required()
      return _jax_to_torch(vals_j, torch_mod), _jax_to_torch(valid_j, torch_mod)
    self._jax_read_token = valid_j
    return vals_j, valid_j

  def roadgraph_topk(
      self,
      topk: int = 2000,
      *,
      ref_xy: Any = None,
      as_torch: bool = False,
  ) -> Any:
    """Returns the ``topk`` closest roadgraph points to SDC (or ``ref_xy``).

    When ``as_torch=True`` on the direct CUDA path (``1 <= topk <= 2048``),
    runs directly on PyTorch's active CUDA stream with zero host sync and
    returns a dict ``{'x','y','z','dir_x','dir_y','dir_z','types','ids','valid'}``
    of PyTorch CUDA tensors. When ``as_torch=False``, returns a Waymax
    :class:`~waymax.datatypes.RoadgraphPoints`.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    topk = int(topk)

    if self._cpu_active and self._P > 0:
      if topk > self._P:
        raise NotImplementedError('Not enough points in roadgraph.')
      if topk == self._P and not as_torch:
        return self._state.roadgraph_points
      if 1 <= topk < self._P:
        ref_np: np.ndarray | None = None
        if ref_xy is not None:
          torch_mod = _get_torch_if_loaded()
          if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
            ref_np = _as_c_host_array(
                ref_xy.detach().cpu().numpy(), np.float32
            )
          else:
            ref_np = _as_c_host_array(ref_xy, np.float32)
          exp_ref_shape = (*self._batch_shape, 2)
          if tuple(ref_np.shape) != exp_ref_shape:
            raise ValueError(
                f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_np.shape)}'
            )
        out_shape = (*self._batch_shape, topk)
        dts = (np.float32,) * 6 + (np.int32, np.int32, np.bool_)
        outs, alloc_fn = self._alloc_cpu_cached(
            'rg', (self._batch_shape, topk), [(out_shape, dt) for dt in dts]
        )
        self._cpu_sess.roadgraph_topk(topk, ref_np, outs)
        wrapped = self._wrap_cpu_outs(outs, alloc_fn, as_torch=as_torch)
        if as_torch:
          return dict(zip(_RG_DICT_KEYS, wrapped))
        return datatypes.RoadgraphPoints(
            x=wrapped[0], y=wrapped[1], z=wrapped[2],
            dir_x=wrapped[3], dir_y=wrapped[4], dir_z=wrapped[5],
            ids=wrapped[6], types=wrapped[7], valid=wrapped[8],
        )

    if (
        self._direct_active
        and as_torch
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
        and (ref_xy is not None or self._sdc_idx_ptr != 0)
    ):
      torch_mod, dev, cur_stream, stream_ptr = self._begin_direct_torch_stream()
      if ref_xy is None:
        ref_t = torch_mod.empty((*self._batch_shape, 2), dtype=torch_mod.float32, device=dev)
        self._check_cuda_err(
            'WaymaxDirectGatherSdcXy',
            int(self._direct_lib.WaymaxDirectGatherSdcXy(
                int(self._device_id), ctypes.c_void_p(stream_ptr),
                *_vps((self._sim_ptrs[0], self._sim_ptrs[1], self._sdc_idx_ptr, int(ref_t.data_ptr()))),
                int(self._B), int(self._N), int(self._T), int(self._t),
            )),
        )
      else:
        if isinstance(ref_xy, torch_mod.Tensor):
          ref_t = ref_xy.detach().to(device=dev, dtype=torch_mod.float32).contiguous()
        elif isinstance(ref_xy, jax.Array):
          ref_j = ref_xy if ref_xy.dtype == jnp.float32 else ref_xy.astype(jnp.float32)
          ref_t = _jax_to_torch(ref_j, torch_mod).to(device=dev, dtype=torch_mod.float32).contiguous()
        else:
          ref_t = torch_mod.as_tensor(np.ascontiguousarray(ref_xy, dtype=np.float32), dtype=torch_mod.float32, device=dev).contiguous()
        exp_ref_shape = (*self._batch_shape, 2)
        if tuple(ref_t.shape) != exp_ref_shape:
          raise ValueError(f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_t.shape)}')
        ref_t.record_stream(cur_stream)
      out_shape = (*self._batch_shape, topk)
      out_dts = (torch_mod.float32,) * 6 + (torch_mod.int32, torch_mod.int32, torch_mod.bool)
      out_ts = [torch_mod.empty(out_shape, dtype=dt, device=dev) for dt in out_dts]
      rgp = self._rg_ptrs
      rg_in_ptrs = (rgp[0], rgp[1], rgp[2], rgp[3], rgp[4], self._rg_dz_ptr, rgp[6], rgp[5], rgp[7])
      self._check_cuda_err(
          'WaymaxDirectRgTopk',
          int(self._direct_lib.WaymaxDirectRgTopk(
              int(self._device_id), ctypes.c_void_p(stream_ptr),
              *_vps(rg_in_ptrs), ctypes.c_void_p(int(ref_t.data_ptr())),
              *_vps([int(t.data_ptr()) for t in out_ts]), int(self._B), int(self._P), int(topk),
          )),
      )
      self._in_flight_refs.append(ref_t)
      self._dirty, self._last_stream = True, stream_ptr
      return dict(zip(('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'types', 'ids', 'valid'), out_ts))

    if (
        self._direct_active
        and not as_torch
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
        and (ref_xy is not None or self._sdc_idx_arr is not None)
    ):
      self.sync()
      has_ext_ref = ref_xy is not None
      ckey = (topk, has_ext_ref)
      crg_fn = self._jit_cuda_rg_topk_cache.get(ckey)
      if crg_fn is None:
        if has_ext_ref:
          @jax.jit
          def _crg_topk_ref(rg_pts, ref_pts, _k=topk):
            o = _ck.rg_topk_cuda(
                rg_pts.x, rg_pts.y, rg_pts.z,
                rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
                rg_pts.types, rg_pts.ids, rg_pts.valid,
                ref_pts, topk=_k,
            )
            return datatypes.RoadgraphPoints(
                x=o[0], y=o[1], z=o[2],
                dir_x=o[3], dir_y=o[4], dir_z=o[5],
                types=o[6], ids=o[7], valid=o[8],
            )
          crg_fn = _crg_topk_ref
        else:
          @jax.jit
          def _crg_topk_sdc(sx, sy, sdc_i, tc, rg_pts, _k=topk):
            o = _ck.rg_topk_sdc_cuda(
                sx, sy, sdc_i, tc,
                rg_pts.x, rg_pts.y, rg_pts.z,
                rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
                rg_pts.types, rg_pts.ids, rg_pts.valid,
                topk=_k,
            )
            return datatypes.RoadgraphPoints(
                x=o[0], y=o[1], z=o[2],
                dir_x=o[3], dir_y=o[4], dir_z=o[5],
                types=o[6], ids=o[7], valid=o[8],
            )
          crg_fn = _crg_topk_sdc
        self._jit_cuda_rg_topk_cache[ckey] = crg_fn

      rg_pts = self._state.roadgraph_points
      if has_ext_ref:
        ref_j = self._convert_ref_xy_to_jax(ref_xy)
        return crg_fn(rg_pts, ref_j)
      sim_t = self._state.sim_trajectory
      out_rg = crg_fn(
          sim_t.x, sim_t.y, self._sdc_idx_arr, self._gpu_i32(self._t), rg_pts
      )
      self._jax_read_token = out_rg.valid
      return out_rg

    from waymax.datatypes import roadgraph as _rg

    # Fast cached JIT avoiding a 240 MiB _jit_mask_after_t copy on GPU when
    # as_torch=False (only reads current timestep SDC xy and roadgraph_points).
    self.sync()
    has_ext_ref = ref_xy is not None
    cache_k = (topk, has_ext_ref)
    rg_fn = self._jit_rg_topk_cache.get(cache_k)
    if rg_fn is None:
      if has_ext_ref:
        @jax.jit
        def _rg_topk_ref(rg_pts, ref_pts, _k=topk):
          return _rg.filter_topk_roadgraph_points(rg_pts, ref_pts, _k)

        rg_fn = _rg_topk_ref
      else:
        @jax.jit
        def _rg_topk_sdc(sx, sy, is_sdc_m, ts_i, rg_pts, _k=topk):
          cx = datatypes.dynamic_slice(sx, ts_i, 1, axis=-1)[..., 0]
          cy = datatypes.dynamic_slice(sy, ts_i, 1, axis=-1)[..., 0]
          ref_x = datatypes.select_by_onehot(cx, is_sdc_m, keepdims=False)
          ref_y = datatypes.select_by_onehot(cy, is_sdc_m, keepdims=False)
          ref_pts = jnp.stack([ref_x, ref_y], axis=-1)
          return _rg.filter_topk_roadgraph_points(rg_pts, ref_pts, _k)

        rg_fn = _rg_topk_sdc
      self._jit_rg_topk_cache[cache_k] = rg_fn

    if has_ext_ref:
      ref_j = self._convert_ref_xy_to_jax(ref_xy)
      filtered = rg_fn(self._state.roadgraph_points, ref_j)
    else:
      st = self._state if not self._cpu_active else self._materialize_cpu_state()
      filtered = rg_fn(
          st.sim_trajectory.x,
          st.sim_trajectory.y,
          st.object_metadata.is_sdc,
          self._gpu_i32(self._t) if self._direct_active else jnp.int32(self._t),
          st.roadgraph_points,
      )
      if not as_torch:
        self._jax_read_token = filtered.valid
    if as_torch:
      torch_mod = _get_torch_required()
      return {k: _jax_to_torch(getattr(filtered, k), torch_mod) for k in _RG_DICT_KEYS}
    return filtered

  def step_metrics(self) -> types.Metrics:
    """Computes single-step ``env.metrics(state)`` at the current timestep."""
    res = self._jit_metrics(self._snapshot_state(expose=False))
    if res and not self._cpu_active:
      self._jax_read_token = next(iter(res.values())).valid
    return res

  def evaluate_metrics(
      self,
      metrics_to_run: Sequence[str] | None = None,
      *,
      rollout_num_steps: int | None = None,
      start_step: int | None = None,
      as_torch: bool = False,
  ) -> dict[str, Any]:
    """Evaluates all rollout step metrics in a single fused pass.

    When ``as_torch=False`` (default), returns ``dict[str, MetricResult]`` with
    per-field shape ``(rollout_num_steps, *batch_shape)``.
    When ``as_torch=True``, returns ``dict[str, tuple[torch.Tensor, torch.Tensor]]``
    mapping ``metric_name -> (value, valid)`` directly on PyTorch's active CUDA
    stream with zero host synchronization when on the direct CUDA path.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    eff_init = self._init_steps
    eff_start = int(start_step) if start_step is not None else eff_init
    eff_steps = (
        int(rollout_num_steps)
        if rollout_num_steps is not None
        else max(1, self._t - eff_start + 1)
    )
    if eff_steps < 1:
      raise ValueError(f'rollout_num_steps must be >= 1, got {eff_steps}')

    if metrics_to_run is not None:
      req_metrics = tuple(metrics_to_run)
    elif hasattr(self._env, 'config'):
      req_metrics = tuple(self._env.config.metrics.metrics_to_run)
    else:
      req_metrics = tuple(_config.MetricsConfig().metrics_to_run)

    if (
        self._cpu_active
        and eff_start >= 0
        and (eff_start + eff_steps - 1) <= self._t
        and self._active_math_exact() == self._cpu_math_exact
    ):
      eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
          self._check_cpu_session_metric_mask(req_metrics)
      )
      if eligible:
        out_shape = (eff_steps, *self._batch_shape)
        active_specs: list[tuple[tuple[int, ...], Any]] = []
        active_slots: list[int] = []
        for idx_m in range(7):
          if mask & (1 << idx_m):
            active_specs.append((out_shape, np.float32))
            active_specs.append((out_shape, np.bool_))
            active_slots.append(idx_m)
        views = _alloc_aligned_host_views(active_specs)
        out_list: list[np.ndarray | None] = [None] * 14
        for pos, idx_m in enumerate(active_slots):
          out_list[2 * idx_m] = views[2 * pos]
          out_list[2 * idx_m + 1] = views[2 * pos + 1]
        self._cpu_sess.evaluate_metrics(
            int(eff_start),
            int(eff_steps),
            int(eff_init),
            int(mask),
            float(kim_dt),
            float(kim_max_acc),
            float(kim_max_steer),
            out_list,
        )
        res_map: dict[str, Any] = {}
        if as_torch:
          torch_mod = _get_torch_required()
          for pos, idx_m in enumerate(active_slots):
            name = _STD_METRIC_ORDER[idx_m]
            res_map[name] = (
                torch_mod.from_numpy(views[2 * pos]),
                torch_mod.from_numpy(views[2 * pos + 1]),
            )
        else:
          for pos, idx_m in enumerate(active_slots):
            name = _STD_METRIC_ORDER[idx_m]
            res_map[name] = _metrics.MetricResult.create_and_validate(
                self._wrap_cpu_jax(views[2 * pos]),
                self._wrap_cpu_jax(views[2 * pos + 1]),
            )
        if custom_names:
          st = self._materialize_cpu_state()
          custom_res = _evaluate_rollout_metrics(
              st,
              self._env,
              rollout_num_steps=eff_steps,
              start_step=eff_start,
              metrics_to_run=custom_names,
              init_steps=eff_init,
          )
          if as_torch:
            torch_mod = _get_torch_required()
            for k, v in custom_res.items():
              res_map[k] = (
                  _jax_to_torch(v.value, torch_mod),
                  _jax_to_torch(v.valid, torch_mod),
              )
          else:
            res_map.update(custom_res)
        return {name: res_map[name] for name in req_metrics}

    # Zero-sync direct CUDA stream path for PyTorch consumers!
    # When _prefilled_nonsdc is active, only evaluate direct unmasked sim_trajectory
    # up to self._t (queries extending into future unstepped slots fall back to
    # masked state so prefilled non-SDC trajectories never leak into metrics).
    if (
        self._direct_active
        and as_torch
        and eff_start >= 0
        and (not self._prefilled_nonsdc or (eff_start + eff_steps - 1) <= self._t)
    ):
      with _pae._precision_ctx(self._env.config.precision_mode):
        eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
            _pae._check_fused_sdc_cuda_eligibility(
                req_metrics, self._state, require_all7=False
            )
        )
      need_route, need_offroad = bool(mask & _ck._ROUTE_METRIC_MASK), bool(mask & 0x01)
      if (
          eligible
          and not custom_names
          and (not need_offroad or bool(self._rg_ptrs))
          and (not need_route or bool(self._sp_ptrs))
      ):
        torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()

        sp, lp = self._sim_ptrs, self._log_ptrs
        rgp = self._rg_ptrs if self._rg_ptrs else (0,) * 8
        has_sp = 1 if (need_route and bool(self._sp_ptrs)) else 0
        spp = self._sp_ptrs if has_sp else (0,) * 5
        in_ptrs = (
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[8], sp[9], sp[6],
            lp[0], lp[1], lp[5], self._is_sdc_ptr, *rgp, *spp,
        )

        chunk_results: list[dict[str, tuple[Any, Any]]] = []
        for off in range(0, eff_steps, 128):
          c_len = min(128, eff_steps - off)
          out_shape = (*self._batch_shape, c_len)
          val_bufs: list[Any] = []
          msk_bufs: list[Any] = []
          out_ptrs: list[int] = []
          for idx_m in range(7):
            if mask & (1 << idx_m):
              vb = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
              mb = torch_mod.empty(out_shape, dtype=torch_mod.bool, device=dev)
              val_bufs.append(vb)
              msk_bufs.append(mb)
              out_ptrs.extend((int(vb.data_ptr()), int(mb.data_ptr())))
            else:
              val_bufs.append(None)
              msk_bufs.append(None)
              out_ptrs.extend((0, 0))

          self._check_cuda_err(
              'WaymaxDirectEvalRolloutMetricsSdc',
              int(self._direct_lib.WaymaxDirectEvalRolloutMetricsSdc(
                  int(self._device_id), ctypes.c_void_p(stream_ptr),
                  *_vps(in_ptrs), *_vps(out_ptrs),
                  int(self._B), int(self._N), int(self._T), int(self._P),
                  int(self._M_paths if has_sp else 0), int(self._L_pts if has_sp else 0),
                  int(eff_start + off), int(c_len), int(eff_init),
                  float(kim_dt), float(kim_max_acc), float(kim_max_steer),
                  int(mask), int(has_sp),
              )),
          )
          chunk_results.append({
              name: (val_bufs[idx_m].movedim(-1, 0), msk_bufs[idx_m].movedim(-1, 0))
              for idx_m, name in enumerate(_STD_METRIC_ORDER)
              if mask & (1 << idx_m)
          })

        self._dirty = True
        self._last_stream = stream_ptr
        if len(chunk_results) == 1:
          return {name: chunk_results[0][name] for name in req_metrics}
        return {
            name: (
                torch_mod.cat([c[name][0] for c in chunk_results], dim=0),
                torch_mod.cat([c[name][1] for c in chunk_results], dim=0),
            )
            for name in req_metrics
        }

    # General / JAX path: sync direct stream once, then evaluate via cached JIT.
    st = self._snapshot_state(expose=False)
    active_mode = _mode.get_precision_mode(
        getattr(getattr(self._env, 'config', None), 'precision_mode', None)
    )
    cache_key = (req_metrics, eff_steps, eff_start, eff_init, active_mode)
    eval_fn = self._jit_eval_rollout_cache.get(cache_key)
    if eval_fn is None:
      def _eval(s, _m=req_metrics, _n=eff_steps, _st=eff_start, _in=eff_init):
        return _evaluate_rollout_metrics(
            s,
            self._env,
            rollout_num_steps=_n,
            start_step=_st,
            metrics_to_run=_m,
            init_steps=_in,
        )

      eval_fn = _mode.mode_aware_jit(_eval)
      self._jit_eval_rollout_cache[cache_key] = eval_fn

    res: dict[str, _metrics.MetricResult] = eval_fn(st)
    if as_torch:
      torch_mod = _get_torch_required()
      return {
          k: (_jax_to_torch(v.value, torch_mod), _jax_to_torch(v.valid, torch_mod))
          for k, v in res.items()
      }
    if res and not self._cpu_active:
      self._jax_read_token = next(iter(res.values())).valid
    return res

  def close(self) -> None:
    """Synchronizes pending GPU work and releases cached state references."""
    self.sync()
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    self._state = None
    self._direct_active = False
    self._prefilled_nonsdc = False
    self._jax_dirty = False
    self._jax_device = None
    self._gpu_i32_cache.clear()
    self._close_cpu_session()
    self._sim_ptrs = ()
    self._log_ptrs = ()
    self._rg_ptrs = ()
    self._rg_dz_ptr = 0
    self._sp_ptrs = ()
    self._is_sdc_ptr = 0
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0
    self._in_flight_refs.clear()

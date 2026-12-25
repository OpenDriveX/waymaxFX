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

from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, dynamics
from waymax import metrics as _metrics
from waymax import mode as _mode
from waymax.env import abstract_environment
from waymax.env import planning_agent_environment as _pae
from waymax.env import typedefs as types
from waymax.env.rollout import evaluate_rollout_metrics as _evaluate_rollout_metrics

_STD_METRIC_ORDER = (
    'offroad',
    'overlap',
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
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
    return torch_mod.from_dlpack(arr)
  except Exception:  # noqa: BLE001
    return torch_mod.from_numpy(np.asarray(arr))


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
    self._dyn_kind: str = ''  # 'bicycle' or 'state'
    self._dyn_params: tuple[float, float, float, int, int] = (0.1, 6.0, 0.3, 0, 1)
    self._dirty: bool = False
    self._last_stream: int = 0
    self._state_exposed: bool = False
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

    # Lazily compiled JAX helpers (compiled once per static shape).
    self._jit_reset = jax.jit(env.reset)
    self._jit_prefill_reset = self._make_prefill_reset(
        self._init_steps,
        bool(getattr(getattr(env, 'config', None), 'allow_new_objects_after_warmup', True)),
    )
    self._jit_mask_after_t = self._make_mask_after_t()
    self._jit_step_nodonate = jax.jit(env.step)
    self._jit_step_donate_sim = self._make_donate_sim_step(env)
    self._jit_metrics = jax.jit(env.metrics)
    self._jit_eval_rollout_cache: dict[tuple[Any, ...], Any] = {}

    if state is not None:
      self.reset(state)

  @staticmethod
  def _make_prefill_reset(init_steps: int, allow_injection: bool):
    def _fn(log_traj: datatypes.Trajectory, is_sdc: jax.Array):
      return _ck.reset_sim_traj_prefill_nonsdc_cuda(
          log_traj.x,
          log_traj.y,
          log_traj.z,
          log_traj.vel_x,
          log_traj.vel_y,
          log_traj.yaw,
          log_traj.valid,
          log_traj.timestamp_micros,
          log_traj.length,
          log_traj.width,
          log_traj.height,
          is_sdc,
          init_steps=init_steps,
          allow_injection=allow_injection,
      )

    return jax.jit(_fn)

  @staticmethod
  def _make_mask_after_t():
    def _fn(sim_traj: datatypes.Trajectory, t_cur: jax.Array):
      num_t = sim_traj.num_timesteps
      keep = jnp.arange(num_t, dtype=jnp.int32) <= t_cur
      return datatypes.Trajectory(
          x=jnp.where(keep, sim_traj.x, jnp.float32(-1.0)),
          y=jnp.where(keep, sim_traj.y, jnp.float32(-1.0)),
          z=jnp.where(keep, sim_traj.z, jnp.float32(-1.0)),
          vel_x=jnp.where(keep, sim_traj.vel_x, jnp.float32(-1.0)),
          vel_y=jnp.where(keep, sim_traj.vel_y, jnp.float32(-1.0)),
          yaw=jnp.where(keep, sim_traj.yaw, jnp.float32(-1.0)),
          valid=jnp.where(keep, sim_traj.valid, False),
          timestamp_micros=jnp.where(keep, sim_traj.timestamp_micros, jnp.int32(-1)),
          length=jnp.where(keep, sim_traj.length, jnp.float32(-1.0)),
          width=jnp.where(keep, sim_traj.width, jnp.float32(-1.0)),
          height=jnp.where(keep, sim_traj.height, jnp.float32(-1.0)),
      )

    return jax.jit(_fn)

  @staticmethod
  def _make_donate_sim_step(env: abstract_environment.AbstractEnvironment):
    def _fn(sim_traj, state_shell, action, rng):
      st = state_shell.replace(sim_trajectory=sim_traj)
      return env.step(st, action, rng)

    return jax.jit(_fn, donate_argnums=(0,))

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

  def _make_ts(self) -> jax.Array:
    if not self._ts_shape:
      return jnp.asarray(self._t, dtype=jnp.int32)
    return jnp.full(self._ts_shape, self._t, dtype=jnp.int32)

  def _snapshot_state(self, *, expose: bool) -> datatypes.SimulatorState:
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    self.sync()
    cur_ts = self._make_ts()
    if self._prefilled_nonsdc and self._t < self._T - 1:
      # Mask future prefilled non-SDC slots (> self._t) on a fresh copy so
      # mid-episode inspection matches PlanningAgentEnvironment bit-for-bit
      # while keeping the live session buffer intact for subsequent steps.
      masked_sim = self._jit_mask_after_t(
          self._state.sim_trajectory, jnp.int32(self._t)
      )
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
    sim_arrs = (
        cloned_sim.x, cloned_sim.y, cloned_sim.z, cloned_sim.vel_x, cloned_sim.vel_y,
        cloned_sim.yaw, cloned_sim.valid, cloned_sim.timestamp_micros,
        cloned_sim.length, cloned_sim.width, cloned_sim.height,
    )
    s_ptrs = tuple(_cuda_ptr(a) for a in sim_arrs)
    if any(p is None for p in s_ptrs):
      self._direct_active = False
    else:
      self._sim_ptrs = tuple(int(p) for p in s_ptrs)  # type: ignore[arg-type]

  @property
  def state(self) -> datatypes.SimulatorState:
    """Returns an up-to-date Waymax ``SimulatorState`` (syncing stream once)."""
    return self._snapshot_state(expose=True)

  def _env_supports_direct_cuda(self) -> bool:
    lib = _ck.get_direct_lib()
    if lib is None:
      return False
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
      return False

    prec = env.config.precision_mode
    ctx = (
        _mode.precision_mode(prec)
        if prec is not None
        else _mode.precision_mode(_mode.get_precision_mode())
    )
    with ctx:
      if _mode.is_math_exact():
        return False

    wdyn = env._planning_agent_dynamics.wrapped_dynamics
    allow_inj = 1 if bool(env.config.allow_new_objects_after_warmup) else 0
    if (
        type(wdyn) is dynamics.InvertibleBicycleModel
        and 'compute_update' not in wdyn.__dict__
    ):
      self._dyn_kind = 'bicycle'
      self._dyn_params = (
          float(wdyn._dt),
          float(wdyn._max_accel),
          float(wdyn._max_steering),
          1 if bool(wdyn._normalize_actions) else 0,
          allow_inj,
      )
    elif (
        type(wdyn) is dynamics.StateDynamics
        and 'compute_update' not in wdyn.__dict__
    ):
      self._dyn_kind = 'state'
      self._dyn_params = (0.1, 0.0, 0.0, 0, allow_inj)
    else:
      return False
    self._direct_lib = lib
    return True

  def _cache_cuda_pointers(
      self, st: Any, *, sdc_idx_arr: Any = None, already_synced: bool = False
  ) -> bool:
    sim_t = st.sim_trajectory
    log_t = st.log_trajectory
    if self._B <= 0 or sim_t.num_objects <= 0 or sim_t.num_timesteps <= 0:
      return False
    f32_req = (
        sim_t.x, sim_t.y, sim_t.z, sim_t.vel_x, sim_t.vel_y, sim_t.yaw,
        sim_t.length, sim_t.width, sim_t.height,
        log_t.x, log_t.y, log_t.vel_x, log_t.vel_y, log_t.yaw,
    )
    if any(a.dtype != jnp.float32 for a in f32_req):
      return False
    if (
        sim_t.valid.dtype != jnp.bool_
        or log_t.valid.dtype != jnp.bool_
        or sim_t.timestamp_micros.dtype != jnp.int32
        or log_t.timestamp_micros.dtype != jnp.int32
        or st.object_metadata.is_sdc.dtype != jnp.bool_
    ):
      return False

    if not already_synced:
      jax.block_until_ready(sim_t)
    sim_arrs = (
        sim_t.x, sim_t.y, sim_t.z, sim_t.vel_x, sim_t.vel_y, sim_t.yaw,
        sim_t.valid, sim_t.timestamp_micros, sim_t.length, sim_t.width, sim_t.height,
    )
    log_arrs = (
        log_t.x, log_t.y, log_t.vel_x, log_t.vel_y, log_t.yaw,
        log_t.valid, log_t.timestamp_micros,
    )
    s_ptrs = tuple(_cuda_ptr(a) for a in sim_arrs)
    l_ptrs = tuple(_cuda_ptr(a) for a in log_arrs)
    is_sdc_p = _cuda_ptr(st.object_metadata.is_sdc)
    if any(p is None for p in s_ptrs) or any(p is None for p in l_ptrs) or is_sdc_p is None:
      return False
    if s_ptrs[0] == l_ptrs[0]:
      sim_t = jax.tree.map(jnp.array, sim_t)
      jax.block_until_ready(sim_t)
      self._state = st.replace(sim_trajectory=sim_t)
      sim_arrs = (
          sim_t.x, sim_t.y, sim_t.z, sim_t.vel_x, sim_t.vel_y, sim_t.yaw,
          sim_t.valid, sim_t.timestamp_micros, sim_t.length, sim_t.width, sim_t.height,
      )
      s_ptrs = tuple(_cuda_ptr(a) for a in sim_arrs)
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
    self._rg_ptrs = ()
    self._rg_dz_ptr = 0
    self._P = 0
    if (
        rg is not None
        and rg.num_points > 0
        and rg.x.dtype == jnp.float32
        and rg.y.dtype == jnp.float32
        and rg.z.dtype == jnp.float32
        and rg.dir_x.dtype == jnp.float32
        and rg.dir_y.dtype == jnp.float32
        and rg.dir_z.dtype == jnp.float32
        and rg.ids.dtype == jnp.int32
        and rg.types.dtype == jnp.int32
        and rg.valid.dtype == jnp.bool_
    ):
      rg_arrs = (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid)
      # Ensure async JAX H2D transfers (e.g. jax.device_put) have completed
      # before PyTorch's CUDA stream dereferences these raw pointers.
      jax.block_until_ready((*rg_arrs, rg.dir_z))
      rg_p = tuple(_cuda_ptr(a) for a in rg_arrs)
      dz_p = _cuda_ptr(rg.dir_z)
      if all(p is not None for p in rg_p) and dz_p is not None:
        self._rg_ptrs = tuple(int(p) for p in rg_p)  # type: ignore[arg-type]
        self._rg_dz_ptr = int(dz_p)
        self._P = int(rg.num_points)

    sp = st.sdc_paths
    self._sp_ptrs = ()
    self._M_paths = 0
    self._L_pts = 0
    if (
        sp is not None
        and sp.num_paths > 0
        and sp.num_points_per_path > 0
        and sp.x.dtype == jnp.float32
        and sp.y.dtype == jnp.float32
        and sp.arc_length.dtype == jnp.float32
        and sp.valid.dtype == jnp.bool_
        and sp.on_route.dtype == jnp.bool_
    ):
      sp_arrs = (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route)
      jax.block_until_ready(sp_arrs)
      sp_p = tuple(_cuda_ptr(a) for a in sp_arrs)
      if all(p is not None for p in sp_p):
        self._sp_ptrs = tuple(int(p) for p in sp_p)  # type: ignore[arg-type]
        self._M_paths = int(sp.num_paths)
        self._L_pts = int(sp.num_points_per_path)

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
    self._dirty = False
    self._last_stream = 0
    self._state_exposed = False
    self._prefilled_nonsdc = False
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0

    # Zero-copy fast CUDA reset: allocates ONLY the 11 private sim_trajectory
    # buffers (never copying roadgraph_points or log_trajectory!) and pre-fills
    # deterministic non-SDC trajectories in 1 coalesced pass so step() only
    # needs to update 1 SDC slot per scenario (~4 us/step!).
    if rng is None and self._env_supports_direct_cuda():
      log_t = state.log_trajectory
      is_sdc = state.object_metadata.is_sdc
      batch_shape = tuple(state.shape)
      b_flat = math.prod(batch_shape) if batch_shape else 1
      if (
          b_flat > 0
          and log_t.num_objects == int(self._env.config.max_num_objects)
          and log_t.num_objects > 0
          and log_t.num_timesteps >= self._init_steps
          and self._init_steps >= 1
          and all(
              a.dtype == jnp.float32
              for a in (
                  log_t.x, log_t.y, log_t.z, log_t.vel_x, log_t.vel_y,
                  log_t.yaw, log_t.length, log_t.width, log_t.height,
              )
          )
          and log_t.valid.dtype == jnp.bool_
          and log_t.timestamp_micros.dtype == jnp.int32
          and is_sdc.dtype == jnp.bool_
          and hasattr(log_t.x, '__cuda_array_interface__')
      ):
        u12 = self._jit_prefill_reset(log_t, is_sdc)
        sdc_idx = u12[11]
        # Single host sync for reset: also checks if any synthetic scenario has >1 SDC.
        sdc_idx_np = np.asarray(sdc_idx)
        if not np.any(sdc_idx_np == -2):
          new_sim = datatypes.Trajectory(
              x=u12[0],
              y=u12[1],
              z=u12[2],
              vel_x=u12[3],
              vel_y=u12[4],
              yaw=u12[5],
              valid=u12[6],
              timestamp_micros=u12[7],
              length=u12[8],
              width=u12[9],
              height=u12[10],
          )
          ts = jnp.asarray(self._init_steps - 1, dtype=jnp.int32)
          st = _pae.PlanningAgentSimulatorState(
              sim_trajectory=new_sim,
              log_trajectory=log_t,
              log_traffic_light=state.log_traffic_light,
              object_metadata=state.object_metadata,
              timestep=ts,
              roadgraph_points=state.roadgraph_points,
              sdc_paths=state.sdc_paths,
              sim_agent_actor_states=[],
          )
          self._state = st
          self._batch_shape = batch_shape
          self._ts_shape = ()
          self._B = b_flat
          self._N = int(log_t.num_objects)
          self._T = int(log_t.num_timesteps)
          self._t = self._init_steps - 1
          if (
              self._cache_cuda_pointers(
                  st, sdc_idx_arr=sdc_idx, already_synced=True
              )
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
    self._direct_active = self._check_direct_cuda_eligibility(st)
    return self

  def _ensure_stream_order(self, stream_ptr: int) -> None:
    if self._dirty and stream_ptr != self._last_stream:
      self.sync()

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

    if self._direct_active and rng is None:
      act_raw = action.data if isinstance(action, datatypes.Action) else action
      exp_dim = 2 if self._dyn_kind == 'bicycle' else 5
      shape_ok = (
          hasattr(act_raw, 'shape')
          and tuple(act_raw.shape) == (*self._batch_shape, exp_dim)
      )
      if shape_ok:
        if self._state_exposed:
          self._clone_private_sim_trajectory()
        if not self._direct_active:
          pass
        else:
          torch_mod = _get_torch_if_loaded()
          if torch_mod is not None and isinstance(act_raw, torch_mod.Tensor):
            orig_act = act_raw
            if not act_raw.is_cuda or act_raw.device.index != self._device_id:
              act_raw = act_raw.detach().to(
                  device=torch_mod.device('cuda', self._device_id),
                  dtype=torch_mod.float32,
              )
            else:
              act_raw = act_raw.detach()
              if act_raw.dtype != torch_mod.float32:
                act_raw = act_raw.to(torch_mod.float32)
            if not act_raw.is_contiguous():
              act_raw = act_raw.contiguous()
            cur_stream = torch_mod.cuda.current_stream(act_raw.device)
            stream_ptr = int(cur_stream.cuda_stream)
            self._ensure_stream_order(stream_ptr)
            act_raw.record_stream(cur_stream)
            self._launch_direct_step(stream_ptr, int(act_raw.data_ptr()))
            if act_raw is not orig_act:
              self._in_flight_refs.append(act_raw)
            return self
          elif isinstance(act_raw, jax.Array) and act_raw.dtype == jnp.float32:
            act_raw.block_until_ready()
            act_ptr = _cuda_ptr(act_raw)
            if act_ptr is not None:
              self._ensure_stream_order(0)
              self._launch_direct_step(0, act_ptr)
              self._in_flight_refs.append(act_raw)
              return self
          elif hasattr(act_raw, '__cuda_array_interface__'):
            cai = act_raw.__cuda_array_interface__
            if np.dtype(cai['typestr']) == np.float32:
              act_ptr = _cuda_ptr(act_raw)
              if act_ptr is not None:
                self._ensure_stream_order(0)
                self._launch_direct_step(0, act_ptr)
                self._in_flight_refs.append(act_raw)
                return self
          elif isinstance(act_raw, np.ndarray) and self._jax_device is not None:
            act_j = jax.device_put(
                np.ascontiguousarray(act_raw, dtype=np.float32), self._jax_device
            )
            act_j.block_until_ready()
            act_ptr = _cuda_ptr(act_j)
            if act_ptr is not None:
              self._ensure_stream_order(0)
              self._launch_direct_step(0, act_ptr)
              self._in_flight_refs.append(act_j)
              return self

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
      wm_act = action
    else:
      torch_mod = _get_torch_if_loaded()
      if torch_mod is not None and isinstance(action, torch_mod.Tensor):
        if action.is_cuda:
          act_j = jnp.from_dlpack(action.detach().contiguous())
        else:
          act_j = jnp.asarray(action.detach().numpy())
      else:
        act_j = jnp.asarray(action)
      if (
          isinstance(self._env, _pae.PlanningAgentEnvironment)
          and act_j.shape[:-1] == (*self._batch_shape, self._N)
      ):
        act_j = datatypes.select_by_onehot(
            act_j, self._state.object_metadata.is_sdc, keepdims=False
        )
      wm_act = datatypes.Action(
          data=act_j,
          valid=jnp.ones((*self._batch_shape, 1), dtype=jnp.bool_),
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
        self._direct_active = self._check_direct_cuda_eligibility(self._state)

    self._t += 1
    return self

  def _launch_direct_step(self, stream_ptr: int, act_ptr: int) -> None:
    lib = self._direct_lib
    sp = self._sim_ptrs
    lp = self._log_ptrs
    dev_id = int(self._device_id)
    dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
    if self._dyn_kind == 'bicycle':
      if self._prefilled_nonsdc and self._sdc_idx_ptr != 0:
        err = int(
            lib.WaymaxDirectBicycleStepSdcOnly(
                dev_id,
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(sp[0]),
                ctypes.c_void_p(sp[1]),
                ctypes.c_void_p(sp[2]),
                ctypes.c_void_p(sp[3]),
                ctypes.c_void_p(sp[4]),
                ctypes.c_void_p(sp[5]),
                ctypes.c_void_p(sp[6]),
                ctypes.c_void_p(sp[7]),
                ctypes.c_void_p(sp[8]),
                ctypes.c_void_p(sp[9]),
                ctypes.c_void_p(sp[10]),
                ctypes.c_void_p(lp[5]),
                ctypes.c_void_p(lp[6]),
                ctypes.c_void_p(act_ptr),
                ctypes.c_void_p(self._sdc_idx_ptr),
                int(self._B),
                int(self._N),
                int(self._T),
                int(self._t),
                float(dt),
                float(max_acc),
                float(max_steer),
                int(norm_act),
                int(allow_inj),
            )
        )
      else:
        err = int(
            lib.WaymaxDirectBicycleStepSdc(
                dev_id,
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(sp[0]),
                ctypes.c_void_p(sp[1]),
                ctypes.c_void_p(sp[2]),
                ctypes.c_void_p(sp[3]),
                ctypes.c_void_p(sp[4]),
                ctypes.c_void_p(sp[5]),
                ctypes.c_void_p(sp[6]),
                ctypes.c_void_p(sp[7]),
                ctypes.c_void_p(sp[8]),
                ctypes.c_void_p(sp[9]),
                ctypes.c_void_p(sp[10]),
                ctypes.c_void_p(lp[0]),
                ctypes.c_void_p(lp[1]),
                ctypes.c_void_p(lp[2]),
                ctypes.c_void_p(lp[3]),
                ctypes.c_void_p(lp[4]),
                ctypes.c_void_p(lp[5]),
                ctypes.c_void_p(lp[6]),
                ctypes.c_void_p(act_ptr),
                ctypes.c_void_p(self._is_sdc_ptr),
                int(self._B),
                int(self._N),
                int(self._T),
                int(self._t),
                float(dt),
                float(max_acc),
                float(max_steer),
                int(norm_act),
                int(allow_inj),
            )
        )
    else:
      if self._prefilled_nonsdc and self._sdc_idx_ptr != 0:
        err = int(
            lib.WaymaxDirectStateStepSdcOnly(
                dev_id,
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(sp[0]),
                ctypes.c_void_p(sp[1]),
                ctypes.c_void_p(sp[2]),
                ctypes.c_void_p(sp[3]),
                ctypes.c_void_p(sp[4]),
                ctypes.c_void_p(sp[5]),
                ctypes.c_void_p(sp[6]),
                ctypes.c_void_p(sp[7]),
                ctypes.c_void_p(sp[8]),
                ctypes.c_void_p(sp[9]),
                ctypes.c_void_p(sp[10]),
                ctypes.c_void_p(lp[5]),
                ctypes.c_void_p(lp[6]),
                ctypes.c_void_p(act_ptr),
                ctypes.c_void_p(self._sdc_idx_ptr),
                int(self._B),
                int(self._N),
                int(self._T),
                int(self._t),
                int(allow_inj),
            )
        )
      else:
        err = int(
            lib.WaymaxDirectStateStepSdc(
                dev_id,
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(sp[0]),
                ctypes.c_void_p(sp[1]),
                ctypes.c_void_p(sp[2]),
                ctypes.c_void_p(sp[3]),
                ctypes.c_void_p(sp[4]),
                ctypes.c_void_p(sp[5]),
                ctypes.c_void_p(sp[6]),
                ctypes.c_void_p(sp[7]),
                ctypes.c_void_p(sp[8]),
                ctypes.c_void_p(sp[9]),
                ctypes.c_void_p(sp[10]),
                ctypes.c_void_p(lp[0]),
                ctypes.c_void_p(lp[1]),
                ctypes.c_void_p(lp[2]),
                ctypes.c_void_p(lp[3]),
                ctypes.c_void_p(lp[4]),
                ctypes.c_void_p(lp[5]),
                ctypes.c_void_p(lp[6]),
                ctypes.c_void_p(act_ptr),
                ctypes.c_void_p(self._is_sdc_ptr),
                int(self._B),
                int(self._N),
                int(self._T),
                int(self._t),
                int(allow_inj),
            )
        )
    if err != 0:
      raise RuntimeError(f'WaymaxDirect step failed with CUDA error {err}')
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

    if self._direct_active and as_torch:
      torch_mod = _get_torch_required()
      dev = torch_mod.device('cuda', self._device_id)
      vals = torch_mod.empty(
          (*self._batch_shape, 6, self._N, hist_len),
          dtype=torch_mod.float32,
          device=dev,
      )
      valid = torch_mod.empty(
          (*self._batch_shape, self._N, hist_len),
          dtype=torch_mod.bool,
          device=dev,
      )
      stream_ptr = int(torch_mod.cuda.current_stream(dev).cuda_stream)
      self._ensure_stream_order(stream_ptr)
      sp = self._sim_ptrs
      err = int(
          self._direct_lib.WaymaxDirectSliceWindow(
              int(self._device_id),
              ctypes.c_void_p(stream_ptr),
              ctypes.c_void_p(sp[0]),   # sim_x
              ctypes.c_void_p(sp[1]),   # sim_y
              ctypes.c_void_p(sp[5]),   # sim_yaw
              ctypes.c_void_p(sp[3]),   # sim_vx
              ctypes.c_void_p(sp[4]),   # sim_vy
              ctypes.c_void_p(sp[8]),   # sim_l
              ctypes.c_void_p(sp[6]),   # sim_v
              ctypes.c_void_p(int(vals.data_ptr())),
              ctypes.c_void_p(int(valid.data_ptr())),
              int(self._B),
              int(self._N),
              int(self._T),
              int(hist_len),
              int(w_start),
          )
      )
      if err != 0:
        raise RuntimeError(f'WaymaxDirectSliceWindow failed with CUDA error {err}')
      self._dirty = True
      self._last_stream = stream_ptr
      return vals, valid

    self.sync()
    idx = jnp.clip(
        jnp.arange(w_start, w_start + hist_len, dtype=jnp.int32), 0, self._T - 1
    )
    sim_t = self._state.sim_trajectory
    vals_j = jnp.stack(
        [
            jnp.take(sim_t.x, idx, axis=-1),
            jnp.take(sim_t.y, idx, axis=-1),
            jnp.take(sim_t.yaw, idx, axis=-1),
            jnp.take(sim_t.vel_x, idx, axis=-1),
            jnp.take(sim_t.vel_y, idx, axis=-1),
            jnp.take(sim_t.length, idx, axis=-1),
        ],
        axis=-3,
    )
    valid_j = jnp.take(sim_t.valid, idx, axis=-1)
    if as_torch:
      torch_mod = _get_torch_required()
      return _jax_to_torch(vals_j, torch_mod), _jax_to_torch(valid_j, torch_mod)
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
    if (
        self._direct_active
        and as_torch
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
        and (ref_xy is not None or self._sdc_idx_ptr != 0)
    ):
      torch_mod = _get_torch_required()
      dev = torch_mod.device('cuda', self._device_id)
      cur_stream = torch_mod.cuda.current_stream(dev)
      stream_ptr = int(cur_stream.cuda_stream)
      self._ensure_stream_order(stream_ptr)
      if ref_xy is None:
        ref_t = torch_mod.empty((*self._batch_shape, 2), dtype=torch_mod.float32, device=dev)
        err_g = int(
            self._direct_lib.WaymaxDirectGatherSdcXy(
                int(self._device_id),
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(self._sim_ptrs[0]),
                ctypes.c_void_p(self._sim_ptrs[1]),
                ctypes.c_void_p(self._sdc_idx_ptr),
                ctypes.c_void_p(int(ref_t.data_ptr())),
                int(self._B),
                int(self._N),
                int(self._T),
                int(self._t),
            )
        )
        if err_g != 0:
          raise RuntimeError(f'WaymaxDirectGatherSdcXy failed with CUDA error {err_g}')
      else:
        if isinstance(ref_xy, torch_mod.Tensor):
          ref_t = ref_xy.detach().to(device=dev, dtype=torch_mod.float32).contiguous()
        elif isinstance(ref_xy, jax.Array):
          ref_j = ref_xy if ref_xy.dtype == jnp.float32 else ref_xy.astype(jnp.float32)
          ref_t = _jax_to_torch(ref_j, torch_mod).to(device=dev, dtype=torch_mod.float32).contiguous()
        else:
          ref_t = torch_mod.as_tensor(
              np.ascontiguousarray(ref_xy, dtype=np.float32),
              dtype=torch_mod.float32,
              device=dev,
          ).contiguous()
        exp_ref_shape = (*self._batch_shape, 2)
        if tuple(ref_t.shape) != exp_ref_shape:
          raise ValueError(
              f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_t.shape)}'
          )
        ref_t.record_stream(cur_stream)
      out_shape = (*self._batch_shape, topk)
      ox = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      oy = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      oz = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      odx = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      ody = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      odz = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
      otypes = torch_mod.empty(out_shape, dtype=torch_mod.int32, device=dev)
      oids = torch_mod.empty(out_shape, dtype=torch_mod.int32, device=dev)
      ovalid = torch_mod.empty(out_shape, dtype=torch_mod.bool, device=dev)
      rgp = self._rg_ptrs
      err = int(
          self._direct_lib.WaymaxDirectRgTopk(
              int(self._device_id),
              ctypes.c_void_p(stream_ptr),
              ctypes.c_void_p(rgp[0]),
              ctypes.c_void_p(rgp[1]),
              ctypes.c_void_p(rgp[2]),
              ctypes.c_void_p(rgp[3]),
              ctypes.c_void_p(rgp[4]),
              ctypes.c_void_p(self._rg_dz_ptr),
              ctypes.c_void_p(rgp[6]),  # rg_types
              ctypes.c_void_p(rgp[5]),  # rg_ids
              ctypes.c_void_p(rgp[7]),  # rg_valid
              ctypes.c_void_p(int(ref_t.data_ptr())),
              ctypes.c_void_p(int(ox.data_ptr())),
              ctypes.c_void_p(int(oy.data_ptr())),
              ctypes.c_void_p(int(oz.data_ptr())),
              ctypes.c_void_p(int(odx.data_ptr())),
              ctypes.c_void_p(int(ody.data_ptr())),
              ctypes.c_void_p(int(odz.data_ptr())),
              ctypes.c_void_p(int(otypes.data_ptr())),
              ctypes.c_void_p(int(oids.data_ptr())),
              ctypes.c_void_p(int(ovalid.data_ptr())),
              int(self._B),
              int(self._P),
              int(topk),
          )
      )
      if err != 0:
        raise RuntimeError(f'WaymaxDirectRgTopk failed with CUDA error {err}')
      self._in_flight_refs.append(ref_t)
      self._dirty = True
      self._last_stream = stream_ptr
      return {
          'x': ox, 'y': oy, 'z': oz,
          'dir_x': odx, 'dir_y': ody, 'dir_z': odz,
          'types': otypes, 'ids': oids, 'valid': ovalid,
      }

    from waymax.datatypes import roadgraph as _rg

    st = self._snapshot_state(expose=False)
    if ref_xy is None:
      is_sdc = st.object_metadata.is_sdc
      cur = st.current_sim_trajectory
      sx = datatypes.select_by_onehot(cur.x, is_sdc, keepdims=False)[..., 0]
      sy = datatypes.select_by_onehot(cur.y, is_sdc, keepdims=False)[..., 0]
      ref_j = jnp.stack([sx, sy], axis=-1)
    else:
      torch_mod = _get_torch_if_loaded()
      if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
        ref_j = jnp.from_dlpack(ref_xy.detach().contiguous()) if ref_xy.is_cuda else jnp.asarray(ref_xy.detach().numpy())
      else:
        ref_j = jnp.asarray(ref_xy, dtype=jnp.float32)
    filtered = _rg.filter_topk_roadgraph_points(st.roadgraph_points, ref_j, topk)
    if as_torch:
      torch_mod = _get_torch_required()
      return {
          'x': _jax_to_torch(filtered.x, torch_mod),
          'y': _jax_to_torch(filtered.y, torch_mod),
          'z': _jax_to_torch(filtered.z, torch_mod),
          'dir_x': _jax_to_torch(filtered.dir_x, torch_mod),
          'dir_y': _jax_to_torch(filtered.dir_y, torch_mod),
          'dir_z': _jax_to_torch(filtered.dir_z, torch_mod),
          'types': _jax_to_torch(filtered.types, torch_mod),
          'ids': _jax_to_torch(filtered.ids, torch_mod),
          'valid': _jax_to_torch(filtered.valid, torch_mod),
      }
    return filtered

  def step_metrics(self) -> types.Metrics:
    """Computes single-step ``env.metrics(state)`` at the current timestep."""
    return self._jit_metrics(self._snapshot_state(expose=False))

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
      prec = self._env.config.precision_mode
      ctx = (
          _mode.precision_mode(prec)
          if prec is not None
          else _mode.precision_mode(_mode.get_precision_mode())
      )
      with ctx:
        eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
            _pae._check_fused_sdc_cuda_eligibility(
                req_metrics, self._state, require_all7=False
            )
        )
      need_route = bool(mask & _ck._ROUTE_METRIC_MASK)
      need_offroad = bool(mask & 0x01)
      if (
          eligible
          and not custom_names
          and (not need_offroad or bool(self._rg_ptrs))
          and (not need_route or bool(self._sp_ptrs))
      ):
        torch_mod = _get_torch_required()
        dev = torch_mod.device('cuda', self._device_id)
        stream_ptr = int(torch_mod.cuda.current_stream(dev).cuda_stream)
        self._ensure_stream_order(stream_ptr)

        sp = self._sim_ptrs
        lp = self._log_ptrs
        rgp = self._rg_ptrs if self._rg_ptrs else (0,) * 8
        spp = self._sp_ptrs if (need_route and self._sp_ptrs) else (0,) * 5
        has_sp = 1 if (need_route and bool(self._sp_ptrs)) else 0

        chunk_results: list[dict[str, tuple[Any, Any]]] = []
        off = 0
        while off < eff_steps:
          c_len = min(128, eff_steps - off)
          out_shape = (*self._batch_shape, c_len)
          val_bufs: list[Any] = []
          msk_bufs: list[Any] = []
          val_ptrs: list[int] = []
          msk_ptrs: list[int] = []
          for idx_m in range(7):
            if mask & (1 << idx_m):
              vb = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
              mb = torch_mod.empty(out_shape, dtype=torch_mod.bool, device=dev)
              val_bufs.append(vb)
              msk_bufs.append(mb)
              val_ptrs.append(int(vb.data_ptr()))
              msk_ptrs.append(int(mb.data_ptr()))
            else:
              val_bufs.append(None)
              msk_bufs.append(None)
              val_ptrs.append(0)
              msk_ptrs.append(0)

          err = int(
              self._direct_lib.WaymaxDirectEvalRolloutMetricsSdc(
                  int(self._device_id),
                  ctypes.c_void_p(stream_ptr),
                  ctypes.c_void_p(sp[0]),   # sim_x
                  ctypes.c_void_p(sp[1]),   # sim_y
                  ctypes.c_void_p(sp[2]),   # sim_z
                  ctypes.c_void_p(sp[3]),   # sim_vx
                  ctypes.c_void_p(sp[4]),   # sim_vy
                  ctypes.c_void_p(sp[5]),   # sim_yaw
                  ctypes.c_void_p(sp[8]),   # sim_l
                  ctypes.c_void_p(sp[9]),   # sim_w
                  ctypes.c_void_p(sp[6]),   # sim_v
                  ctypes.c_void_p(lp[0]),   # log_x
                  ctypes.c_void_p(lp[1]),   # log_y
                  ctypes.c_void_p(lp[5]),   # log_v
                  ctypes.c_void_p(self._is_sdc_ptr),
                  ctypes.c_void_p(rgp[0]),
                  ctypes.c_void_p(rgp[1]),
                  ctypes.c_void_p(rgp[2]),
                  ctypes.c_void_p(rgp[3]),
                  ctypes.c_void_p(rgp[4]),
                  ctypes.c_void_p(rgp[5]),
                  ctypes.c_void_p(rgp[6]),
                  ctypes.c_void_p(rgp[7]),
                  ctypes.c_void_p(spp[0]),
                  ctypes.c_void_p(spp[1]),
                  ctypes.c_void_p(spp[2]),
                  ctypes.c_void_p(spp[3]),
                  ctypes.c_void_p(spp[4]),
                  ctypes.c_void_p(val_ptrs[0]), ctypes.c_void_p(msk_ptrs[0]),
                  ctypes.c_void_p(val_ptrs[1]), ctypes.c_void_p(msk_ptrs[1]),
                  ctypes.c_void_p(val_ptrs[2]), ctypes.c_void_p(msk_ptrs[2]),
                  ctypes.c_void_p(val_ptrs[3]), ctypes.c_void_p(msk_ptrs[3]),
                  ctypes.c_void_p(val_ptrs[4]), ctypes.c_void_p(msk_ptrs[4]),
                  ctypes.c_void_p(val_ptrs[5]), ctypes.c_void_p(msk_ptrs[5]),
                  ctypes.c_void_p(val_ptrs[6]), ctypes.c_void_p(msk_ptrs[6]),
                  int(self._B),
                  int(self._N),
                  int(self._T),
                  int(self._P),
                  int(self._M_paths if has_sp else 0),
                  int(self._L_pts if has_sp else 0),
                  int(eff_start + off),
                  int(c_len),
                  int(eff_init),
                  float(kim_dt),
                  float(kim_max_acc),
                  float(kim_max_steer),
                  int(mask),
                  int(has_sp),
              )
          )
          if err != 0:
            raise RuntimeError(
                f'WaymaxDirectEvalRolloutMetricsSdc failed with CUDA error {err}'
            )
          cur_chunk: dict[str, tuple[Any, Any]] = {}
          for idx_m, name in enumerate(_STD_METRIC_ORDER):
            if mask & (1 << idx_m):
              cur_chunk[name] = (
                  val_bufs[idx_m].movedim(-1, 0),
                  msk_bufs[idx_m].movedim(-1, 0),
              )
          chunk_results.append(cur_chunk)
          off += c_len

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
    cache_key = (req_metrics, eff_steps, eff_start, eff_init)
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

      eval_fn = jax.jit(_eval)
      self._jit_eval_rollout_cache[cache_key] = eval_fn

    res: dict[str, _metrics.MetricResult] = eval_fn(st)
    if as_torch:
      torch_mod = _get_torch_required()
      return {
          k: (_jax_to_torch(v.value, torch_mod), _jax_to_torch(v.valid, torch_mod))
          for k, v in res.items()
      }
    return res

  def close(self) -> None:
    """Synchronizes pending GPU work and releases cached state references."""
    self.sync()
    self._state = None
    self._direct_active = False
    self._prefilled_nonsdc = False
    self._sim_ptrs = ()
    self._log_ptrs = ()
    self._rg_ptrs = ()
    self._rg_dz_ptr = 0
    self._sp_ptrs = ()
    self._is_sdc_ptr = 0
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0
    self._in_flight_refs.clear()

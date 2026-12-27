# Copyright 2023 The Waymax Authors.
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

"""Waymax environment for tasks relating to Planning for the ADV."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs

from waymax import _cpu_kernels as _cpuk
from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, metrics, rewards
from waymax import dynamics as _dynamics
from waymax import mode as _mode
from waymax.agents import actor_core
from waymax.dynamics import abstract_dynamics as _abstract_dynamics
from waymax.env import abstract_environment
from waymax.env import typedefs as types
from waymax.env.planning_agent_types import (
  PlanningAgentDynamics,
  PlanningAgentSimulatorState,
  _initialized_overlap,
)
from waymax.metrics import comfort as _comfort_metrics
from waymax.metrics import imitation as _imitation_metrics
from waymax.metrics import metric_factory as _metric_factory
from waymax.metrics import overlap as _overlap_metrics
from waymax.metrics import roadgraph as _roadgraph_metrics
from waymax.metrics import route as _route_metrics
from waymax.utils import checks as _wm_checks

_STANDARD_ALL7_METRICS = frozenset((
    'log_divergence',
    'overlap',
    'offroad',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
    'kinematic_infeasibility',
))


def _check_fused_sdc_cuda_eligibility(
    metrics_to_run: Sequence[str],
    state: datatypes.SimulatorState,
    *,
    require_all7: bool = False,
) -> tuple[bool, int, tuple[str, ...], float, float, float]:
  """Checks eligibility for fused SDC CUDA metrics (all-7 or arbitrary subset).

  Returns:
    ``(eligible, metric_mask, custom_names, kim_dt, kim_max_acc, kim_max_steer)``.
  """
  if (
      _mode.is_math_exact()
      or state.sim_trajectory.num_objects <= 0
      or state.sim_trajectory.num_timesteps < 1
      or state.timestep.shape not in ((), state.shape)
  ):
    return False, 0, (), 0.1, 10.4, 0.3
  is_sdc = state.object_metadata.is_sdc
  if not isinstance(is_sdc, jax.core.Tracer) and bool(
      np.any(np.sum(np.asarray(is_sdc), axis=-1) > 1)
  ):
    return False, 0, (), 0.1, 10.4, 0.3

  req_std: list[str] = []
  custom_names: list[str] = []
  mask = 0
  reg = _metric_factory._METRICS_REGISTRY
  for name in metrics_to_run:
    bit = _ck._METRIC_NAME_TO_BIT.get(name)
    if bit is not None:
      req_std.append(name)
      mask |= bit
    else:
      custom_names.append(name)

  if require_all7:
    if mask != 0x7F or custom_names:
      return False, 0, (), 0.1, 10.4, 0.3
  elif mask == 0:
    return False, 0, (), 0.1, 10.4, 0.3

  need_offroad = bool(mask & 0x01)
  need_kim = bool(mask & 0x08)
  need_route = bool(mask & _ck._ROUTE_METRIC_MASK)

  if need_kim and state.sim_trajectory.num_timesteps < 2:
    return False, 0, (), 0.1, 10.4, 0.3
  if need_offroad and (
      state.roadgraph_points is None or state.roadgraph_points.num_points <= 0
  ):
    return False, 0, (), 0.1, 10.4, 0.3
  if state.roadgraph_points is None:
    return False, 0, (), 0.1, 10.4, 0.3
  if need_route:
    sp = state.sdc_paths
    if (
        sp is None
        or sp.num_paths <= 0
        or sp.num_paths > 128
        or sp.num_points_per_path <= 0
    ):
      return False, 0, (), 0.1, 10.4, 0.3

  sim_t = state.sim_trajectory
  log_t = state.log_trajectory
  rg = state.roadgraph_points
  f32_arrays: list[jax.Array] = [
      sim_t.x,
      sim_t.y,
      sim_t.z,
      sim_t.vel_x,
      sim_t.vel_y,
      sim_t.yaw,
      sim_t.length,
      sim_t.width,
      log_t.x,
      log_t.y,
      rg.x,
      rg.y,
      rg.z,
      rg.dir_x,
      rg.dir_y,
  ]
  if need_route and state.sdc_paths is not None:
    f32_arrays.extend((
        state.sdc_paths.x,
        state.sdc_paths.y,
        state.sdc_paths.arc_length,
    ))
  if any(a.dtype != jnp.float32 for a in f32_arrays):
    return False, 0, (), 0.1, 10.4, 0.3
  if rg.ids.dtype != jnp.int32 or rg.types.dtype != jnp.int32:
    return False, 0, (), 0.1, 10.4, 0.3

  kim_dt, kim_max_acc, kim_max_steer = 0.1, 10.4, 0.3
  if mask & 0x01 and type(reg.get('offroad')) is not _roadgraph_metrics.OffroadMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x02 and type(reg.get('overlap')) is not _overlap_metrics.OverlapMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x04 and type(reg.get('log_divergence')) is not _imitation_metrics.LogDivergenceMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x08:
    m_km = reg.get('kinematic_infeasibility')
    if type(m_km) is not _comfort_metrics.KinematicsInfeasibilityMetric:
      return False, 0, (), 0.1, 10.4, 0.3
    kim_dt = float(m_km._dt)
    kim_max_acc = float(m_km._max_acc)
    kim_max_steer = float(m_km._max_steering)
  if mask & 0x10:
    m_ww = reg.get('sdc_wrongway')
    if type(m_ww) is not _roadgraph_metrics.WrongWayMetric or m_ww.WRONG_WAY_THRES != 3.5:
      return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x20 and type(reg.get('sdc_progression')) is not _route_metrics.ProgressionMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x40:
    m_of = reg.get('sdc_off_route')
    if (
        type(m_of) is not _route_metrics.OffRouteMetric
        or m_of.MAX_DISTANCE_TO_ROUTE_PATH != 5
        or m_of.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH != 2
    ):
      return False, 0, (), 0.1, 10.4, 0.3

  if not _ck.can_use_cuda_ffi(*f32_arrays):
    return False, 0, (), 0.1, 10.4, 0.3
  return True, mask, tuple(custom_names), kim_dt, kim_max_acc, kim_max_steer


def _check_fused_sdc_cpu_eligibility(
    metrics_to_run: Sequence[str],
    state: datatypes.SimulatorState,
    *,
    require_all7: bool = False,
) -> tuple[bool, int, tuple[str, ...], float, float, float]:
  """Checks eligibility for fused SDC CPU FFI metrics (algo_exact & math_exact)."""
  if (
      state.sim_trajectory.num_objects <= 0
      or state.sim_trajectory.num_timesteps < 1
      or state.timestep.shape not in ((), state.shape)
  ):
    return False, 0, (), 0.1, 10.4, 0.3
  is_sdc = state.object_metadata.is_sdc
  if not isinstance(is_sdc, jax.core.Tracer) and bool(
      np.any(np.sum(np.asarray(is_sdc), axis=-1) > 1)
  ):
    return False, 0, (), 0.1, 10.4, 0.3

  custom_names: list[str] = []
  mask = 0
  reg = _metric_factory._METRICS_REGISTRY
  for name in metrics_to_run:
    bit = _ck._METRIC_NAME_TO_BIT.get(name)
    if bit is not None:
      mask |= bit
    else:
      custom_names.append(name)

  if require_all7:
    if mask != 0x7F or custom_names:
      return False, 0, (), 0.1, 10.4, 0.3
  elif mask == 0:
    return False, 0, (), 0.1, 10.4, 0.3

  need_offroad = bool(mask & 0x01)
  need_kim = bool(mask & 0x08)
  need_route = bool(mask & _ck._ROUTE_METRIC_MASK)

  if need_kim and state.sim_trajectory.num_timesteps < 2:
    return False, 0, (), 0.1, 10.4, 0.3
  if need_offroad and (
      state.roadgraph_points is None or state.roadgraph_points.num_points <= 0
  ):
    return False, 0, (), 0.1, 10.4, 0.3
  if state.roadgraph_points is None:
    return False, 0, (), 0.1, 10.4, 0.3
  if need_route:
    sp = state.sdc_paths
    if (
        sp is None
        or sp.num_paths <= 0
        or sp.num_points_per_path <= 0
        or sp.ids.dtype != jnp.int32
    ):
      return False, 0, (), 0.1, 10.4, 0.3

  sim_t = state.sim_trajectory
  log_t = state.log_trajectory
  rg = state.roadgraph_points
  f32_arrays: list[jax.Array] = [
      sim_t.x,
      sim_t.y,
      sim_t.z,
      sim_t.vel_x,
      sim_t.vel_y,
      sim_t.yaw,
      sim_t.length,
      sim_t.width,
      log_t.x,
      log_t.y,
      rg.x,
      rg.y,
      rg.z,
      rg.dir_x,
      rg.dir_y,
  ]
  if need_route and state.sdc_paths is not None:
    f32_arrays.extend((
        state.sdc_paths.x,
        state.sdc_paths.y,
        state.sdc_paths.arc_length,
    ))
  if any(a.dtype != jnp.float32 for a in f32_arrays):
    return False, 0, (), 0.1, 10.4, 0.3
  if rg.ids.dtype != jnp.int32 or rg.types.dtype != jnp.int32:
    return False, 0, (), 0.1, 10.4, 0.3

  kim_dt, kim_max_acc, kim_max_steer = 0.1, 10.4, 0.3
  if mask & 0x01 and type(reg.get('offroad')) is not _roadgraph_metrics.OffroadMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x02 and type(reg.get('overlap')) is not _overlap_metrics.OverlapMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x04 and type(reg.get('log_divergence')) is not _imitation_metrics.LogDivergenceMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x08:
    m_km = reg.get('kinematic_infeasibility')
    if type(m_km) is not _comfort_metrics.KinematicsInfeasibilityMetric:
      return False, 0, (), 0.1, 10.4, 0.3
    kim_dt = float(m_km._dt)
    kim_max_acc = float(m_km._max_acc)
    kim_max_steer = float(m_km._max_steering)
  if mask & 0x10:
    m_ww = reg.get('sdc_wrongway')
    if type(m_ww) is not _roadgraph_metrics.WrongWayMetric or m_ww.WRONG_WAY_THRES != 3.5:
      return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x20 and type(reg.get('sdc_progression')) is not _route_metrics.ProgressionMetric:
    return False, 0, (), 0.1, 10.4, 0.3
  if mask & 0x40:
    m_of = reg.get('sdc_off_route')
    if (
        type(m_of) is not _route_metrics.OffRouteMetric
        or m_of.MAX_DISTANCE_TO_ROUTE_PATH != 5
        or m_of.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH != 2
    ):
      return False, 0, (), 0.1, 10.4, 0.3

  if not _cpuk.can_use_cpu_ffi(*f32_arrays):
    return False, 0, (), 0.1, 10.4, 0.3
  return True, mask, tuple(custom_names), kim_dt, kim_max_acc, kim_max_steer


def _can_use_fused_all7_sdc_cuda(
    metrics_to_run: Sequence[str],
    state: PlanningAgentSimulatorState,
) -> tuple[bool, float, float, float]:
  """Returns (eligible, kim_dt, kim_max_acc, kim_max_steer) for fused all-7 CUDA."""
  ok, _, _, kim_dt, kim_max_acc, kim_max_steer = (
      _check_fused_sdc_cuda_eligibility(
          metrics_to_run, state, require_all7=True
      )
  )
  return ok, kim_dt, kim_max_acc, kim_max_steer


class PlanningAgentEnvironment(abstract_environment.AbstractEnvironment):
  """An environment wrapper allowing for controlling a single agent.

  The PlanningAgentEnvironment inherits from a multi-agent BaseEnvironment
  to build a single-agent environment by returning only the observations and
  rewards corresponding to the ego-agent (i.e. ADV).

  Note that while the action and reward no longer have an obj dimension as
  expected for a single agent env, the observation retains the obj dimension
  set to 1 to conform with the observation datastructure.
  """

  # TODO(b/260631051): Move to the new sim agent interface when available.
  def __init__(
      self,
      dynamics_model: _dynamics.DynamicsModel,
      config: _config.EnvironmentConfig,
      sim_agent_actors: Sequence[actor_core.WaymaxActorCore] = (),
      sim_agent_params: Sequence[actor_core.Params] = (),
  ) -> None:
    """Constructs the single agent wrapper.

    Args:
      dynamics_model: Dynamics model that controls how we update the state given
        a planning agent action.
      config: Configuration of the environment.
      sim_agent_actors: Sim agents as Waymax actors used to update other agents
        in the scene besides the ADV. Note the actions generated by the sim
        agents correspond to abstract_dynamics.TrajectoryUpdate.
      sim_agent_params: Parameters for the sim agents corresponding to the
        `sim_agent_actors` which are added in the step function.
    """
    self._planning_agent_dynamics = PlanningAgentDynamics(dynamics_model)
    self._state_dynamics = _dynamics.StateDynamics()
    self._reward_function = rewards.LinearCombinationReward(config.rewards)
    self.config = config
    if config.controlled_object != _config.ObjectType.SDC:
      raise ValueError(
          f'controlled_object {config.controlled_object} must be SDC for'
          ' planning agent environment.'
      )
    self._sim_agent_actors = sim_agent_actors
    self._sim_agent_params = sim_agent_params
    if len(self._sim_agent_actors) != len(self._sim_agent_params):
      raise ValueError(
          'Number of sim agents must match number of sim agent params.'
      )

  @property
  def dynamics(self) -> _dynamics.DynamicsModel:
    return self._planning_agent_dynamics

  def reset(
      self, state: datatypes.SimulatorState, rng: jax.Array | None = None
  ) -> PlanningAgentSimulatorState:
    """Initializes the simulation state.

    This initializer sets the initial timestep and fills the initial simulation
    trajectory with invalid values.

    Args:
      state: An uninitialized state of shape (...).
      rng: Optional random number generator for stochastic environments.

    Returns:
      The initialized simulation state of shape (...).
    """
    _wm_checks.assert_equal(
        self.config.max_num_objects, state.log_trajectory.num_objects
    )

    log_t = state.log_trajectory
    use_fused_reset = (
        0 <= self.config.init_steps <= log_t.num_timesteps
        and log_t.num_timesteps > 0
        and log_t.x.dtype == jnp.float32
        and log_t.y.dtype == jnp.float32
        and log_t.z.dtype == jnp.float32
        and log_t.vel_x.dtype == jnp.float32
        and log_t.vel_y.dtype == jnp.float32
        and log_t.yaw.dtype == jnp.float32
        and log_t.length.dtype == jnp.float32
        and log_t.width.dtype == jnp.float32
        and log_t.height.dtype == jnp.float32
        and log_t.timestamp_micros.dtype == jnp.int32
        and _ck.can_use_cuda_ffi(
            log_t.x,
            log_t.y,
            log_t.z,
            log_t.vel_x,
            log_t.vel_y,
            log_t.yaw,
            log_t.valid,
            log_t.timestamp_micros,
            log_t.length,
            log_t.width,
            log_t.height,
        )
    )
    if use_fused_reset:
      s11 = _ck.reset_sim_traj_cuda(
          log_t.x,
          log_t.y,
          log_t.z,
          log_t.vel_x,
          log_t.vel_y,
          log_t.yaw,
          log_t.valid,
          log_t.timestamp_micros,
          log_t.length,
          log_t.width,
          log_t.height,
          init_steps=self.config.init_steps,
          zero_fill=False,
      )
      sim_traj_init = datatypes.Trajectory(
          x=s11[0],
          y=s11[1],
          z=s11[2],
          vel_x=s11[3],
          vel_y=s11[4],
          yaw=s11[5],
          valid=s11[6],
          timestamp_micros=s11[7],
          length=s11[8],
          width=s11[9],
          height=s11[10],
      )
      state = state.replace(
          timestep=jnp.array(self.config.init_steps - 1, dtype=jnp.int32),
          sim_trajectory=sim_traj_init,
      )
    else:
      # Fills with invalid values (i.e. -1.) and False.
      sim_traj_uninitialized = datatypes.fill_invalid_trajectory(
          state.log_trajectory
      )
      state_uninitialized = state.replace(
          timestep=jnp.array(-1), sim_trajectory=sim_traj_uninitialized
      )
      state = datatypes.update_state_by_log(
          state_uninitialized, self.config.init_steps
      )
    state = PlanningAgentSimulatorState(**state)
    if rng is not None:
      keys = jax.random.split(rng, len(self._sim_agent_actors))
    else:
      keys = [None] * len(self._sim_agent_actors)
    init_actor_states = [
        actor_core.init(key, state)
        for key, actor_core in zip(keys, self._sim_agent_actors)
    ]
    state = state.replace(sim_agent_actor_states=init_actor_states)
    return state

  def observe(self, state: PlanningAgentSimulatorState) -> types.Observation:
    """Computes the observation for the given simulation state.

    Here we assume that the default observation is just the simulator state. We
    leave this for the user to override in order to provide a user-specific
    observation function. A user can use this to move some of their model
    specific post-processing into the environment rollout in the actor nodes. If
    they want this post-processing on the accelerator, they can keep this the
    same and implement it on the learner side. We provide some helper functions
    at datatypes.observation.py to help write your own observation functions.

    Args:
      state: Current state of the simulator of shape (...).

    Returns:
      Simulator state as an observation without modifications of shape (...).
    """
    return state

  @jax.named_scope('PlanningAgentEnvironment.metrics')
  def metrics(self, state: PlanningAgentSimulatorState) -> types.Metrics:
    """Computes the metrics for the single agent wrapper (SDC-specialized)."""
    ctx = (
        _mode.precision_mode(self.config.precision_mode)
        if self.config.precision_mode is not None
        else _mode.precision_mode(_mode.get_precision_mode())
    )
    with ctx:
      return self._compute_metrics_impl(state)

  def _compute_metrics_impl(
      self,
      state: PlanningAgentSimulatorState,
      metrics_to_run: Sequence[str] | None = None,
  ) -> types.Metrics:
    if metrics_to_run is None:
      metrics_to_run = self.config.metrics.metrics_to_run
    use_fused_sub, metric_mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
        _check_fused_sdc_cuda_eligibility(
            metrics_to_run, state, require_all7=False
        )
    )
    if use_fused_sub and (metric_mask == 0x7F or metric_mask.bit_count() >= 2):
      sim_t = state.sim_trajectory
      log_t = state.log_trajectory
      rg = state.roadgraph_points
      sp = state.sdc_paths if (metric_mask & _ck._ROUTE_METRIC_MASK) else None
      if metric_mask == 0x7F and not custom_names and sp is not None:
        m14 = _ck.metrics_all7_sdc_algo_cuda(
            sim_t.x,
            sim_t.y,
            sim_t.z,
            sim_t.vel_x,
            sim_t.vel_y,
            sim_t.yaw,
            sim_t.length,
            sim_t.width,
            sim_t.valid,
            log_t.x,
            log_t.y,
            log_t.valid,
            state.object_metadata.is_sdc,
            state.timestep,
            rg.x,
            rg.y,
            rg.z,
            rg.dir_x,
            rg.dir_y,
            rg.ids,
            rg.types,
            rg.valid,
            sp.x,
            sp.y,
            sp.arc_length,
            sp.valid,
            sp.on_route,
            kim_dt=kim_dt,
            kim_max_acc=kim_max_acc,
            kim_max_steer=kim_max_steer,
            init_steps=self.config.init_steps,
        )
      else:
        m14 = _ck.metrics_sdc_subset_algo_cuda(
            sim_t.x,
            sim_t.y,
            sim_t.z,
            sim_t.vel_x,
            sim_t.vel_y,
            sim_t.yaw,
            sim_t.length,
            sim_t.width,
            sim_t.valid,
            log_t.x,
            log_t.y,
            log_t.valid,
            state.object_metadata.is_sdc,
            state.timestep,
            rg.x,
            rg.y,
            rg.z,
            rg.dir_x,
            rg.dir_y,
            rg.ids,
            rg.types,
            rg.valid,
            None if sp is None else sp.x,
            None if sp is None else sp.y,
            None if sp is None else sp.arc_length,
            None if sp is None else sp.valid,
            None if sp is None else sp.on_route,
            metric_mask=metric_mask,
            kim_dt=kim_dt,
            kim_max_acc=kim_max_acc,
            kim_max_steer=kim_max_steer,
            init_steps=self.config.init_steps,
        )
      out_dict: dict[str, metrics.MetricResult] = {}
      _idx_map = (
          ('offroad', 0),
          ('overlap', 2),
          ('log_divergence', 4),
          ('kinematic_infeasibility', 6),
          ('sdc_wrongway', 8),
          ('sdc_progression', 10),
          ('sdc_off_route', 12),
      )
      for idx_bit, (m_name, pair_i) in enumerate(_idx_map):
        if metric_mask & (1 << idx_bit):
          out_dict[m_name] = metrics.MetricResult.create_and_validate(
              m14[pair_i], m14[pair_i + 1]
          )
      if custom_names:
        sub_cfg = _config.MetricsConfig(metrics_to_run=custom_names)
        out_dict.update(metrics.run_metrics(state, sub_cfg))
      return out_dict
    metric_dict: dict[str, metrics.MetricResult] = {}
    remaining_names: list[str] = []
    is_sdc = state.object_metadata.is_sdc

    # Lazily cached current-step SDC (x, y, valid) shared across log_divergence
    # and route metrics (gathers only 1 SDC row via argmax to avoid 128-object
    # reductions and preserve in-place sim_trajectory donation inside lax.scan).
    sdc_cur_xy_valid: tuple[jax.Array, jax.Array, jax.Array] | None = None
    sdc_idx_row = jnp.argmax(is_sdc, axis=-1)[..., jnp.newaxis, jnp.newaxis]
    has_sdc_row = jnp.any(is_sdc, axis=-1)[..., jnp.newaxis]

    def _gather_sdc_traj_field(arr: jax.Array) -> jax.Array:
      gathered = jnp.take_along_axis(arr, sdc_idx_row, axis=-2)[..., 0, :]
      return jnp.where(
          has_sdc_row,
          gathered,
          jnp.zeros(arr.shape[:-2] + (arr.shape[-1],), dtype=arr.dtype),
      )

    def _get_sdc_cur_xy_valid() -> tuple[jax.Array, jax.Array, jax.Array]:
      nonlocal sdc_cur_xy_valid
      if sdc_cur_xy_valid is None:
        sim_t = state.sim_trajectory
        sdc_rows = (
            _gather_sdc_traj_field(sim_t.x),
            _gather_sdc_traj_field(sim_t.y),
            _gather_sdc_traj_field(sim_t.valid),
        )
        cur_x, cur_y, cur_v = datatypes.dynamic_slice(
            sdc_rows, state.timestep, 1, axis=-1
        )
        sdc_cur_xy_valid = (cur_x[..., 0], cur_y[..., 0], cur_v[..., 0])
      return sdc_cur_xy_valid

    # Lazily cached single scan of sdc_paths shared across active default route
    # metrics (sdc_wrongway, sdc_progression, sdc_off_route).
    sdc_paths_min_sq: jax.Array | None = None
    sdc_paths_curr_pidx: jax.Array | None = None
    need_curr_pidx = 'sdc_progression' in metrics_to_run

    def _get_sdc_paths_min_sq() -> tuple[jax.Array, jax.Array | None]:
      nonlocal sdc_paths_min_sq, sdc_paths_curr_pidx
      if sdc_paths_min_sq is None:
        if state.sdc_paths is None:
          raise ValueError(
              'SimulatorState.sdc_paths required to compute route metrics.'
          )
        sdc_x, sdc_y, _ = _get_sdc_cur_xy_valid()
        if need_curr_pidx:
          sdc_paths_min_sq, sdc_paths_curr_pidx = (
              _route_metrics._compute_sdc_paths_min_sq_and_idx(
                  sdc_x, sdc_y, state.sdc_paths
              )
          )
        else:
          sdc_paths_min_sq = _route_metrics._compute_sdc_paths_min_sq(
              sdc_x, sdc_y, state.sdc_paths
          )
      return sdc_paths_min_sq, sdc_paths_curr_pidx

    for metric_name in metrics_to_run:
      if metric_name == 'offroad':
        m_obj = _metric_factory._METRICS_REGISTRY.get('offroad')
        if isinstance(m_obj, _roadgraph_metrics.OffroadMetric):
          metric_dict['offroad'] = m_obj.compute_sdc(state)
          continue
      elif metric_name == 'overlap':
        m_obj = _metric_factory._METRICS_REGISTRY.get('overlap')
        if isinstance(m_obj, _overlap_metrics.OverlapMetric):
          metric_dict['overlap'] = m_obj.compute_sdc(state)
          continue
      elif metric_name == 'log_divergence':
        m_obj = _metric_factory._METRICS_REGISTRY.get('log_divergence')
        if isinstance(m_obj, _imitation_metrics.LogDivergenceMetric):
          sdc_x, sdc_y, sdc_v = _get_sdc_cur_xy_valid()
          log_t = state.log_trajectory
          log_rows = (
              _gather_sdc_traj_field(log_t.x),
              _gather_sdc_traj_field(log_t.y),
              _gather_sdc_traj_field(log_t.valid),
          )
          log_x, log_y, log_v = datatypes.dynamic_slice(
              log_rows, state.timestep, 1, axis=-1
          )
          dx = sdc_x - log_x[..., 0]
          dy = sdc_y - log_y[..., 0]
          val = jnp.linalg.vector_norm(jnp.stack((dx, dy), axis=-1), axis=-1)
          metric_dict['log_divergence'] = (
              metrics.MetricResult.create_and_validate(val, sdc_v & log_v[..., 0])
          )
          continue
      elif metric_name == 'kinematic_infeasibility':
        m_obj = _metric_factory._METRICS_REGISTRY.get('kinematic_infeasibility')
        if isinstance(m_obj, _comfort_metrics.KinematicsInfeasibilityMetric):
          sim_t = state.sim_trajectory
          sdc_fields = (
              _gather_sdc_traj_field(sim_t.yaw),
              _gather_sdc_traj_field(sim_t.vel_x),
              _gather_sdc_traj_field(sim_t.vel_y),
              _gather_sdc_traj_field(sim_t.valid),
          )
          sdc_yaw, sdc_vx, sdc_vy, sdc_v = datatypes.dynamic_slice(
              sdc_fields, state.timestep - 1, 2, axis=-1
          )
          kim_metric = m_obj._compute_from_window(
              sdc_yaw, sdc_vx, sdc_vy, sdc_v
          )
          kim_metric_valid = state.timestep > self.config.init_steps - 1
          metric_dict['kinematic_infeasibility'] = kim_metric.replace(
              value=kim_metric.value * kim_metric_valid,
              valid=kim_metric.valid & kim_metric_valid,
          )
          continue
      elif metric_name == 'sdc_wrongway':
        m_obj = _metric_factory._METRICS_REGISTRY.get('sdc_wrongway')
        if isinstance(m_obj, _roadgraph_metrics.WrongWayMetric):
          min_sq, _ = _get_sdc_paths_min_sq()
          metric_dict['sdc_wrongway'] = m_obj._compute_from_min_sq(min_sq)
          continue
      elif metric_name == 'sdc_progression':
        m_obj = _metric_factory._METRICS_REGISTRY.get('sdc_progression')
        if isinstance(m_obj, _route_metrics.ProgressionMetric):
          sdc_x, sdc_y, sdc_v = _get_sdc_cur_xy_valid()
          log_t = state.log_trajectory
          log_x_row = _gather_sdc_traj_field(log_t.x)
          log_y_row = _gather_sdc_traj_field(log_t.y)
          min_sq, curr_pidx = _get_sdc_paths_min_sq()
          metric_dict['sdc_progression'] = m_obj._compute_from_min_sq(
              state,
              sdc_x,
              sdc_y,
              sdc_v,
              min_sq,
              sdc_start_end_xy=(
                  log_x_row[..., 0],
                  log_y_row[..., 0],
                  log_x_row[..., -1],
                  log_y_row[..., -1],
              ),
              curr_pidx_per_path=curr_pidx,
          )
          continue
      elif metric_name == 'sdc_off_route':
        m_obj = _metric_factory._METRICS_REGISTRY.get('sdc_off_route')
        if isinstance(m_obj, _route_metrics.OffRouteMetric):
          _, _, sdc_v = _get_sdc_cur_xy_valid()
          min_sq, _ = _get_sdc_paths_min_sq()
          metric_dict['sdc_off_route'] = m_obj._compute_from_min_sq(
              state.sdc_paths, sdc_v, min_sq
          )
          continue
      remaining_names.append(metric_name)

    if remaining_names:
      sub_cfg = _config.MetricsConfig(metrics_to_run=tuple(remaining_names))
      sub_dict = metrics.run_metrics(state, sub_cfg)
      metric_dict.update(sub_dict)

    # Fallback selection if any standard multi-agent metric was replaced by a custom class.
    for metric_name in ('log_divergence', 'overlap', 'offroad'):
      if metric_name in remaining_names and metric_name in metric_dict:
        one_metric_dict = {metric_name: metric_dict[metric_name]}
        one_hot_metric = datatypes.select_by_onehot(
            one_metric_dict, is_sdc, keepdims=False
        )
        metric_dict[metric_name] = one_hot_metric[metric_name]

    if 'kinematic_infeasibility' in remaining_names:
      kim_metric_valid = state.timestep > self.config.init_steps - 1
      kim_metric = metric_dict['kinematic_infeasibility']
      kim_metric = kim_metric.replace(
          value=kim_metric.value * kim_metric_valid,
          valid=kim_metric.valid & kim_metric_valid,
      )
      metric_dict['kinematic_infeasibility'] = datatypes.select_by_onehot(
          kim_metric, is_sdc, keepdims=False
      )
    return metric_dict

  def _can_reuse_metrics_for_reward(self) -> bool:
    """True only when reward/metrics/reward_from_metrics are unoverridden."""
    return (
        type(self).reward is PlanningAgentEnvironment.reward
        and type(self).metrics is PlanningAgentEnvironment.metrics
        and type(self).reward_from_metrics
        is PlanningAgentEnvironment.reward_from_metrics
        and 'reward' not in self.__dict__
        and 'metrics' not in self.__dict__
        and 'reward_from_metrics' not in self.__dict__
    )

  @jax.named_scope('PlanningAgentEnvironment.reward')
  def reward(
      self, state: PlanningAgentSimulatorState, action: datatypes.Action
  ) -> jax.Array:
    """Computes the reward for a transition.

    Args:
      state: State of simulation to compute the metrics for. This will compute
        reward for the timestep corresponding to `state.timestep` of shape
        (...).
      action: The action applied for the state.

    Returns:
      A float (...) tensor of rewards for the single agent.
    """
    return self.reward_from_metrics(state, action, raw_metrics=None)

  @jax.named_scope('PlanningAgentEnvironment.reward_from_metrics')
  def reward_from_metrics(
      self,
      state: PlanningAgentSimulatorState,
      action: datatypes.Action,
      raw_metrics: types.Metrics | None = None,
  ) -> jax.Array:
    """Computes SDC reward, using SDC-specialized or precomputed metrics."""
    with _mode.precision_mode(_mode.get_precision_mode(self.config.precision_mode)):
      if self.config.compute_reward:
        # Fast SDC-only path for LinearCombinationReward: avoids computing
        # multi-agent O(N*P) offroad and O(N^2) overlap for all N objects only
        # to discard N-1 objects via select_by_onehot(..., is_sdc).
        if (
            type(self._reward_function) is rewards.LinearCombinationReward
            and 'compute' not in self._reward_function.__dict__
        ):
          reward_cfg = self._reward_function._config.rewards
          sdc_safe = (
              'offroad',
              'overlap',
              'log_divergence',
              'sdc_wrongway',
              'sdc_progression',
              'sdc_off_route',
          )
          if all(k in sdc_safe for k in reward_cfg):
            if not reward_cfg:
              return jnp.zeros(state.shape, dtype=jnp.float32)

            def _fast_sdc_reward():
              metric_vals: dict[str, metrics.MetricResult] = {}
              missing: list[str] = []
              for k in reward_cfg:
                if raw_metrics is not None and k in raw_metrics:
                  metric_vals[k] = raw_metrics[k]
                else:
                  missing.append(k)
              if missing:
                metric_vals.update(
                    self._compute_metrics_impl(state, metrics_to_run=tuple(missing))
                )
              has_sdc = jnp.any(state.object_metadata.is_sdc, axis=-1)
              reward = jnp.zeros(state.shape, dtype=jnp.float32)
              for name, weight in reward_cfg.items():
                reward = reward + (metric_vals[name].masked_value() * has_sdc) * weight
              return reward

            def _multi_sdc_reward():
              agent_mask = datatypes.get_control_mask(
                  state.object_metadata, self.config.controlled_object
              )
              multi_agent_reward = self._reward_function.compute(
                  state, action, agent_mask
              )
              return datatypes.select_by_onehot(
                  multi_agent_reward, state.object_metadata.is_sdc, keepdims=False
              )

            has_multi_sdc = jnp.any(
                jnp.sum(state.object_metadata.is_sdc.astype(jnp.int32), axis=-1) > 1
            )
            return jax.lax.cond(has_multi_sdc, _multi_sdc_reward, _fast_sdc_reward)

        # Shape: (..., num_objects).
        agent_mask = datatypes.get_control_mask(
            state.object_metadata, self.config.controlled_object
        )
        multi_agent_reward = self._reward_function.compute(
            state, action, agent_mask
        )
        # After onehot, shape: (...)
        return datatypes.select_by_onehot(
            multi_agent_reward, state.object_metadata.is_sdc, keepdims=False
        )
      reward_spec = specs.Array(shape=(), dtype=jnp.float32)
      return jnp.zeros(state.shape + reward_spec.shape, dtype=reward_spec.dtype)

  def action_spec(self) -> datatypes.Action:
    data_spec = self.dynamics.action_spec()  # rank 1
    valid_spec = specs.Array(shape=(1,), dtype=jnp.bool_)
    return datatypes.Action(data=data_spec, valid=valid_spec)  # pytype: disable=wrong-arg-types  # jax-ndarray

  @jax.named_scope('PlanningAgentEnvironment.step')
  def step(
      self,
      state: PlanningAgentSimulatorState,
      action: datatypes.Action,
      rng: jax.Array | None = None,
  ) -> PlanningAgentSimulatorState:
    """Advances simulation by one timestep using the dynamics model."""
    ctx = (
        _mode.precision_mode(self.config.precision_mode)
        if self.config.precision_mode is not None
        else _mode.precision_mode(_mode.get_precision_mode())
    )
    with ctx:
      return self._step_impl(state, action, rng)

  def _step_impl(
      self,
      state: PlanningAgentSimulatorState,
      action: datatypes.Action,
      rng: jax.Array | None = None,
  ) -> PlanningAgentSimulatorState:
    if len(self._sim_agent_actors) != len(state.sim_agent_actor_states):
      raise ValueError(
          f'The number of sim agents ({len(self._sim_agent_actors)}) must'
          ' match the number of sim actor states'
          f' ({len(state.sim_agent_actor_states)}).'
      )

    planning_agent_controlled = state.object_metadata.is_sdc

    # Fast path when no reactive sim agents are present:
    # skip O(N^2) _initialized_overlap and apply the planning agent dynamics
    # directly into apply_trajectory_update_to_state (avoiding a redundant
    # StateDynamics round-trip and eliminating GPU jax.lax.cond sync overhead).
    if not self._sim_agent_actors:
      wrapped_dyn = self._planning_agent_dynamics.wrapped_dynamics
      is_builtin_bicycle = (
          type(self._planning_agent_dynamics) is PlanningAgentDynamics
          and 'compute_update' not in self._planning_agent_dynamics.__dict__
          and type(wrapped_dyn) is _dynamics.InvertibleBicycleModel
          and 'compute_update' not in wrapped_dyn.__dict__
      )
      sim_t = state.sim_trajectory
      log_t = state.log_trajectory
      f32_step_arrays = (
          sim_t.x,
          sim_t.y,
          sim_t.z,
          sim_t.vel_x,
          sim_t.vel_y,
          sim_t.yaw,
          sim_t.length,
          sim_t.width,
          sim_t.height,
          log_t.x,
          log_t.y,
          log_t.vel_x,
          log_t.vel_y,
          log_t.yaw,
          action.data,
      )
      if (
          is_builtin_bicycle
          and not _mode.is_math_exact()
          and sim_t.num_objects > 0
          and sim_t.num_timesteps > 0
          and state.timestep.shape in ((), state.shape)
          and action.data.shape == (*state.shape, 2)
          and all(a.dtype == jnp.float32 for a in f32_step_arrays)
          and sim_t.timestamp_micros.dtype == jnp.int32
          and log_t.timestamp_micros.dtype == jnp.int32
          and sim_t.valid.dtype == jnp.bool_
          and log_t.valid.dtype == jnp.bool_
          and planning_agent_controlled.dtype == jnp.bool_
          and _ck.can_use_cuda_ffi(*f32_step_arrays)
      ):
        u11 = _ck.bicycle_step_sdc_inplace_cuda(
            sim_t.x,
            sim_t.y,
            sim_t.z,
            sim_t.vel_x,
            sim_t.vel_y,
            sim_t.yaw,
            sim_t.valid,
            sim_t.timestamp_micros,
            sim_t.length,
            sim_t.width,
            sim_t.height,
            log_t.x,
            log_t.y,
            log_t.vel_x,
            log_t.vel_y,
            log_t.yaw,
            log_t.valid,
            log_t.timestamp_micros,
            action.data,
            planning_agent_controlled,
            state.timestep,
            dt=float(wrapped_dyn._dt),
            max_accel=float(wrapped_dyn._max_accel),
            max_steering=float(wrapped_dyn._max_steering),
            normalize_actions=bool(wrapped_dyn._normalize_actions),
            allow_injection=bool(self.config.allow_new_objects_after_warmup),
        )
        new_traj = datatypes.Trajectory(
            x=u11[0],
            y=u11[1],
            z=u11[2],
            vel_x=u11[3],
            vel_y=u11[4],
            yaw=u11[5],
            valid=u11[6],
            timestamp_micros=u11[7],
            length=u11[8],
            width=u11[9],
            height=u11[10],
        )
        return state.replace(
            sim_trajectory=new_traj,
            timestep=state.timestep + 1,
            sim_agent_actor_states=[],
        )

      is_builtin_state = (
          type(self._planning_agent_dynamics) is PlanningAgentDynamics
          and 'compute_update' not in self._planning_agent_dynamics.__dict__
          and type(wrapped_dyn) is _dynamics.StateDynamics
          and 'compute_update' not in wrapped_dyn.__dict__
      )
      if (
          is_builtin_state
          and sim_t.num_objects > 0
          and sim_t.num_timesteps > 0
          and state.timestep.shape in ((), state.shape)
          and action.data.shape == (*state.shape, 5)
          and all(a.dtype == jnp.float32 for a in f32_step_arrays)
          and sim_t.timestamp_micros.dtype == jnp.int32
          and log_t.timestamp_micros.dtype == jnp.int32
          and sim_t.valid.dtype == jnp.bool_
          and log_t.valid.dtype == jnp.bool_
          and planning_agent_controlled.dtype == jnp.bool_
          and _ck.can_use_cuda_ffi(*f32_step_arrays)
      ):
        u11 = _ck.state_step_sdc_inplace_cuda(
            sim_t.x,
            sim_t.y,
            sim_t.z,
            sim_t.vel_x,
            sim_t.vel_y,
            sim_t.yaw,
            sim_t.valid,
            sim_t.timestamp_micros,
            sim_t.length,
            sim_t.width,
            sim_t.height,
            log_t.x,
            log_t.y,
            log_t.vel_x,
            log_t.vel_y,
            log_t.yaw,
            log_t.valid,
            log_t.timestamp_micros,
            action.data,
            planning_agent_controlled,
            state.timestep,
            allow_injection=bool(self.config.allow_new_objects_after_warmup),
        )
        new_traj = datatypes.Trajectory(
            x=u11[0],
            y=u11[1],
            z=u11[2],
            vel_x=u11[3],
            vel_y=u11[4],
            yaw=u11[5],
            valid=u11[6],
            timestamp_micros=u11[7],
            length=u11[8],
            width=u11[9],
            height=u11[10],
        )
        return state.replace(
            sim_trajectory=new_traj,
            timestep=state.timestep + 1,
            sim_agent_actor_states=[],
        )

      cur_traj = state.current_sim_trajectory
      is_builtin_pointwise = (
          type(self._planning_agent_dynamics) is PlanningAgentDynamics
          and 'compute_update' not in self._planning_agent_dynamics.__dict__
          and type(wrapped_dyn)
          in (
              _dynamics.StateDynamics,
              _dynamics.DeltaLocal,
              _dynamics.DeltaGlobal,
              _dynamics.InvertibleBicycleModel,
          )
          and 'compute_update' not in wrapped_dyn.__dict__
      )
      if is_builtin_pointwise:
        tiled_action = datatypes.Action(
            data=jnp.broadcast_to(
                action.data[..., jnp.newaxis, :],
                cur_traj.shape[:-1] + (action.data.shape[-1],),
            ),
            valid=jnp.broadcast_to(
                action.valid[..., jnp.newaxis, :],
                cur_traj.shape[:-1] + (action.valid.shape[-1],),
            ),
        )
        traj_update = wrapped_dyn.compute_update(tiled_action, cur_traj)
      else:
        traj_update = self._planning_agent_dynamics.compute_update(
            action, cur_traj
        )
      traj_update.validate()
      new_traj = _abstract_dynamics.apply_trajectory_update_to_state(
          trajectory_update=traj_update,
          sim_trajectory=state.sim_trajectory,
          reference_trajectory=state.log_trajectory,
          is_controlled=planning_agent_controlled,
          timestep=state.timestep,
          allow_object_injection=self.config.allow_new_objects_after_warmup,
      )
      return state.replace(
          sim_trajectory=new_traj,
          timestep=state.timestep + 1,
          sim_agent_actor_states=[],
      )

    planning_agent_action = self._planning_agent_dynamics.compute_update(
        action, state.current_sim_trajectory
    ).as_action()

    merged_action = planning_agent_action
    merged_controlled = planning_agent_controlled
    # Do not control objects which are initialized in an overlap
    # (likely an articulated bus).
    is_controllable = ~_initialized_overlap(state.log_trajectory)

    updated_sim_agent_actor_states = []
    if rng is not None:
      keys = jax.random.split(rng, len(self._sim_agent_actors))
    else:
      keys = [None] * len(self._sim_agent_actors)
    for agent, actor_state, params, key in zip(
        self._sim_agent_actors,
        state.sim_agent_actor_states,
        self._sim_agent_params,
        keys,
    ):
      agent_output = agent.select_action(params, state, actor_state, key)  # pytype: disable=wrong-arg-types
      updated_sim_agent_actor_states.append(agent_output.actor_state)
      agent_action = agent_output.action
      controlled_by_sim = agent_output.is_controlled & is_controllable
      merged_action_data = jnp.where(
          controlled_by_sim[..., jnp.newaxis],
          agent_action.data,
          merged_action.data,
      )
      merged_action_valid = jnp.where(
          controlled_by_sim[..., jnp.newaxis],
          agent_action.valid,
          merged_action.valid,
      )
      merged_action = datatypes.Action(
          data=merged_action_data, valid=merged_action_valid
      )
      merged_controlled = merged_controlled | controlled_by_sim

    new_traj = self._state_dynamics.forward(  # pytype: disable=wrong-arg-types  # jax-ndarray
        action=merged_action,
        trajectory=state.sim_trajectory,
        reference_trajectory=state.log_trajectory,
        is_controlled=merged_controlled,
        timestep=state.timestep,
        allow_object_injection=self.config.allow_new_objects_after_warmup,
    )
    return state.replace(
        sim_trajectory=new_traj,
        timestep=state.timestep + 1,
        sim_agent_actor_states=updated_sim_agent_actor_states,
    )

  def reward_spec(self) -> specs.Array:
    """Specify the reward spec as just for one object."""
    return specs.Array(shape=(), dtype=jnp.float32)

  def discount_spec(self) -> specs.BoundedArray:
    return specs.BoundedArray(
        shape=(), minimum=0.0, maximum=1.0, dtype=jnp.float32
    )

  def observation_spec(self) -> types.Observation:
    raise NotImplementedError()



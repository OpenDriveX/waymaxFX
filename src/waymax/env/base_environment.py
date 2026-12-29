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

"""Core class definitions for BaseEnvironment.

This environment is designed to work with multiple objects (autonomous driving
vehicle and other objects).
"""

import jax
from dm_env import specs
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, metrics, rewards
from waymax import dynamics as _dynamics
from waymax import mode as _mode
from waymax.env import abstract_environment
from waymax.env import typedefs as types
from waymax.utils import checks as _wm_checks


class BaseEnvironment(abstract_environment.AbstractEnvironment):
  """Waymax environment for multi-agent scenarios."""

  def __init__(
      self,
      dynamics_model: _dynamics.DynamicsModel,
      config: _config.EnvironmentConfig,
  ):
    """Constructs a Waymax environment.

    Args:
      dynamics_model: Dynamics model to use which transitions the simulator
        state to the next timestep given an action.
      config: Waymax environment configs.
    """
    self._dynamics_model = dynamics_model
    self._reward_function = rewards.LinearCombinationReward(config.rewards)
    self.config = config

  @property
  def dynamics(self) -> _dynamics.DynamicsModel:
    return self._dynamics_model

  @jax.named_scope('BaseEnvironment.metrics')
  def metrics(self, state: datatypes.SimulatorState) -> types.Metrics:
    """Computes metrics (lower is better) from state."""
    ctx = (
        _mode.precision_mode(self.config.precision_mode)
        if self.config.precision_mode is not None
        else _mode.precision_mode(_mode.get_precision_mode())
    )
    with ctx:
      return metrics.run_metrics(
          simulator_state=state, metrics_config=self.config.metrics
      )

  def reset(
      self, state: datatypes.SimulatorState, rng: jax.Array | None = None
  ) -> datatypes.SimulatorState:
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
      return state.replace(
          timestep=jnp.array(self.config.init_steps - 1, dtype=jnp.int32),
          sim_trajectory=sim_traj_init,
      )

    # Fills with invalid values (i.e. -1.) and False.
    sim_traj_uninitialized = datatypes.fill_invalid_trajectory(
        state.log_trajectory
    )
    state_uninitialized = state.replace(
        timestep=jnp.array(-1), sim_trajectory=sim_traj_uninitialized
    )
    return datatypes.update_state_by_log(
        state_uninitialized, self.config.init_steps
    )

  def observe(self, state: datatypes.SimulatorState) -> types.Observation:
    """Computes the observation for the given simulation state.

    Here we assume that the default observation is just the simulator state. We
    leave this for the user to override in order to provide a user-specific
    observation function. A user can use this to move some of their model
    specific post-processing into the environment rollout in the actor nodes. If
    they want this post-processing on the accelertor, they can keep this the
    same and implement it on the learner side. We provide some helper functions
    at datatypes.observation.py to help write your own observation functions.

    Args:
      state: Current state of the simulator of shape (...).

    Returns:
      Simulator state as an observation without modifications of shape (...).
    """
    return state

  @jax.named_scope('BaseEnvironment.step')
  def step(
      self,
      state: datatypes.SimulatorState,
      action: datatypes.Action,
      rng: jax.Array | None = None,
  ) -> datatypes.SimulatorState:
    """Advances simulation by one timestep using the dynamics model.

    Args:
      state: The current state of the simulator of shape (...).
      action: The action to apply, of shape (..., num_objects). The
        actions.valid field is used to denote which objects are being controlled
        - objects whose valid is False will fallback to default behavior
        specified by self.dynamics.
      rng: Optional random number generator for stochastic environments.

    Returns:
      The next simulation state after taking an action of shape (...).
    """
    ctx = (
        _mode.precision_mode(self.config.precision_mode)
        if self.config.precision_mode is not None
        else _mode.precision_mode(_mode.get_precision_mode())
    )
    with ctx:
      is_controlled = _get_control_mask(state, self.config)
      new_traj = self.dynamics.forward(  # pytype: disable=wrong-arg-types  # jax-ndarray
          action=action,
          trajectory=state.sim_trajectory,
          reference_trajectory=state.log_trajectory,
          is_controlled=is_controlled,
          timestep=state.timestep,
          allow_object_injection=self.config.allow_new_objects_after_warmup,
      )
      return state.replace(sim_trajectory=new_traj, timestep=state.timestep + 1)

  def _can_reuse_metrics_for_reward(self) -> bool:
    """True only when reward/metrics/reward_from_metrics are unoverridden."""
    return (
        type(self).reward is BaseEnvironment.reward
        and type(self).metrics is BaseEnvironment.metrics
        and type(self).reward_from_metrics
        is BaseEnvironment.reward_from_metrics
        and 'reward' not in self.__dict__
        and 'metrics' not in self.__dict__
        and 'reward_from_metrics' not in self.__dict__
    )

  @jax.named_scope('BaseEnvironment.reward')
  def reward(
      self, state: datatypes.SimulatorState, action: datatypes.Action
  ) -> jax.Array:
    """Computes the reward for a transition.

    Args:
      state: The state used to compute the reward at state.timestep of shape
        (...).
      action: The action applied to state of shape (..., num_objects, dim).

    Returns:
      An array of rewards of shape (..., num_objects).
    """
    return self.reward_from_metrics(state, action, raw_metrics=None)

  @jax.named_scope('BaseEnvironment.reward_from_metrics')
  def reward_from_metrics(
      self,
      state: datatypes.SimulatorState,
      action: datatypes.Action,
      raw_metrics: types.Metrics | None = None,
  ) -> jax.Array:
    """Computes multi-agent reward, reusing precomputed metrics when given."""
    with _mode.precision_mode(_mode.get_precision_mode(self.config.precision_mode)):
      if self.config.compute_reward:
        agent_mask = datatypes.get_control_mask(
            state.object_metadata, self.config.controlled_object
        )
        if (
            raw_metrics is not None
            and type(self._reward_function) is rewards.LinearCombinationReward
            and 'compute' not in self._reward_function.__dict__
        ):
          reward_cfg = self._reward_function._config.rewards
          metric_vals: dict[str, metrics.MetricResult] = {}
          missing: list[str] = []
          for name in reward_cfg:
            if name in raw_metrics:
              metric_vals[name] = raw_metrics[name]
            else:
              missing.append(name)
          if missing:
            sub_cfg = _config.MetricsConfig(metrics_to_run=tuple(missing))
            metric_vals.update(metrics.run_metrics(state, sub_cfg))
          reward = jnp.zeros(agent_mask.shape, dtype=jnp.float32)
          for name, weight in reward_cfg.items():
            reward = reward + (metric_vals[name].masked_value() * agent_mask) * weight
          return reward
        return self._reward_function.compute(state, action, agent_mask)
      reward_spec = _multi_agent_reward_spec(self.config)
      return jnp.zeros(state.shape + reward_spec.shape, dtype=reward_spec.dtype)

  def action_spec(self) -> datatypes.Action:
    # Dynamics model class defines specs for a single agent.
    # Need to expand it to multiple objects.
    single_agent_spec = self.dynamics.action_spec()  # rank 1
    data_spec = specs.BoundedArray(
        shape=(self.config.max_num_objects,) + single_agent_spec.shape,
        dtype=single_agent_spec.dtype,
        minimum=jnp.tile(
            single_agent_spec.minimum[jnp.newaxis, :],
            [self.config.max_num_objects, 1],
        ),
        maximum=jnp.tile(
            single_agent_spec.maximum[jnp.newaxis, :],
            [self.config.max_num_objects, 1],
        ),
    )
    valid_spec = specs.Array(
        shape=(self.config.max_num_objects, 1), dtype=jnp.bool_
    )
    return datatypes.Action(data=data_spec, valid=valid_spec)  # pytype: disable=wrong-arg-types  # jax-ndarray

  def reward_spec(self) -> specs.Array:
    return _multi_agent_reward_spec(self.config)

  def discount_spec(self) -> specs.BoundedArray:
    return specs.BoundedArray(
        shape=(), minimum=0.0, maximum=1.0, dtype=jnp.float32
    )

  def observation_spec(self) -> types.Observation:
    raise NotImplementedError()


def _get_control_mask(
    state: datatypes.SimulatorState, config: _config.EnvironmentConfig
) -> jax.Array:
  """Gets the control mask for a multi-agent environment."""
  if (
      config.controlled_object == _config.ObjectType.VALID
      and not config.allow_new_objects_after_warmup
  ):
    if config.init_steps <= 0:
      return jnp.zeros_like(state.object_metadata.is_valid)
    return datatypes.dynamic_index(
        state.sim_trajectory.valid,
        index=config.init_steps - 1,
        axis=-1,
        keepdims=False,
    )
  else:
    return datatypes.get_control_mask(
        state.object_metadata, config.controlled_object
    )


def _multi_agent_reward_spec(
    config: _config.EnvironmentConfig,
) -> specs.Array:
  """Gets the reward spec for a multi-agent environment."""
  return specs.Array(shape=(config.max_num_objects,), dtype=jnp.float32)

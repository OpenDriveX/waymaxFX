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

"""Utilities for fast jittable rollout of environments in Waymax."""


import jax
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import datatypes, dynamics
from waymax import metrics as _metrics
from waymax import mode as _mode
from waymax.agents import actor_core, expert
from waymax.datatypes import dataclass as _wm_dc
from waymax.env import abstract_environment
from waymax.env import planning_agent_environment as _pae
from waymax.env import typedefs as types
from waymax.utils import checks as _wm_checks


@_wm_dc.pytree_dataclass(frozen=True)
class RolloutCarry:
  """Rollout output that is carried between iterations of the rollout.

  Attributes:
    state: Current state of the simulator after `state.timestep` steps.
    observation: Observation of the simulator state from the environment which
      is called by a given observation function meant to be the input of the
      actor's model.
    rng: Random key which represents the key for randomizing actions and
      initializing parameters for a Waymax actor.
    actor_state: Internal state for whatever the agent needs to keep as its
      state. This can be recurrent embeddings or accounting information.
  """

  state: types.GenericState
  observation: types.Observation
  rng: jax.Array
  actor_state: types.PyTree


@_wm_dc.pytree_dataclass(frozen=True)
class RolloutOutput:
  """Rollout output datatypes.structure for using as output of rollout function.

  Attributes:
    action: Action produced by a functional corresponding to `ActionFuncType`
      which after taking by calling some `environment.step(action)` produces the
      `timestep` information. This is aggregated over a number of timesteps and
      so the shape is (num_timesteps, ..., num_objects, action_dim). The `...`
      of the shapes correspond to any kind of prefix for batching that might be
      applied.
    state: Temporally aggregated information of the output of the simulation
      after calling `environment.step(action)`. This information represents the
      important information from the simulation aggregated through the rollout
      of shape (num_timesteps, ...). The first element of `state` corresponds to
      the initial simulation state.
    observation: Temporally aggregated information of the output of the
      simulation after calling `observe(environment.step(action))`. This
      information  represents the observation of the agent of the simulator
      state aggregated through the rollout of shape (num_timesteps, ...). The
      first element of `observation` corresponds to the initial simulation
      state.
    metrics: Mapping from metric name to metric which contains metrics computed
      on the simulator states aggregated in time of shape (num_timestpes, ...).
      These functions are defined in the `env.metrics(state)` function. As this
      is a mapping, these metrics could be empty if the environment decides not
      to produce metrics. This could be due to speed reasons during the rollout.
    reward: Scalar value of shape (num_timesteps, ..., num_objects) which
      represents the reward achieved at a certain simulator state at the given
      `state.timestep`.
  """

  action: types.GenericAction
  state: types.GenericState
  observation: types.Observation
  metrics: types.Metrics
  reward: jax.Array

  def validate(self):
    """Validates the shape prefix of the actions and timesteps."""
    _wm_checks.assert_equal_shape_prefix(
        (self.action, self.observation, self.state, self.reward),
        prefix_len=len(self.state.shape),
    )

  @property
  def shape(self) -> tuple[int, ...]:
    """Returns the shape prefix for the rollout type."""
    return self.state.shape


# TODO(b/251256348): Update tests for rollout function.
@jax.named_scope('rollout')
def rollout(
    scenario: types.GenericScenario,
    actor: actor_core.WaymaxActorCore,
    env: abstract_environment.AbstractEnvironment,
    rng: jax.Array,
    rollout_num_steps: int = 1,
    actor_params: actor_core.Params | None = None,
) -> RolloutOutput:
  """Performs a rollout from the beginning of a run segment.


  Args:
    scenario: initial SimulatorState to start the rollout of shape (...).
    actor: The action function used to select actions during the rollout.
    env: A stateless Waymax environment used for computing steps, observations,
      and rewards.
    rng: Random key used for generate stochastic actions if needed.
    rollout_num_steps: number of rollout steps.
    actor_params: Parameters used by actor to select actions. It can be None if
      the actor does not require parameters.

  Returns:
    Stacked rollout output  of shape (rollout_num_steps + 1, ...) from the
      simulator when taking an action given the action_fn. There is one extra in
      the time dimension compared to `rollout_num_steps`. This is because we
      prepend the initial timetep to the `timestep` field and append an invalid
      action into the `action` field.
  """
  # TODO(b/246965197) Runtime check that rollout_num_steps is not greater than
  # reset_state.remaining_timesteps
  reset_state = env.reset(scenario)
  init_rng, rng = jax.random.split(rng, 2)
  actor_init_state = actor.init(init_rng, reset_state)

  def _step(
      carry: RolloutCarry, timestep: int
  ) -> tuple[RolloutCarry, RolloutOutput]:
    """Runs one step of the rollout.

    One step of the rollout consists of using the `action_fn` to return an
    action which is used to step through the environment one time.

    Args:
      carry: Output from the previous iteration of the simulation that carries
        over into this iteration. This will be the first element of the tuple
        returned by this function.
      timestep: Current timestep of the simulation.

    Returns:
      Output of this step of simulation. The first element of the tuple
        represents the part of the output carried over into the next step of
        simulation while the second element of the tuple is the final output of
        the simulation which is stacked in the first element.
    """
    del timestep
    action_rng, rng = jax.random.split(carry.rng, 2)
    actor_output = actor.select_action(
        actor_params, carry.state, carry.actor_state, action_rng
    )
    next_state = env.step(carry.state, actor_output.action)
    next_observation = env.observe(next_state)
    next_carry = RolloutCarry(
        state=next_state,
        observation=next_observation,
        rng=rng,
        actor_state=actor_output.actor_state,
    )
    step_metrics = env.metrics(carry.state)
    can_reuse = (
        hasattr(env, '_can_reuse_metrics_for_reward')
        and env._can_reuse_metrics_for_reward()
    )
    if can_reuse:
      step_reward = env.reward_from_metrics(
          carry.state, actor_output.action, raw_metrics=step_metrics
      )
    else:
      step_reward = env.reward(carry.state, actor_output.action)
    return next_carry, RolloutOutput(
        action=actor_output.action,
        state=carry.state,
        observation=carry.observation,
        metrics=step_metrics,
        reward=step_reward,
    )

  init_carry = RolloutCarry(
      state=reset_state,
      observation=env.observe(reset_state),
      rng=rng,
      actor_state=actor_init_state,
  )
  carry, output = jax.lax.scan(  # pytype: disable=wrong-arg-types  # lax-types
      _step, init_carry, xs=jnp.arange(rollout_num_steps)
  )

  padding_action = jax.tree.map(
      lambda x: jnp.zeros_like(x[-1]), output.action
  )
  last_metrics = env.metrics(carry.state)
  can_reuse = (
      hasattr(env, '_can_reuse_metrics_for_reward')
      and env._can_reuse_metrics_for_reward()
  )
  if can_reuse:
    last_reward = env.reward_from_metrics(
        carry.state, padding_action, raw_metrics=last_metrics
    )
  else:
    last_reward = env.reward(carry.state, padding_action)
  last_output = RolloutOutput(
      action=padding_action,
      state=carry.state,
      observation=carry.observation,
      metrics=last_metrics,
      reward=last_reward,
  )

  output = jax.tree.map(
      lambda x, y: jnp.concatenate([x, y[jnp.newaxis]], axis=0),
      output,
      last_output,
  )
  output.validate()
  return output


def rollout_log_by_expert_sdc(
    scenario: types.GenericScenario,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel,
    rollout_num_steps: int = 1,
) -> RolloutOutput:
  """Rollouts state using logged expert actions specified by dynamics_model."""
  return rollout(
      scenario,
      expert.create_expert_actor(dynamics_model),
      env,
      rng=jax.random.PRNGKey(0),  # Not used for expert actions.
      rollout_num_steps=rollout_num_steps,
  )


@_wm_dc.pytree_dataclass(frozen=True)
class ExpertEvalOutput:
  """Per-step metric results and final SDC pose from expert evaluation."""

  metrics: types.Metrics
  final_sdc_x: jax.Array
  final_sdc_y: jax.Array
  final_sdc_z: jax.Array
  final_sdc_vel_x: jax.Array
  final_sdc_vel_y: jax.Array
  final_sdc_yaw: jax.Array
  final_sdc_valid: jax.Array


def _can_use_fused_expert_eval(
    scenario: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel,
    rollout_num_steps: int,
) -> tuple[bool, float, float, float]:
  """Checks eligibility for whole-episode fused CUDA expert evaluation."""
  if (
      type(env) is not _pae.PlanningAgentEnvironment
      or type(env).reset is not _pae.PlanningAgentEnvironment.reset
      or type(env).step is not _pae.PlanningAgentEnvironment.step
      or type(env).metrics is not _pae.PlanningAgentEnvironment.metrics
      or 'reset' in env.__dict__
      or 'step' in env.__dict__
      or 'metrics' in env.__dict__
      or bool(env._sim_agent_actors)
      or type(env._planning_agent_dynamics) is not _pae.PlanningAgentDynamics
      or 'compute_update' in env._planning_agent_dynamics.__dict__
      or type(dynamics_model) is not dynamics.InvertibleBicycleModel
      or type(env._planning_agent_dynamics.wrapped_dynamics)
      is not dynamics.InvertibleBicycleModel
      or 'compute_update' in dynamics_model.__dict__
      or 'inverse' in dynamics_model.__dict__
  ):
    return False, 0.1, 10.4, 0.3
  wdyn = env._planning_agent_dynamics.wrapped_dynamics
  if (
      wdyn._dt != dynamics_model._dt
      or wdyn._max_accel != dynamics_model._max_accel
      or wdyn._max_steering != dynamics_model._max_steering
      or wdyn._normalize_actions != dynamics_model._normalize_actions
  ):
    return False, 0.1, 10.4, 0.3
  init_steps = int(env.config.init_steps)
  num_t = int(scenario.log_trajectory.num_timesteps)
  if (
      init_steps < 1
      or rollout_num_steps < 1
      or rollout_num_steps > 128
      or init_steps + rollout_num_steps > num_t
  ):
    return False, 0.1, 10.4, 0.3
  ctx = (
      _mode.precision_mode(env.config.precision_mode)
      if env.config.precision_mode is not None
      else _mode.precision_mode(_mode.get_precision_mode())
  )
  with ctx:
    ok_all7, kim_dt, kim_max_acc, kim_max_steer = (
        _pae._can_use_fused_all7_sdc_cuda(
            env.config.metrics.metrics_to_run, scenario  # type: ignore[arg-type]
        )
    )
    if not ok_all7:
      return False, 0.1, 10.4, 0.3
    log_t = scenario.log_trajectory
    f32_extra = (
        log_t.z,
        log_t.vel_x,
        log_t.vel_y,
        log_t.yaw,
        log_t.length,
        log_t.width,
    )
    if any(a.dtype != jnp.float32 for a in f32_extra):
      return False, 0.1, 10.4, 0.3
    if not _ck.can_use_cuda_ffi(*f32_extra):
      return False, 0.1, 10.4, 0.3
    return True, kim_dt, kim_max_acc, kim_max_steer


@jax.named_scope('evaluate_expert_rollout')
def evaluate_expert_rollout(
    scenario: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel | None = None,
    *,
    rollout_num_steps: int | None = None,
) -> ExpertEvalOutput:
  """Evaluates an open/closed-loop expert rollout and returns all step metrics.

  Semantics match:
    ``s = env.reset(scenario)``
    repeated ``rollout_num_steps`` times:
      ``act = expert.select_action({}, s, None, None).action``
      ``sdc_act = select_by_onehot(act, s.object_metadata.is_sdc, False)``
      ``s = env.step(s, sdc_act)``
      ``m = env.metrics(s)``

  Uses the single-kernel whole-episode CUDA FFI evaluator when eligible
  (``PlanningAgentEnvironment``, ``InvertibleBicycleModel``, ``algo_exact``,
  standard 7 metrics, float32, non-AD), and transparently falls back to exact
  ``jax.lax.scan`` otherwise (preserving CPU, ``math_exact``, ``float64``,
  autodiff, custom dynamics/metrics, and reactive sim agents).
  """
  if dynamics_model is None:
    if isinstance(env, _pae.PlanningAgentEnvironment):
      dynamics_model = env._planning_agent_dynamics.wrapped_dynamics
    else:
      dynamics_model = env.dynamics
  if rollout_num_steps is None:
    init_steps = int(getattr(getattr(env, 'config', None), 'init_steps', 1))
    rollout_num_steps = max(
        1, int(scenario.log_trajectory.num_timesteps) - init_steps
    )
  rollout_num_steps = int(rollout_num_steps)

  use_fused, kim_dt, kim_max_acc, kim_max_steer = _can_use_fused_expert_eval(
      scenario, env, dynamics_model, rollout_num_steps
  )
  if use_fused:
    assert isinstance(env, _pae.PlanningAgentEnvironment)
    assert isinstance(dynamics_model, dynamics.InvertibleBicycleModel)
    assert scenario.sdc_paths is not None
    _wm_checks.assert_equal(
        env.config.max_num_objects, scenario.log_trajectory.num_objects
    )
    log_t = scenario.log_trajectory
    rg = scenario.roadgraph_points
    sp = scenario.sdc_paths
    out21 = _ck.eval_expert_all7_cuda(
        log_t.x,
        log_t.y,
        log_t.z,
        log_t.vel_x,
        log_t.vel_y,
        log_t.yaw,
        log_t.length,
        log_t.width,
        log_t.valid,
        scenario.object_metadata.is_sdc,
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
        init_steps=int(env.config.init_steps),
        rollout_steps=rollout_num_steps,
        allow_injection=bool(env.config.allow_new_objects_after_warmup),
        dyn_dt=float(dynamics_model._dt),
        dyn_max_accel=float(dynamics_model._max_accel),
        dyn_max_steering=float(dynamics_model._max_steering),
        dyn_normalize_actions=bool(dynamics_model._normalize_actions),
        kim_dt=kim_dt,
        kim_max_acc=kim_max_acc,
        kim_max_steer=kim_max_steer,
    )
    metric_dict = {
        'offroad': _metrics.MetricResult.create_and_validate(out21[0], out21[1]),
        'overlap': _metrics.MetricResult.create_and_validate(out21[2], out21[3]),
        'log_divergence': _metrics.MetricResult.create_and_validate(
            out21[4], out21[5]
        ),
        'kinematic_infeasibility': _metrics.MetricResult.create_and_validate(
            out21[6], out21[7]
        ),
        'sdc_wrongway': _metrics.MetricResult.create_and_validate(
            out21[8], out21[9]
        ),
        'sdc_progression': _metrics.MetricResult.create_and_validate(
            out21[10], out21[11]
        ),
        'sdc_off_route': _metrics.MetricResult.create_and_validate(
            out21[12], out21[13]
        ),
    }
    return ExpertEvalOutput(
        metrics=metric_dict,
        final_sdc_x=out21[14],
        final_sdc_y=out21[15],
        final_sdc_z=out21[16],
        final_sdc_vel_x=out21[17],
        final_sdc_vel_y=out21[18],
        final_sdc_yaw=out21[19],
        final_sdc_valid=out21[20],
    )

  # Exact pure-JAX / general fallback (supports CPU, math_exact, float64, AD,
  # custom metrics/dynamics/sim agents).
  s0 = env.reset(scenario)
  actor = expert.create_expert_actor(dynamics_model=dynamics_model)
  is_planning_env = isinstance(env, _pae.PlanningAgentEnvironment)

  def _body(s, _):
    act = actor.select_action({}, s, None, None).action
    if is_planning_env:
      act = datatypes.select_by_onehot(
          act, s.object_metadata.is_sdc, keepdims=False
      )
    s_next = env.step(s, act)
    m = env.metrics(s_next)
    return s_next, m

  s_end, metric_hist = jax.lax.scan(_body, s0, None, length=rollout_num_steps)
  cur = s_end.current_sim_trajectory
  is_sdc = s_end.object_metadata.is_sdc
  return ExpertEvalOutput(
      metrics=metric_hist,
      final_sdc_x=datatypes.select_by_onehot(cur.x, is_sdc, keepdims=False)[..., 0],
      final_sdc_y=datatypes.select_by_onehot(cur.y, is_sdc, keepdims=False)[..., 0],
      final_sdc_z=datatypes.select_by_onehot(cur.z, is_sdc, keepdims=False)[..., 0],
      final_sdc_vel_x=datatypes.select_by_onehot(
          cur.vel_x, is_sdc, keepdims=False
      )[..., 0],
      final_sdc_vel_y=datatypes.select_by_onehot(
          cur.vel_y, is_sdc, keepdims=False
      )[..., 0],
      final_sdc_yaw=datatypes.select_by_onehot(
          cur.yaw, is_sdc, keepdims=False
      )[..., 0],
      final_sdc_valid=datatypes.select_by_onehot(
          cur.valid, is_sdc, keepdims=False
      )[..., 0],
  )

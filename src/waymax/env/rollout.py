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

from collections.abc import Callable, Sequence

import jax
from jax import numpy as jnp

from waymax import _cpu_kernels as _cpuk
from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, dynamics
from waymax import metrics as _metrics
from waymax import mode as _mode
from waymax.agents import actor_core, expert
from waymax.datatypes import dataclass as _wm_dc
from waymax.env import abstract_environment
from waymax.env import planning_agent_environment as _pae
from waymax.env import typedefs as types
from waymax.metrics import metric_factory as _metric_factory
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


_STD_METRIC_ORDER = _pae._STD_ALL7_ORDER


def _can_use_fused_expert_eval_impl(
    scenario: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel,
    rollout_num_steps: int,
    platform: str,
) -> tuple[bool, float, float, float, bool]:
  """Checks eligibility for whole-episode fused expert evaluation (CUDA or CPU)."""
  fail = (False, 0.1, 10.4, 0.3, False)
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
    return fail
  wdyn = env._planning_agent_dynamics.wrapped_dynamics
  if (
      wdyn._dt != dynamics_model._dt
      or wdyn._max_accel != dynamics_model._max_accel
      or wdyn._max_steering != dynamics_model._max_steering
      or wdyn._normalize_actions != dynamics_model._normalize_actions
  ):
    return fail
  init_steps = int(env.config.init_steps)
  num_t = int(scenario.log_trajectory.num_timesteps)
  if (
      init_steps < 1
      or rollout_num_steps < 1
      or (platform == 'cuda' and rollout_num_steps > 128)
      or init_steps + rollout_num_steps > num_t
  ):
    return fail
  with _pae._precision_ctx(env.config.precision_mode):
    ok_all7, _, _, kim_dt, kim_max_acc, kim_max_steer = (
        _pae._check_fused_sdc_eligibility(
            env.config.metrics.metrics_to_run,
            scenario,  # type: ignore[arg-type]
            platform=platform,
            require_all7=True,
        )
    )
    if not ok_all7:
      return fail
    log_t = scenario.log_trajectory
    f32_extra = (log_t.z, log_t.vel_x, log_t.vel_y, log_t.yaw, log_t.length, log_t.width)
    can_fn = _ck.can_use_cuda_ffi if platform == 'cuda' else _cpuk.can_use_cpu_ffi
    if any(a.dtype != jnp.float32 for a in f32_extra) or not can_fn(*f32_extra):
      return fail
    return True, kim_dt, kim_max_acc, kim_max_steer, _mode.is_math_exact()


def _can_use_fused_expert_eval(
    scenario: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel,
    rollout_num_steps: int,
) -> tuple[bool, float, float, float]:
  """Checks eligibility for whole-episode fused CUDA expert evaluation."""
  ok, kdt, kma, kms, _ = _can_use_fused_expert_eval_impl(
      scenario, env, dynamics_model, rollout_num_steps, 'cuda'
  )
  return ok, kdt, kma, kms


def _can_use_fused_expert_eval_cpu(
    scenario: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment,
    dynamics_model: dynamics.DynamicsModel,
    rollout_num_steps: int,
) -> tuple[bool, float, float, float, bool]:
  """Checks eligibility for whole-episode fused CPU FFI expert evaluation."""
  return _can_use_fused_expert_eval_impl(
      scenario, env, dynamics_model, rollout_num_steps, 'cpu'
  )


def _out14_to_metric_dict(
    out14: tuple[jax.Array, ...], mask: int = 0x7F
) -> dict[str, _metrics.MetricResult]:
  return {
      name: _metrics.MetricResult.create_and_validate(out14[2 * i], out14[2 * i + 1])
      for i, name in enumerate(_STD_METRIC_ORDER)
      if mask & (1 << i)
  }


def _final_sdc_fields(state: datatypes.SimulatorState) -> tuple[jax.Array, ...]:
  cur, is_sdc = state.current_sim_trajectory, state.object_metadata.is_sdc
  fields = (cur.x, cur.y, cur.z, cur.vel_x, cur.vel_y, cur.yaw, cur.valid)
  return tuple(
      a[..., 0] for a in datatypes.select_by_onehot(fields, is_sdc, keepdims=False)
  )


def _scan_custom_metrics(
    state: datatypes.SimulatorState,
    custom_names: tuple[str, ...],
    start: int,
    steps: int,
) -> types.Metrics:
  custom_cfg = _config.MetricsConfig(metrics_to_run=custom_names)

  def _custom_step(_, t_scalar):
    ts = t_scalar if state.timestep.ndim == 0 else jnp.broadcast_to(t_scalar, state.timestep.shape)
    return None, _metric_factory.run_metrics(state.replace(timestep=ts), custom_cfg)

  _, custom_hist = jax.lax.scan(
      _custom_step, None, jnp.arange(start, start + steps, dtype=jnp.int32)
  )
  return custom_hist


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

  Uses the single-kernel whole-episode CUDA or CPU FFI evaluator when eligible
  and transparently falls back to exact ``jax.lax.scan`` otherwise.
  """
  if dynamics_model is None:
    dynamics_model = (
        env._planning_agent_dynamics.wrapped_dynamics
        if isinstance(env, _pae.PlanningAgentEnvironment)
        else env.dynamics
    )
  if rollout_num_steps is None:
    init_steps = int(getattr(getattr(env, 'config', None), 'init_steps', 1))
    rollout_num_steps = max(1, int(scenario.log_trajectory.num_timesteps) - init_steps)
  rollout_num_steps = int(rollout_num_steps)

  for platform in ('cuda', 'cpu'):
    ok, kim_dt, kim_max_acc, kim_max_steer, is_math = _can_use_fused_expert_eval_impl(
        scenario, env, dynamics_model, rollout_num_steps, platform
    )
    if ok:
      assert isinstance(env, _pae.PlanningAgentEnvironment)
      assert isinstance(dynamics_model, dynamics.InvertibleBicycleModel)
      assert scenario.sdc_paths is not None
      _wm_checks.assert_equal(env.config.max_num_objects, scenario.log_trajectory.num_objects)
      log_t, rg, sp = scenario.log_trajectory, scenario.roadgraph_points, scenario.sdc_paths
      base_args = (
          log_t.x, log_t.y, log_t.z, log_t.vel_x, log_t.vel_y, log_t.yaw,
          log_t.length, log_t.width, log_t.valid, scenario.object_metadata.is_sdc,
          rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,  # type: ignore[union-attr]
          sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route,
      )
      kw = {
          'init_steps': int(env.config.init_steps),
          'rollout_steps': rollout_num_steps,
          'allow_injection': bool(env.config.allow_new_objects_after_warmup),
          'dyn_dt': float(dynamics_model._dt),
          'dyn_max_accel': float(dynamics_model._max_accel),
          'dyn_max_steering': float(dynamics_model._max_steering),
          'dyn_normalize_actions': bool(dynamics_model._normalize_actions),
          'kim_dt': kim_dt,
          'kim_max_acc': kim_max_acc,
          'kim_max_steer': kim_max_steer,
      }
      out21 = (
          _ck.eval_expert_all7_cuda(*base_args, **kw)
          if platform == 'cuda'
          else _cpuk.eval_expert_all7_cpu(*base_args, sp.ids, math_exact=is_math, **kw)
      )
      return ExpertEvalOutput(
          metrics=_out14_to_metric_dict(out21),
          final_sdc_x=out21[14],
          final_sdc_y=out21[15],
          final_sdc_z=out21[16],
          final_sdc_vel_x=out21[17],
          final_sdc_vel_y=out21[18],
          final_sdc_yaw=out21[19],
          final_sdc_valid=out21[20],
      )

  # Exact pure-JAX / general fallback (supports math_exact, float64, AD, custom).
  s0 = env.reset(scenario)
  actor = expert.create_expert_actor(dynamics_model=dynamics_model)
  is_planning_env = isinstance(env, _pae.PlanningAgentEnvironment)

  def _body(s, _):
    act = actor.select_action({}, s, None, None).action
    if is_planning_env:
      act = datatypes.select_by_onehot(act, s.object_metadata.is_sdc, keepdims=False)
    s_next = env.step(s, act)
    return s_next, env.metrics(s_next)

  s_end, metric_hist = jax.lax.scan(_body, s0, None, length=rollout_num_steps)
  fx, fy, fz, fvx, fvy, fyaw, fval = _final_sdc_fields(s_end)
  return ExpertEvalOutput(
      metrics=metric_hist,
      final_sdc_x=fx, final_sdc_y=fy, final_sdc_z=fz,
      final_sdc_vel_x=fvx, final_sdc_vel_y=fvy, final_sdc_yaw=fyaw, final_sdc_valid=fval,
  )


@_wm_dc.pytree_dataclass(frozen=True)
class RolloutEvalOutput:
  """Per-step metric results, final state, and final SDC pose from rollout eval."""

  metrics: types.Metrics
  final_state: types.GenericState
  final_sdc_x: jax.Array
  final_sdc_y: jax.Array
  final_sdc_z: jax.Array
  final_sdc_vel_x: jax.Array
  final_sdc_vel_y: jax.Array
  final_sdc_yaw: jax.Array
  final_sdc_valid: jax.Array


@jax.named_scope('evaluate_rollout_metrics')
def evaluate_rollout_metrics(
    state: datatypes.SimulatorState,
    env: abstract_environment.AbstractEnvironment | None = None,
    *,
    rollout_num_steps: int | None = None,
    start_step: int | None = None,
    metrics_to_run: Sequence[str] | None = None,
    init_steps: int | None = None,
) -> types.Metrics:
  """Evaluates per-step metrics across a completed ``sim_trajectory`` in 1 shot.

  Model-agnostic whole-episode evaluator: works identically for trajectories
  produced by ANY custom model, any dynamics model, and with or without reactive
  sim agents. Uses fused CUDA/CPU FFI when eligible, else exact ``jax.lax.scan``.
  """
  eff_init_steps = (
      int(init_steps)
      if init_steps is not None
      else int(getattr(getattr(env, 'config', None), 'init_steps', 1))
  )
  eff_start = int(start_step) if start_step is not None else eff_init_steps
  eff_steps = (
      int(rollout_num_steps)
      if rollout_num_steps is not None
      else max(1, int(state.sim_trajectory.num_timesteps) - eff_start)
  )
  if eff_steps < 1:
    raise ValueError(f'rollout_num_steps must be >= 1, got {eff_steps}')

  if metrics_to_run is not None:
    req_metrics = tuple(metrics_to_run)
  elif env is not None and hasattr(env, 'config'):
    req_metrics = tuple(env.config.metrics.metrics_to_run)
  else:
    req_metrics = tuple(_config.MetricsConfig().metrics_to_run)

  prec = env.config.precision_mode if (env is not None and hasattr(env, 'config')) else None
  with _pae._precision_ctx(prec):
    env_is_pae_default = env is None or (
        type(env) is _pae.PlanningAgentEnvironment
        and type(env).metrics is _pae.PlanningAgentEnvironment.metrics
        and 'metrics' not in env.__dict__
    )
    if env_is_pae_default and eff_start >= 0:
      for platform in ('cuda', 'cpu'):
        ok, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
            _pae._check_fused_sdc_eligibility(
                req_metrics, state, platform=platform, require_all7=False
            )
        )
        if ok:
          sim_t, log_t, rg = state.sim_trajectory, state.log_trajectory, state.roadgraph_points
          sp = state.sdc_paths if (mask & _ck._ROUTE_METRIC_MASK) else None
          base_args = (
              sim_t.x, sim_t.y, sim_t.z, sim_t.vel_x, sim_t.vel_y, sim_t.yaw,
              sim_t.length, sim_t.width, sim_t.valid, log_t.x, log_t.y, log_t.valid,
              state.object_metadata.is_sdc,
              rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,  # type: ignore[union-attr]
              None if sp is None else sp.x,
              None if sp is None else sp.y,
              None if sp is None else sp.arc_length,
              None if sp is None else sp.valid,
              None if sp is None else sp.on_route,
          )
          kw = {
              'init_steps': eff_init_steps, 'metric_mask': mask,
              'kim_dt': kim_dt, 'kim_max_acc': kim_max_acc, 'kim_max_steer': kim_max_steer,
          }
          if platform == 'cuda':
            chunks = [
                _ck.eval_rollout_metrics_sdc_algo_cuda(
                    *base_args, start_step=eff_start + off,
                    rollout_steps=min(128, eff_steps - off), **kw,
                )
                for off in range(0, eff_steps, 128)
            ]
            out14 = chunks[0] if len(chunks) == 1 else tuple(
                jnp.concatenate([c[i] for c in chunks], axis=0) for i in range(14)
            )
          else:
            out14 = _cpuk.eval_rollout_metrics_sdc_cpu(
                *base_args, None if sp is None else sp.ids,
                start_step=eff_start, rollout_steps=eff_steps,
                math_exact=_mode.is_math_exact(), **kw,
            )
          out_map = _out14_to_metric_dict(out14, mask)
          if custom_names:
            out_map.update(_scan_custom_metrics(state, custom_names, eff_start, eff_steps))
          return {name: out_map[name] for name in req_metrics}

    # Exact pure-JAX / general fallback.
    use_env_metrics = env is not None and (
        metrics_to_run is None
        or (hasattr(env, 'config') and tuple(req_metrics) == tuple(env.config.metrics.metrics_to_run))
    )
    use_pae_subset = (
        not use_env_metrics
        and isinstance(env, _pae.PlanningAgentEnvironment)
        and type(env).metrics is _pae.PlanningAgentEnvironment.metrics
        and 'metrics' not in env.__dict__
    )
    select_sdc = env is None or isinstance(env, _pae.PlanningAgentEnvironment)
    m_cfg = _config.MetricsConfig(metrics_to_run=req_metrics)
    is_sdc = state.object_metadata.is_sdc

    def _fallback_step(_, t_scalar):
      ts = t_scalar if state.timestep.ndim == 0 else jnp.broadcast_to(t_scalar, state.timestep.shape)
      st_t = state.replace(timestep=ts)
      if use_env_metrics:
        assert env is not None
        return None, env.metrics(st_t)
      if use_pae_subset:
        assert isinstance(env, _pae.PlanningAgentEnvironment)
        return None, env._compute_metrics_impl(st_t, metrics_to_run=req_metrics)
      if not select_sdc:
        return None, _metric_factory.run_metrics(st_t, m_cfg)
      sel: dict[str, _metrics.MetricResult] = {}
      rem_names: list[str] = []
      reg = _metric_factory._METRICS_REGISTRY
      for name in req_metrics:
        if name == 'offroad' and isinstance(m_obj := reg.get('offroad'), _metrics.OffroadMetric):
          sel['offroad'] = m_obj.compute_sdc(st_t)
        elif name == 'overlap' and isinstance(m_obj := reg.get('overlap'), _metrics.OverlapMetric):
          sel['overlap'] = m_obj.compute_sdc(st_t)
        else:
          rem_names.append(name)
      if rem_names:
        raw = _metric_factory.run_metrics(st_t, _config.MetricsConfig(metrics_to_run=tuple(rem_names)))
        has_sdc = jnp.any(is_sdc, axis=-1)
        sdc_idx = jnp.argmax(is_sdc, axis=-1)[..., jnp.newaxis]
        for name, mres in raw.items():
          if name in ('kinematic_infeasibility', 'log_divergence') and mres.shape == (*state.shape, state.num_objects):
            val = jnp.take_along_axis(mres.value, sdc_idx, axis=-1)[..., 0]
            msk = jnp.take_along_axis(mres.valid, sdc_idx, axis=-1)[..., 0]
            mres = _metrics.MetricResult.create_and_validate(
                jnp.where(has_sdc, val, jnp.float32(0.0)), msk & has_sdc
            )
          elif name in ('overlap', 'offroad') and mres.shape == (*state.shape, state.num_objects):
            mres = datatypes.select_by_onehot(mres, is_sdc, keepdims=False)
          if name == 'kinematic_infeasibility':
            after_init = ts > (eff_init_steps - 1)
            mres = _metrics.MetricResult.create_and_validate(
                jnp.where(after_init, mres.value, 0.0), jnp.where(after_init, mres.valid, False)
            )
          sel[name] = mres
      return None, {name: sel[name] for name in req_metrics}

    _, hist = jax.lax.scan(
        _fallback_step, None, jnp.arange(eff_start, eff_start + eff_steps, dtype=jnp.int32)
    )
    return hist


@jax.named_scope('evaluate_policy_rollout')
def evaluate_policy_rollout(
    scenario: datatypes.SimulatorState,
    actor: actor_core.WaymaxActorCore | Callable[..., datatypes.Action],
    env: abstract_environment.AbstractEnvironment,
    *,
    rng: jax.Array | None = None,
    rollout_num_steps: int | None = None,
    actor_params: actor_core.Params | None = None,
) -> RolloutEvalOutput:
  """Fast model-agnostic rollout + whole-episode metric evaluation for any policy."""
  init_steps = int(getattr(getattr(env, 'config', None), 'init_steps', 1))
  if rollout_num_steps is None:
    rollout_num_steps = max(1, int(scenario.log_trajectory.num_timesteps) - init_steps)
  rollout_num_steps = int(rollout_num_steps)
  if rng is None:
    rng = jax.random.PRNGKey(0)

  s0 = env.reset(scenario)
  is_pae = isinstance(env, _pae.PlanningAgentEnvironment)
  is_actor_core = hasattr(actor, 'select_action') and hasattr(actor, 'init')

  if is_actor_core:
    init_rng, scan_rng = jax.random.split(rng, 2)
    a0_state = actor.init(init_rng, s0)

    def _scan_actor(carry, _):
      s, a_state, key = carry
      act_key, next_key = jax.random.split(key, 2)
      out = actor.select_action(actor_params, s, a_state, act_key)
      act = out.action
      if is_pae and act.shape == (*s.shape, s.num_objects):
        act = datatypes.select_by_onehot(act, s.object_metadata.is_sdc, keepdims=False)
      return (env.step(s, act), out.actor_state, next_key), None

    (s_end, _, _), _ = jax.lax.scan(_scan_actor, (s0, a0_state, scan_rng), None, length=rollout_num_steps)
  else:
    def _scan_fn(s, _):
      act = actor(s)  # type: ignore[operator]
      if is_pae and act.shape == (*s.shape, s.num_objects):
        act = datatypes.select_by_onehot(act, s.object_metadata.is_sdc, keepdims=False)
      return env.step(s, act), None

    s_end, _ = jax.lax.scan(_scan_fn, s0, None, length=rollout_num_steps)

  metric_hist = evaluate_rollout_metrics(
      s_end, env, rollout_num_steps=rollout_num_steps, start_step=init_steps, init_steps=init_steps
  )
  fx, fy, fz, fvx, fvy, fyaw, fval = _final_sdc_fields(s_end)
  return RolloutEvalOutput(
      metrics=metric_hist, final_state=s_end,
      final_sdc_x=fx, final_sdc_y=fy, final_sdc_z=fz,
      final_sdc_vel_x=fvx, final_sdc_vel_y=fvy, final_sdc_yaw=fyaw, final_sdc_valid=fval,
  )

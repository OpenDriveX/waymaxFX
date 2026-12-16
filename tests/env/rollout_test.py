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

import functools
import unittest

import jax
from jax import numpy as jnp

from waymax import config as _config
from waymax import dataloader, datatypes, dynamics
from waymax import env as _env
from waymax.agents import expert
from waymax.utils import test_utils

TEST_DATA_PATH = test_utils.ROUTE_DATA_PATH
ROUTE_NUM_PATHS = test_utils.ROUTE_NUM_PATHS
ROUTE_NUM_POINTS_PER_PATH = test_utils.ROUTE_NUM_POINTS_PER_PATH


class UtilsTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    self.batch_dims = (2, 1)
    self.max_num_objects = 4
    self.dataset_config = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=4,
        batch_dims=(2, 1),
        include_sdc_paths=True,
        num_paths=ROUTE_NUM_PATHS,
        num_points_per_path=ROUTE_NUM_POINTS_PER_PATH,
    )
    self.state_t0 = next(
        dataloader.simulator_state_generator(config=self.dataset_config)
    )

  def test_rollout_log_by_expert_sdc_runs_end2end_with_real_data(self):
    rollout_num_steps = 2
    env_config = _config.EnvironmentConfig(
        init_steps=2, max_num_objects=self.dataset_config.max_num_objects
    )
    env = _env.BaseEnvironment(
        dynamics_model=dynamics.DeltaGlobal(), config=env_config
    )
    rollout_fn = functools.partial(
        _env.rollout_log_by_expert_sdc,
        rollout_num_steps=rollout_num_steps,
        env=env,
        dynamics_model=env.dynamics,
    )
    # (obs, action, reward (Array), obs).
    out = rollout_fn(self.state_t0)
    # (rollout_num_steps, batch_dims).
    exp_shape = (rollout_num_steps + 1,) + self.batch_dims
    self.assertEqual(out.observation.shape, exp_shape)
    self.assertEqual(
        out.observation.sim_trajectory.x.shape,
        exp_shape + (self.max_num_objects, 91),
    )
    self.assertEqual(
        out.action.shape, exp_shape + (env_config.max_num_objects,)
    )

  def test_rollout_result_matches_dynamics_and_reward(self):
    env = _env.BaseEnvironment(
        dynamics_model=dynamics.DeltaGlobal(),
        config=_config.EnvironmentConfig(
            init_steps=2,
            max_num_objects=self.dataset_config.max_num_objects,
        ),
    )

    def _expert_action_fn(state, obs, rng):
      del obs, rng
      prev_sim_traj = datatypes.dynamic_slice(
          state.sim_trajectory, state.timestep, 1, axis=-1
      )
      logged_next_traj = datatypes.dynamic_slice(
          state.log_trajectory, state.timestep + 1, 1, axis=-1
      )
      combined_traj = jax.tree.map(
          lambda x, y: jnp.concatenate([x, y], axis=-1),
          prev_sim_traj,
          logged_next_traj,
      )
      return env.dynamics.inverse(
          combined_traj, metadata=state.object_metadata, timestep=0
      )

    result = _env.rollout(
        self.state_t0,
        expert.create_expert_actor(env.dynamics),
        env,
        rng=jax.random.PRNGKey(0),
        rollout_num_steps=2,
    )

    # Do a manual rollout as a reference.
    def _run_rollout(init_state):
      init_state = env.reset(init_state)
      state = init_state
      manual_rollout = []
      for _ in range(2):
        action = _expert_action_fn(state, None, None)
        next_state = env.step(state, action)
        output = _env.RolloutOutput(
            state=state,
            observation=env.observe(state),
            action=action,
            metrics={},
            reward=env.reward(state, action),
        )
        manual_rollout.append(output)
        state = next_state
      manual_rollout = jax.tree_util.tree_map(
          lambda *inputs: jnp.stack(inputs, axis=0), *manual_rollout
      )
      # Add back in the initial timestep.
      last_state = jax.tree_util.tree_map(
          lambda x: x[None], jax.tree_util.tree_map(jnp.asarray, next_state)
      )
      all_states = jax.tree_util.tree_map(
          lambda x, y: jnp.concatenate((x, y)), manual_rollout.state, last_state
      )
      last_observation = jax.tree_util.tree_map(
          lambda x: x[None], env.observe(next_state)
      )
      all_observations = jax.tree_util.tree_map(
          lambda x, y: jnp.concatenate((x, y)),
          manual_rollout.observation,
          last_observation,
      )
      invalid_action = datatypes.Action(
          data=jnp.zeros_like(action.data), valid=jnp.zeros_like(action.valid)
      )
      action = datatypes.Action(
          data=jnp.concatenate(
              (manual_rollout.action.data, invalid_action.data[None])
          ),
          valid=jnp.concatenate(
              (manual_rollout.action.valid, invalid_action.valid[None])
          ),
      )
      last_reard = env.reward(next_state, invalid_action)
      all_rewards = jnp.concatenate((manual_rollout.reward, last_reard[None]))
      return _env.RolloutOutput(
          state=all_states,
          observation=all_observations,
          action=action,
          metrics={},
          reward=all_rewards,
      )

    manual_rollout = _run_rollout(self.state_t0)

    def _assert_all_close(x, y):
      if x is None:
        self.assertIsNone(y)
      else:
        self.assertAllClose(x, y)

    with self.subTest('manual rollout produces same results as scan'):
      jax.tree_util.tree_map(
          _assert_all_close, result.state, manual_rollout.state
      )
      self.assertAllClose(result.action, manual_rollout.action)
      self.assertAllClose(result.reward, manual_rollout.reward)

  def test_sdc_environment_rollout_without_observation_function_correct_shape(
      self,
  ):
    dataset_config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
    )
    state_t0 = next(dataloader.simulator_state_generator(config=dataset_config))

    env = _env.PlanningAgentEnvironment(
        dynamics_model=dynamics.DeltaGlobal(),
        config=_config.EnvironmentConfig(),
    )
    result = _env.rollout(
        state_t0,
        expert.create_expert_actor(env.dynamics),
        env,
        rng=jax.random.PRNGKey(0),
        rollout_num_steps=2,
    )
    self.assertEqual(
        result.observation.shape,
        (3,),
    )

  def test_base_and_planning_env_reward_from_metrics_parity(self):
    """reward_from_metrics and BraxWrapper.step match standalone reward bit-exact."""
    from waymax.env.wrappers import brax_wrapper

    env_cfg = _config.EnvironmentConfig(
        init_steps=2,
        max_num_objects=self.dataset_config.max_num_objects,
        metrics=_config.MetricsConfig(
            metrics_to_run=('offroad', 'overlap', 'log_divergence')
        ),
    )
    base_env = _env.BaseEnvironment(dynamics.DeltaGlobal(), env_cfg)
    st_b = base_env.reset(self.state_t0)
    act_b = jax.tree.map(
        lambda x: jnp.zeros(self.batch_dims + x.shape, dtype=x.dtype),
        base_env.action_spec(),
    )
    m_b = base_env.metrics(st_b)
    self.assertAllClose(
        base_env.reward_from_metrics(st_b, act_b, raw_metrics=m_b),
        base_env.reward(st_b, act_b),
        atol=0.0,
        rtol=0.0,
    )

    plan_env = _env.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    bw = brax_wrapper.BraxWrapper(plan_env, plan_env.dynamics, env_cfg)
    ts0 = bw.reset(self.state_t0)
    act_p = jax.tree.map(
        lambda x: jnp.zeros(self.batch_dims + x.shape, dtype=x.dtype),
        bw.action_spec(),
    )
    ts1 = bw.step(ts0, act_p)
    self.assertAllClose(
        ts1.reward,
        plan_env.reward(ts0.state, act_p),
        atol=0.0,
        rtol=0.0,
    )

  def test_custom_reward_metrics_and_linear_reward_subclasses_not_bypassed(
      self,
  ):
    """Overridden reward()/metrics()/LinearCombinationReward.compute() must run."""
    from waymax import rewards
    from waymax.env.wrappers import brax_wrapper

    env_cfg = _config.EnvironmentConfig(
        init_steps=2,
        max_num_objects=self.dataset_config.max_num_objects,
        metrics=_config.MetricsConfig(
            metrics_to_run=('offroad', 'overlap', 'log_divergence')
        ),
    )
    base_actor = expert.create_expert_actor(dynamics.DeltaGlobal())

    class CustomPlanEnv(_env.PlanningAgentEnvironment):

      def reward(self, state, action):
        del action
        return jnp.full(state.shape, 99.0, dtype=jnp.float32)

    class CustomMetricsPlanEnv(_env.PlanningAgentEnvironment):

      def metrics(self, state):
        m = super().metrics(state)
        m['offroad'] = m['offroad'].replace(
            value=jnp.full_like(m['offroad'].value, 42.0),
            valid=jnp.ones_like(m['offroad'].valid),
        )
        return m

    class CustomBaseEnv(_env.BaseEnvironment):

      def reward(self, state, action):
        del action
        return jnp.full(
            state.shape + (self.config.max_num_objects,), 77.0, dtype=jnp.float32
        )

    class CustomBraxWrapper(brax_wrapper.BraxWrapper):

      def reward(self, state, action):
        del action
        return jnp.full(state.shape, 88.0, dtype=jnp.float32)

    class CustomBraxMetricsWrapper(brax_wrapper.BraxWrapper):

      def metrics(self, state):
        m = super().metrics(state)
        m['offroad'] = m['offroad'].replace(
            value=jnp.full_like(m['offroad'].value, 13.0),
            valid=jnp.ones_like(m['offroad'].valid),
        )
        return m

    class CustomLinearReward(rewards.LinearCombinationReward):

      def compute(self, simulator_state, action, agent_mask):
        del action
        return jnp.where(agent_mask, 55.0, 0.0).astype(jnp.float32)

    # 1. CustomPlanEnv overriding reward() -> rollout & BraxWrapper return 99.0.
    c_plan = CustomPlanEnv(dynamics.DeltaGlobal(), env_cfg)
    sdc_actor = expert.create_expert_actor(c_plan.dynamics)
    ro_c = _env.rollout(
        self.state_t0, sdc_actor, c_plan, rng=jax.random.PRNGKey(0), rollout_num_steps=2
    )
    self.assertAllClose(ro_c.reward, jnp.full_like(ro_c.reward, 99.0))
    bw_c = brax_wrapper.BraxWrapper(c_plan, c_plan.dynamics, env_cfg)
    ts0 = bw_c.reset(self.state_t0)
    act_p = jax.tree.map(
        lambda x: jnp.zeros(self.batch_dims + x.shape, dtype=x.dtype),
        bw_c.action_spec(),
    )
    self.assertAllClose(bw_c.step(ts0, act_p).reward, jnp.full(self.batch_dims, 99.0))

    # 2. CustomMetricsPlanEnv overriding metrics() must not pollute reward().
    cm_plan = CustomMetricsPlanEnv(dynamics.DeltaGlobal(), env_cfg)
    plain_plan = _env.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    ro_cm = _env.rollout(
        self.state_t0, sdc_actor, cm_plan, rng=jax.random.PRNGKey(0), rollout_num_steps=2
    )
    ro_plain = _env.rollout(
        self.state_t0, sdc_actor, plain_plan, rng=jax.random.PRNGKey(0), rollout_num_steps=2
    )
    self.assertAllClose(
        ro_cm.metrics['offroad'].value,
        jnp.full_like(ro_cm.metrics['offroad'].value, 42.0),
    )
    self.assertAllClose(ro_cm.reward, ro_plain.reward, atol=0.0, rtol=0.0)
    bw_cm = brax_wrapper.BraxWrapper(cm_plan, cm_plan.dynamics, env_cfg)
    ts_cm = bw_cm.step(bw_cm.reset(self.state_t0), act_p)
    self.assertAllClose(ts_cm.metrics['offroad'].value, jnp.full(self.batch_dims, 42.0))
    self.assertAllClose(ts_cm.reward, plain_plan.reward(ts0.state, act_p), atol=0.0, rtol=0.0)

    # 3. CustomBaseEnv overriding reward() -> rollout returns 77.0.
    c_base = CustomBaseEnv(dynamics.DeltaGlobal(), env_cfg)
    ro_b = _env.rollout(
        self.state_t0, base_actor, c_base, rng=jax.random.PRNGKey(0), rollout_num_steps=2
    )
    self.assertAllClose(ro_b.reward, jnp.full_like(ro_b.reward, 77.0))

    # 4. CustomBraxWrapper overriding reward() & metrics().
    cbw = CustomBraxWrapper(plain_plan, plain_plan.dynamics, env_cfg)
    self.assertAllClose(cbw.step(cbw.reset(self.state_t0), act_p).reward, jnp.full(self.batch_dims, 88.0))
    cbw_m = CustomBraxMetricsWrapper(plain_plan, plain_plan.dynamics, env_cfg)
    ts_cbwm = cbw_m.step(cbw_m.reset(self.state_t0), act_p)
    self.assertAllClose(ts_cbwm.metrics['offroad'].value, jnp.full(self.batch_dims, 13.0))
    self.assertAllClose(ts_cbwm.reward, plain_plan.reward(ts0.state, act_p), atol=0.0, rtol=0.0)

    # 5. CustomLinearReward subclass overriding compute() -> 55.0 everywhere.
    custom_rew = CustomLinearReward(env_cfg.rewards)
    plan_cr = _env.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    plan_cr._reward_function = custom_rew
    st_cr = plan_cr.reset(self.state_t0)
    m_cr = plan_cr.metrics(st_cr)
    self.assertAllClose(plan_cr.reward(st_cr, act_p), jnp.full(self.batch_dims, 55.0))
    self.assertAllClose(
        plan_cr.reward_from_metrics(st_cr, act_p, raw_metrics=m_cr),
        jnp.full(self.batch_dims, 55.0),
    )
    bw_cr = brax_wrapper.BraxWrapper(plan_cr, plan_cr.dynamics, env_cfg)
    self.assertAllClose(
        bw_cr.step(bw_cr.reset(self.state_t0), act_p).reward,
        jnp.full(self.batch_dims, 55.0),
    )
    base_cr = _env.BaseEnvironment(dynamics.DeltaGlobal(), env_cfg)
    base_cr._reward_function = custom_rew
    st_bcr = base_cr.reset(self.state_t0)
    act_b = jax.tree.map(
        lambda x: jnp.zeros(self.batch_dims + x.shape, dtype=x.dtype),
        base_cr.action_spec(),
    )
    m_bcr = base_cr.metrics(st_bcr)
    self.assertAllClose(
        base_cr.reward_from_metrics(st_bcr, act_b, raw_metrics=m_bcr),
        base_cr.reward(st_bcr, act_b),
        atol=0.0,
        rtol=0.0,
    )

    # 6. Instance-level patched env.reward must not be bypassed by rollout.
    patched_plan = _env.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    patched_plan.reward = lambda s, a: jnp.full(s.shape, 66.0, dtype=jnp.float32)
    ro_patch = _env.rollout(
        self.state_t0, sdc_actor, patched_plan, rng=jax.random.PRNGKey(0), rollout_num_steps=2
    )
    self.assertAllClose(ro_patch.reward, jnp.full_like(ro_patch.reward, 66.0))

  def test_planning_env_multi_sdc_and_custom_dynamics_parity(self):
    """Multi-SDC masks and custom DynamicsModel see exact full-object updates."""
    from waymax import agents

    env_cfg = _config.EnvironmentConfig(
        init_steps=2,
        max_num_objects=self.dataset_config.max_num_objects,
    )
    # Build a state with 2 SDCs far apart (> 100 m) to catch select_by_onehot summing.
    base_env = _env.PlanningAgentEnvironment(dynamics.DeltaGlobal(), env_cfg)
    st0 = base_env.reset(self.state_t0)
    num_obj = st0.num_objects
    multi_sdc = jnp.zeros_like(st0.object_metadata.is_sdc)
    multi_sdc = multi_sdc.at[..., 0].set(True).at[..., 1].set(True)
    x_sep = st0.sim_trajectory.x.at[..., 0, :].set(100.0).at[..., 1, :].set(500.0)
    y_sep = st0.sim_trajectory.y.at[..., 0, :].set(20.0).at[..., 1, :].set(-80.0)
    valid_both = st0.sim_trajectory.valid.at[..., 0, :].set(True).at[..., 1, :].set(True)
    st_multi = st0.replace(
        object_metadata=st0.object_metadata.replace(is_sdc=multi_sdc),
        sim_trajectory=st0.sim_trajectory.replace(x=x_sep, y=y_sep, valid=valid_both),
    )
    act = datatypes.Action(
        data=jnp.broadcast_to(
            jnp.array([1.5, -0.5, 0.0], dtype=jnp.float32),
            self.batch_dims + (3,),
        ),
        valid=jnp.ones(self.batch_dims + (1,), dtype=jnp.bool_),
    )
    # Test both without sim_agent_actors and with a sim agent actor.
    sim_actor = agents.IDMRoutePolicy(
        is_controlled_func=lambda s: ~s.object_metadata.is_sdc
    )
    for sim_actors, sim_params in (([], []), ([sim_actor], [{}])):
      penv = _env.PlanningAgentEnvironment(
          dynamics.DeltaGlobal(),
          env_cfg,
          sim_agent_actors=sim_actors,
          sim_agent_params=sim_params,
      )
      st_m = penv.reset(st_multi)
      # Re-apply separated positions after reset (reset copies log_trajectory).
      st_m = st_m.replace(
          sim_trajectory=st_m.sim_trajectory.replace(
              x=x_sep, y=y_sep, valid=valid_both
          )
      )
      st_next = jax.jit(penv.step)(st_m, act)
      t_next = int(st_next.timestep)
      # Object 0 must advance from x=100 -> 101.5; Object 1 from x=500 -> 501.5.
      self.assertAllClose(st_next.sim_trajectory.x[..., 0, t_next], jnp.full(self.batch_dims, 101.5))
      self.assertAllClose(st_next.sim_trajectory.x[..., 1, t_next], jnp.full(self.batch_dims, 501.5))
      self.assertAllClose(st_next.sim_trajectory.y[..., 0, t_next], jnp.full(self.batch_dims, 19.5))
      self.assertAllClose(st_next.sim_trajectory.y[..., 1, t_next], jnp.full(self.batch_dims, -80.5))

    # Custom DynamicsModel must observe full trajectory.num_objects == num_obj.
    seen_num_objects = []

    class CustomDeltaGlobal(dynamics.DeltaGlobal):

      def compute_update(self, action, trajectory):
        seen_num_objects.append(trajectory.num_objects)
        return super().compute_update(action, trajectory)

    penv_custom = _env.PlanningAgentEnvironment(CustomDeltaGlobal(), env_cfg)
    st_c = penv_custom.reset(self.state_t0)
    _ = penv_custom.step(st_c, act)
    self.assertEqual(seen_num_objects, [num_obj])


if __name__ == '__main__':
  unittest.main()

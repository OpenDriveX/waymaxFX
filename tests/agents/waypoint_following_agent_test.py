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

"""Tests for waypoint_following_agent."""

import unittest

import jax
from jax import numpy as jnp

from waymax import config as _config
from waymax import dataloader, datatypes
from waymax.agents import constant_speed, waypoint_following_agent
from waymax.utils import test_utils

TEST_DATA_PATH = test_utils.ROUTE_DATA_PATH


def make_sim_traj(
    ref_traj: datatypes.Trajectory, position: jax.Array, speed: float = 1.0
) -> datatypes.Trajectory:
  new_x = jnp.ones_like(ref_traj.x) * position[..., 0]
  new_y = jnp.ones_like(ref_traj.y) * position[..., 1]
  vel_x = speed * jnp.cos(ref_traj.yaw)
  vel_y = speed * jnp.sin(ref_traj.yaw)
  new_traj = ref_traj.replace(x=new_x, y=new_y, vel_x=vel_x, vel_y=vel_y)
  new_traj.validate()
  return datatypes.dynamic_slice(new_traj, 0, 1, axis=-1)


class WaypointFollowingAgentTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    test_traj = datatypes.Trajectory(
        x=jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        y=jnp.array([-1.0, 0.0, 0.0, 0.0, 1.0, 2.0]),
        z=jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        vel_x=jnp.array([15.0, 10.0, 10.0, 10.0, 10.0, 0.0]),
        vel_y=jnp.array([15.0, 10.0, 10.0, 10.0, 10.0, 0.0]),
        yaw=jnp.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        timestamp_micros=jnp.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.int32
        ),
        valid=jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=bool),
        length=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        width=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        height=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
    )
    self.test_traj = jax.tree.map(lambda x: x[jnp.newaxis], test_traj)
    test_traj_with_invalid = test_traj.replace(
        x=jnp.array([0.0, 1.0, -1.0, -1.0, 4.0, 5.0]),
        y=jnp.array([-1.0, 0.0, -1.0, -1.0, 1.0, 2.0]),
        z=jnp.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0]),
        valid=jnp.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=bool),
    )
    self.test_traj_with_invalid = jax.tree.map(
        lambda x: x[jnp.newaxis], test_traj_with_invalid
    )
    self.config = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        max_num_objects=8,
        data_format=_config.DataFormat.TFRECORD,
    )
    self.state_t0 = next(dataloader.simulator_state_generator(self.config))

    self.config_batched = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        max_num_objects=8,
        batch_dims=(4,),
        data_format=_config.DataFormat.TFRECORD,
    )
    self.state_batched = next(
        dataloader.simulator_state_generator(self.config_batched)
    )

  def test_invalidates_at_end_of_trajectory(self):
    new_speed = jnp.ones((1,), dtype=jnp.float32) * 1000.0
    new_valid = jnp.ones_like(new_speed, dtype=jnp.bool_)
    with self.subTest('valid trajectory'):
      cur_sim_traj = make_sim_traj(
          self.test_traj, self.test_traj.xyz[0, -1], 1000.0
      )
      next_traj = constant_speed.ConstantSpeedPolicy(
          speed=10.0
      )._get_next_trajectory_by_projection(
          self.test_traj,
          cur_sim_traj=cur_sim_traj,
          new_speed=new_speed,
          new_speed_valid=new_valid,
      )
      self.assertFalse(next_traj.valid[0])

    with self.subTest('invalid trajectory'):
      # Both of these cases should be invalidated.

      # Current log state valid, next state invalid.
      cur_sim_traj = make_sim_traj(
          self.test_traj, self.test_traj.xyz[0, 1], 1000.0
      )
      next_traj = constant_speed.ConstantSpeedPolicy(
          speed=10.0
      )._get_next_trajectory_by_projection(
          self.test_traj_with_invalid,
          cur_sim_traj=cur_sim_traj,
          new_speed=new_speed,
          new_speed_valid=new_valid,
      )
      self.assertFalse(next_traj.valid[0])

      # Current log state invalid, next state valid.
      cur_sim_traj = make_sim_traj(
          self.test_traj, self.test_traj.xyz[0, 3], 1000.0
      )
      next_traj = constant_speed.ConstantSpeedPolicy(
          speed=10.0
      )._get_next_trajectory_by_projection(
          self.test_traj_with_invalid,
          cur_sim_traj=cur_sim_traj,
          new_speed=new_speed,
          new_speed_valid=new_valid,
      )
      self.assertFalse(next_traj.valid[0])

  def test_next_speed_is_set(self):
    new_speed = jnp.ones((1,), dtype=jnp.float32) * 4.5
    new_valid = jnp.ones_like(new_speed, dtype=jnp.bool_)
    cur_sim_traj = make_sim_traj(self.test_traj, self.test_traj.xyz[0, 1], 1.0)
    next_traj = constant_speed.ConstantSpeedPolicy(
        speed=13.0
    )._get_next_trajectory_by_projection(
        self.test_traj,
        cur_sim_traj=cur_sim_traj,
        new_speed=new_speed,
        new_speed_valid=new_valid,
    )
    result_speed = jnp.linalg.norm(next_traj.vel_xy[0, 0], keepdims=True)
    self.assertAllClose(result_speed, new_speed)

  def test_zero_velocity_does_not_move(self):
    new_speed = jnp.ones((1,), dtype=jnp.float32) * 0.0
    new_valid = jnp.ones_like(new_speed, dtype=jnp.bool_)
    cur_sim_traj = make_sim_traj(self.test_traj, self.test_traj.xyz[0, 1], 0.0)
    next_traj = constant_speed.ConstantSpeedPolicy(
        speed=13.0
    )._get_next_trajectory_by_projection(
        self.test_traj,
        cur_sim_traj=cur_sim_traj,
        new_speed=new_speed,
        new_speed_valid=new_valid,
    )
    next_xyz = next_traj.xyz[0, 0]
    self.assertAllClose(next_xyz, self.test_traj.xyz[0, 1])

  def test_high_velocity_reaches_final_waypoint(self):
    new_speed = jnp.ones((1,), dtype=jnp.float32) * 0.0
    new_valid = jnp.ones_like(new_speed, dtype=jnp.bool_)
    cur_sim_traj = make_sim_traj(
        self.test_traj, self.test_traj.xyz[0, 1], 1000.0
    )
    next_traj = constant_speed.ConstantSpeedPolicy(
        speed=13.0
    )._get_next_trajectory_by_projection(
        self.test_traj,
        cur_sim_traj=cur_sim_traj,
        new_speed=new_speed,
        new_speed_valid=new_valid,
        dt=0.1,
    )
    next_xyz = next_traj.xyz[0, 0]
    self.assertAllClose(next_xyz, self.test_traj.xyz[0, 5])

  def test_runs_e2e_on_real_data(self):
    with self.subTest('TestUnbatched'):
      next_traj = constant_speed.ConstantSpeedPolicy(
          speed=13.0
      ).update_trajectory(self.state_t0)
      next_traj.validate()
      self.assertEqual(next_traj.shape, (self.config.max_num_objects, 1))

    with self.subTest('TestBatched'):
      next_traj = constant_speed.ConstantSpeedPolicy(
          speed=13.0
      ).update_trajectory(self.state_batched)
      next_traj.validate()
      self.assertEqual(
          next_traj.shape,
          self.config_batched.batch_dims
          + (self.config_batched.max_num_objects, 1),
      )


class IDMRoutePolicyTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    test_traj = datatypes.Trajectory(
        x=jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        y=jnp.array([-1.0, 0.0, 0.0, 0.0, 1.0, 2.0]),
        z=jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        vel_x=jnp.array([10.0, 10.0, 10.0, 10.0, 10.0, 0.0]),
        vel_y=jnp.array([10.0, 10.0, 10.0, 10.0, 10.0, 0.0]),
        yaw=jnp.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        timestamp_micros=jnp.array([0, 0, 0, 0, 0, 0], dtype=jnp.int32),
        valid=jnp.array([True, True, True, True, True, True]),
        length=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        width=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        height=jnp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
    )
    self.test_traj = jax.tree.map(lambda x: x[jnp.newaxis], test_traj)

    self.config = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        max_num_objects=8,
        data_format=_config.DataFormat.TFRECORD,
    )
    self.state_t0 = next(dataloader.simulator_state_generator(self.config))

    self.config_batched = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        max_num_objects=8,
        batch_dims=(4,),
        data_format=_config.DataFormat.TFRECORD,
    )
    self.state_batched = next(
        dataloader.simulator_state_generator(self.config_batched)
    )

  def test_lead_distance(self):
    agent_future = jnp.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    collision_indicator = jnp.array([False, False, True, True])
    result = waypoint_following_agent.IDMRoutePolicy()._compute_lead_distance(
        agent_future, collision_indicator
    )
    self.assertEqual(result, 2.0)

  def test_lead_velocity(self):
    future_speeds = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    collision_per_agent = jnp.array([
        [False, False, False, True],
        [False, False, True, False],
        [False, True, True, False],
    ])
    result = waypoint_following_agent.IDMRoutePolicy()._compute_lead_velocity(
        future_speeds, collision_per_agent
    )
    self.assertEqual(result, 9.0)

  def test_decelerates_near_collision(self):
    # Create a test with a close collision, causing the vehicle to output
    # the max deceleration.
    obj_a = self.test_traj  # (1, 6)
    obj_b = datatypes.Trajectory(
        x=jnp.array([3.0]),
        y=jnp.array([0.0]),
        z=jnp.array([0.0]),
        vel_x=jnp.array([1.0]),
        vel_y=jnp.array([1.0]),
        yaw=jnp.array([0.0]),
        timestamp_micros=jnp.array([0]),
        valid=jnp.array([True]),
        length=jnp.array([0.1]),
        width=jnp.array([0.1]),
        height=jnp.array([0.1]),
    )
    obj_b = jax.tree_util.tree_map(
        lambda x: jnp.repeat(x[:, jnp.newaxis], obj_a.shape[-1], axis=-1), obj_b
    )
    objects = jax.tree_util.tree_map(
        lambda x, y: jnp.concatenate([x, y], axis=-2), obj_a, obj_b
    )
    cur_speed = jnp.array([10.0, 10.0])
    cur_position = jax.tree_util.tree_map(lambda x: x[..., :1], objects)
    max_accel = 1.13
    max_decel = 1.78
    delta = 4.0
    desired_vel = 30.0
    result = waypoint_following_agent.IDMRoutePolicy(
        max_accel=max_accel,
        max_decel=max_decel,
        desired_vel=desired_vel,
        min_spacing=1.0,
        safe_time_headway=1.0,
        max_lookahead=6,
        delta=delta,
        lookahead_from_current_position=False,
        invalidate_on_end=True,
    )._get_accel(objects, objects.xyz[:, 0, :], cur_speed, cur_position)
    # First agent should yield to second agent.
    # Second agent for free-road behavior.
    free_road_speed = max_accel * (1 - (cur_speed[0] / desired_vel) ** delta)
    self.assertLess(result[0], 0)
    self.assertAllClose(result[1], free_road_speed)

  @test_utils.parameters((1.0, 10.0, 30.0), (2.0, 10.0, 15.0))
  def test_free_road_behavior(self, max_accel, cur_speed, desired_speed):
    # Create a test with a no collisions, causing the vehicle to behave
    # according to the "free-road behavior", defined as:
    # accel = max_a * (1 - (v / v0)^delta))
    waypoints = self.test_traj
    delta = 4.0
    cur_position = jax.tree_util.tree_map(lambda x: x[..., :1], waypoints)
    result = waypoint_following_agent.IDMRoutePolicy(
        max_accel=max_accel,
        max_decel=max_accel,
        desired_vel=desired_speed,
        max_lookahead=6,
        delta=delta,
    )._get_accel(
        waypoints, waypoints.xyz[:, 0, :], jnp.array([cur_speed]), cur_position
    )

    expected_result = max_accel * (1 - (cur_speed / desired_speed) ** delta)
    self.assertAllClose(result, [expected_result])

  def test_runs_e2e_on_real_data(self):
    with self.subTest('TestUnbatched'):
      next_traj = waypoint_following_agent.IDMRoutePolicy().update_trajectory(
          self.state_t0
      )
      next_traj.validate()
      self.assertEqual(next_traj.shape, (self.config.max_num_objects, 1))

    with self.subTest('TestBatched'):
      next_traj = waypoint_following_agent.IDMRoutePolicy().update_trajectory(
          self.state_batched
      )
      next_traj.validate()
      self.assertEqual(
          next_traj.shape,
          self.config_batched.batch_dims
          + (self.config_batched.max_num_objects, 1),
      )

  def test_analytic_headway_sat_matches_4d_reference_adversarial(self):
    """Analytic O(N^2) headway SAT matches 4D pairwise SAT on adversarial pairs."""
    import numpy as np

    from waymax.utils import geometry as _geom

    rng = np.random.default_rng(19)
    batch_size, num_obj = 4, 24
    base_x = rng.uniform(-3000.0, 3000.0, (batch_size, 1)).astype(np.float32)
    base_y = rng.uniform(-3000.0, 3000.0, (batch_size, 1)).astype(np.float32)
    x = base_x + rng.uniform(-12.0, 12.0, (batch_size, num_obj)).astype(np.float32)
    y = base_y + rng.uniform(-12.0, 12.0, (batch_size, num_obj)).astype(np.float32)
    z = np.zeros_like(x)
    vx = rng.uniform(-10.0, 10.0, (batch_size, num_obj)).astype(np.float32)
    vy = rng.uniform(-10.0, 10.0, (batch_size, num_obj)).astype(np.float32)
    yaw = rng.choice(
        [0.0, np.pi / 2, np.pi, -np.pi / 2, np.pi / 2 + 1e-7, 0.42, -1.15],
        size=(batch_size, num_obj),
    ).astype(np.float32)
    length = rng.choice([0.0, 2.5, 4.8, 11.0, -1.0], size=(batch_size, num_obj)).astype(np.float32)
    width = rng.choice([0.0, 1.8, 2.2, -1.0], size=(batch_size, num_obj)).astype(np.float32)
    height = np.ones_like(x)
    valid = rng.uniform(size=(batch_size, num_obj)) > 0.15
    ts = np.zeros((batch_size, num_obj), dtype=np.int32)

    curr = datatypes.Trajectory(
        x=jnp.asarray(x)[..., None],
        y=jnp.asarray(y)[..., None],
        z=jnp.asarray(z)[..., None],
        vel_x=jnp.asarray(vx)[..., None],
        vel_y=jnp.asarray(vy)[..., None],
        yaw=jnp.asarray(yaw)[..., None],
        valid=jnp.asarray(valid)[..., None],
        timestamp_micros=jnp.asarray(ts)[..., None],
        length=jnp.asarray(length)[..., None],
        width=jnp.asarray(width)[..., None],
        height=jnp.asarray(height)[..., None],
    )

    def _ref_accel(policy, obj_curr):
      traj = obj_curr
      if policy.additional_headway_points > 0:
        traj = waypoint_following_agent._add_headway_waypoints(
            traj,
            distance=policy.additional_lookahead_distance,
            num_points=policy.additional_headway_points,
        )
      t5 = traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
      c5 = obj_curr.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
      coll = _geom.compute_pairwise_overlaps_two_sets(t5, c5)
      sm = jnp.eye(num_obj, dtype=jnp.bool_)[None, :, :, None]
      cv = traj.valid[..., None, :] & obj_curr.valid[..., None, :, :] & ~sm
      coll = jnp.where(cv, coll, False)
      sp_t = jnp.broadcast_to(obj_curr.speed[..., None, :, :], coll.shape)
      lv = policy._compute_lead_velocity(sp_t, coll, obj_curr.valid[..., None, :, :])
      ld = policy._compute_lead_distance(
          agent_future=traj.xyz,
          collision_indicator=coll.any(axis=-2),
          current_position=obj_curr.xyz,
          agent_future_valid=traj.valid,
      )
      cs = obj_curr.speed[..., 0]
      s_star = policy.min_spacing_s0 + jnp.maximum(
          0,
          cs * policy.safe_time_headway
          + cs * (cs - lv) / (2 * jnp.sqrt(policy.max_accel * policy.max_decel)),
      )
      s_star = jnp.where(
          (ld == waypoint_following_agent._DEFAULT_LEAD_DISTANCE)
          | (lv == waypoint_following_agent._DEFAULT_LEAD_VELOCITY),
          0,
          s_star,
      )
      ld = jnp.where(ld == 0, waypoint_following_agent._MINIMUM_LEAD_DISTANCE, ld)
      return policy.max_accel * (
          1 - (cs / policy.desired_vel) ** policy.delta - (s_star / ld) ** 2
      )

    for pts, dist in ((10, 10.0), (0, 10.0), (5, 0.0), (40, 10.0), (8, -5.0)):
      policy = waypoint_following_agent.IDMRoutePolicy(
          lookahead_from_current_position=True,
          additional_lookahead_points=pts,
          additional_lookahead_distance=dist,
      )
      got = jax.jit(policy._get_accel)(
          curr, curr.xyz[..., 0, :], curr.speed[..., 0], curr
      )
      ref = jax.jit(lambda c, p=policy: _ref_accel(p, c))(curr)
      self.assertAllClose(got, ref, atol=1e-5, rtol=1e-5)

  def test_headway_sat_near_parallel_utm_quantization_and_inf_speed_parity(
      self,
  ):
    """Exact parity on near-parallel grazing, UTM (5000,5000) holes, and +inf speed."""
    import numpy as np

    from waymax.utils import geometry as _geom

    def _make_curr(x, y, vx, vy, yaw, length=4.0, width=2.0):
      n = len(x)
      return datatypes.Trajectory(
          x=jnp.asarray(x, dtype=jnp.float32)[:, None],
          y=jnp.asarray(y, dtype=jnp.float32)[:, None],
          z=jnp.zeros((n, 1), dtype=jnp.float32),
          vel_x=jnp.asarray(vx, dtype=jnp.float32)[:, None],
          vel_y=jnp.asarray(vy, dtype=jnp.float32)[:, None],
          yaw=jnp.asarray(yaw, dtype=jnp.float32)[:, None],
          valid=jnp.ones((n, 1), dtype=jnp.bool_),
          timestamp_micros=jnp.zeros((n, 1), dtype=jnp.int32),
          length=jnp.full((n, 1), length, dtype=jnp.float32),
          width=jnp.full((n, 1), width, dtype=jnp.float32),
          height=jnp.ones((n, 1), dtype=jnp.float32),
      )

    def _ref_4d(policy, obj_curr, log_waypoints=None):
      num_obj = obj_curr.num_objects
      if policy.lookahead_from_current_position:
        traj = obj_curr
      else:
        traj = log_waypoints
      if policy.additional_headway_points > 0:
        traj = waypoint_following_agent._add_headway_waypoints(
            traj,
            distance=policy.additional_lookahead_distance,
            num_points=policy.additional_headway_points,
        )
      t5 = traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
      c5 = obj_curr.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
      coll = _geom.compute_pairwise_overlaps_two_sets(t5, c5)
      sm = jnp.eye(num_obj, dtype=jnp.bool_)[:, :, None]
      cv = traj.valid[:, None, :] & obj_curr.valid[None, :, :] & ~sm
      coll = jnp.where(cv, coll, False)
      sp_t = jnp.broadcast_to(obj_curr.speed[None, :, :], coll.shape)
      lv = policy._compute_lead_velocity(sp_t, coll, obj_curr.valid[None, :, :])
      ld = policy._compute_lead_distance(
          agent_future=traj.xyz,
          collision_indicator=coll.any(axis=-2),
          current_position=obj_curr.xyz,
          agent_future_valid=traj.valid,
      )
      cs = obj_curr.speed[..., 0]
      s_star = policy.min_spacing_s0 + jnp.maximum(
          0,
          cs * policy.safe_time_headway
          + cs * (cs - lv) / (2 * jnp.sqrt(policy.max_accel * policy.max_decel)),
      )
      s_star = jnp.where(
          (ld == waypoint_following_agent._DEFAULT_LEAD_DISTANCE)
          | (lv == waypoint_following_agent._DEFAULT_LEAD_VELOCITY),
          0,
          s_star,
      )
      ld = jnp.where(ld == 0, waypoint_following_agent._MINIMUM_LEAD_DISTANCE, ld)
      return policy.max_accel * (
          1 - (cs / policy.desired_vel) ** policy.delta - (s_star / ld) ** 2
      ), coll

    default_policy = waypoint_following_agent.IDMRoutePolicy()

    # Case 1: Origin near-parallel grazing where k=0, 1 miss due to FP32
    # absorption while k=2..9 strictly collide under default IDMRoutePolicy().
    curr_parallel = _make_curr(
        x=[0.0, 5.0],
        y=[0.0, 2.0 + 1e-7],
        vx=[10.0, 0.0],
        vy=[0.0, 0.0],
        yaw=[0.0, 1.79e-7],
    )
    ref_p, coll_p = _ref_4d(default_policy, curr_parallel)
    # Confirm this test case truly exercises non-zero first collision index.
    self.assertFalse(bool(coll_p[0, 1, 0]))
    self.assertTrue(bool(jnp.any(coll_p[0, 1, 2:])))
    got_p = jax.jit(default_policy._get_accel)(
        curr_parallel,
        curr_parallel.xyz[:, 0, :],
        curr_parallel.speed[:, 0],
        curr_parallel,
    )
    self.assertAllClose(got_p, ref_p, atol=1e-5, rtol=1e-5)

    # Case 2: WOMD UTM (5000, 5000) coordinates with grazing lateral offsets
    # where FP32 quantization creates non-contiguous collision holes across k.
    th = np.float32(0.7)
    ca, sa = np.cos(th), np.sin(th)
    ux, uy = np.float32(5000.0), np.float32(5000.0)
    found_hole = False
    for eps_lat in (-2e-4, -1e-4, 0.0, 1e-4, 2e-4):
      lat = np.float32(2.0 + eps_lat)
      bx = np.float32(ux + 5.0 * ca - lat * sa)
      by = np.float32(uy + 5.0 * sa + lat * ca)
      curr_utm = _make_curr(
          x=[ux, bx],
          y=[uy, by],
          vx=[10.0 * ca, 0.0],
          vy=[10.0 * sa, 0.0],
          yaw=[th, th],
      )
      ref_u, coll_u = _ref_4d(default_policy, curr_utm)
      seq = np.asarray(coll_u[0, 1])
      if np.any(seq) and not seq[0]:
        found_hole = True
      got_u = jax.jit(default_policy._get_accel)(
          curr_utm,
          curr_utm.xyz[:, 0, :],
          curr_utm.speed[:, 0],
          curr_utm,
      )
      self.assertAllClose(got_u, ref_u, atol=1e-5, rtol=1e-5)
    self.assertTrue(found_hole)

    # Case 3: Earlier colliding partner has +inf speed while a later colliding
    # partner has finite speed (5.0) across all three IDM code paths.
    curr_inf = _make_curr(
        x=[0.0, 4.0, 8.0],
        y=[0.0, 0.0, 0.0],
        vx=[10.0, np.inf, 5.0],
        vy=[0.0, 0.0, 0.0],
        yaw=[0.0, 0.0, 0.0],
        length=2.0,
        width=2.0,
    )
    for pts in (10, 35):
      pol = waypoint_following_agent.IDMRoutePolicy(
          lookahead_from_current_position=True,
          additional_lookahead_points=pts,
          additional_lookahead_distance=10.0,
      )
      ref_i, _ = _ref_4d(pol, curr_inf)
      got_i = jax.jit(pol._get_accel)(
          curr_inf, curr_inf.xyz[:, 0, :], curr_inf.speed[:, 0], curr_inf
      )
      self.assertAllClose(got_i, ref_i, atol=1e-5, rtol=1e-5)

    # Also check lookahead_from_current_position=False with +inf lead speed.
    steps = jnp.arange(6, dtype=jnp.float32) * 2.0
    log_wp = datatypes.Trajectory(
        x=jnp.stack([steps, jnp.full((6,), 4.0), jnp.full((6,), 8.0)], axis=0),
        y=jnp.zeros((3, 6), dtype=jnp.float32),
        z=jnp.zeros((3, 6), dtype=jnp.float32),
        vel_x=jnp.broadcast_to(curr_inf.vel_x, (3, 6)),
        vel_y=jnp.zeros((3, 6), dtype=jnp.float32),
        yaw=jnp.zeros((3, 6), dtype=jnp.float32),
        valid=jnp.ones((3, 6), dtype=jnp.bool_),
        timestamp_micros=jnp.zeros((3, 6), dtype=jnp.int32),
        length=jnp.full((3, 6), 2.0, dtype=jnp.float32),
        width=jnp.full((3, 6), 2.0, dtype=jnp.float32),
        height=jnp.ones((3, 6), dtype=jnp.float32),
    )
    pol_log = waypoint_following_agent.IDMRoutePolicy(
        lookahead_from_current_position=False,
        max_lookahead=6,
        additional_lookahead_points=0,
    )
    ref_l, _ = _ref_4d(pol_log, curr_inf, log_waypoints=log_wp)
    got_l = jax.jit(pol_log._get_accel)(
        log_wp, curr_inf.xyz[:, 0, :], curr_inf.speed[:, 0], curr_inf
    )
    self.assertAllClose(got_l, ref_l, atol=1e-5, rtol=1e-5)


class UtilFunctionsTest(test_utils.TestCase):

  def test_add_headway_points(self):
    traj = datatypes.Trajectory(
        x=jnp.array([0.0, 1.0, 2.0]),
        y=jnp.array([0.0, 1.0, 2.0]),
        z=jnp.array([0.0, 1.0, 2.0]),
        vel_x=jnp.array([0.0, 1.0, 2.0]),
        vel_y=jnp.array([0.0, 1.0, 2.0]),
        yaw=jnp.array([1.0, 1.0, 0.0]),
        valid=jnp.array([True, True, True]),
        timestamp_micros=jnp.array([1, 1, 1]),
        length=jnp.array([1, 1, 1], dtype=jnp.float32),
        width=jnp.array([1, 1, 1], dtype=jnp.float32),
        height=jnp.array([1, 1, 1], dtype=jnp.float32),
    )
    traj = jax.tree.map(lambda x: x[jnp.newaxis], traj)

    new_traj = waypoint_following_agent._add_headway_waypoints(
        traj, distance=2.0, num_points=2
    )
    expected_traj = datatypes.Trajectory(
        x=jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        y=jnp.array([0.0, 1.0, 2.0, 2.0, 2.0]),
        z=jnp.array([0.0, 1.0, 2.0, 2.0, 2.0]),
        vel_x=jnp.array([0.0, 1.0, 2.0, 2.0, 2.0]),
        vel_y=jnp.array([0.0, 1.0, 2.0, 2.0, 2.0]),
        yaw=jnp.array([1.0, 1.0, 0.0, 0.0, 0.0]),
        valid=jnp.array([True, True, True, True, True]),
        timestamp_micros=jnp.array([1, 1, 1, 1, 1]),
        length=jnp.array([1, 1, 1, 1, 1]),
        width=jnp.array([1, 1, 1, 1, 1]),
        height=jnp.array([1, 1, 1, 1, 1]),
    )
    expected_traj = jax.tree.map(lambda x: x[jnp.newaxis], expected_traj)

    traj_7dof = new_traj.stack_fields(
        ['x', 'y', 'vel_x', 'vel_y', 'length', 'width', 'yaw']
    )
    exp_7dof = expected_traj.stack_fields(
        ['x', 'y', 'vel_x', 'vel_y', 'length', 'width', 'yaw']
    )
    self.assertAllClose(traj_7dof, exp_7dof)


if __name__ == '__main__':
  unittest.main()

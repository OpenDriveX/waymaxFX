# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Intelligent Driver Model (IDM) route-following simulation agent."""

from collections.abc import Callable

import jax
import numpy as np
from jax import numpy as jnp

from waymax import datatypes
from waymax.agents.waypoint_following_agent import (
  _DEFAULT_LEAD_DISTANCE,
  _DEFAULT_LEAD_VELOCITY,
  _DEFAULT_TIME_DELTA,
  _MINIMUM_LEAD_DISTANCE,
  WaypointFollowingPolicy,
  _add_headway_waypoints,
  _compute_arclengths,
  _find_reference_traj_from_log_traj,
)
from waymax.utils import checks as _wm_checks
from waymax.utils import geometry


class IDMRoutePolicy(WaypointFollowingPolicy):
  """A policy implementing the intelligent driver model (IDM).

  This policy uses IDM to compute the acceleration and velocities for the
  agent while it follows its own logged future.
  """

  def __init__(
      self,
      is_controlled_func: Callable[[datatypes.SimulatorState], jax.Array] | None = None,
      desired_vel: float = 30.0,
      min_spacing: float = 2.0,
      safe_time_headway: float = 2.0,
      max_accel: float = 2.0,
      max_decel: float = 4.0,
      delta: float = 4.0,
      max_lookahead: int = 10,
      lookahead_from_current_position: bool = True,
      additional_lookahead_points: int = 10,
      additional_lookahead_distance: float = 10.0,
      invalidate_on_end: bool = False,
  ):
    super().__init__(
        is_controlled_func=is_controlled_func,
        invalidate_on_end=invalidate_on_end,
    )
    self.desired_vel = desired_vel
    self.min_spacing_s0 = min_spacing
    self.safe_time_headway = safe_time_headway
    self.max_accel = max_accel
    self.max_decel = max_decel
    self.delta = delta
    self.max_lookahead = max_lookahead
    self.lookahead_from_current_position = lookahead_from_current_position
    self.additional_lookahead_distance = additional_lookahead_distance
    self.additional_headway_points = additional_lookahead_points

  def update_speed(
      self, state: datatypes.SimulatorState, dt: float = _DEFAULT_TIME_DELTA
  ) -> tuple[jax.Array, jax.Array]:
    """Returns the new speed for each agent in the current simulation step.

    Args:
      state: The simulator state of shape (...).
      dt: Delta between timesteps of the simulator state.

    Returns:
      speeds: A (..., num_objects) float array of speeds.
      valids: A (..., num_objects) bool array of valids.
    """
    # Shape: (..., num_objects, num_timesteps).
    log_waypoints = state.log_trajectory
    # Shape: (..., num_objects, 3).
    cur_position = state.current_sim_trajectory.xyz[..., 0, :]
    cur_speed = state.current_sim_trajectory.speed[..., 0]

    # Shape: (..., num_objects).
    accel = self._get_accel(
        log_waypoints, cur_position, cur_speed, state.current_sim_trajectory
    )

    valid = jnp.ones_like(cur_speed, dtype=jnp.bool_)

    speed = cur_speed + dt * accel
    # Speed non-negative.
    speed = jnp.where(speed < 0, 0, speed)
    return speed, valid

  def _get_accel(
      self,
      log_waypoints: datatypes.Trajectory,
      cur_position: jax.Array,
      cur_speed: jax.Array,
      obj_curr_traj: datatypes.Trajectory,
  ) -> jax.Array:
    """Computes vehicle accelerations according to IDM for a single vehicle.

    Note log_waypoints and obj_curr_traj contain the same set of objects, thus
    need to remove collision against oneself when computing pairwise collision.

    Args:
      log_waypoints: A trajectory of the agents' future of shape (...,
        num_objects, num_timesteps).
      cur_position: Current positions for the agents of shape (..., num_objects,
        3).
      cur_speed: Current speeds for the agents of shape (..., num_objects).
      obj_curr_traj: Trajectory containing the state for all current objects of
        shape (..., num_objects, num_timesteps=1).

    Returns:
      A vector of all vehicles' accelerations after solving for them of shape
        (..., num_objects).
    """
    num_obj = obj_curr_traj.num_objects
    prefix_shape = obj_curr_traj.shape[:-2]
    _wm_checks.assert_equal_shape_prefix(
        [log_waypoints, cur_position, cur_speed, obj_curr_traj],
        len(prefix_shape) + 1,
    )
    log_waypoints.validate()
    obj_curr_traj.validate()
    # 1. Find the closest waypoint and slice the future from that waypoint.
    if self.lookahead_from_current_position:
      traj = _find_reference_traj_from_log_traj(cur_position, obj_curr_traj, 1)
      _wm_checks.assert_shape(traj.xyz, prefix_shape + (num_obj, 1, 3))
    else:
      traj = _find_reference_traj_from_log_traj(
          cur_position, log_waypoints, self.max_lookahead
      )
      _wm_checks.assert_shape(
          traj.xyz, prefix_shape + (num_obj, self.max_lookahead, 3)
      )


    if self.additional_headway_points > 0:
      traj = _add_headway_waypoints(
          traj,
          distance=self.additional_lookahead_distance,
          num_points=self.additional_headway_points,
      )

    # 2. Computes collision indicator as (..., num_objects, num_objects,
    # max_lookahead) between traj (..., num_objects, max_lookahead) and
    # obj_curr_traj (..., num_objects, 1) using O(N*L + N) precomputed SAT.
    traj_5dof = traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
    obj_curr_5dof = obj_curr_traj.stack_fields(
        ['x', 'y', 'length', 'width', 'yaw']
    )
    # collision[..., i, j, t] represents if obj i collides with obj j at time t.
    collision_pairwise = geometry.compute_pairwise_overlaps_two_sets(
        traj_5dof, obj_curr_5dof
    )
    self_mask = jnp.expand_dims(
        jnp.eye(num_obj, dtype=jnp.bool_)[..., jnp.newaxis],
        axis=np.arange(len(prefix_shape)),
    )
    collision_valid = (
        traj.valid[..., jnp.newaxis, :]
        & obj_curr_traj.valid[..., jnp.newaxis, :, :]
        & ~self_mask
    )

    # (..., num_objects, num_objects, max_lookahead).
    collision_pairwise = jnp.where(collision_valid, collision_pairwise, False)

    # 3. Gets velocity and distance to leading obj (defined as the one with
    # collision).
    # (..., num_objects, 1) -> (..., num_objects, num_objects, max_lookahead).
    obj_speed_tiled = jnp.broadcast_to(
        jnp.expand_dims(obj_curr_traj.speed, axis=-3), collision_pairwise.shape
    )
    lead_vel = self._compute_lead_velocity(
        obj_speed_tiled,
        collision_pairwise,
        obj_curr_traj.valid[..., jnp.newaxis, :, :],
    )

    # agent_future Shape: (..., num_objects, max_lookahead, 3).
    # collision_indicator: (..., num_objects, max_lookahead).
    lead_dist = self._compute_lead_distance(
        agent_future=traj.xyz,
        collision_indicator=collision_pairwise.any(axis=-2),
        current_position=obj_curr_traj.xyz,
        agent_future_valid=traj.valid,
    )

    # 4. Compute accel according to IDM formula.
    s_star = self.min_spacing_s0 + jnp.maximum(
        0,
        cur_speed * self.safe_time_headway
        + cur_speed
        * (cur_speed - lead_vel)
        / (2 * jnp.sqrt(self.max_accel * self.max_decel)),
    )
    # Set 0 for free-road behaviour.
    s_star = jnp.where(
        (lead_dist == _DEFAULT_LEAD_DISTANCE)
        | (lead_vel == _DEFAULT_LEAD_VELOCITY),
        0,
        s_star,
    )

    lead_dist = jnp.where(lead_dist == 0, _MINIMUM_LEAD_DISTANCE, lead_dist)
    return self.max_accel * (
        1
        - (cur_speed / self.desired_vel) ** self.delta
        - (s_star / lead_dist) ** 2
    )

  def _compute_lead_velocity(
      self,
      future_speeds: jax.Array,
      collisions_per_agent: jax.Array,
      future_speeds_valid: jax.Array | None = None,
  ) -> jax.Array:
    """Computes the velocity of the object at the closest collision.

    Args:
      future_speeds: Future speeds per agent of shape (..., num_objects,
        num_timesteps).
      collisions_per_agent: Future collision indications of shape (...,
        num_objects, num_timesteps).
      future_speeds_valid: Boolean mask for future speeds of shape (...,
        num_objects, num_timesteps).

    Returns:
      An array containing the velocity of the colliding object at the
        closest collision of shape (...).
    """
    # Shape: (..., num_objects, num_timesteps).
    collision_vels_at = jnp.where(collisions_per_agent, future_speeds, jnp.inf)
    if future_speeds_valid is not None:
      collision_vels_at = jnp.where(
          future_speeds_valid, collision_vels_at, jnp.inf
      )
    # In the rare case of multiple collisions, take the closest one.
    # Shape: (..., num_timesteps).
    collision_vels_t = jnp.min(collision_vels_at, axis=-2)
    mask_t = jnp.isfinite(collision_vels_t)
    cumsum_t = jnp.cumsum(jnp.where(mask_t, collision_vels_t, 0), axis=-1)
    # Shape: (..., num_timesteps).
    collision_vels_cum = jnp.where(mask_t, cumsum_t, jnp.inf)
    # Shape: (...)
    lead_vel = jnp.min(collision_vels_cum, axis=-1)

    return jnp.where(jnp.isfinite(lead_vel), lead_vel, _DEFAULT_LEAD_VELOCITY)

  def _compute_lead_distance(
      self,
      agent_future: jax.Array,
      collision_indicator: jax.Array,
      agent_future_valid: jax.Array | None = None,
      current_position: jax.Array | None = None,
      use_arclength=False,
  ) -> jax.Array:
    """Computes the distance between the agent and the nearest collision.

    Args:
      agent_future: Agent's future positions {x, y, z} of shape (...,
        num_timesteps, 3).
      collision_indicator: Collision indications of shape (..., num_timesteps).
      agent_future_valid: Boolean mask for agent's future positions of shape
        (..., num_timesteps).
      current_position: Array of the vehicle's current positions {x, y, z} of
        shape  (..., 1, 3). If None, will use the first element of agent_future
        as the current position.
      use_arclength: Whether to use arclength for computing collisions.
        Arclength is more accurate but is not robust to futures with mixed
        valids.

    Returns:
      An array of distances to the agent's closest collision of shape (...).
    """
    if use_arclength:
      arc_lengths = _compute_arclengths(agent_future, agent_future_valid)
      cum_arc_length = jnp.cumsum(arc_lengths, axis=-1)
    else:
      if current_position is None:
        current_position = agent_future[..., 0:1, :]
      dists = jnp.linalg.norm(current_position - agent_future, axis=-1)
      cum_arc_length = dists

    # Shape: (..., num_timesteps).
    dists_to_collision = jnp.where(collision_indicator, cum_arc_length, jnp.inf)
    # Shape: (...).
    lead_dist = jnp.min(dists_to_collision, axis=-1)
    return jnp.where(jnp.isfinite(lead_dist), lead_dist, _DEFAULT_LEAD_DISTANCE)



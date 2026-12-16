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
    # Fast exact analytic O(N^2) headway SAT for lookahead_from_current_position=True:
    # all L = M + 1 headway boxes share identical (length, width, yaw) along the
    # straight ray (x_i + s_k cos(yaw_i), y_i + s_k sin(yaw_i)), so each of the
    # 4 SAT inequalities defines a 1D interval in s. Intersecting the intervals
    # yields at most 2 discrete candidate indices (k0, k1) per (i, j) pair,
    # verified by exact SAT — eliminating 4D (..., N, N, L) allocations.
    if (
        self.lookahead_from_current_position
        and self.additional_lookahead_distance >= 0.0
    ):
      x = obj_curr_traj.x[..., 0]
      y = obj_curr_traj.y[..., 0]
      hl = 0.5 * jnp.abs(obj_curr_traj.length[..., 0])
      hw = 0.5 * jnp.abs(obj_curr_traj.width[..., 0])
      yaw = obj_curr_traj.yaw[..., 0]
      speed = obj_curr_traj.speed[..., 0]
      valid = obj_curr_traj.valid[..., 0]
      c_yaw = jnp.cos(yaw)
      s_yaw = jnp.sin(yaw)

      num_pts = max(0, int(self.additional_headway_points))
      dist = float(self.additional_lookahead_distance)
      spacings = jnp.linspace(0.0, dist, num=num_pts + 1, endpoint=True)

      xa = x[..., :, jnp.newaxis]
      ya = y[..., :, jnp.newaxis]
      hla = hl[..., :, jnp.newaxis]
      hwa = hw[..., :, jnp.newaxis]
      ca = c_yaw[..., :, jnp.newaxis]
      sa = s_yaw[..., :, jnp.newaxis]
      xb = x[..., jnp.newaxis, :]
      yb = y[..., jnp.newaxis, :]
      hlb = hl[..., jnp.newaxis, :]
      hwb = hw[..., jnp.newaxis, :]
      cb = c_yaw[..., jnp.newaxis, :]
      sb = s_yaw[..., jnp.newaxis, :]

      self_mask = jnp.eye(num_obj, dtype=jnp.bool_)
      pair_valid = (
          valid[..., :, jnp.newaxis] & valid[..., jnp.newaxis, :] & ~self_mask
      )

      if num_pts > 0 and dist > 0.0:
        dx0 = xb - xa
        dy0 = yb - ya
        alpha = ca * cb + sa * sb
        beta = -ca * sb + sa * cb
        r_cc = jnp.abs(alpha)
        r_cs = jnp.abs(beta)

        ra1 = hla + hlb * r_cc + hwb * r_cs
        rb1 = hlb + hla * r_cc + hwa * r_cs
        rb2 = hwb + hla * r_cs + hwa * r_cc

        pa1_0 = dx0 * ca + dy0 * sa
        pb1_0 = dx0 * cb + dy0 * sb
        pb2_0 = -dx0 * sb + dy0 * cb

        lo = jnp.maximum(0.0, pa1_0 - ra1)

        nz_a = alpha != 0.0
        safe_a = jnp.where(nz_a, alpha, 1.0)
        u1 = (pb1_0 - rb1) / safe_a
        u2 = (pb1_0 + rb1) / safe_a
        lo = jnp.maximum(lo, jnp.where(nz_a, jnp.minimum(u1, u2), -jnp.inf))

        nz_b = beta != 0.0
        safe_b = jnp.where(nz_b, beta, 1.0)
        v1 = (pb2_0 - rb2) / safe_b
        v2 = (pb2_0 + rb2) / safe_b
        lo = jnp.maximum(lo, jnp.where(nz_b, jnp.minimum(v1, v2), -jnp.inf))

        step = dist / num_pts
        k0 = jnp.clip(jnp.floor(lo / step).astype(jnp.int32), 0, num_pts)
        k1 = jnp.clip(k0 + 1, 0, num_pts)

        def _sat_at(k_idx: jax.Array) -> jax.Array:
          sk_p = spacings[k_idx]
          xk = jnp.where(k_idx == 0, xa, ca * sk_p + xa)
          yk = jnp.where(k_idx == 0, ya, sa * sk_p + ya)
          return geometry._sat_overlap_from_precomputed(
              xk, yk, hla, hwa, ca, sa, xb, yb, hlb, hwb, cb, sb
          )

        ov0 = pair_valid & _sat_at(k0)
        ov1 = pair_valid & _sat_at(k1)
        inf_k = jnp.int32(num_pts + 1)
        k_first = jnp.where(ov0, k0, jnp.where(ov1, k1, inf_k))
      else:
        ov0 = pair_valid & geometry._sat_overlap_from_precomputed(
            xa, ya, hla, hwa, ca, sa, xb, yb, hlb, hwb, cb, sb
        )
        inf_k = jnp.int32(num_pts + 1)
        k_first = jnp.where(ov0, jnp.int32(0), inf_k)

      k_min = jnp.min(k_first, axis=-1)
      has_coll = k_min < inf_k
      is_first = (k_first == k_min[..., jnp.newaxis]) & has_coll[
          ..., jnp.newaxis
      ]
      lead_vel_raw = jnp.min(
          jnp.where(is_first, speed[..., jnp.newaxis, :], jnp.inf), axis=-1
      )
      lead_vel = jnp.where(
          jnp.isfinite(lead_vel_raw), lead_vel_raw, _DEFAULT_LEAD_VELOCITY
      )

      k_safe = jnp.minimum(k_min, jnp.int32(num_pts))
      sk = spacings[k_safe]
      fx = jnp.where(k_safe == 0, x, c_yaw * sk + x)
      fy = jnp.where(k_safe == 0, y, s_yaw * sk + y)
      dx_d = x - fx
      dy_d = y - fy
      lead_dist = jnp.where(
          has_coll, jnp.sqrt(dx_d * dx_d + dy_d * dy_d), _DEFAULT_LEAD_DISTANCE
      )
    else:
      # 1. Find the closest waypoint and slice the future from that waypoint.
      if self.lookahead_from_current_position:
        traj = _find_reference_traj_from_log_traj(
            cur_position, obj_curr_traj, 1
        )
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

      # 3. Gets velocity and distance to leading obj without materializing
      # f32[..., N, N, L] tiled speeds: gather colliding partners at the first
      # colliding timestep per agent.
      any_coll_t = jnp.any(collision_pairwise, axis=-2)
      has_coll = jnp.any(any_coll_t, axis=-1)
      k_min = jnp.argmax(any_coll_t, axis=-1).astype(jnp.int32)
      coll_at_kmin = jnp.take_along_axis(
          collision_pairwise,
          k_min[..., jnp.newaxis, jnp.newaxis],
          axis=-1,
      )[..., 0]
      cand_vel = jnp.where(
          coll_at_kmin & obj_curr_traj.valid[..., jnp.newaxis, :, 0],
          obj_curr_traj.speed[..., jnp.newaxis, :, 0],
          jnp.inf,
      )
      lead_vel_raw = jnp.min(cand_vel, axis=-1)
      lead_vel = jnp.where(
          has_coll & jnp.isfinite(lead_vel_raw),
          lead_vel_raw,
          _DEFAULT_LEAD_VELOCITY,
      )

      lead_dist = self._compute_lead_distance(
          agent_future=traj.xyz,
          collision_indicator=any_coll_t,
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



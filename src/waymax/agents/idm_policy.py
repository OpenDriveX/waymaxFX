# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Intelligent Driver Model (IDM) route-following simulation agent."""

from collections.abc import Callable

import jax
import numpy as np
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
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
    # Fast exact O(N^2)-work, O(N)-memory headway SAT for
    # lookahead_from_current_position=True: precomputes the 4 SAT half-extent
    # thresholds once per (i, j) pair and checks every discrete step k = 0..M
    # using the exact upstream FP32 center (c * s_k + x, s * s_k + y), reducing
    # directly over j via an associative (k_min_dist, k_min_vel, best_vel)
    # monoid without materializing any 4D (..., N, N, L) or (..., N, N) temps.
    if self.lookahead_from_current_position:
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
      if (
          num_obj <= 256
          and all(
              a.dtype == jnp.float32
              for a in (
                  x,
                  y,
                  obj_curr_traj.length,
                  obj_curr_traj.width,
                  yaw,
                  speed,
              )
          )
          and _ck.can_use_cuda_ffi(
              x, y, obj_curr_traj.length, obj_curr_traj.width, yaw, speed
          )
      ):
        lead_dist, lead_vel = _ck.idm_lead_cuda(
            x,
            y,
            obj_curr_traj.length[..., 0],
            obj_curr_traj.width[..., 0],
            yaw,
            speed,
            valid,
            num_pts=num_pts,
            lookahead_dist=dist,
        )
      else:
        spacings = jnp.linspace(0.0, dist, num=num_pts + 1, endpoint=True)
        inf_k = jnp.int32(num_pts + 1)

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

        r_cc = jnp.abs(ca * cb + sa * sb)
        r_cs = jnp.abs(ca * sb - sa * cb)
        ra1 = hla + hlb * r_cc + hwb * r_cs
        ra2 = hwa + hlb * r_cs + hwb * r_cc
        rb1 = hlb + hla * r_cc + hwa * r_cs
        rb2 = hwb + hla * r_cs + hwa * r_cc

        self_mask = jnp.eye(num_obj, dtype=jnp.bool_)
        pair_valid = (
            valid[..., :, jnp.newaxis]
            & valid[..., jnp.newaxis, :]
            & ~self_mask
            & (hla > 0.0)
            & (hwa > 0.0)
            & (hlb > 0.0)
            & (hwb > 0.0)
        )
        sp_b = jnp.broadcast_to(speed[..., jnp.newaxis, :], pair_valid.shape)

        if num_pts <= 32:
          k_first = jnp.full(pair_valid.shape, inf_k, dtype=jnp.int32)
          for k in range(num_pts + 1):
            if k == 0:
              xk = xa
              yk = ya
            else:
              sk_k = spacings[k]
              xk = ca * sk_k + xa
              yk = sa * sk_k + ya
            dx = xb - xk
            dy = yb - yk
            ov = (
                pair_valid
                & (jnp.abs(dx * ca + dy * sa) < ra1)
                & (jnp.abs(-dx * sa + dy * ca) < ra2)
                & (jnp.abs(dx * cb + dy * sb) < rb1)
                & (jnp.abs(-dx * sb + dy * cb) < rb2)
            )
            k_first = jnp.where((k_first == inf_k) & ov, jnp.int32(k), k_first)

          sp_fin = jnp.isfinite(speed)[..., jnp.newaxis, :]
          k_vel = jnp.where(sp_fin, k_first, inf_k)
          packed_k = (k_first << jnp.int32(8)) | k_vel
          v_cand = jnp.broadcast_to(
              jnp.where(sp_fin, speed[..., jnp.newaxis, :], jnp.inf),
              pair_valid.shape,
          )

          def _combine_lead(a, b):
            pa, v_a = a
            pb, v_b = b
            kd = jax.lax.min(pa >> jnp.int32(8), pb >> jnp.int32(8))
            kv_a = pa & jnp.int32(0xFF)
            kv_b = pb & jnp.int32(0xFF)
            kv = jax.lax.min(kv_a, kv_b)
            v = jnp.where(
                kv_a < kv_b,
                v_a,
                jnp.where(kv_b < kv_a, v_b, jax.lax.min(v_a, v_b)),
            )
            return (kd << jnp.int32(8)) | kv, v

          if _ck._has_ad_tracer((v_cand,)):
            k_min_dist = jnp.min(k_first, axis=-1)
            k_min_vel = jnp.min(k_vel, axis=-1)
            lead_vel_raw = jnp.min(
                jnp.where(
                    k_vel == k_min_vel[..., jnp.newaxis],
                    v_cand,
                    jnp.asarray(jnp.inf, dtype=v_cand.dtype),
                ),
                axis=-1,
            )
          else:
            init_packed = (inf_k << jnp.int32(8)) | inf_k
            packed_res, lead_vel_raw = jax.lax.reduce(
                (packed_k, v_cand),
                (init_packed, jnp.asarray(jnp.inf, dtype=v_cand.dtype)),
                _combine_lead,
                (x.ndim,),
            )
            k_min_dist = packed_res >> jnp.int32(8)
            k_min_vel = packed_res & jnp.int32(0xFF)
          lead_vel = jnp.where(
              (k_min_vel < inf_k) & jnp.isfinite(lead_vel_raw),
              lead_vel_raw,
              _DEFAULT_LEAD_VELOCITY,
          )
        else:
          init_k = jnp.full(x.shape, inf_k, dtype=jnp.int32)
          init_v = jnp.full(x.shape, jnp.inf, dtype=sp_b.dtype)

          def _scan_k(carry, ks):
            best_k, best_v = carry
            k_idx, sk_k = ks
            xk = jnp.where(k_idx == 0, xa, ca * sk_k + xa)
            yk = jnp.where(k_idx == 0, ya, sa * sk_k + ya)
            dx = xb - xk
            dy = yb - yk
            ov = (
                pair_valid
                & (jnp.abs(dx * ca + dy * sa) < ra1)
                & (jnp.abs(-dx * sa + dy * ca) < ra2)
                & (jnp.abs(dx * cb + dy * sb) < rb1)
                & (jnp.abs(-dx * sb + dy * cb) < rb2)
            )
            vel_k = jnp.where(ov & jnp.isfinite(sp_b), sp_b, jnp.inf)
            if _ck._has_ad_tracer((vel_k,)):
              any_k = jnp.any(ov, axis=-1)
              min_v_k = jnp.min(vel_k, axis=-1)
            else:
              any_k, min_v_k = jax.lax.reduce(
                  (ov, vel_k),
                  (jnp.bool_(False), jnp.asarray(jnp.inf, dtype=vel_k.dtype)),
                  lambda a, b: (
                      jax.lax.bitwise_or(a[0], b[0]),
                      jax.lax.min(a[1], b[1]),
                  ),
                  (x.ndim,),
              )
            best_k = jnp.where((best_k == inf_k) & any_k, k_idx, best_k)
            best_v = jnp.where(
                (~jnp.isfinite(best_v)) & jnp.isfinite(min_v_k), min_v_k, best_v
            )
            return (best_k, best_v), None

          (k_min_dist, lead_vel_raw), _ = jax.lax.scan(
              _scan_k,
              (init_k, init_v),
              (jnp.arange(num_pts + 1, dtype=jnp.int32), spacings),
          )
          lead_vel = jnp.where(
              jnp.isfinite(lead_vel_raw), lead_vel_raw, _DEFAULT_LEAD_VELOCITY
          )

        has_coll = k_min_dist < inf_k
        k_safe = jnp.minimum(k_min_dist, jnp.int32(num_pts))
        sk = spacings[k_safe]
        fx = jnp.where(k_safe == 0, x, c_yaw * sk + x)
        fy = jnp.where(k_safe == 0, y, s_yaw * sk + y)
        dx_d = x - fx
        dy_d = y - fy
        lead_dist = jnp.where(
            has_coll,
            jnp.sqrt(dx_d * dx_d + dy_d * dy_d),
            _DEFAULT_LEAD_DISTANCE,
        )
    else:
      # 1. Find the closest waypoint and slice the future from that waypoint.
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
      # timestep with a finite-speed valid collision (matching upstream
      # _compute_lead_velocity even if an earlier collision has +inf speed).
      any_coll_t = jnp.any(collision_pairwise, axis=-2)
      sp_valid_fin = obj_curr_traj.valid[..., jnp.newaxis, :, 0] & jnp.isfinite(
          obj_curr_traj.speed[..., jnp.newaxis, :, 0]
      )
      coll_fin = collision_pairwise & sp_valid_fin[..., jnp.newaxis]
      any_coll_fin_t = jnp.any(coll_fin, axis=-2)
      has_coll_fin = jnp.any(any_coll_fin_t, axis=-1)
      k_min_vel = jnp.argmax(any_coll_fin_t, axis=-1).astype(jnp.int32)
      coll_at_kmin_vel = jnp.take_along_axis(
          coll_fin,
          k_min_vel[..., jnp.newaxis, jnp.newaxis],
          axis=-1,
      )[..., 0]
      cand_vel = jnp.where(
          coll_at_kmin_vel,
          obj_curr_traj.speed[..., jnp.newaxis, :, 0],
          jnp.inf,
      )
      lead_vel_raw = jnp.min(cand_vel, axis=-1)
      lead_vel = jnp.where(
          has_coll_fin & jnp.isfinite(lead_vel_raw),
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
      dists = jnp.linalg.vector_norm(current_position - agent_future, axis=-1)
      cum_arc_length = dists

    # Shape: (..., num_timesteps).
    dists_to_collision = jnp.where(collision_indicator, cum_arc_length, jnp.inf)
    # Shape: (...).
    lead_dist = jnp.min(dists_to_collision, axis=-1)
    return jnp.where(jnp.isfinite(lead_dist), lead_dist, _DEFAULT_LEAD_DISTANCE)



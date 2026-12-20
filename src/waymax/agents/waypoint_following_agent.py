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

"""Implementations for waypoint following sim agents."""
import abc
from collections.abc import Callable

import jax
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import datatypes
from waymax.agents import sim_agent
from waymax.utils import checks as _wm_checks

# Default values to use for invalid objects.
_DEFAULT_LEAD_DISTANCE = -1.0  # Units: m
_DEFAULT_LEAD_VELOCITY = -1.0  # Units: m/s
# Minimum lead distance to prevent divide-by-zero errors.
_MINIMUM_LEAD_DISTANCE = 0.1  # Units: m
_DEFAULT_TIME_DELTA = 0.1  # Units: m/s

# Distance to the final waypoint at which to consider an object to have
# reached the end of its logged trajectory. If an agent reaches the end
# of a trajectory, it will be invalidated.
_REACHED_END_OF_TRAJECTORY_THRESHOLD = 5e-2  # Units: m
# Invalidate an object if it deviates from the reference traj by this amount.
# Generally this should be lower than the IDM agent's
# additional_lookahead_distance to avoid situations where agent will miss
# collisions because the collisions are too far ahead of the logs.
_DISTANCE_TO_REF_THRESHOLD = 5.0  # Units: m
# Max speed until which to consider an object stationary. Stationary objects
# will not be updated by the sim agent.
_STATIC_SPEED_THRESHOLD = 1.0  # Units: m/s


class WaypointFollowingPolicy(sim_agent.SimAgentActor):
  """A base class for all waypoint-following sim agents.

  The WaypointFollowingPolicy will force sim agents to travel along a
  pre-defined path (the agent's future in the log trajectory). The behavior
  of the vehicle is determined by setting its speed via the update_speed()
  method, which will update the velocity of the vehicle.
  """

  def __init__(
      self,
      is_controlled_func: Callable[[datatypes.SimulatorState], jax.Array] | None = None,
      invalidate_on_end: bool = False,
  ):
    super().__init__(is_controlled_func=is_controlled_func)
    self.invalidate_on_end = invalidate_on_end

  def update_trajectory(
      self, state: datatypes.SimulatorState
  ) -> datatypes.TrajectoryUpdate:
    """Returns a trajectory update of shape (..., num_objects, 1)."""
    # new_speed = (..., num_objects), new_valid = (..., num_objects)
    new_speed, new_valid = self.update_speed(state)
    next_traj = self._get_next_trajectory_by_projection(
        state.log_trajectory,
        state.current_sim_trajectory,
        new_speed,
        new_valid,
        dt=_DEFAULT_TIME_DELTA,
    )

    return datatypes.TrajectoryUpdate(
        x=next_traj.x,
        y=next_traj.y,
        yaw=next_traj.yaw,
        vel_x=next_traj.vel_x,
        vel_y=next_traj.vel_y,
        valid=next_traj.valid,
    )

  def _get_next_trajectory_by_projection(
      self,
      log_traj: datatypes.Trajectory,
      cur_sim_traj: datatypes.Trajectory,
      new_speed: jax.Array,
      new_speed_valid: jax.Array,
      dt: float = _DEFAULT_TIME_DELTA,
  ) -> datatypes.Trajectory:
    """Computes the next trajectory.

    Args:
      log_traj: Logged trajectory for the simulation of shape (..., num_objects,
        num_timesteps).
      cur_sim_traj: Current simulated trajectory for the simulation of shape
        (..., num_objects, num_timesteps=1).
      new_speed: Updated speed for the agents after solving for velocity of
        shape (..., num_objects).
      new_speed_valid: Updated validity for the speed updates of the agents
        after (..., num_objects).
      dt: Delta between timesteps of the simulator state.

    Returns:
      The next Trajectory projected onto log_traj of shape
        (..., num_objects, num_timesteps=1).
    """

    # Shape: (..., num_objects, 1).
    cur_speed = cur_sim_traj.speed
    valid = new_speed_valid[..., jnp.newaxis]
    # If new speed is not available, use cur_speed.
    new_speed = jnp.where(valid, new_speed[..., jnp.newaxis], cur_speed)

    # Shape: (..., num_objects, 1).
    dist_travel = (new_speed + cur_speed) / 2 * dt

    cos_yaw = jnp.cos(cur_sim_traj.yaw)
    sin_yaw = jnp.sin(cur_sim_traj.yaw)
    next_x = cur_sim_traj.x + dist_travel * cos_yaw
    next_y = cur_sim_traj.y + dist_travel * sin_yaw

    # Project onto log_traj, i.e. along the direction of closest point.
    # Shape: (..., num_objects, 1, 2)
    next_xy, next_yaw, reached_last_waypoint = _project_to_a_trajectory(
        jnp.stack([next_x, next_y], axis=-1),
        log_traj,
        extrapolate_traj=not self.invalidate_on_end,
    )

    # Freeze the speed for agents that have reached the last waypoint to
    # prevent drift.
    if self.invalidate_on_end:
      default_x_vel = jnp.zeros_like(cur_sim_traj.vel_x)
      default_y_vel = jnp.zeros_like(cur_sim_traj.vel_y)
    else:
      default_x_vel = cur_sim_traj.vel_x
      default_y_vel = cur_sim_traj.vel_y
    new_vel_x = jnp.where(
        reached_last_waypoint,
        default_x_vel,
        new_speed * cos_yaw,
    )
    new_vel_y = jnp.where(
        reached_last_waypoint,
        default_y_vel,
        new_speed * sin_yaw,
    )

    # Invalidate moving objects that have reached their final waypoint.
    # This is to avoid invalidating parked cars. Use a threshold velocity
    # since some sim agents will tell the parked cars to move forward since
    # nothing is in front (e.g. IDM).
    if self.invalidate_on_end:
      moving_after_last_waypoint = reached_last_waypoint & (
          new_speed > _STATIC_SPEED_THRESHOLD
      )
      valid = valid & ~moving_after_last_waypoint

    next_traj = cur_sim_traj.replace(
        x=next_xy[..., 0],
        y=next_xy[..., 1],
        yaw=next_yaw,
        vel_x=new_vel_x,
        vel_y=new_vel_y,
        valid=valid & cur_sim_traj.valid,
    )
    next_traj.validate()
    # Fill invalid values with -1/False
    invalid_traj = jax.tree.map(
        datatypes.make_invalid_data, next_traj
    )
    next_traj = jax.tree.map(
        lambda x, y: jnp.where(next_traj.valid, x, y), next_traj, invalid_traj
    )
    return next_traj

  @abc.abstractmethod
  def update_speed(
      self, state: datatypes.SimulatorState, dt: float = _DEFAULT_TIME_DELTA
  ) -> tuple[jax.Array, jax.Array]:
    """Updates the speed for each agent in the current simulation step.

    Args:
      state: The simulator state of shape (...).
      dt: Delta between timesteps of the simulator state.

    Returns:
      speeds: A (..., num_objects) float array of speeds.
      valids: A (..., num_objects) bool array of valids.
    """


def _find_reference_traj_from_log_traj(
    xyz: jax.Array, traj: datatypes.Trajectory, num_pts: int
) -> datatypes.Trajectory:
  """Finds sub-trajectory for given position xyz.

  Args:
    xyz: Position of the agent of shape (..., 3).
    traj: Full trajectory for a given agent (..., T).
    num_pts: The number of waypoints to retrieve for future Trajectory.

  Returns:
    Trajectory with (..., T_out=num_pts).
  """
  prefix_shape = traj.shape[:-1]
  _wm_checks.assert_shape(xyz, prefix_shape + (3,))

  def find_reference_helper(
      local_xyz: jax.Array, local_traj: datatypes.Trajectory
  ) -> datatypes.Trajectory:
    _wm_checks.assert_shape(local_xyz, (3,))
    _wm_checks.assert_equal(len(local_traj.shape), 1)
    diff = local_xyz[jnp.newaxis, :] - local_traj.xyz
    sq_dists = jnp.sum(diff * diff, axis=-1)
    sq_dists = jnp.where(local_traj.valid, sq_dists, jnp.inf)
    top_idx = jnp.argmin(sq_dists, axis=-1)
    return datatypes.dynamic_slice(local_traj, top_idx, num_pts, axis=-1)

  find_reference_fn = find_reference_helper
  for _ in range(jnp.ndim(xyz) - 1):
    find_reference_fn = jax.vmap(find_reference_fn)

  return find_reference_fn(xyz, traj)


def _project_to_a_trajectory(
    xy: jax.Array, traj: datatypes.Trajectory, extrapolate_traj: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Projects points on to a Trajectory.

  Args:
    xy: Current xy position of the agent of shape (..., 1, 2).
    traj: Full trajectory of the agent of shape (..., num_timesteps).
    extrapolate_traj: Whether to extrapolate a projection beyond the final
      waypoint in direction of the final waypoint.

  Returns:
    Updated xy with shape (..., 1, 2).
    Updated yaw with shape (..., 1).
    Boolean indicating whether the agent reached the last waypoint
      with shape (..., 1).
  """
  _wm_checks.assert_equal(xy.shape[-2:], (1, 2))
  _wm_checks.assert_equal(xy.shape[:-2], traj.shape[:-1])

  # Vectorized scalar projection avoids stacking traj.xy (..., T, 2) 3 times
  # and avoids nested vmap overhead.
  qx = xy[..., 0]  # (..., 1)
  qy = xy[..., 1]  # (..., 1)
  if (
      all(
          a.dtype == jnp.float32
          for a in (qx, qy, traj.x, traj.y, traj.yaw)
      )
      and _ck.can_use_cuda_ffi(qx, qy, traj.x, traj.y, traj.yaw)
  ):
    px, py, pyaw, preached = _ck.project_traj_cuda(
        qx[..., 0],
        qy[..., 0],
        traj.x,
        traj.y,
        traj.yaw,
        traj.valid,
        extrapolate_traj=extrapolate_traj,
    )
    return (
        jnp.stack([px[..., jnp.newaxis], py[..., jnp.newaxis]], axis=-1),
        pyaw[..., jnp.newaxis],
        preached[..., jnp.newaxis],
    )
  dx = traj.x - qx
  dy = traj.y - qy
  sq_dist = jnp.where(traj.valid, dx * dx + dy * dy, jnp.inf)
  idx = jnp.argmin(sq_dist, axis=-1, keepdims=True)
  min_dist = jnp.sqrt(jnp.take_along_axis(sq_dist, idx, axis=-1))

  src_x = jnp.take_along_axis(traj.x, idx, axis=-1)
  src_y = jnp.take_along_axis(traj.y, idx, axis=-1)
  src_yaw = jnp.take_along_axis(traj.yaw, idx, axis=-1)
  src_dx = jnp.cos(src_yaw)
  src_dy = jnp.sin(src_yaw)

  t_idx = jnp.arange(traj.shape[-1], dtype=jnp.int32)
  last_valid_idx = jnp.argmax(
      jnp.where(traj.valid, t_idx, 0), axis=-1, keepdims=True
  )
  last_x = jnp.take_along_axis(traj.x, last_valid_idx, axis=-1)
  last_y = jnp.take_along_axis(traj.y, last_valid_idx, axis=-1)
  lx = last_x - src_x
  ly = last_y - src_y
  reached_last_point = (
      jnp.sqrt(lx * lx + ly * ly) < _REACHED_END_OF_TRAJECTORY_THRESHOLD
  ) | (min_dist > _DISTANCE_TO_REF_THRESHOLD)

  if not extrapolate_traj:
    src_dx = jnp.where(reached_last_point, 0.0, src_dx)
    src_dy = jnp.where(reached_last_point, 0.0, src_dy)

  dot = src_dx * (qx - src_x) + src_dy * (qy - src_y)
  proj_x = src_dx * dot + src_x
  proj_y = src_dy * dot + src_y
  return jnp.stack([proj_x, proj_y], axis=-1), src_yaw, reached_last_point


def _compute_arclengths(
    waypoints: jax.Array, valid: jax.Array | None = None
) -> jax.Array:
  """Helper function for computing the arclengths of a series of waypoints."""
  # Shape: (..., num_timesteps, dim).
  arc_lengths = jnp.linalg.vector_norm(
      waypoints[..., :-1, :] - waypoints[..., 1:, :], axis=-1
  )
  first_values = jnp.zeros_like(waypoints[..., :1, 0])
  if valid is not None:
    _wm_checks.assert_equal_shape([waypoints[..., 0], valid])
    arc_lengths_valid = valid[..., :-1] & valid[..., 1:]
    arc_lengths = jnp.where(arc_lengths_valid, arc_lengths, jnp.inf)
    first_values = jnp.where(valid[..., :1], first_values, jnp.inf)
  # Shape: (..., num_timesteps).
  return jnp.concatenate([first_values, arc_lengths], axis=-1)


def _add_headway_waypoints(
    traj: datatypes.Trajectory, distance: float = 2.0, num_points: int = 10
) -> datatypes.Trajectory:
  """Adds additional waypoints after a trajectory for collision detection.

  This function adds `num_points` additional waypoints, spaced evenly over
  `distance`, to the end of a series of waypoints following the same heading as
  the final timestep.
  The use case is to add additional waypoints for collision detection, since
  we only check for collisions along future waypoints. This is especially
  useful for vehicles that move slowly or are parked in the logs and do not
  have many future logged waypoints.

  Args:
    traj: A trajectory of waypoints of shape (...., num_timesteps).
    distance: Distance over which to add points.
    num_points: Number of points to add.

  Returns:
    A trajectory of shape (..., num_timesteps+N) containing augmented waypoints,
      where N is num_points.
  """
  # Shape: (..., 2).
  final_xyz = traj.xy[..., -1:, :]
  final_yaw = traj.yaw[..., -1:]
  # Shape: (..., 2).
  final_dir = jnp.stack([jnp.cos(final_yaw), jnp.sin(final_yaw)], axis=-1)
  spacings = jnp.linspace(0, distance, num=num_points + 1, endpoint=True)
  spacings = jnp.reshape(
      spacings, (1,) * len(final_dir.shape[:-2]) + (num_points + 1, 1)
  )
  new_xy_points = ((final_dir * spacings) + final_xyz)[..., 1:, :]
  new_xy_points = jnp.concatenate([traj.xy, new_xy_points], axis=-2)

  def _repeat_last(item: jax.Array) -> jax.Array:
    tile_shape = ((1,) * len(item.shape[:-1])) + (num_points,)
    new_item = jnp.tile(item[..., -1:], tile_shape)
    return jnp.concatenate([item, new_item], axis=-1)

  new_traj = jax.tree.map(_repeat_last, traj)
  new_traj = new_traj.replace(
      x=new_xy_points[..., 0],
      y=new_xy_points[..., 1],
  )
  new_traj.validate()
  return new_traj


# Backward-compatible re-export after modular split.
from waymax.agents.idm_policy import IDMRoutePolicy  # noqa: F401

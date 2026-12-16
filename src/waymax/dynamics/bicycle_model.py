# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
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

"""Implementation of the bicycle (acceleration, steering) dynamics model.

Supports dual precision modes via ``waymax.mode``:
  - ``algo_exact`` (default): preserves exact upstream discrete Waymax update.
  - ``math_exact``: integrates the continuous kinematic bicycle ODE
    ``dx/dt = v(t) cos(theta(t))``, ``dy/dt = v(t) sin(theta(t))``,
    ``dv/dt = a``, ``dtheta/dt = kappa * v(t)`` over ``[0, dt]`` via its
    exact closed-form analytical integral
    ``dx = S * sinc(dtheta/2) * cos(theta0 + dtheta/2)``,
    ``dy = S * sinc(dtheta/2) * sin(theta0 + dtheta/2)`` where
    ``S = v0 * dt + 0.5 * a * dt^2`` (branchless, singularity-free at
    ``dtheta = 0``, NaN-free under autodiff, exact to float32/float64 machine
    precision including across velocity sign reversals).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs

from waymax import datatypes
from waymax import mode as _mode
from waymax.dynamics import abstract_dynamics
from waymax.utils import geometry

DynamicsModel = abstract_dynamics.DynamicsModel
_SPEED_LIMIT = 0.6  # Units: m/s


def _compute_inverse_from_window(
    yaw: jax.Array,
    vel_x: jax.Array,
    vel_y: jax.Array,
    valids: jax.Array,
    dt: float = 0.1,
    estimate_yaw_with_velocity: bool = True,
) -> datatypes.Action:
  """Inverse bicycle dynamics from a 2-step window ``(..., 2)``."""
  valid = valids[..., 0:1] & valids[..., 1:2]

  speed = jnp.sqrt(vel_x**2 + vel_y**2)
  speed0 = speed[..., 0:1]
  new_speed = speed[..., 1:2]
  accel = (new_speed - speed0) / dt

  new_yaw = geometry.wrap_yaws(yaw[..., 1:2])
  yaw0 = geometry.wrap_yaws(yaw[..., 0:1])
  if estimate_yaw_with_velocity:
    real_new_yaw = jnp.arctan2(vel_y[..., 1:2], vel_x[..., 1:2])
  else:
    real_new_yaw = new_yaw
  real_new_yaw = jnp.where(
      jnp.abs(new_speed) <= _SPEED_LIMIT, new_yaw, real_new_yaw
  )
  delta_yaw = geometry.wrap_yaws(real_new_yaw - yaw0)
  arc_len = speed0 * dt + 0.5 * accel * dt**2
  steering = delta_yaw / arc_len
  steering = jnp.where(jnp.abs(speed0) < _SPEED_LIMIT, 0.0, steering)
  steering = jnp.where(jnp.abs(new_speed) < _SPEED_LIMIT, 0.0, steering)
  raw_action_array = jnp.concatenate([accel, steering], axis=-1)
  action_array = jnp.where(valid, raw_action_array, 0.0)
  return datatypes.Action(data=action_array, valid=valid)


@jax.named_scope('bicycle_model.compute_inverse')
def compute_inverse(
    traj: datatypes.Trajectory,
    timestep: jax.typing.ArrayLike,
    dt: float = 0.1,
    estimate_yaw_with_velocity: bool = True,
) -> datatypes.Action:
  """Runs inverse dynamics model to infer actions for specified timestep."""
  yaw = jax.lax.dynamic_slice_in_dim(
      traj.yaw, start_index=timestep, slice_size=2, axis=-1
  )
  vel_x = jax.lax.dynamic_slice_in_dim(
      traj.vel_x, start_index=timestep, slice_size=2, axis=-1
  )
  vel_y = jax.lax.dynamic_slice_in_dim(
      traj.vel_y, start_index=timestep, slice_size=2, axis=-1
  )
  valids = jax.lax.dynamic_slice_in_dim(
      traj.valid, start_index=timestep, slice_size=2, axis=-1
  )
  return _compute_inverse_from_window(
      yaw, vel_x, vel_y, valids, dt=dt, estimate_yaw_with_velocity=estimate_yaw_with_velocity
  )


class InvertibleBicycleModel(DynamicsModel):
  """Dynamics model using acceleration and steering curvature for control."""

  def __init__(
      self,
      dt: float = 0.1,
      max_accel: float = 6.0,
      max_steering: float = 0.3,
      normalize_actions: bool = False,
  ):
    super().__init__()
    self._dt = dt
    self._max_accel = max_accel
    self._max_steering = max_steering
    self._normalize_actions = normalize_actions
    if not normalize_actions:
      self._min_bounds = (-max_accel, -max_steering)
      self._max_bounds = (max_accel, max_steering)
    else:
      self._min_bounds = (-1.0, -1.0)
      self._max_bounds = (1.0, 1.0)

  def action_spec(self) -> specs.BoundedArray:
    """Action spec for the acceleration steering continuous action space."""
    if not self._normalize_actions:
      return specs.BoundedArray(
          shape=(2,),
          dtype=np.float32,
          minimum=np.array([-self._max_accel, -self._max_steering]),
          maximum=np.array([self._max_accel, self._max_steering]),
      )
    else:
      return specs.BoundedArray(
          shape=(2,),
          dtype=np.float32,
          minimum=np.array([-1.0, -1.0]),
          maximum=np.array([1.0, 1.0]),
      )

  def _clip_values(self, action_array: jax.Array) -> jax.Array:
    """Clip action values to be within the allowable ranges."""
    acc = jnp.clip(
        action_array[..., 0], self._min_bounds[0], self._max_bounds[0]
    )
    steering = jnp.clip(
        action_array[..., 1], self._min_bounds[1], self._max_bounds[1]
    )
    return jnp.stack([acc, steering], axis=-1)

  @jax.named_scope('InvertibleBicycleModel.compute_update')
  def compute_update(
      self,
      action: datatypes.Action,
      trajectory: datatypes.Trajectory,
  ) -> datatypes.TrajectoryUpdate:
    """Computes the pose and velocity updates at timestep."""
    x = trajectory.x
    y = trajectory.y
    vel_x = trajectory.vel_x
    vel_y = trajectory.vel_y
    yaw = trajectory.yaw
    speed = jnp.sqrt(vel_x**2 + vel_y**2)

    action_array = self._clip_values(action.data)
    accel = action_array[..., 0:1]
    steering = action_array[..., 1:2]
    if self._normalize_actions:
      accel = accel * self._max_accel
      steering = steering * self._max_steering
    t = self._dt

    arc_len = speed * t + 0.5 * accel * (t**2)
    delta_yaw = steering * arc_len
    new_yaw = geometry.wrap_yaws(yaw + delta_yaw)
    new_vel = speed + accel * t
    cos_new = jnp.cos(new_yaw)
    sin_new = jnp.sin(new_yaw)
    new_vel_x = new_vel * cos_new
    new_vel_y = new_vel * sin_new

    if _mode.is_math_exact():
      # Exact analytical integral of the continuous kinematic bicycle ODE:
      #   dx/dt = v(t) cos(theta0 + kappa * s(t)), ds = v(t) dt
      #   => dx = S * (sin(u)/u) * cos(theta0 + u),
      #      dy = S * (sin(u)/u) * sin(theta0 + u),  u = delta_yaw / 2.
      # For |u| < 1e-2, 1 - u^2/6 + u^4/120 has error < 2e-16 (exact in f32/f64)
      # and keeps gradients finite at u = 0.
      u = 0.5 * delta_yaw
      small = jnp.abs(u) < 1e-2
      u_safe = jnp.where(small, jnp.ones_like(u), u)
      u2 = u * u
      sinc_u = jnp.where(
          small,
          1.0 - u2 * (1.0 / 6.0 - u2 * (1.0 / 120.0)),
          jnp.sin(u_safe) / u_safe,
      )
      chord = arc_len * sinc_u
      mid_yaw = yaw + u
      new_x = x + chord * jnp.cos(mid_yaw)
      new_y = y + chord * jnp.sin(mid_yaw)
    else:
      half_a_t2 = 0.5 * accel * (t**2)
      new_x = x + vel_x * t + half_a_t2 * jnp.cos(yaw)
      new_y = y + vel_y * t + half_a_t2 * jnp.sin(yaw)

    return datatypes.TrajectoryUpdate(
        x=new_x,
        y=new_y,
        yaw=new_yaw,
        vel_x=new_vel_x,
        vel_y=new_vel_y,
        valid=trajectory.valid & action.valid,
    )

  def inverse(
      self,
      trajectory: datatypes.Trajectory,
      metadata: datatypes.ObjectMetadata,
      timestep: int,
  ) -> datatypes.Action:
    """Runs inverse dynamics model to infer actions for specified timestep."""
    del metadata
    actions = compute_inverse(trajectory, timestep, self._dt)
    if self._normalize_actions:
      action_array = actions.data
      accel = action_array[..., 0] / self._max_accel
      steering = action_array[..., 1] / self._max_steering
      action_array = jnp.stack([accel, steering], axis=-1)
      action_array = self._clip_values(action_array)
    else:
      action_array = self._clip_values(actions.data)
    return datatypes.Action(data=action_array, valid=actions.valid)

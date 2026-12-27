# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""2D rigid pose representation and coordinate-frame transformation primitives."""


import math

import jax
import jax.numpy as jnp
import numpy as onp

from waymax.datatypes import dataclass as _wm_dc
from waymax.datatypes import object_state, operations, roadgraph, traffic_lights
from waymax.utils import checks as _wm_checks
from waymax.utils import geometry


@_wm_dc.pytree_dataclass
class ObjectPose2D:
  """Object 2D pose that can be used for coordinate transformation.

  The pose information is stored with two format
  (see details at https://en.wikipedia.org/wiki/Pose_(computer_vision)):
  1) the position (original_xy) and orientation (original_yaw); 2) the
  transformation matrix (matrix) with the rotation angle explicitly saved as
  delta_yaw.

  Note since this is a general data structure, the pose could be using arbitrary
  coordinate system.

  Example usage:
  Assuming the pose is using C coordinate system, applying matrix[..., i, :, :]
  over an object with center (x, y) and yaw in C coordinate system gives its
  position in i's local coordinate system. The object's yaw in i's local
  coordinate system is yaw + delta_yaw.
  This is done by translation of -original_xy followed by counter-clockwise
  rotation of original_yaw.

  Attributes:
    original_xy: (..., num_objects, 2), the coordinates of each object's center
      in original coordinate systems.
    original_yaw: (..., num_objects), object's yaw in original coordinate
      systems.
    matrix: (..., num_objects, 3, 3), transformation matrix where `matrix[...,
      i, :, :]` is the transformation from original coordinates to object `i`
      centric coordinates.
    delta_yaw: (..., num_objects), rotation angles used to transform yaw in
      original coordinate system to object-center coordinate system. Note this
      is the negative of original_yaw.
    valid: (..., num_objects), valid or not.
  """

  original_xy: jax.Array
  original_yaw: jax.Array
  matrix: jax.Array
  delta_yaw: jax.Array
  valid: jax.Array

  @property
  def shape(self) -> tuple[int, ...]:
    """The Array shape."""
    return self.delta_yaw.shape

  @property
  def num_objects(self) -> int:
    """The number of objects."""
    return self.shape[-1]

  @property
  def rotation_matrix(self) -> jax.Array:
    """2D rotation matrix."""
    return self.matrix[..., :2, :2]

  @property
  def translation_vector(self) -> jax.Array:
    """2D translation vector."""
    return self.matrix[..., :2, 2]

  def __eq__(self, other: object) -> bool:
    return operations.compare_all_leaf_nodes(self, other)

  @classmethod
  def from_center_and_yaw(
      cls, xy: jax.Array, yaw: jax.Array, valid: jax.Array | None = None
  ) -> 'ObjectPose2D':
    """Initializes pose from center location and yaw.

    Args:
      xy: (..., num_objects, 2), 2D coordinates of objects' center in arbitrary
        coordinate system.
      yaw: (..., num_objects), objects' yaw in same coordinate system as xy.
      valid: (..., num_objects), boolean mask for validity.

    Returns:
      A ObjectPose2D with shape (..., num_objects).
    """
    pose_matrix, pose_yaw = geometry.pose_from_xy_yaw(xy, yaw)
    if valid is None:
      valid = jnp.ones_like(yaw, dtype=bool)
    out = cls(
        original_xy=xy,
        original_yaw=yaw,
        matrix=pose_matrix,
        delta_yaw=pose_yaw,
        valid=valid,
    )
    out.validate()
    return out

  @classmethod
  def from_transformation(
      cls,
      matrix: jax.Array,
      delta_yaw: jax.Array,
      valid: jax.Array | None = None,
  ) -> 'ObjectPose2D':
    """Init pose from transformation matrix and delta_yaw.

    Args:
      matrix: (..., num_objects, 3, 3), 2D homogenous transformation matrix.
      delta_yaw: (..., num_objects), transformation angles used together with
        matrix for coordinate transformation (i.e. rotation applied by the
        transformation matrix).
      valid: (..., num_objects), boolean mask for validity.

    Returns:
      A ObjectPose2D with shape (..., num_objects).
    """
    xy = geometry.invert_se2(matrix)[..., :2, 2]
    if valid is None:
      valid = jnp.ones_like(delta_yaw, dtype=bool)
    out = cls(
        original_xy=xy,
        original_yaw=-delta_yaw,
        matrix=matrix,
        delta_yaw=delta_yaw,
        valid=valid,
    )
    out.validate()
    return out

  def validate(self):
    """Validates shape and type."""
    _wm_checks.assert_equal_shape_prefix(
        [
            self.original_xy,
            self.original_yaw,
            self.matrix,
            self.delta_yaw,
            self.valid,
        ],
        len(self.shape),
    )
    _wm_checks.assert_type(
        [
            self.original_xy,
            self.original_yaw,
            self.matrix,
            self.delta_yaw,
            self.valid,
        ],
        [jnp.float32, jnp.float32, jnp.float32, jnp.float32, jnp.bool_],
    )



@jax.jit
def _affine_xy(
    x: jax.Array, y: jax.Array, pose_matrix: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Direct scalar-component 2D affine transform avoiding (..., 2) stacks."""
  prefix_len = pose_matrix.ndim - 2
  m = pose_matrix.reshape(-1, 3, 3)
  n_pts = math.prod(x.shape[prefix_len:])
  xf = x.reshape(m.shape[0], n_pts)
  yf = y.reshape(m.shape[0], n_pts)
  ox = xf * m[:, jnp.newaxis, 0, 0] + yf * m[:, jnp.newaxis, 0, 1] + m[:, jnp.newaxis, 0, 2]
  oy = xf * m[:, jnp.newaxis, 1, 0] + yf * m[:, jnp.newaxis, 1, 1] + m[:, jnp.newaxis, 1, 2]
  return ox.reshape(x.shape), oy.reshape(y.shape)


@jax.jit
def _rotate_xy(
    x: jax.Array, y: jax.Array, pose_matrix: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Direct scalar-component 2D rotation avoiding (..., 2) stacks."""
  prefix_len = pose_matrix.ndim - 2
  m = pose_matrix.reshape(-1, 3, 3)
  n_pts = math.prod(x.shape[prefix_len:])
  xf = x.reshape(m.shape[0], n_pts)
  yf = y.reshape(m.shape[0], n_pts)
  ox = xf * m[:, jnp.newaxis, 0, 0] + yf * m[:, jnp.newaxis, 0, 1]
  oy = xf * m[:, jnp.newaxis, 1, 0] + yf * m[:, jnp.newaxis, 1, 1]
  return ox.reshape(x.shape), oy.reshape(y.shape)


def transform_trajectory(
    traj: object_state.Trajectory, pose2d: ObjectPose2D
) -> object_state.Trajectory:
  """Transforms a Trajectory into coordinates specified by pose2d.

  Args:
    traj: A Trajectory with shape (..., num_observations, num_objects,
      num_timesteps) in coordinate system same as the one used by
      original_xy/yaw in pose2d.
    pose2d: A ObjectPose2D with shape (..., num_observations).

  Returns:
    A transformed trajectory in local coordinates per-observation defined by the
    pose.
  """
  _wm_checks.assert_equal_shape_prefix([traj, pose2d], len(pose2d.shape))

  extra_dims = len(traj.shape) - len(pose2d.shape)
  local_x, local_y = _affine_xy(traj.x, traj.y, pose2d.matrix)
  local_vel_x, local_vel_y = _rotate_xy(traj.vel_x, traj.vel_y, pose2d.matrix)
  # Expand pose2d dimensions to be compatible with input traj and computes the
  # transformed yaw and valid field.
  expand_axis = onp.arange(extra_dims) + len(pose2d.shape)
  local_yaw = traj.yaw + jnp.expand_dims(pose2d.delta_yaw, axis=expand_axis)
  local_valid = traj.valid & jnp.expand_dims(pose2d.valid, axis=expand_axis)

  return traj.replace(
      x=local_x,
      y=local_y,
      vel_x=local_vel_x,
      vel_y=local_vel_y,
      yaw=local_yaw,
      valid=local_valid,
  )


def transform_roadgraph_points(
    roadgraph_points: roadgraph.RoadgraphPoints, pose2d: ObjectPose2D
) -> roadgraph.RoadgraphPoints:
  """Transform a RoadgraphPoints into coordinates specified by pose2d.

  Args:
    roadgraph_points: A RoadgraphPoints with shape (..., num_observations,
      num_points).
    pose2d: A ObjectPose2D with shape (..., num_observations).

  Returns:
    A transformed RoadgraphPoints in local coordinates per-observation defined
    by the pose.
  """
  _wm_checks.assert_equal(
      roadgraph_points.shape, pose2d.shape + (roadgraph_points.shape[-1],)
  )

  dst_x, dst_y = _affine_xy(
      roadgraph_points.x, roadgraph_points.y, pose2d.matrix
  )
  dst_dir_x, dst_dir_y = _rotate_xy(
      roadgraph_points.dir_x, roadgraph_points.dir_y, pose2d.matrix
  )
  valid = jnp.logical_and(roadgraph_points.valid, pose2d.valid[..., None])

  return roadgraph_points.replace(
      x=dst_x,
      y=dst_y,
      dir_x=dst_dir_x,
      dir_y=dst_dir_y,
      valid=valid,
  )


def transform_traffic_lights(
    tls: traffic_lights.TrafficLights, pose2d: ObjectPose2D
) -> traffic_lights.TrafficLights:
  """Transforms a TrafficLightStates into coordinates specified by pose2d.

  Args:
    tls: A TrafficLightStates with shape (..., num_observations,
      num_traffic_lights, num_timesteps).
    pose2d: A ObjectPose2D with shape (..., num_observations).

  Returns:
    Transformed TrafficLightStates in local coordinates per-observation defined
    by the pose.
  """
  _wm_checks.assert_scalar_non_negative(len(tls.shape) - 2)
  _wm_checks.assert_equal(tls.shape, pose2d.shape + tls.shape[-2:])

  dst_x, dst_y = _affine_xy(tls.x, tls.y, pose2d.matrix)
  valid = jnp.logical_and(tls.valid, pose2d.valid[..., None, None])

  return tls.replace(x=dst_x, y=dst_y, valid=valid)



def combine_two_object_pose_2d(
    src_pose: ObjectPose2D, dst_pose: ObjectPose2D
) -> ObjectPose2D:
  """Combines two ObjectPose2D as inverse(src_pose) plus dst_pose."""
  return ObjectPose2D.from_transformation(
      matrix=jnp.matmul(
          dst_pose.matrix,
          geometry.invert_se2(src_pose.matrix),
          precision='float32',
      ),
      delta_yaw=dst_pose.delta_yaw - src_pose.delta_yaw,
      valid=dst_pose.valid & src_pose.valid,
  )



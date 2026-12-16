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

"""Datastructure and helper functions for Waymax Observation functions."""
from typing import Any

import jax
import jax.numpy as jnp

from waymax import config
from waymax.datatypes import (
  array,
  object_state,
  operations,
  roadgraph,
  route,
  simulator_state,
  traffic_lights,
)
from waymax.datatypes import dataclass as _wm_dc
from waymax.datatypes.pose2d import (
  ObjectPose2D,
  combine_two_object_pose_2d,
  transform_roadgraph_points,
  transform_traffic_lights,
  transform_trajectory,
)
from waymax.utils import checks as _wm_checks


@_wm_dc.pytree_dataclass
class Observation:
  """Observation at a single simulation step.

  num_observations: number of objects that will have an observation/view over
  other objects/map elements.

  The observation can include a fixed number of history information. Note we
  support multi-agent observation by default: for each object (in axis
  num_observations), we compute its view of all other objects (in axis
  num_objects), roadgraph points, and traffic lights. The coordinates used for
  each object (num_observations) are centered at its location defined by pose2d.

  Attributes:
    trajectory: Time-dependent information, in object-centric coordinates
      defined by pose2d of shape (..., num_observations, num_objects,
      num_timesteps).
    is_ego: Binary mask of shape (..., num_observations, num_objects). It
      represents which object in num_objects is the observer itself.
    pose2d: Poses for all objects, used for transformation of shape (...,
      num_observations).
    metadata: Time-independent information of shape (..., num_observations,
      num_objects).
    roadgraph_static_points: Top-k (k=num_points) nearest static roadgraph
      points of shape (..., num_observations, num_points).
    traffic_lights: Current state of the traffic lights in the log of shape
      (..., num_observations, num_traffic_lights, num_timesteps).
    sdc_paths: SDC roadgraph traversal paths. Only valid for SDC agents of shape
      (..., num_observations, num_paths, num_points_per_path).
  """

  # Note num_observations represents the number of objects that we are
  # interested in (thus computing observation), while num_objects represents
  # the total number of objects in the scene. As an example:
  # trajectory[..., i, j, t] represents object i's view of object j at time t.
  trajectory: object_state.Trajectory
  is_ego: jax.Array
  pose2d: ObjectPose2D
  metadata: object_state.ObjectMetadata
  roadgraph_static_points: roadgraph.RoadgraphPoints
  traffic_lights: traffic_lights.TrafficLights
  sdc_paths: route.Paths | None

  @property
  def shape(self) -> tuple[int, ...]:
    """The longest common prefix shape of all attributes: (..., num_observations)."""
    return self.pose2d.shape

  @property
  def batch_dims(self) -> tuple[int, ...]:
    """Batch dimensions."""
    return self.shape[:-1]

  @property
  def num_objects(self) -> int:
    """The number of objects."""
    return self.shape[-1]

  @property
  def valid(self) -> jax.Array:
    """Whether the observation is valid, (..., num_observations)."""
    return self.pose2d.valid

  def for_obj(self, idx: int) -> 'Observation':
    """Observation from idx-th object's point of view over all objects.

    Args:
      idx: The index of the object.

    Returns:
      A Observation with shape (..., 1).
    """
    axis = len(self.shape) - 2
    return operations.dynamic_slice(
        inputs=self, start_index=idx, slice_size=1, axis=axis
    )

  def validate(self):
    """Validates shape and type."""
    _wm_checks.assert_equal_shape_prefix(
        [
            self.trajectory,
            self.pose2d,
            self.metadata,
            self.roadgraph_static_points,
            self.traffic_lights,
        ],
        len(self.shape),
    )
    _wm_checks.assert_equal_shape([self.metadata, self.is_ego])
    _wm_checks.assert_type(self.is_ego, jnp.bool_)
    rank = len(self.shape)
    _wm_checks.assert_rank(self.trajectory, rank + 2)
    _wm_checks.assert_rank(self.pose2d, rank)
    _wm_checks.assert_rank(self.metadata, rank + 1)
    _wm_checks.assert_rank(self.roadgraph_static_points, rank + 1)
    _wm_checks.assert_rank(self.traffic_lights, rank + 2)
    if self.sdc_paths is not None:
      _wm_checks.assert_equal_shape_prefix(
          [self.trajectory, self.sdc_paths], len(self.shape)
      )
      _wm_checks.assert_rank(self.sdc_paths, rank + 2)


def transform_observation(
    observation: Observation, pose2d: ObjectPose2D
) -> Observation:
  """Transforms a Observation into coordinates specified by pose2d.

  Args:
    observation: Has shape (..., num_observations)
    pose2d: Has shape (..., num_observations)

  Returns:
    Transformed observation in local coordinates per-observation defined by the
    pose.
  """
  # TODO(b/251216922) Potentially removes pose2d and lets user handle it.
  _wm_checks.assert_equal_shape([observation, pose2d])

  # Chain two rigid transformation using pose information.
  pose = combine_two_object_pose_2d(
      src_pose=observation.pose2d, dst_pose=pose2d
  )
  transf_traj = transform_trajectory(observation.trajectory, pose)
  transf_rg = transform_roadgraph_points(
      observation.roadgraph_static_points, pose
  )
  transf_tls = transform_traffic_lights(observation.traffic_lights, pose)

  obs = observation.replace(
      trajectory=transf_traj,
      roadgraph_static_points=transf_rg,
      traffic_lights=transf_tls,
      pose2d=pose2d,
  )
  obs.validate()
  return obs


def _transform_global_observation_direct(
    observation: Observation, pose2d: ObjectPose2D
) -> Observation:
  """Transforms an observation already in GLOBAL coordinates directly by pose2d."""
  transf_traj = transform_trajectory(observation.trajectory, pose2d)
  transf_rg = transform_roadgraph_points(
      observation.roadgraph_static_points, pose2d
  )
  transf_tls = transform_traffic_lights(observation.traffic_lights, pose2d)
  obs = observation.replace(
      trajectory=transf_traj,
      roadgraph_static_points=transf_rg,
      traffic_lights=transf_tls,
      pose2d=pose2d,
  )
  obs.validate()
  return obs


@jax.named_scope('global_observation_from_state')
def global_observation_from_state(
    state: simulator_state.SimulatorState,
    obs_num_steps: int = 1,
    num_obj: int = 1,
) -> Observation:
  """Generates observation in global coordinates.

  Args:
    state: Has shape (...,).
    obs_num_steps: Number of observation steps for trajectories and traffic
      lights state.
    num_obj: Used to tile the global observation for multiple objects.

  Returns:
    Observation with shape (..., num_obj). Note the same observation in
    global coordinates is tiled for num_obj when num_obj is larger than 1.
  """

  def slice_by_time(x: operations.PyTree) -> operations.PyTree:
    return operations.dynamic_slice(
        x, state.timestep - obs_num_steps + 1, obs_num_steps, axis=-1
    )

  # Shape: (..., num_obj, num_timesteps) -> (..., num_obj, num_timesteps=obs_T).
  global_traj = slice_by_time(state.sim_trajectory)

  # Shape: (..., num_points).
  global_rg = state.roadgraph_points

  # [..., num_tls, T] --> [..., num_tls, obs_T]
  # Shape: (..., num_traffic_lights, num_timesteps) ->
  # (..., num_traffic_lights, num_timesteps=obs_T).
  global_tls = slice_by_time(state.log_traffic_light)
  metadata = state.object_metadata

  # Global observation has zero poses.
  pose2d_shape = state.shape
  pose2d = ObjectPose2D.from_center_and_yaw(
      xy=jnp.zeros(shape=pose2d_shape + (2,)),
      yaw=jnp.zeros(shape=pose2d_shape),
      valid=jnp.ones(shape=pose2d_shape, dtype=jnp.bool_),
  )

  # Agent-agnostic observation does not have SDC paths by default.
  sdc_paths_shape = state.shape + (1, 1)
  sdc_paths = route.Paths(
      x=jnp.zeros(shape=sdc_paths_shape),
      y=jnp.zeros(shape=sdc_paths_shape),
      z=jnp.zeros(shape=sdc_paths_shape),
      ids=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.int32),
      valid=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
      arc_length=jnp.zeros(shape=sdc_paths_shape),
      on_route=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
  )

  global_obs = Observation(
      trajectory=global_traj,
      pose2d=pose2d,
      metadata=metadata,
      roadgraph_static_points=global_rg,
      traffic_lights=global_tls,
      sdc_paths=sdc_paths,
      is_ego=jnp.zeros(metadata.shape, dtype=jnp.bool_),  # Placeholder
  )

  obj_dim_idx = len(state.shape)
  global_obs_expanded = _tree_expand_and_repeat(
      global_obs, num_obj, obj_dim_idx
  )
  global_obs_expanded.validate()
  _wm_checks.assert_shape(global_obs_expanded, state.shape + (num_obj,))

  return global_obs_expanded


def _tree_expand_and_repeat(tree: Any, repeats: int, axis: int) -> array.PyTree:
  def _expand_and_repeat(x: jax.Array) -> jax.Array:
    return jnp.repeat(jnp.expand_dims(x, axis=axis), repeats, axis=axis)

  return jax.tree_util.tree_map(_expand_and_repeat, tree)


@jax.named_scope('observation_from_state')
def observation_from_state(
    state: simulator_state.SimulatorState,
    obs_num_steps: int = 1,
    roadgraph_top_k: int = 1000,
    coordinate_frame: config.CoordinateFrame = (config.CoordinateFrame.GLOBAL),
) -> Observation:
  """Constructs Observation from SimulatorState for all agents (jit-able).

  Args:
    state: A SimulatorState, with entirely variable shape (...).
    obs_num_steps: Number of steps history included in observation. Last
      timestep is state.timestep.
    roadgraph_top_k: Number of topk roadgraph observed by each object.
    coordinate_frame: Which coordinate frame the returned observation is using.

  Returns:
    Observation at current timestep from given simulator state, with shape (...,
    num_objects).
  """
  obj_xy = state.current_sim_trajectory.xy[..., 0, :]
  obj_yaw = state.current_sim_trajectory.yaw[..., 0]
  obj_valid = state.current_sim_trajectory.valid[..., 0]
  num_obj = state.sim_trajectory.num_objects

  # Filter roadgraph directly from untiled state.roadgraph_points (avoids 128x tiling).
  filtered_rg = roadgraph.filter_topk_roadgraph_points_multi_query(
      state.roadgraph_points, obj_xy, roadgraph_top_k
  )

  def slice_by_time(x: operations.PyTree) -> operations.PyTree:
    return operations.dynamic_slice(
        x, state.timestep - obs_num_steps + 1, obs_num_steps, axis=-1
    )

  obj_dim_idx = len(state.shape)
  global_traj = _tree_expand_and_repeat(
      slice_by_time(state.sim_trajectory), num_obj, obj_dim_idx
  )
  global_tls = _tree_expand_and_repeat(
      slice_by_time(state.log_traffic_light), num_obj, obj_dim_idx
  )
  metadata = _tree_expand_and_repeat(state.object_metadata, num_obj, obj_dim_idx)
  pose2d_shape = state.shape + (num_obj,)
  global_pose2d = ObjectPose2D.from_center_and_yaw(
      xy=jnp.zeros(shape=pose2d_shape + (2,)),
      yaw=jnp.zeros(shape=pose2d_shape),
      valid=jnp.ones(shape=pose2d_shape, dtype=jnp.bool_),
  )
  sdc_paths_shape = state.shape + (num_obj, 1, 1)
  sdc_paths = route.Paths(
      x=jnp.zeros(shape=sdc_paths_shape),
      y=jnp.zeros(shape=sdc_paths_shape),
      z=jnp.zeros(shape=sdc_paths_shape),
      ids=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.int32),
      valid=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
      arc_length=jnp.zeros(shape=sdc_paths_shape),
      on_route=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
  )
  # Preserve exact upstream is_ego mask in algo_exact; see bug list for upstream diag(arange)==1 bug.
  target_shape = state.shape + (num_obj, num_obj)
  is_ego = jax.lax.broadcast_in_dim(
      jnp.diag(jnp.arange(num_obj)) == 1,
      shape=target_shape,
      broadcast_dimensions=(len(target_shape) - 2, len(target_shape) - 1),
  )
  global_obs_filter = Observation(
      trajectory=global_traj,
      pose2d=global_pose2d,
      metadata=metadata,
      roadgraph_static_points=filtered_rg,
      traffic_lights=global_tls,
      sdc_paths=sdc_paths,
      is_ego=is_ego,
  )

  if coordinate_frame == config.CoordinateFrame.OBJECT:
    pose2d = ObjectPose2D.from_center_and_yaw(
        xy=obj_xy, yaw=obj_yaw, valid=obj_valid
    )
  elif coordinate_frame == config.CoordinateFrame.GLOBAL:
    return global_obs_filter
  elif coordinate_frame == config.CoordinateFrame.SDC:
    sdc_idx = jnp.argmax(
        state.object_metadata.is_sdc, axis=-1, keepdims=True
    ).astype(jnp.int32)
    sdc_xy = jnp.take_along_axis(obj_xy, sdc_idx[..., jnp.newaxis], axis=-2)
    sdc_yaw = jnp.take_along_axis(obj_yaw, sdc_idx, axis=-1)
    sdc_valid = jnp.take_along_axis(obj_valid, sdc_idx, axis=-1)
    sdc_xy_expand = jnp.repeat(sdc_xy, num_obj, axis=-2)
    sdc_yaw_expand = jnp.repeat(sdc_yaw, num_obj, axis=-1)
    sdc_valid_expand = jnp.repeat(sdc_valid, num_obj, axis=-1)
    pose2d = ObjectPose2D.from_center_and_yaw(
        xy=sdc_xy_expand, yaw=sdc_yaw_expand, valid=sdc_valid_expand
    )
  else:
    raise ValueError(f'Coordinate frame {coordinate_frame} not supported.')

  return _transform_global_observation_direct(global_obs_filter, pose2d)


@jax.named_scope('sdc_observation_from_state')
def sdc_observation_from_state(
    state: simulator_state.SimulatorState,
    obs_num_steps: int = 1,
    roadgraph_top_k: int = 1000,
    coordinate_frame: config.CoordinateFrame = (config.CoordinateFrame.SDC),
) -> Observation:
  """Constructs Observation from SimulatorState for SDC only (jit-able).

  Args:
    state: a SimulatorState, with shape (...)
    obs_num_steps: number of steps history included in observation. Last
      timestep is state.timestep.
    roadgraph_top_k: number of topk roadgraph observed by each object.
    coordinate_frame: which coordinate frame the returned observation is using.

  Returns:
    SDC Observation at current timestep from given simulator state, with shape
    (..., 1), where the last object dimension is 1 as there is only one SDC. It
    is not sequeezed to be consistent with multi-agent cases and compatible for
    other utils fnctions.
  """
  # Gather only the 1 SDC row before slicing timestep to avoid slicing all
  # objects across all 14 trajectory fields and avoid a 128-element top_k sort.
  sdc_idx = jnp.argmax(
      state.object_metadata.is_sdc, axis=-1, keepdims=True
  ).astype(jnp.int32)
  sim_t = state.sim_trajectory
  sdc_idx_t = sdc_idx[..., jnp.newaxis]
  sdc_x_t = jnp.take_along_axis(sim_t.x, sdc_idx_t, axis=-2)
  sdc_y_t = jnp.take_along_axis(sim_t.y, sdc_idx_t, axis=-2)
  sdc_yaw_t = jnp.take_along_axis(sim_t.yaw, sdc_idx_t, axis=-2)
  sdc_valid_t = jnp.take_along_axis(sim_t.valid, sdc_idx_t, axis=-2)
  cur_x, cur_y, cur_yaw, cur_valid = operations.dynamic_slice(
      (sdc_x_t, sdc_y_t, sdc_yaw_t, sdc_valid_t),
      state.timestep,
      1,
      axis=-1,
  )
  sdc_xy = jnp.stack((cur_x[..., 0], cur_y[..., 0]), axis=-1)
  sdc_yaw = cur_yaw[..., 0]
  sdc_valid = cur_valid[..., 0]

  # Filter roadgraph directly from untiled state.roadgraph_points before adding
  # the num_obj=1 axis, avoiding expanding all 30,000 points unnecessarily.
  obj_dim_idx = len(state.shape)
  filtered_rg_1 = roadgraph.filter_topk_roadgraph_points(
      state.roadgraph_points, sdc_xy[..., 0, :], roadgraph_top_k
  )
  filtered_rg = jax.tree_util.tree_map(
      lambda x: jnp.expand_dims(x, axis=obj_dim_idx), filtered_rg_1
  )

  def slice_by_time(x: operations.PyTree) -> operations.PyTree:
    return operations.dynamic_slice(
        x, state.timestep - obs_num_steps + 1, obs_num_steps, axis=-1
    )

  global_traj = jax.tree_util.tree_map(
      lambda x: jnp.expand_dims(x, axis=obj_dim_idx),
      slice_by_time(state.sim_trajectory),
  )
  global_tls = jax.tree_util.tree_map(
      lambda x: jnp.expand_dims(x, axis=obj_dim_idx),
      slice_by_time(state.log_traffic_light),
  )
  metadata = jax.tree_util.tree_map(
      lambda x: jnp.expand_dims(x, axis=obj_dim_idx),
      state.object_metadata,
  )
  is_ego = state.object_metadata.is_sdc[..., jnp.newaxis, :]

  if state.sdc_paths is not None:
    sdc_paths = jax.tree_util.tree_map(
        lambda x: jnp.expand_dims(x, axis=obj_dim_idx), state.sdc_paths
    )
  else:
    sdc_paths_shape = state.shape + (1, 1, 1)
    sdc_paths = route.Paths(
        x=jnp.zeros(shape=sdc_paths_shape),
        y=jnp.zeros(shape=sdc_paths_shape),
        z=jnp.zeros(shape=sdc_paths_shape),
        ids=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.int32),
        valid=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
        arc_length=jnp.zeros(shape=sdc_paths_shape),
        on_route=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
    )

  if coordinate_frame in (
      config.CoordinateFrame.OBJECT,
      config.CoordinateFrame.SDC,
  ):
    pose2d = ObjectPose2D.from_center_and_yaw(
        xy=sdc_xy, yaw=sdc_yaw, valid=sdc_valid
    )
    _wm_checks.assert_equal(pose2d.shape, state.shape + (1,))
    global_obs_filter = Observation(
        trajectory=global_traj,
        pose2d=pose2d,
        metadata=metadata,
        roadgraph_static_points=filtered_rg,
        traffic_lights=global_tls,
        sdc_paths=sdc_paths,
        is_ego=is_ego,
    )
    return _transform_global_observation_direct(global_obs_filter, pose2d)
  elif coordinate_frame == config.CoordinateFrame.GLOBAL:
    pose2d_shape = state.shape + (1,)
    global_pose2d = ObjectPose2D.from_center_and_yaw(
        xy=jnp.zeros(shape=pose2d_shape + (2,)),
        yaw=jnp.zeros(shape=pose2d_shape),
        valid=jnp.ones(shape=pose2d_shape, dtype=jnp.bool_),
    )
    global_obs_filter = Observation(
        trajectory=global_traj,
        pose2d=global_pose2d,
        metadata=metadata,
        roadgraph_static_points=filtered_rg,
        traffic_lights=global_tls,
        sdc_paths=sdc_paths,
        is_ego=is_ego,
    )
    global_obs_filter.validate()
    return global_obs_filter
  else:
    raise NotImplementedError(
        f'Coordinate frame {coordinate_frame} not supported.'
    )

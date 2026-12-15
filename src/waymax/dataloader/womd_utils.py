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

"""General settings and utility functions specifically for WOMD data."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from waymax.dataloader import tfrecord
from waymax.datatypes import object_state, operations, roadgraph, simulator_state, traffic_lights

# Default values for WOMD different datatypes.
DEFAULT_FLOAT = -1.0
DEFAULT_INT = -1
DEFAULT_BOOL = False

_DTYPE_TO_JNP = {
    np.dtype(np.int32): jnp.int32,
    np.dtype(np.int64): jnp.int64,
    np.dtype(np.float32): jnp.float32,
    np.dtype(np.float64): jnp.float64,
    np.dtype(np.bool_): jnp.bool_,
}

# The num_steps axis for fields of the form
# traffic_light_state/xxx/timestamp_micros.
TL_TIMESTAMP_STEP_AXIS = -1
# The num_steps axis for all non-timestamp_micros traffic light fields.
TL_STEP_AXIS = -2


def _to_jnp_dtype(dtype) -> jnp.dtype:
  np_dt = np.dtype(dtype)
  return _DTYPE_TO_JNP.get(np_dt, jnp.dtype(np_dt))


def aggregate_time_tensors(
    decoded_tensors: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
  """Combines all past/current/future fields into an 'all' field."""
  state_time_features, traffic_light_time_features = set(), set()
  for t_key in decoded_tensors:
    if t_key.startswith('state/current/'):
      state_time_features.add(t_key[len('state/current/') :])
    elif t_key.startswith('traffic_light_state/current/'):
      traffic_light_time_features.add(
          t_key[len('traffic_light_state/current/') :]
      )

  removed_keys = set()
  concatenated_tensors: dict[str, np.ndarray] = {}
  for state_feature in state_time_features:
    concatenated_tensors[f'state/all/{state_feature}'] = np.concatenate(
        [
            decoded_tensors[f'state/past/{state_feature}'],
            decoded_tensors[f'state/current/{state_feature}'],
            decoded_tensors[f'state/future/{state_feature}'],
        ],
        axis=-1,
    )
    removed_keys.add(f'state/past/{state_feature}')
    removed_keys.add(f'state/current/{state_feature}')
    removed_keys.add(f'state/future/{state_feature}')

  for traffic_light_feature in traffic_light_time_features:
    step_axis = (
        TL_TIMESTAMP_STEP_AXIS
        if traffic_light_feature == 'timestamp_micros'
        else TL_STEP_AXIS
    )
    concatenated_tensors[f'traffic_light_state/all/{traffic_light_feature}'] = (
        np.concatenate(
            [
                decoded_tensors[
                    f'traffic_light_state/past/{traffic_light_feature}'
                ],
                decoded_tensors[
                    f'traffic_light_state/current/{traffic_light_feature}'
                ],
                decoded_tensors[
                    f'traffic_light_state/future/{traffic_light_feature}'
                ],
            ],
            axis=step_axis,
        )
    )
    removed_keys.add(f'traffic_light_state/past/{traffic_light_feature}')
    removed_keys.add(f'traffic_light_state/current/{traffic_light_feature}')
    removed_keys.add(f'traffic_light_state/future/{traffic_light_feature}')

  past_length = decoded_tensors['state/past/valid'].shape[1]
  future_length = decoded_tensors['state/future/valid'].shape[1]
  concatenated_tensors['state/which_time'] = np.concatenate(
      [
          -np.ones((past_length,), dtype=np.float32),
          np.zeros((1,), dtype=np.float32),
          np.ones((future_length,), dtype=np.float32),
      ],
      axis=0,
  )
  for t_key, t_val in decoded_tensors.items():
    if t_key not in removed_keys:
      concatenated_tensors[t_key] = t_val
  return concatenated_tensors


@functools.lru_cache(maxsize=64)
def _get_features_description_cached(
    max_num_objects: int,
    max_num_rg_points: int,
    include_sdc_paths: bool,
    num_paths: int | None,
    num_points_per_path: int | None,
    num_tls: int | None,
) -> tuple[tuple[str, tfrecord.FixedLenFeature], ...]:
  """Builds and caches WOMD feature descriptions as immutable items."""
  if include_sdc_paths and (num_paths is None or num_points_per_path is None):
    raise ValueError(
        'num_paths and num_points_per_path must be defined if SDC '
        'paths are included (include_sdc_paths).'
    )

  FixedLenFeature = tfrecord.FixedLenFeature

  roadgraph_features = {
      'roadgraph_samples/dir': FixedLenFeature(
          [max_num_rg_points, 3], np.float32, default_value=None
      ),
      'roadgraph_samples/id': FixedLenFeature(
          [max_num_rg_points, 1], np.int64, default_value=None
      ),
      'roadgraph_samples/type': FixedLenFeature(
          [max_num_rg_points, 1], np.int64, default_value=None
      ),
      'roadgraph_samples/valid': FixedLenFeature(
          [max_num_rg_points, 1], np.int64, default_value=None
      ),
      'roadgraph_samples/xyz': FixedLenFeature(
          [max_num_rg_points, 3], np.float32, default_value=None
      ),
  }

  state_features = {
      'state/id': FixedLenFeature(
          [max_num_objects], np.float32, default_value=None
      ),
      'state/type': FixedLenFeature(
          [max_num_objects], np.float32, default_value=None
      ),
      'state/is_sdc': FixedLenFeature(
          [max_num_objects], np.int64, default_value=None
      ),
      'state/tracks_to_predict': FixedLenFeature(
          [max_num_objects], np.int64, default_value=None
      ),
      'state/objects_of_interest': FixedLenFeature(
          [max_num_objects], np.int64, default_value=None
      ),
  }
  num_timesteps = {'past': 10, 'current': 1, 'future': 80}
  for time_key in ['past', 'current', 'future']:
    steps_to_extract = num_timesteps[time_key]
    state_time_features = {
        f'state/{time_key}/bbox_yaw': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/height': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/length': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/timestamp_micros': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.int64, default_value=None
        ),
        f'state/{time_key}/valid': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.int64, default_value=None
        ),
        f'state/{time_key}/vel_yaw': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/speed': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/velocity_x': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/velocity_y': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/width': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/x': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/y': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
        f'state/{time_key}/z': FixedLenFeature(
            [max_num_objects, steps_to_extract], np.float32, default_value=None
        ),
    }
    state_features.update(state_time_features)

  traffic_light_features = {
      'traffic_light_state/current/state': FixedLenFeature(
          [1, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/current/valid': FixedLenFeature(
          [1, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/current/id': FixedLenFeature(
          [1, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/current/x': FixedLenFeature(
          [1, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/current/y': FixedLenFeature(
          [1, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/current/z': FixedLenFeature(
          [1, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/current/timestamp_micros': FixedLenFeature(
          [1], np.int64, default_value=None
      ),
      'traffic_light_state/past/state': FixedLenFeature(
          [10, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/past/valid': FixedLenFeature(
          [10, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/past/id': FixedLenFeature(
          [10, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/past/x': FixedLenFeature(
          [10, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/past/y': FixedLenFeature(
          [10, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/past/z': FixedLenFeature(
          [10, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/past/timestamp_micros': FixedLenFeature(
          [10], np.int64, default_value=None
      ),
      'traffic_light_state/future/state': FixedLenFeature(
          [80, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/future/valid': FixedLenFeature(
          [80, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/future/id': FixedLenFeature(
          [80, num_tls], np.int64, default_value=None
      ),
      'traffic_light_state/future/x': FixedLenFeature(
          [80, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/future/y': FixedLenFeature(
          [80, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/future/z': FixedLenFeature(
          [80, num_tls], np.float32, default_value=None
      ),
      'traffic_light_state/future/timestamp_micros': FixedLenFeature(
          [80], np.int64, default_value=None
      ),
  }
  features_description: dict[str, tfrecord.FixedLenFeature] = {}
  features_description.update(roadgraph_features)
  if include_sdc_paths:
    features_description.update({
        'path_samples/xyz': FixedLenFeature(
            [num_paths, num_points_per_path, 3], np.float32, default_value=None
        ),
        'path_samples/valid': FixedLenFeature(
            [num_paths, num_points_per_path], np.int64, default_value=None
        ),
        'path_samples/id': FixedLenFeature(
            [num_paths, num_points_per_path], np.int64, default_value=None
        ),
        'path_samples/arc_length': FixedLenFeature(
            [num_paths, num_points_per_path], np.float32, default_value=None
        ),
        'path_samples/on_route': FixedLenFeature(
            [num_paths, 1], np.int64, default_value=None
        ),
    })
  features_description.update(state_features)
  features_description.update(traffic_light_features)
  return tuple(features_description.items())


def get_features_description(
    max_num_objects: int = 128,
    max_num_rg_points: int = 30000,
    include_sdc_paths: bool = False,
    num_paths: int | None = 45,
    num_points_per_path: int | None = 800,
    num_tls: int | None = 16,
) -> dict[str, tfrecord.FixedLenFeature]:
  """Returns a dictionary of all features to be extracted."""
  return dict(
      _get_features_description_cached(
          max_num_objects=max_num_objects,
          max_num_rg_points=max_num_rg_points,
          include_sdc_paths=include_sdc_paths,
          num_paths=num_paths,
          num_points_per_path=num_points_per_path,
          num_tls=num_tls,
      )
  )


def simulator_state_to_womd_dict_numpy(
    state: simulator_state.SimulatorState,
    feature_description: dict[str, tfrecord.FixedLenFeature],
    validate: bool = False,
) -> dict[str, np.ndarray]:
  """NumPy version of the simulator state to WOMD dict converter."""
  jax_dict = simulator_state_to_womd_dict(state, feature_description, validate)
  return jax.tree.map(np.asarray, jax_dict)


def simulator_state_to_womd_dict(
    state: simulator_state.SimulatorState,
    feature_description: dict[str, tfrecord.FixedLenFeature],
    validate: bool = False,
) -> dict[str, jax.Array]:
  """Converts a simulator state into the WOMD tensor format."""
  num_history = feature_description['state/past/bbox_yaw'].shape[-1]
  num_timesteps = jnp.array(state.timestep, int) + 1
  if validate:
    checkify.check(
        num_timesteps == num_history + 1,
        (
            f'Number of observations passed {num_timesteps} does not match '
            f'the expected value {num_history + 1}.'
        ),
    )

  current_state = state.current_sim_trajectory
  state_past = operations.dynamic_slice(
      state.sim_trajectory,
      start_index=jnp.array(state.timestep, int) - num_history,
      slice_size=num_history,
      axis=-1,
  )

  current_tl = operations.dynamic_slice(
      state.log_traffic_light, jnp.array(state.timestep, int), 1, axis=-1
  )
  tl_past = operations.dynamic_slice(
      state.log_traffic_light,
      start_index=jnp.array(state.timestep, int) - num_history,
      slice_size=num_history,
      axis=-1,
  )

  values = {}
  values.update(_roadgraph_to_dict(state.roadgraph_points, 'roadgraph_samples'))
  values.update(_trajectory_to_dict(current_state, 'current'))
  values.update(_trajectory_to_dict(state_past, 'past'))
  values.update(
      _traffic_light_to_dict(
          current_tl, 'current', current_state.timestamp_micros[..., 0, :]
      )
  )
  values.update(
      _traffic_light_to_dict(
          tl_past, 'past', state_past.timestamp_micros[..., 0, :]
      )
  )
  values.update(_object_metadata_to_dict(state.object_metadata))
  values.update(_get_invalid_future_trajectory(feature_description))
  values.update(_get_invalid_future_traffic_light(feature_description))

  requested_values = {}
  for name, spec in feature_description.items():
    requested_values[name] = jnp.reshape(values[name], spec.shape).astype(
        _to_jnp_dtype(spec.dtype)
    )
  return requested_values


def _roadgraph_to_dict(
    rg: roadgraph.RoadgraphPoints, prefix: str = 'roadgraph_samples'
) -> dict[str, jax.Array]:
  return {
      f'{prefix}/dir': rg.dir_xyz,
      f'{prefix}/id': rg.ids,
      f'{prefix}/type': rg.types,
      f'{prefix}/valid': rg.valid,
      f'{prefix}/xyz': rg.xyz,
  }


def _trajectory_to_dict(
    trajectory: object_state.Trajectory, time_prefix: str
) -> dict[str, jax.Array]:
  return {
      f'state/{time_prefix}/bbox_yaw': trajectory.yaw,
      f'state/{time_prefix}/height': trajectory.height,
      f'state/{time_prefix}/length': trajectory.length,
      f'state/{time_prefix}/speed': trajectory.speed,
      f'state/{time_prefix}/timestamp_micros': trajectory.timestamp_micros,
      f'state/{time_prefix}/valid': trajectory.valid,
      f'state/{time_prefix}/vel_yaw': trajectory.vel_yaw,
      f'state/{time_prefix}/velocity_x': trajectory.vel_x,
      f'state/{time_prefix}/velocity_y': trajectory.vel_y,
      f'state/{time_prefix}/width': trajectory.width,
      f'state/{time_prefix}/x': trajectory.x,
      f'state/{time_prefix}/y': trajectory.y,
      f'state/{time_prefix}/z': trajectory.z,
  }


def _traffic_light_to_dict(
    tls: traffic_lights.TrafficLights,
    time_prefix: str,
    timestamp_micros: jax.Array,
) -> dict[str, jax.Array]:
  return {
      f'traffic_light_state/{time_prefix}/state': jnp.swapaxes(
          tls.state, -2, -1
      ),
      f'traffic_light_state/{time_prefix}/valid': jnp.swapaxes(
          tls.valid, -2, -1
      ),
      f'traffic_light_state/{time_prefix}/x': jnp.swapaxes(tls.x, -2, -1),
      f'traffic_light_state/{time_prefix}/y': jnp.swapaxes(tls.y, -2, -1),
      f'traffic_light_state/{time_prefix}/z': jnp.swapaxes(tls.z, -2, -1),
      f'traffic_light_state/{time_prefix}/id': jnp.swapaxes(
          tls.lane_ids, -2, -1
      ),
      f'traffic_light_state/{time_prefix}/timestamp_micros': timestamp_micros,
  }


def _object_metadata_to_dict(
    metadata: object_state.ObjectMetadata,
) -> dict[str, jax.Array]:
  metadata_dict = {
      'state/type': metadata.object_types,
      'state/id': metadata.ids,
      'state/objects_of_interest': metadata.objects_of_interest,
      'state/is_sdc': metadata.is_sdc,
      'state/tracks_to_predict': metadata.is_modeled,
  }

  def _set_invalid(x: jax.Array) -> jax.Array:
    x = x.astype(jnp.int32)
    return jnp.where(metadata.is_valid, x, jnp.ones_like(x) * DEFAULT_INT)

  return jax.tree.map(_set_invalid, metadata_dict)


def _get_invalid_future_trajectory(
    feature_description: dict[str, tfrecord.FixedLenFeature],
) -> dict[str, jax.Array]:
  traj = object_state.Trajectory.zeros(
      feature_description['state/future/valid'].shape
  )
  traj = object_state.fill_invalid_trajectory(traj)
  traj_dict = _trajectory_to_dict(traj, 'future')
  traj_dict['state/future/speed'] = traj.speed
  traj_dict['state/future/vel_yaw'] = traj.vel_yaw
  traj_dict['state/future/valid'] = (
      jnp.ones(traj.valid.shape, jnp.int32) * DEFAULT_INT
  )
  return traj_dict


def _get_invalid_future_traffic_light(
    feature_description: dict[str, tfrecord.FixedLenFeature],
) -> dict[str, jax.Array]:
  def _ones_like(field_name: str) -> jax.Array:
    spec = feature_description[field_name]
    tensor = jnp.ones(spec.shape, _to_jnp_dtype(spec.dtype))
    if jnp.issubdtype(tensor.dtype, jnp.integer):
      return tensor * DEFAULT_INT
    elif jnp.issubdtype(tensor.dtype, jnp.floating):
      return tensor * DEFAULT_FLOAT
    else:
      raise ValueError(f'{tensor.dtype} not supported for {field_name}.')

  invalid_future_traffic_light = {}
  for name in feature_description:
    if 'traffic_light_state/future' not in name:
      continue
    invalid_future_traffic_light[name] = _ones_like(name)
  return invalid_future_traffic_light

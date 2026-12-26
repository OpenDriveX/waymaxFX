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

"""Factory functions for converting tensors to Waymax internal data structures."""

from __future__ import annotations

import functools
from typing import Any

import jax
import numpy as np
from jax import numpy as jnp

from waymax.datatypes import (
  object_state,
  operations,
  roadgraph,
  route,
  simulator_state,
  traffic_lights,
)


def object_metadata_from_womd_dict(
    example: dict[str, jax.Array]
) -> object_state.ObjectMetadata:
  """Constructs object metadata from an Open Motion TFExample dictionary.

  Args:
    example: Mapping from feature name to array for data read from WOMD
      `tf.Example`'s in the format of specified in the WOMD website
      (https://waymo.com/open/data/motion/tfexample).

  Returns:
    Metadata for the objects in the scene read from the WOMD data example of
      shape (..., num_objects).
  """
  is_valid = jnp.asarray(example['state/tracks_to_predict'] != -1)
  is_modeled = jnp.asarray(example['state/tracks_to_predict'] == 1)
  is_sdc = jnp.asarray(example['state/is_sdc'] == 1)
  objects_of_interest = jnp.asarray(example['state/objects_of_interest'] == 1)
  ids = jnp.asarray(example['state/id'], dtype=jnp.int32)
  object_types = jnp.asarray(example['state/type'], dtype=jnp.int32)
  is_controlled = jnp.zeros_like(is_sdc, dtype=jnp.bool_)

  out = object_state.ObjectMetadata(
      ids=ids,
      object_types=object_types,
      is_valid=is_valid,
      is_modeled=is_modeled,
      is_sdc=is_sdc,
      objects_of_interest=objects_of_interest,
      is_controlled=is_controlled,
  )
  out.validate()
  return out


def roadgraph_from_womd_dict(
    example: dict[str, jax.Array], prefix_key: str = 'roadgraph_samples'
) -> roadgraph.RoadgraphPoints:
  """Constructs a point map from an Open Motion TFExample dictionary.

  Args:
    example: Dictionary which contains data from the WOMD tf.Examples with
      optional extra batch dimensions. These are defined at
      https://waymo.com/open/data/motion/tfexample.
    prefix_key: Prefix key for the roadgraph type in the example.

  Returns:
    RoadgraphPoints from the `example` scenario with shape (..., num_points).
  """
  if not prefix_key.endswith('/'):
    prefix_key += '/'
  xyz = jnp.asarray(example[prefix_key + 'xyz'], dtype=jnp.float32)
  dir_xyz = jnp.asarray(example[prefix_key + 'dir'], dtype=jnp.float32)
  # Note all singleton axis is removed.
  types = jnp.asarray(example[prefix_key + 'type'][..., 0], dtype=jnp.int32)
  ids = jnp.asarray(example[prefix_key + 'id'][..., 0], dtype=jnp.int32)
  valids = jnp.asarray(example[prefix_key + 'valid'][..., 0], dtype=jnp.bool_)
  out = roadgraph.RoadgraphPoints(
      x=xyz[..., 0],
      y=xyz[..., 1],
      z=xyz[..., 2],
      dir_x=dir_xyz[..., 0],
      dir_y=dir_xyz[..., 1],
      dir_z=dir_xyz[..., 2],
      types=types,
      ids=ids,
      valid=valids,
  )
  out.validate()
  return out


def paths_from_womd_dict(
    example: dict[str, jax.Array], prefix_key: str = 'path_samples'
) -> route.Paths:
  """Constructs paths from an Open Motion TFExample dictionary.

  Args:
    example: Mapping from feature name to array for data read from WOMD, with
      extra key/values pairs for route related data.
    prefix_key: Keys for indexing route data.

  Returns:
    Paths with shape (..., num_paths, num_points_per_path).
  """
  if not prefix_key.endswith('/'):
    prefix_key += '/'
  xyz = jnp.asarray(example[f'{prefix_key}xyz'], dtype=jnp.float32)
  ids = jnp.asarray(example[f'{prefix_key}id'], dtype=jnp.int32)
  valids = jnp.asarray(example[f'{prefix_key}valid'], dtype=jnp.bool_)
  arc_length = jnp.asarray(
      example[f'{prefix_key}arc_length'], dtype=jnp.float32
  )
  on_route = jnp.asarray(example[f'{prefix_key}on_route'], dtype=jnp.bool_)
  out = route.Paths(
      x=xyz[..., 0],
      y=xyz[..., 1],
      z=xyz[..., 2],
      ids=ids,
      valid=valids,
      arc_length=arc_length,
      on_route=on_route,
  )
  out.validate()
  return out


def simulator_state_from_womd_dict(
    example: dict[str, jax.Array],
    include_sdc_paths: bool = False,
    time_key: str = 'all',
) -> simulator_state.SimulatorState:
  """Constructs a simulator state from an aggregated WOMD data dict.

  Args:
    example: Mapping from feature name to array for data read from WOMD
      `tf.Example`'s in the format of specified in the WOMD website
      (https://waymo.com/open/data/motion/tfexample). The data, however, can be
      augmented with different time keys. We do this in our data loader, by
      aggregating all timesteps into an `all` key prefix.
    include_sdc_paths: Whether to include sdc based route paths when
      constructing the simulator state. This is useful for representing the
      route of the agent. A similar parameter must be used in the data loader to
      get consistent behavior.
    time_key: Time step information to gather from `example` (`past`, `current`,
      `future`, `all`).

  Returns:
    A simulator state constructed at the initial timestep to spec given the
      parameters.

  Raises:
    ValueError: If a `time_key` parameter is passed in that is not one of
      (`past`, `current`, `future`, `all`).
  """
  if time_key not in ['past', 'current', 'future', 'all']:
    raise ValueError(f'time_key {time_key} is not supported.')
  roadgraph_points = roadgraph_from_womd_dict(
      example, prefix_key='roadgraph_samples'
  )

  if include_sdc_paths:
    # (..., num_paths, num_pts_per_path)
    sdc_paths = paths_from_womd_dict(example, prefix_key='path_samples')
  else:
    sdc_paths = None

  traffic_light = traffic_lights_from_womd_dict(example, time_key=time_key)
  object_metadata = object_metadata_from_womd_dict(example)

  log_trajectory = trajectory_from_womd_dict(example, time_key=time_key)
  # Init with zeros and false.
  sim_trajectory = jax.tree.map(
      lambda x: jnp.zeros(x.shape, x.dtype), log_trajectory
  )

  # Updates timestep 0 from log_trajectory to sim_trajectory for all objects
  # and all fields.
  sim_trajectory = operations.update_by_slice_in_dim(
      sim_trajectory,
      log_trajectory,
      inputs_start_idx=0,
      slice_size=1,
      axis=-1,
  )

  batch_dims = sim_trajectory.shape[:-2]
  out = simulator_state.SimulatorState(
      timestep=jnp.zeros(batch_dims, dtype=jnp.int32),
      roadgraph_points=roadgraph_points,
      sim_trajectory=sim_trajectory,
      log_trajectory=log_trajectory,
      log_traffic_light=traffic_light,
      object_metadata=object_metadata,
      sdc_paths=sdc_paths,
  )
  out.validate()
  return out


def trajectory_from_womd_dict(
    example: dict[str, jax.Array], time_key: str = 'all'
) -> object_state.Trajectory:
  """Constructs a trajectory from an Open Motion TFExample dictionary.

  Args:
    example: Mapping from feature name to array for data read from WOMD
      `tf.Example`'s in the format of specified in the WOMD website
      (https://waymo.com/open/data/motion/tfexample).
    time_key: Key which represents what time dimension to access from the state
      fields in the example: (i.e. past, current, future, all).

  Returns:
    Trajectory of all objects from the `example` scenario with shape (...,
    num_objects, num_timesteps).
  """
  prefix = f'state/{time_key}'

  valid = jnp.asarray(example[f'{prefix}/valid'], jnp.bool_)
  length = jnp.asarray(example[f'{prefix}/length'], jnp.float32)
  length = operations.masked_mean(length, valid=valid, axis=-1)
  width = jnp.asarray(example[f'{prefix}/width'], jnp.float32)
  width = operations.masked_mean(width, valid=valid, axis=-1)
  height = jnp.asarray(example[f'{prefix}/height'], jnp.float32)
  height = operations.masked_mean(height, valid=valid, axis=-1)

  traj_obj = object_state.Trajectory(
      x=jnp.asarray(example[f'{prefix}/x'], jnp.float32),
      y=jnp.asarray(example[f'{prefix}/y'], jnp.float32),
      z=jnp.asarray(example[f'{prefix}/z'], jnp.float32),
      vel_x=jnp.asarray(example[f'{prefix}/velocity_x'], jnp.float32),
      vel_y=jnp.asarray(example[f'{prefix}/velocity_y'], jnp.float32),
      yaw=jnp.asarray(example[f'{prefix}/bbox_yaw'], jnp.float32),
      valid=valid,
      length=length,
      width=width,
      height=height,
      timestamp_micros=jnp.asarray(
          example[f'{prefix}/timestamp_micros'], jnp.int32
      ),
  )
  traj_obj.validate()
  return traj_obj


def traffic_lights_from_womd_dict(
    example: dict[str, jax.Array], time_key: str = 'all'
) -> traffic_lights.TrafficLights:
  """Constructs a traffic light state from WOMD TFExample dictionary.

  Args:
    example: Mapping from feature name to array for data read from WOMD
      `tf.Example`'s in the format of specified in the WOMD website
      (https://waymo.com/open/data/motion/tfexample). The data, however, can be
      augmented with different time keys. We do this in our data loader, by
      aggregating all timesteps into an `all` key.
    time_key: Time step information to gather from traffic light (`past`,
      `current`, `future`, `all`).

  Returns:
    Traffic lights from the `example` scenario with shape (...,
    num_traffic_lights, num_timesteps).

  Raises:
    ValueError: If `time_key` is not part of the accepted values.
  """
  if time_key not in ['past', 'current', 'future', 'all']:
    raise ValueError(f'time_key {time_key} is not supported.')

  prefix_time_key = f'traffic_light_state/{time_key}'

  x = jnp.asarray(example[f'{prefix_time_key}/x'], dtype=jnp.float32)
  y = jnp.asarray(example[f'{prefix_time_key}/y'], dtype=jnp.float32)
  z = jnp.asarray(example[f'{prefix_time_key}/z'], dtype=jnp.float32)

  state = jnp.asarray(example[f'{prefix_time_key}/state'], dtype=jnp.int32)
  lane_ids = jnp.asarray(example[f'{prefix_time_key}/id'], dtype=jnp.int32)
  valid = jnp.asarray(example[f'{prefix_time_key}/valid'], dtype=jnp.bool_)

  origin = traffic_lights.TrafficLights(
      x=x, y=y, z=z, state=state, lane_ids=lane_ids, valid=valid
  )

  # New Shape: (..., num_traffic_lights, num_timesteps).
  out = jax.tree.map(lambda x: jnp.swapaxes(x, -1, -2), origin)
  out.validate()
  return out


def _compute_soa_derived(
    raw_l: jax.Array,
    raw_w: jax.Array,
    raw_h: jax.Array,
    raw_ids: jax.Array,
    raw_types: jax.Array,
    ttp: jax.Array,
    is_sdc_i: jax.Array,
    ooi_i: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_valid: jax.Array,
    log_ts: jax.Array,
):
  """Tiny JIT kernel computing only derived SimulatorState fields."""
  length = operations.masked_mean(raw_l, valid=log_valid, axis=-1)
  width = operations.masked_mean(raw_w, valid=log_valid, axis=-1)
  height = operations.masked_mean(raw_h, valid=log_valid, axis=-1)

  ids = raw_ids.astype(jnp.int32)
  object_types = raw_types.astype(jnp.int32)
  is_valid = ttp != -1
  is_modeled = ttp == 1
  is_sdc = is_sdc_i == 1
  objects_of_interest = ooi_i == 1
  is_controlled = jnp.zeros_like(is_sdc, dtype=jnp.bool_)

  def _init_sim(arr: jax.Array) -> jax.Array:
    z = jnp.zeros(arr.shape, dtype=arr.dtype)
    return jax.lax.dynamic_update_slice_in_dim(z, arr[..., :1], 0, axis=-1)

  sim_x = _init_sim(log_x)
  sim_y = _init_sim(log_y)
  sim_z = _init_sim(log_z)
  sim_vx = _init_sim(log_vx)
  sim_vy = _init_sim(log_vy)
  sim_yaw = _init_sim(log_yaw)
  sim_valid = _init_sim(log_valid)
  sim_l = _init_sim(length)
  sim_w = _init_sim(width)
  sim_h = _init_sim(height)
  sim_ts = _init_sim(log_ts)
  timestep = jnp.zeros(log_x.shape[:-2], dtype=jnp.int32)
  return (
      length,
      width,
      height,
      ids,
      object_types,
      is_valid,
      is_modeled,
      is_sdc,
      objects_of_interest,
      is_controlled,
      sim_x,
      sim_y,
      sim_z,
      sim_vx,
      sim_vy,
      sim_yaw,
      sim_valid,
      sim_l,
      sim_w,
      sim_h,
      sim_ts,
      timestep,
  )


_COMPUTE_SOA_DERIVED_JIT = jax.jit(_compute_soa_derived)


@functools.lru_cache(maxsize=16)
def _cached_sharded_soa_derived(devices: tuple[jax.Device, ...]):
  mesh = jax.make_mesh(
      (len(devices),),
      ('batch',),
      axis_types=(jax.sharding.AxisType.Auto,),
      devices=devices,
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec('batch')
  )
  fn = jax.jit(
      _compute_soa_derived,
      in_shardings=sharding,
      out_shardings=sharding,
  )
  return fn, sharding


_SOA_CORE_KEYS = (
    # RoadgraphPoints (9)
    'roadgraph_samples/x',
    'roadgraph_samples/y',
    'roadgraph_samples/z',
    'roadgraph_samples/dir_x',
    'roadgraph_samples/dir_y',
    'roadgraph_samples/dir_z',
    'roadgraph_samples/type',
    'roadgraph_samples/id',
    'roadgraph_samples/valid',
    # TrafficLights already transposed to (..., num_tls, T) by C99 (6)
    'traffic_light_state/all/x',
    'traffic_light_state/all/y',
    'traffic_light_state/all/z',
    'traffic_light_state/all/state',
    'traffic_light_state/all/id',
    'traffic_light_state/all/valid',
    # ObjectMetadata passthrough (2)
    'state/id',
    'state/type',
    # Log trajectory passthrough (8)
    'state/all/x',
    'state/all/y',
    'state/all/z',
    'state/all/velocity_x',
    'state/all/velocity_y',
    'state/all/bbox_yaw',
    'state/all/valid',
    'state/all/timestamp_micros',
    # Small compute inputs for derived JIT (6)
    'state/all/length',
    'state/all/width',
    'state/all/height',
    'state/tracks_to_predict',
    'state/is_sdc',
    'state/objects_of_interest',
)
_SOA_PATH_KEYS = (
    'path_samples/x',
    'path_samples/y',
    'path_samples/z',
    'path_samples/id',
    'path_samples/valid',
    'path_samples/arc_length',
    'path_samples/on_route',
)
_RG_SQUEEZE_KEYS = frozenset({
    'roadgraph_samples/type',
    'roadgraph_samples/id',
    'roadgraph_samples/valid',
})


@functools.lru_cache(maxsize=32)
def _cached_slab_order(
    slab_names: tuple[str, ...],
    slab_slices: tuple[tuple[int, int, int, tuple[int, ...]], ...],
    include_sdc_paths: bool,
) -> tuple[tuple[int, int, int, tuple[int, ...]], ...] | None:
  by_name = dict(zip(slab_names, slab_slices, strict=True))
  keys = _SOA_CORE_KEYS + (_SOA_PATH_KEYS if include_sdc_paths else ())
  ordered: list[tuple[int, int, int, tuple[int, ...]]] = []
  for k in keys:
    entry = by_name.get(k)
    if entry is None:
      return None
    si, st, en, shape = entry
    if k in _RG_SQUEEZE_KEYS and shape and shape[-1] == 1:
      shape = shape[:-1]
    ordered.append((si, st, en, shape))
  return tuple(ordered)


@functools.lru_cache(maxsize=32)
def _cached_unpack_and_derive_soa(
    ordered_slices: tuple[tuple[int, int, int, tuple[int, ...]], ...],
    include_sdc_paths: bool,
):
  def _unpack_and_derive(
      slab_f32: jax.Array, slab_i32: jax.Array, slab_bool: jax.Array
  ):
    slabs = (slab_f32, slab_i32, slab_bool)
    u = [slabs[si][st:en].reshape(sh) for si, st, en, sh in ordered_slices]
    derived = _compute_soa_derived(
        u[25],
        u[26],
        u[27],
        u[15],
        u[16],
        u[28],
        u[29],
        u[30],
        u[17],
        u[18],
        u[19],
        u[20],
        u[21],
        u[22],
        u[23],
        u[24],
    )
    if include_sdc_paths:
      return (*u[:15], *u[17:25], *u[31:38], *derived)
    return (*u[:15], *u[17:25], *derived)

  return jax.jit(_unpack_and_derive)


def _assemble_sim_state_from_soa(
    example: dict[str, np.ndarray],
    *,
    include_sdc_paths: bool,
    distributed_devices: tuple[jax.Device, ...] | None = None,
) -> tuple[simulator_state.SimulatorState, Any]:
  """Direct SoA SimulatorState assembly avoiding redundant XLA passthrough copies."""
  slabs = getattr(example, '_slabs', None)
  slab_slices = getattr(example, '_slab_slices', None)
  slab_names = getattr(example, '_slab_names', None)

  # Single-device discrete accelerator (GPU/TPU) fast path: transfer 3
  # contiguous typed slabs (f32, i32, bool) instead of 38 individual arrays,
  # then slice and compute derived SimulatorState fields inside one cached JIT
  # kernel. Guarded to ('gpu', 'tpu') so unified-memory/zero-copy backends never
  # alias recycled host slabs.
  active_devices = jax.devices()
  if (
      distributed_devices is None
      and slabs is not None
      and slab_slices is not None
      and slab_names is not None
      and bool(active_devices)
      and active_devices[0].platform in ('gpu', 'tpu')
  ):
    ordered = _cached_slab_order(slab_names, slab_slices, include_sdc_paths)
    if ordered is not None:
      dev_slabs = jax.device_put(slabs)
      leaves = _cached_unpack_and_derive_soa(ordered, include_sdc_paths)(
          *dev_slabs
      )
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_t, rg_i, rg_v = leaves[0:9]
      tl_x, tl_y, tl_z, tl_s, tl_i, tl_v = leaves[9:15]
      log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_valid, log_ts = (
          leaves[15:23]
      )
      if include_sdc_paths:
        px, py, pz, pid, pv, parc, pon = leaves[23:30]
        sdc_paths = route.Paths(
            x=px,
            y=py,
            z=pz,
            ids=pid,
            valid=pv,
            arc_length=parc,
            on_route=pon,
        )
        d_off = 30
      else:
        sdc_paths = None
        d_off = 23
      (
          length,
          width,
          height,
          meta_ids,
          meta_types,
          is_valid,
          is_modeled,
          is_sdc,
          objects_of_interest,
          is_controlled,
          sim_x,
          sim_y,
          sim_z,
          sim_vx,
          sim_vy,
          sim_yaw,
          sim_valid,
          sim_l,
          sim_w,
          sim_h,
          sim_ts,
          timestep,
      ) = leaves[d_off:]
      out = simulator_state.SimulatorState(
          timestep=timestep,
          roadgraph_points=roadgraph.RoadgraphPoints(
              x=rg_x,
              y=rg_y,
              z=rg_z,
              dir_x=rg_dx,
              dir_y=rg_dy,
              dir_z=rg_dz,
              types=rg_t,
              ids=rg_i,
              valid=rg_v,
          ),
          sim_trajectory=object_state.Trajectory(
              x=sim_x,
              y=sim_y,
              z=sim_z,
              vel_x=sim_vx,
              vel_y=sim_vy,
              yaw=sim_yaw,
              valid=sim_valid,
              length=sim_l,
              width=sim_w,
              height=sim_h,
              timestamp_micros=sim_ts,
          ),
          log_trajectory=object_state.Trajectory(
              x=log_x,
              y=log_y,
              z=log_z,
              vel_x=log_vx,
              vel_y=log_vy,
              yaw=log_yaw,
              valid=log_valid,
              length=length,
              width=width,
              height=height,
              timestamp_micros=log_ts,
          ),
          log_traffic_light=traffic_lights.TrafficLights(
              x=tl_x, y=tl_y, z=tl_z, state=tl_s, lane_ids=tl_i, valid=tl_v
          ),
          object_metadata=object_state.ObjectMetadata(
              ids=meta_ids,
              object_types=meta_types,
              is_valid=is_valid,
              is_modeled=is_modeled,
              is_sdc=is_sdc,
              objects_of_interest=objects_of_interest,
              is_controlled=is_controlled,
          ),
          sdc_paths=sdc_paths,
      )
      out.validate()
      # dev_slabs covers 100% of host H2D transfers so buffer recycling waits
      # only on H2D completion, decoupled from GPU compute kernels.
      return out, dev_slabs

  # Zero-copy views stripping trailing size-1 dims on roadgraph type/id/valid.
  rg_type = example['roadgraph_samples/type']
  rg_id = example['roadgraph_samples/id']
  rg_valid = example['roadgraph_samples/valid']
  if rg_type.shape[-1] == 1:
    rg_type = rg_type.reshape(rg_type.shape[:-1])
    rg_id = rg_id.reshape(rg_id.shape[:-1])
    rg_valid = rg_valid.reshape(rg_valid.shape[:-1])

  host_core = (
      # RoadgraphPoints (9)
      example['roadgraph_samples/x'],
      example['roadgraph_samples/y'],
      example['roadgraph_samples/z'],
      example['roadgraph_samples/dir_x'],
      example['roadgraph_samples/dir_y'],
      example['roadgraph_samples/dir_z'],
      rg_type,
      rg_id,
      rg_valid,
      # TrafficLights already transposed to (..., num_tls, T) by C99 (6)
      example['traffic_light_state/all/x'],
      example['traffic_light_state/all/y'],
      example['traffic_light_state/all/z'],
      example['traffic_light_state/all/state'],
      example['traffic_light_state/all/id'],
      example['traffic_light_state/all/valid'],
      # ObjectMetadata passthrough (2)
      example['state/id'],
      example['state/type'],
      # Log trajectory passthrough (8)
      example['state/all/x'],
      example['state/all/y'],
      example['state/all/z'],
      example['state/all/velocity_x'],
      example['state/all/velocity_y'],
      example['state/all/bbox_yaw'],
      example['state/all/valid'],
      example['state/all/timestamp_micros'],
      # Small compute inputs for derived JIT (6)
      example['state/all/length'],
      example['state/all/width'],
      example['state/all/height'],
      example['state/tracks_to_predict'],
      example['state/is_sdc'],
      example['state/objects_of_interest'],
  )
  if include_sdc_paths:
    host_paths = (
        example['path_samples/x'],
        example['path_samples/y'],
        example['path_samples/z'],
        example['path_samples/id'],
        example['path_samples/valid'],
        example['path_samples/arc_length'],
        example['path_samples/on_route'],
    )
    host_all = host_core + host_paths
  else:
    host_all = host_core

  if distributed_devices is not None:
    derived_jit, sharding = _cached_sharded_soa_derived(distributed_devices)
    dev_all = jax.device_put(host_all, sharding)
  elif active_devices and active_devices[0].platform == 'cpu':
    derived_jit = _COMPUTE_SOA_DERIVED_JIT

    def _to_jax_cpu(arr: np.ndarray) -> jax.Array:
      if (arr.ctypes.data & 63) == 0 and arr.flags.c_contiguous:
        arr.setflags(write=False)
        try:
          return jax.dlpack.from_dlpack(arr, copy=False)
        except (TypeError, ValueError, RuntimeError):
          pass
      return jax.device_put(arr)

    dev_all = tuple(_to_jax_cpu(x) for x in host_all)
  else:
    derived_jit = _COMPUTE_SOA_DERIVED_JIT
    dev_all = jax.device_put(host_all)

  (
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_t, rg_i, rg_v,
      tl_x, tl_y, tl_z, tl_s, tl_i, tl_v,
      raw_ids, raw_types,
      log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_valid, log_ts,
      raw_l, raw_w, raw_h, ttp, is_sdc_i, ooi_i,
  ) = dev_all[:31]

  (
      length,
      width,
      height,
      meta_ids,
      meta_types,
      is_valid,
      is_modeled,
      is_sdc,
      objects_of_interest,
      is_controlled,
      sim_x,
      sim_y,
      sim_z,
      sim_vx,
      sim_vy,
      sim_yaw,
      sim_valid,
      sim_l,
      sim_w,
      sim_h,
      sim_ts,
      timestep,
  ) = derived_jit(
      raw_l,
      raw_w,
      raw_h,
      raw_ids,
      raw_types,
      ttp,
      is_sdc_i,
      ooi_i,
      log_x,
      log_y,
      log_z,
      log_vx,
      log_vy,
      log_yaw,
      log_valid,
      log_ts,
  )

  roadgraph_points = roadgraph.RoadgraphPoints(
      x=rg_x,
      y=rg_y,
      z=rg_z,
      dir_x=rg_dx,
      dir_y=rg_dy,
      dir_z=rg_dz,
      types=rg_t,
      ids=rg_i,
      valid=rg_v,
  )
  traffic_light = traffic_lights.TrafficLights(
      x=tl_x, y=tl_y, z=tl_z, state=tl_s, lane_ids=tl_i, valid=tl_v
  )
  object_metadata = object_state.ObjectMetadata(
      ids=meta_ids,
      object_types=meta_types,
      is_valid=is_valid,
      is_modeled=is_modeled,
      is_sdc=is_sdc,
      objects_of_interest=objects_of_interest,
      is_controlled=is_controlled,
  )
  log_trajectory = object_state.Trajectory(
      x=log_x,
      y=log_y,
      z=log_z,
      vel_x=log_vx,
      vel_y=log_vy,
      yaw=log_yaw,
      valid=log_valid,
      length=length,
      width=width,
      height=height,
      timestamp_micros=log_ts,
  )
  sim_trajectory = object_state.Trajectory(
      x=sim_x,
      y=sim_y,
      z=sim_z,
      vel_x=sim_vx,
      vel_y=sim_vy,
      yaw=sim_yaw,
      valid=sim_valid,
      length=sim_l,
      width=sim_w,
      height=sim_h,
      timestamp_micros=sim_ts,
  )
  if include_sdc_paths:
    px, py, pz, pid, pv, parc, pon = dev_all[31:38]
    sdc_paths = route.Paths(
        x=px,
        y=py,
        z=pz,
        ids=pid,
        valid=pv,
        arc_length=parc,
        on_route=pon,
    )
  else:
    sdc_paths = None

  out = simulator_state.SimulatorState(
      timestep=timestep,
      roadgraph_points=roadgraph_points,
      sim_trajectory=sim_trajectory,
      log_trajectory=log_trajectory,
      log_traffic_light=traffic_light,
      object_metadata=object_metadata,
      sdc_paths=sdc_paths,
  )
  out.validate()
  # On discrete accelerators (GPU/TPU), dev_all covers 100% of host-to-device
  # transferred buffers so recycling waits only on H2D completion rather than
  # downstream compute kernels. On CPU / unified-memory backends, never return
  # a host-aliased sync handle for early recycling.
  active_platform = (
      distributed_devices[0].platform
      if distributed_devices
      else (active_devices[0].platform if active_devices else '')
  )
  sync_obj = dev_all if active_platform in ('gpu', 'tpu') else None
  return out, sync_obj

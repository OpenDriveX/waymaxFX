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

"""Roadgraph based datastructures for Waymax based on WOMD."""
import enum

import jax
import numpy as np
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax.datatypes import array, operations
from waymax.datatypes import dataclass as _wm_dc
from waymax.utils import checks as _wm_checks

PyTree = array.PyTree


class MapElementIds(enum.IntEnum):
  """Ids for different map elements to be mapped into a tensor.

  These integers represent the ID of these specific types as defined in:
    https://waymo.com/open/data/motion/tfexample.
  """

  LANE_UNDEFINED = 0
  LANE_FREEWAY = 1
  LANE_SURFACE_STREET = 2
  LANE_BIKE_LANE = 3
  # Original definition skips 4.
  ROAD_LINE_UNKNOWN = 5
  ROAD_LINE_BROKEN_SINGLE_WHITE = 6
  ROAD_LINE_SOLID_SINGLE_WHITE = 7
  ROAD_LINE_SOLID_DOUBLE_WHITE = 8
  ROAD_LINE_BROKEN_SINGLE_YELLOW = 9
  ROAD_LINE_BROKEN_DOUBLE_YELLOW = 10
  ROAD_LINE_SOLID_SINGLE_YELLOW = 11
  ROAD_LINE_SOLID_DOUBLE_YELLOW = 12
  ROAD_LINE_PASSING_DOUBLE_YELLOW = 13
  ROAD_EDGE_UNKNOWN = 14
  ROAD_EDGE_BOUNDARY = 15
  ROAD_EDGE_MEDIAN = 16
  STOP_SIGN = 17
  CROSSWALK = 18
  SPEED_BUMP = 19
  UNKNOWN = -1


@_wm_dc.pytree_dataclass
class RoadgraphPoints:
  """Data structure representing roadgraph points.

  It holds the coordinates of the sampled map data points.  Note all attributes
  have shape (..., num_points), where num_points is the
  number of road graph points.

  Attributes:
    x: X coordinate of positions of the sampled map data points of dtype
      float32.
    y: Y coordinate of positions of the sampled map data points of dtype
      float32.
    z: Z coordinate of positions of the sampled map data points of dtype
      float32.
    dir_x: X coordinate of a unit direction vector for each map feature sample
      point of dtype float32.
    dir_y: Y coordinate of a unit direction vector for each map feature sample
      point of dtype float32.
    dir_z: Z coordinate of a unit direction vector for each map feature sample
      point of dtype float32.
    types: A unique integer for each combination of map feature type and
      properties of dtype int32. See the table in the Value Range column of
      website: https://waymo.com/open/data/motion/tfexample.
    ids: A unique Integer ID for the vector map feature each sample is from of
      dtype int32.
    valid: A valid flag for each map sample point of dtype bool.
  """

  x: jax.Array
  y: jax.Array
  z: jax.Array
  dir_x: jax.Array
  dir_y: jax.Array
  dir_z: jax.Array
  types: jax.Array
  ids: jax.Array
  valid: jax.Array

  @property
  def shape(self) -> tuple[int, ...]:
    """The Array shape of the RoadgraphPoints."""
    return self.x.shape

  @property
  def num_points(self) -> int:
    """The number of points included in this RoadgraphPoints per example."""
    return self.shape[-1]

  @property
  def xy(self) -> jax.Array:
    """Stacked xy location for all points."""
    return jnp.stack([self.x, self.y], axis=-1)

  @property
  def xyz(self) -> jax.Array:
    """Stacked xyz location for all points."""
    return jnp.stack([self.x, self.y, self.z], axis=-1)

  @property
  def dir_xy(self) -> jax.Array:
    """Stacked xy direction for all points."""
    return jnp.stack([self.dir_x, self.dir_y], axis=-1)

  @property
  def dir_xyz(self) -> jax.Array:
    """Stacked xy direction for all points."""
    return jnp.stack([self.dir_x, self.dir_y, self.dir_z], axis=-1)

  def __eq__(self, other: object) -> bool:
    return operations.compare_all_leaf_nodes(self, other)

  def validate(self):
    """Validates shape and type."""
    _wm_checks.assert_equal_shape([
        self.x,
        self.y,
        self.z,
        self.dir_x,
        self.dir_y,
        self.dir_z,
        self.types,
        self.ids,
        self.valid,
    ])
    _wm_checks.assert_type(
        [
            self.x,
            self.y,
            self.z,
            self.dir_x,
            self.dir_y,
            self.dir_z,
            self.types,
            self.ids,
            self.valid,
        ],
        [
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.float32,
            jnp.int32,
            jnp.int32,
            jnp.bool_,
        ],
    )


# XLA CPU lowers jax.lax.top_k to a single-threaded heap custom-call whose
# latency grows sharply with k (~34 ms at B=16, P=30k, k=2000). For k >= 256,
# stable ascending sort_key_val is ~3.4x faster on CPU (and lowers to CUB
# radix sort on GPU) while preserving exact values and tie ordering.
_SORT_TOPK_THRESHOLD = 256


@jax.jit
def _squared_l2_2d(
    reference_points: jax.Array, rg_x: jax.Array, rg_y: jax.Array
) -> jax.Array:
  """JIT-compiled squared L2 distance for eager/JIT FMA parity."""
  dx = reference_points[..., jnp.newaxis, 0] - rg_x
  dy = reference_points[..., jnp.newaxis, 1] - rg_y
  return dx * dx + dy * dy


def _topk_smallest_indices(
    valid_distances: jax.Array, topk: int
) -> jax.Array:
  """Returns indices of the ``topk`` smallest distances with stable tie order.

  Uses ``sort_key_val`` for ``topk >= 256`` only on CPU (where XLA lowers
  ``top_k`` to a slow single-threaded heap). On GPU/TPU, ``jax.lax.top_k``
  fuses directly into a fast device selection kernel across all practical ``k``.
  """
  if topk < _SORT_TOPK_THRESHOLD or jax.default_backend() != 'cpu':
    if valid_distances.dtype == jnp.float32:
      # Map IEEE-754 float32 to a descending int32 key with -0.0 canonicalized
      # to +0.0 and ALL NaNs mapped strictly below -inf (INT32_MIN) so
      # jax.lax.top_k places every NaN strictly last and breaks -0.0/+0.0 ties
      # stably by ascending index, matching sort_key_val & CUDA rg_topk_kernel.
      bits = jax.lax.bitcast_convert_type(valid_distances, jnp.int32)
      sign_bit = jnp.asarray(np.int32(-2147483648))
      bits = jnp.where(bits == sign_bit, jnp.int32(0), bits)
      ord_asc = jnp.where(
          bits < 0, jnp.bitwise_xor(bits, jnp.int32(0x7FFFFFFF)), bits
      )
      desc_key = jnp.where(jnp.isnan(valid_distances), sign_bit, -ord_asc)
      _, top_idx = jax.lax.top_k(desc_key, topk)
      return top_idx
    if valid_distances.dtype == jnp.float64:
      bits = jax.lax.bitcast_convert_type(valid_distances, jnp.int64)
      sign_bit = jnp.asarray(np.int64(-9223372036854775808))
      bits = jnp.where(bits == sign_bit, jnp.int64(0), bits)
      ord_asc = jnp.where(
          bits < 0,
          jnp.bitwise_xor(bits, jnp.asarray(np.int64(0x7FFFFFFFFFFFFFFF))),
          bits,
      )
      desc_key = jnp.where(jnp.isnan(valid_distances), sign_bit, -ord_asc)
      _, top_idx = jax.lax.top_k(desc_key, topk)
      return top_idx
    if valid_distances.dtype in (jnp.float16, jnp.bfloat16):
      bits = jax.lax.bitcast_convert_type(valid_distances, jnp.int16)
      sign_bit = jnp.asarray(np.int16(-32768))
      bits = jnp.where(bits == sign_bit, jnp.int16(0), bits)
      ord_asc = jnp.where(
          bits < 0, jnp.bitwise_xor(bits, jnp.int16(0x7FFF)), bits
      )
      desc_key = jnp.where(jnp.isnan(valid_distances), sign_bit, -ord_asc)
      _, top_idx = jax.lax.top_k(desc_key, topk)
      return top_idx
    # Fallback for other dtypes.
    canon_dist = jnp.where(
        jnp.isnan(valid_distances),
        jnp.asarray(jnp.nan, dtype=valid_distances.dtype),
        valid_distances + jnp.asarray(0.0, dtype=valid_distances.dtype),
    )
    _, top_idx = jax.lax.top_k(-canon_dist, topk)
    return top_idx
  num_pts = valid_distances.shape[-1]
  idx = jnp.broadcast_to(
      jnp.arange(num_pts, dtype=jnp.int32), valid_distances.shape
  )
  _, sorted_idx = jax.lax.sort_key_val(
      valid_distances, idx, dimension=-1, is_stable=True
  )
  return sorted_idx[..., :topk]


@jax.named_scope('filter_topk_roadgraph_points')
def filter_topk_roadgraph_points(
    roadgraph: RoadgraphPoints, reference_points: jax.Array, topk: int
) -> RoadgraphPoints:
  """Returns the topk closest roadgraph points to a reference point.

  If `topk` is larger than the number of points, exception will be raised.

  Args:
    roadgraph: Roadgraph information to filter, (..., num_points).
    reference_points: A tensor of shape (..., 2) - the reference point used to
      measure distance.
    topk: Number of points to keep.

  Returns:
    Roadgraph data structure that has been filtered to only contain the `topk`
      closest points to a reference point.
  """
  _wm_checks.assert_equal_shape_prefix(
      [roadgraph, reference_points], reference_points.ndim - 1
  )
  _wm_checks.assert_equal(len(roadgraph.shape), reference_points.ndim)
  _wm_checks.assert_equal(reference_points.shape[-1], 2)

  if topk > roadgraph.num_points:
    raise NotImplementedError('Not enough points in roadgraph.')
  elif topk < roadgraph.num_points:
    if (
        1 <= topk <= 2048
        and roadgraph.num_points > 0
        and roadgraph.x.dtype == jnp.float32
        and roadgraph.y.dtype == jnp.float32
        and roadgraph.z.dtype == jnp.float32
        and roadgraph.dir_x.dtype == jnp.float32
        and roadgraph.dir_y.dtype == jnp.float32
        and roadgraph.dir_z.dtype == jnp.float32
        and roadgraph.types.dtype == jnp.int32
        and roadgraph.ids.dtype == jnp.int32
        and roadgraph.valid.dtype == jnp.bool_
        and reference_points.dtype == jnp.float32
        and _ck.can_use_cuda_ffi(
            roadgraph.x,
            roadgraph.y,
            roadgraph.z,
            roadgraph.dir_x,
            roadgraph.dir_y,
            roadgraph.dir_z,
            reference_points,
        )
    ):
      outs = _ck.rg_topk_cuda(
          roadgraph.x,
          roadgraph.y,
          roadgraph.z,
          roadgraph.dir_x,
          roadgraph.dir_y,
          roadgraph.dir_z,
          roadgraph.types,
          roadgraph.ids,
          roadgraph.valid,
          reference_points,
          topk=topk,
      )
      return RoadgraphPoints(
          x=outs[0],
          y=outs[1],
          z=outs[2],
          dir_x=outs[3],
          dir_y=outs[4],
          dir_z=outs[5],
          types=outs[6],
          ids=outs[7],
          valid=outs[8],
      )
    # Squared distance preserves exact top_k ordering without 30,000 sqrt ops.
    sq_distances = _squared_l2_2d(reference_points, roadgraph.x, roadgraph.y)
    valid_distances = jnp.where(roadgraph.valid, sq_distances, jnp.inf)
    top_idx = _topk_smallest_indices(valid_distances, topk)

    # Gather each field directly in its native dtype (no float32 stacking or int32 truncation).
    return jax.tree.map(
        lambda field: jnp.take_along_axis(field, top_idx, axis=-1),
        roadgraph,
    )
  else:
    return roadgraph


@jax.named_scope('filter_topk_roadgraph_points_multi_query')
def filter_topk_roadgraph_points_multi_query(
    roadgraph: RoadgraphPoints, reference_points: jax.Array, topk: int
) -> RoadgraphPoints:
  """Filters top-k roadgraph points for M queries without tiling roadgraph M times.

  Args:
    roadgraph: Untiled roadgraph of shape ``(..., num_points)``.
    reference_points: Query centers of shape ``(..., M, 2)``.
    topk: Number of closest points to keep per query.

  Returns:
    ``RoadgraphPoints`` of shape ``(..., M, topk)``.
  """
  if topk > roadgraph.num_points:
    raise NotImplementedError('Not enough points in roadgraph.')
  if topk == roadgraph.num_points:
    m = reference_points.shape[-2]
    return jax.tree.map(
        lambda f: jnp.repeat(jnp.expand_dims(f, axis=-2), m, axis=-2),
        roadgraph,
    )
  # (..., M, 1) - (..., 1, P) -> (..., M, P)
  dx = reference_points[..., 0:1] - roadgraph.x[..., jnp.newaxis, :]
  dy = reference_points[..., 1:2] - roadgraph.y[..., jnp.newaxis, :]
  sq_dist = dx * dx + dy * dy
  sq_dist = jnp.where(roadgraph.valid[..., jnp.newaxis, :], sq_dist, jnp.inf)
  top_idx = _topk_smallest_indices(sq_dist, topk)  # (..., M, topk)
  return jax.tree.map(
      lambda field: jnp.take_along_axis(
          field[..., jnp.newaxis, :], top_idx, axis=-1
      ),
      roadgraph,
  )


def is_road_edge(types: jax.Array) -> jax.Array:
  """Determines which map elements in a tensor are road edges.

  Args:
    types: An array of integer values with each integer value representing a
      unique map type. These integers are based on a schema defined in
      https://waymo.com/open/data/motion/tfexample. This is of shape (...,
        num_points).

  Returns:
    A bool array where an element is true if the map element is a road edge.
  """
  return jnp.logical_or(
      types == MapElementIds.ROAD_EDGE_BOUNDARY,
      types == MapElementIds.ROAD_EDGE_MEDIAN,
  )

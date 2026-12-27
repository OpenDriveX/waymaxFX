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

"""Metrics functions relating to roadgraph."""

from __future__ import annotations

import jax
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import datatypes
from waymax import mode as _mode
from waymax.metrics import abstract_metric
from waymax.metrics import route as _route_metrics
from waymax.utils import geometry

# Maximum queries per chunk in multi-agent offroad distance calculation.
# Scalar-component squared distance fuses directly into argmin on GPU without
# materializing (Q, P, 3) intermediates; 512 handles standard 128-agent (4-corner)
# WOMD scenes in a single fused launch while bounding VRAM for larger query sets.
_QUERY_TILE_SIZE = 512

# Active road-edge span window sizes (2-tier). Real WOMD scenes store road-edge
# points contiguously inside 30,000 roadgraph points: ~84% fit within 8,191
# (3.7x reduction) and ~100% fit within 16,383 (1.83x reduction, max ~15.8k).
# Two-tier windowing hits 8,192 on compact scenes and 16,384 on full real WOMD
# batches (where an 8,192-only window misses >94% of B>=16 batches), with an
# exact full-array fallback for arbitrary/synthetic layouts.
_ROAD_EDGE_WINDOW_SIZE = 8192
_ROAD_EDGE_WINDOW_LARGE = 16384


def _edge_span_1d(edge_mask: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Active road-edge ``(has_edge, pad_first, span_len)`` for 1D ``(P,)``."""
  num_pts = edge_mask.shape[0]
  has_edge = jnp.any(edge_mask)
  first_edge = jnp.argmax(edge_mask).astype(jnp.int32)
  last_edge = (num_pts - 1) - jnp.argmax(edge_mask[::-1]).astype(jnp.int32)
  pad_first = jnp.maximum(first_edge - 1, 0)
  span_len = jnp.where(has_edge, last_edge - pad_first + 1, jnp.int32(0))
  return has_edge, pad_first, span_len


def _edge_window_1d(edge_mask: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Active road-edge span window ``(can_win, start)`` for 1D ``(P,)`` mask."""
  num_pts = edge_mask.shape[0]
  has_edge, pad_first, span_len = _edge_span_1d(edge_mask)
  # Require span_len <= W - 1 so every valid road-edge vertex k < P - 1 lies
  # strictly inside [start, start + W - 1); only k = P - 1 can sit at index W - 1,
  # where the O(Q) last-vertex check handles isolated P - 1 identically.
  can_win = span_len <= (_ROAD_EDGE_WINDOW_SIZE - 1)
  start = jnp.where(
      has_edge,
      jnp.minimum(pad_first, num_pts - _ROAD_EDGE_WINDOW_SIZE),
      jnp.int32(0),
  )
  return can_win, start


def _edge_span_batched(
    edge_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Active road-edge ``(has_edge, pad_first, max_span)`` for ``(B, P)``."""
  num_pts = edge_mask.shape[1]
  has_edge = jnp.any(edge_mask, axis=-1)
  first_edge = jnp.argmax(edge_mask, axis=-1).astype(jnp.int32)
  last_edge = (num_pts - 1) - jnp.argmax(edge_mask[:, ::-1], axis=-1).astype(
      jnp.int32
  )
  pad_first = jnp.maximum(first_edge - 1, 0)
  span_len = jnp.where(has_edge, last_edge - pad_first + 1, jnp.int32(0))
  return has_edge, pad_first, jnp.max(span_len)


def _edge_window_batched(edge_mask: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Active road-edge span window ``(can_win, start)`` for ``(B, P)`` mask."""
  num_pts = edge_mask.shape[1]
  has_edge, pad_first, max_span = _edge_span_batched(edge_mask)
  can_win = max_span <= (_ROAD_EDGE_WINDOW_SIZE - 1)
  start = jnp.where(
      has_edge,
      jnp.minimum(pad_first, num_pts - _ROAD_EDGE_WINDOW_SIZE),
      jnp.int32(0),
  )
  return can_win, start


def _slice_win_batched(
    start: jax.Array,
    arr: jax.Array,
    width: int = _ROAD_EDGE_WINDOW_SIZE,
) -> jax.Array:
  """Slices ``(B, width)`` windows starting at ``start``."""
  return jax.vmap(
      lambda a, s: jax.lax.dynamic_slice_in_dim(a, s, width, axis=0)
  )(arr, start)


def _argmin_4way_reducer(a, b):
  """4-corner fused ``(dist_f32, idx_i32)`` argmin reducer (NaNs pre-mapped to -inf)."""
  out = []
  for k in range(4):
    d1, i1 = a[2 * k], a[2 * k + 1]
    d2, i2 = b[2 * k], b[2 * k + 1]
    take2 = (d2 < d1) | ((d2 == d1) & (i2 < i1))
    out.append(jnp.where(take2, d2, d1))
    out.append(jnp.where(take2, i2, i1))
  return tuple(out)


class WrongWayMetric(abstract_metric.AbstractMetric):
  """Wrong-way metric for SDC."""

  WRONG_WAY_THRES = 3.5  # In meter

  @jax.named_scope('WrongWayMetric.compute')
  def compute(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    is_sdc = simulator_state.object_metadata.is_sdc
    cur_x = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.x, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    cur_y = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.y, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    sdc_x = datatypes.select_by_onehot(cur_x, is_sdc, keepdims=False)
    sdc_y = datatypes.select_by_onehot(cur_y, is_sdc, keepdims=False)

    sdc_paths = simulator_state.sdc_paths
    min_sq_per_path = _route_metrics._compute_sdc_paths_min_sq(
        sdc_x, sdc_y, sdc_paths
    )
    return self._compute_from_min_sq(min_sq_per_path)

  def _compute_from_min_sq(
      self, min_sq_per_path: jax.Array
  ) -> abstract_metric.MetricResult:
    min_dist = jnp.sqrt(jnp.min(min_sq_per_path, axis=-1))
    valid = jnp.isfinite(min_dist)
    value = jnp.where((min_dist < self.WRONG_WAY_THRES) | ~valid, 0.0, min_dist)
    return abstract_metric.MetricResult.create_and_validate(value, valid)


class OffroadMetric(abstract_metric.AbstractMetric):
  """Offroad metric.

  This metric returns 1.0 if the object is offroad.
  """

  @jax.named_scope('OffroadMetric.compute')
  def compute(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    current_object_state = datatypes.dynamic_slice(
        simulator_state.sim_trajectory,
        simulator_state.timestep,
        1,
        -1,
    )
    offroad = is_offroad(current_object_state, simulator_state.roadgraph_points)
    valid = jnp.ones_like(offroad, dtype=jnp.bool_)
    return abstract_metric.MetricResult.create_and_validate(
        offroad.astype(jnp.float32), valid
    )

  @jax.named_scope('OffroadMetric.compute_sdc')
  def compute_sdc(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    """Fast 1-agent SDC-only offroad evaluation (128x less work, bit-exact)."""
    sim_t = simulator_state.sim_trajectory
    cur_fields = datatypes.dynamic_slice(
        (sim_t.x, sim_t.y, sim_t.z, sim_t.length, sim_t.width, sim_t.yaw),
        simulator_state.timestep,
        1,
        -1,
    )
    is_sdc = simulator_state.object_metadata.is_sdc
    sdc_x, sdc_y, sdc_z, sdc_l, sdc_w, sdc_yaw = datatypes.select_by_onehot(
        cur_fields, is_sdc, keepdims=True
    )
    offroad = _is_offroad_from_fields(
        sdc_x,
        sdc_y,
        sdc_z,
        sdc_l,
        sdc_w,
        sdc_yaw,
        simulator_state.roadgraph_points,
    )[..., 0]
    valid = jnp.ones_like(offroad, dtype=jnp.bool_)
    return abstract_metric.MetricResult.create_and_validate(
        offroad.astype(jnp.float32), valid
    )


def _is_offroad_from_fields(
    x: jax.Array,
    y: jax.Array,
    z_in: jax.Array,
    length: jax.Array,
    width: jax.Array,
    yaw: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
) -> jax.Array:
  """Checks offroad directly from scalar trajectory fields ``(..., N, 1)``."""
  cx = x[..., 0]
  cy = y[..., 0]
  hl = length[..., 0] * 0.5
  hw = width[..., 0] * 0.5
  c = jnp.cos(yaw[..., 0])
  s = jnp.sin(yaw[..., 0])
  lc = hl * c
  ls = hl * s
  wc = hw * c
  ws = hw * s
  corner_x = jnp.stack(
      [(lc + ws) + cx, (lc - ws) + cx, (-lc - ws) + cx, (-lc + ws) + cx],
      axis=-1,
  )
  corner_y = jnp.stack(
      [(ls - wc) + cy, (ls + wc) + cy, (-ls + wc) + cy, (-ls - wc) + cy],
      axis=-1,
  )
  shape_prefix = corner_x.shape[:-2]
  num_agents, num_points = corner_x.shape[-2:]
  num_q = num_agents * num_points

  if (
      shape_prefix
      and roadgraph_points.shape[:-1] == shape_prefix
      and num_q <= _QUERY_TILE_SIZE
  ):
    batch_size = 1
    for dim in shape_prefix:
      batch_size *= dim
    qx = corner_x.reshape(batch_size, num_q)
    qy = corner_y.reshape(batch_size, num_q)
    qz = jnp.broadcast_to(
        z_in[..., jnp.newaxis, :],
        corner_x[..., jnp.newaxis].shape,
    ).reshape(batch_size, num_q)
    num_pts = roadgraph_points.x.shape[-1]
    p0x = roadgraph_points.x.reshape(batch_size, num_pts)
    p0y = roadgraph_points.y.reshape(batch_size, num_pts)
    p0z = roadgraph_points.z.reshape(batch_size, num_pts)
    dir_x = roadgraph_points.dir_x.reshape(batch_size, num_pts)
    dir_y = roadgraph_points.dir_y.reshape(batch_size, num_pts)
    ids = roadgraph_points.ids.reshape(batch_size, num_pts)
    rg_types = roadgraph_points.types.reshape(batch_size, num_pts)
    rg_valid = roadgraph_points.valid.reshape(batch_size, num_pts)
    if (
        not _mode.is_math_exact()
        and num_pts > 0
        and ids.dtype == jnp.int32
        and rg_types.dtype == jnp.int32
        and all(
            a.dtype == jnp.float32
            for a in (qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y)
        )
        and _ck.can_use_cuda_ffi(qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y)
    ):
      distances = _ck.offroad_algo_cuda(
          qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y, ids, rg_types, rg_valid, 2.0
      )
      distances = distances.reshape(*shape_prefix, num_agents, num_points)
      return jnp.any(distances > 0.0, axis=-1)
    edge_mask = (rg_valid & datatypes.is_road_edge(rg_types))
    if _mode.is_math_exact() and num_pts > 1:
      distances = _signed_dist_batched_math_exact(
          qx,
          qy,
          qz,
          p0x,
          p0y,
          p0z,
          edge_mask,
          dir_x,
          dir_y,
          ids,
          2.0,
          rg_types=rg_types,
          rg_valid=rg_valid,
      )
    else:
      distances = _signed_dist_batched_algo_exact(
          qx, qy, qz, p0x, p0y, p0z, edge_mask, dir_x, dir_y, ids, 2.0
      )
    distances = distances.reshape(*shape_prefix, num_agents, num_points)
    return jnp.any(distances > 0.0, axis=-1)

  z = jnp.ones_like(corner_x[..., jnp.newaxis]) * z_in[..., jnp.newaxis, :]
  bbox_corners = jnp.concatenate(
      (jnp.stack([corner_x, corner_y], axis=-1), z), axis=-1
  )
  bbox_corners = jnp.reshape(bbox_corners, [*shape_prefix, num_q, 3])
  compute_fn = compute_signed_distance_to_nearest_road_edge_point
  for _ in shape_prefix:
    compute_fn = jax.vmap(compute_fn)

  distances = compute_fn(bbox_corners, roadgraph_points)
  distances = jnp.reshape(distances, [*shape_prefix, num_agents, num_points])
  return jnp.any(distances > 0.0, axis=-1)


def is_offroad(
    trajectory: datatypes.Trajectory,
    roadgraph_points: datatypes.RoadgraphPoints,
) -> jax.Array:
  """Checks if the given trajectory is offroad."""
  bbox_corners = jnp.squeeze(trajectory.bbox_corners, axis=-3)
  shape_prefix = bbox_corners.shape[:-3]
  num_agents, num_points = bbox_corners.shape[-3:-1]
  num_q = num_agents * num_points

  # Fast batch-native path avoiding roadgraph .xyz/.dir_xy stacks and enabling
  # batch-level lax.cond skip of closed-ring wrap scans in math_exact.
  if (
      shape_prefix
      and roadgraph_points.shape[:-1] == shape_prefix
      and num_q <= _QUERY_TILE_SIZE
  ):
    batch_size = 1
    for dim in shape_prefix:
      batch_size *= dim
    qx = bbox_corners[..., 0].reshape(batch_size, num_q)
    qy = bbox_corners[..., 1].reshape(batch_size, num_q)
    qz = jnp.broadcast_to(
        trajectory.z[..., jnp.newaxis, :],
        bbox_corners[..., 0:1].shape,
    ).reshape(batch_size, num_q)
    num_pts = roadgraph_points.x.shape[-1]
    p0x = roadgraph_points.x.reshape(batch_size, num_pts)
    p0y = roadgraph_points.y.reshape(batch_size, num_pts)
    p0z = roadgraph_points.z.reshape(batch_size, num_pts)
    dir_x = roadgraph_points.dir_x.reshape(batch_size, num_pts)
    dir_y = roadgraph_points.dir_y.reshape(batch_size, num_pts)
    ids = roadgraph_points.ids.reshape(batch_size, num_pts)
    rg_types = roadgraph_points.types.reshape(batch_size, num_pts)
    rg_valid = roadgraph_points.valid.reshape(batch_size, num_pts)
    if (
        not _mode.is_math_exact()
        and num_pts > 0
        and ids.dtype == jnp.int32
        and rg_types.dtype == jnp.int32
        and all(
            a.dtype == jnp.float32
            for a in (qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y)
        )
        and _ck.can_use_cuda_ffi(qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y)
    ):
      distances = _ck.offroad_algo_cuda(
          qx, qy, qz, p0x, p0y, p0z, dir_x, dir_y, ids, rg_types, rg_valid, 2.0
      )
      distances = distances.reshape(*shape_prefix, num_agents, num_points)
      return jnp.any(distances > 0.0, axis=-1)
    edge_mask = (rg_valid & datatypes.is_road_edge(rg_types))
    if _mode.is_math_exact() and num_pts > 1:
      distances = _signed_dist_batched_math_exact(
          qx,
          qy,
          qz,
          p0x,
          p0y,
          p0z,
          edge_mask,
          dir_x,
          dir_y,
          ids,
          2.0,
          rg_types=rg_types,
          rg_valid=rg_valid,
      )
    else:
      distances = _signed_dist_batched_algo_exact(
          qx, qy, qz, p0x, p0y, p0z, edge_mask, dir_x, dir_y, ids, 2.0
      )
    distances = distances.reshape(*shape_prefix, num_agents, num_points)
    return jnp.any(distances > 0.0, axis=-1)

  z = jnp.ones_like(bbox_corners[..., 0:1]) * trajectory.z[..., jnp.newaxis, :]
  bbox_corners = jnp.concatenate((bbox_corners, z), axis=-1)
  bbox_corners = jnp.reshape(
      bbox_corners, [*shape_prefix, num_q, 3]
  )
  compute_fn = compute_signed_distance_to_nearest_road_edge_point
  for _ in shape_prefix:
    compute_fn = jax.vmap(compute_fn)

  distances = compute_fn(bbox_corners, roadgraph_points)
  distances = jnp.reshape(distances, [*shape_prefix, num_agents, num_points])
  return jnp.any(distances > 0.0, axis=-1)


def _argmin_algo_1d(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    edge_mask: jax.Array,
    z_stretch: float,
) -> jax.Array:
  if (
      qx.shape[0] == 4
      and jax.default_backend() != 'cpu'
      and not _ck._has_ad_tracer((qx, qy, qz, p0x, p0y, p0z))
  ):
    idx_i = jnp.arange(p0x.shape[0], dtype=jnp.int32)
    ops = []
    for c in range(4):
      dx = p0x - qx[c]
      dy = p0y - qy[c]
      dz = (p0z - qz[c]) * z_stretch
      sq = jnp.where(edge_mask, dx * dx + dy * dy + dz * dz, jnp.inf)
      sq = jnp.where(jnp.isnan(sq), jnp.asarray(-jnp.inf, dtype=sq.dtype), sq)
      ops.extend((sq, idx_i))
    init = (
        jnp.asarray(jnp.inf, dtype=ops[0].dtype),
        jnp.int32(jnp.iinfo(jnp.int32).max),
    ) * 4
    res = jax.lax.reduce(
        tuple(ops), init, _argmin_4way_reducer, dimensions=(0,)
    )
    return jnp.stack([res[2 * c + 1] for c in range(4)], axis=0)
  dx = p0x[jnp.newaxis, :] - qx[:, jnp.newaxis]
  dy = p0y[jnp.newaxis, :] - qy[:, jnp.newaxis]
  dz = (p0z[jnp.newaxis, :] - qz[:, jnp.newaxis]) * z_stretch
  sq_dist = dx * dx + dy * dy + dz * dz
  sq_dist = jnp.where(edge_mask[jnp.newaxis, :], sq_dist, jnp.inf)
  return jnp.argmin(sq_dist, axis=-1).astype(jnp.int32)


def _argmin_algo_batched(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    edge_mask: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Batched exact upstream argmin with single-pass 4-corner fusion on GPU/TPU."""
  if (
      qx.shape[1] == 4
      and jax.default_backend() != 'cpu'
      and not _ck._has_ad_tracer((qx, qy, qz, p0x, p0y, p0z))
  ):
    idx_i = jnp.broadcast_to(
        jnp.arange(p0x.shape[1], dtype=jnp.int32)[jnp.newaxis, :], p0x.shape
    )
    ops = []
    for c in range(4):
      dx = p0x - qx[:, c : c + 1]
      dy = p0y - qy[:, c : c + 1]
      dz = (p0z - qz[:, c : c + 1]) * z_stretch
      sq = jnp.where(edge_mask, dx * dx + dy * dy + dz * dz, jnp.inf)
      sq = jnp.where(jnp.isnan(sq), jnp.asarray(-jnp.inf, dtype=sq.dtype), sq)
      ops.extend((sq, idx_i))
    init = (
        jnp.asarray(jnp.inf, dtype=ops[0].dtype),
        jnp.int32(jnp.iinfo(jnp.int32).max),
    ) * 4
    res = jax.lax.reduce(
        tuple(ops), init, _argmin_4way_reducer, dimensions=(1,)
    )
    return jnp.stack([res[2 * c + 1] for c in range(4)], axis=-1)
  return jax.vmap(
      lambda x, y, z, a, b, c, e: _argmin_algo_1d(x, y, z, a, b, c, e, z_stretch)
  )(qx, qy, qz, p0x, p0y, p0z, edge_mask)


def _signed_dist_block_algo_exact(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    edge_mask: jax.Array,
    dir_x: jax.Array,
    dir_y: jax.Array,
    ids: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Exact upstream signed distance for a block of query points ``(Q,)``."""
  num_pts = p0x.shape[0]
  if qx.shape[0] > 16 and num_pts > _ROAD_EDGE_WINDOW_SIZE:
    has_edge, pad_first, span_len = _edge_span_1d(edge_mask)

    def _run_win(width: int):
      start = jnp.where(
          has_edge,
          jnp.minimum(pad_first, num_pts - width),
          jnp.int32(0),
      )
      wx = jax.lax.dynamic_slice_in_dim(p0x, start, width, 0)
      wy = jax.lax.dynamic_slice_in_dim(p0y, start, width, 0)
      wz = jax.lax.dynamic_slice_in_dim(p0z, start, width, 0)
      wem = jax.lax.dynamic_slice_in_dim(edge_mask, start, width, 0)
      idx = _argmin_algo_1d(qx, qy, qz, wx, wy, wz, wem, z_stretch) + start
      # When start > 0, edge_mask[start] is guaranteed False; if every valid
      # edge overflows sq_dist to +inf, argmin selects window index 0 -> map
      # back to global index 0 to match the unwindowed scan identically.
      return jnp.where(edge_mask[idx], idx, jnp.int32(0))

    def _full():
      return _argmin_algo_1d(qx, qy, qz, p0x, p0y, p0z, edge_mask, z_stretch)

    if num_pts > _ROAD_EDGE_WINDOW_LARGE:
      nearest_indices = jax.lax.cond(
          span_len <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win(_ROAD_EDGE_WINDOW_SIZE),
          lambda: jax.lax.cond(
              span_len <= (_ROAD_EDGE_WINDOW_LARGE - 1),
              lambda: _run_win(_ROAD_EDGE_WINDOW_LARGE),
              _full,
          ),
      )
    else:
      nearest_indices = jax.lax.cond(
          span_len <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win(_ROAD_EDGE_WINDOW_SIZE),
          _full,
      )
  else:
    nearest_indices = _argmin_algo_1d(
        qx, qy, qz, p0x, p0y, p0z, edge_mask, z_stretch
    )
  prior_indices = jnp.maximum(0, nearest_indices - 1)

  nearest_x = p0x[nearest_indices]
  nearest_y = p0y[nearest_indices]
  nearest_vx = dir_x[nearest_indices]
  nearest_vy = dir_y[nearest_indices]
  prior_vx = dir_x[prior_indices]
  prior_vy = dir_y[prior_indices]
  to_edge_x = qx - nearest_x
  to_edge_y = qy - nearest_y

  cross_product = to_edge_x * nearest_vy - to_edge_y * nearest_vx
  cross_product_prior = to_edge_x * prior_vy - to_edge_y * prior_vx
  prior_same = ids[nearest_indices] == ids[prior_indices]
  offroad_sign = jnp.sign(
      jnp.where(
          prior_same & (cross_product_prior < cross_product),
          cross_product_prior,
          cross_product,
      )
  )
  dist_x = nearest_x - qx
  dist_y = nearest_y - qy
  return jnp.sqrt(dist_x * dist_x + dist_y * dist_y) * offroad_sign


def _signed_dist_batched_algo_exact(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z: jax.Array,
    edge_mask: jax.Array,
    dir_x: jax.Array,
    dir_y: jax.Array,
    ids: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Batch-native exact upstream signed distance ``(B, Q)``."""
  batch_size = qx.shape[0]
  num_pts = p0x.shape[1]

  def _argmin_batch(px, py, pz, em):
    return _argmin_algo_batched(qx, qy, qz, px, py, pz, em, z_stretch)

  b_idx = jnp.arange(batch_size)[:, jnp.newaxis]
  use_window = num_pts > _ROAD_EDGE_WINDOW_SIZE and (
      qx.shape[1] > 16
      or (jax.default_backend() != 'cpu' and batch_size * num_pts >= 6_000_000)
  )
  if use_window:
    has_edge, pad_first, max_span = _edge_span_batched(edge_mask)

    def _run_win(width: int):
      start = jnp.where(
          has_edge,
          jnp.minimum(pad_first, num_pts - width),
          jnp.int32(0),
      )
      idx = (
          _argmin_batch(
              _slice_win_batched(start, p0x, width),
              _slice_win_batched(start, p0y, width),
              _slice_win_batched(start, p0z, width),
              _slice_win_batched(start, edge_mask, width),
          )
          + start[:, jnp.newaxis]
      )
      return jnp.where(edge_mask[b_idx, idx], idx, jnp.int32(0))

    def _full():
      return _argmin_batch(p0x, p0y, p0z, edge_mask)

    if num_pts > _ROAD_EDGE_WINDOW_LARGE:
      nearest_indices = jax.lax.cond(
          max_span <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win(_ROAD_EDGE_WINDOW_SIZE),
          lambda: jax.lax.cond(
              max_span <= (_ROAD_EDGE_WINDOW_LARGE - 1),
              lambda: _run_win(_ROAD_EDGE_WINDOW_LARGE),
              _full,
          ),
      )
    else:
      nearest_indices = jax.lax.cond(
          max_span <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win(_ROAD_EDGE_WINDOW_SIZE),
          _full,
      )
  else:
    nearest_indices = _argmin_batch(p0x, p0y, p0z, edge_mask)

  prior_indices = jnp.maximum(0, nearest_indices - 1)
  nearest_x = p0x[b_idx, nearest_indices]
  nearest_y = p0y[b_idx, nearest_indices]
  nearest_vx = dir_x[b_idx, nearest_indices]
  nearest_vy = dir_y[b_idx, nearest_indices]
  prior_vx = dir_x[b_idx, prior_indices]
  prior_vy = dir_y[b_idx, prior_indices]
  to_edge_x = qx - nearest_x
  to_edge_y = qy - nearest_y

  cross_product = to_edge_x * nearest_vy - to_edge_y * nearest_vx
  cross_product_prior = to_edge_x * prior_vy - to_edge_y * prior_vx
  prior_same = ids[b_idx, nearest_indices] == ids[b_idx, prior_indices]
  offroad_sign = jnp.sign(
      jnp.where(
          prior_same & (cross_product_prior < cross_product),
          cross_product_prior,
          cross_product,
      )
  )
  dist_x = nearest_x - qx
  dist_y = nearest_y - qy
  return jnp.sqrt(dist_x * dist_x + dist_y * dist_y) * offroad_sign


def _seg_valid_1d_at(
    p0x: jax.Array,
    p0y: jax.Array,
    edge_mask: jax.Array,
    ids: jax.Array,
    idx: jax.Array,
) -> jax.Array:
  """O(Q) segment validity lookup from original 1D roadgraph arrays."""
  num_pts = p0x.shape[0]
  nl = idx < (num_pts - 1)
  idx1 = jnp.minimum(idx + 1, num_pts - 1)
  sx = jnp.where(nl, p0x[idx1] - p0x[idx], 0.0)
  sy = jnp.where(nl, p0y[idx1] - p0y[idx], 0.0)
  return (
      nl
      & edge_mask[idx]
      & edge_mask[idx1]
      & (ids[idx] == ids[idx1])
      & (sx * sx + sy * sy > geometry.EPS)
  )


def _resolve_ring_wraps_small_q(
    p0x: jax.Array,
    p0y: jax.Array,
    edge_mask: jax.Array,
    ids: jax.Array,
    best_idx: jax.Array,
    end_v: jax.Array,
    prev_cont: jax.Array,
    has_prev_cont: jax.Array,
    has_next_cont: jax.Array,
    need_prev_wrap: jax.Array,
    need_next_wrap: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Single-consumer contiguous-run closed-ring matcher for small query blocks."""
  num_pts = p0x.shape[0]
  p_idx = jnp.arange(num_pts, dtype=jnp.int32)
  is_poly_start = edge_mask & jnp.concatenate([
      jnp.array([True]),
      ~(edge_mask[:-1] & (ids[1:] == ids[:-1])),
  ])
  is_poly_end = edge_mask & jnp.concatenate([
      ~(edge_mask[1:] & (ids[:-1] == ids[1:])),
      jnp.array([True]),
  ])
  need_prev_ring = need_prev_wrap & is_poly_start[best_idx]
  need_next_ring = need_next_wrap & is_poly_end[end_v]

  # For a contiguous run starting at best_idx, its exact run end pe_b is the
  # first index >= best_idx where is_poly_end is True. Likewise, for a run
  # ending at end_v, its exact run start ps_e is the largest index <= end_v
  # where is_poly_start is True. This strictly stays within the same contiguous
  # polyline run (matching _resolve_ring_wraps_large_q even when two runs share
  # a feature ID across an invalid gap or another ID).
  pe_b = jnp.argmax(
      is_poly_end[jnp.newaxis, :] & (p_idx[jnp.newaxis, :] >= best_idx[:, jnp.newaxis]),
      axis=-1,
  )
  prev_wrap_idx = jnp.maximum(0, pe_b - 1)
  closed_b = (
      need_prev_ring
      & (pe_b > best_idx + 1)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, prev_wrap_idx)
      & ((p0x[pe_b] - p0x[best_idx]) ** 2 + (p0y[pe_b] - p0y[best_idx]) ** 2 < 1e-8)
  )
  prev_seg = jnp.where(closed_b, prev_wrap_idx, prev_cont)
  has_prev_raw = has_prev_cont | closed_b

  # Reverse-scan argmax over pred[Q, P] (1 byte/elem) instead of jnp.max over
  # s32[Q, P] (4 bytes/elem) slashes peak temp memory by 4x in both batched and
  # vmapped execution while remaining exact whenever need_next_ring is True.
  rev_end = (num_pts - 1) - end_v
  ps_e = (num_pts - 1) - jnp.argmax(
      is_poly_start[::-1][jnp.newaxis, :]
      & (p_idx[jnp.newaxis, :] >= rev_end[:, jnp.newaxis]),
      axis=-1,
  )
  next_wrap_idx = jnp.minimum(num_pts - 2, ps_e)
  closed_e = (
      need_next_ring
      & (end_v > ps_e + 1)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, next_wrap_idx)
      & ((p0x[end_v] - p0x[ps_e]) ** 2 + (p0y[end_v] - p0y[ps_e]) ** 2 < 1e-8)
  )
  next_seg = jnp.where(closed_e, next_wrap_idx, end_v)
  has_next_raw = has_next_cont | closed_e
  return prev_seg, has_prev_raw, next_seg, has_next_raw


def _resolve_ring_wraps_large_q(
    p0x: jax.Array,
    p0y: jax.Array,
    edge_mask: jax.Array,
    ids: jax.Array,
    best_idx: jax.Array,
    end_v: jax.Array,
    prev_cont: jax.Array,
    has_prev_cont: jax.Array,
    has_next_cont: jax.Array,
    need_prev_wrap: jax.Array,
    need_next_wrap: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Associative-scan closed-ring wrap lookup for large query blocks."""
  num_pts = p0x.shape[0]
  p_idx = jnp.arange(num_pts, dtype=jnp.int32)
  prev_same = jnp.concatenate([
      jnp.array([False]),
      edge_mask[:-1] & (ids[1:] == ids[:-1]),
  ])
  next_same = jnp.concatenate([
      edge_mask[1:] & (ids[:-1] == ids[1:]),
      jnp.array([False]),
  ])
  poly_start = jax.lax.associative_scan(
      jnp.maximum, jnp.where(edge_mask & (~prev_same), p_idx, 0)
  )
  poly_end = jax.lax.associative_scan(
      jnp.minimum,
      jnp.where(edge_mask & (~next_same), p_idx, num_pts - 1),
      reverse=True,
  )
  ps_b = poly_start[best_idx]
  pe_b = poly_end[best_idx]
  prev_wrap_idx = jnp.maximum(0, pe_b - 1)
  closed_b = (
      (best_idx == ps_b)
      & (pe_b > ps_b + 1)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, prev_wrap_idx)
      & ((p0x[pe_b] - p0x[ps_b]) ** 2 + (p0y[pe_b] - p0y[ps_b]) ** 2 < 1e-8)
  )
  ps_e = poly_start[end_v]
  pe_e = poly_end[end_v]
  next_wrap_idx = jnp.minimum(num_pts - 2, ps_e)
  closed_e = (
      (end_v == pe_e)
      & (pe_e > ps_e + 1)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, next_wrap_idx)
      & ((p0x[pe_e] - p0x[ps_e]) ** 2 + (p0y[pe_e] - p0y[ps_e]) ** 2 < 1e-8)
  )
  return (
      jnp.where(need_prev_wrap & closed_b, prev_wrap_idx, prev_cont),
      has_prev_cont | (need_prev_wrap & closed_b),
      jnp.where(need_next_wrap & closed_e, next_wrap_idx, end_v),
      has_next_cont | (need_next_wrap & closed_e),
  )


def _argmin_math_1d(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z_raw: jax.Array,
    edge_mask: jax.Array,
    ids: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Fused segment/isolated-vertex squared-distance argmin for 1D ``(P,)``."""
  p0x_a = p0x[:-1]
  p0y_a = p0y[:-1]
  p0z_a = p0z_raw[:-1] * z_stretch
  em_a = edge_mask[:-1]
  pair_valid = em_a & edge_mask[1:] & (ids[:-1] == ids[1:])
  sx = jnp.where(pair_valid, p0x[1:] - p0x_a, 0.0)
  sy = jnp.where(pair_valid, p0y[1:] - p0y_a, 0.0)
  seg_xy_len_sq = sx * sx + sy * sy
  seg_valid = pair_valid & (seg_xy_len_sq > geometry.EPS)
  sx = jnp.where(seg_valid, sx, 0.0)
  sy = jnp.where(seg_valid, sy, 0.0)
  sz = jnp.where(seg_valid, p0z_raw[1:] * z_stretch - p0z_a, 0.0)
  prev_seg_valid = jnp.concatenate([jnp.array([False]), seg_valid[:-1]])
  cand_valid = seg_valid | (em_a & (~prev_seg_valid))
  seg_s_len_sq = seg_xy_len_sq + sz * sz
  inv_len_sq = jnp.where(
      seg_valid, 1.0 / jnp.where(seg_valid, seg_s_len_sq, 1.0), 0.0
  )
  # Single-pass 4-corner fused segment reduction for SDC-style 4-corner queries:
  # evaluates segment geometry (sx, sy, sz, cand_valid, inv_len_sq) ONCE per
  # roadgraph segment instead of 4x, cutting math_exact compute and temp VRAM.
  if qx.shape[0] == 4 and not _ck._has_ad_tracer(
      (qx, qy, qz, p0x, p0y, p0z_raw)
  ):
    idx_i = jnp.arange(p0x_a.shape[0], dtype=jnp.int32)
    ops = []
    for c in range(4):
      rx = qx[c] - p0x_a
      ry = qy[c] - p0y_a
      rz = qz[c] - p0z_a
      t = jnp.clip((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0, 1.0)
      dx = rx - t * sx
      dy = ry - t * sy
      dz = rz - t * sz
      sq = jnp.where(cand_valid, dx * dx + dy * dy + dz * dz, jnp.inf)
      sq = jnp.where(jnp.isnan(sq), jnp.asarray(-jnp.inf, dtype=sq.dtype), sq)
      ops.extend((sq, idx_i))
    init = (
        jnp.asarray(jnp.inf, dtype=ops[0].dtype),
        jnp.int32(jnp.iinfo(jnp.int32).max),
    ) * 4
    res = jax.lax.reduce(
        tuple(ops), init, _argmin_4way_reducer, dimensions=(0,)
    )
    return jnp.stack([res[2 * c + 1] for c in range(4)], axis=0)

  # Prevent XLA from fusing 1D segment precomputation into the (Q, P-1) loop
  # and recomputing it Q times when Q > 16.
  if qx.shape[0] > 16:
    p0z_a, sx, sy, sz, cand_valid, inv_len_sq = jax.lax.optimization_barrier(
        (p0z_a, sx, sy, sz, cand_valid, inv_len_sq)
    )

  rx = qx[:, jnp.newaxis] - p0x_a[jnp.newaxis, :]
  ry = qy[:, jnp.newaxis] - p0y_a[jnp.newaxis, :]
  rz = qz[:, jnp.newaxis] - p0z_a[jnp.newaxis, :]
  t = jnp.clip(
      (
          rx * sx[jnp.newaxis, :]
          + ry * sy[jnp.newaxis, :]
          + rz * sz[jnp.newaxis, :]
      )
      * inv_len_sq[jnp.newaxis, :],
      0.0,
      1.0,
  )
  dx = rx - t * sx[jnp.newaxis, :]
  dy = ry - t * sy[jnp.newaxis, :]
  dz = rz - t * sz[jnp.newaxis, :]
  cand_sq_dist = jnp.where(
      cand_valid[jnp.newaxis, :], dx * dx + dy * dy + dz * dz, jnp.inf
  )
  return jnp.argmin(cand_sq_dist, axis=-1).astype(jnp.int32)


def _signed_dist_block_math_exact(
    qx: jax.Array,
    qy: jax.Array,
    qz_raw: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z_raw: jax.Array,
    edge_mask: jax.Array,
    dir_x: jax.Array,
    dir_y: jax.Array,
    ids: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Continuous point-to-road-edge-segment signed distance for ``(Q,)``."""
  num_pts = p0x.shape[0]
  if num_pts <= 1:
    return _signed_dist_block_algo_exact(
        qx, qy, qz_raw, p0x, p0y, p0z_raw, edge_mask, dir_x, dir_y, ids, z_stretch
    )

  qz = qz_raw * z_stretch
  use_win = qx.shape[0] > 16 and num_pts > _ROAD_EDGE_WINDOW_SIZE
  if use_win:
    has_edge, pad_first, span_len = _edge_span_1d(edge_mask)

    def _run_win_math(width: int):
      start = jnp.where(
          has_edge,
          jnp.minimum(pad_first, num_pts - width),
          jnp.int32(0),
      )
      wx = jax.lax.dynamic_slice_in_dim(p0x, start, width, 0)
      wy = jax.lax.dynamic_slice_in_dim(p0y, start, width, 0)
      wz = jax.lax.dynamic_slice_in_dim(p0z_raw, start, width, 0)
      wem = jax.lax.dynamic_slice_in_dim(edge_mask, start, width, 0)
      wids = jax.lax.dynamic_slice_in_dim(ids, start, width, 0)
      idx = _argmin_math_1d(qx, qy, qz, wx, wy, wz, wem, wids, z_stretch) + start
      return jnp.where(edge_mask[idx], idx, jnp.int32(0))

    def _full_math():
      return _argmin_math_1d(
          qx, qy, qz, p0x, p0y, p0z_raw, edge_mask, ids, z_stretch
      )

    if num_pts > _ROAD_EDGE_WINDOW_LARGE:
      best_idx = jax.lax.cond(
          span_len <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win_math(_ROAD_EDGE_WINDOW_SIZE),
          lambda: jax.lax.cond(
              span_len <= (_ROAD_EDGE_WINDOW_LARGE - 1),
              lambda: _run_win_math(_ROAD_EDGE_WINDOW_LARGE),
              _full_math,
          ),
      )
    else:
      best_idx = jax.lax.cond(
          span_len <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win_math(_ROAD_EDGE_WINDOW_SIZE),
          _full_math,
      )
  else:
    best_idx = _argmin_math_1d(
        qx, qy, qz, p0x, p0y, p0z_raw, edge_mask, ids, z_stretch
    )

  # Gather the 4 adjacent vertex indices once (prev_cont, best_idx, idx1_b,
  # next_end) so winner, previous-contiguous, and next-contiguous segment
  # properties & right-hand normals reuse the exact same gathers without
  # recomputing _seg_vec_and_valid 6 times.
  prev_cont = jnp.maximum(0, best_idx - 1)
  idx1_b = jnp.minimum(best_idx + 1, num_pts - 1)
  next_end = jnp.minimum(idx1_b + 1, num_pts - 1)

  px_b = p0x[best_idx]
  py_b = p0y[best_idx]
  pz_b = p0z_raw[best_idx] * z_stretch
  em_b = edge_mask[best_idx]
  id_b = ids[best_idx]

  px_1 = p0x[idx1_b]
  py_1 = p0y[idx1_b]
  pz_1 = p0z_raw[idx1_b] * z_stretch
  em_1 = edge_mask[idx1_b]
  id_1 = ids[idx1_b]

  px_p = p0x[prev_cont]
  py_p = p0y[prev_cont]
  em_p = edge_mask[prev_cont]
  id_p = ids[prev_cont]

  px_n = p0x[next_end]
  py_n = p0y[next_end]
  em_n = edge_mask[next_end]
  id_n = ids[next_end]

  nl_b = best_idx < (num_pts - 1)
  pair_b = nl_b & em_b & em_1 & (id_b == id_1)
  sx_b = jnp.where(pair_b, px_1 - px_b, 0.0)
  sy_b = jnp.where(pair_b, py_1 - py_b, 0.0)
  xy_sq_b = sx_b * sx_b + sy_b * sy_b
  is_seg_winner = pair_b & (xy_sq_b > geometry.EPS)
  sx_b = jnp.where(is_seg_winner, sx_b, 0.0)
  sy_b = jnp.where(is_seg_winner, sy_b, 0.0)
  sz_b = jnp.where(is_seg_winner, pz_1 - pz_b, 0.0)
  s_sq_b = xy_sq_b + sz_b * sz_b
  inv_b = jnp.where(
      is_seg_winner, 1.0 / jnp.where(is_seg_winner, s_sq_b, 1.0), 0.0
  )

  # Reuse relative vector (qx - px_b) to avoid FP32 catastrophic cancellation
  # at large global coordinates (1e4-1e6 m) and skip extra gathers.
  rx_b = qx - px_b
  ry_b = qy - py_b
  rz_b = qz - pz_b
  best_t = jnp.clip(
      (rx_b * sx_b + ry_b * sy_b + rz_b * sz_b) * inv_b,
      0.0,
      1.0,
  )
  vx = rx_b - best_t * sx_b
  vy = ry_b - best_t * sy_b
  vz = rz_b - best_t * sz_b

  # Previous contiguous segment [prev_cont, best_idx] validity (also serves as
  # prev_b_sv for isolated-vertex validity since prev_cont + 1 == best_idx).
  has_prev_idx = best_idx > 0
  prev_same_id = has_prev_idx & em_p & (id_p == id_b)
  sx_p = jnp.where(prev_same_id & em_b, px_b - px_p, 0.0)
  sy_p = jnp.where(prev_same_id & em_b, py_b - py_p, 0.0)
  xy_sq_p = sx_p * sx_p + sy_p * sy_p
  has_prev_cont = prev_same_id & em_b & (xy_sq_p > geometry.EPS)

  # O(Q) check of final vertex P-1 if it is an isolated valid road edge.
  best_is_valid = is_seg_winner | (em_b & (~has_prev_cont))
  best_sq = jnp.where(best_is_valid, vx * vx + vy * vy + vz * vz, jnp.inf)
  last_pair = edge_mask[-2] & edge_mask[-1] & (ids[-2] == ids[-1])
  lsx = jnp.where(last_pair, p0x[-1] - p0x[-2], 0.0)
  lsy = jnp.where(last_pair, p0y[-1] - p0y[-2], 0.0)
  last_sv = last_pair & (lsx * lsx + lsy * lsy > geometry.EPS)
  last_iso = edge_mask[-1] & (~last_sv)
  vlx = qx - p0x[-1]
  vly = qy - p0y[-1]
  vlz = qz - p0z_raw[-1] * z_stretch
  last_sq = jnp.where(last_iso, vlx * vlx + vly * vly + vlz * vlz, jnp.inf)
  take_last = (
      last_iso & (~jnp.isnan(best_sq)) & (jnp.isnan(last_sq) | (last_sq < best_sq))
  )
  best_idx_final = jnp.where(take_last, jnp.int32(num_pts - 1), best_idx)
  is_seg_winner = jnp.where(take_last, False, is_seg_winner)
  vx = jnp.where(take_last, vlx, vx)
  vy = jnp.where(take_last, vly, vy)

  # Outward right-hand unit normals for winner & contiguous neighbors in O(Q):
  # n = (t_y, -t_x); in Waymax's convention (q - p) . n = (q - p) x t > 0 is off-road (+).
  inv_l_cur = jax.lax.rsqrt(jnp.maximum(xy_sq_b, geometry.EPS))
  nx_cur = sy_b * inv_l_cur
  ny_cur = -sx_b * inv_l_cur

  inv_l_p = jax.lax.rsqrt(jnp.maximum(xy_sq_p, geometry.EPS))
  nx_prev_c = sy_p * inv_l_p
  ny_prev_c = -sx_p * inv_l_p

  nl_n = idx1_b < (num_pts - 1)
  sx_n = jnp.where(nl_n, px_n - px_1, 0.0)
  sy_n = jnp.where(nl_n, py_n - py_1, 0.0)
  xy_sq_n = sx_n * sx_n + sy_n * sy_n
  next_is_same = nl_n & em_n & (id_n == id_1)
  has_next_cont = next_is_same & em_1 & (id_1 == id_b) & (xy_sq_n > geometry.EPS)
  inv_l_n = jax.lax.rsqrt(jnp.maximum(xy_sq_n, geometry.EPS))
  nx_next_c = sy_n * inv_l_n
  ny_next_c = -sx_n * inv_l_n

  # Fast O(Q) interior shared-vertex adjacency check; closed-polygon wrap lookup
  # only triggers when a winner lies at a true polyline start/end boundary.
  at_start_v = is_seg_winner & (best_t <= 1e-6)
  at_end_v = is_seg_winner & (best_t >= 1.0 - 1e-6)
  need_prev_ring = at_start_v & (~has_prev_cont) & em_b & (~prev_same_id)
  need_next_ring = at_end_v & (~has_next_cont) & em_1 & (~next_is_same)

  if qx.shape[0] <= 16:
    _wrap_fn = _resolve_ring_wraps_small_q
  else:
    _wrap_fn = _resolve_ring_wraps_large_q

  def _unit_normal_at_1d(idx: jax.Array):
    nl = idx < (num_pts - 1)
    idx1 = jnp.minimum(idx + 1, num_pts - 1)
    tx = jnp.where(nl, p0x[idx1] - p0x[idx], 0.0)
    ty = jnp.where(nl, p0y[idx1] - p0y[idx], 0.0)
    xy_sq = tx * tx + ty * ty
    sv = (
        nl
        & edge_mask[idx]
        & edge_mask[idx1]
        & (ids[idx] == ids[idx1])
        & (xy_sq > geometry.EPS)
    )
    inv_l = jax.lax.rsqrt(jnp.maximum(xy_sq, geometry.EPS))
    return ty * inv_l, -tx * inv_l, sv

  def _resolve_1d_wraps():
    ps, hp, ns, hn = _wrap_fn(
        p0x,
        p0y,
        edge_mask,
        ids,
        best_idx,
        idx1_b,
        prev_cont,
        has_prev_cont,
        has_next_cont,
        need_prev_ring,
        need_next_ring,
    )
    nx_pw, ny_pw, sv_pw = _unit_normal_at_1d(ps)
    nx_nw, ny_nw, sv_nw = _unit_normal_at_1d(ns)
    use_pw = hp & (~has_prev_cont) & sv_pw
    use_nw = hn & (~has_next_cont) & sv_nw
    return (
        jnp.where(use_pw, nx_pw, nx_prev_c),
        jnp.where(use_pw, ny_pw, ny_prev_c),
        has_prev_cont | use_pw,
        jnp.where(use_nw, nx_nw, nx_next_c),
        jnp.where(use_nw, ny_nw, ny_next_c),
        has_next_cont | use_nw,
    )

  if qx.shape[0] <= 16:
    nx_prev, ny_prev, prev_ok, nx_next, ny_next, next_ok = _resolve_1d_wraps()
  else:
    nx_prev, ny_prev, prev_ok, nx_next, ny_next, next_ok = jax.lax.cond(
        jnp.any(need_prev_ring | need_next_ring),
        _resolve_1d_wraps,
        lambda: (
            nx_prev_c,
            ny_prev_c,
            has_prev_cont,
            nx_next_c,
            ny_next_c,
            has_next_cont,
        ),
    )

  # Angle-weighted vertex pseudonormal (n_prev + n_cur) at shared vertices
  # (Baerentzen & Aanaes 2005): exact sign across all convex & concave corners.
  has_prev = at_start_v & prev_ok
  nx_sum_p = nx_cur + nx_prev
  ny_sum_p = ny_cur + ny_prev
  use_prev_sum = has_prev & (nx_sum_p * nx_sum_p + ny_sum_p * ny_sum_p > 1e-10)
  nx_eff = jnp.where(use_prev_sum, nx_sum_p, nx_cur)
  ny_eff = jnp.where(use_prev_sum, ny_sum_p, ny_cur)

  has_next = at_end_v & next_ok
  nx_sum_n = nx_cur + nx_next
  ny_sum_n = ny_cur + ny_next
  use_next_sum = has_next & (nx_sum_n * nx_sum_n + ny_sum_n * ny_sum_n > 1e-10)
  nx_eff = jnp.where(use_next_sum, nx_sum_n, nx_eff)
  ny_eff = jnp.where(use_next_sum, ny_sum_n, ny_eff)

  # For isolated single-point road edges (or empty roadgraph where best_idx=0),
  # use stored point tangent dir_xy -> n = (dy, -dx), matching algo_exact fallback
  # in a single fused pass without a vmap-divergent lax.cond second sweep.
  nx_final = jnp.where(is_seg_winner, nx_eff, dir_y[best_idx_final])
  ny_final = jnp.where(is_seg_winner, ny_eff, -dir_x[best_idx_final])

  signed_dot = vx * nx_final + vy * ny_final
  dist_2d = jnp.sqrt(vx * vx + vy * vy)
  return dist_2d * jnp.sign(signed_dot)


def _argmin_math_batched(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z_raw: jax.Array,
    edge_mask: jax.Array,
    ids: jax.Array,
    z_stretch: float,
) -> jax.Array:
  """Fused segment/isolated-vertex squared-distance argmin for ``(B, P)``."""
  batch_size, num_q = qx.shape
  p0x_a = p0x[:, :-1]
  p0y_a = p0y[:, :-1]
  p0z_a = p0z_raw[:, :-1] * z_stretch
  em_a = edge_mask[:, :-1]
  pair_valid = em_a & edge_mask[:, 1:] & (ids[:, :-1] == ids[:, 1:])
  sx = jnp.where(pair_valid, p0x[:, 1:] - p0x_a, 0.0)
  sy = jnp.where(pair_valid, p0y[:, 1:] - p0y_a, 0.0)
  seg_xy_len_sq = sx * sx + sy * sy
  seg_valid = pair_valid & (seg_xy_len_sq > geometry.EPS)
  sx = jnp.where(seg_valid, sx, 0.0)
  sy = jnp.where(seg_valid, sy, 0.0)
  sz = jnp.where(seg_valid, p0z_raw[:, 1:] * z_stretch - p0z_a, 0.0)
  prev_seg_valid = jnp.concatenate(
      [jnp.zeros((batch_size, 1), dtype=jnp.bool_), seg_valid[:, :-1]], axis=-1
  )
  cand_valid = seg_valid | (em_a & (~prev_seg_valid))
  seg_s_len_sq = seg_xy_len_sq + sz * sz
  inv_len_sq = jnp.where(
      seg_valid, 1.0 / jnp.where(seg_valid, seg_s_len_sq, 1.0), 0.0
  )
  # Single-pass 4-corner fused segment reduction for SDC-style 4-corner queries:
  # evaluates segment geometry ONCE per segment across all 4 corners (2.3x faster
  # and ~30% less XLA temp VRAM on RTX 4090 with 100% bit-exact argmin parity).
  if num_q == 4 and not _ck._has_ad_tracer((qx, qy, qz, p0x, p0y, p0z_raw)):
    idx_i = jnp.broadcast_to(
        jnp.arange(p0x_a.shape[1], dtype=jnp.int32)[jnp.newaxis, :],
        p0x_a.shape,
    )
    ops = []
    for c in range(4):
      rx = qx[:, c : c + 1] - p0x_a
      ry = qy[:, c : c + 1] - p0y_a
      rz = qz[:, c : c + 1] - p0z_a
      t = jnp.clip((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0, 1.0)
      dx = rx - t * sx
      dy = ry - t * sy
      dz = rz - t * sz
      sq = jnp.where(cand_valid, dx * dx + dy * dy + dz * dz, jnp.inf)
      sq = jnp.where(jnp.isnan(sq), jnp.asarray(-jnp.inf, dtype=sq.dtype), sq)
      ops.extend((sq, idx_i))
    init = (
        jnp.asarray(jnp.inf, dtype=ops[0].dtype),
        jnp.int32(jnp.iinfo(jnp.int32).max),
    ) * 4
    res = jax.lax.reduce(
        tuple(ops), init, _argmin_4way_reducer, dimensions=(1,)
    )
    return jnp.stack([res[2 * c + 1] for c in range(4)], axis=-1)

  # Prevent XLA from fusing (B, P-1) segment precomputation into the (B, Q, P-1)
  # argmin loop and recomputing it Q times (128x-512x) on CPU.
  if num_q > 16:
    p0z_a, sx, sy, sz, cand_valid, inv_len_sq = jax.lax.optimization_barrier(
        (p0z_a, sx, sy, sz, cand_valid, inv_len_sq)
    )

  rx = qx[:, :, jnp.newaxis] - p0x_a[:, jnp.newaxis, :]
  ry = qy[:, :, jnp.newaxis] - p0y_a[:, jnp.newaxis, :]
  rz = qz[:, :, jnp.newaxis] - p0z_a[:, jnp.newaxis, :]
  t = jnp.clip(
      (
          rx * sx[:, jnp.newaxis, :]
          + ry * sy[:, jnp.newaxis, :]
          + rz * sz[:, jnp.newaxis, :]
      )
      * inv_len_sq[:, jnp.newaxis, :],
      0.0,
      1.0,
  )
  dx = rx - t * sx[:, jnp.newaxis, :]
  dy = ry - t * sy[:, jnp.newaxis, :]
  dz = rz - t * sz[:, jnp.newaxis, :]
  cand_sq_dist = jnp.where(
      cand_valid[:, jnp.newaxis, :], dx * dx + dy * dy + dz * dz, jnp.inf
  )
  return jnp.argmin(cand_sq_dist, axis=-1).astype(jnp.int32)


def _signed_dist_batched_math_exact(
    qx: jax.Array,
    qy: jax.Array,
    qz_raw: jax.Array,
    p0x: jax.Array,
    p0y: jax.Array,
    p0z_raw: jax.Array,
    edge_mask: jax.Array,
    dir_x: jax.Array,
    dir_y: jax.Array,
    ids: jax.Array,
    z_stretch: float,
    *,
    rg_types: jax.Array | None = None,
    rg_valid: jax.Array | None = None,
) -> jax.Array:
  """Batch-native math_exact signed distance ``(B, Q)`` with batch-level wrap skip."""
  batch_size, num_q = qx.shape
  num_pts = p0x.shape[1]
  qz = qz_raw * z_stretch
  b_idx = jnp.arange(batch_size)[:, jnp.newaxis]
  if (
      rg_types is not None
      and rg_valid is not None
      and num_pts > 1
      and ids.dtype == jnp.int32
      and rg_types.dtype == jnp.int32
      and all(
          a.dtype == jnp.float32
          for a in (qx, qy, qz, p0x, p0y, p0z_raw, dir_x, dir_y)
      )
      and _ck.can_use_cuda_ffi(qx, qy, qz, p0x, p0y, p0z_raw, dir_x, dir_y)
  ):
    best_idx = _ck.argmin_math_cuda(
        qx, qy, qz, p0x, p0y, p0z_raw, ids, rg_types, rg_valid, z_stretch
    )
  elif num_pts > _ROAD_EDGE_WINDOW_SIZE:
    has_edge, pad_first, max_span = _edge_span_batched(edge_mask)

    def _run_win_math(width: int):
      start = jnp.where(
          has_edge,
          jnp.minimum(pad_first, num_pts - width),
          jnp.int32(0),
      )
      idx = (
          _argmin_math_batched(
              qx,
              qy,
              qz,
              _slice_win_batched(start, p0x, width),
              _slice_win_batched(start, p0y, width),
              _slice_win_batched(start, p0z_raw, width),
              _slice_win_batched(start, edge_mask, width),
              _slice_win_batched(start, ids, width),
              z_stretch,
          )
          + start[:, jnp.newaxis]
      )
      return jnp.where(edge_mask[b_idx, idx], idx, jnp.int32(0))

    def _full_math():
      return _argmin_math_batched(
          qx, qy, qz, p0x, p0y, p0z_raw, edge_mask, ids, z_stretch
      )

    if num_pts > _ROAD_EDGE_WINDOW_LARGE:
      best_idx = jax.lax.cond(
          max_span <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win_math(_ROAD_EDGE_WINDOW_SIZE),
          lambda: jax.lax.cond(
              max_span <= (_ROAD_EDGE_WINDOW_LARGE - 1),
              lambda: _run_win_math(_ROAD_EDGE_WINDOW_LARGE),
              _full_math,
          ),
      )
    else:
      best_idx = jax.lax.cond(
          max_span <= (_ROAD_EDGE_WINDOW_SIZE - 1),
          lambda: _run_win_math(_ROAD_EDGE_WINDOW_SIZE),
          _full_math,
      )
  else:
    best_idx = _argmin_math_batched(
        qx, qy, qz, p0x, p0y, p0z_raw, edge_mask, ids, z_stretch
    )

  # Gather the 4 adjacent vertex indices once (prev_cont, best_idx, idx1_b,
  # next_end) so winner, previous-contiguous, and next-contiguous segment
  # properties & right-hand normals reuse the same gathers without repeating
  # _seg_vec_and_valid 6 times.
  prev_cont = jnp.maximum(0, best_idx - 1)
  idx1_b = jnp.minimum(best_idx + 1, num_pts - 1)
  next_end = jnp.minimum(idx1_b + 1, num_pts - 1)

  px_b = p0x[b_idx, best_idx]
  py_b = p0y[b_idx, best_idx]
  pz_b = p0z_raw[b_idx, best_idx] * z_stretch
  em_b = edge_mask[b_idx, best_idx]
  id_b = ids[b_idx, best_idx]

  px_1 = p0x[b_idx, idx1_b]
  py_1 = p0y[b_idx, idx1_b]
  pz_1 = p0z_raw[b_idx, idx1_b] * z_stretch
  em_1 = edge_mask[b_idx, idx1_b]
  id_1 = ids[b_idx, idx1_b]

  px_p = p0x[b_idx, prev_cont]
  py_p = p0y[b_idx, prev_cont]
  em_p = edge_mask[b_idx, prev_cont]
  id_p = ids[b_idx, prev_cont]

  px_n = p0x[b_idx, next_end]
  py_n = p0y[b_idx, next_end]
  em_n = edge_mask[b_idx, next_end]
  id_n = ids[b_idx, next_end]

  nl_b = best_idx < (num_pts - 1)
  pair_b = nl_b & em_b & em_1 & (id_b == id_1)
  sx_b = jnp.where(pair_b, px_1 - px_b, 0.0)
  sy_b = jnp.where(pair_b, py_1 - py_b, 0.0)
  xy_sq_b = sx_b * sx_b + sy_b * sy_b
  is_seg_winner = pair_b & (xy_sq_b > geometry.EPS)
  sx_b = jnp.where(is_seg_winner, sx_b, 0.0)
  sy_b = jnp.where(is_seg_winner, sy_b, 0.0)
  sz_b = jnp.where(is_seg_winner, pz_1 - pz_b, 0.0)
  s_sq_b = xy_sq_b + sz_b * sz_b
  inv_b = jnp.where(
      is_seg_winner, 1.0 / jnp.where(is_seg_winner, s_sq_b, 1.0), 0.0
  )

  rx_b = qx - px_b
  ry_b = qy - py_b
  rz_b = qz - pz_b
  best_t = jnp.clip(
      (rx_b * sx_b + ry_b * sy_b + rz_b * sz_b) * inv_b,
      0.0,
      1.0,
  )
  vx = rx_b - best_t * sx_b
  vy = ry_b - best_t * sy_b
  vz = rz_b - best_t * sz_b

  # Previous contiguous segment [prev_cont, best_idx] validity (also serves as
  # prev_b_sv for isolated-vertex validity since prev_cont + 1 == best_idx).
  has_prev_idx = best_idx > 0
  prev_same_id = has_prev_idx & em_p & (id_p == id_b)
  sx_p = jnp.where(prev_same_id & em_b, px_b - px_p, 0.0)
  sy_p = jnp.where(prev_same_id & em_b, py_b - py_p, 0.0)
  xy_sq_p = sx_p * sx_p + sy_p * sy_p
  has_prev_cont = prev_same_id & em_b & (xy_sq_p > geometry.EPS)

  # O(B*Q) check of final vertex P-1 if it is an isolated valid road edge.
  best_is_valid = is_seg_winner | (em_b & (~has_prev_cont))
  best_sq = jnp.where(best_is_valid, vx * vx + vy * vy + vz * vz, jnp.inf)
  last_pair = edge_mask[:, -2] & edge_mask[:, -1] & (ids[:, -2] == ids[:, -1])
  lsx = jnp.where(last_pair, p0x[:, -1] - p0x[:, -2], 0.0)
  lsy = jnp.where(last_pair, p0y[:, -1] - p0y[:, -2], 0.0)
  last_sv = last_pair & (lsx * lsx + lsy * lsy > geometry.EPS)
  last_iso = (edge_mask[:, -1] & (~last_sv))[:, jnp.newaxis]
  vlx = qx - p0x[:, -1:]
  vly = qy - p0y[:, -1:]
  vlz = qz - p0z_raw[:, -1:] * z_stretch
  last_sq = jnp.where(last_iso, vlx * vlx + vly * vly + vlz * vlz, jnp.inf)
  take_last = (
      last_iso & (~jnp.isnan(best_sq)) & (jnp.isnan(last_sq) | (last_sq < best_sq))
  )
  best_idx_final = jnp.where(take_last, jnp.int32(num_pts - 1), best_idx)
  is_seg_winner = jnp.where(take_last, False, is_seg_winner)
  vx = jnp.where(take_last, vlx, vx)
  vy = jnp.where(take_last, vly, vy)

  inv_l_cur = jax.lax.rsqrt(jnp.maximum(xy_sq_b, geometry.EPS))
  nx_cur = sy_b * inv_l_cur
  ny_cur = -sx_b * inv_l_cur

  inv_l_p = jax.lax.rsqrt(jnp.maximum(xy_sq_p, geometry.EPS))
  nx_prev_c = sy_p * inv_l_p
  ny_prev_c = -sx_p * inv_l_p

  nl_n = idx1_b < (num_pts - 1)
  sx_n = jnp.where(nl_n, px_n - px_1, 0.0)
  sy_n = jnp.where(nl_n, py_n - py_1, 0.0)
  xy_sq_n = sx_n * sx_n + sy_n * sy_n
  next_is_same = nl_n & em_n & (id_n == id_1)
  has_next_cont = next_is_same & em_1 & (id_1 == id_b) & (xy_sq_n > geometry.EPS)
  inv_l_n = jax.lax.rsqrt(jnp.maximum(xy_sq_n, geometry.EPS))
  nx_next_c = sy_n * inv_l_n
  ny_next_c = -sx_n * inv_l_n

  at_start_v = is_seg_winner & (best_t <= 1e-6)
  at_end_v = is_seg_winner & (best_t >= 1.0 - 1e-6)

  # O(B*Q) check whether any winner actually lies at a true polyline boundary;
  # skips the entire closed-ring wrap pass when no corner hits a ring endpoint.
  need_prev_ring = at_start_v & (~has_prev_cont) & em_b & (~prev_same_id)
  need_next_ring = at_end_v & (~has_next_cont) & em_1 & (~next_is_same)

  _wrap_vmap = jax.vmap(
      _resolve_ring_wraps_small_q
      if num_q <= 16
      else _resolve_ring_wraps_large_q
  )

  def _unit_normal_at_batched(idx: jax.Array):
    nl = idx < (num_pts - 1)
    idx1 = jnp.minimum(idx + 1, num_pts - 1)
    tx = jnp.where(nl, p0x[b_idx, idx1] - p0x[b_idx, idx], 0.0)
    ty = jnp.where(nl, p0y[b_idx, idx1] - p0y[b_idx, idx], 0.0)
    xy_sq = tx * tx + ty * ty
    sv = (
        nl
        & edge_mask[b_idx, idx]
        & edge_mask[b_idx, idx1]
        & (ids[b_idx, idx] == ids[b_idx, idx1])
        & (xy_sq > geometry.EPS)
    )
    inv_l = jax.lax.rsqrt(jnp.maximum(xy_sq, geometry.EPS))
    return ty * inv_l, -tx * inv_l, sv

  def _resolve_batch_wraps():
    ps, hp, ns, hn = _wrap_vmap(
        p0x,
        p0y,
        edge_mask,
        ids,
        best_idx,
        idx1_b,
        prev_cont,
        has_prev_cont,
        has_next_cont,
        need_prev_ring,
        need_next_ring,
    )
    nx_pw, ny_pw, sv_pw = _unit_normal_at_batched(ps)
    nx_nw, ny_nw, sv_nw = _unit_normal_at_batched(ns)
    use_pw = hp & (~has_prev_cont) & sv_pw
    use_nw = hn & (~has_next_cont) & sv_nw
    return (
        jnp.where(use_pw, nx_pw, nx_prev_c),
        jnp.where(use_pw, ny_pw, ny_prev_c),
        has_prev_cont | use_pw,
        jnp.where(use_nw, nx_nw, nx_next_c),
        jnp.where(use_nw, ny_nw, ny_next_c),
        has_next_cont | use_nw,
    )

  nx_prev, ny_prev, prev_ok, nx_next, ny_next, next_ok = jax.lax.cond(
      jnp.any(need_prev_ring | need_next_ring),
      _resolve_batch_wraps,
      lambda: (
          nx_prev_c,
          ny_prev_c,
          has_prev_cont,
          nx_next_c,
          ny_next_c,
          has_next_cont,
      ),
  )

  has_prev = at_start_v & prev_ok
  nx_sum_p = nx_cur + nx_prev
  ny_sum_p = ny_cur + ny_prev
  use_prev_sum = has_prev & (nx_sum_p * nx_sum_p + ny_sum_p * ny_sum_p > 1e-10)
  nx_eff = jnp.where(use_prev_sum, nx_sum_p, nx_cur)
  ny_eff = jnp.where(use_prev_sum, ny_sum_p, ny_cur)

  has_next = at_end_v & next_ok
  nx_sum_n = nx_cur + nx_next
  ny_sum_n = ny_cur + ny_next
  use_next_sum = has_next & (nx_sum_n * nx_sum_n + ny_sum_n * ny_sum_n > 1e-10)
  nx_eff = jnp.where(use_next_sum, nx_sum_n, nx_eff)
  ny_eff = jnp.where(use_next_sum, ny_sum_n, ny_eff)

  nx_final = jnp.where(is_seg_winner, nx_eff, dir_y[b_idx, best_idx_final])
  ny_final = jnp.where(is_seg_winner, ny_eff, -dir_x[b_idx, best_idx_final])

  signed_dot = vx * nx_final + vy * ny_final
  dist_2d = jnp.sqrt(vx * vx + vy * vy)
  return dist_2d * jnp.sign(signed_dot)


def compute_signed_distance_to_nearest_road_edge_point(
    query_points: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    z_stretch: float = 2.0,
) -> jax.Array:
  """Computes the signed distance from a set of queries to roadgraph points."""
  p0x = roadgraph_points.x
  p0y = roadgraph_points.y
  p0z = roadgraph_points.z
  dir_x = roadgraph_points.dir_x
  dir_y = roadgraph_points.dir_y
  ids = roadgraph_points.ids
  is_road_edge = datatypes.is_road_edge(roadgraph_points.types)
  edge_mask = roadgraph_points.valid & is_road_edge

  block_fn = (
      _signed_dist_block_math_exact
      if _mode.is_math_exact()
      else _signed_dist_block_algo_exact
  )

  # Handle arbitrary prefix dimensions cleanly while tiling large query sets
  # (e.g. 512 agent corners x 30,000 roadgraph points) to slash peak GPU VRAM.
  orig_shape = query_points.shape[:-1]
  flat_q = query_points.reshape(-1, 3)
  num_q = flat_q.shape[0]

  if (
      not _mode.is_math_exact()
      and p0x.shape[-1] > 0
      and ids.dtype == jnp.int32
      and roadgraph_points.types.dtype == jnp.int32
      and all(
          a.dtype == jnp.float32
          for a in (flat_q, p0x, p0y, p0z, dir_x, dir_y)
      )
      and _ck.can_use_cuda_ffi(flat_q, p0x, p0y, p0z, dir_x, dir_y)
  ):
    out = _ck.offroad_algo_cuda(
        flat_q[:, 0],
        flat_q[:, 1],
        flat_q[:, 2],
        p0x,
        p0y,
        p0z,
        dir_x,
        dir_y,
        ids,
        roadgraph_points.types,
        roadgraph_points.valid,
        z_stretch,
    )
    return out.reshape(orig_shape)

  if num_q <= _QUERY_TILE_SIZE:
    out = block_fn(
        flat_q[:, 0],
        flat_q[:, 1],
        flat_q[:, 2],
        p0x,
        p0y,
        p0z,
        edge_mask,
        dir_x,
        dir_y,
        ids,
        z_stretch,
    )
  else:
    pad = (-num_q) % _QUERY_TILE_SIZE
    if pad > 0:
      flat_q_pad = jnp.pad(flat_q, ((0, pad), (0, 0)), mode='edge')
    else:
      flat_q_pad = flat_q
    tiles = flat_q_pad.reshape(-1, _QUERY_TILE_SIZE, 3)

    def _scan_tile(_, q_tile):
      return None, block_fn(
          q_tile[:, 0],
          q_tile[:, 1],
          q_tile[:, 2],
          p0x,
          p0y,
          p0z,
          edge_mask,
          dir_x,
          dir_y,
          ids,
          z_stretch,
      )

    _, out_tiles = jax.lax.scan(_scan_tile, None, tiles)
    out = out_tiles.reshape(-1)[:num_q]

  return out.reshape(orig_shape)

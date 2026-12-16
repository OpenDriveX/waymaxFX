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

from waymax import datatypes
from waymax import mode as _mode
from waymax.metrics import abstract_metric
from waymax.utils import geometry

# Maximum queries per chunk in multi-agent offroad distance calculation.
# Scalar-component squared distance fuses directly into argmin on GPU without
# materializing (Q, P, 3) intermediates; 512 handles standard 128-agent (4-corner)
# WOMD scenes in a single fused launch while bounding VRAM for larger query sets.
_QUERY_TILE_SIZE = 512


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
    if _mode.is_math_exact():
      # Continuous point-to-polyline distance across all valid SDC paths.
      num_paths = sdc_paths.num_paths
      qx = jnp.broadcast_to(sdc_x[..., jnp.newaxis], sdc_x.shape + (num_paths,))
      qy = jnp.broadcast_to(sdc_y[..., jnp.newaxis], sdc_y.shape + (num_paths,))
      min_sq_per_path, _, _, _ = geometry._project_point_to_polyline_xy(
          qx, qy, sdc_paths.x, sdc_paths.y, sdc_paths.valid, sdc_paths.ids
      )
      return self._compute_from_min_sq(min_sq_per_path)

    # Scalarized squared distance avoids stacking (..., num_paths, P, 2) and
    # fuses directly into min before a single sqrt.
    dx = sdc_x[..., jnp.newaxis, jnp.newaxis] - sdc_paths.x
    dy = sdc_y[..., jnp.newaxis, jnp.newaxis] - sdc_paths.y
    sq_dist_raw = dx * dx + dy * dy
    sq_dist = jnp.where(sdc_paths.valid, sq_dist_raw, jnp.inf)
    min_sq_dist = jnp.min(sq_dist, axis=(-1, -2))
    min_dist = jnp.sqrt(min_sq_dist)
    valid = jnp.isfinite(min_dist)
    value = jnp.where((min_dist < self.WRONG_WAY_THRES) | ~valid, 0.0, min_dist)
    return abstract_metric.MetricResult.create_and_validate(value, valid)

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
    current_object_state = datatypes.dynamic_slice(
        simulator_state.sim_trajectory,
        simulator_state.timestep,
        1,
        -1,
    )
    sdc_traj = datatypes.select_by_onehot(
        current_object_state,
        simulator_state.object_metadata.is_sdc,
        keepdims=True,
    )
    offroad = is_offroad(sdc_traj, simulator_state.roadgraph_points)[..., 0]
    valid = jnp.ones_like(offroad, dtype=jnp.bool_)
    return abstract_metric.MetricResult.create_and_validate(
        offroad.astype(jnp.float32), valid
    )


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
    edge_mask = (
        roadgraph_points.valid & datatypes.is_road_edge(roadgraph_points.types)
    ).reshape(batch_size, num_pts)
    if _mode.is_math_exact() and num_pts > 1:
      distances = _signed_dist_batched_math_exact(
          qx, qy, qz, p0x, p0y, p0z, edge_mask, dir_x, dir_y, ids, 2.0
      )
    else:
      distances = jax.vmap(
          lambda x, y, z, px, py, pz, em, dx_, dy_, id_: (
              _signed_dist_block_algo_exact(
                  x, y, z, px, py, pz, em, dx_, dy_, id_, 2.0
              )
          )
      )(qx, qy, qz, p0x, p0y, p0z, edge_mask, dir_x, dir_y, ids)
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
  dx = p0x[jnp.newaxis, :] - qx[:, jnp.newaxis]
  dy = p0y[jnp.newaxis, :] - qy[:, jnp.newaxis]
  dz = (p0z[jnp.newaxis, :] - qz[:, jnp.newaxis]) * z_stretch
  sq_dist = dx * dx + dy * dy + dz * dz
  sq_dist = jnp.where(edge_mask[jnp.newaxis, :], sq_dist, jnp.inf)

  nearest_indices = jnp.argmin(sq_dist, axis=-1)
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

  # Zero-roll slice pass over the P-1 segments [p_k, p_{k+1}] plus isolated
  # vertices at k < P-1, avoiding jnp.roll concatenate copies in XLA; the
  # final vertex P-1 is checked in O(Q) directly after argmin.
  p0x_a = p0x[:-1]
  p0y_a = p0y[:-1]
  p0z_a = p0z_raw[:-1] * z_stretch
  em_a = edge_mask[:-1]
  sx = p0x[1:] - p0x_a
  sy = p0y[1:] - p0y_a
  sz = p0z_raw[1:] * z_stretch - p0z_a
  seg_xy_len_sq = sx * sx + sy * sy
  seg_valid = (
      em_a
      & edge_mask[1:]
      & (ids[:-1] == ids[1:])
      & (seg_xy_len_sq > geometry.EPS)
  )
  prev_seg_valid = jnp.concatenate([jnp.array([False]), seg_valid[:-1]])
  cand_valid = seg_valid | (em_a & (~prev_seg_valid))
  seg_s_len_sq = seg_xy_len_sq + sz * sz
  inv_len_sq = jnp.where(
      seg_valid, 1.0 / jnp.where(seg_valid, seg_s_len_sq, 1.0), 0.0
  )

  qz = qz_raw * z_stretch

  rx = qx[:, jnp.newaxis] - p0x_a[jnp.newaxis, :]
  ry = qy[:, jnp.newaxis] - p0y_a[jnp.newaxis, :]
  rz = qz[:, jnp.newaxis] - p0z_a[jnp.newaxis, :]
  t = jnp.clip(
      (rx * sx[jnp.newaxis, :] + ry * sy[jnp.newaxis, :] + rz * sz[jnp.newaxis, :])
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

  best_idx = jnp.argmin(cand_sq_dist, axis=-1)  # (Q,)

  # Recompute winner segment vector, validity & inverse squared length in O(Q)
  # directly from original inputs so none of the (P-1,) arrays above escape.
  def _seg_vec_and_valid(idx: jax.Array):
    nl = idx < (num_pts - 1)
    idx1 = jnp.minimum(idx + 1, num_pts - 1)
    s_x = jnp.where(nl, p0x[idx1] - p0x[idx], 0.0)
    s_y = jnp.where(nl, p0y[idx1] - p0y[idx], 0.0)
    xy_sq = s_x * s_x + s_y * s_y
    sv = (
        nl
        & edge_mask[idx]
        & edge_mask[idx1]
        & (ids[idx] == ids[idx1])
        & (xy_sq > geometry.EPS)
    )
    return s_x, s_y, xy_sq, sv, nl, idx1

  sx_b, sy_b, xy_sq_b, is_seg_winner, nl_b, idx1_b = _seg_vec_and_valid(best_idx)
  sz_b = jnp.where(
      nl_b, p0z_raw[idx1_b] * z_stretch - p0z_raw[best_idx] * z_stretch, 0.0
  )
  s_sq_b = xy_sq_b + sz_b * sz_b
  inv_b = jnp.where(
      is_seg_winner, 1.0 / jnp.where(is_seg_winner, s_sq_b, 1.0), 0.0
  )

  rx_b = qx - p0x[best_idx]
  ry_b = qy - p0y[best_idx]
  rz_b = qz - p0z_raw[best_idx] * z_stretch
  best_t = jnp.clip(
      (rx_b * sx_b + ry_b * sy_b + rz_b * sz_b) * inv_b,
      0.0,
      1.0,
  )

  # Reuse relative vector (qx - p0x[best_idx]) to avoid FP32 catastrophic
  # cancellation at large global coordinates (1e4-1e6 m) and skip extra gathers.
  vx = rx_b - best_t * sx_b
  vy = ry_b - best_t * sy_b
  vz = rz_b - best_t * sz_b

  # O(Q) check of final vertex P-1 if it is an isolated valid road edge.
  prev_b_sv = (best_idx > 0) & _seg_valid_1d_at(
      p0x, p0y, edge_mask, ids, jnp.maximum(0, best_idx - 1)
  )
  best_is_valid = is_seg_winner | (edge_mask[best_idx] & (~prev_b_sv))
  best_sq = jnp.where(best_is_valid, vx * vx + vy * vy + vz * vz, jnp.inf)
  last_sv = _seg_valid_1d_at(
      p0x, p0y, edge_mask, ids, jnp.int32(num_pts - 2)
  )
  last_iso = edge_mask[-1] & (~last_sv)
  vlx = qx - p0x[-1]
  vly = qy - p0y[-1]
  vlz = qz - p0z_raw[-1] * z_stretch
  last_sq = jnp.where(last_iso, vlx * vlx + vly * vly + vlz * vlz, jnp.inf)
  take_last = last_iso & (last_sq < best_sq)
  best_idx = jnp.where(take_last, jnp.int32(num_pts - 1), best_idx)
  is_seg_winner = jnp.where(take_last, False, is_seg_winner)
  vx = jnp.where(take_last, vlx, vx)
  vy = jnp.where(take_last, vly, vy)

  # Outward right-hand unit normals for winner & neighbor segments in O(Q):
  # n = (t_y, -t_x); in Waymax's convention (q - p) . n = (q - p) x t > 0 is off-road (+).
  inv_l_cur = jax.lax.rsqrt(jnp.maximum(xy_sq_b, geometry.EPS))
  nx_cur = sy_b * inv_l_cur
  ny_cur = -sx_b * inv_l_cur

  def _unit_right_normal_and_valid(idx: jax.Array):
    tx, ty, xy_sq, sv, _, _ = _seg_vec_and_valid(idx)
    inv_l = jax.lax.rsqrt(jnp.maximum(xy_sq, geometry.EPS))
    return ty * inv_l, -tx * inv_l, sv

  # Fast O(Q) interior shared-vertex adjacency check; closed-polygon wrap lookup
  # only triggers when a winner lies at an open start/end vertex of a polyline.
  at_start_v = is_seg_winner & (best_t <= 1e-6)
  prev_cont = jnp.maximum(0, best_idx - 1)
  has_prev_cont = (
      (best_idx > 0)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, prev_cont)
      & (ids[prev_cont] == ids[best_idx])
  )

  end_v = jnp.minimum(num_pts - 1, best_idx + 1)
  at_end_v = is_seg_winner & (best_t >= 1.0 - 1e-6)
  has_next_cont = (
      (best_idx + 1 < num_pts - 1)
      & _seg_valid_1d_at(p0x, p0y, edge_mask, ids, end_v)
      & (ids[end_v] == ids[best_idx])
  )

  need_prev_wrap = at_start_v & (~has_prev_cont)
  need_next_wrap = at_end_v & (~has_next_cont)

  if qx.shape[0] <= 16:
    prev_seg, has_prev_raw, next_seg, has_next_raw = _resolve_ring_wraps_small_q(
        p0x,
        p0y,
        edge_mask,
        ids,
        best_idx,
        end_v,
        prev_cont,
        has_prev_cont,
        has_next_cont,
        need_prev_wrap,
        need_next_wrap,
    )
  else:
    prev_seg, has_prev_raw, next_seg, has_next_raw = jax.lax.cond(
        jnp.any(need_prev_wrap | need_next_wrap),
        lambda: _resolve_ring_wraps_large_q(
            p0x,
            p0y,
            edge_mask,
            ids,
            best_idx,
            end_v,
            prev_cont,
            has_prev_cont,
            has_next_cont,
            need_prev_wrap,
            need_next_wrap,
        ),
        lambda: (prev_cont, has_prev_cont, end_v, has_next_cont),
    )

  # Angle-weighted vertex pseudonormal (n_prev + n_cur) at shared vertices
  # (Baerentzen & Aanaes 2005): exact sign across all convex & concave corners.
  nx_prev, ny_prev, prev_sv = _unit_right_normal_and_valid(prev_seg)
  has_prev = at_start_v & has_prev_raw & prev_sv
  nx_sum_p = nx_cur + nx_prev
  ny_sum_p = ny_cur + ny_prev
  use_prev_sum = has_prev & (nx_sum_p * nx_sum_p + ny_sum_p * ny_sum_p > 1e-10)
  nx_eff = jnp.where(use_prev_sum, nx_sum_p, nx_cur)
  ny_eff = jnp.where(use_prev_sum, ny_sum_p, ny_cur)

  nx_next, ny_next, next_sv = _unit_right_normal_and_valid(next_seg)
  has_next = at_end_v & has_next_raw & next_sv
  nx_sum_n = nx_cur + nx_next
  ny_sum_n = ny_cur + ny_next
  use_next_sum = has_next & (nx_sum_n * nx_sum_n + ny_sum_n * ny_sum_n > 1e-10)
  nx_eff = jnp.where(use_next_sum, nx_sum_n, nx_eff)
  ny_eff = jnp.where(use_next_sum, ny_sum_n, ny_eff)

  # For isolated single-point road edges (or empty roadgraph where best_idx=0),
  # use stored point tangent dir_xy -> n = (dy, -dx), matching algo_exact fallback
  # in a single fused pass without a vmap-divergent lax.cond second sweep.
  nx_final = jnp.where(is_seg_winner, nx_eff, dir_y[best_idx])
  ny_final = jnp.where(is_seg_winner, ny_eff, -dir_x[best_idx])

  signed_dot = vx * nx_final + vy * ny_final
  dist_2d = jnp.sqrt(vx * vx + vy * vy)
  return dist_2d * jnp.sign(signed_dot)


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
) -> jax.Array:
  """Batch-native math_exact signed distance ``(B, Q)`` with batch-level wrap skip."""
  batch_size, num_q = qx.shape
  num_pts = p0x.shape[1]
  p0x_a = p0x[:, :-1]
  p0y_a = p0y[:, :-1]
  p0z_a = p0z_raw[:, :-1] * z_stretch
  em_a = edge_mask[:, :-1]
  sx = p0x[:, 1:] - p0x_a
  sy = p0y[:, 1:] - p0y_a
  sz = p0z_raw[:, 1:] * z_stretch - p0z_a
  seg_xy_len_sq = sx * sx + sy * sy
  seg_valid = (
      em_a
      & edge_mask[:, 1:]
      & (ids[:, :-1] == ids[:, 1:])
      & (seg_xy_len_sq > geometry.EPS)
  )
  prev_seg_valid = jnp.concatenate(
      [jnp.zeros((batch_size, 1), dtype=jnp.bool_), seg_valid[:, :-1]], axis=-1
  )
  cand_valid = seg_valid | (em_a & (~prev_seg_valid))
  seg_s_len_sq = seg_xy_len_sq + sz * sz
  inv_len_sq = jnp.where(
      seg_valid, 1.0 / jnp.where(seg_valid, seg_s_len_sq, 1.0), 0.0
  )

  qz = qz_raw * z_stretch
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

  best_idx = jnp.argmin(cand_sq_dist, axis=-1)  # (B, Q)
  b_idx = jnp.arange(batch_size)[:, jnp.newaxis]

  # Recompute winner & neighbor segment properties in O(B*Q) directly from
  # original inputs so none of the (B, P-1) intermediates above escape.
  def _seg_vec_and_valid(idx: jax.Array):
    nl = idx < (num_pts - 1)
    idx1 = jnp.minimum(idx + 1, num_pts - 1)
    s_x = jnp.where(nl, p0x[b_idx, idx1] - p0x[b_idx, idx], 0.0)
    s_y = jnp.where(nl, p0y[b_idx, idx1] - p0y[b_idx, idx], 0.0)
    xy_sq = s_x * s_x + s_y * s_y
    sv = (
        nl
        & edge_mask[b_idx, idx]
        & edge_mask[b_idx, idx1]
        & (ids[b_idx, idx] == ids[b_idx, idx1])
        & (xy_sq > geometry.EPS)
    )
    return s_x, s_y, xy_sq, sv, nl, idx1

  sx_b, sy_b, xy_sq_b, is_seg_winner, nl_b, idx1_b = _seg_vec_and_valid(best_idx)
  sz_b = jnp.where(
      nl_b,
      p0z_raw[b_idx, idx1_b] * z_stretch - p0z_raw[b_idx, best_idx] * z_stretch,
      0.0,
  )
  s_sq_b = xy_sq_b + sz_b * sz_b
  inv_b = jnp.where(
      is_seg_winner, 1.0 / jnp.where(is_seg_winner, s_sq_b, 1.0), 0.0
  )

  rx_b = qx - p0x[b_idx, best_idx]
  ry_b = qy - p0y[b_idx, best_idx]
  rz_b = qz - p0z_raw[b_idx, best_idx] * z_stretch
  best_t = jnp.clip(
      (rx_b * sx_b + ry_b * sy_b + rz_b * sz_b) * inv_b,
      0.0,
      1.0,
  )
  vx = rx_b - best_t * sx_b
  vy = ry_b - best_t * sy_b
  vz = rz_b - best_t * sz_b

  # O(B*Q) check of final vertex P-1 if it is an isolated valid road edge.
  _, _, _, prev_b_sv, _, _ = _seg_vec_and_valid(jnp.maximum(0, best_idx - 1))
  best_is_valid = is_seg_winner | (
      edge_mask[b_idx, best_idx] & (~((best_idx > 0) & prev_b_sv))
  )
  best_sq = jnp.where(best_is_valid, vx * vx + vy * vy + vz * vz, jnp.inf)
  lsx = p0x[:, -1] - p0x[:, -2]
  lsy = p0y[:, -1] - p0y[:, -2]
  last_sv = (
      edge_mask[:, -2]
      & edge_mask[:, -1]
      & (ids[:, -2] == ids[:, -1])
      & (lsx * lsx + lsy * lsy > geometry.EPS)
  )
  last_iso = (edge_mask[:, -1] & (~last_sv))[:, jnp.newaxis]
  vlx = qx - p0x[:, -1:]
  vly = qy - p0y[:, -1:]
  vlz = qz - p0z_raw[:, -1:] * z_stretch
  last_sq = jnp.where(last_iso, vlx * vlx + vly * vly + vlz * vlz, jnp.inf)
  take_last = last_iso & (last_sq < best_sq)
  best_idx = jnp.where(take_last, jnp.int32(num_pts - 1), best_idx)
  is_seg_winner = jnp.where(take_last, False, is_seg_winner)
  vx = jnp.where(take_last, vlx, vx)
  vy = jnp.where(take_last, vly, vy)

  inv_l_cur = jax.lax.rsqrt(jnp.maximum(xy_sq_b, geometry.EPS))
  nx_cur = sy_b * inv_l_cur
  ny_cur = -sx_b * inv_l_cur

  def _unit_right_normal_and_valid(idx: jax.Array):
    tx, ty, xy_sq, sv, _, _ = _seg_vec_and_valid(idx)
    inv_l = jax.lax.rsqrt(jnp.maximum(xy_sq, geometry.EPS))
    return ty * inv_l, -tx * inv_l, sv

  at_start_v = is_seg_winner & (best_t <= 1e-6)
  prev_cont = jnp.maximum(0, best_idx - 1)
  _, _, _, prev_cont_sv, _, _ = _seg_vec_and_valid(prev_cont)
  has_prev_cont = (
      (best_idx > 0)
      & prev_cont_sv
      & (ids[b_idx, prev_cont] == ids[b_idx, best_idx])
  )

  end_v = jnp.minimum(num_pts - 1, best_idx + 1)
  at_end_v = is_seg_winner & (best_t >= 1.0 - 1e-6)
  _, _, _, end_v_sv, _, _ = _seg_vec_and_valid(end_v)
  has_next_cont = (
      (best_idx + 1 < num_pts - 1)
      & end_v_sv
      & (ids[b_idx, end_v] == ids[b_idx, best_idx])
  )

  need_prev_wrap = at_start_v & (~has_prev_cont)
  need_next_wrap = at_end_v & (~has_next_cont)

  # O(B*Q) check whether any winner actually lies at a true polyline boundary;
  # skips the entire closed-ring wrap pass when no corner hits a ring endpoint.
  prev_is_same = (
      (best_idx > 0)
      & edge_mask[b_idx, prev_cont]
      & (ids[b_idx, prev_cont] == ids[b_idx, best_idx])
  )
  need_prev_ring = need_prev_wrap & edge_mask[b_idx, best_idx] & (~prev_is_same)
  next_end = jnp.minimum(num_pts - 1, end_v + 1)
  next_is_same = (
      (end_v < num_pts - 1)
      & edge_mask[b_idx, next_end]
      & (ids[b_idx, next_end] == ids[b_idx, end_v])
  )
  need_next_ring = need_next_wrap & edge_mask[b_idx, end_v] & (~next_is_same)

  if num_q <= 16:
    def _resolve_batch_wraps():
      return jax.vmap(_resolve_ring_wraps_small_q)(
          p0x,
          p0y,
          edge_mask,
          ids,
          best_idx,
          end_v,
          prev_cont,
          has_prev_cont,
          has_next_cont,
          need_prev_ring,
          need_next_ring,
      )
  else:
    def _resolve_batch_wraps():
      return jax.vmap(_resolve_ring_wraps_large_q)(
          p0x,
          p0y,
          edge_mask,
          ids,
          best_idx,
          end_v,
          prev_cont,
          has_prev_cont,
          has_next_cont,
          need_prev_ring,
          need_next_ring,
      )

  prev_seg, has_prev_raw, next_seg, has_next_raw = jax.lax.cond(
      jnp.any(need_prev_ring | need_next_ring),
      _resolve_batch_wraps,
      lambda: (prev_cont, has_prev_cont, end_v, has_next_cont),
  )

  nx_prev, ny_prev, prev_sv = _unit_right_normal_and_valid(prev_seg)
  has_prev = at_start_v & has_prev_raw & prev_sv
  nx_sum_p = nx_cur + nx_prev
  ny_sum_p = ny_cur + ny_prev
  use_prev_sum = has_prev & (nx_sum_p * nx_sum_p + ny_sum_p * ny_sum_p > 1e-10)
  nx_eff = jnp.where(use_prev_sum, nx_sum_p, nx_cur)
  ny_eff = jnp.where(use_prev_sum, ny_sum_p, ny_cur)

  nx_next, ny_next, next_sv = _unit_right_normal_and_valid(next_seg)
  has_next = at_end_v & has_next_raw & next_sv
  nx_sum_n = nx_cur + nx_next
  ny_sum_n = ny_cur + ny_next
  use_next_sum = has_next & (nx_sum_n * nx_sum_n + ny_sum_n * ny_sum_n > 1e-10)
  nx_eff = jnp.where(use_next_sum, nx_sum_n, nx_eff)
  ny_eff = jnp.where(use_next_sum, ny_sum_n, ny_eff)

  nx_final = jnp.where(is_seg_winner, nx_eff, dir_y[b_idx, best_idx])
  ny_final = jnp.where(is_seg_winner, ny_eff, -dir_x[b_idx, best_idx])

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

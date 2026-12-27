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

"""Metrics relating to route."""

from __future__ import annotations

import jax
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import datatypes
from waymax import mode as _mode
from waymax.metrics import abstract_metric
from waymax.utils import geometry

# The value of the progress metric if the simulated agent is at the same
# point along the route as the expert agent was.
FULL_PROGRESS_VALUE = 1.0


def _argmin_1way_reducer(a, b):
  """Associative exact ``(min_val, argmin_idx)`` reducer matching min & argmin."""
  d1, i1 = a
  d2, i2 = b
  n1 = jnp.isnan(d1)
  n2 = jnp.isnan(d2)
  take2 = jnp.where(
      n1 | n2,
      n2 & (~n1 | (i2 < i1)),
      (d2 < d1) | ((d2 == d1) & (i2 < i1)),
  )
  return jnp.where(take2, d2, d1), jnp.where(take2, i2, i1)


def _compute_sdc_paths_min_sq_and_idx(
    sdc_x: jax.Array,
    sdc_y: jax.Array,
    sdc_paths: datatypes.Paths,
) -> tuple[jax.Array, jax.Array | None]:
  """Squared distance (and exact argmin point index in algo_exact) per SDC path."""
  if _mode.is_math_exact():
    num_paths = sdc_paths.num_paths
    qx = jnp.broadcast_to(sdc_x[..., jnp.newaxis], sdc_x.shape + (num_paths,))
    qy = jnp.broadcast_to(sdc_y[..., jnp.newaxis], sdc_y.shape + (num_paths,))
    return (
        geometry._polyline_min_sq_xy(
            qx, qy, sdc_paths.x, sdc_paths.y, sdc_paths.valid, sdc_paths.ids
        ),
        None,
    )
  dx = sdc_paths.x - jnp.expand_dims(sdc_x, axis=(-1, -2))
  dy = sdc_paths.y - jnp.expand_dims(sdc_y, axis=(-1, -2))
  sq = jnp.where(sdc_paths.valid, dx * dx + dy * dy, jnp.inf)
  num_pts = sq.shape[-1]
  if num_pts == 0:
    return (
        jnp.full(sq.shape[:-1], jnp.inf, dtype=sq.dtype),
        jnp.zeros(sq.shape[:-1], dtype=jnp.int32),
    )
  if jax.default_backend() == 'cpu' or _ck._has_ad_tracer(
      (sdc_x, sdc_y, sdc_paths.x, sdc_paths.y)
  ):
    return jnp.min(sq, axis=-1), None
  idx_i = jnp.broadcast_to(jnp.arange(num_pts, dtype=jnp.int32), sq.shape)
  min_sq, argmin_idx = jax.lax.reduce(
      (sq, idx_i),
      (jnp.asarray(jnp.inf, dtype=sq.dtype), jnp.int32(jnp.iinfo(jnp.int32).max)),
      _argmin_1way_reducer,
      dimensions=(sq.ndim - 1,),
  )
  return min_sq, argmin_idx


def _compute_sdc_paths_min_sq(
    sdc_x: jax.Array,
    sdc_y: jax.Array,
    sdc_paths: datatypes.Paths,
) -> jax.Array:
  """Squared distance from SDC ``(sdc_x, sdc_y)`` to each valid SDC path."""
  if _mode.is_math_exact():
    num_paths = sdc_paths.num_paths
    qx = jnp.broadcast_to(sdc_x[..., jnp.newaxis], sdc_x.shape + (num_paths,))
    qy = jnp.broadcast_to(sdc_y[..., jnp.newaxis], sdc_y.shape + (num_paths,))
    return geometry._polyline_min_sq_xy(
        qx, qy, sdc_paths.x, sdc_paths.y, sdc_paths.valid, sdc_paths.ids
    )
  if sdc_paths.x.shape[-1] == 0:
    return jnp.full(sdc_paths.x.shape[:-1], jnp.inf, dtype=sdc_paths.x.dtype)
  dx = sdc_paths.x - jnp.expand_dims(sdc_x, axis=(-1, -2))
  dy = sdc_paths.y - jnp.expand_dims(sdc_y, axis=(-1, -2))
  return jnp.min(jnp.where(sdc_paths.valid, dx * dx + dy * dy, jnp.inf), axis=-1)


class ProgressionMetric(abstract_metric.AbstractMetric):
  """Route progression metric for SDC."""

  @jax.named_scope('ProgressionMetric.compute')
  def compute(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    sdc_paths = simulator_state.sdc_paths
    if sdc_paths is None:
      raise ValueError(
          'SimulatorState.sdc_paths required to compute the route progression '
          'metric.'
      )

    is_sdc = simulator_state.object_metadata.is_sdc
    cur_x = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.x, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    cur_y = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.y, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    cur_valid = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.valid,
        simulator_state.timestep,
        1,
        axis=-1,
    )[..., 0]
    sdc_x = datatypes.select_by_onehot(cur_x, is_sdc, keepdims=False)
    sdc_y = datatypes.select_by_onehot(cur_y, is_sdc, keepdims=False)
    sdc_valid = datatypes.select_by_onehot(cur_valid, is_sdc, keepdims=False)

    min_sq_per_path, curr_pidx_per_path = _compute_sdc_paths_min_sq_and_idx(
        sdc_x, sdc_y, sdc_paths
    )
    return self._compute_from_min_sq(
        simulator_state,
        sdc_x,
        sdc_y,
        sdc_valid,
        min_sq_per_path,
        curr_pidx_per_path=curr_pidx_per_path,
    )

  def _compute_from_min_sq(
      self,
      simulator_state: datatypes.SimulatorState,
      sdc_x: jax.Array,
      sdc_y: jax.Array,
      sdc_valid: jax.Array,
      min_sq_per_path: jax.Array,
      sdc_start_end_xy: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
      | None = None,
      curr_pidx_per_path: jax.Array | None = None,
  ) -> abstract_metric.MetricResult:
    sdc_paths = simulator_state.sdc_paths
    if sdc_paths is None:
      raise ValueError(
          'SimulatorState.sdc_paths required to compute the route progression '
          'metric.'
      )
    if sdc_start_end_xy is not None:
      sdc_x_start, sdc_y_start, sdc_x_end, sdc_y_end = sdc_start_end_xy
    else:
      is_sdc = simulator_state.object_metadata.is_sdc
      log_traj = simulator_state.log_trajectory
      sdc_x_start = datatypes.select_by_onehot(
          log_traj.x[..., 0], is_sdc, keepdims=False
      )
      sdc_y_start = datatypes.select_by_onehot(
          log_traj.y[..., 0], is_sdc, keepdims=False
      )
      sdc_x_end = datatypes.select_by_onehot(
          log_traj.x[..., -1], is_sdc, keepdims=False
      )
      sdc_y_end = datatypes.select_by_onehot(
          log_traj.y[..., -1], is_sdc, keepdims=False
      )

    on_route_path = sdc_paths.on_route[..., 0] & sdc_valid[..., jnp.newaxis]
    sq_dist_path = jnp.where(on_route_path, min_sq_per_path, jnp.inf)
    idx = jnp.argmin(sq_dist_path, axis=-1)[..., jnp.newaxis, jnp.newaxis]
    min_sq_path = jnp.min(sq_dist_path, axis=-1)

    ref_x = jnp.take_along_axis(sdc_paths.x, indices=idx, axis=-2)[..., 0, :]
    ref_y = jnp.take_along_axis(sdc_paths.y, indices=idx, axis=-2)[..., 0, :]
    ref_valid = jnp.take_along_axis(sdc_paths.valid, indices=idx, axis=-2)[
        ..., 0, :
    ]
    ref_arc = jnp.take_along_axis(sdc_paths.arc_length, indices=idx, axis=-2)[
        ..., 0, :
    ]

    if _mode.is_math_exact():
      ref_ids = jnp.take_along_axis(sdc_paths.ids, indices=idx, axis=-2)[
          ..., 0, :
      ]
      num_pts = sdc_paths.num_points_per_path
      # Batch (start, end, curr) projections against the single reference path
      # so segment vectors & inverse lengths are computed once instead of 3x.
      q3x = jnp.stack((sdc_x_start, sdc_x_end, sdc_x), axis=-1)
      q3y = jnp.stack((sdc_y_start, sdc_y_end, sdc_y), axis=-1)
      _, seg_idx3, t3, use_seg3 = geometry._project_point_to_polyline_xy(
          q3x,
          q3y,
          ref_x[..., jnp.newaxis, :],
          ref_y[..., jnp.newaxis, :],
          ref_valid[..., jnp.newaxis, :],
          poly_ids=ref_ids[..., jnp.newaxis, :],
      )
      idx0 = seg_idx3[..., jnp.newaxis]
      idx1 = jnp.minimum(seg_idx3 + 1, num_pts - 1)[..., jnp.newaxis]
      ref_arc_b = ref_arc[..., jnp.newaxis, :]
      s0 = jnp.take_along_axis(ref_arc_b, indices=idx0, axis=-1)[..., 0]
      s1 = jnp.take_along_axis(ref_arc_b, indices=idx1, axis=-1)[..., 0]
      dists3 = jnp.where(use_seg3, s0 + t3 * (s1 - s0), s0)
      start_dist = dists3[..., 0]
      end_dist = dists3[..., 1]
      curr_dist = dists3[..., 2]
    else:

      def get_arclength_for_pts(qx: jax.Array, qy: jax.Array) -> jax.Array:
        dx_p = qx[..., jnp.newaxis] - ref_x
        dy_p = qy[..., jnp.newaxis] - ref_y
        sq_d = jnp.where(ref_valid, dx_p * dx_p + dy_p * dy_p, jnp.inf)
        pidx = jnp.argmin(sq_d, axis=-1, keepdims=True)
        return jnp.take_along_axis(ref_arc, indices=pidx, axis=-1)[..., 0]

      start_dist = get_arclength_for_pts(sdc_x_start, sdc_y_start)
      end_dist = get_arclength_for_pts(sdc_x_end, sdc_y_end)
      if curr_pidx_per_path is not None:
        curr_pidx = jnp.take_along_axis(
            curr_pidx_per_path, indices=idx[..., 0], axis=-1
        )
        curr_dist = jnp.take_along_axis(ref_arc, indices=curr_pidx, axis=-1)[
            ..., 0
        ]
      else:
        curr_dist = get_arclength_for_pts(sdc_x, sdc_y)

    valid = jnp.isfinite(min_sq_path)
    denom = end_dist - start_dist
    safe_denom = jnp.where(denom != 0.0, denom, 1.0)
    progress = jnp.where(
        (end_dist == start_dist) | (curr_dist == end_dist),
        FULL_PROGRESS_VALUE,
        (curr_dist - start_dist) / safe_denom,
    )
    progress = jnp.where(valid, progress, 0.0)
    return abstract_metric.MetricResult.create_and_validate(progress, valid)


class OffRouteMetric(abstract_metric.AbstractMetric):
  """Off-route metric for the SDC."""

  MAX_DISTANCE_TO_ROUTE_PATH = 5  # Meters.
  MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH = 2  # Meters.

  def compute(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    sdc_paths = simulator_state.sdc_paths
    if sdc_paths is None:
      raise ValueError(
          'SimulatorState.sdc_paths required to compute the off-route metric.'
      )

    is_sdc = simulator_state.object_metadata.is_sdc
    cur_x = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.x, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    cur_y = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.y, simulator_state.timestep, 1, axis=-1
    )[..., 0]
    cur_valid = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.valid,
        simulator_state.timestep,
        1,
        axis=-1,
    )[..., 0]
    sdc_x = datatypes.select_by_onehot(cur_x, is_sdc, keepdims=False)
    sdc_y = datatypes.select_by_onehot(cur_y, is_sdc, keepdims=False)
    sdc_valid = datatypes.select_by_onehot(cur_valid, is_sdc, keepdims=False)

    min_sq_per_path = _compute_sdc_paths_min_sq(sdc_x, sdc_y, sdc_paths)
    return self._compute_from_min_sq(sdc_paths, sdc_valid, min_sq_per_path)

  def _compute_from_min_sq(
      self,
      sdc_paths: datatypes.Paths,
      sdc_valid: jax.Array,
      min_sq_per_path: jax.Array,
  ) -> abstract_metric.MetricResult:
    sq_valid = jnp.where(sdc_valid[..., jnp.newaxis], min_sq_per_path, jnp.inf)
    on_route_path = sdc_paths.on_route[..., 0]
    min_sdc_dist_to_valid_on_route_paths = jnp.sqrt(
        jnp.min(jnp.where(on_route_path, sq_valid, jnp.inf), axis=-1)
    )
    min_sdc_dist_to_valid_off_route_paths = jnp.sqrt(
        jnp.min(jnp.where(~on_route_path, sq_valid, jnp.inf), axis=-1)
    )

    sdc_off_route = (
        min_sdc_dist_to_valid_on_route_paths > self.MAX_DISTANCE_TO_ROUTE_PATH
    ) | (
        min_sdc_dist_to_valid_on_route_paths
        - min_sdc_dist_to_valid_off_route_paths
        > self.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH
    )

    off_route = jnp.where(
        sdc_off_route, min_sdc_dist_to_valid_on_route_paths, 0.0
    )
    valid = jnp.isfinite(off_route)
    off_route = jnp.where(valid, off_route, 0.0)
    return abstract_metric.MetricResult.create_and_validate(off_route, valid)

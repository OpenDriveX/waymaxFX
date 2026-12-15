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

from waymax import datatypes
from waymax import mode as _mode
from waymax.metrics import abstract_metric
from waymax.utils import geometry

# The value of the progress metric if the simulated agent is at the same
# point along the route as the expert agent was.
FULL_PROGRESS_VALUE = 1.0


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

    obj_xy_curr = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.xy,
        simulator_state.timestep,
        1,
        axis=-2,
    )
    is_sdc = simulator_state.object_metadata.is_sdc
    sdc_xy_curr = datatypes.select_by_onehot(
        obj_xy_curr[..., 0, :], is_sdc, keepdims=False
    )
    sdc_xy_start = datatypes.select_by_onehot(
        simulator_state.log_trajectory.xy[..., 0, :], is_sdc, keepdims=False
    )
    sdc_xy_end = datatypes.select_by_onehot(
        simulator_state.log_trajectory.xy[..., -1, :], is_sdc, keepdims=False
    )

    obj_valid_curr = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.valid,
        simulator_state.timestep,
        1,
        axis=-1,
    )
    sdc_valid_curr = datatypes.select_by_onehot(
        obj_valid_curr[..., 0], is_sdc, keepdims=False
    )

    valid_on_route = (
        sdc_paths.valid
        & sdc_paths.on_route
        & jnp.expand_dims(sdc_valid_curr, axis=(-1, -2))
    )

    if _mode.is_math_exact():
      # Continuous projection onto on-route polylines & interpolated arc_length.
      num_paths = sdc_paths.num_paths
      q_curr_exp = jnp.broadcast_to(
          sdc_xy_curr[..., jnp.newaxis, :],
          sdc_xy_curr.shape[:-1] + (num_paths, 2),
      )
      sq_dist_path, _, _, _ = geometry.project_point_to_polyline(
          q_curr_exp, sdc_paths.xy, valid_on_route, poly_ids=sdc_paths.ids
      )  # (..., num_paths)
      idx = jnp.argmin(sq_dist_path, axis=-1)[..., jnp.newaxis, jnp.newaxis]
      min_sq_path = jnp.min(sq_dist_path, axis=-1)

      ref_path = jax.tree.map(
          lambda x: jnp.take_along_axis(x, indices=idx, axis=-2)[..., 0, :],
          sdc_paths,
      )

      def get_arclength_continuous(xy: jax.Array, path: datatypes.Paths):
        _, seg_idx, t, use_seg = geometry.project_point_to_polyline(
            xy, path.xy, path.valid, poly_ids=path.ids
        )
        num_pts = path.num_points_per_path
        idx0 = seg_idx[..., jnp.newaxis]
        idx1 = jnp.minimum(seg_idx + 1, num_pts - 1)[..., jnp.newaxis]
        s0 = jnp.take_along_axis(path.arc_length, indices=idx0, axis=-1)[..., 0]
        s1 = jnp.take_along_axis(path.arc_length, indices=idx1, axis=-1)[..., 0]
        return jnp.where(use_seg, s0 + t * (s1 - s0), s0)

      start_dist = get_arclength_continuous(sdc_xy_start, ref_path)
      end_dist = get_arclength_continuous(sdc_xy_end, ref_path)
      curr_dist = get_arclength_continuous(sdc_xy_curr, ref_path)
      valid = jnp.isfinite(min_sq_path)
    else:
      # Scalarized squared distance avoids stacking (..., num_paths, P, 2) and
      # fuses directly into min/argmin without sqrt.
      dx = sdc_paths.x - jnp.expand_dims(sdc_xy_curr[..., 0], axis=(-1, -2))
      dy = sdc_paths.y - jnp.expand_dims(sdc_xy_curr[..., 1], axis=(-1, -2))
      sq_dist_raw = dx * dx + dy * dy
      sq_dist = jnp.where(valid_on_route, sq_dist_raw, jnp.inf)
      sq_dist_path = jnp.min(sq_dist, axis=-1, keepdims=True)
      idx = jnp.argmin(sq_dist_path, axis=-2, keepdims=True)
      min_sq_path = jnp.min(sq_dist_path, axis=(-1, -2))

      ref_path = jax.tree.map(
          lambda x: jnp.take_along_axis(x, indices=idx, axis=-2)[..., 0, :],
          sdc_paths,
      )

      def get_arclength_for_pts(xy: jax.Array, path: datatypes.Paths):
        dx_p = xy[..., jnp.newaxis, 0] - path.x
        dy_p = xy[..., jnp.newaxis, 1] - path.y
        sq_d = dx_p * dx_p + dy_p * dy_p
        sq_d = jnp.where(path.valid, sq_d, jnp.inf)
        pidx = jnp.argmin(sq_d, axis=-1, keepdims=True)
        return jnp.take_along_axis(path.arc_length, indices=pidx, axis=-1)[
            ..., 0
        ]

      start_dist = get_arclength_for_pts(sdc_xy_start, ref_path)
      end_dist = get_arclength_for_pts(sdc_xy_end, ref_path)
      curr_dist = get_arclength_for_pts(sdc_xy_curr, ref_path)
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

    obj_xy = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.xy,
        simulator_state.timestep,
        1,
        axis=-2,
    )
    is_sdc = simulator_state.object_metadata.is_sdc
    sdc_xy = datatypes.select_by_onehot(
        obj_xy[..., 0, :], is_sdc, keepdims=False
    )
    obj_valid = datatypes.dynamic_slice(
        simulator_state.sim_trajectory.valid,
        simulator_state.timestep,
        1,
        axis=-1,
    )
    sdc_valid = datatypes.select_by_onehot(
        obj_valid[..., 0], is_sdc, keepdims=False
    )

    valid_mask = sdc_paths.valid & jnp.expand_dims(sdc_valid, (-1, -2))
    on_route_mask = valid_mask & sdc_paths.on_route
    off_route_mask = valid_mask & (~sdc_paths.on_route)

    if _mode.is_math_exact():
      # Single continuous projection pass across all valid paths, then split on/off route.
      num_paths = sdc_paths.num_paths
      q_exp = jnp.broadcast_to(
          sdc_xy[..., jnp.newaxis, :], sdc_xy.shape[:-1] + (num_paths, 2)
      )
      sq_all, _, _, _ = geometry.project_point_to_polyline(
          q_exp, sdc_paths.xy, valid_mask, poly_ids=sdc_paths.ids
      )
      on_route_path = jnp.squeeze(sdc_paths.on_route, axis=-1)
      sq_on = jnp.where(on_route_path, sq_all, jnp.inf)
      sq_off = jnp.where(~on_route_path, sq_all, jnp.inf)
      min_sdc_dist_to_valid_on_route_paths = jnp.sqrt(jnp.min(sq_on, axis=-1))
      min_sdc_dist_to_valid_off_route_paths = jnp.sqrt(jnp.min(sq_off, axis=-1))
    else:
      dx = sdc_xy[..., jnp.newaxis, jnp.newaxis, 0] - sdc_paths.x
      dy = sdc_xy[..., jnp.newaxis, jnp.newaxis, 1] - sdc_paths.y
      sq_dist = dx * dx + dy * dy
      min_sq_on = jnp.min(
          jnp.where(on_route_mask, sq_dist, jnp.inf), axis=(-1, -2)
      )
      min_sq_off = jnp.min(
          jnp.where(off_route_mask, sq_dist, jnp.inf), axis=(-1, -2)
      )
      min_sdc_dist_to_valid_on_route_paths = jnp.sqrt(min_sq_on)
      min_sdc_dist_to_valid_off_route_paths = jnp.sqrt(min_sq_off)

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

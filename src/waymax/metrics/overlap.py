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

"""Metrics relating to overlaps."""

from __future__ import annotations

import jax
from jax import numpy as jnp

from waymax import _cuda_kernels as _ck
from waymax import datatypes
from waymax import mode as _mode
from waymax.metrics import abstract_metric
from waymax.utils import geometry


class OverlapMetric(abstract_metric.AbstractMetric):
  """Overlap metric.

  This metric returns 1.0 if an object's bounding box is overlapping with
  that of another object.
  """

  @jax.named_scope('OverlapMetric.compute')
  def compute(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    current_object_state = datatypes.dynamic_slice(
        simulator_state.sim_trajectory,
        simulator_state.timestep,
        slice_size=1,
        axis=-1,
    )
    return self.compute_overlap(current_object_state)

  @jax.named_scope('OverlapMetric.compute_sdc')
  def compute_sdc(
      self, simulator_state: datatypes.SimulatorState
  ) -> abstract_metric.MetricResult:
    """Fast 1-vs-N SDC-only overlap check (128x less work, bit-exact)."""
    sim_t = simulator_state.sim_trajectory
    is_sdc = simulator_state.object_metadata.is_sdc
    if (
        not _mode.is_math_exact()
        and sim_t.num_objects > 0
        and sim_t.num_timesteps > 0
        and simulator_state.timestep.shape in ((), simulator_state.shape)
        and is_sdc.dtype == jnp.bool_
        and sim_t.valid.dtype == jnp.bool_
        and all(
            a.dtype == jnp.float32
            for a in (sim_t.x, sim_t.y, sim_t.length, sim_t.width, sim_t.yaw)
        )
        and _ck.can_use_cuda_ffi(
            sim_t.x, sim_t.y, sim_t.length, sim_t.width, sim_t.yaw
        )
    ):
      val, msk = _ck.overlap_sdc_algo_cuda(
          sim_t.x,
          sim_t.y,
          sim_t.length,
          sim_t.width,
          sim_t.yaw,
          sim_t.valid,
          is_sdc,
          simulator_state.timestep,
      )
      return abstract_metric.MetricResult.create_and_validate(val, msk)
    cur_x, cur_y, cur_l, cur_w, cur_yaw, cur_v = datatypes.dynamic_slice(
        (sim_t.x, sim_t.y, sim_t.length, sim_t.width, sim_t.yaw, sim_t.valid),
        simulator_state.timestep,
        slice_size=1,
        axis=-1,
    )
    x = cur_x[..., 0]
    y = cur_y[..., 0]
    length = cur_l[..., 0]
    width = cur_w[..., 0]
    yaw = cur_yaw[..., 0]
    valid = cur_v[..., 0]
    sdc_x, sdc_y, sdc_l, sdc_w, sdc_yaw, sdc_valid = datatypes.select_by_onehot(
        (x, y, length, width, yaw, valid), is_sdc, keepdims=False
    )
    # Match upstream compute_overlap exactly without materializing (..., N, 5):
    # pairwise_overlap[i, j] = has_overlap(i, j) & (i != j) & valid[i]
    # num_overlap[j] = sum_i pairwise_overlap[i, j]  --> for j=sdc, checks other i's valid[i]!
    if not _mode.is_math_exact():
      sdc_bbox = jnp.stack(
          (sdc_x, sdc_y, sdc_l, sdc_w, sdc_yaw), axis=-1
      )
      all_bboxes = jnp.stack((x, y, length, width, yaw), axis=-1)
      overlaps = geometry._upstream_4corner_overlap(
          sdc_bbox[..., jnp.newaxis, :], all_bboxes
      )
    else:
      overlaps = geometry._sat_overlap_from_precomputed(
          sdc_x[..., jnp.newaxis],
          sdc_y[..., jnp.newaxis],
          0.5 * jnp.abs(sdc_l[..., jnp.newaxis]),
          0.5 * jnp.abs(sdc_w[..., jnp.newaxis]),
          jnp.cos(sdc_yaw[..., jnp.newaxis]),
          jnp.sin(sdc_yaw[..., jnp.newaxis]),
          x,
          y,
          0.5 * jnp.abs(length),
          0.5 * jnp.abs(width),
          jnp.cos(yaw),
          jnp.sin(yaw),
      )
    overlaps = overlaps & (~is_sdc) & valid
    overlap_indication = jnp.any(overlaps, axis=-1).astype(jnp.float32)
    return abstract_metric.MetricResult.create_and_validate(
        overlap_indication, sdc_valid
    )

  def compute_overlap(
      self, current_traj: datatypes.Trajectory
  ) -> abstract_metric.MetricResult:
    """Computes the overlap metric."""
    valid = current_traj.valid[..., 0:1]  # Shape: (..., num_objects, 1)
    if (
        not _mode.is_math_exact()
        and current_traj.num_objects <= 256
        and all(
            a.dtype == jnp.float32
            for a in (
                current_traj.x,
                current_traj.y,
                current_traj.length,
                current_traj.width,
                current_traj.yaw,
            )
        )
        and _ck.can_use_cuda_ffi(
            current_traj.x,
            current_traj.y,
            current_traj.length,
            current_traj.width,
            current_traj.yaw,
        )
    ):
      any_ov = _ck.overlap_any_all_cuda(
          current_traj.x[..., 0],
          current_traj.y[..., 0],
          current_traj.length[..., 0],
          current_traj.width[..., 0],
          current_traj.yaw[..., 0],
          current_traj.valid[..., 0],
      )
      return abstract_metric.MetricResult.create_and_validate(
          any_ov.astype(jnp.float32), valid[..., 0]
      )
    traj_5dof = current_traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
    bboxes = traj_5dof[..., 0, :]
    if not _mode.is_math_exact():
      raw_ov = geometry._upstream_4corner_overlap(
          bboxes[..., :, jnp.newaxis, :], bboxes[..., jnp.newaxis, :, :]
      )
      self_mask = jnp.eye(current_traj.num_objects, dtype=jnp.bool_)
      pairwise_overlap = jnp.where(self_mask, False, raw_ov)
    else:
      pairwise_overlap = geometry.compute_pairwise_overlaps(bboxes)

    pairwise_overlap = jnp.logical_and(pairwise_overlap, valid)
    num_overlap = jnp.sum(pairwise_overlap, axis=-2)
    overlap_indication = (num_overlap > 0).astype(jnp.float32)
    return abstract_metric.MetricResult.create_and_validate(
        overlap_indication, valid[..., 0]
    )

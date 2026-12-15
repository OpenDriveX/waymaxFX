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

from waymax import datatypes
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
    current_traj = datatypes.dynamic_slice(
        simulator_state.sim_trajectory,
        simulator_state.timestep,
        slice_size=1,
        axis=-1,
    )
    traj_5dof = current_traj.stack_fields(
        ['x', 'y', 'length', 'width', 'yaw']
    )[..., 0, :]
    is_sdc = simulator_state.object_metadata.is_sdc
    sdc_box = datatypes.select_by_onehot(traj_5dof, is_sdc, keepdims=False)
    valid = current_traj.valid[..., 0]  # (..., num_objects)
    sdc_valid = datatypes.select_by_onehot(valid, is_sdc, keepdims=False)
    # Match upstream compute_overlap exactly:
    # pairwise_overlap[i, j] = has_overlap(i, j) & (i != j) & valid[i]
    # num_overlap[j] = sum_i pairwise_overlap[i, j]  --> for j=sdc, checks other i's valid[i]!
    overlaps = geometry.compute_one_to_all_overlaps(sdc_box, traj_5dof)
    overlaps = overlaps & (~is_sdc) & valid
    overlap_indication = jnp.any(overlaps, axis=-1).astype(jnp.float32)
    return abstract_metric.MetricResult.create_and_validate(
        overlap_indication, sdc_valid
    )

  def compute_overlap(
      self, current_traj: datatypes.Trajectory
  ) -> abstract_metric.MetricResult:
    """Computes the overlap metric."""
    traj_5dof = current_traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])
    pairwise_overlap = geometry.compute_pairwise_overlaps(traj_5dof[..., 0, :])

    valid = current_traj.valid[..., 0:1]  # Shape: (..., num_objects, 1)
    pairwise_overlap = jnp.logical_and(pairwise_overlap, valid)
    num_overlap = jnp.sum(pairwise_overlap, axis=-2)
    overlap_indication = (num_overlap > 0).astype(jnp.float32)
    return abstract_metric.MetricResult.create_and_validate(
        overlap_indication, valid[..., 0]
    )

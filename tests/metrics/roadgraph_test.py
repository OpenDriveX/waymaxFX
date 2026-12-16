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

"""Tests for Waymax roadgraph metrics."""

import unittest

import numpy as np
from jax import numpy as jnp

from waymax import config as _config
from waymax import dataloader, datatypes, mode
from waymax.metrics import roadgraph
from waymax.utils import test_utils

ROUTE_DATA_PATH = test_utils.ROUTE_DATA_PATH
ROUTE_NUM_PATHS = test_utils.ROUTE_NUM_PATHS
ROUTE_NUM_POINTS_PER_PATH = test_utils.ROUTE_NUM_POINTS_PER_PATH


class OffroadMetricTest(test_utils.TestCase):

  def test_offroad_metric_runs_from_real_data(self):
    dataset = test_utils.make_test_dataset()
    data_dict = next(dataset.as_numpy_iterator())
    sim_state_init = dataloader.simulator_state_from_womd_dict(
        data_dict, time_key='all'
    )
    result = roadgraph.OffroadMetric().compute(sim_state_init)
    self.assertEqual(result.value.shape, (128,))
    self.assertEqual(result.valid.shape, (128,))

  def test_offroad_metric_runs_from_sim_data_with_offroad(self):
    sim_state = test_utils.simulator_state_with_offroad()
    result = roadgraph.OffroadMetric().compute(sim_state)
    self.assertAllEqual(result.value, (1.0,))
    self.assertAllEqual(result.valid, (True,))

  def test_offroad_metric_runs_from_sim_data_without_offroad(self):
    sim_state = test_utils.simulator_state_without_offroad()
    result = roadgraph.OffroadMetric().compute(sim_state)
    self.assertAllEqual(result.value, (0.0,))
    self.assertAllEqual(result.valid, (True,))


class WrongWayMetricTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    batch_dims = (1, 2)
    self.config = _config.DatasetConfig(
        path=ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        include_sdc_paths=True,
        max_num_rg_points=30000,
        batch_dims=batch_dims,
        num_paths=ROUTE_NUM_PATHS,
        num_points_per_path=ROUTE_NUM_POINTS_PER_PATH,
    )
    data_iter = dataloader.simulator_state_generator(config=self.config)
    self.state_t0 = next(data_iter)
    self.state_t50 = datatypes.update_state_by_log(self.state_t0, 50)

  def test_gt_data_is_on_route(self):
    out_t0 = roadgraph.WrongWayMetric().compute(self.state_t0)
    out_t50 = roadgraph.WrongWayMetric().compute(self.state_t50)
    expected_value = jnp.zeros(shape=self.config.batch_dims)
    expected_valid = jnp.ones_like(expected_value, dtype=jnp.bool_)
    self.assertAllEqual(out_t0.value, expected_value)
    self.assertAllEqual(out_t0.valid, expected_valid)
    self.assertAllEqual(out_t50.value, expected_value)
    self.assertAllEqual(out_t50.valid, expected_valid)

  def test_sample_position_is_off_route(self):
    # In both case, obj 3's position is considered off-route for SDC.
    num_obj = self.state_t50.sim_trajectory.num_objects
    obj0_is_sdc = np.arange(num_obj) == 3
    for b in reversed(self.config.batch_dims):
      obj0_is_sdc = np.repeat(obj0_is_sdc[np.newaxis, ...], b, axis=0)
    metadata = self.state_t50.object_metadata.replace(is_sdc=obj0_is_sdc)
    state = self.state_t50.replace(object_metadata=metadata)
    out = roadgraph.WrongWayMetric().compute(state)
    self.assertAllClose(out.value, [[4.540114, 4.106123]])
    self.assertAllEqual(out.valid, [[True, True]])


class RoadgraphTest(test_utils.TestCase):

  @test_utils.named_parameters(('is_offroad', True), ('is_onroad', False))
  def test_check_offroad_is_true(self, is_offroad):
    if is_offroad:
      simulator_state = test_utils.simulator_state_with_offroad()
    else:
      simulator_state = test_utils.simulator_state_without_offroad()
    output = roadgraph.is_offroad(
        simulator_state.sim_trajectory, simulator_state.roadgraph_points
    )
    self.assertAllEqual(output, [is_offroad])

  def test_check_signed_distance_with_offroad(self):
    simulator_state = test_utils.simulator_state_with_offroad()
    signed_distance = (
        roadgraph.compute_signed_distance_to_nearest_road_edge_point(
            query_points=simulator_state.sim_trajectory.xyz[:, 0],
            roadgraph_points=simulator_state.roadgraph_points,
        )
    )
    self.assertAllClose(signed_distance, [4.2426405])

  def test_check_signed_distance_with_onroad(self):
    simulator_state = test_utils.simulator_state_without_offroad()
    signed_distance = (
        roadgraph.compute_signed_distance_to_nearest_road_edge_point(
            query_points=simulator_state.sim_trajectory.xyz[:, 0],
            roadgraph_points=simulator_state.roadgraph_points,
        )
    )
    self.assertAllClose(signed_distance, [-1.2165525])

  def test_math_exact_closed_polygon_with_interior_degenerate_segment(self):
    """Q <= 16 and Q > 16 must agree and match FP64 on degenerate closed rings."""
    # Counter-clockwise closed square [0,10]x[0,10] (interior is on-road < 0,
    # exterior is off-road > 0) with a degenerate 1e-6 m interior segment at
    # vertex (10, 10) where seg_valid[2] == False.
    pts = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [10.0, 10.0 + 1e-6],  # interior degenerate short segment
            [0.0, 10.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    n_pts = pts.shape[0]
    diffs = np.diff(pts, axis=0, append=pts[-1:])
    norms = np.linalg.norm(diffs, axis=-1, keepdims=True)
    dirs = np.where(norms > 1e-9, diffs / np.maximum(norms, 1e-9), 0.0)
    rg = datatypes.RoadgraphPoints(
        x=jnp.asarray(pts[:, 0]),
        y=jnp.asarray(pts[:, 1]),
        z=jnp.zeros((n_pts,), dtype=jnp.float32),
        dir_x=jnp.asarray(dirs[:, 0], dtype=jnp.float32),
        dir_y=jnp.asarray(dirs[:, 1], dtype=jnp.float32),
        dir_z=jnp.zeros((n_pts,), dtype=jnp.float32),
        types=jnp.full(
            (n_pts,), datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32
        ),
        ids=jnp.full((n_pts,), 7, dtype=jnp.int32),
        valid=jnp.ones((n_pts,), dtype=jnp.bool_),
    )

    # 24 queries covering exterior near the degenerate vertex (10, 10),
    # exterior near the closing vertex (0, 0), and interior on-road points.
    angles_deg = np.linspace(-20.0, 110.0, 10)
    q_deg_ext = np.stack(
        [
            10.0 + 1.2 * np.cos(np.deg2rad(angles_deg)),
            10.0 + 1.2 * np.sin(np.deg2rad(angles_deg)),
            np.zeros_like(angles_deg),
        ],
        axis=-1,
    )
    angles_close = np.linspace(180.0, 270.0, 6)
    q_close_ext = np.stack(
        [
            0.0 + 1.2 * np.cos(np.deg2rad(angles_close)),
            0.0 + 1.2 * np.sin(np.deg2rad(angles_close)),
            np.zeros_like(angles_close),
        ],
        axis=-1,
    )
    q_int = np.array(
        [
            [8.8, 8.8, 0.0],
            [9.2, 9.2, 0.0],
            [1.0, 1.0, 0.0],
            [5.0, 5.0, 0.0],
            [9.5, 5.0, 0.0],
            [5.0, 9.5, 0.0],
            [0.5, 5.0, 0.0],
            [5.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    queries_f64 = np.concatenate([q_deg_ext, q_close_ext, q_int], axis=0)
    queries = jnp.asarray(queries_f64, dtype=jnp.float32)

    # Independent FP64 exact signed distance to the [0,10]x[0,10] square.
    qx, qy = queries_f64[:, 0], queries_f64[:, 1]
    dx_out = np.maximum(0.0, np.maximum(-qx, qx - 10.0))
    dy_out = np.maximum(0.0, np.maximum(-qy, qy - 10.0))
    outside_dist = np.hypot(dx_out, dy_out)
    inside_dist = np.minimum(np.minimum(qx, 10.0 - qx), np.minimum(qy, 10.0 - qy))
    expected_sdf = np.where((qx >= 0.0) & (qx <= 10.0) & (qy >= 0.0) & (qy <= 10.0), -inside_dist, outside_dist)

    with mode.precision_mode('math_exact'):
      # Q > 16 path (24 queries at once)
      sdf_large = np.asarray(
          roadgraph.compute_signed_distance_to_nearest_road_edge_point(queries, rg)
      )
      # Q <= 16 path (4 queries per call)
      sdf_small_chunks = [
          np.asarray(
              roadgraph.compute_signed_distance_to_nearest_road_edge_point(
                  queries[i : i + 4], rg
              )
          )
          for i in range(0, queries.shape[0], 4)
      ]
      sdf_small = np.concatenate(sdf_small_chunks, axis=0)

    self.assertAllClose(sdf_large, sdf_small, atol=1e-6, rtol=0.0)
    self.assertAllEqual(np.sign(sdf_large), np.sign(expected_sdf))
    self.assertAllClose(sdf_large, expected_sdf, atol=1e-5, rtol=0.0)

  def test_math_exact_large_global_coordinates_no_cancellation(self):
    """Slanted road edges at 1.5e4..1e6 m must stay < 1e-6 m accurate with 0 sign flips."""
    # Slanted unit tangent (3/5, 4/5) -> outward right normal (4/5, -3/5).
    tx, ty = 0.6, 0.8
    local_s = np.array([0.0, 20.0], dtype=np.float64)
    offsets_d = np.array(
        [-2.0, -0.5, -0.2, -0.05, 0.05, 0.2, 0.5, 2.0], dtype=np.float64
    )
    # Build 20 queries (> 16) and also verify slices of 4 (<= 16).
    t_samples = np.linspace(2.0, 18.0, 20, dtype=np.float64)
    d_samples = np.resize(offsets_d, 20)

    for shift in (1.5e4, 1.0e5, 1.0e6):
      px = (np.float64(shift) + local_s * tx).astype(np.float32)
      py = (np.float64(shift) + local_s * ty).astype(np.float32)
      # Exact FP64 coordinates of the actual FP32 vertices stored in RoadgraphPoints.
      px64 = px.astype(np.float64)
      py64 = py.astype(np.float64)
      seg_dx = px64[1] - px64[0]
      seg_dy = py64[1] - py64[0]
      seg_l = np.hypot(seg_dx, seg_dy)
      nx64, ny64 = seg_dy / seg_l, -seg_dx / seg_l
      tx64, ty64 = seg_dx / seg_l, seg_dy / seg_l

      qx = (px64[0] + t_samples * tx64 + d_samples * nx64).astype(np.float32)
      qy = (py64[0] + t_samples * ty64 + d_samples * ny64).astype(np.float32)
      # Exact FP64 signed distance from the actual FP32 query points to the FP32 segment.
      expected = (qx.astype(np.float64) - px64[0]) * nx64 + (
          qy.astype(np.float64) - py64[0]
      ) * ny64

      rg = datatypes.RoadgraphPoints(
          x=jnp.asarray(px),
          y=jnp.asarray(py),
          z=jnp.zeros_like(px),
          dir_x=jnp.full_like(px, np.float32(tx64)),
          dir_y=jnp.full_like(py, np.float32(ty64)),
          dir_z=jnp.zeros_like(px),
          types=jnp.full(
              px.shape, datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32
          ),
          ids=jnp.full(px.shape, 1, dtype=jnp.int32),
          valid=jnp.ones(px.shape, dtype=jnp.bool_),
      )
      q_arr = jnp.stack([jnp.asarray(qx), jnp.asarray(qy), jnp.zeros_like(qx)], axis=-1)

      with mode.precision_mode('math_exact'):
        sdf_all = np.asarray(
            roadgraph.compute_signed_distance_to_nearest_road_edge_point(q_arr, rg)
        )
        sdf_4 = np.asarray(
            roadgraph.compute_signed_distance_to_nearest_road_edge_point(q_arr[:4], rg)
        )

      self.assertAllEqual(np.sign(sdf_all), np.sign(expected))
      self.assertLess(float(np.max(np.abs(sdf_all - expected))), 1e-6)
      self.assertAllClose(sdf_4, sdf_all[:4], atol=1e-6, rtol=0.0)

  def test_math_exact_noncontiguous_same_id_polylines_small_and_large_q_match(
      self,
  ):
    """Q <= 16 and Q > 16 must match when one feature ID has non-contiguous runs."""
    # Case A: Two open runs sharing id=7 separated by a valid=False gap.
    # Run 1 (0..2): (0, 0) -> (10, 0) -> (10, 10)  (starts at (0, 0), open)
    # Gap (3): valid=False, id=7
    # Run 2 (4..5): (0, 10) -> (0, 0)              (ends at (0, 0), open)
    # Neither run is closed on its own, so neither may wrap across the gap.
    pts_a = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [5.0, 5.0],  # invalid gap with same id=7
            [0.0, 10.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    valid_a = np.array([True, True, True, False, True, True], dtype=bool)
    rg_a = datatypes.RoadgraphPoints(
        x=jnp.asarray(pts_a[:, 0]),
        y=jnp.asarray(pts_a[:, 1]),
        z=jnp.zeros((6,), dtype=jnp.float32),
        dir_x=jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        dir_y=jnp.array([0.0, 1.0, 1.0, 0.0, -1.0, -1.0], dtype=jnp.float32),
        dir_z=jnp.zeros((6,), dtype=jnp.float32),
        types=jnp.full(
            (6,), datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32
        ),
        ids=jnp.full((6,), 7, dtype=jnp.int32),
        valid=jnp.asarray(valid_a),
    )

    # 20 queries clustered around (0, 0) across all four quadrants (especially the
    # (-x, +y) and (+x, -y) sectors where a spurious wrap flips the sign).
    angles = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    queries = jnp.asarray(
        np.stack([0.8 * np.cos(angles), 0.8 * np.sin(angles), np.zeros(20)], -1),
        dtype=jnp.float32,
    )

    with mode.precision_mode('math_exact'):
      sdf_large = np.asarray(
          roadgraph.compute_signed_distance_to_nearest_road_edge_point(
              queries, rg_a
          )
      )
      sdf_small = np.concatenate(
          [
              np.asarray(
                  roadgraph.compute_signed_distance_to_nearest_road_edge_point(
                      queries[i : i + 4], rg_a
                  )
              )
              for i in range(0, 20, 4)
          ],
          axis=0,
      )
    self.assertAllEqual(np.sign(sdf_small), np.sign(sdf_large))
    self.assertAllClose(sdf_small, sdf_large, atol=1e-6, rtol=0.0)

    # Case B: Run 1 (0..1) is open starting at (0, 0); Gap (2) invalid; Run 2
    # (3..7) is a closed CCW square starting & ending at (0, 0) with the SAME id=7.
    # Run 2's end vertex must wrap to Run 2's own start (idx 3), NOT Run 1 (idx 0).
    pts_b = np.array(
        [
            [0.0, 0.0],
            [-10.0, 10.0],  # Run 1 direction differs sharply from Run 2's first edge
            [99.0, 99.0],   # invalid gap
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    valid_b = np.array(
        [True, True, False, True, True, True, True, True], dtype=bool
    )
    rg_b = datatypes.RoadgraphPoints(
        x=jnp.asarray(pts_b[:, 0]),
        y=jnp.asarray(pts_b[:, 1]),
        z=jnp.zeros((8,), dtype=jnp.float32),
        dir_x=jnp.zeros((8,), dtype=jnp.float32),
        dir_y=jnp.zeros((8,), dtype=jnp.float32),
        dir_z=jnp.zeros((8,), dtype=jnp.float32),
        types=jnp.full(
            (8,), datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32
        ),
        ids=jnp.full((8,), 7, dtype=jnp.int32),
        valid=jnp.asarray(valid_b),
    )

    with mode.precision_mode('math_exact'):
      sdf_b_large = np.asarray(
          roadgraph.compute_signed_distance_to_nearest_road_edge_point(
              queries, rg_b
          )
      )
      sdf_b_small = np.concatenate(
          [
              np.asarray(
                  roadgraph.compute_signed_distance_to_nearest_road_edge_point(
                      queries[i : i + 4], rg_b
                  )
              )
              for i in range(0, 20, 4)
          ],
          axis=0,
      )
    self.assertAllEqual(np.sign(sdf_b_small), np.sign(sdf_b_large))
    self.assertAllClose(sdf_b_small, sdf_b_large, atol=1e-6, rtol=0.0)

    # Also verify batched math_exact path (_signed_dist_batched_math_exact)
    # matches for both Q <= 16 (4 queries) and Q > 16 (20 queries).
    for rg_case, ref_sdf in ((rg_a, sdf_large), (rg_b, sdf_b_large)):
      edge_mask = rg_case.valid & datatypes.is_road_edge(rg_case.types)
      with mode.precision_mode('math_exact'):
        batched_large = np.asarray(
            roadgraph._signed_dist_batched_math_exact(
                queries[None, :, 0],
                queries[None, :, 1],
                queries[None, :, 2],
                rg_case.x[None, :],
                rg_case.y[None, :],
                rg_case.z[None, :],
                edge_mask[None, :],
                rg_case.dir_x[None, :],
                rg_case.dir_y[None, :],
                rg_case.ids[None, :],
                2.0,
            )[0]
        )
        batched_small = np.concatenate(
            [
                np.asarray(
                    roadgraph._signed_dist_batched_math_exact(
                        queries[None, i : i + 4, 0],
                        queries[None, i : i + 4, 1],
                        queries[None, i : i + 4, 2],
                        rg_case.x[None, :],
                        rg_case.y[None, :],
                        rg_case.z[None, :],
                        edge_mask[None, :],
                        rg_case.dir_x[None, :],
                        rg_case.dir_y[None, :],
                        rg_case.ids[None, :],
                        2.0,
                    )[0]
                )
                for i in range(0, 20, 4)
            ],
            axis=0,
        )
      self.assertAllEqual(np.sign(batched_small), np.sign(ref_sdf))
      self.assertAllClose(batched_small, ref_sdf, atol=1e-6, rtol=0.0)
      self.assertAllClose(batched_large, ref_sdf, atol=1e-6, rtol=0.0)

  def test_math_exact_non_pow2_z_stretch_winner_parity(self):
    """Winner segment sz_b uses the exact same z_stretch rounding as pass 1."""
    px = jnp.array([0.0, 5.0, 10.0, 20.0], dtype=jnp.float32)
    py = jnp.array([0.0, 0.0, 5.0, 5.0], dtype=jnp.float32)
    pz = jnp.array([0.1, 1.3, 2.7, 3.9], dtype=jnp.float32)
    dx = jnp.array([1.0, 0.70710677, 1.0, 1.0], dtype=jnp.float32)
    dy = jnp.array([0.0, 0.70710677, 0.0, 0.0], dtype=jnp.float32)
    ids = jnp.array([1, 1, 1, 2], dtype=jnp.int32)
    edge_mask = jnp.array([True, True, True, True], dtype=jnp.bool_)

    rng = np.random.default_rng(7)
    queries = jnp.asarray(
        np.stack(
            [
                rng.uniform(-2.0, 22.0, size=24),
                rng.uniform(-4.0, 9.0, size=24),
                rng.uniform(-0.5, 4.5, size=24),
            ],
            axis=-1,
        ),
        dtype=jnp.float32,
    )
    for z_stretch in (0.3, 1.7, 3.0):
      s1d = roadgraph._signed_dist_block_math_exact(
          queries[:, 0],
          queries[:, 1],
          queries[:, 2],
          px,
          py,
          pz,
          edge_mask,
          dx,
          dy,
          ids,
          z_stretch,
      )
      s1d_small = jnp.concatenate(
          [
              roadgraph._signed_dist_block_math_exact(
                  queries[i : i + 4, 0],
                  queries[i : i + 4, 1],
                  queries[i : i + 4, 2],
                  px,
                  py,
                  pz,
                  edge_mask,
                  dx,
                  dy,
                  ids,
                  z_stretch,
              )
              for i in range(0, 24, 4)
          ],
          axis=0,
      )
      sbat = roadgraph._signed_dist_batched_math_exact(
          queries[None, :, 0],
          queries[None, :, 1],
          queries[None, :, 2],
          px[None, :],
          py[None, :],
          pz[None, :],
          edge_mask[None, :],
          dx[None, :],
          dy[None, :],
          ids[None, :],
          z_stretch,
      )[0]
      self.assertAllClose(s1d, s1d_small, atol=0.0, rtol=0.0)
      self.assertAllClose(s1d, sbat, atol=0.0, rtol=0.0)


if __name__ == '__main__':
  unittest.main()

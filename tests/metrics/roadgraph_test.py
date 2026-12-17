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

  def test_active_road_edge_window_boundary_and_adversarial_parity(self):
    """Windowed road-edge path (P > 8192) must match full scan across edge cases."""
    num_pts = roadgraph._ROAD_EDGE_WINDOW_SIZE + 1024  # 9216 > 8192
    rng = np.random.default_rng(123)
    queries = jnp.asarray(
        np.stack(
            [
                rng.uniform(-5.0, 25.0, size=24),
                rng.uniform(-5.0, 25.0, size=24),
                rng.uniform(-1.0, 1.0, size=24),
            ],
            axis=-1,
        ),
        dtype=jnp.float32,
    )

    def _make_scene(kind: str):
      px = np.zeros(num_pts, dtype=np.float32)
      py = np.zeros(num_pts, dtype=np.float32)
      pz = np.zeros(num_pts, dtype=np.float32)
      dx = np.ones(num_pts, dtype=np.float32)
      dy = np.zeros(num_pts, dtype=np.float32)
      ids = np.arange(num_pts, dtype=np.int32)
      em = np.zeros(num_pts, dtype=bool)
      if kind == 'empty':
        pass
      elif kind == 'isolated_last':
        px[-1], py[-1] = 10.0, 5.0
        dx[-1], dy[-1] = 0.0, 1.0
        em[-1] = True
      elif kind == 'invalid_prev_same_id_and_ring':
        # Active span starts at idx 500 with an invalid gap at idx 499 sharing
        # id=77 and a distinct tangent, plus a closed CCW square inside window.
        base = 500
        ids[base - 1] = 77
        dx[base - 1], dy[base - 1] = -1.0, 0.0
        ring = np.array(
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            dtype=np.float32,
        )
        px[base : base + 5] = ring[:, 0]
        py[base : base + 5] = ring[:, 1]
        dx[base : base + 5] = np.array([1.0, 0.0, -1.0, 0.0, 1.0], dtype=np.float32)
        dy[base : base + 5] = np.array([0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float32)
        ids[base : base + 5] = 77
        em[base : base + 5] = True
      elif kind == 'exact_window_limit':
        # span_len == W - 1 (with pad_first = first_edge - 1) and isolated end.
        first = 100
        last = first - 1 + (roadgraph._ROAD_EDGE_WINDOW_SIZE - 1) - 1
        px[first], py[first] = 2.0, 2.0
        px[first + 1], py[first + 1] = 12.0, 2.0
        ids[first : first + 2] = 11
        em[first : first + 2] = True
        px[last], py[last] = 18.0, 14.0
        dx[last], dy[last] = 0.0, 1.0
        ids[last] = 22
        em[last] = True
      elif kind == 'scattered_fallback':
        # Span exceeds W - 1 -> forces _full fallback branch.
        px[10], py[10] = 1.0, 1.0
        px[11], py[11] = 6.0, 1.0
        ids[10:12] = 5
        em[10:12] = True
        px[num_pts - 2], py[num_pts - 2] = 20.0, 20.0
        px[num_pts - 1], py[num_pts - 1] = 22.0, 20.0
        ids[num_pts - 2 :] = 6
        em[num_pts - 2 :] = True
      return tuple(jnp.asarray(a) for a in (px, py, pz, em, dx, dy, ids))

    def _ref_algo(qx, qy, qz, p0x, p0y, p0z, em, dx_, dy_, ids):
      nearest = roadgraph._argmin_algo_1d(qx, qy, qz, p0x, p0y, p0z, em, 2.0)
      prior = jnp.maximum(0, nearest - 1)
      nx, ny = p0x[nearest], p0y[nearest]
      cp = (qx - nx) * dy_[nearest] - (qy - ny) * dx_[nearest]
      cpp = (qx - nx) * dy_[prior] - (qy - ny) * dx_[prior]
      sign = jnp.sign(jnp.where((ids[nearest] == ids[prior]) & (cpp < cp), cpp, cp))
      return jnp.sqrt((nx - qx) ** 2 + (ny - qy) ** 2) * sign

    cases = (
        'empty',
        'isolated_last',
        'invalid_prev_same_id_and_ring',
        'exact_window_limit',
        'scattered_fallback',
    )
    for kind in cases:
      p0x, p0y, p0z, em, dx_, dy_, ids = _make_scene(kind)
      # algo_exact: 1D + batched vs unwindowed reference (both Q=4 and Q=24).
      for q_slice in (queries[:4], queries):
        ref_a = _ref_algo(
            q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
            p0x, p0y, p0z, em, dx_, dy_, ids,
        )
        got_1d = roadgraph._signed_dist_block_algo_exact(
            q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
            p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
        )
        got_bat = roadgraph._signed_dist_batched_algo_exact(
            q_slice[None, :, 0], q_slice[None, :, 1], q_slice[None, :, 2],
            p0x[None, :], p0y[None, :], p0z[None, :], em[None, :],
            dx_[None, :], dy_[None, :], ids[None, :], 2.0,
        )[0]
        self.assertAllClose(got_1d, ref_a, atol=0.0, rtol=0.0)
        self.assertAllClose(got_bat, ref_a, atol=0.0, rtol=0.0)

      # math_exact: 1D + batched (Q=4 and Q=24) match active-compressed reference.
      active = np.flatnonzero(np.asarray(em))
      if active.size > 0:
        # Compare windowed P=9216 against unwindowed short array containing all active pts.
        lo = max(0, int(active[0]) - 1)
        hi = int(active[-1]) + 1
        if hi - lo <= roadgraph._ROAD_EDGE_WINDOW_SIZE:
          sx, sy, sz = p0x[lo:hi], p0y[lo:hi], p0z[lo:hi]
          sem, sdx, sdy, sids = em[lo:hi], dx_[lo:hi], dy_[lo:hi], ids[lo:hi]
          ref_m = roadgraph._signed_dist_block_math_exact(
              queries[:, 0], queries[:, 1], queries[:, 2],
              sx, sy, sz, sem, sdx, sdy, sids, 2.0,
          )
        else:
          ref_m = None
      else:
        # Empty roadgraph fallback uses index 0 (same as unwindowed 2-pt array).
        ref_m = roadgraph._signed_dist_block_math_exact(
            queries[:, 0], queries[:, 1], queries[:, 2],
            p0x[:2], p0y[:2], p0z[:2], em[:2], dx_[:2], dy_[:2], ids[:2], 2.0,
        )

      m_1d_24 = roadgraph._signed_dist_block_math_exact(
          queries[:, 0], queries[:, 1], queries[:, 2],
          p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
      )
      m_1d_4 = roadgraph._signed_dist_block_math_exact(
          queries[:4, 0], queries[:4, 1], queries[:4, 2],
          p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
      )
      m_bat_24 = roadgraph._signed_dist_batched_math_exact(
          queries[None, :, 0], queries[None, :, 1], queries[None, :, 2],
          p0x[None, :], p0y[None, :], p0z[None, :], em[None, :],
          dx_[None, :], dy_[None, :], ids[None, :], 2.0,
      )[0]
      m_bat_4 = roadgraph._signed_dist_batched_math_exact(
          queries[None, :4, 0], queries[None, :4, 1], queries[None, :4, 2],
          p0x[None, :], p0y[None, :], p0z[None, :], em[None, :],
          dx_[None, :], dy_[None, :], ids[None, :], 2.0,
      )[0]
      self.assertAllClose(m_1d_24, m_bat_24, atol=0.0, rtol=0.0)
      self.assertAllClose(m_1d_4, m_bat_4, atol=0.0, rtol=0.0)
      self.assertAllClose(m_1d_4, m_1d_24[:4], atol=0.0, rtol=0.0)
      if ref_m is not None:
        self.assertAllClose(m_1d_24, ref_m, atol=1e-6, rtol=0.0)

  def test_active_road_edge_window_overflow_inf_matches_global_zero(self):
    """When all valid road-edge sq_dist overflow to +inf, windowed picks global 0."""
    num_pts = roadgraph._ROAD_EDGE_WINDOW_SIZE + 1024
    px = np.zeros(num_pts, dtype=np.float32)
    py = np.zeros(num_pts, dtype=np.float32)
    pz = np.zeros(num_pts, dtype=np.float32)
    dx = np.zeros(num_pts, dtype=np.float32)
    dy = np.zeros(num_pts, dtype=np.float32)
    ids = np.arange(num_pts, dtype=np.int32)
    em = np.zeros(num_pts, dtype=bool)

    # Distinct index 0 vs window start (499) tangents so wrong index flips sign.
    dx[0], dy[0] = 0.0, 1.0
    base = 500
    dx[base - 1], dy[base - 1] = 0.0, -1.0
    px[base], py[base] = 0.0, 0.0
    px[base + 1], py[base + 1] = 10.0, 0.0
    dx[base : base + 2] = 1.0
    ids[base : base + 2] = 99
    em[base : base + 2] = True

    p0x, p0y, p0z, em_j, dx_j, dy_j, ids_j = (
        jnp.asarray(a) for a in (px, py, pz, em, dx, dy, ids)
    )
    # Queries at 1e20 overflow squared distance to +inf for every valid edge.
    q_far = jnp.broadcast_to(
        jnp.array([[1e20, 0.0, 0.0], [-1e20, 0.0, 0.0]], dtype=jnp.float32),
        (12, 2, 3),
    ).reshape(24, 3)

    # Unwindowed reference: index 0 has tangent (0, 1) -> sign(+1e20) = +1, (-1e20) = -1.
    nearest_ref = roadgraph._argmin_algo_1d(
        q_far[:, 0], q_far[:, 1], q_far[:, 2], p0x, p0y, p0z, em_j, 2.0
    )
    self.assertAllEqual(nearest_ref, jnp.zeros(24, dtype=jnp.int32))
    ref_sign = jnp.sign(q_far[:, 0] * dy_j[0] - q_far[:, 1] * dx_j[0])

    for q_slice in (q_far[:4], q_far):
      a_1d = roadgraph._signed_dist_block_algo_exact(
          q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
          p0x, p0y, p0z, em_j, dx_j, dy_j, ids_j, 2.0,
      )
      a_bat = roadgraph._signed_dist_batched_algo_exact(
          q_slice[None, :, 0], q_slice[None, :, 1], q_slice[None, :, 2],
          p0x[None, :], p0y[None, :], p0z[None, :], em_j[None, :],
          dx_j[None, :], dy_j[None, :], ids_j[None, :], 2.0,
      )[0]
      m_1d = roadgraph._signed_dist_block_math_exact(
          q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
          p0x, p0y, p0z, em_j, dx_j, dy_j, ids_j, 2.0,
      )
      m_bat = roadgraph._signed_dist_batched_math_exact(
          q_slice[None, :, 0], q_slice[None, :, 1], q_slice[None, :, 2],
          p0x[None, :], p0y[None, :], p0z[None, :], em_j[None, :],
          dx_j[None, :], dy_j[None, :], ids_j[None, :], 2.0,
      )[0]
      exp_sign = ref_sign[: q_slice.shape[0]]
      for out in (a_1d, a_bat, m_1d, m_bat):
        self.assertAllEqual(jnp.sign(out), exp_sign)

  def test_two_tier_window_16384_and_4corner_math_exact_parity(self):
    """2-tier 8192/16384 window & 4-corner 1-pass math_exact match unwindowed ref."""
    num_pts = 20000
    rng = np.random.default_rng(2026)
    queries = jnp.asarray(
        np.concatenate(
            [
                rng.uniform(-10.0, 20.0, size=(24, 2)).astype(np.float32),
                rng.uniform(-2.0, 2.0, size=(24, 1)).astype(np.float32),
            ],
            axis=-1,
        )
    )

    def _build_scene(span_kind: str):
      px = np.zeros(num_pts, dtype=np.float32)
      py = np.zeros(num_pts, dtype=np.float32)
      pz = np.zeros(num_pts, dtype=np.float32)
      dx = np.zeros(num_pts, dtype=np.float32)
      dy = np.zeros(num_pts, dtype=np.float32)
      ids = np.arange(num_pts, dtype=np.int32)
      em = np.zeros(num_pts, dtype=bool)
      if span_kind == 'tier1_compact':
        # Active span = 2000 (<= 8191 -> hits 8192 tier).
        s0, s1 = 1000, 3000
      elif span_kind == 'tier2_large_womd':
        # Active span = 14002 (8192 <= span <= 16383 -> hits 16384 tier).
        s0, s1 = 1500, 15500
      else:
        # Active span = 18502 (> 16383 -> hits full-array fallback).
        s0, s1 = 500, 19000
      # Place two valid road-edge segments at the endpoints of [s0, s1].
      px[s0 : s0 + 3] = [0.0, 10.0, 10.0]
      py[s0 : s0 + 3] = [0.0, 0.0, 10.0]
      pz[s0 : s0 + 3] = [0.5, 0.5, 0.5]
      dx[s0 : s0 + 3] = [1.0, 0.0, 0.0]
      dy[s0 : s0 + 3] = [0.0, 1.0, 1.0]
      ids[s0 : s0 + 3] = 77
      em[s0 : s0 + 3] = True

      px[s1 : s1 + 2] = [-5.0, -5.0]
      py[s1 : s1 + 2] = [0.0, 15.0]
      pz[s1 : s1 + 2] = [-0.25, -0.25]
      dx[s1 : s1 + 2] = [0.0, 0.0]
      dy[s1 : s1 + 2] = [1.0, 1.0]
      ids[s1 : s1 + 2] = 88
      em[s1 : s1 + 2] = True
      return tuple(jnp.asarray(a) for a in (px, py, pz, em, dx, dy, ids))

    for kind in ('tier1_compact', 'tier2_large_womd', 'tier3_overflow'):
      p0x, p0y, p0z, em, dx_, dy_, ids = _build_scene(kind)
      # Unwindowed references for both algo_exact and math_exact (bypassing 4-corner fast path).
      ref_algo_idx = roadgraph._argmin_algo_1d(
          queries[:, 0], queries[:, 1], queries[:, 2], p0x, p0y, p0z, em, 2.0
      )
      ref_math_idx = roadgraph._argmin_math_1d(
          queries[:, 0], queries[:, 1], queries[:, 2] * 2.0,
          p0x, p0y, p0z, em, ids, 2.0,
      )
      got_math_4_1d = roadgraph._argmin_math_1d(
          queries[:4, 0], queries[:4, 1], queries[:4, 2] * 2.0,
          p0x, p0y, p0z, em, ids, 2.0,
      )
      got_math_4_bat = roadgraph._argmin_math_batched(
          queries[None, :4, 0], queries[None, :4, 1], queries[None, :4, 2] * 2.0,
          p0x[None, :], p0y[None, :], p0z[None, :], em[None, :], ids[None, :], 2.0,
      )[0]
      self.assertAllEqual(got_math_4_1d, ref_math_idx[:4])
      self.assertAllEqual(got_math_4_bat, ref_math_idx[:4])
      self.assertEqual(ref_algo_idx.shape, (24,))

      # Full signed distances: 1D == batched, and Q=4 == Q=24[:4] bit-exact across all tiers!
      for q_slice in (queries[:4], queries):
        a_1d = roadgraph._signed_dist_block_algo_exact(
            q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
            p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
        )
        a_bat = roadgraph._signed_dist_batched_algo_exact(
            q_slice[None, :, 0], q_slice[None, :, 1], q_slice[None, :, 2],
            p0x[None, :], p0y[None, :], p0z[None, :], em[None, :],
            dx_[None, :], dy_[None, :], ids[None, :], 2.0,
        )[0]
        m_1d = roadgraph._signed_dist_block_math_exact(
            q_slice[:, 0], q_slice[:, 1], q_slice[:, 2],
            p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
        )
        m_bat = roadgraph._signed_dist_batched_math_exact(
            q_slice[None, :, 0], q_slice[None, :, 1], q_slice[None, :, 2],
            p0x[None, :], p0y[None, :], p0z[None, :], em[None, :],
            dx_[None, :], dy_[None, :], ids[None, :], 2.0,
        )[0]
        self.assertAllClose(a_1d, a_bat, atol=0.0, rtol=0.0)
        self.assertAllClose(m_1d, m_bat, atol=0.0, rtol=0.0)
        if q_slice.shape[0] == 4:
          m_full_24 = roadgraph._signed_dist_block_math_exact(
              queries[:, 0], queries[:, 1], queries[:, 2],
              p0x, p0y, p0z, em, dx_, dy_, ids, 2.0,
          )
          self.assertAllClose(m_1d, m_full_24[:4], atol=0.0, rtol=0.0)
          self.assertAllClose(m_bat, m_full_24[:4], atol=0.0, rtol=0.0)

    # NaN query parity in 4-corner _argmin_4way_reducer (NaN wins identically to jnp.argmin).
    p0x, p0y, p0z, em, dx_, dy_, ids = _build_scene('tier1_compact')
    q_nan = queries[:4].at[2, 0].set(jnp.nan)
    q_nan_24 = queries.at[2, 0].set(jnp.nan)
    ref_nan = roadgraph._argmin_math_1d(
        q_nan_24[:, 0], q_nan_24[:, 1], q_nan_24[:, 2] * 2.0,
        p0x, p0y, p0z, em, ids, 2.0,
    )[:4]
    got_nan_1d = roadgraph._argmin_math_1d(
        q_nan[:, 0], q_nan[:, 1], q_nan[:, 2] * 2.0,
        p0x, p0y, p0z, em, ids, 2.0,
    )
    got_nan_bat = roadgraph._argmin_math_batched(
        q_nan[None, :, 0], q_nan[None, :, 1], q_nan[None, :, 2] * 2.0,
        p0x[None, :], p0y[None, :], p0z[None, :], em[None, :], ids[None, :], 2.0,
    )[0]
    self.assertAllEqual(got_nan_1d, ref_nan)
    self.assertAllEqual(got_nan_bat, ref_nan)

  def test_math_exact_4corner_mixed_f64_query_f32_roadgraph_x64(self):
    """4-corner math_exact handles float64 queries/trajectory vs float32 roadgraph."""
    import jax

    with jax.enable_x64(), mode.precision_mode('math_exact'):
      # Roadgraph stays float32 (matching WOMD dataloader output).
      p_x = jnp.array([0.0, 10.0, 10.0, 0.0], dtype=jnp.float32)
      p_y = jnp.array([0.0, 0.0, 10.0, 10.0], dtype=jnp.float32)
      p_z = jnp.zeros((4,), dtype=jnp.float32)
      rg_f32 = datatypes.RoadgraphPoints(
          x=p_x,
          y=p_y,
          z=p_z,
          dir_x=jnp.array([1.0, 0.0, -1.0, 0.0], dtype=jnp.float32),
          dir_y=jnp.array([0.0, 1.0, 0.0, -1.0], dtype=jnp.float32),
          dir_z=jnp.zeros((4,), dtype=jnp.float32),
          types=jnp.full(
              (4,), datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32
          ),
          ids=jnp.full((4,), 42, dtype=jnp.int32),
          valid=jnp.ones((4,), dtype=jnp.bool_),
      )

      # 1D compute_signed_distance_to_nearest_road_edge_point with 4 float64 queries.
      q_f64 = jnp.array(
          [
              [5.0, 2.0, 0.0],
              [5.0, -2.0, 0.0],
              [12.0, 5.0, 0.0],
              [2.0, 8.0, 0.0],
          ],
          dtype=jnp.float64,
      )
      sd_1d = jax.jit(roadgraph.compute_signed_distance_to_nearest_road_edge_point)(
          q_f64, rg_f32
      )
      rg_f64 = jax.tree_util.tree_map(
          lambda a: a.astype(jnp.float64) if a.dtype == jnp.float32 else a,
          rg_f32,
      )
      sd_1d_ref = jax.jit(
          roadgraph.compute_signed_distance_to_nearest_road_edge_point
      )(q_f64, rg_f64)
      self.assertEqual(sd_1d.dtype, jnp.float64)
      self.assertAllClose(sd_1d, sd_1d_ref, atol=1e-6, rtol=1e-6)

      # Batched is_offroad with float64 Trajectory (1 agent = 4 corners) vs float32 roadgraph.
      traj_f64 = datatypes.Trajectory(
          x=jnp.array([[[5.0]], [[5.0]]], dtype=jnp.float64),
          y=jnp.array([[[5.0]], [[-3.0]]], dtype=jnp.float64),
          z=jnp.zeros((2, 1, 1), dtype=jnp.float64),
          vel_x=jnp.zeros((2, 1, 1), dtype=jnp.float64),
          vel_y=jnp.zeros((2, 1, 1), dtype=jnp.float64),
          yaw=jnp.zeros((2, 1, 1), dtype=jnp.float64),
          valid=jnp.ones((2, 1, 1), dtype=jnp.bool_),
          timestamp_micros=jnp.zeros((2, 1, 1), dtype=jnp.int32),
          length=jnp.full((2, 1, 1), 4.0, dtype=jnp.float64),
          width=jnp.full((2, 1, 1), 2.0, dtype=jnp.float64),
          height=jnp.full((2, 1, 1), 1.5, dtype=jnp.float64),
      )
      rg_f32_bat = jax.tree_util.tree_map(
          lambda a: jnp.stack([a, a], axis=0), rg_f32
      )
      rg_f64_bat = jax.tree_util.tree_map(
          lambda a: jnp.stack([a, a], axis=0), rg_f64
      )
      off_mixed = jax.jit(roadgraph.is_offroad)(traj_f64, rg_f32_bat)
      off_ref = jax.jit(roadgraph.is_offroad)(traj_f64, rg_f64_bat)
      self.assertAllEqual(off_mixed, off_ref)
      self.assertAllEqual(off_mixed, jnp.array([[False], [True]]))


if __name__ == '__main__':
  unittest.main()

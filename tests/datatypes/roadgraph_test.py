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

import functools
import unittest

import jax
import jax.numpy as jnp

from waymax import config as _config
from waymax.dataloader import womd_dataloader
from waymax.datatypes import observation, operations, roadgraph, simulator_state
from waymax.utils import test_utils

TEST_DATA_PATH = test_utils.ROUTE_DATA_PATH


class RoadgraphTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    self.rg = roadgraph.RoadgraphPoints(
        x=jnp.array([0], dtype=jnp.float32),
        y=jnp.array([1], dtype=jnp.float32),
        z=jnp.array([2], dtype=jnp.float32),
        dir_x=jnp.array([3], dtype=jnp.float32),
        dir_y=jnp.array([4], dtype=jnp.float32),
        dir_z=jnp.array([5], dtype=jnp.float32),
        types=jnp.array([6], dtype=jnp.int32),
        ids=jnp.array([7], dtype=jnp.int32),
        valid=jnp.array([True], dtype=jnp.bool_),
    )
    self.rg.validate()

  def test_top_k_roadgraph_returns_correct_output_fewer_points(self):
    xyz_and_direction = jnp.array(
        [
            [2.0, 2.0, 2.0, 0.0, 0.0],
            [3.0, 3.0, 3.0, 2.0, 2.0],
            [2.7, 2.7, 3.0, 3.0, 3.0],
        ],
        dtype=jnp.float32,
    )

    types_ids = jnp.array([[1, 0], [3, 1], [0, 0]], dtype=jnp.int32)

    valid = jnp.array([True, True, False])

    roadgraph_single = roadgraph.RoadgraphPoints(
        x=xyz_and_direction[..., 0],
        y=xyz_and_direction[..., 1],
        z=xyz_and_direction[..., 2],
        dir_x=xyz_and_direction[..., 3],
        dir_y=xyz_and_direction[..., 4],
        dir_z=xyz_and_direction[..., 5],
        types=types_ids[..., 0],
        ids=types_ids[..., 1],
        valid=valid,
    )
    # Creates two copies of road graph data for testing.
    rg = jax.tree_util.tree_map(
        lambda x: jnp.repeat(x[jnp.newaxis, :], repeats=2, axis=0),
        roadgraph_single,
    )
    reference = jnp.array([[2.1, 2.1], [2.7, 2.7]])

    top_k_roadgraph = roadgraph.filter_topk_roadgraph_points(
        rg, reference, topk=1
    )
    self.assertAllClose(top_k_roadgraph.x, jnp.array([[2.0], [3.0]]))
    self.assertAllClose(
        top_k_roadgraph.types, jnp.array([[1], [3]], dtype=jnp.int32)
    )
    self.assertAllClose(
        top_k_roadgraph.valid, jnp.array([[True], [True]], dtype=jnp.int32)
    )

  @test_utils.parameters(((),), ((2, 1),))
  def test_filter_roadgraph_points_with_jit_produces_same_results(
      self, batch_dims
  ):
    config = _config.DatasetConfig(
        path=TEST_DATA_PATH,
        max_num_objects=8,
        batch_dims=batch_dims,
        data_format=_config.DataFormat.TFRECORD,
    )
    state_t0 = next(womd_dataloader.simulator_state_generator(config))
    state_t10 = simulator_state.update_state_by_log(state_t0, 10)

    global_obs = observation.global_observation_from_state(
        state_t10,
        obs_num_steps=5,
        num_obj=config.max_num_objects,
    )
    # Shape: (..., num_agents, num_timesteps=1, 2)
    reference_xy = operations.dynamic_slice(
        state_t10.sim_trajectory.xy, state_t10.timestep, 1, axis=-2
    )
    # Shape: (..., num_agents, 2)
    reference_xy = reference_xy[..., 0, :]
    filter_fn = functools.partial(
        roadgraph.filter_topk_roadgraph_points,
        reference_points=reference_xy,
        topk=2000,
    )
    roadgraph_topk = filter_fn(global_obs.roadgraph_static_points)
    jit_roadgraph_topk = jax.jit(filter_fn)(global_obs.roadgraph_static_points)
    self.assertEqual(roadgraph_topk, jit_roadgraph_topk)

  def test_roadgraph_structure_shapes_are_reported_correctly(self):
    rg = roadgraph.RoadgraphPoints(
        x=jnp.zeros((10, 100)),
        y=jnp.zeros((10, 100)),
        z=jnp.zeros((10, 100)),
        dir_x=jnp.zeros((10, 100)),
        dir_y=jnp.zeros((10, 100)),
        dir_z=jnp.zeros((10, 100)),
        types=jnp.zeros((10, 100)),
        ids=jnp.zeros((10, 100)),
        valid=jnp.zeros((10, 100)),
    )
    self.assertAllEqual(rg.shape, (10, 100))
    self.assertEqual(rg.num_points, 100)

  def test_roadgraph_xy_returns_correct_values(self):
    self.assertAllClose(self.rg.xy, jnp.array([[0, 1]]))

  def test_roadgraph_xyz_returns_correct_values(self):
    self.assertAllClose(self.rg.xyz, jnp.array([[0, 1, 2]]))

  def test_roadgraph_dir_xy_returns_correct_values(self):
    self.assertAllClose(self.rg.dir_xy, jnp.array([[3, 4]]))

  def test_roadgraph_dir_xyz_returns_correct_values(self):
    self.assertAllClose(self.rg.dir_xyz, jnp.array([[3, 4, 5]]))

  def test_roadgraph_equality_returns_correctly(self):
    with self.subTest('Equality=True'):
      self.assertEqual(self.rg, self.rg)
    with self.subTest('Equality=False'):
      self.assertNotEqual(self.rg, self.rg.replace(x=jnp.array([1])))

  def test_roadgraph_validate_asserts_if_improperly_created(self):
    with self.subTest('IdsWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(x=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(y=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(z=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(dir_x=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(dir_y=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(dir_z=jnp.zeros((1), dtype=jnp.int32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(types=jnp.zeros((1), dtype=jnp.float32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(ids=jnp.zeros((1), dtype=jnp.float32)).validate()
    with self.subTest('ObjectTypesWrongType'), self.assertRaises(AssertionError):
      self.rg.replace(valid=jnp.zeros((1), dtype=jnp.float32)).validate()

    with self.subTest('ShapesNotTheSame'):
      error = (
          'Arrays have different shapes: [(1,), (1,), (1,), (1,), (1,), '
          '(1,), (1,), (1,), (1, 1)].'
      )
      with self.assertRaisesWithLiteralMatch(AssertionError, error):
        self.rg.replace(valid=jnp.zeros((1, 1), dtype=jnp.bool_)).validate()

  def test_topk_sort_threshold_exact_parity_with_ties_and_invalids(self):
    """sort_key_val (k >= 256) and top_k (k < 256) match lax.top_k bit-exact."""
    import numpy as np

    rng = np.random.default_rng(7)
    num_pts = 1024
    # Include deliberate duplicate coordinates (ties) and invalid entries.
    x = rng.choice(np.linspace(-20.0, 20.0, 32, dtype=np.float32), size=(2, num_pts))
    y = rng.choice(np.linspace(-20.0, 20.0, 32, dtype=np.float32), size=(2, num_pts))
    valid = rng.uniform(size=(2, num_pts)) > 0.3
    # Make batch 1 completely invalid to verify +inf tie ordering.
    valid[1, :] = False
    rg = roadgraph.RoadgraphPoints(
        x=jnp.asarray(x),
        y=jnp.asarray(y),
        z=jnp.zeros((2, num_pts), dtype=jnp.float32),
        dir_x=jnp.ones((2, num_pts), dtype=jnp.float32),
        dir_y=jnp.zeros((2, num_pts), dtype=jnp.float32),
        dir_z=jnp.zeros((2, num_pts), dtype=jnp.float32),
        types=jnp.ones((2, num_pts), dtype=jnp.int32),
        ids=jnp.broadcast_to(jnp.arange(num_pts, dtype=jnp.int32), (2, num_pts)),
        valid=jnp.asarray(valid),
    )
    ref_pt = jnp.array([[1.5, -2.5], [0.0, 0.0]], dtype=jnp.float32)
    sq_ref = jnp.where(
        rg.valid,
        roadgraph._squared_l2_2d(ref_pt, rg.x, rg.y),
        jnp.inf,
    )
    for k in (1, 128, 255, 256, 512):
      _, exp_idx = jax.lax.top_k(-sq_ref, k)
      got_eager = roadgraph.filter_topk_roadgraph_points(rg, ref_pt, topk=k)
      got_jit = jax.jit(
          functools.partial(roadgraph.filter_topk_roadgraph_points, topk=k)
      )(rg, ref_pt)
      self.assertAllEqual(got_eager.ids, exp_idx)
      self.assertAllEqual(got_jit.ids, exp_idx)

    # Multi-query parity across threshold as well.
    multi_ref = jnp.array(
        [[[1.5, -2.5], [-5.0, 4.0]], [[0.0, 0.0], [3.0, 3.0]]], dtype=jnp.float32
    )
    for k in (64, 256, 300):
      mq_got = jax.jit(
          functools.partial(
              roadgraph.filter_topk_roadgraph_points_multi_query, topk=k
          )
      )(rg, multi_ref)
      for m in range(2):
        sq_m = roadgraph.filter_topk_roadgraph_points(rg, multi_ref[:, m, :], k)
        self.assertAllEqual(mq_got.ids[:, m, :], sq_m.ids)

  def test_topk_negative_and_positive_nan_parity_across_threshold(self):
    """-NaN and +NaN sort identically (last) for k=255 and k=256 (eager & JIT)."""
    import numpy as np

    num_pts = 300
    d = np.linspace(1.0, 300.0, num_pts, dtype=np.float32)
    neg_nan = np.uint32(0xFFC00000).view(np.float32)
    pos_nan = np.uint32(0x7FC00000).view(np.float32)
    d[5] = neg_nan
    d[17] = pos_nan
    d[40] = np.float32(np.inf)
    d_jax = jnp.asarray(d)[jnp.newaxis, :]

    idx_255_eager = roadgraph._topk_smallest_indices(d_jax, 255)
    idx_256_eager = roadgraph._topk_smallest_indices(d_jax, 256)
    idx_255_jit = jax.jit(
        functools.partial(roadgraph._topk_smallest_indices, topk=255)
    )(d_jax)
    idx_256_jit = jax.jit(
        functools.partial(roadgraph._topk_smallest_indices, topk=256)
    )(d_jax)

    self.assertAllEqual(idx_255_eager, idx_256_eager[:, :255])
    self.assertAllEqual(idx_255_jit, idx_256_jit[:, :255])
    self.assertAllEqual(idx_255_eager, idx_255_jit)
    self.assertAllEqual(idx_256_eager, idx_256_jit)
    # Neither -NaN (idx 5) nor +NaN (idx 17) may appear before finite entries.
    self.assertNotIn(5, np.asarray(idx_256_jit[0]).tolist())
    self.assertNotIn(17, np.asarray(idx_256_jit[0]).tolist())

  def test_topk_backend_dispatch_gpu_vs_cpu_parity(self):
    """GPU direct top_k and CPU sort_key_val paths return identical indices."""
    from unittest import mock

    import numpy as np

    rng = np.random.default_rng(99)
    d = rng.choice(np.linspace(0.0, 50.0, 20, dtype=np.float32), size=(2, 600))
    d[0, 3] = np.uint32(0xFFC00000).view(np.float32)  # -NaN
    d[0, 9] = np.uint32(0x7FC00000).view(np.float32)  # +NaN
    d[1, 12] = np.float32(np.inf)
    d_j = jnp.asarray(d)

    for k in (64, 255, 256, 400):
      with mock.patch.object(jax, 'default_backend', return_value='cpu'):
        idx_cpu = jax.jit(
            functools.partial(roadgraph._topk_smallest_indices, topk=k)
        )(d_j)
      with mock.patch.object(jax, 'default_backend', return_value='gpu'):
        idx_gpu = jax.jit(
            functools.partial(roadgraph._topk_smallest_indices, topk=k)
        )(d_j)
      self.assertAllEqual(idx_cpu, idx_gpu)


if __name__ == '__main__':
  unittest.main()

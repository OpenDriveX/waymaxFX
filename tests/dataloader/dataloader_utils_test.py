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

import jax.numpy as jnp
import numpy as np

import waymax
from waymax import config as _config
from waymax.dataloader import dataloader_utils, womd_dataloader
from waymax.utils import test_utils


class DataloaderUtilsTest(test_utils.TestCase):

  def test_dataloader_without_batch_dim(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        aggregate_timesteps=False,
    )
    preprocess_fn = functools.partial(
        womd_dataloader.preprocess_serialized_womd_data, config=config
    )
    dataset = dataloader_utils.tf_examples_dataset(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        preprocess_fn=preprocess_fn,
    )
    # Check consistency with WOMD original data format.
    self.assertEqual(dataset.element_spec['state/past/x'].shape, (128, 10))
    self.assertEqual(dataset.element_spec['state/current/x'].shape, (128, 1))
    self.assertEqual(dataset.element_spec['state/future/x'].shape, (128, 80))
    self.assertEqual(
        dataset.element_spec['traffic_light_state/past/x'].shape, (10, 16)
    )
    self.assertEqual(
        dataset.element_spec['roadgraph_samples/id'].shape,
        (30000, 1),
    )
    # Deterministic check on a sample value
    example = dataset.take(1).get_single_element()
    self.assertTupleEqual(
        tuple(example['state/past/x'][0, :3]), (1120.4044, 1119.4, 1118.4131)
    )

  def test_dataloader_with_two_batch_dim(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        aggregate_timesteps=False,
    )
    preprocess_fn = functools.partial(
        womd_dataloader.preprocess_serialized_womd_data, config=config
    )
    dataset = dataloader_utils.tf_examples_dataset(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        preprocess_fn=preprocess_fn,
        batch_dims=(2, 1),
    )
    self.assertEqual(
        dataset.element_spec['state/past/x'].shape, (2, 1, 128, 10)
    )
    self.assertEqual(
        dataset.element_spec['state/current/x'].shape, (2, 1, 128, 1)
    )
    self.assertEqual(
        dataset.element_spec['state/future/x'].shape, (2, 1, 128, 80)
    )
    self.assertEqual(
        dataset.element_spec['traffic_light_state/past/x'].shape, (2, 1, 10, 16)
    )
    self.assertEqual(
        dataset.element_spec['roadgraph_samples/id'].shape,
        (2, 1, 30000, 1),
    )
    # Deterministic check on a sample value
    example = dataset.take(1).get_single_element()
    self.assertTupleEqual(
        tuple(example['state/past/x'][0, 0, 0, :3]),
        (1120.4044, 1119.4, 1118.4131),
    )

  def test_dataloader_with_time_aggregated(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        aggregate_timesteps=True,
    )
    preprocess_fn = functools.partial(
        womd_dataloader.preprocess_serialized_womd_data, config=config
    )
    dataset = dataloader_utils.tf_examples_dataset(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        preprocess_fn=preprocess_fn,
    )
    self.assertEqual(dataset.element_spec['state/all/x'].shape, (128, 91))
    self.assertEqual(
        dataset.element_spec['traffic_light_state/all/x'].shape, (91, 16)
    )
    self.assertEqual(
        dataset.element_spec['roadgraph_samples/id'].shape,
        (30000, 1),
    )
    # Deterministic check on a sample value
    example = dataset.take(1).get_single_element()
    self.assertTupleEqual(
        tuple(example['state/all/x'][0, :3]), (1120.4044, 1119.4, 1118.4131)
    )

  def test_get_data_generator_postprocess_cross_mode_isolation(self):
    """Custom postprocess_fn reading is_math_exact() must not share JIT cache across modes."""
    base_cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        aggregate_timesteps=True,
        repeat=None,
    )
    preprocess_fn = functools.partial(
        womd_dataloader.preprocess_serialized_womd_data, config=base_cfg
    )

    def mode_sensitive_postprocess(example):
      x = example['state/all/x'][0, 0]
      offset = jnp.float32(1000.0) if waymax.is_math_exact() else jnp.float32(0.0)
      return x, x + offset

    # 1. Non-distributed cached postprocess across algo_exact -> math_exact -> algo_exact.
    with waymax.precision_mode('algo_exact'):
      x_a1, val_a1 = (
          float(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  base_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    with waymax.precision_mode('math_exact'):
      x_m1, val_m1 = (
          float(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  base_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    with waymax.precision_mode('algo_exact'):
      x_a2, val_a2 = (
          float(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  base_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    self.assertAllClose(val_a1 - x_a1, 0.0, atol=0.0)
    self.assertAllClose(val_m1 - x_m1, 1000.0, atol=1e-3)
    self.assertAllClose(val_a2 - x_a2, 0.0, atol=0.0)

    # 2. Distributed cached postprocess across algo_exact -> math_exact -> algo_exact.
    dist_cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        aggregate_timesteps=True,
        distributed=True,
        repeat=None,
    )
    with waymax.precision_mode('algo_exact'):
      dx_a1, d_a1 = (
          np.asarray(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  dist_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    with waymax.precision_mode('math_exact'):
      dx_m1, d_m1 = (
          np.asarray(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  dist_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    with waymax.precision_mode('algo_exact'):
      dx_a2, d_a2 = (
          np.asarray(v)
          for v in next(
              dataloader_utils.get_data_generator(
                  dist_cfg, preprocess_fn, mode_sensitive_postprocess
              )
          )
      )
    self.assertAllClose(d_a1 - dx_a1, np.zeros_like(d_a1), atol=0.0)
    self.assertAllClose(d_m1 - dx_m1, np.full_like(d_m1, 1000.0), atol=1e-3)
    self.assertAllClose(d_a2 - dx_a2, np.zeros_like(d_a2), atol=0.0)

    # 3. Unhashable callable postprocess_fn toggling modes mid-iteration.
    class _UnhashablePostprocess:
      __hash__ = None  # type: ignore[assignment]

      def __call__(self, example):
        return mode_sensitive_postprocess(example)

    gen = dataloader_utils.get_data_generator(
        base_cfg, preprocess_fn, _UnhashablePostprocess()
    )
    with waymax.precision_mode('algo_exact'):
      ux_a, u_a = (float(v) for v in next(gen))
    with waymax.precision_mode('math_exact'):
      ux_m, u_m = (float(v) for v in next(gen))
    with waymax.precision_mode('algo_exact'):
      ux_a2, u_a2 = (float(v) for v in next(gen))
    self.assertAllClose(u_a - ux_a, 0.0, atol=0.0)
    self.assertAllClose(u_m - ux_m, 1000.0, atol=1e-3)
    self.assertAllClose(u_a2 - ux_a2, 0.0, atol=0.0)

  def test_c_extension_linux_elf_links_libm_no_undefined_math_symbols(self):
    """Linux C99 extension must link libm and have no unresolved non-Python symbols."""
    import shutil
    import subprocess
    import sys

    from waymax.dataloader import proto_wire

    if not sys.platform.startswith('linux') or not proto_wire.HAS_C_ACCELERATOR:
      self.skipTest('Linux C accelerator not active')
    so_path = proto_wire._proto_wire_c.__file__  # type: ignore[attr-defined]
    self.assertTrue(so_path and so_path.endswith('.so'))
    if shutil.which('readelf'):
      out = subprocess.check_output(['readelf', '-d', so_path], text=True)
      self.assertIn('libm.so', out)
      self.assertNotIn('RPATH', out)
      self.assertNotIn('RUNPATH', out)
    if shutil.which('ldd'):
      proc = subprocess.run(
          ['ldd', '-r', so_path], capture_output=True, text=True, check=False
      )
      combined = proc.stdout + '\n' + proc.stderr
      bad_undefs = [
          line
          for line in combined.splitlines()
          if 'undefined symbol:' in line and 'Py' not in line
      ]
      self.assertEqual(bad_undefs, [], msg=f'Unexpected unresolved symbols: {bad_undefs}')

  def test_early_close_joins_producer_and_releases_mmaps(self):
    """Closing dataset or generator early joins worker threads and unmaps files immediately."""
    import os
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
      tf_copy = os.path.join(tmpdir, 'route_copy.tfrecord')
      shutil.copyfile(test_utils.ROUTE_DATA_PATH, tf_copy)

      cfg = _config.DatasetConfig(
          path=tf_copy,
          data_format=_config.DataFormat.TFRECORD,
          max_num_objects=32,
          include_sdc_paths=True,
          num_paths=test_utils.ROUTE_NUM_PATHS,
          num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
          batch_dims=(2,),
          shuffle_seed=42,
          shuffle_buffer_size=8,
          repeat=None,
      )
      # 1. Raw ExamplesDataset early close.
      preprocess_fn = womd_dataloader._make_sim_state_preprocess_fn(cfg)
      ds = dataloader_utils.tf_examples_dataset(
          path=tf_copy,
          data_format=cfg.data_format,
          preprocess_fn=preprocess_fn,
          shuffle_seed=cfg.shuffle_seed,
          shuffle_buffer_size=cfg.shuffle_buffer_size,
          repeat=None,
          batch_dims=(2,),
      )
      it = iter(ds)
      _ = next(it)
      it.close()
      if os.path.exists('/proc/self/maps'):
        with open('/proc/self/maps', encoding='utf-8') as f:
          maps_txt = f.read()
        self.assertNotIn(tf_copy, maps_txt)

      # 2. simulator_state_generator early close after async prefetch starts.
      gen = womd_dataloader.simulator_state_generator(cfg)
      _ = next(gen)
      _ = next(gen)
      gen.close()
      if os.path.exists('/proc/self/maps'):
        with open('/proc/self/maps', encoding='utf-8') as f:
          maps_txt = f.read()
        self.assertNotIn(tf_copy, maps_txt)
      os.remove(tf_copy)

  def test_distributed_and_custom_postprocess_dropping_keys_safe(self):
    """Distributed and key-dropping custom postprocess_fn run safely without buffer races."""
    base_cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(2,),
        distributed=True,
        repeat=None,
    )
    preprocess_fn = womd_dataloader._make_sim_state_preprocess_fn(base_cfg)

    # Custom postprocess_fn dropping all input keys except one scalar.
    def drop_most_keys(example):
      return example['state/all/x'][..., 0, 0]

    gen = dataloader_utils.get_data_generator(
        base_cfg, preprocess_fn, drop_most_keys
    )
    vals = [np.asarray(next(gen)) for _ in range(4)]
    gen.close()
    for v in vals:
      self.assertTrue(np.all(np.isfinite(v)))

    # Distributed built-in simulator_state_generator (recycling + sync on sharded inputs).
    sim_gen = womd_dataloader.simulator_state_generator(base_cfg)
    states = [next(sim_gen) for _ in range(4)]
    sim_gen.close()
    self.assertEqual(len(states), 4)
    for st in states:
      self.assertEqual(st.shape[1:], (2,))


if __name__ == '__main__':
  unittest.main()

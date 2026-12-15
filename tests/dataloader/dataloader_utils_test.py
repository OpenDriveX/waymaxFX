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


if __name__ == '__main__':
  unittest.main()

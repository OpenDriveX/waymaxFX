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

"""Tests for womd_dataloader."""

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import jax
import numpy as np

from waymax import config as _config
from waymax.dataloader import proto_wire, tfrecord, womd_dataloader, womd_factories
from waymax.utils import test_utils


def _mock_rlimit_memlock(soft: int, hard: int):
  """Cross-platform mock for POSIX resource.getrlimit (works on Windows too)."""
  fake_res = types.SimpleNamespace(
      RLIMIT_MEMLOCK=8,
      RLIM_INFINITY=-1,
      getrlimit=lambda _r: (soft, hard),
  )
  return mock.patch.dict(sys.modules, {'resource': fake_res})


class WomdDataloaderTest(test_utils.TestCase):

  def test_example_state_is_consistent_with_real_data(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        data_format=_config.DataFormat.TFRECORD,
    )
    dummy_state = test_utils.make_zeros_state(config=config)
    data_iter = womd_dataloader.simulator_state_generator(config=config)
    real_state = next(data_iter)
    flags = jax.tree_util.tree_map(
        lambda x, y: (x.shape == y.shape) & (x.dtype == y.dtype),
        dummy_state,
        real_state,
    )
    self.assertTrue(jax.tree_util.tree_all(flags))

  @test_utils.parameters(True, False)
  def test_simulator_state_generator_runs_end2end(self, distributed):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        distributed=distributed,
        data_format=_config.DataFormat.TFRECORD,
    )
    data_iter = womd_dataloader.simulator_state_generator(config=config)
    example = next(data_iter)
    if distributed:
      exp_shape = (jax.local_device_count(),) + (32, 91, 2)
      example_value = example.log_trajectory.xy[0, 0, :3, 0]
    else:
      exp_shape = (32, 91, 2)
      example_value = example.log_trajectory.xy[0, :3, 0]
    self.assertEqual(example.log_trajectory.xy.shape, exp_shape)
    # Deterministic check on a sample value
    self.assertEqual(tuple(example_value), (1120.4044, 1119.4, 1118.4131))

  def test_raises_error_if_include_sdc_paths_without_dims(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        include_sdc_paths=True,
        batch_dims=(1, 2),
        num_paths=None,
        num_points_per_path=None,
    )

    with self.assertRaises(ValueError):
      next(womd_dataloader.simulator_state_generator(config=config))

  def test_route_in_sim_state(self):
    batch_dims = (1, 2)
    route_num_paths = 30
    route_num_points_per_path = 200
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        include_sdc_paths=True,
        batch_dims=batch_dims,
        num_paths=route_num_paths,
        num_points_per_path=route_num_points_per_path,
    )
    data_iter = womd_dataloader.simulator_state_generator(config=config)
    sim_state = next(data_iter)
    self.assertEqual(
        sim_state.sdc_paths.shape,
        batch_dims + (route_num_paths, route_num_points_per_path),
    )
    self.assertEqual(
        tuple(sim_state.sdc_paths.x[0, 0, 0, :3]),
        (1210.6556, 1209.6846, 1208.7137),
    )

  def test_compact_mmap_generator_matches_full_decode_bit_exact(self):
    config = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(4,),
        repeat=1,
    )
    raw4 = list(tfrecord.iter_tfrecord_bytes([test_utils.ROUTE_DATA_PATH]))[:4]
    ref_dict = tfrecord._stack_batch([
        womd_dataloader.preprocess_serialized_womd_data(r, config)
        for r in raw4
    ])
    ref_state = womd_factories.simulator_state_from_womd_dict(
        ref_dict, include_sdc_paths=True
    )
    fast_state = next(womd_dataloader.simulator_state_generator(config=config))
    flags = jax.tree_util.tree_map(
        lambda a, b: bool(np.array_equal(np.asarray(a), np.asarray(b))),
        fast_state,
        ref_state,
    )
    self.assertTrue(jax.tree_util.tree_all(flags))

  def test_mmap_multi_epoch_and_nested_batch_dims(self):
    config_nested = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=False,
        batch_dims=(2, 4),
        repeat=2,
        drop_remainder=True,
    )
    batches_nested = list(
        womd_dataloader.simulator_state_generator(config=config_nested)
    )
    self.assertEqual(len(batches_nested), 5)
    self.assertEqual(batches_nested[0].timestep.shape, (2, 4))

    config_rem = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=False,
        batch_dims=(6,),
        repeat=2,
        drop_remainder=False,
    )
    batches_rem = list(
        womd_dataloader.simulator_state_generator(config=config_rem)
    )
    # 20 records * 2 epochs = 40 -> 6 full batches of 6 + 1 remainder batch of 4.
    self.assertEqual(len(batches_rem), 7)
    self.assertEqual(batches_rem[0].timestep.shape, (6,))
    self.assertEqual(batches_rem[-1].timestep.shape, (4,))

  def test_decode_packed_int64_edge_cases(self):
    cases = [
        np.array([], dtype=np.int64),
        np.array([0, 1, 127, 128, -1, -2, 16384, -(1 << 63), (1 << 63) - 1], dtype=np.int64),
        np.full(1500, -1, dtype=np.int64),
        np.concatenate([np.arange(200, dtype=np.int64), np.full(1200, -1, dtype=np.int64)]),
        np.concatenate([
            np.arange(0, 500, dtype=np.int64),
            np.full(50, -1, dtype=np.int64),
            np.array([100000, -42, 999999999999], dtype=np.int64),
            np.full(300, -1, dtype=np.int64),
        ]),
    ]
    for arr in cases:
      encoded = proto_wire.encode_example({'x': arr})
      spec = {'x': proto_wire.FixedLenFeature([arr.size], np.int64)}
      parsed_bytes = proto_wire.parse_example(encoded, spec)['x']
      parsed_mv = proto_wire.parse_example(memoryview(encoded), spec)['x']
      np.testing.assert_array_equal(parsed_bytes, arr)
      np.testing.assert_array_equal(parsed_mv, arr)

  def test_c_accelerator_parity_and_edge_cases(self):
    """C99 parser must match pure-Python parser bit-exact across edge cases."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)

    # 1. Mixed dtypes + missing default + required missing error.
    raw_ex = proto_wire.encode_example({
        'f32': np.array([1.5, -2.25, 0.0, 3.5], dtype=np.float32),
        'i64': np.array([0, 127, 128, 16383, -1, -(1 << 63), (1 << 63) - 1], dtype=np.int64),
        'i32': np.array([-1, 0, 1, 200, -1, 100000], dtype=np.int64),
        'b': np.array([0, 1, -1, 0, 42], dtype=np.int64),
    })
    specs = {
        'f32': proto_wire.FixedLenFeature([2, 2], np.float32),
        'i64': proto_wire.FixedLenFeature([7], np.int64),
        'i32': proto_wire.FixedLenFeature([6], np.int32),
        'b': proto_wire.FixedLenFeature([5], np.bool_),
        'missing_opt': proto_wire.FixedLenFeature([3], np.float32, default_value=-7.0),
    }
    res_c = proto_wire.parse_example(raw_ex, specs)
    res_py = proto_wire._parse_example_py(raw_ex, specs)
    for k in specs:
      np.testing.assert_array_equal(res_c[k], res_py[k])
      self.assertEqual(res_c[k].dtype, res_py[k].dtype)

    # Missing required feature must raise ValueError.
    with self.assertRaises(ValueError):
      proto_wire.parse_example(
          raw_ex, {'not_present': proto_wire.FixedLenFeature([2], np.float32)}
      )

    # 2. Unpacked FloatList (wire 5) and unpacked Int64List (wire 0) + BytesList fallback.
    import struct
    flist_unpacked = b''.join(b'\x0d' + struct.pack('<f', v) for v in (1.25, -3.5))
    ilist_unpacked = b''.join(
        b'\x08' + proto_wire._encode_varint(v) for v in (5, -1, 300)
    )
    blist = b'\x0a\x03abc\x0a\x02xy'

    def _entry(name: str, field_tag: bytes, payload: bytes) -> bytes:
      kb = name.encode('utf-8')
      feat = field_tag + proto_wire._encode_varint(len(payload)) + payload
      ent = (
          b'\x0a' + proto_wire._encode_varint(len(kb)) + kb
          + b'\x12' + proto_wire._encode_varint(len(feat)) + feat
      )
      return b'\x0a' + proto_wire._encode_varint(len(ent)) + ent

    body = (
        _entry('uf', b'\x12', flist_unpacked)
        + _entry('ui', b'\x1a', ilist_unpacked)
        + _entry('ub', b'\x0a', blist)
    )
    manual_ex = b'\x0a' + proto_wire._encode_varint(len(body)) + body
    u_specs = {
        'uf': proto_wire.FixedLenFeature([2], np.float32),
        'ui': proto_wire.FixedLenFeature([3], np.int32),
    }
    u_c = proto_wire.parse_example(manual_ex, u_specs)
    u_py = proto_wire._parse_example_py(manual_ex, u_specs)
    for k in u_specs:
      np.testing.assert_array_equal(u_c[k], u_py[k])
    # BytesList must transparently fall back to Python parser.
    b_res = proto_wire.parse_example(
        manual_ex, {'ub': proto_wire.FixedLenFeature([2], object)}
    )
    self.assertEqual(list(b_res['ub']), [b'abc', b'xy'])

    # 3. Direct-into-batch simulator_state_generator matches pure-Python fallback
    # bit-exact across truncation (max_num_objects=32), remainder, shuffle, and early break.
    for shuffle_seed in (None, 7):
      cfg = _config.DatasetConfig(
          path=test_utils.ROUTE_DATA_PATH,
          data_format=_config.DataFormat.TFRECORD,
          max_num_objects=32,
          include_sdc_paths=True,
          num_paths=test_utils.ROUTE_NUM_PATHS,
          num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
          batch_dims=(6,),
          shuffle_seed=shuffle_seed,
          shuffle_buffer_size=8,
          repeat=1,
          drop_remainder=False,
      )
      fast_batches = list(womd_dataloader.simulator_state_generator(cfg))
      orig_c = proto_wire._proto_wire_c
      orig_has = proto_wire.HAS_C_ACCELERATOR
      proto_wire._proto_wire_c = None
      proto_wire.HAS_C_ACCELERATOR = False
      try:
        ref_batches = list(womd_dataloader.simulator_state_generator(cfg))
      finally:
        proto_wire._proto_wire_c = orig_c
        proto_wire.HAS_C_ACCELERATOR = orig_has
      self.assertEqual(len(fast_batches), len(ref_batches))
      for a, b in zip(fast_batches, ref_batches, strict=True):
        ok = jax.tree_util.tree_all(
            jax.tree_util.tree_map(
                lambda x, y: bool(np.array_equal(np.asarray(x), np.asarray(y))),
                a,
                b,
            )
        )
        self.assertTrue(ok)

    # 4. Early break on direct mmap stream releases memoryviews without BufferError.
    cfg_early = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        batch_dims=(4,),
        repeat=None,
    )
    gen = womd_dataloader.simulator_state_generator(cfg_early)
    _ = next(gen)
    gen.close()

  def test_mmap_direct_multithreaded_error_raises_value_error_not_buffer_error(
      self,
  ):
    """Error during multithreaded mmap direct decode must raise ValueError, not BufferError."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    real_recs = list(tfrecord.iter_tfrecord_bytes([test_utils.ROUTE_DATA_PATH]))
    self.assertGreater(len(real_recs), 0)
    tail_31 = [real_recs[i % len(real_recs)] for i in range(31)]

    with tempfile.TemporaryDirectory() as tmpdir:
      # Case 1: record 0 is corrupt protobuf followed by 31 valid records.
      corrupt_path = os.path.join(tmpdir, 'corrupt_first.tfrecord')
      tfrecord.write_tfrecord(corrupt_path, [b'\x0a\xff\xff', *tail_31])

      cfg_corrupt = _config.DatasetConfig(
          path=corrupt_path,
          data_format=_config.DataFormat.TFRECORD,
          max_num_objects=32,
          batch_dims=(32,),
          shuffle_seed=None,
          repeat=1,
          drop_remainder=True,
      )
      for _ in range(20):
        gen = womd_dataloader.simulator_state_generator(cfg_corrupt)
        with self.assertRaises(ValueError):
          next(gen)

      # Case 2: record 0 is valid protobuf missing required features (_fill_missing error).
      missing_path = os.path.join(tmpdir, 'missing_req.tfrecord')
      empty_valid_ex = proto_wire.encode_example(
          {'unrelated': np.array([1.0], dtype=np.float32)}
      )
      tfrecord.write_tfrecord(missing_path, [empty_valid_ex, *tail_31])

      cfg_missing = _config.DatasetConfig(
          path=missing_path,
          data_format=_config.DataFormat.TFRECORD,
          max_num_objects=32,
          batch_dims=(32,),
          shuffle_seed=None,
          repeat=1,
          drop_remainder=True,
      )
      for _ in range(10):
        gen = womd_dataloader.simulator_state_generator(cfg_missing)
        with self.assertRaises(ValueError):
          next(gen)

  def test_non_scalar_default_value_parity(self):
    """Non-scalar default_value must work identically in C99 and Python paths."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    raw_ex = proto_wire.encode_example(
        {'present': np.array([7.0], dtype=np.float32)}
    )
    arr_default = np.array([[1.5, -2.5], [3.5, 4.5]], dtype=np.float32)
    list_default = [10, 20, 30]
    specs = {
        'present': proto_wire.FixedLenFeature([1], np.float32),
        'missing_arr': proto_wire.FixedLenFeature(
            [2, 2], np.float32, default_value=arr_default
        ),
        'missing_list': proto_wire.FixedLenFeature(
            [3], np.int32, default_value=list_default
        ),
    }
    res_py = proto_wire._parse_example_py(raw_ex, specs)
    res_c = proto_wire.parse_example(raw_ex, specs)
    compiled = proto_wire.compile_feature_lookup(specs)
    res_c_compiled = proto_wire.parse_example(
        raw_ex, specs, compiled_features=compiled
    )
    for k in specs:
      np.testing.assert_array_equal(res_c[k], res_py[k])
      np.testing.assert_array_equal(res_c_compiled[k], res_py[k])
      self.assertEqual(res_c[k].dtype, res_py[k].dtype)

    # Also verify womd_dataloader._make_sim_state_preprocess_fn _fill_missing(kind='full').
    cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=4,
        max_num_rg_points=4,
    )
    base_feats = womd_dataloader.womd_utils.get_features_description(
        include_sdc_paths=False, max_num_rg_points=4
    )
    patched_feats = {
        k: tfrecord.FixedLenFeature(
            spec.shape,
            spec.dtype,
            default_value=0.0 if spec.default_value is None else spec.default_value,
        )
        for k, spec in base_feats.items()
    }
    rg_id_default = np.array([[11], [22], [33], [44]], dtype=np.int64)
    patched_feats['roadgraph_samples/id'] = tfrecord.FixedLenFeature(
        [4, 1], np.int64, default_value=rg_id_default
    )
    with mock.patch.object(
        womd_dataloader.womd_utils,
        'get_features_description',
        return_value=patched_feats,
    ):
      preprocess_fn = womd_dataloader._make_sim_state_preprocess_fn(cfg)
    parsed = preprocess_fn(raw_ex)
    np.testing.assert_array_equal(
        parsed['roadgraph_samples/id'], rg_id_default.astype(np.int32)
    )

  def test_c_verify_remaining_varints_rejects_overlong(self):
    """Skipped tail packed varints longer than 10 bytes must raise ValueError."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)

    def _build_packed_i64_example(payload: bytes) -> bytes:
      ilist = b'\x0a' + proto_wire._encode_varint(len(payload)) + payload
      feat = b'\x1a' + proto_wire._encode_varint(len(ilist)) + ilist
      kb = b'x'
      ent = (
          b'\x0a' + proto_wire._encode_varint(len(kb)) + kb
          + b'\x12' + proto_wire._encode_varint(len(feat)) + feat
      )
      body = b'\x0a' + proto_wire._encode_varint(len(ent)) + ent
      return b'\x0a' + proto_wire._encode_varint(len(body)) + body

    # src_rows=4, copy_rows=2, row_len=1, DT_INT64=1 -> 2 copied + 2 skipped tail varints.
    c_schema = proto_wire.compile_c_schema(
        [(b'x', 0, 1, 4, 2, 1, 1, 0, 0)], 1
    )

    # Valid 10-byte varint (-1) + 1-byte varint (3) in skipped tail must succeed.
    valid_ex = _build_packed_i64_example(b'\x01\x02' + b'\xff' * 9 + b'\x01\x03')
    dst = [np.empty((2,), dtype=np.int64)]
    missing = proto_wire.parse_records_into(c_schema, (valid_ex,), dst, 0, 0)
    self.assertIsNone(missing)
    np.testing.assert_array_equal(dst[0], np.array([1, 2], dtype=np.int64))

    # Overlong 11-byte and 16-byte varints in skipped tail must raise ValueError.
    for overlong in (b'\x80' * 10 + b'\x00', b'\x80' * 15 + b'\x00'):
      bad_ex = _build_packed_i64_example(b'\x01\x02' + overlong + b'\x03')
      dst_bad = [np.empty((2,), dtype=np.int64)]
      with self.assertRaises(ValueError):
        proto_wire.parse_records_into(c_schema, (bad_ex,), dst_bad, 0, 0)

  def test_c_fused_yaw_wrap_bit_exact(self):
    """C SLOT_FLAG_WRAP_YAW matches NumPy float32 wrap bit-for-bit."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    pi = np.float32(np.pi)
    two_pi = np.float32(2.0 * np.pi)
    rng = np.random.default_rng(0)
    specials = np.array(
        [
            0.0,
            -0.0,
            pi,
            -pi,
            two_pi,
            -two_pi,
            np.nextafter(pi, np.float32(0.0)),
            np.nextafter(pi, np.float32(10.0)),
            np.nextafter(-pi, np.float32(0.0)),
            np.nextafter(-pi, np.float32(-10.0)),
            1e-7,
            -1e-7,
            1e6,
            -1e6,
            np.nan,
        ],
        dtype=np.float32,
    )
    vals = np.concatenate([
        specials,
        rng.uniform(-100.0, 100.0, size=1009).astype(np.float32),
    ])
    raw_ex = tfrecord.encode_example({'y': vals})
    c_schema = proto_wire.compile_c_schema(
        [(b'y', 0, 0, 1, 1, vals.size, vals.size, 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW)],
        1,
    )
    dst = [np.empty((vals.size,), dtype=np.float32)]
    missing = proto_wire.parse_records_into(c_schema, (raw_ex,), dst, 0, 0)
    self.assertIsNone(missing)
    expected = (vals + pi) % two_pi - pi
    fin = np.isfinite(vals)
    np.testing.assert_array_equal(
        dst[0][fin].view(np.uint32), expected[fin].view(np.uint32)
    )
    self.assertTrue(np.all(np.isnan(dst[0][~fin])))

  def test_c_swar_and_neg1_run_varint_decoding(self):
    """SWAR 1-byte runs and consecutive -1 runs match Python parser exactly."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    vals = np.array(
        [0] * 17
        + [1] * 19
        + list(range(128))
        + [128, 255, 1024, 16383, 16384]
        + [-1] * 25
        + [0, 1, -1, 42, -1, -1, 7, 2**31 - 1, -(2**31)],
        dtype=np.int64,
    )
    raw_ex = tfrecord.encode_example({
        'b': (vals != 0).astype(np.int64),
        'b_neg': vals,
        'i32': vals,
        'i64': vals,
    })
    specs = {
        'b': proto_wire.FixedLenFeature([vals.size], np.bool_),
        'b_neg': proto_wire.FixedLenFeature([vals.size], np.bool_),
        'i32': proto_wire.FixedLenFeature([vals.size], np.int32),
        'i64': proto_wire.FixedLenFeature([vals.size], np.int64),
    }
    res_c = proto_wire.parse_example(raw_ex, specs)
    res_py = proto_wire._parse_example_py(raw_ex, specs)
    for k in specs:
      np.testing.assert_array_equal(res_c[k], res_py[k])

  def test_multidim_batch_dims_and_mmap_shuffle_parity(self):
    """Flattened multi-dim batch_dims and mmap-shuffle match Python fallback bit-exact."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    for bdims in ((4, 1), (2, 2)):
      for shuffle_seed in (None, 17):
        cfg = _config.DatasetConfig(
            path=test_utils.ROUTE_DATA_PATH,
            data_format=_config.DataFormat.TFRECORD,
            max_num_objects=32,
            include_sdc_paths=True,
            num_paths=test_utils.ROUTE_NUM_PATHS,
            num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
            batch_dims=bdims,
            shuffle_seed=shuffle_seed,
            shuffle_buffer_size=7,
            repeat=1,
            drop_remainder=True,
        )
        fast_batches = list(womd_dataloader.simulator_state_generator(cfg))
        orig_c = proto_wire._proto_wire_c
        orig_has = proto_wire.HAS_C_ACCELERATOR
        proto_wire._proto_wire_c = None
        proto_wire.HAS_C_ACCELERATOR = False
        try:
          ref_batches = list(womd_dataloader.simulator_state_generator(cfg))
        finally:
          proto_wire._proto_wire_c = orig_c
          proto_wire.HAS_C_ACCELERATOR = orig_has
        self.assertEqual(len(fast_batches), len(ref_batches))
        for a, b in zip(fast_batches, ref_batches, strict=True):
          self.assertEqual(a.batch_dims, bdims)
          ok = jax.tree_util.tree_all(
              jax.tree_util.tree_map(
                  lambda x, y: bool(
                      np.array_equal(np.asarray(x), np.asarray(y))
                  ),
                  a,
                  b,
              )
          )
          self.assertTrue(ok)

    # Early close on shuffled mmap stream releases all handles cleanly.
    cfg_shuf = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        batch_dims=(4, 1),
        shuffle_seed=99,
        shuffle_buffer_size=7,
        repeat=None,
    )
    gen = womd_dataloader.simulator_state_generator(cfg_shuf)
    _ = next(gen)
    gen.close()

  def test_c_deinterleave3_and_transpose2d_packed_unpacked_and_bounds(self):
    """C99 DEINTERLEAVE_3 & TRANSPOSE_2D handle packed/unpacked/defaults/bounds."""
    import gc
    import struct

    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)

    # 1. Packed DEINTERLEAVE_3 (xyz -> x,y,z) and TRANSPOSE_2D (float32 & int32/bool).
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    tl_f = np.arange(12, dtype=np.float32).reshape(3, 4)  # (T=3, N=4)
    tl_i = np.array([[1, -1, 3, 200], [0, 1, 2, 3], [-1, 5, 0, 128]], dtype=np.int64)
    raw_packed = proto_wire.encode_example({'xyz': xyz, 'tl_f': tl_f, 'tl_i': tl_i})

    c_schema = proto_wire.compile_c_schema(
        [
            (b'xyz', 0, 0, 1, 1, 15, 15, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3),
            (b'tl_f', 3, 0, 3, 3, 4, 5, 1, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
            (b'tl_i', 4, 2, 3, 3, 4, 5, 1, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
        ],
        5,
    )
    dsts = [
        np.empty((5,), dtype=np.float32),
        np.empty((5,), dtype=np.float32),
        np.empty((5,), dtype=np.float32),
        np.full((4, 5), -9.0, dtype=np.float32),
        np.full((4, 5), -9, dtype=np.int32),
    ]
    self.assertIsNone(proto_wire.parse_records_into(c_schema, (raw_packed,), dsts, 0, 0))
    np.testing.assert_array_equal(dsts[0], xyz[:, 0])
    np.testing.assert_array_equal(dsts[1], xyz[:, 1])
    np.testing.assert_array_equal(dsts[2], xyz[:, 2])
    np.testing.assert_array_equal(dsts[3][:, 1:4], tl_f.T)
    np.testing.assert_array_equal(dsts[4][:, 1:4], tl_i.T.astype(np.int32))

    # 2. Unpacked FloatList (wire 5) and unpacked Int64List (wire 0).
    def _entry(name: str, field_tag: bytes, payload: bytes) -> bytes:
      kb = name.encode('utf-8')
      feat = field_tag + proto_wire._encode_varint(len(payload)) + payload
      ent = (
          b'\x0a' + proto_wire._encode_varint(len(kb)) + kb
          + b'\x12' + proto_wire._encode_varint(len(feat)) + feat
      )
      return b'\x0a' + proto_wire._encode_varint(len(ent)) + ent

    u_xyz = b''.join(b'\x0d' + struct.pack('<f', float(v)) for v in xyz.ravel())
    u_tlf = b''.join(b'\x0d' + struct.pack('<f', float(v)) for v in tl_f.ravel())
    u_tli = b''.join(b'\x08' + proto_wire._encode_varint(int(v)) for v in tl_i.ravel())
    body = _entry('xyz', b'\x12', u_xyz) + _entry('tl_f', b'\x12', u_tlf) + _entry('tl_i', b'\x1a', u_tli)
    raw_unpacked = b'\x0a' + proto_wire._encode_varint(len(body)) + body
    dsts_u = [np.empty_like(d) for d in dsts]
    self.assertIsNone(proto_wire.parse_records_into(c_schema, (raw_unpacked,), dsts_u, 0, 0))
    for a, b in zip(dsts_u, dsts, strict=True):
      np.testing.assert_array_equal(a if a.ndim == 1 else a[:, 1:4], b if b.ndim == 1 else b[:, 1:4])

    # 3. Safety checks: reject invalid flag combinations, undersized dst, or Int64List on DEINTERLEAVE_3.
    with self.assertRaises(ValueError):
      proto_wire.compile_c_schema(
          [(b'xyz', 0, 0, 1, 1, 15, 15, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)],
          2,  # needs out_idx + 2 < n_outputs
      )
    with self.assertRaises(ValueError):
      proto_wire.compile_c_schema(
          [(b'xyz', 0, 0, 1, 1, 14, 14, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3)],
          3,  # row_len not divisible by 3
      )
    with self.assertRaises(ValueError):
      small_dsts = [np.empty((4,), dtype=np.float32)] * 3 + dsts[3:]
      proto_wire.parse_records_into(c_schema, (raw_packed,), small_dsts, 0, 0)
    bad_i64_xyz = proto_wire.encode_example({'xyz': np.arange(15, dtype=np.int64)})
    with self.assertRaises(ValueError):
      proto_wire.parse_records_into(c_schema, (bad_i64_xyz,), dsts, 0, 0)

    # 4. Zero-copy CPU multi-batch immutability across full iteration + GC.
    cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(4,),
        repeat=1,
    )
    batches = list(womd_dataloader.simulator_state_generator(cfg))
    b0_snap = jax.tree_util.tree_map(lambda x: np.array(x, copy=True), batches[0])
    del batches[1:]
    gc.collect()
    self.assertTrue(
        jax.tree_util.tree_all(
            jax.tree_util.tree_map(
                lambda a, b: bool(np.array_equal(np.asarray(a), b)),
                batches[0],
                b0_snap,
            )
        )
    )

  def test_c_simd_deinterleave3_and_swar_varints_bit_exact(self):
    """AVX2/scalar DEINTERLEAVE_3 and 2B/3B/8B/10B varint paths match Python."""
    self.assertTrue(proto_wire.HAS_C_ACCELERATOR)
    rng = np.random.default_rng(123)

    # 1. DEINTERLEAVE_3 across lengths covering scalar-only, exact AVX2, and tail.
    for n_triples in (0, 1, 3, 7, 8, 9, 15, 16, 17, 33, 64):
      xyz = rng.standard_normal((n_triples, 3)).astype(np.float32)
      raw = proto_wire.encode_example({'xyz': xyz.ravel()})
      n_el = n_triples * 3
      src_rows = 1 if n_el > 0 else 0
      sc = proto_wire.compile_c_schema(
          [(b'xyz', 0, 0, src_rows, src_rows, n_el, n_el, 0, 0,
            proto_wire.SLOT_FLAG_DEINTERLEAVE_3)],
          3,
      )
      dsts = [np.full((n_triples,), -99.0, dtype=np.float32) for _ in range(3)]
      self.assertIsNone(proto_wire.parse_records_into(sc, (raw,), dsts, 0, 0))
      for ch in range(3):
        np.testing.assert_array_equal(dsts[ch], xyz[:, ch])

    # 1b. Partially overlapping destination slices must fall back cleanly
    # instead of entering restrict-qualified AVX2/scalar helpers.
    n_ov = 17
    xyz_ov = rng.standard_normal((n_ov, 3)).astype(np.float32)
    raw_ov = proto_wire.encode_example({'xyz': xyz_ov.reshape(-1)})
    sc_ov = proto_wire.compile_c_schema(
        [(b'xyz', 0, 0, 1, 1, n_ov * 3, n_ov * 3, 0, 0,
          proto_wire.SLOT_FLAG_DEINTERLEAVE_3)],
        3,
    )
    backing = np.full((n_ov + 4,), -99.0, dtype=np.float32)
    ov_dsts = [backing[0:n_ov], backing[2:n_ov + 2], backing[4:n_ov + 4]]
    self.assertIsNone(
        proto_wire.parse_records_into(sc_ov, (raw_ov,), ov_dsts, 0, 0)
    )
    ref_backing = np.full((n_ov + 4,), -99.0, dtype=np.float32)
    for i in range(n_ov):
      ref_backing[i] = xyz_ov[i, 0]
      ref_backing[i + 2] = xyz_ov[i, 1]
      ref_backing[i + 4] = xyz_ov[i, 2]
    np.testing.assert_array_equal(backing, ref_backing)

    # 2. Mixed 1B, 2B (4x SWAR + tail), 3B, 4B, 8B timestamps, and 10B (-1 runs).
    vals_i64 = np.array(
        [0, 1, 127]
        + [128, 129, 255, 1000, 16383, 500, 777, 888, 999, 1234]  # 2B run > 8
        + [16384, 30000, 2097151, 50000, 60000]  # 3B run
        + [-1] * 11  # 10B -1 run > 8 (triggers 4x SWAR + scalar tail)
        + [1_540_000_000_000_000 + k * 100_000 for k in range(7)]  # 8B timestamps
        + [0, 1, 0, 1] * 10  # 1B bool/0-1 run >= 32
        + [-1, -2, -123456789, 2**31 - 1, -(2**31), 2**40],
        dtype=np.int64,
    )
    raw_i64 = proto_wire.encode_example({'v': vals_i64})
    n_v = len(vals_i64)
    for dt_code, np_dt, expected in (
        (1, np.int64, vals_i64),
        (2, np.int32, vals_i64.astype(np.int32)),
        (3, np.bool_, vals_i64 != 0),
    ):
      sc = proto_wire.compile_c_schema(
          [(b'v', 0, dt_code, 1, 1, n_v, n_v, 0, 0)], 1
      )
      dst = [np.empty((n_v,), dtype=np_dt)]
      self.assertIsNone(proto_wire.parse_records_into(sc, (raw_i64,), dst, 0, 0))
      np.testing.assert_array_equal(dst[0], expected)

  def test_three_slab_accelerator_assembly_and_recycle_bit_exact(self):
    """3-slab H2D unpack+derive and async recycling match CPU zero-copy bit-exact."""
    fake_dev = mock.MagicMock()
    fake_dev.platform = 'gpu'
    real_device_put = jax.device_put

    def _copying_device_put(x, *args, **kwargs):
      # Discrete GPU/TPU H2D copies host memory to device VRAM/HBM; mimic that
      # on the CPU JAX test backend so recycled host slabs do not alias.
      copied = jax.tree_util.tree_map(
          lambda v: v.copy() if isinstance(v, np.ndarray) else v, x
      )
      return real_device_put(copied, *args, **kwargs)

    for include_paths in (True, False):
      for batch_dims in ((), (2,), (2, 2)):
        cfg = _config.DatasetConfig(
            path=test_utils.ROUTE_DATA_PATH,
            data_format=_config.DataFormat.TFRECORD,
            max_num_objects=32,
            include_sdc_paths=include_paths,
            num_paths=test_utils.ROUTE_NUM_PATHS,
            num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
            batch_dims=batch_dims,
            repeat=1,
        )
        st_cpu = next(womd_dataloader.simulator_state_generator(cfg, num_workers=2))
        with (
            mock.patch.object(
                womd_dataloader.womd_factories.jax,
                'devices',
                return_value=[fake_dev],
            ),
            mock.patch.object(
                womd_dataloader.dataloader_utils.jax,
                'devices',
                return_value=[fake_dev],
            ),
            mock.patch.object(
                jax, 'device_put', side_effect=_copying_device_put
            ),
        ):
          st_slab = next(
              womd_dataloader.simulator_state_generator(cfg, num_workers=2)
          )
        for a, b in zip(
            jax.tree_util.tree_leaves(st_cpu),
            jax.tree_util.tree_leaves(st_slab),
            strict=True,
        ):
          self.assertEqual(a.shape, b.shape)
          self.assertEqual(a.dtype, b.dtype)
          np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Multi-batch async recycle + early close + trailing partial batch
    # across both moderate and higher concurrency settings.
    cfg_multi = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(3,),
        drop_remainder=False,
        repeat=2,
    )
    cpu_batches = list(
        womd_dataloader.simulator_state_generator(
            cfg_multi, num_workers=2, prefetch_size=2
        )
    )
    with (
        mock.patch.object(
            womd_dataloader.womd_factories.jax,
            'devices',
            return_value=[fake_dev],
        ),
        mock.patch.object(
            womd_dataloader.dataloader_utils.jax,
            'devices',
            return_value=[fake_dev],
        ),
        mock.patch.object(jax, 'device_put', side_effect=_copying_device_put),
    ):
      for workers, prefetch in ((2, 2), (4, 4)):
        slab_batches = list(
            womd_dataloader.simulator_state_generator(
                cfg_multi, num_workers=workers, prefetch_size=prefetch
            )
        )
        self.assertEqual(len(slab_batches), len(cpu_batches))
        for sb, cb in zip(slab_batches, cpu_batches, strict=True):
          for a, b in zip(
              jax.tree_util.tree_leaves(sb),
              jax.tree_util.tree_leaves(cb),
              strict=True,
          ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

      # Also verify clean early close while async worker is active.
      gen_early = womd_dataloader.simulator_state_generator(
          cfg_multi, num_workers=4, prefetch_size=4
      )
      _ = next(gen_early)
      _ = next(gen_early)
      gen_early.close()

  def test_unified_memory_non_cpu_backend_skips_slab_and_recycle(self):
    """Non-GPU/TPU backends (e.g. Metal) skip 3-slab packing and host recycling."""
    fake_metal = mock.MagicMock()
    fake_metal.platform = 'metal'

    cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(3,),
        drop_remainder=False,
        repeat=2,
    )
    cpu_batches = list(
        womd_dataloader.simulator_state_generator(
            cfg, num_workers=2, prefetch_size=2
        )
    )
    orig_assemble = womd_dataloader.womd_factories._assemble_sim_state_from_soa
    seen_slabs: list[bool] = []
    seen_syncs: list[object] = []

    def _spy_assemble(example, **kwargs):
      seen_slabs.append(getattr(example, '_slabs', None) is not None)
      out, sync_obj = orig_assemble(example, **kwargs)
      seen_syncs.append(sync_obj)
      return out, sync_obj

    with (
        mock.patch.object(
            womd_dataloader.womd_factories.jax,
            'devices',
            return_value=[fake_metal],
        ),
        mock.patch.object(
            womd_dataloader.dataloader_utils.jax,
            'devices',
            return_value=[fake_metal],
        ),
        mock.patch.object(
            womd_dataloader.womd_factories,
            '_assemble_sim_state_from_soa',
            side_effect=_spy_assemble,
        ),
    ):
      metal_batches = list(
          womd_dataloader.simulator_state_generator(
              cfg, num_workers=4, prefetch_size=4
          )
      )

    self.assertTrue(seen_slabs)
    self.assertFalse(any(seen_slabs))
    self.assertTrue(all(s is None for s in seen_syncs))
    self.assertEqual(len(metal_batches), len(cpu_batches))
    for mb, cb in zip(metal_batches, cpu_batches, strict=True):
      for a, b in zip(
          jax.tree_util.tree_leaves(mb),
          jax.tree_util.tree_leaves(cb),
          strict=True,
      ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_pinned_host_pool_lifecycle_auto_return_eviction_and_fallbacks(self):
    """Pinned slab pool guards non-CUDA devices, auto-returns on drop, and falls back."""
    import gc

    from waymax.dataloader import _pinned_host as ph

    # 1. is_cuda_gpu_active strictly rejects CPU, mocks, Metal, ROCm, TPU.
    self.assertFalse(ph.is_cuda_gpu_active([]))
    self.assertFalse(ph.is_cuda_gpu_active(jax.devices()))
    mock_gpu = mock.MagicMock()
    mock_gpu.platform = 'gpu'
    self.assertFalse(ph.is_cuda_gpu_active([mock_gpu]))

    class _FakeClient:
      def __init__(self, pv: str):
        self.platform_version = pv

    FakeJaxDev = type(
        '_FakeJaxDev',
        (),
        {'__module__': 'jaxlib._jax', 'platform': 'gpu', 'client': _FakeClient('cuda 13.0')},
    )
    FakeRocmDev = type(
        '_FakeRocmDev',
        (),
        {'__module__': 'jaxlib._jax', 'platform': 'gpu', 'client': _FakeClient('rocm 6.2')},
    )
    FakeTpuDev = type(
        '_FakeTpuDev',
        (),
        {'__module__': 'jaxlib._jax', 'platform': 'tpu', 'client': _FakeClient('tpu v5')},
    )
    self.assertTrue(ph.is_cuda_gpu_active([FakeJaxDev()]))
    self.assertFalse(ph.is_cuda_gpu_active([FakeRocmDev()]))
    self.assertFalse(ph.is_cuda_gpu_active([FakeTpuDev()]))

    # 2. Mocked cudart: auto-return on drop reuses pinned slots without re-registering,
    #    handles partial registration failure rollback, and unregisters cleanly on clear.
    reg_calls: list[tuple[int, int]] = []
    unreg_calls: list[int] = []
    fail_on_call: list[int] = []

    class _FakeCudart:
      def cudaHostRegister(self, ptr, sz, flags):
        del flags
        if fail_on_call and len(reg_calls) == fail_on_call[0]:
          return 1  # non-fatal error code
        reg_calls.append((int(ptr.value), int(sz.value)))
        return 0

      def cudaHostUnregister(self, ptr):
        unreg_calls.append(int(ptr.value))
        return 0

    dts = (np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.bool_))
    orig_disabled = ph._PINNING_DISABLED
    orig_shut = ph._SHUTTING_DOWN
    try:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = False
      ph._SHUTTING_DOWN = False
      with (
          mock.patch.object(ph, '_load_cudart', return_value=_FakeCudart()),
          _mock_rlimit_memlock(-1, -1),
      ):
        holder = None
        for _ in range(10):
          slabs = ph.acquire_pinned_slabs((1024, 512, 256), dts)
          self.assertIsNotNone(slabs)
          self.assertTrue(ph.is_pinned_slabs(slabs))
          for s in slabs:
            self.assertIs(type(s), np.ndarray)
            self.assertEqual(s.ctypes.data % ph._PAGE_ALIGN, 0)
          holder = slabs
        del holder, slabs, s
        gc.collect()
        # Ping-ponging across 10 iterations only registers 2 triples (6 slots), 0 unregisters.
        self.assertEqual(len(reg_calls), 6)
        self.assertEqual(len(unreg_calls), 0)
        self.assertEqual(len(ph._IDLE_ORDER), 6)

        ph.clear_pinned_slab_pool()
        self.assertEqual(len(unreg_calls), 6)
        self.assertEqual(ph._LIVE_BYTES, 0)

        # Partial failure on slot 1 rolls back slot 0 into idle pool and returns None.
        reg_calls.clear()
        unreg_calls.clear()
        fail_on_call.append(1)
        res_fail = ph.acquire_pinned_slabs((2048, 1024, 512), dts)
        self.assertIsNone(res_fail)
        self.assertEqual(len(reg_calls), 1)
        ph.clear_pinned_slab_pool()
        self.assertEqual(len(unreg_calls), 1)
        self.assertEqual(ph._LIVE_BYTES, 0)
    finally:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = orig_disabled
      ph._SHUTTING_DOWN = orig_shut

    # 3. Unpinned slab size guard falls back to 38-array above MAX_UNPINNED_SLAB_BYTES.
    raw_recs = list(womd_dataloader.tfrecord.iter_tfrecord_bytes([test_utils.ROUTE_DATA_PATH]))
    cfg = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        max_num_rg_points=30000,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(2,),
        repeat=None,
    )
    fn_unpin = womd_dataloader._make_sim_state_preprocess_fn(
        cfg, soa_direct=True, use_slabs=True, pin_slabs=False
    )
    ex_small = fn_unpin._batch_filler(raw_recs[:2], target_batch_dims=(2,))
    self.assertIsNotNone(getattr(ex_small, '_slabs', None))
    with mock.patch.object(ph, 'MAX_UNPINNED_SLAB_BYTES', 1024):
      ex_large = fn_unpin._batch_filler(raw_recs[:2], target_batch_dims=(2,))
      self.assertIsNone(getattr(ex_large, '_slabs', None))
      for k in ex_small:
        np.testing.assert_array_equal(ex_large[k], ex_small[k])

  def test_pinned_host_budget_guards_exception_rollback_and_no_doomed_eviction(
      self,
  ):
    """Covers CUDA platform check, RAM/cgroup floor, exception rollback, and eviction guard."""
    import gc
    import io

    from waymax import hardware
    from waymax.dataloader import _pinned_host as ph

    # 1. M3: is_cuda_gpu_active positively requires 'cuda' and rejects non-CUDA GPU plugins.
    class _FakeClient:
      def __init__(self, pv: object):
        self.platform_version = pv

    def _make_dev(pv: object):
      cls = type(
          '_FakeDev',
          (),
          {'__module__': 'jaxlib._jax', 'platform': 'gpu', 'client': _FakeClient(pv)},
      )
      return cls()

    for good_pv in ('cuda 12080', 'cuda 13000', 'CUDA 13.0'):
      self.assertTrue(ph.is_cuda_gpu_active([_make_dev(good_pv)]), msg=good_pv)
    for bad_pv in ('', 'metal 1.0', 'hip 6.0', 'rocm 6.2', 'sycl 2025', None, 123):
      self.assertFalse(ph.is_cuda_gpu_active([_make_dev(bad_pv)]), msg=repr(bad_pv))

    # 2. M1: _compute_budget_bytes returns 0 when 10% of host/cgroup RAM < 64 MiB.
    mib = 1024 * 1024
    with mock.patch.object(
        hardware, '_detect_cgroup_limits', return_value=(None, None, None)
    ):
      for avail_mib, expected in (
          (50, 0),
          (200, 0),
          (1024, (1024 * mib) // 10),
          # 16 GiB laptop (~12 GiB avail) stays strictly capped at 10% RAM (1.2 GiB).
          (12 * 1024, (12 * 1024 * mib) // 10),
          # >= 32 GiB workstation/server reaches the 2.5 GiB ceiling so bs=512
          # (2 x 1,102 MiB = 2,204 MiB ping-pong) stays pinned.
          (64 * 1024, ph._DEFAULT_MAX_PINNED_BYTES),
      ):
        meminfo_txt = (
            f'MemTotal: {avail_mib * 2 * 1024} kB\n'
            f'MemAvailable: {avail_mib * 1024} kB\n'
        )
        with (
            mock.patch('builtins.open', return_value=io.StringIO(meminfo_txt)),
            _mock_rlimit_memlock(-1, -1),
        ):
          self.assertEqual(
              ph._compute_budget_bytes(), expected, msg=f'avail_mib={avail_mib}'
          )

      # Finite RLIMIT_MEMLOCK clamps the ceiling strictly to soft_lim // 2.
      meminfo_64g = f'MemTotal: {64 * 1024 * 1024} kB\nMemAvailable: {64 * 1024 * 1024} kB\n'
      with (
          mock.patch('builtins.open', return_value=io.StringIO(meminfo_64g)),
          _mock_rlimit_memlock(1024 * mib, 1024 * mib),
      ):
        self.assertEqual(ph._compute_budget_bytes(), 512 * mib)

      # Cgroup memory cap overrides large host RAM without initializing CUDA.
      large_meminfo = (
          f'MemTotal: {64 * 1024 * 1024} kB\n'
          f'MemAvailable: {64 * 1024 * 1024} kB\n'
      )
      with (
          mock.patch('builtins.open', return_value=io.StringIO(large_meminfo)),
          _mock_rlimit_memlock(-1, -1),
          mock.patch.object(
              hardware,
              '_detect_cgroup_limits',
              return_value=(None, 200 * mib, 200 * mib),
          ),
      ):
        self.assertEqual(ph._compute_budget_bytes(), 0)
      with (
          mock.patch('builtins.open', return_value=io.StringIO(large_meminfo)),
          _mock_rlimit_memlock(-1, -1),
          mock.patch.object(
              hardware,
              '_detect_cgroup_limits',
              return_value=(None, 1024 * mib, 1024 * mib),
          ),
      ):
        self.assertEqual(ph._compute_budget_bytes(), (1024 * mib) // 10)

    # 3. B2 + M2: exception rollback on np.empty / cudaHostRegister & no doomed idle eviction.
    reg_calls: list[int] = []
    unreg_calls: list[int] = []
    raise_on_reg: list[int] = []

    class _FakeCudart:
      def cudaHostRegister(self, ptr, sz, flags):
        del sz, flags
        if raise_on_reg and len(reg_calls) == raise_on_reg[0]:
          raise RuntimeError('simulated cudaHostRegister failure')
        reg_calls.append(int(ptr.value))
        return 0

      def cudaHostUnregister(self, ptr):
        unreg_calls.append(int(ptr.value))
        return 0

    dts = (np.dtype(np.float32), np.dtype(np.int32), np.dtype(np.bool_))
    orig_disabled = ph._PINNING_DISABLED
    orig_shut = ph._SHUTTING_DOWN
    try:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = False
      ph._SHUTTING_DOWN = False
      with (
          mock.patch.object(ph, '_load_cudart', return_value=_FakeCudart()),
          _mock_rlimit_memlock(-1, -1),
      ):
        # B2a: np.empty raising MemoryError rolls back _LIVE_BYTES strictly to 0.
        with (
            mock.patch.object(ph.np, 'empty', side_effect=MemoryError('oom')),
            self.assertRaises(MemoryError),
        ):
          ph.acquire_pinned_slabs((1024, 512, 256), dts)
        self.assertEqual(ph._LIVE_BYTES, 0)

        # B2b: cudaHostRegister raising RuntimeError on slot 0 rolls back _LIVE_BYTES to 0.
        raise_on_reg.append(0)
        with self.assertRaises(RuntimeError):
          ph.acquire_pinned_slabs((1024, 512, 256), dts)
        self.assertEqual(ph._LIVE_BYTES, 0)
        raise_on_reg.clear()

        # B2c: cudaHostRegister raising on slot 1 rolls back slot 1 & returns slot 0 cleanly.
        reg_calls.clear()
        unreg_calls.clear()
        raise_on_reg.append(1)
        with self.assertRaises(RuntimeError):
          ph.acquire_pinned_slabs((1024, 512, 256), dts)
        self.assertEqual(len(reg_calls), 1)
        self.assertEqual(ph._LIVE_BYTES, 1024 * 4)
        ph.clear_pinned_slab_pool()
        self.assertEqual(len(unreg_calls), 1)
        self.assertEqual(ph._LIVE_BYTES, 0)
        raise_on_reg.clear()

        # M2: doomed acquire (active + needed > budget) leaves idle slots intact!
        reg_calls.clear()
        unreg_calls.clear()
        with mock.patch.object(ph, '_compute_budget_bytes', return_value=100 * 1024):
          # Active 40 KiB + idle 40 KiB = 80 KiB live under 100 KiB budget.
          s_active = ph._acquire_one_slot(40 * 1024)
          s_idle = ph._acquire_one_slot(40 * 1024)
          self.assertIsNotNone(s_active)
          self.assertIsNotNone(s_idle)
          ph._return_slot(s_idle)
          self.assertEqual(len(ph._IDLE_ORDER), 1)
          self.assertEqual(ph._LIVE_BYTES, 80 * 1024)

          # Doomed request: 40 KiB active + 70 KiB needed = 110 KiB > 100 KiB budget.
          doomed = ph._acquire_one_slot(70 * 1024)
          self.assertIsNone(doomed)
          # Idle slot MUST remain cached and unregistered count MUST remain 0.
          self.assertEqual(len(ph._IDLE_ORDER), 1)
          self.assertEqual(len(unreg_calls), 0)
          self.assertEqual(ph._LIVE_BYTES, 80 * 1024)

          # Feasible request: 40 KiB active + 50 KiB needed = 90 KiB <= 100 KiB budget.
          s_new = ph._acquire_one_slot(50 * 1024)
          self.assertIsNotNone(s_new)
          self.assertEqual(len(ph._IDLE_ORDER), 0)
          self.assertEqual(len(unreg_calls), 1)
          self.assertEqual(ph._LIVE_BYTES, 90 * 1024)

          s_active.unregister()
          s_new.unregister()
          del s_active, s_idle, s_new
          gc.collect()
          self.assertEqual(ph._LIVE_BYTES, 0)
    finally:
      ph.clear_pinned_slab_pool()
      ph._PINNING_DISABLED = orig_disabled
      ph._SHUTTING_DOWN = orig_shut


if __name__ == '__main__':
  unittest.main()

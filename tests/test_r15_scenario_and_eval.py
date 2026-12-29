# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE

"""Regression & parity tests for R15 Scenario dataloader and fused evaluators."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from waymax import _cuda_kernels as _ck
from waymax import agents, config, datatypes, dynamics, env, mode
from waymax.dataloader import tfrecord, womd_dataloader, womd_scenario
from waymax.utils import geometry, test_utils


def _enc_varint(v: int) -> bytes:
  out = bytearray()
  v &= (1 << 64) - 1
  while True:
    b = v & 0x7F
    v >>= 7
    if v:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


def _enc_len(fn: int, payload: bytes) -> bytes:
  return _enc_varint((fn << 3) | 2) + _enc_varint(len(payload)) + payload


def _enc_varint_field(fn: int, val: int) -> bytes:
  return _enc_varint((fn << 3) | 0) + _enc_varint(val)


def _enc_f64_field(fn: int, val: float) -> bytes:
  return _enc_varint((fn << 3) | 1) + struct.pack('<d', float(val))


def _enc_f32_field(fn: int, val: float) -> bytes:
  return _enc_varint((fn << 3) | 5) + struct.pack('<f', float(val))


def _enc_map_point(x: float, y: float, z: float) -> bytes:
  return _enc_f64_field(1, x) + _enc_f64_field(2, y) + _enc_f64_field(3, z)


def _enc_object_state(
    x: float,
    y: float,
    z: float,
    length: float,
    width: float,
    height: float,
    yaw: float,
    vx: float,
    vy: float,
    valid: bool,
) -> bytes:
  if not valid:
    return _enc_f64_field(4, z) + _enc_varint_field(11, 0)
  return (
      _enc_f64_field(2, x)
      + _enc_f64_field(3, y)
      + _enc_f64_field(4, z)
      + _enc_f32_field(5, length)
      + _enc_f32_field(6, width)
      + _enc_f32_field(7, height)
      + _enc_f32_field(8, yaw)
      + _enc_f32_field(9, vx)
      + _enc_f32_field(10, vy)
      + _enc_varint_field(11, 1)
  )


def _make_synthetic_scenario_proto(seed: int = 0) -> bytes:
  """Builds a realistic WOMD Scenario protobuf record with 91 timesteps."""
  rng = np.random.default_rng(seed)
  parts: list[bytes] = []
  # fn=5 scenario_id
  parts.append(_enc_len(5, f'synth_scen_{seed:04d}'.encode()))
  # fn=1 timestamps_seconds (packed f64)
  ts_bytes = b''.join(struct.pack('<d', t * 0.1) for t in range(91))
  parts.append(_enc_len(1, ts_bytes))
  # fn=10 current_time_index = 10, fn=6 sdc_track_index = 0
  parts.append(_enc_varint_field(10, 10))
  parts.append(_enc_varint_field(6, 0))
  # fn=4 objects_of_interest = [101]
  parts.append(_enc_varint_field(4, 101))

  # 4 tracks: SDC (idx 0) moving along +x, 3 neighbors
  for ti in range(4):
    t_parts = [
        _enc_varint_field(1, 100 + ti),
        _enc_varint_field(2, 1),
    ]
    x0 = float(ti * 10.0 + rng.uniform(-0.5, 0.5))
    y0 = float((ti % 2) * 3.5 + rng.uniform(-0.2, 0.2))
    vx = float(5.0 + ti * 0.5)
    for t in range(91):
      valid = not (ti == 3 and t < 5)
      st_bytes = _enc_object_state(
          x=x0 + vx * t * 0.1,
          y=y0,
          z=0.5,
          length=4.5,
          width=2.0,
          height=1.5,
          yaw=0.0,
          vx=vx,
          vy=0.0,
          valid=valid,
      )
      t_parts.append(_enc_len(3, st_bytes))
    parts.append(_enc_len(2, b''.join(t_parts)))

  # fn=11 tracks_to_predict: track_index=0 and 1
  for ti in (0, 1):
    parts.append(_enc_len(11, _enc_varint_field(1, ti)))

  # fn=8 map_features: 2 road edges (sfn=5, type=1 -> wm_type=15) + 2 lanes (sfn=3, type=2)
  for ei, ey in enumerate((-4.0, 8.0)):
    re_pts = [_enc_varint_field(1, 1)]
    for k in range(25):
      re_pts.append(_enc_len(2, _enc_map_point(k * 3.0 - 5.0, ey, 0.5)))
    mf = _enc_varint_field(1, 200 + ei) + _enc_len(5, b''.join(re_pts))
    parts.append(_enc_len(8, mf))

  for li, ly in enumerate((0.0, 3.5)):
    ln_pts = [_enc_varint_field(2, 2)]
    for k in range(25):
      ln_pts.append(_enc_len(8, _enc_map_point(k * 3.0 - 5.0, ly, 0.5)))
    mf = _enc_varint_field(1, 300 + li) + _enc_len(3, b''.join(ln_pts))
    parts.append(_enc_len(8, mf))

  # fn=7 dynamic_map_states (1 traffic light across 91 steps)
  for t in range(91):
    ls = (
        _enc_varint_field(1, 300)
        + _enc_varint_field(2, 6)
        + _enc_len(3, _enc_map_point(30.0, 0.0, 0.5))
    )
    parts.append(_enc_len(7, _enc_len(1, ls)))

  return b''.join(parts)


class R15ScenarioAndEvalTest(test_utils.TestCase):

  def test_zero_jax_import_gate_preserved(self):
    code = (
        'import sys\n'
        'import waymax.hardware, waymax.mode, waymax.config\n'
        'assert "jax" not in sys.modules, "jax leaked into lightweight import"\n'
        'assert waymax.config.DataFormat.SCENARIO_PROTO.value == "SCENARIO_PROTO"\n'
        'assert waymax.config.DataFormat.AUTO.value == "AUTO"\n'
    )
    env_sub = dict(os.environ)
    repo_root = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env_sub['PYTHONPATH'] = (
        f"{repo_root}{os.pathsep}{env_sub['PYTHONPATH']}"
        if env_sub.get('PYTHONPATH')
        else repo_root
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
        env=env_sub,
    )
    self.assertEqual(proc.returncode, 0, msg=proc.stderr)

  def test_format_detection_distinguishes_scenario_and_tfexample(self):
    self.assertEqual(
        womd_scenario.detect_tfrecord_format(test_utils.ROUTE_DATA_PATH),
        config.DataFormat.TFRECORD,
    )
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'synth.tfrecord')
      tfrecord.write_tfrecord(p, [_make_synthetic_scenario_proto(0)])
      self.assertEqual(
          womd_scenario.detect_tfrecord_format(p),
          config.DataFormat.SCENARIO_PROTO,
      )

  def test_scenario_dataloader_c_gpu_and_python_parity(self):
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'synth_val.tfrecord')
      recs = [_make_synthetic_scenario_proto(i) for i in range(5)]
      tfrecord.write_tfrecord(p, recs)

      # Public iter_scenario_batches with batch_dims=(3, 1), pad_last_batch=True
      batches = list(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(3, 1),
              data_format='auto',
              max_num_objects=16,
              max_num_rg_points=256,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=64,
              pad_last_batch=True,
              return_scenario_ids=True,
              num_workers=2,
          )
      )
      self.assertEqual(len(batches), 2)
      st0, vc0, sids0 = batches[0]
      st1, vc1, sids1 = batches[1]
      st0.validate()
      st1.validate()
      self.assertEqual(st0.shape, (3, 1))
      self.assertEqual(st1.shape, (3, 1))
      self.assertEqual(vc0, 3)
      self.assertEqual(vc1, 2)
      self.assertEqual(sids0, ('synth_scen_0000', 'synth_scen_0001', 'synth_scen_0002'))
      self.assertEqual(sids1, ('synth_scen_0003', 'synth_scen_0004'))

      # Compare against pure-Python fallback bit-for-bit on first 3 scenarios.
      py_st, py_vc, py_sids = next(
          womd_scenario._iter_python_fallback_batches(
              [p],
              batch_shape=(3, 1),
              flat_b=3,
              max_obj=16,
              max_rg=256,
              max_tl=4,
              include_sdc_paths=True,
              num_paths=4,
              pts_per_path=64,
              pad_last_batch=True,
              drop_remainder=False,
              return_scenario_ids=True,
              max_scenarios=3,
              device=None,
          )
      )
      self.assertEqual(py_vc, 3)
      self.assertEqual(py_sids, sids0)
      for a, b in zip(
          jax.tree_util.tree_leaves(st0),
          jax.tree_util.tree_leaves(py_st),
          strict=True,
      ):
        an, bn = np.asarray(a), np.asarray(b)
        self.assertEqual(an.shape, bn.shape)
        self.assertEqual(an.dtype, bn.dtype)
        if an.dtype == np.float32:
          np.testing.assert_allclose(an, bn, atol=1e-5, rtol=0.0)
        else:
          np.testing.assert_array_equal(an, bn)

      # Also verify simulator_state_generator with DataFormat.AUTO works!
      cfg = config.DatasetConfig(
          path=p,
          data_format=config.DataFormat.AUTO,
          repeat=1,
          batch_dims=(2,),
          max_num_objects=16,
          max_num_rg_points=256,
          include_sdc_paths=True,
          num_paths=4,
          num_points_per_path=64,
          drop_remainder=True,
      )
      gen_batches = list(womd_dataloader.simulator_state_generator(cfg))
      self.assertEqual(len(gen_batches), 2)
      self.assertEqual(gen_batches[0].shape, (2,))
      gen_batches[0].validate()

    # Also verify simulator_state_generator with DataFormat.AUTO on tf.train.Example!
    tfex_cfg = config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=config.DataFormat.AUTO,
        repeat=1,
        batch_dims=(1,),
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
    )
    tfex_st = next(womd_dataloader.simulator_state_generator(tfex_cfg))
    tfex_st.validate()

  def test_evaluate_expert_rollout_matches_lax_scan_and_supports_ad_and_f64(self):
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'eval_synth.tfrecord')
      tfrecord.write_tfrecord(p, [_make_synthetic_scenario_proto(i) for i in range(4)])
      st, vc, _ = next(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(4,),
              max_num_objects=16,
              max_num_rg_points=256,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=64,
              num_workers=2,
          )
      )
      self.assertEqual(vc, 4)

    dyn = dynamics.InvertibleBicycleModel()
    all7 = (
        'log_divergence',
        'overlap',
        'offroad',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
        'kinematic_infeasibility',
    )
    env_cfg = config.EnvironmentConfig(
        max_num_objects=16,
        metrics=config.MetricsConfig(metrics_to_run=all7),
        init_steps=11,
        precision_mode='algo_exact',
    )
    pe = env.PlanningAgentEnvironment(dyn, env_cfg)
    actor = agents.create_expert_actor(dyn)

    @jax.jit
    def ref_scan(s):
      s0 = pe.reset(s)
      def _body(cur_s, _):
        act = actor.select_action({}, cur_s, None, None).action
        sdc_act = datatypes.select_by_onehot(
            act, cur_s.object_metadata.is_sdc, keepdims=False
        )
        sn = pe.step(cur_s, sdc_act)
        return sn, pe.metrics(sn)
      s_end, hist = jax.lax.scan(_body, s0, None, length=80)
      cur = s_end.current_sim_trajectory
      is_sdc = s_end.object_metadata.is_sdc
      return (
          hist,
          datatypes.select_by_onehot(cur.x, is_sdc, keepdims=False)[..., 0],
          datatypes.select_by_onehot(cur.y, is_sdc, keepdims=False)[..., 0],
      )

    out_fused = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, pe, dyn, rollout_num_steps=80)
    )(st)

    prev = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS')
    try:
      os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
      hist_ref, ref_x, ref_y = ref_scan(st)
    finally:
      if prev is None:
        os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
      else:
        os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev

    for k in all7:
      np.testing.assert_allclose(
          np.asarray(out_fused.metrics[k].value),
          np.asarray(hist_ref[k].value),
          atol=1e-4,
          rtol=0.0,
      )
      np.testing.assert_array_equal(
          np.asarray(out_fused.metrics[k].valid),
          np.asarray(hist_ref[k].valid),
      )
    np.testing.assert_allclose(
        np.asarray(out_fused.final_sdc_x), np.asarray(ref_x), atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(out_fused.final_sdc_y), np.asarray(ref_y), atol=1e-4
    )

    # Autodiff fallback check: grad(jit(evaluate_expert_rollout)) must stay finite!
    def _loss(x_offset):
      st_mod = st.replace(
          log_trajectory=st.log_trajectory.replace(x=st.log_trajectory.x + x_offset)
      )
      out = env.evaluate_expert_rollout(st_mod, pe, dyn, rollout_num_steps=5)
      return jnp.mean(out.final_sdc_x)

    g = jax.jit(jax.grad(_loss))(jnp.float32(0.0))
    self.assertTrue(np.isfinite(float(g)))

    # math_exact fallback check
    with mode.precision_mode('math_exact'):
      out_math = env.evaluate_expert_rollout(st, pe, dyn, rollout_num_steps=5)
      self.assertEqual(out_math.final_sdc_x.shape, (4,))

  def test_exact_4corner_overlap_matches_upstream_and_preserves_math_exact(self):
    # Grazing boxes at large global coordinates (~5000m) where analytical SAT
    # and upstream 4-corner global projection can differ by 1 ULP.
    a = jnp.array([[5000.0, 5000.0, 4.0, 2.0, 0.3]], dtype=jnp.float32)
    b = jnp.array([[5004.5, 5000.0, 4.0, 2.0, 0.3]], dtype=jnp.float32)
    ov_4c = geometry._upstream_4corner_overlap(a, b)
    with mode.precision_mode('math_exact'):
      ov_math = geometry.has_overlap(a, b)
    self.assertFalse(bool(ov_4c[0]))
    self.assertFalse(bool(ov_math[0]))

    # Degenerate zero-width box returns False in both modes.
    deg = jnp.array([[5000.0, 5000.0, 4.0, 0.0, 0.3]], dtype=jnp.float32)
    self.assertFalse(bool(geometry._upstream_4corner_overlap(a, deg)[0]))
    with mode.precision_mode('math_exact'):
      self.assertFalse(bool(geometry.has_overlap(a, deg)[0]))

    # Exact CUDA helper availability check should never crash on CPU or GPU.
    _ = _ck.is_available()

  def test_evaluate_expert_rollout_edge_cases(self):
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'edge.tfrecord')
      tfrecord.write_tfrecord(p, [_make_synthetic_scenario_proto(i) for i in range(4)])
      st4, _, _ = next(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(4,),
              max_num_objects=16,
              max_num_rg_points=256,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=64,
              num_workers=2,
          )
      )
      st_scalar, _, _ = next(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(),
              max_num_objects=16,
              max_num_rg_points=256,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=64,
              num_workers=1,
          )
      )
      st_nopaths, _, _ = next(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(2,),
              max_num_objects=16,
              max_num_rg_points=256,
              max_num_tls=4,
              include_sdc_paths=False,
              num_workers=1,
          )
      )

    dyn = dynamics.InvertibleBicycleModel()
    all7 = (
        'log_divergence',
        'overlap',
        'offroad',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
        'kinematic_infeasibility',
    )

    # 1) allow_new_objects_after_warmup=False parity vs pure-JAX lax.scan
    env_no_inj = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=16,
            allow_new_objects_after_warmup=False,
            metrics=config.MetricsConfig(metrics_to_run=all7),
            init_steps=11,
            precision_mode='algo_exact',
        ),
    )
    out_no_inj = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, env_no_inj, dyn, rollout_num_steps=20)
    )(st4)
    prev = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS')
    try:
      os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
      ref_no_inj = jax.jit(
          lambda s: env.evaluate_expert_rollout(s, env_no_inj, dyn, rollout_num_steps=20)
      )(st4)
    finally:
      if prev is None:
        os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
      else:
        os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev
    for k in all7:
      np.testing.assert_allclose(
          np.asarray(out_no_inj.metrics[k].value),
          np.asarray(ref_no_inj.metrics[k].value),
          atol=1e-4,
          rtol=0.0,
      )
      np.testing.assert_array_equal(
          np.asarray(out_no_inj.metrics[k].valid),
          np.asarray(ref_no_inj.metrics[k].valid),
      )

    # 2) batch_dims=() (unbatched) and jax.vmap(evaluate_expert_rollout) parity
    env_std = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=16,
            metrics=config.MetricsConfig(metrics_to_run=all7),
            init_steps=11,
            precision_mode='algo_exact',
        ),
    )
    self.assertEqual(st_scalar.shape, ())
    out_scalar = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, env_std, dyn, rollout_num_steps=15)
    )(st_scalar)
    self.assertEqual(out_scalar.final_sdc_x.shape, ())
    self.assertEqual(out_scalar.metrics['offroad'].value.shape, (15,))

    out_batched = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, env_std, dyn, rollout_num_steps=15)
    )(st4)
    out_vmapped = jax.jit(
        jax.vmap(lambda s: env.evaluate_expert_rollout(s, env_std, dyn, rollout_num_steps=15))
    )(st4)
    # vmap maps axis 0 over batch (4,) -> metrics shape (4, 15); batched is (15, 4).
    self.assertEqual(out_vmapped.metrics['offroad'].value.shape, (4, 15))
    for k in all7:
      np.testing.assert_allclose(
          np.asarray(out_vmapped.metrics[k].value),
          np.asarray(out_batched.metrics[k].value).T,
          atol=1e-4,
          rtol=0.0,
      )
      np.testing.assert_array_equal(
          np.asarray(out_vmapped.metrics[k].valid),
          np.asarray(out_batched.metrics[k].valid).T,
      )
    np.testing.assert_allclose(
        np.asarray(out_vmapped.final_sdc_x),
        np.asarray(out_batched.final_sdc_x),
        atol=1e-5,
    )

    # 3) include_sdc_paths=False -> sdc_paths is None, clean fallback on non-route metrics
    self.assertIsNone(st_nopaths.sdc_paths)
    env_noroute = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=16,
            metrics=config.MetricsConfig(
                metrics_to_run=('offroad', 'overlap', 'log_divergence', 'kinematic_infeasibility')
            ),
            init_steps=11,
        ),
    )
    out_noroute = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, env_noroute, dyn, rollout_num_steps=10)
    )(st_nopaths)
    self.assertEqual(out_noroute.metrics['offroad'].value.shape, (10, 2))

    # 4) No road-edge points (all roadgraph valid=False) + NaN in invalid roadgraph slot
    rg_no_edge = st4.roadgraph_points.replace(
        valid=jnp.zeros_like(st4.roadgraph_points.valid),
        x=st4.roadgraph_points.x.at[:, 5].set(jnp.nan),
    )
    st_no_edge = st4.replace(roadgraph_points=rg_no_edge)
    out_ne = jax.jit(
        lambda s: env.evaluate_expert_rollout(s, env_std, dyn, rollout_num_steps=10)
    )(st_no_edge)
    try:
      os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
      ref_ne = jax.jit(
          lambda s: env.evaluate_expert_rollout(s, env_std, dyn, rollout_num_steps=10)
      )(st_no_edge)
    finally:
      if prev is None:
        os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
      else:
        os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev
    np.testing.assert_array_equal(
        np.asarray(out_ne.metrics['offroad'].value),
        np.asarray(ref_ne.metrics['offroad'].value),
    )

    # 5) grad(lax.scan) through PlanningAgentEnvironment step + metrics stays finite
    actor = agents.create_expert_actor(dyn)

    def _scan_loss(dx):
      s_in = st4.replace(
          log_trajectory=st4.log_trajectory.replace(x=st4.log_trajectory.x + dx)
      )
      s0 = env_std.reset(s_in)
      def _body(cur, _):
        act = actor.select_action({}, cur, None, None).action
        sdc_act = datatypes.select_by_onehot(act, cur.object_metadata.is_sdc, keepdims=False)
        nxt = env_std.step(cur, sdc_act)
        m = env_std.metrics(nxt)
        # Include both trajectory position and metrics in scan output to exercise AD.
        return nxt, jnp.mean(nxt.current_sim_trajectory.x) + 0.0 * jnp.mean(m['offroad'].value)
      _, vals = jax.lax.scan(_body, s0, None, length=5)
      return jnp.mean(vals)

    g_scan = jax.jit(jax.grad(_scan_loss))(jnp.float32(0.0))
    self.assertTrue(np.isfinite(float(g_scan)))

  def test_float64_and_int64_fallback(self):
    code = (
        'import jax, jax.numpy as jnp, numpy as np\n'
        'jax.config.update("jax_enable_x64", True)\n'
        'from waymax import config, dynamics, env\n'
        'from waymax.metrics import roadgraph as rg_metrics\n'
        'from waymax.utils import geometry\n'
        'from tests.test_r15_scenario_and_eval import _make_synthetic_scenario_proto\n'
        'from waymax.dataloader import tfrecord, womd_scenario\n'
        'import tempfile, os\n'
        'with tempfile.TemporaryDirectory() as td:\n'
        '  p = os.path.join(td, "f64.tfrecord")\n'
        '  tfrecord.write_tfrecord(p, [_make_synthetic_scenario_proto(0), _make_synthetic_scenario_proto(1)])\n'
        '  st, _, _ = next(womd_scenario.iter_scenario_batches(p, batch_dims=(2,), max_num_objects=16, max_num_rg_points=128, max_num_tls=4, include_sdc_paths=True, num_paths=4, num_points_per_path=32, num_workers=1))\n'
        '# 1) float64 reset, roadgraph offroad, and 4-corner overlap bypass float32 CUDA FFI.\n'
        'st64 = jax.tree.map(lambda a: a.astype(jnp.float64) if a.dtype == jnp.float32 else (a.astype(jnp.int64) if a.dtype == jnp.int32 else a), st)\n'
        'dyn = dynamics.InvertibleBicycleModel()\n'
        'all7 = ("log_divergence","overlap","offroad","sdc_wrongway","sdc_progression","sdc_off_route","kinematic_infeasibility")\n'
        'pe = env.PlanningAgentEnvironment(dyn, config.EnvironmentConfig(max_num_objects=16, metrics=config.MetricsConfig(metrics_to_run=all7), init_steps=11))\n'
        's0 = jax.jit(pe.reset)(st64)\n'
        'assert s0.sim_trajectory.x.dtype == jnp.float64, s0.sim_trajectory.x.dtype\n'
        'assert s0.sim_trajectory.timestamp_micros.dtype == jnp.int64\n'
        'off = jax.jit(rg_metrics.is_offroad)(s0.current_sim_trajectory, s0.roadgraph_points)\n'
        'assert off.shape == (2, 16)\n'
        'b = jnp.array([[5000.0, 5000.0, 4.0, 2.0, 0.3]], dtype=jnp.float64)\n'
        'assert bool(geometry.has_overlap(b, b)[0])\n'
        'assert bool(geometry._upstream_4corner_overlap(b, b)[0])\n'
        '# 2) int64 timestamps & roadgraph ids cleanly fall back in reset/step/metrics.\n'
        'st_i64 = st.replace(\n'
        '    log_trajectory=st.log_trajectory.replace(timestamp_micros=st.log_trajectory.timestamp_micros.astype(jnp.int64)),\n'
        '    roadgraph_points=st.roadgraph_points.replace(ids=st.roadgraph_points.ids.astype(jnp.int64)),\n'
        ')\n'
        'pe_no_kim = env.PlanningAgentEnvironment(dyn, config.EnvironmentConfig(max_num_objects=16, metrics=config.MetricsConfig(metrics_to_run=("log_divergence","overlap","offroad","sdc_wrongway","sdc_progression","sdc_off_route")), init_steps=11))\n'
        'out_i64 = jax.jit(lambda s: env.evaluate_expert_rollout(s, pe_no_kim, dyn, rollout_num_steps=5))(st_i64)\n'
        'assert np.all(np.isfinite(np.asarray(out_i64.final_sdc_x)))\n'
    )
    env_sub = dict(os.environ)
    repo_root = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env_sub['PYTHONPATH'] = (
        f"{repo_root}{os.pathsep}{env_sub['PYTHONPATH']}"
        if env_sub.get('PYTHONPATH')
        else repo_root
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
        env=env_sub,
    )
    self.assertEqual(proc.returncode, 0, msg=proc.stderr)

  def test_compact_slab_overflow_and_repeat_termination(self):
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'ovf.tfrecord')
      tfrecord.write_tfrecord(p, [_make_synthetic_scenario_proto(i) for i in range(3)])

      # repeat=None with drop_remainder=True and dataset < batch_size must not hang.
      empty = list(
          womd_scenario.iter_scenario_batches(
              p,
              batch_dims=(8,),
              max_num_objects=16,
              max_num_rg_points=128,
              max_num_tls=4,
              include_sdc_paths=False,
              pad_last_batch=False,
              drop_remainder=True,
              repeat=None,
              num_workers=1,
          )
      )
      self.assertEqual(empty, [])

      # Exercise SLAB_TOO_SMALL overflow recovery directly in the C99 reader.
      if womd_scenario.HAS_C_SCENARIO_DECODER:
        cmod = womd_scenario._womd_scenario_c
        rdr = cmod.ScenarioReader([p], 16, 128, 4, 4, 32, 1, -1)
        try:
          f32 = np.empty(64, dtype=np.float32)  # Deliberately tiny -> SLAB_TOO_SMALL
          i32 = np.empty(64, dtype=np.int32)
          u8 = np.empty(64, dtype=np.uint8)
          with self.assertRaises(BufferError) as ctx:
            rdr.next_batch_compact(3, f32, i32, u8, False, True)
          msg = str(ctx.exception)
          self.assertTrue(msg.startswith('SLAB_TOO_SMALL:'), msg)
          parts = [int(x) for x in msg.split(':', 1)[1].split(',')]
          vc, req_f32, req_i32, req_u8 = parts[0], parts[1], parts[2], parts[3]
          self.assertEqual(vc, 3)
          f32_ok = np.empty(req_f32, dtype=np.float32)
          i32_ok = np.empty(req_i32, dtype=np.int32)
          u8_ok = np.empty(req_u8, dtype=np.uint8)
          uf, ui, uu = rdr.repack_compact(f32_ok, i32_ok, u8_ok)
          self.assertEqual((uf, ui, uu), (req_f32, req_i32, req_u8))
          self.assertEqual(
              tuple(rdr.last_sids(vc)),
              ('synth_scen_0000', 'synth_scen_0001', 'synth_scen_0002'),
          )
        finally:
          rdr.close()

  def test_audit_regressions_all9(self):
    # Bug 1: multi-file TFRECORD sequence must not silently drop paths[1:]
    raw_rec = next(tfrecord.iter_tfrecord_bytes([test_utils.ROUTE_DATA_PATH]))
    with tempfile.TemporaryDirectory() as td:
      p0 = os.path.join(td, 'a.tfrecord')
      p1 = os.path.join(td, 'b.tfrecord')
      tfrecord.write_tfrecord(p0, [raw_rec])
      tfrecord.write_tfrecord(p1, [raw_rec])
      got_multi = list(
          womd_scenario.iter_scenario_batches(
              [p0, p1],
              batch_dims=(1,),
              data_format='auto',
              max_num_objects=32,
              include_sdc_paths=True,
              num_paths=test_utils.ROUTE_NUM_PATHS,
              num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
              drop_remainder=False,
              repeat=1,
          )
      )
      self.assertEqual(sum(vc for _, vc, _ in got_multi), 2)

      # Bug 2: multi-dim batch_dims=(4, 2) unpadded tail with vc=5 (not divisible by 2)
      # and vc=4 (divisible by 2) across C/GPU and Python fallback.
      ps5 = os.path.join(td, 's5.tfrecord')
      tfrecord.write_tfrecord(ps5, [_make_synthetic_scenario_proto(i) for i in range(5)])
      b_tail5 = list(
          womd_scenario.iter_scenario_batches(
              ps5,
              batch_dims=(4, 2),
              max_num_objects=16,
              max_num_rg_points=128,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=32,
              pad_last_batch=False,
              drop_remainder=False,
              num_workers=2,
          )
      )
      self.assertEqual(len(b_tail5), 1)
      self.assertEqual(b_tail5[0][1], 5)
      self.assertEqual(b_tail5[0][0].shape, (5,))
      b_tail5[0][0].validate()

      py_tail5 = list(
          womd_scenario._iter_python_fallback_batches(
              [ps5],
              batch_shape=(4, 2),
              flat_b=8,
              max_obj=16,
              max_rg=128,
              max_tl=4,
              include_sdc_paths=True,
              num_paths=4,
              pts_per_path=32,
              pad_last_batch=False,
              drop_remainder=False,
              return_scenario_ids=False,
              max_scenarios=None,
              device=None,
          )
      )
      self.assertEqual(py_tail5[0][0].shape, (5,))

      # Divisible tail vc=4 with batch_dims=(4, 2) reshapes cleanly to (2, 2).
      b_tail4 = list(
          womd_scenario.iter_scenario_batches(
              ps5,
              batch_dims=(4, 2),
              max_num_objects=16,
              max_num_rg_points=128,
              max_num_tls=4,
              include_sdc_paths=False,
              pad_last_batch=False,
              drop_remainder=False,
              max_scenarios=4,
              num_workers=1,
          )
      )
      self.assertEqual(b_tail4[0][0].shape, (2, 2))

      # Bug 7: out-of-order MapFeature before Track + MapFeature after Track
      # must match Python fallback priority & rg_ids bit-for-bit.
      f_far = _enc_varint_field(1, 10) + _enc_len(
          3,
          _enc_varint_field(2, 2)
          + _enc_len(8, _enc_map_point(1.0, 0.0, 0.0))
          + _enc_len(8, _enc_map_point(2.0, 0.0, 0.0)),
      )
      f_near = _enc_varint_field(1, 20) + _enc_len(
          3,
          _enc_varint_field(2, 2)
          + _enc_len(8, _enc_map_point(1000.0, 0.0, 0.0))
          + _enc_len(8, _enc_map_point(1001.0, 0.0, 0.0)),
      )
      sdc_track = (
          _enc_varint_field(1, 1)
          + _enc_varint_field(2, 1)
          + b''.join(
              _enc_len(
                  3,
                  _enc_object_state(1000.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0, 1.0, 0.0, True),
              )
              for _ in range(91)
          )
      )
      ooo_rec = (
          _enc_len(5, b'ooo_scen')
          + _enc_varint_field(6, 0)
          + _enc_varint_field(10, 10)
          + _enc_len(8, f_far)    # precedes Track -> closer to (0,0) than f_near!
          + _enc_len(2, sdc_track)  # SDC at (1000, 0)
          + _enc_len(8, f_near)   # follows Track -> closer to SDC (1000, 0)!
      )
      pooo = os.path.join(td, 'ooo.tfrecord')
      tfrecord.write_tfrecord(pooo, [ooo_rec])
      st_ooo, _, _ = next(
          womd_scenario.iter_scenario_batches(
              pooo,
              batch_dims=(1,),
              max_num_objects=4,
              max_num_rg_points=8,
              max_num_tls=1,
              include_sdc_paths=False,
              num_workers=1,
          )
      )
      py_ooo, _, _ = next(
          womd_scenario._iter_python_fallback_batches(
              [pooo],
              batch_shape=(1,),
              flat_b=1,
              max_obj=4,
              max_rg=8,
              max_tl=1,
              include_sdc_paths=False,
              num_paths=0,
              pts_per_path=0,
              pad_last_batch=True,
              drop_remainder=False,
              return_scenario_ids=False,
              max_scenarios=1,
              device=None,
          )
      )
      np.testing.assert_array_equal(
          np.asarray(st_ooo.roadgraph_points.ids),
          np.asarray(py_ooo.roadgraph_points.ids),
      )
      self.assertEqual(list(np.asarray(st_ooo.roadgraph_points.ids)[0, :4]), [20, 20, 10, 10])

      # Bug 9a: early close of iter_scenario_batches does not hang or leak threads.
      pmany = os.path.join(td, 'many.tfrecord')
      tfrecord.write_tfrecord(pmany, [_make_synthetic_scenario_proto(i) for i in range(12)])
      gen_early = womd_scenario.iter_scenario_batches(
          pmany,
          batch_dims=(2,),
          max_num_objects=16,
          max_num_rg_points=128,
          max_num_tls=4,
          include_sdc_paths=True,
          num_paths=4,
          num_points_per_path=32,
          num_workers=2,
          prefetch_size=2,
      )
      _ = next(gen_early)
      gen_early.close()

      # Bug 9b: num_paths > 255 must not truncate paths >= 256 on GPU unpack.
      many_lanes = [
          _enc_len(5, b'many_lanes'),
          _enc_varint_field(6, 0),
          _enc_varint_field(10, 10),
          _enc_len(2, sdc_track),
      ]
      for li in range(262):
        ln_pts = [
            _enc_varint_field(2, 2),
            _enc_len(8, _enc_map_point(1000.0 + li * 0.1, 0.0, 0.0)),
            _enc_len(8, _enc_map_point(1001.0 + li * 0.1, 0.0, 0.0)),
        ]
        many_lanes.append(_enc_len(8, _enc_varint_field(1, 500 + li) + _enc_len(3, b''.join(ln_pts))))
      pmp = os.path.join(td, 'many_paths.tfrecord')
      tfrecord.write_tfrecord(pmp, [b''.join(many_lanes)])
      st_mp, _, _ = next(
          womd_scenario.iter_scenario_batches(
              pmp,
              batch_dims=(1,),
              max_num_objects=4,
              max_num_rg_points=600,
              max_num_tls=1,
              include_sdc_paths=True,
              num_paths=260,
              num_points_per_path=4,
              num_workers=1,
          )
      )
      assert st_mp.sdc_paths is not None
      self.assertTrue(bool(np.asarray(st_mp.sdc_paths.valid)[0, 259, 0]))
      self.assertGreaterEqual(int(np.asarray(st_mp.sdc_paths.ids)[0, 259, 0]), 500)

    # Bug 3, 4, 5, 6: env & metric edge cases
    with tempfile.TemporaryDirectory() as td:
      p4 = os.path.join(td, 'env4.tfrecord')
      tfrecord.write_tfrecord(p4, [_make_synthetic_scenario_proto(i) for i in range(4)])
      st4, _, _ = next(
          womd_scenario.iter_scenario_batches(
              p4,
              batch_dims=(4,),
              max_num_objects=16,
              max_num_rg_points=128,
              max_num_tls=4,
              include_sdc_paths=True,
              num_paths=4,
              num_points_per_path=32,
              num_workers=1,
          )
      )
    dyn = dynamics.InvertibleBicycleModel()
    all7 = (
        'log_divergence',
        'overlap',
        'offroad',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
        'kinematic_infeasibility',
    )
    pe16 = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=16,
            metrics=config.MetricsConfig(metrics_to_run=all7),
            init_steps=11,
        ),
    )

    # Bug 3: roadgraph_points=None must not crash _can_use_fused_all7_sdc_cuda.
    from waymax.env import planning_agent_environment as _pae_mod

    s0 = pe16.reset(st4)
    s_norg = s0.replace(roadgraph_points=None)
    ok_norg, _, _, _ = _pae_mod._can_use_fused_all7_sdc_cuda(all7, s_norg)
    self.assertFalse(ok_norg)

    # Bug 4: broadcastable action.data (1, 2) on batched state (4,) must not OOB.
    act_bcast = datatypes.Action(
        data=jnp.zeros((1, 2), dtype=jnp.float32),
        valid=jnp.ones((1, 1), dtype=jnp.bool_),
    )
    s1_bcast = jax.jit(pe16.step)(s0, act_bcast)
    self.assertEqual(s1_bcast.shape, (4,))

    # Bug 5: OverlapMetric.compute_overlap in math_exact matches compute_sdc.
    from waymax.metrics import overlap as _ov_mod

    with mode.precision_mode('math_exact'):
      ov_all = jax.jit(_ov_mod.OverlapMetric().compute)(s0)
      ov_sdc = jax.jit(_ov_mod.OverlapMetric().compute_sdc)(s0)
      ov_sel = datatypes.select_by_onehot(ov_all, s0.object_metadata.is_sdc, keepdims=False)
      np.testing.assert_array_equal(np.asarray(ov_sdc.value), np.asarray(ov_sel.value))

    # Bug 6: evaluate_expert_rollout must assert env.config.max_num_objects == scenario num_objects.
    pe32 = env.PlanningAgentEnvironment(
        dyn,
        config.EnvironmentConfig(
            max_num_objects=32,
            metrics=config.MetricsConfig(metrics_to_run=all7),
            init_steps=11,
        ),
    )
    with self.assertRaises(AssertionError):
      env.evaluate_expert_rollout(st4, pe32, dyn, rollout_num_steps=5)

  def test_womd_compact_slab_rg_rem1_matches_dense_and_initializes_all_headers(self):
    """When rg_cur == max_rg - 1 (rem == 1), a skipped multi-point feature followed by
    a 1-point feature (stop sign) must break identically in counting, compact packing,
    and dense packing without leaving uninitialized rf_hdr entries."""
    parts: list[bytes] = []
    parts.append(_enc_len(5, b'rem1_repro'))
    parts.append(_enc_len(1, b''.join(struct.pack('<d', t * 0.1) for t in range(91))))
    parts.append(_enc_varint_field(10, 10))
    parts.append(_enc_varint_field(6, 0))
    t_parts = [_enc_varint_field(1, 100), _enc_varint_field(2, 1)]
    for t in range(91):
      t_parts.append(_enc_len(3, _enc_object_state(float(t), 0.0, 0.0, 4.5, 2.0, 1.5, 0.0, 1.0, 0.0, True)))
    parts.append(_enc_len(2, b''.join(t_parts)))

    # Feature 1: 5-point lane closest to SDC at x=10 (consumes 5 of max_rg=6 -> rem == 1)
    ln1 = [_enc_varint_field(2, 2)] + [_enc_len(8, _enc_map_point(10.0 + float(k) * 0.1, 0.0, 0.0)) for k in range(5)]
    parts.append(_enc_len(8, _enc_varint_field(1, 300) + _enc_len(3, b''.join(ln1))))
    # Feature 2: 3-point lane at x=20 (needs >= 2 pts; rem == 1 -> written == 0 -> break)
    ln2 = [_enc_varint_field(2, 2)] + [_enc_len(8, _enc_map_point(20.0 + float(k), 1.0, 0.0)) for k in range(3)]
    parts.append(_enc_len(8, _enc_varint_field(1, 301) + _enc_len(3, b''.join(ln2))))
    # Feature 3: 1-point stop sign at x=30 (fn=7, position fn=2; must NOT be counted after Feature 2 broke)
    ss = _enc_len(2, _enc_map_point(30.0, 2.0, 0.0))
    parts.append(_enc_len(8, _enc_varint_field(1, 302) + _enc_len(7, ss)))

    proto_bytes = b''.join(parts)
    with tempfile.TemporaryDirectory() as td:
      p = os.path.join(td, 'rem1.tfrecord')
      tfrecord.write_tfrecord(p, [proto_bytes])
      max_rg = 6
      rd = womd_scenario._open_scenario_reader([p], 4, max_rg, 4, 4, 16, 1, None)
      rc = womd_scenario._open_scenario_reader([p], 4, max_rg, 4, 4, 16, 1, None)
      try:
        bufs = womd_scenario._alloc_dense_host_buffers(1, 4, max_rg, 4, False, 4, 16, include_sim_traj=True)
        vc_d, _ = rd.next_batch_dense(1, bufs, False, True)
        sf = np.full(16384, 12345.0, dtype=np.float32)
        si = np.full(4096, -999999, dtype=np.int32)
        su = np.full(4096, 99, dtype=np.uint8)
        vc_c, _, _, _, _ = rc.next_batch_compact(1, sf, si, su, False, True)
        self.assertEqual(vc_d, 1)
        self.assertEqual(vc_c, 1)
        rg_x_d, rg_valid_d = bufs[17], bufs[25]
        self.assertEqual(int(rg_valid_d[0].sum()), 5)
        sh = si[16:32]
        f0, i0, tr_cnt, rg_fc, rg_cur = int(sh[0]), int(sh[1]), int(sh[3]), int(sh[5]), int(sh[6])
        self.assertEqual(rg_cur, 5)
        self.assertEqual(rg_fc, 1)
        rf_hdr = si[i0 + tr_cnt * 2 : i0 + tr_cnt * 2 + rg_fc * 4].reshape(rg_fc, 4)
        self.assertEqual(int((rf_hdr == -999999).sum()), 0)
        f_rg_x = sf[f0 + tr_cnt * (6 * 91 + 3) : f0 + tr_cnt * (6 * 91 + 3) + rg_cur]
        np.testing.assert_array_equal(f_rg_x, rg_x_d[0, :rg_cur])
      finally:
        rd.close()
        rc.close()


if __name__ == '__main__':
  unittest.main()

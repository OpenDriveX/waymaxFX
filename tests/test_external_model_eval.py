# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE

"""Tests for external-model evaluation, ClosedLoopSession, and fused CUDA kernels."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np

from waymax import agents, config, datatypes, dynamics, env, metrics, mode
from waymax.dataloader import womd_scenario
from waymax.datatypes import roadgraph as wm_rg
from waymax.metrics import abstract_metric, metric_factory
from waymax.utils import test_utils


@contextmanager
def _disable_cuda_kernels():
  prev = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS')
  os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
  try:
    yield
  finally:
    if prev is None:
      os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
    else:
      os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev


def _assert_bit_equal(a, b, msg: str = '') -> None:
  an = np.asarray(a)
  bn = np.asarray(b)
  assert an.shape == bn.shape, f'{msg}: shape {an.shape} != {bn.shape}'
  assert an.dtype == bn.dtype, f'{msg}: dtype {an.dtype} != {bn.dtype}'
  if an.dtype == np.bool_ or np.issubdtype(an.dtype, np.integer):
    diff = int(np.sum(an != bn))
    assert diff == 0, f'{msg}: int/bool diff count={diff}'
  else:
    view_dt = np.uint32 if an.dtype == np.float32 else np.uint64
    au = an.view(view_dt)
    bu = bn.view(view_dt)
    both_nan = np.isnan(an) & np.isnan(bn)
    diff = int(np.sum((au != bu) & ~both_nan))
    if diff:
      max_abs = float(np.nanmax(np.abs(an - bn)))
      raise AssertionError(f'{msg}: float bit diff count={diff}, max_abs={max_abs}')


def _make_batched_state(
    batch_size: int = 4,
    *,
    num_timesteps: int = 91,
    include_sdc_paths: bool = True,
) -> datatypes.SimulatorState:
  """Creates a realistic batched SimulatorState from bundled route testdata."""
  from waymax.dataloader import womd_dataloader

  cfg = config.DatasetConfig(
      path=test_utils.ROUTE_DATA_PATH,
      data_format=config.DataFormat.TFRECORD,
      batch_dims=(),
      repeat=1,
      include_sdc_paths=include_sdc_paths,
      num_paths=test_utils.ROUTE_NUM_PATHS if include_sdc_paths else None,
      num_points_per_path=(
          test_utils.ROUTE_NUM_POINTS_PER_PATH if include_sdc_paths else None
      ),
      max_num_objects=128,
      max_num_rg_points=30000,
      num_workers=1,
      prefetch_size=1,
  )
  base = next(womd_dataloader.simulator_state_generator(cfg))
  if num_timesteps != base.log_trajectory.num_timesteps:
    reps = (num_timesteps + base.log_trajectory.num_timesteps - 1) // base.log_trajectory.num_timesteps
    def _tile_t(x):
      if isinstance(x, jax.Array) and x.ndim >= 2 and x.shape[-1] == base.log_trajectory.num_timesteps:
        return jnp.concatenate([x] * reps, axis=-1)[..., :num_timesteps]
      return x
    base = base.replace(
        sim_trajectory=jax.tree.map(_tile_t, base.sim_trajectory),
        log_trajectory=jax.tree.map(_tile_t, base.log_trajectory),
        log_traffic_light=jax.tree.map(_tile_t, base.log_traffic_light),
    )
  def _stack(leaf):
    return jnp.stack([leaf] * batch_size, axis=0)
  st = jax.tree.map(_stack, base)
  offsets = jnp.arange(batch_size, dtype=jnp.float32)[:, None, None] * 0.25
  st = st.replace(
      log_trajectory=st.log_trajectory.replace(
          x=st.log_trajectory.x + offsets,
          y=st.log_trajectory.y - offsets * 0.5,
      ),
      sim_trajectory=st.sim_trajectory.replace(
          x=st.sim_trajectory.x + offsets,
          y=st.sim_trajectory.y - offsets * 0.5,
      ),
  )
  return st


class _DummyCustomMetric(abstract_metric.AbstractMetric):
  """Simple custom metric for testing std + custom mixed metric paths."""

  def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
    cur = simulator_state.current_sim_trajectory
    return abstract_metric.MetricResult.create_and_validate(
        cur.x[..., 0] * 0.5, cur.valid[..., 0]
    )


class ExternalModelEvalTest(unittest.TestCase):

  def test_subset_metrics_parity_and_custom_mix(self):
    st_full = _make_batched_state(batch_size=4, include_sdc_paths=True)
    st_nosp = _make_batched_state(batch_size=4, include_sdc_paths=False)
    metric_factory.register_metric('_test_dummy_custom', _DummyCustomMetric())
    try:
      cases = [
          (('log_divergence', 'overlap', 'offroad'), st_full),
          (('log_divergence', 'overlap', 'offroad', 'kinematic_infeasibility'), st_nosp),
          (('offroad', 'overlap', 'sdc_wrongway', 'sdc_progression', 'sdc_off_route'), st_full),
          (('overlap',), st_nosp),
          (('log_divergence', 'overlap', 'offroad', '_test_dummy_custom'), st_nosp),
          (
              (
                  'offroad',
                  'overlap',
                  'log_divergence',
                  'kinematic_infeasibility',
                  'sdc_wrongway',
                  'sdc_progression',
                  'sdc_off_route',
              ),
              st_full,
          ),
      ]
      for mset, st_in in cases:
        cfg = config.EnvironmentConfig(
            max_num_objects=st_in.log_trajectory.num_objects,
            init_steps=11,
            metrics=config.MetricsConfig(metrics_to_run=mset),
        )
        e = env.PlanningAgentEnvironment(
            dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg
        )
        s0 = jax.jit(e.reset)(st_in)
        act = datatypes.Action(
            data=jnp.full((4, 2), 0.25, dtype=jnp.float32),
            valid=jnp.ones((4, 1), dtype=jnp.bool_),
        )
        s1 = jax.jit(e.step)(s0, act)
        m_fast = jax.jit(e.metrics)(s1)
        with _disable_cuda_kernels():
          m_ref = jax.jit(e.metrics)(s1)
        self.assertEqual(set(m_fast.keys()), set(mset))
        for k in mset:
          _assert_bit_equal(m_fast[k].value, m_ref[k].value, f'{mset}.{k}.val')
          _assert_bit_equal(m_fast[k].valid, m_ref[k].valid, f'{mset}.{k}.valid')

      # vmap & math_exact isolation check
      cfg3 = config.EnvironmentConfig(
          max_num_objects=st_full.log_trajectory.num_objects,
          init_steps=11,
          metrics=config.MetricsConfig(metrics_to_run=('log_divergence', 'overlap', 'offroad')),
      )
      e3 = env.PlanningAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg3)
      s_vm = jax.jit(e3.reset)(st_full)
      s_vm_batched_ts = s_vm.replace(timestep=jnp.full((4,), 10, dtype=jnp.int32))
      m_vm = jax.jit(jax.vmap(e3.metrics))(s_vm_batched_ts)
      with _disable_cuda_kernels():
        m_vm_ref = jax.jit(jax.vmap(e3.metrics))(s_vm_batched_ts)
      for k in ('log_divergence', 'overlap', 'offroad'):
        _assert_bit_equal(m_vm[k].value, m_vm_ref[k].value, f'vmap.{k}.val')
        _assert_bit_equal(m_vm[k].valid, m_vm_ref[k].valid, f'vmap.{k}.valid')

      with mode.precision_mode('math_exact'):
        m_me = jax.jit(e3.metrics)(s_vm)
      with _disable_cuda_kernels(), mode.precision_mode('math_exact'):
        m_me_ref = jax.jit(e3.metrics)(s_vm)
      for k in ('log_divergence', 'overlap', 'offroad'):
        _assert_bit_equal(m_me[k].value, m_me_ref[k].value, f'math_exact.{k}.val')
    finally:
      metric_factory._METRICS_REGISTRY.pop('_test_dummy_custom', None)

  def test_overlap_sdc_edge_cases(self):
    st = _make_batched_state(batch_size=3)
    # Make scenario 0 have all-False is_sdc, scenario 1 have overlapping boxes, scenario 2 NaN box.
    is_sdc = np.asarray(st.object_metadata.is_sdc).copy()
    is_sdc[0, :] = False
    sim_x = np.asarray(st.sim_trajectory.x).copy()
    sim_y = np.asarray(st.sim_trajectory.y).copy()
    sim_l = np.asarray(st.sim_trajectory.length).copy()
    sim_w = np.asarray(st.sim_trajectory.width).copy()
    sim_v = np.asarray(st.sim_trajectory.valid).copy()
    sdc1 = int(np.argmax(is_sdc[1]))
    other1 = (sdc1 + 1) % sim_x.shape[1]
    sim_x[1, other1, :] = sim_x[1, sdc1, :]
    sim_y[1, other1, :] = sim_y[1, sdc1, :]
    sim_l[1, other1, :] = 4.5
    sim_w[1, other1, :] = 2.0
    sim_l[1, sdc1, :] = 4.5
    sim_w[1, sdc1, :] = 2.0
    sim_v[1, other1, :] = True
    sim_v[1, sdc1, :] = True
    sdc2 = int(np.argmax(is_sdc[2]))
    sim_x[2, sdc2, :] = np.nan

    st_edge = st.replace(
        object_metadata=st.object_metadata.replace(is_sdc=jnp.asarray(is_sdc)),
        sim_trajectory=st.sim_trajectory.replace(
            x=jnp.asarray(sim_x),
            y=jnp.asarray(sim_y),
            length=jnp.asarray(sim_l),
            width=jnp.asarray(sim_w),
            valid=jnp.asarray(sim_v),
        ),
        timestep=jnp.full((3,), 10, dtype=jnp.int32),
    )
    ov = metrics.OverlapMetric()
    r_fast = jax.jit(ov.compute_sdc)(st_edge)
    with _disable_cuda_kernels():
      r_ref = jax.jit(ov.compute_sdc)(st_edge)
    _assert_bit_equal(r_fast.value, r_ref.value, 'overlap_edge.val')
    _assert_bit_equal(r_fast.valid, r_ref.valid, 'overlap_edge.valid')
    self.assertEqual(float(r_fast.value[1]), 1.0)
    self.assertFalse(bool(r_fast.valid[0]))

  def test_state_dynamics_and_base_reset_parity_and_grad(self):
    st = _make_batched_state(batch_size=4)
    for allow_inj in (True, False):
      cfg = config.EnvironmentConfig(
          max_num_objects=st.log_trajectory.num_objects,
          init_steps=11,
          allow_new_objects_after_warmup=allow_inj,
      )
      e_pae = env.PlanningAgentEnvironment(dynamics_model=dynamics.StateDynamics(), config=cfg)
      e_base = env.BaseEnvironment(dynamics_model=dynamics.StateDynamics(), config=cfg)

      for label, e_cur in (('base', e_base), ('pae', e_pae)):
        r_fast = jax.jit(e_cur.reset)(st)
        with _disable_cuda_kernels():
          r_ref = jax.jit(e_cur.reset)(st)
        for f in ('x', 'y', 'z', 'vel_x', 'vel_y', 'yaw', 'valid', 'timestamp_micros', 'length', 'width', 'height'):
          _assert_bit_equal(
              getattr(r_fast.sim_trajectory, f),
              getattr(r_ref.sim_trajectory, f),
              f'reset_{label}_{allow_inj}.{f}',
          )

      s0 = jax.jit(e_pae.reset)(st)
      rng = np.random.default_rng(7)
      act = datatypes.Action(
          data=jnp.asarray(rng.uniform(-5.0, 5.0, size=(4, 5)).astype(np.float32)),
          valid=jnp.ones((4, 1), dtype=jnp.bool_),
      )
      s1_fast = jax.jit(e_pae.step)(s0, act)
      with _disable_cuda_kernels():
        s1_ref = jax.jit(e_pae.step)(s0, act)
      for f in ('x', 'y', 'z', 'vel_x', 'vel_y', 'yaw', 'valid', 'timestamp_micros', 'length', 'width', 'height'):
        _assert_bit_equal(
            getattr(s1_fast.sim_trajectory, f),
            getattr(s1_ref.sim_trajectory, f),
            f'state_step_{allow_inj}.{f}',
        )

    # Verify autodiff (jax.grad) falls back cleanly and gives exact gradients!
    cfg_g = config.EnvironmentConfig(max_num_objects=st.log_trajectory.num_objects, init_steps=11)
    e_g = env.PlanningAgentEnvironment(dynamics_model=dynamics.StateDynamics(), config=cfg_g)
    s0 = jax.jit(e_g.reset)(st)

    def _loss(a_data):
      sn = e_g.step(s0, datatypes.Action(data=a_data, valid=jnp.ones((4, 1), jnp.bool_)))
      return jnp.sum(sn.current_sim_trajectory.x ** 2 + sn.current_sim_trajectory.y ** 2)

    a0 = jnp.ones((4, 5), dtype=jnp.float32)
    g_fast = jax.jit(jax.grad(_loss))(a0)
    with _disable_cuda_kernels():
      g_ref = jax.jit(jax.grad(_loss))(a0)
    _assert_bit_equal(g_fast, g_ref, 'state_step_grad')

  def test_rg_topk_parity_adversarial_and_grad(self):
    for P, K in [(64, 1), (500, 100), (2048, 2000), (6000, 2000), (6000, 32)]:
      rng = np.random.default_rng(300 + P + K)
      x = np.zeros((5, P), np.float32)
      y = np.zeros((5, P), np.float32)
      v = np.ones((5, P), np.bool_)
      # 0: all identical ties
      # 1: all invalid
      v[1] = False
      x[1] = rng.standard_normal(P)
      y[1] = rng.standard_normal(P)
      # 2: mix NaN, +inf, valid, invalid
      x[2] = rng.uniform(-50, 50, P)
      y[2] = rng.uniform(-50, 50, P)
      x[2, : min(50, P)] = np.nan
      x[2, min(50, P) : min(100, P)] = np.inf
      v[2, min(100, P) : min(1000, P)] = False
      # 3: -0.0 and +0.0 ties
      x[3, ::2] = -0.0
      x[3, 1::2] = 0.0
      # 4: few closer points + rest tied
      x[4] = 10.0
      sel = rng.choice(P, size=min(40, P), replace=False)
      x[4, sel] = rng.uniform(0.0, 5.0, len(sel))

      rg_adv = datatypes.RoadgraphPoints(
          x=jnp.asarray(x),
          y=jnp.asarray(y),
          z=jnp.asarray(rng.standard_normal((5, P)).astype(np.float32)),
          dir_x=jnp.zeros((5, P), jnp.float32),
          dir_y=jnp.ones((5, P), jnp.float32),
          dir_z=jnp.zeros((5, P), jnp.float32),
          types=jnp.arange(P, dtype=jnp.int32)[None, :].repeat(5, axis=0),
          ids=jnp.arange(P, dtype=jnp.int32)[None, :].repeat(5, axis=0),
          valid=jnp.asarray(v),
      )
      ref = jnp.zeros((5, 2), jnp.float32)
      r_fast = jax.jit(
          lambda r, q, _k=K: wm_rg.filter_topk_roadgraph_points(r, q, _k)
      )(rg_adv, ref)
      with _disable_cuda_kernels():
        r_ref = jax.jit(
            lambda r, q, _k=K: wm_rg.filter_topk_roadgraph_points(r, q, _k)
        )(rg_adv, ref)
      for fld in ('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'types', 'ids', 'valid'):
        _assert_bit_equal(getattr(r_fast, fld), getattr(r_ref, fld), f'rg_topk_P{P}_K{K}.{fld}')

    # vmap + grad fallback
    rg_small = datatypes.RoadgraphPoints(
        x=jnp.linspace(-10.0, 10.0, 128, dtype=jnp.float32)[None, :].repeat(3, axis=0),
        y=jnp.zeros((3, 128), jnp.float32),
        z=jnp.zeros((3, 128), jnp.float32),
        dir_x=jnp.ones((3, 128), jnp.float32),
        dir_y=jnp.zeros((3, 128), jnp.float32),
        dir_z=jnp.zeros((3, 128), jnp.float32),
        types=jnp.ones((3, 128), jnp.int32),
        ids=jnp.arange(128, dtype=jnp.int32)[None, :].repeat(3, axis=0),
        valid=jnp.ones((3, 128), jnp.bool_),
    )
    q = jnp.array([[1.0, 0.0], [-2.0, 0.0], [3.0, 0.0]], dtype=jnp.float32)
    r_vm = jax.jit(jax.vmap(lambda r, pt: wm_rg.filter_topk_roadgraph_points(r, pt, 16)))(rg_small, q)
    with _disable_cuda_kernels():
      r_vm_ref = jax.jit(jax.vmap(lambda r, pt: wm_rg.filter_topk_roadgraph_points(r, pt, 16)))(rg_small, q)
    _assert_bit_equal(r_vm.ids, r_vm_ref.ids, 'rg_topk_vmap')

    def _rg_loss(rg_x):
      rg_cur = rg_small.replace(x=rg_x)
      out = wm_rg.filter_topk_roadgraph_points(rg_cur, q, 16)
      return jnp.sum(out.x)

    g_fast = jax.jit(jax.grad(_rg_loss))(rg_small.x)
    with _disable_cuda_kernels():
      g_ref = jax.jit(jax.grad(_rg_loss))(rg_small.x)
    _assert_bit_equal(g_fast, g_ref, 'rg_topk_grad')

  def test_evaluate_rollout_metrics_and_policy_rollout(self):
    st = _make_batched_state(batch_size=4)
    all7 = (
        'offroad',
        'overlap',
        'log_divergence',
        'kinematic_infeasibility',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
    )
    cfg = config.EnvironmentConfig(
        max_num_objects=st.log_trajectory.num_objects,
        init_steps=11,
        metrics=config.MetricsConfig(metrics_to_run=all7),
    )
    e = env.PlanningAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg)

    # 1. Callable custom policy
    def _custom_policy(s):
      return datatypes.Action(
          data=jnp.full((*s.shape, 2), 0.15, dtype=jnp.float32),
          valid=jnp.ones((*s.shape, 1), dtype=jnp.bool_),
      )

    out_pol = jax.jit(lambda sc: env.evaluate_policy_rollout(sc, _custom_policy, e, rollout_num_steps=20))(st)
    # Reference manual lax.scan
    @jax.jit
    def _ref_scan(sc):
      s0 = e.reset(sc)
      def body(s, _):
        sn = e.step(s, _custom_policy(s))
        return sn, e.metrics(sn)
      return jax.lax.scan(body, s0, None, length=20)
    _, m_ref = _ref_scan(st)
    for k in all7:
      _assert_bit_equal(out_pol.metrics[k].value, m_ref[k].value, f'pol.{k}.val')
      _assert_bit_equal(out_pol.metrics[k].valid, m_ref[k].valid, f'pol.{k}.valid')

    # 2. WaymaxActorCore (multi-agent expert auto-selected to SDC)
    exp_actor = agents.create_expert_actor(dynamics.InvertibleBicycleModel())
    out_exp_pol = jax.jit(lambda sc: env.evaluate_policy_rollout(sc, exp_actor, e, rollout_num_steps=20))(st)
    out_exp_b = jax.jit(lambda sc: env.evaluate_expert_rollout(sc, e, rollout_num_steps=20))(st)
    for k in all7:
      _assert_bit_equal(out_exp_pol.metrics[k].value, out_exp_b.metrics[k].value, f'exp_pol.{k}.val')
      _assert_bit_equal(out_exp_pol.metrics[k].valid, out_exp_b.metrics[k].valid, f'exp_pol.{k}.valid')

    # 3. Reactive IDM sim agents!
    idm = agents.IDMRoutePolicy(
        is_controlled_func=lambda s: ~s.object_metadata.is_sdc
    )
    e_idm = env.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(),
        config=cfg,
        sim_agent_actors=[idm],
        sim_agent_params=[{}],
    )
    out_idm = jax.jit(lambda sc: env.evaluate_policy_rollout(sc, _custom_policy, e_idm, rollout_num_steps=15))(st)
    @jax.jit
    def _ref_idm(sc):
      s0 = e_idm.reset(sc)
      def body(s, _):
        sn = e_idm.step(s, _custom_policy(s))
        return sn, e_idm.metrics(sn)
      return jax.lax.scan(body, s0, None, length=15)
    _, m_idm_ref = _ref_idm(st)
    for k in all7:
      _assert_bit_equal(out_idm.metrics[k].value, m_idm_ref[k].value, f'idm.{k}.val')
      _assert_bit_equal(out_idm.metrics[k].valid, m_idm_ref[k].valid, f'idm.{k}.valid')

    # 4. Chunking S = 140 > 128!
    st_long = _make_batched_state(batch_size=2, num_timesteps=160)
    cfg_long = config.EnvironmentConfig(
        max_num_objects=st_long.log_trajectory.num_objects,
        init_steps=11,
        metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap', 'log_divergence', 'kinematic_infeasibility')),
    )
    e_long = env.PlanningAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg_long)
    out_long = jax.jit(lambda sc: env.evaluate_policy_rollout(sc, _custom_policy, e_long, rollout_num_steps=140))(st_long)
    with _disable_cuda_kernels():
      m_long_ref = jax.jit(lambda s: env.evaluate_rollout_metrics(s, e_long, rollout_num_steps=140, start_step=11))(out_long.final_state)
    for k in ('offroad', 'overlap', 'log_divergence', 'kinematic_infeasibility'):
      self.assertEqual(out_long.metrics[k].value.shape, (140, 2))
      _assert_bit_equal(out_long.metrics[k].value, m_long_ref[k].value, f'chunk140.{k}.val')
      _assert_bit_equal(out_long.metrics[k].valid, m_long_ref[k].valid, f'chunk140.{k}.valid')

    # 5. BaseEnvironment fallback
    e_base = env.BaseEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg_long)
    s_b = jax.jit(e_base.reset)(st)
    m_base = jax.jit(lambda s: env.evaluate_rollout_metrics(s, e_base, rollout_num_steps=3, start_step=10))(s_b)
    self.assertEqual(m_base['overlap'].value.shape, (3, 4, st.log_trajectory.num_objects))

  def test_closed_loop_session_comprehensive(self):
    st = _make_batched_state(batch_size=4)
    st_x_orig = np.asarray(st.sim_trajectory.x).copy()
    st_log_x_orig = np.asarray(st.log_trajectory.x).copy()
    st_rg_x_orig = np.asarray(st.roadgraph_points.x).copy()
    all7 = (
        'offroad',
        'overlap',
        'log_divergence',
        'kinematic_infeasibility',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
    )

    # 1. Bicycle + StateDynamics, allow_injection True/False, JAX + NumPy + Action,
    #    mid-episode .state, history_window, roadgraph_topk, evaluate_metrics, multi-reset!
    for dyn_cls, act_dim in ((dynamics.InvertibleBicycleModel, 2), (dynamics.StateDynamics, 5)):
      for allow_inj in (True, False):
        cfg = config.EnvironmentConfig(
            max_num_objects=st.log_trajectory.num_objects,
            init_steps=11,
            allow_new_objects_after_warmup=allow_inj,
            metrics=config.MetricsConfig(metrics_to_run=all7),
        )
        e = env.PlanningAgentEnvironment(dynamics_model=dyn_cls(), config=cfg)
        rng = np.random.default_rng(50 + act_dim + int(allow_inj))
        acts_np = rng.uniform(-0.8, 0.8, size=(20, 4, act_dim)).astype(np.float32)

        def _make_ref(cur_e):
          @jax.jit
          def _ref(sc, aseq):
            s0 = cur_e.reset(sc)
            def body(s, a):
              sn = cur_e.step(s, datatypes.Action(data=a, valid=jnp.ones((4, 1), jnp.bool_)))
              return sn, cur_e.metrics(sn)
            s_mid, m1 = jax.lax.scan(body, s0, aseq[:7])
            s_end, m2 = jax.lax.scan(body, s_mid, aseq[7:])
            return s_mid, s_end, jax.tree.map(lambda x, y: jnp.concatenate([x, y], axis=0), m1, m2)
          return _ref

        s_mid_ref, _, m_ref = _make_ref(e)(st, jnp.asarray(acts_np))

        sess = env.ClosedLoopSession(e, st)
        self.assertEqual(sess.timestep, 10)
        # Exercise clamping when hist_len > t + 1
        hw_v, hw_m = sess.history_window(hist_len=15, as_torch=False)
        self.assertEqual(hw_v.shape, (4, 6, st.log_trajectory.num_objects, 15))
        self.assertEqual(hw_m.shape, (4, st.log_trajectory.num_objects, 15))

        for t in range(7):
          if t % 3 == 0:
            sess.step(jnp.asarray(acts_np[t]))
          elif t % 3 == 1:
            sess.step(acts_np[t])  # raw NumPy array!
          else:
            sess.step(datatypes.Action(data=jnp.asarray(acts_np[t]), valid=jnp.ones((4, 1), jnp.bool_)))

        s_mid = sess.state
        for f in ('x', 'y', 'z', 'vel_x', 'vel_y', 'yaw', 'valid', 'timestamp_micros', 'length', 'width', 'height'):
          _assert_bit_equal(
              getattr(s_mid.sim_trajectory, f),
              getattr(s_mid_ref.sim_trajectory, f),
              f'sess_mid_{dyn_cls.__name__}_{allow_inj}.{f}',
          )
        rg_k = sess.roadgraph_topk(topk=128, as_torch=False)
        self.assertEqual(rg_k.x.shape, (4, 128))

        for t in range(7, 20):
          sess.step(jnp.asarray(acts_np[t]))

        m_sess = sess.evaluate_metrics()
        for k in all7:
          _assert_bit_equal(m_sess[k].value, m_ref[k].value, f'sess_{dyn_cls.__name__}_{allow_inj}.{k}.val')
          _assert_bit_equal(m_sess[k].valid, m_ref[k].valid, f'sess_{dyn_cls.__name__}_{allow_inj}.{k}.valid')

        # Step metrics at t=30 matches last step of m_ref
        sm = sess.step_metrics()
        for k in all7:
          _assert_bit_equal(sm[k].value, m_ref[k].value[-1], f'step_m.{k}.val')

        # Reuse session on a second reset
        sess.reset(st)
        self.assertEqual(sess.timestep, 10)
        sess.close()

    # Verify caller's input state was NEVER mutated!
    _assert_bit_equal(st.sim_trajectory.x, st_x_orig, 'caller_sim_immutable')
    _assert_bit_equal(st.log_trajectory.x, st_log_x_orig, 'caller_log_immutable')
    _assert_bit_equal(st.roadgraph_points.x, st_rg_x_orig, 'caller_rg_immutable')

    # 2. Edge cases: no-SDC and multi-SDC scenarios!
    is_sdc_edge = np.asarray(st.object_metadata.is_sdc).copy()
    is_sdc_edge[0, :] = False  # no SDC
    is_sdc_edge[1, 0] = True
    is_sdc_edge[1, 1] = True   # multi SDC -> must gracefully skip prefill-SDC-only!
    st_edge = st.replace(
        object_metadata=st.object_metadata.replace(is_sdc=jnp.asarray(is_sdc_edge))
    )
    cfg_e = config.EnvironmentConfig(
        max_num_objects=st.log_trajectory.num_objects,
        init_steps=11,
        metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap', 'log_divergence')),
    )
    e_edge = env.PlanningAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg_e)
    sess_e = env.ClosedLoopSession(e_edge, st_edge)
    self.assertFalse(sess_e._prefilled_nonsdc)
    act0 = jnp.zeros((4, 2), jnp.float32)
    sess_e.step(act0)
    m_e = sess_e.evaluate_metrics()
    s_ref0 = jax.jit(e_edge.step)(jax.jit(e_edge.reset)(st_edge), datatypes.Action(data=act0, valid=jnp.ones((4, 1), jnp.bool_)))
    m_e_ref = jax.jit(e_edge.metrics)(s_ref0)
    for k in ('offroad', 'overlap', 'log_divergence'):
      _assert_bit_equal(m_e[k].value[0], m_e_ref[k].value, f'edge_multi_sdc.{k}.val')

    # 3. Fallback paths: reactive IDM sim agents (donating private sim_traj!) & math_exact
    idm = agents.IDMRoutePolicy(is_controlled_func=lambda s: ~s.object_metadata.is_sdc)
    e_idm = env.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(),
        config=cfg_e,
        sim_agent_actors=[idm],
        sim_agent_params=[{}],
    )
    sess_idm = env.ClosedLoopSession(e_idm, st)
    self.assertFalse(sess_idm.using_direct_cuda)
    for _ in range(5):
      sess_idm.step(act0)
    m_idm = sess_idm.evaluate_metrics()
    self.assertEqual(m_idm['overlap'].value.shape, (5, 4))
    # Caller's buffers still intact (not deleted by donation!)
    _assert_bit_equal(st.log_trajectory.x, st_log_x_orig, 'caller_log_after_idm_donate')
    _assert_bit_equal(st.roadgraph_points.x, st_rg_x_orig, 'caller_rg_after_idm_donate')

    with mode.precision_mode('math_exact'):
      sess_me = env.ClosedLoopSession(e_edge, st)
      self.assertFalse(sess_me.using_direct_cuda)
      sess_me.step(act0)
      m_me = sess_me.evaluate_metrics()
      self.assertEqual(m_me['offroad'].value.shape, (1, 4))

  def test_womd_scenario_worker_resolution(self):
    from waymax import hardware

    hw = hardware.HardwareProfile(
        logical_cpus=144,
        physical_cores=72,
        cgroup_cpu_limit=None,
        effective_cores=72.0,
        total_ram_bytes=512 * hardware.GIB,
        available_ram_bytes=400 * hardware.GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(
            hardware.GpuDeviceInfo(
                index=0,
                name='RTX 4090',
                total_vram_bytes=24 * hardware.GIB,
                free_vram_bytes=24 * hardware.GIB,
            ),
        ),
        jax_gpu_available=True,
    )
    auto_w = womd_scenario._resolve_scenario_workers('auto', hw, is_gpu=True)
    self.assertLessEqual(auto_w, 32)
    self.assertGreaterEqual(auto_w, 8)
    # Explicit manual override is honored!
    self.assertEqual(womd_scenario._resolve_scenario_workers(48, hw, is_gpu=True), 48)
    self.assertEqual(womd_scenario._resolve_scenario_workers(4, hw, is_gpu=True), 4)

  def test_zero_jax_zero_torch_import_for_lightweight_modules(self):
    code = (
        'import sys; '
        'import waymax.hardware, waymax.mode, waymax.config; '
        'assert "jax" not in sys.modules, "jax imported"; '
        'assert "torch" not in sys.modules, "torch imported"; '
        'print("OK")'
    )
    out = subprocess.check_output([sys.executable, '-c', code], text=True).strip()
    self.assertEqual(out, 'OK')

  def test_eval_rollout_custom_metric_shape_parity(self):
    st = _make_batched_state(batch_size=4, include_sdc_paths=False)
    metric_factory.register_metric('_test_dummy_custom_r2', _DummyCustomMetric())
    try:
      cfg = config.EnvironmentConfig(
          max_num_objects=st.log_trajectory.num_objects,
          init_steps=11,
          metrics=config.MetricsConfig(
              metrics_to_run=('offroad', 'overlap', '_test_dummy_custom_r2')
          ),
      )
      e = env.PlanningAgentEnvironment(
          dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg
      )
      s0 = jax.jit(e.reset)(st)
      act = datatypes.Action(
          data=jnp.zeros((4, 2), dtype=jnp.float32),
          valid=jnp.ones((4, 1), dtype=jnp.bool_),
      )
      s1 = jax.jit(e.step)(s0, act)
      m_fast = jax.jit(
          lambda s: env.evaluate_rollout_metrics(
              s, e, rollout_num_steps=1, start_step=11
          )
      )(s1)
      with _disable_cuda_kernels():
        m_ref = jax.jit(
            lambda s: env.evaluate_rollout_metrics(
                s, e, rollout_num_steps=1, start_step=11
            )
        )(s1)
      m_env = jax.jit(e.metrics)(s1)
      self.assertEqual(
          m_fast['_test_dummy_custom_r2'].value.shape,
          m_ref['_test_dummy_custom_r2'].value.shape,
      )
      self.assertEqual(
          m_fast['_test_dummy_custom_r2'].value.shape,
          (1, *m_env['_test_dummy_custom_r2'].value.shape),
      )
      _assert_bit_equal(
          m_fast['_test_dummy_custom_r2'].value,
          m_ref['_test_dummy_custom_r2'].value,
          'custom_rollout_val',
      )
    finally:
      metric_factory._METRICS_REGISTRY.pop('_test_dummy_custom_r2', None)

  def test_session_state_immutability_and_no_stale_npy_cache(self):
    st = _make_batched_state(batch_size=4)
    # Multi-SDC forces _prefilled_nonsdc=False while direct CUDA remains active.
    is_sdc = np.asarray(st.object_metadata.is_sdc).copy()
    is_sdc[1, 0] = True
    is_sdc[1, 1] = True
    st_msdc = st.replace(
        object_metadata=st.object_metadata.replace(is_sdc=jnp.asarray(is_sdc))
    )
    cfg = config.EnvironmentConfig(
        max_num_objects=st.log_trajectory.num_objects,
        init_steps=11,
        metrics=config.MetricsConfig(
            metrics_to_run=('offroad', 'overlap', 'log_divergence')
        ),
    )
    e = env.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg
    )
    sess = env.ClosedLoopSession(e, st_msdc)
    s_before = sess.state
    # Trigger JAX host _npy_value cache on s_before.sim_trajectory.x.
    snap_before = np.asarray(s_before.sim_trajectory.x).copy()

    act_np = np.full((4, 2), 0.5, dtype=np.float32)
    sess.step(act_np)
    s_after = sess.state
    s_ref = jax.jit(e.step)(
        jax.jit(e.reset)(st_msdc),
        datatypes.Action(
            data=jnp.asarray(act_np), valid=jnp.ones((4, 1), jnp.bool_)
        ),
    )
    # Previously returned s_before must remain completely unmutated on both host and GPU.
    _assert_bit_equal(s_before.sim_trajectory.x, snap_before, 's_before_host')
    _assert_bit_equal(
        s_before.sim_trajectory.x + 0.0, snap_before, 's_before_device'
    )
    # New state must match reference via both np.asarray() and device compute.
    _assert_bit_equal(
        s_after.sim_trajectory.x, s_ref.sim_trajectory.x, 's_after_vs_ref'
    )
    sess.close()

  def test_session_mid_episode_eval_and_multidim_batch_and_bad_timestep(self):
    st = _make_batched_state(batch_size=4)
    # Place non-SDC box at (-1, -1) so leaking prefilled future non-SDC boxes triggers overlap=1.
    lx = np.asarray(st.log_trajectory.x).copy()
    ly = np.asarray(st.log_trajectory.y).copy()
    ll = np.asarray(st.log_trajectory.length).copy()
    lw = np.asarray(st.log_trajectory.width).copy()
    lv = np.asarray(st.log_trajectory.valid).copy()
    is_sdc = np.asarray(st.object_metadata.is_sdc)
    sdc0 = int(np.argmax(is_sdc[0]))
    oth0 = (sdc0 + 1) % lx.shape[1]
    lx[0, oth0, :] = -1.0
    ly[0, oth0, :] = -1.0
    ll[0, oth0, :] = 4.0
    lw[0, oth0, :] = 2.0
    lv[0, oth0, :] = True
    st_obs = st.replace(
        log_trajectory=st.log_trajectory.replace(
            x=jnp.asarray(lx),
            y=jnp.asarray(ly),
            length=jnp.asarray(ll),
            width=jnp.asarray(lw),
            valid=jnp.asarray(lv),
        )
    )
    cfg = config.EnvironmentConfig(
        max_num_objects=st.log_trajectory.num_objects,
        init_steps=11,
        metrics=config.MetricsConfig(
            metrics_to_run=('offroad', 'overlap', 'log_divergence')
        ),
    )
    e = env.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg
    )
    sess = env.ClosedLoopSession(e, st_obs)
    for _ in range(5):
      sess.step(np.zeros((4, 2), dtype=np.float32))
    # Requesting 10 steps when only 5 were stepped must NOT leak prefilled future non-SDC boxes.
    m_jax = sess.evaluate_metrics(start_step=11, rollout_num_steps=10, as_torch=False)
    self.assertTrue(np.all(np.asarray(m_jax['overlap'].value)[5:, 0] == 0.0))
    try:
      import torch  # type: ignore[import-not-found]
    except ImportError:
      torch = None
    if torch is not None and torch.cuda.is_available():
      m_torch = sess.evaluate_metrics(
          start_step=11, rollout_num_steps=10, as_torch=True
      )
      for k in ('offroad', 'overlap', 'log_divergence'):
        _assert_bit_equal(
            m_torch[k][0].cpu().numpy(), m_jax[k].value, f'mid_ep_torch.{k}'
        )
      # NumPy and JAX ref_xy accepted cleanly by roadgraph_topk(as_torch=True).
      rg_np = sess.roadgraph_topk(
          topk=64, ref_xy=np.zeros((4, 2), dtype=np.float32), as_torch=True
      )
      self.assertEqual(tuple(rg_np['x'].shape), (4, 64))
      rg_j = sess.roadgraph_topk(
          topk=64, ref_xy=jnp.zeros((4, 2), dtype=jnp.float32), as_torch=True
      )
      self.assertEqual(tuple(rg_j['x'].shape), (4, 64))
      with self.assertRaises(ValueError):
        sess.roadgraph_topk(
            topk=64, ref_xy=np.zeros((2, 2), dtype=np.float32), as_torch=True
        )
    sess.close()

    # Malformed non-scalar broadcastable timestep (2, 1) on batch (2, 4) must raise ValueError
    # identically to pure-JAX instead of silently reading OOB GPU memory.
    st24 = jax.tree.map(lambda a: a.reshape(2, 2, *a.shape[1:]), st)
    s24 = jax.jit(e.reset)(st24)
    s_bad_ts = s24.replace(timestep=jnp.array([[10], [11]], dtype=jnp.int32))
    with self.assertRaises(ValueError):
      jax.jit(e.metrics)(s_bad_ts)
    with self.assertRaises(ValueError):
      jax.jit(metrics.OverlapMetric().compute_sdc)(s_bad_ts)

  def test_rg_topk_extreme_ties_and_nonfinite_ref(self):
    P, K = 6000, 2048
    rng = np.random.default_rng(777)
    B = 5
    x = rng.uniform(-50, 50, (B, P)).astype(np.float32)
    y = rng.uniform(-50, 50, (B, P)).astype(np.float32)
    v = np.ones((B, P), dtype=np.bool_)
    x[0, :3000] = 0.0
    y[0, :3000] = 0.0
    x[1, :] = 10.0
    y[1, :] = 0.0
    x[1, :500] = rng.uniform(0.0, 2.0, 500)
    neg_nan = np.uint32(0xFFC00000).view(np.float32)
    pos_nan = np.uint32(0x7FC00000).view(np.float32)
    x[2, :100] = neg_nan
    x[2, 100:200] = pos_nan
    v[2, 200:4000] = False
    v[3, ::2] = False
    ref = np.zeros((B, 2), dtype=np.float32)
    ref[3, 0] = np.nan
    ref[4, :] = 1e30
    rg = datatypes.RoadgraphPoints(
        x=jnp.asarray(x),
        y=jnp.asarray(y),
        z=jnp.zeros((B, P), jnp.float32),
        dir_x=jnp.zeros((B, P), jnp.float32),
        dir_y=jnp.zeros((B, P), jnp.float32),
        dir_z=jnp.zeros((B, P), jnp.float32),
        types=jnp.arange(P, dtype=jnp.int32)[None, :].repeat(B, axis=0),
        ids=jnp.arange(P, dtype=jnp.int32)[None, :].repeat(B, axis=0),
        valid=jnp.asarray(v),
    )
    ref_j = jnp.asarray(ref)
    r_fast = jax.jit(lambda r, q: wm_rg.filter_topk_roadgraph_points(r, q, K))(rg, ref_j)
    with _disable_cuda_kernels():
      r_ref = jax.jit(lambda r, q: wm_rg.filter_topk_roadgraph_points(r, q, K))(rg, ref_j)
    _assert_bit_equal(r_fast.ids, r_ref.ids, 'rg_topk_extreme_ids')
    _assert_bit_equal(r_fast.valid, r_ref.valid, 'rg_topk_extreme_valid')


if __name__ == '__main__':
  unittest.main()

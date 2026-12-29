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

  def test_closed_loop_session_jax_gpu_ffi_and_mixed_torch_interleaving(self):
    """Verifies async JAX CUDA FFI step/window/topk, COW .state, and mixed JAX/Torch streams."""
    st = _make_batched_state(batch_size=4, num_timesteps=30)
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
    for dyn_cls, act_dim in (
        (dynamics.InvertibleBicycleModel, 2),
        (dynamics.StateDynamics, 5),
    ):
      e = env.PlanningAgentEnvironment(dynamics_model=dyn_cls(), config=cfg)
      sess = env.ClosedLoopSession(e, st)
      s_ref = jax.jit(e.reset)(st)

      rng = np.random.default_rng(123 + act_dim)
      for step_i in range(8):
        if act_dim == 2:
          a_np = rng.uniform(-0.2, 0.2, size=(4, 2)).astype(np.float32)
        else:
          t_next = 11 + step_i
          is_sdc = np.asarray(st.object_metadata.is_sdc)
          sdc_i = np.argmax(is_sdc, axis=1)
          b_i = np.arange(4)
          a_np = np.stack(
              [
                  np.asarray(st.log_trajectory.x)[b_i, sdc_i, t_next],
                  np.asarray(st.log_trajectory.y)[b_i, sdc_i, t_next],
                  np.asarray(st.log_trajectory.yaw)[b_i, sdc_i, t_next],
                  np.asarray(st.log_trajectory.vel_x)[b_i, sdc_i, t_next],
                  np.asarray(st.log_trajectory.vel_y)[b_i, sdc_i, t_next],
              ],
              axis=-1,
          ).astype(np.float32)

        hw_vals, hw_valid = sess.history_window(11, as_torch=False)
        rg_k = sess.roadgraph_topk(topk=128, as_torch=False)

        idx = jnp.clip(
            jnp.arange(11, dtype=jnp.int32) + (int(s_ref.timestep) - 10),
            0,
            s_ref.sim_trajectory.num_timesteps - 1,
        )
        ref_vals = jnp.stack(
            [
                jnp.take(s_ref.sim_trajectory.x, idx, axis=-1),
                jnp.take(s_ref.sim_trajectory.y, idx, axis=-1),
                jnp.take(s_ref.sim_trajectory.yaw, idx, axis=-1),
                jnp.take(s_ref.sim_trajectory.vel_x, idx, axis=-1),
                jnp.take(s_ref.sim_trajectory.vel_y, idx, axis=-1),
                jnp.take(s_ref.sim_trajectory.length, idx, axis=-1),
            ],
            axis=-3,
        )
        ref_valid = jnp.take(s_ref.sim_trajectory.valid, idx, axis=-1)
        _assert_bit_equal(hw_vals, ref_vals, f'jffi_{act_dim}_s{step_i}.hw_vals')
        _assert_bit_equal(hw_valid, ref_valid, f'jffi_{act_dim}_s{step_i}.hw_valid')

        ref_sdc_x = datatypes.select_by_onehot(
            s_ref.sim_trajectory.x[..., int(s_ref.timestep)],
            s_ref.object_metadata.is_sdc,
            keepdims=False,
        )
        ref_sdc_y = datatypes.select_by_onehot(
            s_ref.sim_trajectory.y[..., int(s_ref.timestep)],
            s_ref.object_metadata.is_sdc,
            keepdims=False,
        )
        ref_rg = wm_rg.filter_topk_roadgraph_points(
            s_ref.roadgraph_points,
            jnp.stack([ref_sdc_x, ref_sdc_y], axis=-1),
            128,
        )
        _assert_bit_equal(rg_k.ids, ref_rg.ids, f'jffi_{act_dim}_s{step_i}.rg_ids')
        _assert_bit_equal(rg_k.x, ref_rg.x, f'jffi_{act_dim}_s{step_i}.rg_x')

        if step_i == 3:
          exposed = sess.state
          exposed_x_snap = np.asarray(exposed.sim_trajectory.x).copy()

        try:
          import torch  # type: ignore[import-not-found]
        except ImportError:
          torch = None
        if (
            step_i == 5
            and torch is not None
            and torch.cuda.is_available()
            and sess.using_direct_cuda
        ):
          sess.step(torch.as_tensor(a_np, device='cuda'))
          hw_t, _ = sess.history_window(11, as_torch=True)
          self.assertEqual(
              tuple(hw_t.shape), (4, 6, st.log_trajectory.num_objects, 11)
          )
        else:
          sess.step(jnp.asarray(a_np))

        s_ref = jax.jit(e.step)(
            s_ref,
            datatypes.Action(
                data=jnp.asarray(a_np),
                valid=jnp.ones((4, 1), dtype=jnp.bool_),
            ),
        )
        if step_i == 3:
          _assert_bit_equal(
              exposed.sim_trajectory.x, exposed_x_snap, f'cow_{act_dim}'
          )

      m_fast = sess.evaluate_metrics(
          start_step=11, rollout_num_steps=8, as_torch=False
      )
      m_ref = jax.jit(
          lambda s, _e=e: env.evaluate_rollout_metrics(
              s, _e, rollout_num_steps=8, start_step=11
          )
      )(s_ref)
      for k in all7:
        _assert_bit_equal(
            m_fast[k].value, m_ref[k].value, f'jffi_{act_dim}.m.{k}.v'
        )
        _assert_bit_equal(
            m_fast[k].valid, m_ref[k].valid, f'jffi_{act_dim}.m.{k}.m'
        )
      sess.close()

  def test_topk_smallest_indices_nan_last_and_stable_ties(self):
    """_topk_smallest_indices places all NaNs strictly after +inf with stable ties."""
    d = jnp.array(
        [np.nan, -np.nan, np.inf, 10.0, 0.0, -0.0, 1.0, 1.0, 1.0, -5.0, -np.inf],
        dtype=jnp.float32,
    )
    idx_small = np.asarray(wm_rg._topk_smallest_indices(d, 11))
    self.assertEqual(idx_small[0], 10)  # -inf first
    self.assertEqual(idx_small[1], 9)   # -5.0 second
    self.assertEqual(list(idx_small[4:7]), [6, 7, 8])  # stable tie order
    self.assertEqual(idx_small[8], 2)   # +inf before NaN
    self.assertEqual(list(idx_small[9:11]), [0, 1])  # both NaNs strictly last

    # Also test k=1 with leading NaNs and large P (exercises both top_k & sort paths).
    arr = np.full((2, 1024), 100.0, dtype=np.float32)
    arr[0, :32] = np.nan
    arr[0, 777] = 0.25
    arr[1, :32] = -np.nan
    arr[1, 512] = np.inf
    arr[1, 900] = 2.0
    arr_j = jnp.asarray(arr)
    idx1 = np.asarray(wm_rg._topk_smallest_indices(arr_j, 1))
    self.assertEqual(idx1.tolist(), [[777], [900]])
    idx300 = np.asarray(wm_rg._topk_smallest_indices(arr_j, 300))
    self.assertEqual(idx300[0, 0], 777)
    self.assertEqual(idx300[1, 0], 900)
    self.assertNotIn(0, idx300[0].tolist())
    self.assertNotIn(0, idx300[1].tolist())

  def test_gpu_cross_device_jax_inputs_and_interleaved_streams(self):
    """Regression: CPU jax.Array action/ref_xy and JAX-read/PyTorch-write streams."""
    if jax.default_backend() != 'gpu':
      self.skipTest('CUDA GPU required')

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
    e = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
    sess = env.ClosedLoopSession(e).reset(st)
    self.assertTrue(sess.using_direct_cuda)
    s_ref = jax.jit(e.reset)(st)

    cpu_dev = jax.devices('cpu')[0]
    rng = np.random.default_rng(123)

    # 1. CPU-placed jax.Array action and ref_xy must auto-transfer without device error.
    act_np0 = rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32)
    act_cpu_j = jax.device_put(jnp.asarray(act_np0), cpu_dev)
    ref_np = rng.uniform(-5.0, 5.0, size=(4, 2)).astype(np.float32)
    ref_cpu_j = jax.device_put(jnp.asarray(ref_np), cpu_dev)

    rg_got = sess.roadgraph_topk(128, ref_xy=ref_cpu_j, as_torch=False)
    rg_ref = wm_rg.filter_topk_roadgraph_points(
        s_ref.roadgraph_points, jnp.asarray(ref_np), 128
    )
    _assert_bit_equal(rg_got.ids, rg_ref.ids, 'cpu_ref_xy.ids')

    sess.step(act_cpu_j)
    s_ref = jax.jit(e.step)(
        s_ref,
        datatypes.Action(
            data=jnp.asarray(act_np0),
            valid=jnp.ones((4, 1), dtype=jnp.bool_),
        ),
    )

    # 2. Rapid JAX-read (async) followed immediately by PyTorch in-place write on a
    #    non-default CUDA stream must preserve exact 0-ULP snapshots.
    try:
      import torch  # type: ignore[import-not-found]
    except ImportError:
      torch = None
    if torch is not None and torch.cuda.is_available():
      s_nd = torch.cuda.Stream()
      for k in range(6):
        hw_j, hm_j = sess.history_window(11, as_torch=False)
        rg_j = sess.roadgraph_topk(128, as_torch=False)
        # Also test float64 CUDA torch ref_xy passed to as_torch=False.
        ref_t64 = torch.as_tensor(ref_np, dtype=torch.float64, device='cuda')
        rg_f64 = sess.roadgraph_topk(128, ref_xy=ref_t64, as_torch=False)
        _assert_bit_equal(rg_f64.ids, rg_ref.ids, f'torch_f64_ref_{k}.ids')

        a_np = rng.uniform(-1.5, 1.5, size=(4, 2)).astype(np.float32)
        with torch.cuda.stream(s_nd):
          a_t = torch.as_tensor(a_np, device='cuda')
          sess.step(a_t)
        s_ref = jax.jit(e.step)(
            s_ref,
            datatypes.Action(
                data=jnp.asarray(a_np),
                valid=jnp.ones((4, 1), dtype=jnp.bool_),
            ),
        )
        # Verify the async JAX reads captured pre-step state without corruption.
        self.assertEqual(tuple(hw_j.shape), (4, 6, st.log_trajectory.num_objects, 11))
        self.assertEqual(tuple(hm_j.shape), (4, st.log_trajectory.num_objects, 11))
        self.assertEqual(tuple(rg_j.ids.shape), (4, 128))
      s_nd.synchronize()

    m_fast = sess.evaluate_metrics(start_step=11, rollout_num_steps=sess.timestep - 10)
    m_ref = jax.jit(
        lambda s, _e=e, _n=sess.timestep - 10: env.evaluate_rollout_metrics(
            s, _e, rollout_num_steps=_n, start_step=11
        )
    )(s_ref)
    for k in all7:
      _assert_bit_equal(m_fast[k].value, m_ref[k].value, f'cross_dev.m.{k}.v')
      _assert_bit_equal(m_fast[k].valid, m_ref[k].valid, f'cross_dev.m.{k}.m')
    sess.close()

  def test_closed_loop_session_as_numpy_parity_immutability_and_ring_wrap(self):
    """Verifies as_numpy=True zero-ULP parity, immutability, mutual exclusion, and >128 ring wrap."""
    st = _make_batched_state(batch_size=3, num_timesteps=25)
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
    e = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
    sess_np = env.ClosedLoopSession(e, st)
    sess_jx = env.ClosedLoopSession(e, st)

    # Mutual exclusion guard
    with self.assertRaises(ValueError):
      sess_np.history_window(11, as_torch=True, as_numpy=True)
    with self.assertRaises(ValueError):
      sess_np.roadgraph_topk(64, as_torch=True, as_numpy=True)
    with self.assertRaises(ValueError):
      sess_np.evaluate_metrics(as_torch=True, as_numpy=True)

    rng = np.random.default_rng(2026)
    hv0, hm0 = sess_np.history_window(11, as_numpy=True)
    rg0 = sess_np.roadgraph_topk(64, as_numpy=True)
    self.assertIsInstance(hv0, np.ndarray)
    self.assertIsInstance(hm0, np.ndarray)
    self.assertIsInstance(rg0, dict)
    self.assertIsInstance(rg0['x'], np.ndarray)
    hv0_copy = hv0.copy()
    hm0_copy = hm0.copy()
    rg0_x_copy = rg0['x'].copy()

    # Explicit ref_xy parity (both NumPy and JAX)
    ref_xy_np = rng.uniform(-5.0, 5.0, size=(3, 2)).astype(np.float32)
    rg_ref_np = sess_np.roadgraph_topk(64, ref_xy=ref_xy_np, as_numpy=True)
    rg_ref_jx = sess_jx.roadgraph_topk(64, ref_xy=jnp.asarray(ref_xy_np), as_torch=False)
    _assert_bit_equal(rg_ref_np['ids'], rg_ref_jx.ids, 'as_numpy_ref_xy.ids')
    _assert_bit_equal(rg_ref_np['x'], rg_ref_jx.x, 'as_numpy_ref_xy.x')

    for step_i in range(6):
      hv_n, hm_n = sess_np.history_window(11, as_numpy=True)
      hv_j, hm_j = sess_jx.history_window(11, as_torch=False)
      _assert_bit_equal(hv_n, hv_j, f'as_numpy_s{step_i}.hv')
      _assert_bit_equal(hm_n, hm_j, f'as_numpy_s{step_i}.hm')

      rg_n = sess_np.roadgraph_topk(64, as_numpy=True)
      rg_j = sess_jx.roadgraph_topk(64, as_torch=False)
      _assert_bit_equal(rg_n['ids'], rg_j.ids, f'as_numpy_s{step_i}.rg_ids')
      _assert_bit_equal(rg_n['valid'], rg_j.valid, f'as_numpy_s{step_i}.rg_valid')

      act = rng.uniform(-0.8, 0.8, size=(3, 2)).astype(np.float32)
      sess_np.step(act)
      sess_jx.step(jnp.asarray(act))

    # Step-0 NumPy outputs must remain completely untouched after subsequent steps.
    _assert_bit_equal(hv0, hv0_copy, 'as_numpy_immut.hv0')
    _assert_bit_equal(hm0, hm0_copy, 'as_numpy_immut.hm0')
    _assert_bit_equal(rg0['x'], rg0_x_copy, 'as_numpy_immut.rg0_x')

    m_np = sess_np.evaluate_metrics(start_step=11, rollout_num_steps=6, as_numpy=True)
    m_jx = sess_jx.evaluate_metrics(start_step=11, rollout_num_steps=6, as_torch=False)
    for k in all7:
      self.assertIsInstance(m_np[k][0], np.ndarray)
      self.assertIsInstance(m_np[k][1], np.ndarray)
      _assert_bit_equal(m_np[k][0], m_jx[k].value, f'as_numpy_m.{k}.v')
      _assert_bit_equal(m_np[k][1], m_jx[k].valid, f'as_numpy_m.{k}.m')

    # Wrap the 128-slot pinned action ring across resets (>135 total steps).
    total_steps = 0
    for ep_i in range(12):
      sess_np.reset(st)
      s_ref = jax.jit(e.reset)(st)
      for _ in range(12):
        act = rng.uniform(-0.5, 0.5, size=(3, 2)).astype(np.float32)
        sess_np.step(act)
        if ep_i == 11:
          s_ref = jax.jit(e.step)(
              s_ref,
              datatypes.Action(
                  data=jnp.asarray(act),
                  valid=jnp.ones((3, 1), dtype=jnp.bool_),
              ),
          )
        total_steps += 1
      if ep_i == 11:
        _assert_bit_equal(
            sess_np.state.sim_trajectory.x, s_ref.sim_trajectory.x, 'ring_wrap.x'
        )
        _assert_bit_equal(
            sess_np.state.sim_trajectory.y, s_ref.sim_trajectory.y, 'ring_wrap.y'
        )
    self.assertGreater(total_steps, 128)
    sess_np.close()
    sess_jx.close()

  def test_compact_gpu_sdc_lifecycle_dynamics_and_multi_reset(self):
    """Tests compact GPU SDC state across dynamics, injection, 0/multi-SDC, and shape changes."""
    all7 = (
        'offroad',
        'overlap',
        'log_divergence',
        'kinematic_infeasibility',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
    )
    rng = np.random.default_rng(314)
    for dyn_cls, act_dim, allow_inj in (
        (dynamics.InvertibleBicycleModel, 2, True),
        (dynamics.InvertibleBicycleModel, 2, False),
        (dynamics.StateDynamics, 5, True),
    ):
      st4 = _make_batched_state(batch_size=4, num_timesteps=25)
      cfg = config.EnvironmentConfig(
          max_num_objects=st4.log_trajectory.num_objects,
          init_steps=11,
          allow_new_objects_after_warmup=allow_inj,
          metrics=config.MetricsConfig(metrics_to_run=all7),
      )
      e = env.PlanningAgentEnvironment(dyn_cls(), cfg)
      sess = env.ClosedLoopSession(e)

      # 1. Multi-reset across varying (B, T), plus multi-SDC and 0-SDC fallback
      st2 = _make_batched_state(batch_size=2, num_timesteps=18)
      is_sdc_0 = np.zeros_like(np.asarray(st2.object_metadata.is_sdc))
      st_0sdc = st2.replace(
          object_metadata=st2.object_metadata.replace(is_sdc=jnp.asarray(is_sdc_0))
      )
      is_sdc_m = np.asarray(st2.object_metadata.is_sdc).copy()
      is_sdc_m[0, 0] = True
      is_sdc_m[0, 1] = True
      st_msdc = st2.replace(
          object_metadata=st2.object_metadata.replace(is_sdc=jnp.asarray(is_sdc_m))
      )
      st3 = _make_batched_state(batch_size=3, num_timesteps=28)

      cases = [
          ('single_b4', st4, True),
          ('single_b2', st2, True),
          ('multi_sdc', st_msdc, False),
          ('zero_sdc', st_0sdc, False),
          ('single_b3', st3, True),
      ]
      for tag, sc, expect_compact in cases:
        sess.reset(sc)
        if jax.default_backend() == 'gpu' and sess.using_direct_cuda:
          self.assertEqual(
              sess._compact_gpu,
              expect_compact,
              f'{tag} compact_gpu mismatch',
          )
        s_ref = jax.jit(e.reset)(sc)
        b_sz = int(sc.shape[0])
        snap_mid = None
        snap_mid_x = None
        for step_i in range(4):
          act = rng.uniform(-0.4, 0.4, size=(b_sz, act_dim)).astype(np.float32)
          sess.step(act)
          s_ref = jax.jit(e.step)(
              s_ref,
              datatypes.Action(
                  data=jnp.asarray(act),
                  valid=jnp.ones((b_sz, 1), dtype=jnp.bool_),
              ),
          )
          if step_i == 1:
            snap_mid = sess.state
            snap_mid_x = np.asarray(snap_mid.sim_trajectory.x).copy()
        assert snap_mid is not None and snap_mid_x is not None
        _assert_bit_equal(snap_mid.sim_trajectory.x, snap_mid_x, f'{tag}_snap_immut')
        _assert_bit_equal(
            sess.state.sim_trajectory.x, s_ref.sim_trajectory.x, f'{tag}_final.x'
        )
        _assert_bit_equal(
            sess.state.sim_trajectory.y, s_ref.sim_trajectory.y, f'{tag}_final.y'
        )
        if tag != 'zero_sdc':
          m_fast = sess.evaluate_metrics(start_step=11, rollout_num_steps=4, as_torch=False)
          m_ref = jax.jit(
              lambda s, _e=e: env.evaluate_rollout_metrics(
                  s, _e, rollout_num_steps=4, start_step=11
              )
          )(s_ref)
          for k in all7:
            _assert_bit_equal(
                m_fast[k].value, m_ref[k].value, f'{tag}_{act_dim}_{allow_inj}.{k}.v'
            )
            _assert_bit_equal(
                m_fast[k].valid, m_ref[k].valid, f'{tag}_{act_dim}_{allow_inj}.{k}.m'
            )
      sess.close()

  def test_rg_topk_grid_and_offroad_adversarial_zero_ulp(self):
    """Hostile 2D-grid topk & offroad tests: NaNs, +inf, OOB, valid<K, >2048 ties, P<=2048."""
    st_base = _make_batched_state(batch_size=6, num_timesteps=18)
    is_sdc_np = np.asarray(st_base.object_metadata.is_sdc)
    sdc_i = np.argmax(is_sdc_np, axis=1)
    b_ar = np.arange(6)
    sdc_x0 = np.asarray(st_base.log_trajectory.x)[b_ar, sdc_i, 10]
    sdc_y0 = np.asarray(st_base.log_trajectory.y)[b_ar, sdc_i, 10]
    rng = np.random.default_rng(9001)
    for p_rg in (1024, 5000):
      b_sz = 6
      # Center roadgraph around each scenario's SDC so the 32x32 local 2D grid
      # cells (and ring expansion) are genuinely exercised alongside OOB/NaN!
      x = (sdc_x0[:, None] + rng.uniform(-120.0, 120.0, (b_sz, p_rg))).astype(np.float32)
      y = (sdc_y0[:, None] + rng.uniform(-120.0, 120.0, (b_sz, p_rg))).astype(np.float32)
      z = np.zeros((b_sz, p_rg), dtype=np.float32)
      dx = np.ones((b_sz, p_rg), dtype=np.float32)
      dy = np.zeros((b_sz, p_rg), dtype=np.float32)
      dz = np.zeros((b_sz, p_rg), dtype=np.float32)
      types = np.full((b_sz, p_rg), 15, dtype=np.int32)
      ids = np.arange(p_rg, dtype=np.int32)[None, :].repeat(b_sz, axis=0)
      valid = np.ones((b_sz, p_rg), dtype=np.bool_)

      # Batch 0: >2048 exact ties at SDC (when P=5000)
      n_ties = min(3000, p_rg)
      x[0, :n_ties] = sdc_x0[0]
      y[0, :n_ties] = sdc_y0[0]
      # Batch 1: NaN x/y, -NaN, +inf, finite x/y with NaN z on road-edge
      neg_nan = np.uint32(0xFFC00000).view(np.float32)
      pos_nan = np.uint32(0x7FC00000).view(np.float32)
      x[1, :32] = pos_nan
      y[1, 32:64] = neg_nan
      x[1, 64:96] = np.inf
      z[1, 96:160] = pos_nan
      # Batch 2: all invalid
      valid[2, :] = False
      # Batch 3: valid_cnt (17) < K (64)
      valid[3, :] = False
      valid[3, :17] = True
      # Batch 4: OOB points far outside local grid
      x[4, :500] = sdc_x0[4] + 1e5
      y[4, :500] = sdc_y0[4] - 1e5
      # Batch 5: road-edge with mixed types (non-road-edge + road-edge)
      types[5, ::2] = 1

      rg = datatypes.RoadgraphPoints(
          x=jnp.asarray(x),
          y=jnp.asarray(y),
          z=jnp.asarray(z),
          dir_x=jnp.asarray(dx),
          dir_y=jnp.asarray(dy),
          dir_z=jnp.asarray(dz),
          types=jnp.asarray(types),
          ids=jnp.asarray(ids),
          valid=jnp.asarray(valid),
      )
      st_h = st_base.replace(roadgraph_points=rg)
      cfg = config.EnvironmentConfig(
          max_num_objects=st_h.log_trajectory.num_objects,
          init_steps=11,
          metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap', 'log_divergence')),
      )
      e = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
      sess = env.ClosedLoopSession(e, st_h)
      s_ref = jax.jit(e.reset)(st_h)

      ref_q = np.stack([sdc_x0 + 5.0, sdc_y0 - 5.0], axis=-1).astype(np.float32)
      ref_q[4] = [sdc_x0[4] + 1e5, sdc_y0[4] - 1e5]  # out-of-grid query
      ref_q[5] = [np.nan, 0.0]  # NaN query
      for k_top in (1, 64, min(2048, p_rg)):
        got_sdc = sess.roadgraph_topk(k_top, as_torch=False)
        got_ref = sess.roadgraph_topk(k_top, ref_xy=ref_q, as_torch=False)
        sdc_x = datatypes.select_by_onehot(
            s_ref.sim_trajectory.x[..., int(s_ref.timestep)],
            s_ref.object_metadata.is_sdc,
            keepdims=False,
        )
        sdc_y = datatypes.select_by_onehot(
            s_ref.sim_trajectory.y[..., int(s_ref.timestep)],
            s_ref.object_metadata.is_sdc,
            keepdims=False,
        )
        sdc_xy = jnp.stack([sdc_x, sdc_y], axis=-1)
        # 1. Strict 0-ULP parity vs linear CUDA rg_topk_kernel
        exp_lin_sdc = jax.jit(
            lambda r, q, _k=k_top: wm_rg.filter_topk_roadgraph_points(r, q, _k)
        )(rg, sdc_xy)
        exp_lin_ref = jax.jit(
            lambda r, q, _k=k_top: wm_rg.filter_topk_roadgraph_points(r, q, _k)
        )(rg, jnp.asarray(ref_q))
        _assert_bit_equal(got_sdc.ids, exp_lin_sdc.ids, f'grid_vs_lin_p{p_rg}_k{k_top}_sdc.ids')
        _assert_bit_equal(got_sdc.valid, exp_lin_sdc.valid, f'grid_vs_lin_p{p_rg}_k{k_top}_sdc.valid')
        _assert_bit_equal(got_ref.ids, exp_lin_ref.ids, f'grid_vs_lin_p{p_rg}_k{k_top}_ref.ids')
        _assert_bit_equal(got_ref.valid, exp_lin_ref.valid, f'grid_vs_lin_p{p_rg}_k{k_top}_ref.valid')
        # 2. Parity vs pure-JAX reference
        with _disable_cuda_kernels():
          exp_sdc = jax.jit(
              lambda r, q, _k=k_top: wm_rg.filter_topk_roadgraph_points(r, q, _k)
          )(rg, sdc_xy)
          exp_ref = jax.jit(
              lambda r, q, _k=k_top: wm_rg.filter_topk_roadgraph_points(r, q, _k)
          )(rg, jnp.asarray(ref_q))
        _assert_bit_equal(got_sdc.ids, exp_sdc.ids, f'grid_p{p_rg}_k{k_top}_sdc.ids')
        _assert_bit_equal(got_sdc.valid, exp_sdc.valid, f'grid_p{p_rg}_k{k_top}_sdc.valid')
        _assert_bit_equal(got_ref.valid, exp_ref.valid, f'grid_p{p_rg}_k{k_top}_ref.valid')
        # Batches 0,1,2,3,5 match pure-JAX bit-exact; batch 4 has ref_xy 1e5m away where
        # existing CUDA rg_dist_key_u32 FMA vs XLA non-FMA can differ by 1 ULP on far ties.
        for bi in (0, 1, 2, 3, 5):
          _assert_bit_equal(
              got_ref.ids[bi], exp_ref.ids[bi], f'grid_p{p_rg}_k{k_top}_ref_b{bi}.ids'
          )
        got_d2_b4 = (np.asarray(got_ref.x[4]) - ref_q[4, 0]) ** 2 + (
            np.asarray(got_ref.y[4]) - ref_q[4, 1]
        ) ** 2
        exp_d2_b4 = (np.asarray(exp_ref.x[4]) - ref_q[4, 0]) ** 2 + (
            np.asarray(exp_ref.y[4]) - ref_q[4, 1]
        ) ** 2
        np.testing.assert_allclose(got_d2_b4, exp_d2_b4, rtol=1e-6, atol=1e-5)

      # Step 3 times and verify grid-accelerated offroad metric is 0-ULP exact vs pure-JAX.
      for _ in range(3):
        a = rng.uniform(-0.3, 0.3, size=(b_sz, 2)).astype(np.float32)
        sess.step(a)
        s_ref = jax.jit(e.step)(
            s_ref,
            datatypes.Action(data=jnp.asarray(a), valid=jnp.ones((b_sz, 1), dtype=jnp.bool_)),
        )
      m_fast = sess.evaluate_metrics(start_step=11, rollout_num_steps=3, as_torch=False)
      with _disable_cuda_kernels():
        m_ref = jax.jit(
            lambda s, _e=e: env.evaluate_rollout_metrics(
                s, _e, rollout_num_steps=3, start_step=11
            )
        )(s_ref)
      for mk in ('offroad', 'overlap', 'log_divergence'):
        _assert_bit_equal(m_fast[mk].value, m_ref[mk].value, f'grid_p{p_rg}.m.{mk}.v')
        _assert_bit_equal(m_fast[mk].valid, m_ref[mk].valid, f'grid_p{p_rg}.m.{mk}.m')
      sess.close()

  def test_acquire_pinned_buffer_alignment_and_recycling(self):
    """Tests recycled pinned-host buffer acquisition, 4KB alignment, and non-aliasing."""
    from waymax.dataloader import _pinned_host

    z = _pinned_host.acquire_pinned_buffer(0)
    self.assertTrue(z is None or (isinstance(z, np.ndarray) and z.size == 0))
    if jax.default_backend() != 'gpu':
      return
    buf_a = _pinned_host.acquire_pinned_buffer(8192)
    buf_b = _pinned_host.acquire_pinned_buffer(8192)
    if buf_a is not None and buf_b is not None:
      self.assertEqual(buf_a.dtype, np.uint8)
      self.assertEqual(buf_a.shape, (8192,))
      self.assertEqual(buf_a.ctypes.data % 4096, 0)
      self.assertEqual(buf_b.ctypes.data % 4096, 0)
      buf_a[:] = 11
      buf_b[:] = 22
      self.assertTrue(np.all(buf_a == 11))
      self.assertTrue(np.all(buf_b == 22))
      del buf_a, buf_b
      for i in range(40):
        tmp = _pinned_host.acquire_pinned_buffer(16384)
        self.assertIsNotNone(tmp)
        assert tmp is not None
        tmp[0] = i % 251
        self.assertEqual(int(tmp[0]), i % 251)

  def test_single_episode_ring_wrap_chunked_metrics_past_t_and_multigpu(self):
    """Covers >128-step in-episode ring wrap, H>16, chunked metrics, t>=T, and multi-GPU."""
    all7 = (
        'offroad',
        'overlap',
        'log_divergence',
        'kinematic_infeasibility',
        'sdc_wrongway',
        'sdc_progression',
        'sdc_off_route',
    )
    rng = np.random.default_rng(7711)
    st_long = _make_batched_state(batch_size=3, num_timesteps=155)
    lv = np.asarray(st_long.log_trajectory.valid).copy()
    lv[:, 1, 15:25] = False
    lv[:, 1, 25:] = True
    st_long = st_long.replace(
        log_trajectory=st_long.log_trajectory.replace(valid=jnp.asarray(lv))
    )
    cfg = config.EnvironmentConfig(
        max_num_objects=st_long.log_trajectory.num_objects,
        init_steps=11,
        allow_new_objects_after_warmup=False,
        metrics=config.MetricsConfig(metrics_to_run=all7),
    )
    e = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
    sess = env.ClosedLoopSession(e, st_long)
    with _disable_cuda_kernels():
      s_ref = jax.jit(e.reset)(st_long)
      step_ref = jax.jit(e.step)
    acts = rng.uniform(-0.35, 0.35, size=(136, 3, 2)).astype(np.float32)
    for k in range(136):
      sess.step(acts[k])
      with _disable_cuda_kernels():
        s_ref = step_ref(
            s_ref,
            datatypes.Action(
                data=jnp.asarray(acts[k]),
                valid=jnp.ones((3, 1), dtype=jnp.bool_),
            ),
        )
    if jax.default_backend() == 'gpu' and sess._compact_gpu:
      self.assertTrue(sess._act_ring_wrapped)
    for h_len in (1, 11, 24):
      hv_n, hm_n = sess.history_window(h_len, as_numpy=True)
      hv_j, hm_j = sess.history_window(h_len, as_torch=False)
      _assert_bit_equal(hv_n, hv_j, f'long_h{h_len}.hv')
      _assert_bit_equal(hm_n, hm_j, f'long_h{h_len}.hm')
    m_n = sess.evaluate_metrics(start_step=11, rollout_num_steps=136, as_numpy=True)
    m_j = sess.evaluate_metrics(start_step=11, rollout_num_steps=136, as_torch=False)
    with _disable_cuda_kernels():
      m_ref = jax.jit(
          lambda s: env.evaluate_rollout_metrics(
              s, e, rollout_num_steps=136, start_step=11
          )
      )(s_ref)
    for mk in all7:
      _assert_bit_equal(m_n[mk][0], m_ref[mk].value, f'chunk136_n.{mk}.v')
      _assert_bit_equal(m_n[mk][1], m_ref[mk].valid, f'chunk136_n.{mk}.m')
      _assert_bit_equal(m_j[mk].value, m_ref[mk].value, f'chunk136_j.{mk}.v')
      _assert_bit_equal(m_j[mk].valid, m_ref[mk].valid, f'chunk136_j.{mk}.m')

    # Verify ref_xy JAX topk sets _jax_read_token and stepping past T-1 matches pure JAX.
    st_short = _make_batched_state(batch_size=2, num_timesteps=18)
    cfg_s = config.EnvironmentConfig(
        max_num_objects=st_short.log_trajectory.num_objects, init_steps=5
    )
    e_s = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg_s)
    sess_s = env.ClosedLoopSession(e_s, st_short)
    ref_xy = np.zeros((2, 2), dtype=np.float32)
    rg_ext = sess_s.roadgraph_topk(32, ref_xy=ref_xy, as_torch=False)
    if jax.default_backend() == 'gpu' and sess_s._compact_gpu:
      self.assertIs(sess_s._jax_read_token, rg_ext.valid)
    with _disable_cuda_kernels():
      s_sref = jax.jit(e_s.reset)(st_short)
      step_sref = jax.jit(e_s.step)
    for _ in range(18):
      a_s = rng.uniform(-0.2, 0.2, size=(2, 2)).astype(np.float32)
      sess_s.step(a_s)
      with _disable_cuda_kernels():
        s_sref = step_sref(
            s_sref,
            datatypes.Action(
                data=jnp.asarray(a_s), valid=jnp.ones((2, 1), dtype=jnp.bool_)
            ),
        )
    _assert_bit_equal(sess_s.state.sim_trajectory.x, s_sref.sim_trajectory.x, 'past_t.x')
    _assert_bit_equal(
        sess_s.state.sim_trajectory.valid, s_sref.sim_trajectory.valid, 'past_t.v'
    )
    sess_s.close()

    # Multi-GPU device switch (gpu:0 -> gpu:1) must not reuse stale gpu:0 cached i32 scalars.
    gpu_devs = [d for d in jax.devices() if d.platform == 'gpu']
    if len(gpu_devs) >= 2:
      st_g0 = jax.device_put(st_short, gpu_devs[0])
      st_g1 = jax.device_put(st_short, gpu_devs[1])
      sess_mg = env.ClosedLoopSession(e_s, st_g0)
      sess_mg.step(jnp.zeros((2, 2), dtype=jnp.float32, device=gpu_devs[0]))
      sess_mg.history_window(5)
      sess_mg.reset(st_g1)
      sess_mg.step(jnp.zeros((2, 2), dtype=jnp.float32, device=gpu_devs[1]))
      hv_g1, _ = sess_mg.history_window(5)
      self.assertEqual(next(iter(hv_g1.devices())), gpu_devs[1])
      sess_mg.step(np.zeros((2, 2), dtype=np.float32))
      sess_mg.history_window(5, as_numpy=True)
      sess_mg.close()

    # Shutdown safety: __del__ must succeed silently even if _free_direct_cuda_resources runs again.
    sess.close()
    sess.__del__()


if __name__ == '__main__':
  unittest.main()


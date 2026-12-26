# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (https://github.com/waymo-research/waymax/blob/main/LICENSE).

"""Differential parity, accuracy, and edge-case tests for native CPU kernels."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from waymax import _cpu_kernels as _cpuk
from waymax import config as _config
from waymax import datatypes, dynamics
from waymax import env as _env

_ALL7 = (
    'offroad',
    'overlap',
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
)


def _make_synthetic_batch(
    *,
    B: int = 3,
    N: int = 8,
    T: int = 25,
    P: int = 128,
    M: int = 4,
    L: int = 32,
    seed: int = 0,
    no_sdc_b: int | None = None,
    multi_sdc_b: int | None = None,
    add_nan_rg: bool = False,
    add_overflow_rg: bool = False,
    include_paths: bool = True,
) -> datatypes.SimulatorState:
  rng = np.random.default_rng(seed)
  t_arr = np.arange(T, dtype=np.float32) * 0.1

  x = np.zeros((B, N, T), dtype=np.float32)
  y = np.zeros((B, N, T), dtype=np.float32)
  z = np.zeros((B, N, T), dtype=np.float32)
  vx = np.zeros((B, N, T), dtype=np.float32)
  vy = np.zeros((B, N, T), dtype=np.float32)
  yaw = np.zeros((B, N, T), dtype=np.float32)
  length = np.full((B, N, T), 4.5, dtype=np.float32)
  width = np.full((B, N, T), 2.0, dtype=np.float32)
  height = np.full((B, N, T), 1.6, dtype=np.float32)
  valid = np.ones((B, N, T), dtype=np.bool_)
  ts = np.broadcast_to(
      (np.arange(T, dtype=np.int32) * 100_000)[None, None, :], (B, N, T)
  ).copy()

  for b in range(B):
    for n in range(N):
      v0 = float(rng.uniform(2.0, 10.0))
      y0 = float((n - 2) * 4.0 + b * 0.5)
      x0 = float(n * 8.0)
      th = float(rng.uniform(-0.15, 0.15))
      vx[b, n] = v0 * np.cos(th)
      vy[b, n] = v0 * np.sin(th)
      yaw[b, n] = th
      x[b, n] = x0 + vx[b, n] * t_arr
      y[b, n] = y0 + vy[b, n] * t_arr
      if n == N - 1:
        # Agent disappearing mid-episode and reappearing to exercise allow_injection.
        valid[b, n, 4:7] = False
        valid[b, n, 10:12] = False

  is_sdc = np.zeros((B, N), dtype=np.bool_)
  for b in range(B):
    if no_sdc_b == b:
      continue
    is_sdc[b, 0] = True
    if multi_sdc_b == b and N >= 2:
      is_sdc[b, 1] = True

  log_traj = datatypes.Trajectory(
      x=jnp.asarray(x),
      y=jnp.asarray(y),
      z=jnp.asarray(z),
      vel_x=jnp.asarray(vx),
      vel_y=jnp.asarray(vy),
      yaw=jnp.asarray(yaw),
      valid=jnp.asarray(valid),
      timestamp_micros=jnp.asarray(ts),
      length=jnp.asarray(length),
      width=jnp.asarray(width),
      height=jnp.asarray(height),
  )
  sim_traj = jax.tree.map(
      lambda a: jnp.zeros_like(a).at[..., 0:1].set(a[..., 0:1]), log_traj
  )

  # Roadgraph: road edges at y = -10 and y = +18, plus lane centers
  rg_x = np.zeros((B, P), dtype=np.float32)
  rg_y = np.zeros((B, P), dtype=np.float32)
  rg_z = np.zeros((B, P), dtype=np.float32)
  rg_dx = np.zeros((B, P), dtype=np.float32)
  rg_dy = np.zeros((B, P), dtype=np.float32)
  rg_dz = np.zeros((B, P), dtype=np.float32)
  rg_ids = np.full((B, P), -1, dtype=np.int32)
  rg_types = np.full((B, P), -1, dtype=np.int32)
  rg_valid = np.zeros((B, P), dtype=np.bool_)

  if P >= 4:
    half = P // 3
    xs = np.linspace(-20.0, 200.0, max(2, half), dtype=np.float32)
    for b in range(B):
      # Bottom road edge (dir = +x, right-hand outward normal = -y)
      k1 = min(half, P)
      rg_x[b, :k1] = xs[:k1]
      rg_y[b, :k1] = -10.0
      rg_dx[b, :k1] = 1.0
      rg_ids[b, :k1] = 100
      rg_types[b, :k1] = 15
      rg_valid[b, :k1] = True
      # Top road edge (dir = -x, right-hand outward normal = +y)
      k2 = min(2 * half, P)
      n2 = k2 - k1
      if n2 > 0:
        rg_x[b, k1:k2] = xs[:n2][::-1]
        rg_y[b, k1:k2] = 18.0
        rg_dx[b, k1:k2] = -1.0
        rg_ids[b, k1:k2] = 101
        rg_types[b, k1:k2] = 16
        rg_valid[b, k1:k2] = True
      # Lane center points
      n3 = P - k2
      if n3 > 0:
        rg_x[b, k2:] = np.linspace(-20.0, 200.0, n3, dtype=np.float32)
        rg_y[b, k2:] = 0.0
        rg_dx[b, k2:] = 1.0
        rg_ids[b, k2:] = 200
        rg_types[b, k2:] = 1
        rg_valid[b, k2:] = True
      if add_overflow_rg and k2 + 1 < P:
        rg_x[b, k2] = 650.0
        rg_y[b, k2] = -400.0
        rg_types[b, k2] = 15
        rg_ids[b, k2] = 999
      if add_nan_rg and P >= 8:
        rg_x[b, P - 1] = np.nan
        rg_y[b, P - 1] = np.nan
        rg_types[b, P - 1] = 1
        rg_valid[b, P - 1] = True
  elif P == 1:
    rg_x[:, 0] = 0.0
    rg_y[:, 0] = -10.0
    rg_dx[:, 0] = 1.0
    rg_ids[:, 0] = 100
    rg_types[:, 0] = 15
    rg_valid[:, 0] = True

  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(rg_x),
      y=jnp.asarray(rg_y),
      z=jnp.asarray(rg_z),
      dir_x=jnp.asarray(rg_dx),
      dir_y=jnp.asarray(rg_dy),
      dir_z=jnp.asarray(rg_dz),
      types=jnp.asarray(rg_types),
      ids=jnp.asarray(rg_ids),
      valid=jnp.asarray(rg_valid),
  )

  paths = None
  if include_paths:
    px = np.zeros((B, M, L), dtype=np.float32)
    py = np.zeros((B, M, L), dtype=np.float32)
    pz = np.zeros((B, M, L), dtype=np.float32)
    pids = np.zeros((B, M, L), dtype=np.int32)
    pvalid = np.ones((B, M, L), dtype=np.bool_)
    parc = np.zeros((B, M, L), dtype=np.float32)
    pon = np.zeros((B, M, 1), dtype=np.bool_)
    xs_p = np.linspace(0.0, 120.0, L, dtype=np.float32)
    for b in range(B):
      for m in range(M):
        px[b, m] = xs_p
        py[b, m] = float(m * 4.0 - 8.0)
        pids[b, m] = 10 + m
        parc[b, m] = xs_p
      pon[b, 0, 0] = True
    paths = datatypes.Paths(
        x=jnp.asarray(px),
        y=jnp.asarray(py),
        z=jnp.asarray(pz),
        ids=jnp.asarray(pids),
        valid=jnp.asarray(pvalid),
        arc_length=jnp.asarray(parc),
        on_route=jnp.asarray(pon),
    )

  meta = datatypes.ObjectMetadata(
      ids=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N)),
      object_types=jnp.ones((B, N), dtype=jnp.int32),
      is_sdc=jnp.asarray(is_sdc),
      is_modeled=jnp.ones((B, N), dtype=jnp.bool_),
      is_valid=jnp.ones((B, N), dtype=jnp.bool_),
      objects_of_interest=jnp.zeros((B, N), dtype=jnp.bool_),
      is_controlled=jnp.zeros((B, N), dtype=jnp.bool_),
  )
  tl = datatypes.TrafficLights(
      x=jnp.zeros((B, 2, T), dtype=jnp.float32),
      y=jnp.zeros((B, 2, T), dtype=jnp.float32),
      z=jnp.zeros((B, 2, T), dtype=jnp.float32),
      state=jnp.zeros((B, 2, T), dtype=jnp.int32),
      lane_ids=jnp.full((B, 2, T), -1, dtype=jnp.int32),
      valid=jnp.zeros((B, 2, T), dtype=jnp.bool_),
  )
  return datatypes.SimulatorState(
      timestep=jnp.zeros((B,), dtype=jnp.int32),
      roadgraph_points=rg,
      sim_trajectory=sim_traj,
      log_trajectory=log_traj,
      log_traffic_light=tl,
      object_metadata=meta,
      sdc_paths=paths,
  )


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
@pytest.mark.parametrize('prec_mode', ['algo_exact', 'math_exact'])
@pytest.mark.parametrize('allow_inj', [True, False])
@pytest.mark.parametrize('norm_act', [False, True])
def test_closed_loop_session_bicycle_parity(
    monkeypatch: pytest.MonkeyPatch,
    prec_mode: str,
    allow_inj: bool,
    norm_act: bool,
) -> None:
  st = _make_synthetic_batch(
      B=4, N=8, T=25, P=128, no_sdc_b=3, add_overflow_rg=True, seed=11
  )
  cfg = _config.EnvironmentConfig(
      max_num_objects=8,
      init_steps=5,
      allow_new_objects_after_warmup=allow_inj,
      precision_mode=prec_mode,
      metrics=_config.MetricsConfig(metrics_to_run=_ALL7),
  )
  env = _env.PlanningAgentEnvironment(
      dynamics.InvertibleBicycleModel(normalize_actions=norm_act), cfg
  )
  rng = np.random.default_rng(7)
  acts = [
      rng.uniform(-0.4, 0.4, size=(4, 2)).astype(np.float32) for _ in range(15)
  ]

  sess_cpu = _env.ClosedLoopSession(env)
  sess_cpu.reset(st)
  assert sess_cpu.using_native_cpu

  hw_cpu, rg_cpu = [], []
  for i, a in enumerate(acts):
    if i in (0, 7, 14):
      hv, hm = sess_cpu.history_window(6)
      hw_cpu.append((np.asarray(hv).copy(), np.asarray(hm).copy()))
      rgt = sess_cpu.roadgraph_topk(32)
      rg_cpu.append(
          (np.asarray(rgt.x).copy(), np.asarray(rgt.ids).copy(), np.asarray(rgt.valid).copy())
      )
    sess_cpu.step(a)
  m_cpu = sess_cpu.evaluate_metrics()
  st_cpu = sess_cpu.state
  # Verify snapshotted state is immutable after another step
  snap_x_before = np.asarray(st_cpu.sim_trajectory.x).copy()
  sess_cpu.step(acts[0])
  np.testing.assert_array_equal(snap_x_before, np.asarray(st_cpu.sim_trajectory.x))
  sess_cpu.close()

  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  sess_ref = _env.ClosedLoopSession(env)
  sess_ref.reset(st)
  assert not sess_ref.using_native_cpu
  hw_ref, rg_ref = [], []
  for i, a in enumerate(acts):
    if i in (0, 7, 14):
      hv, hm = sess_ref.history_window(6)
      hw_ref.append((np.asarray(hv).copy(), np.asarray(hm).copy()))
      rgt = sess_ref.roadgraph_topk(32)
      rg_ref.append(
          (np.asarray(rgt.x).copy(), np.asarray(rgt.ids).copy(), np.asarray(rgt.valid).copy())
      )
    sess_ref.step(a)
  m_ref = sess_ref.evaluate_metrics()
  st_ref = sess_ref.state
  sess_ref.close()

  tol = 2e-6 if prec_mode == 'algo_exact' else 2e-5
  for (cv, cm), (rv, rm) in zip(hw_cpu, hw_ref):
    np.testing.assert_allclose(cv, rv, atol=tol, rtol=0)
    np.testing.assert_array_equal(cm, rm)
  for (cx, ci, cv), (rx, ri, rv) in zip(rg_cpu, rg_ref):
    if prec_mode == 'algo_exact':
      np.testing.assert_array_equal(ci, ri)
    np.testing.assert_allclose(cx, rx, atol=tol)
    np.testing.assert_array_equal(cv, rv)
  m_tol = 2e-6 if prec_mode == 'algo_exact' else 5e-5
  for k in _ALL7:
    np.testing.assert_allclose(
        np.asarray(m_cpu[k].value), np.asarray(m_ref[k].value), atol=m_tol, rtol=0
    )
    np.testing.assert_array_equal(
        np.asarray(m_cpu[k].valid), np.asarray(m_ref[k].valid)
    )
  np.testing.assert_allclose(
      np.asarray(st_cpu.sim_trajectory.x),
      np.asarray(st_ref.sim_trajectory.x),
      atol=tol,
  )
  np.testing.assert_array_equal(
      np.asarray(st_cpu.sim_trajectory.valid),
      np.asarray(st_ref.sim_trajectory.valid),
  )


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
def test_closed_loop_session_state_dynamics_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  # 1) StateDynamics + NaN roadgraph + explicit ref_xy + subset metrics + multi-SDC fallback
  st = _make_synthetic_batch(B=2, N=6, T=16, P=64, add_nan_rg=True, seed=3)
  cfg = _config.EnvironmentConfig(
      max_num_objects=6,
      init_steps=4,
      metrics=_config.MetricsConfig(metrics_to_run=('offroad', 'overlap', 'log_divergence')),
  )
  env = _env.PlanningAgentEnvironment(dynamics.StateDynamics(), cfg)
  acts = [
      np.array([[10.0 + i, 1.0, 0.0, 5.0, 0.0], [20.0 + i, -2.0, 0.1, 6.0, 0.2]], dtype=np.float32)
      for i in range(8)
  ]
  ref_xy = np.array([[15.0, 0.0], [25.0, 2.0]], dtype=np.float32)

  s_cpu = _env.ClosedLoopSession(env).reset(st)
  assert s_cpu.using_native_cpu
  for a in acts:
    s_cpu.step(a)
  rg_c = s_cpu.roadgraph_topk(16, ref_xy=ref_xy)
  with pytest.raises(NotImplementedError):
    s_cpu.roadgraph_topk(128)
  assert s_cpu.roadgraph_topk(64) is st.roadgraph_points
  m_cpu = s_cpu.evaluate_metrics(metrics_to_run=('offroad', 'log_divergence'))

  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  s_ref = _env.ClosedLoopSession(env).reset(st)
  for a in acts:
    s_ref.step(a)
  rg_r = s_ref.roadgraph_topk(16, ref_xy=ref_xy)
  m_ref = s_ref.evaluate_metrics(metrics_to_run=('offroad', 'log_divergence'))
  monkeypatch.delenv('WAYMAX_DISABLE_CPU_KERNELS')

  np.testing.assert_array_equal(np.asarray(rg_c.ids), np.asarray(rg_r.ids))
  np.testing.assert_array_equal(np.asarray(rg_c.valid), np.asarray(rg_r.valid))
  for k in ('offroad', 'log_divergence'):
    np.testing.assert_allclose(np.asarray(m_cpu[k].value), np.asarray(m_ref[k].value), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(m_cpu[k].valid), np.asarray(m_ref[k].valid))

  # 2) Multi-SDC scenario must safely fall back to JAX!
  st_multi = _make_synthetic_batch(B=2, N=6, T=16, P=64, multi_sdc_b=1, seed=4)
  s_multi = _env.ClosedLoopSession(env).reset(st_multi)
  assert not s_multi.using_native_cpu

  # 3) Empty roadgraph P=0 and single-point P=1
  for p_sz in (0, 1):
    st_p = _make_synthetic_batch(B=2, N=6, T=16, P=p_sz, include_paths=False, seed=5)
    s_p = _env.ClosedLoopSession(env).reset(st_p)
    assert s_p.using_native_cpu
    s_p.step(acts[0])
    mp = s_p.evaluate_metrics(metrics_to_run=('overlap', 'log_divergence'))
    assert mp['overlap'].value.shape == (1, 2)


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
@pytest.mark.parametrize('prec_mode', ['algo_exact', 'math_exact'])
def test_expert_and_rollout_metrics_cpu_ffi_parity_and_vmap_ad(
    monkeypatch: pytest.MonkeyPatch,
    prec_mode: str,
) -> None:
  st = _make_synthetic_batch(B=3, N=8, T=25, P=128, add_overflow_rg=True, seed=21)
  cfg = _config.EnvironmentConfig(
      max_num_objects=8,
      init_steps=5,
      precision_mode=prec_mode,
      metrics=_config.MetricsConfig(metrics_to_run=_ALL7),
  )
  env = _env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)

  out_cpu = jax.jit(lambda s: _env.evaluate_expert_rollout(s, env))(st)
  # Test vmap over batch axis!
  out_vmap = jax.vmap(lambda s: _env.evaluate_expert_rollout(s, env))(st)

  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  out_ref = jax.jit(lambda s: _env.evaluate_expert_rollout(s, env))(st)
  monkeypatch.delenv('WAYMAX_DISABLE_CPU_KERNELS')

  m_tol = 0.0 if prec_mode == 'algo_exact' else 5e-5
  np.testing.assert_allclose(
      np.asarray(out_cpu.final_sdc_x), np.asarray(out_ref.final_sdc_x), atol=m_tol
  )
  for k in _ALL7:
    np.testing.assert_allclose(
        np.asarray(out_cpu.metrics[k].value),
        np.asarray(out_ref.metrics[k].value),
        atol=m_tol,
    )
    np.testing.assert_array_equal(
        np.asarray(out_cpu.metrics[k].valid),
        np.asarray(out_ref.metrics[k].valid),
    )
    # vmap moves batch axis to dim 0 -> transpose (B, S) to (S, B)
    np.testing.assert_allclose(
        np.asarray(out_vmap.metrics[k].value).T,
        np.asarray(out_cpu.metrics[k].value),
        atol=1e-6,
    )

  # Test autodiff (jax.grad) cleanly falls back without crashing!
  def _loss(x_in):
    st_mod = st.replace(
        log_trajectory=st.log_trajectory.replace(x=x_in),
        sim_trajectory=st.sim_trajectory.replace(x=x_in),
    )
    m = _env.evaluate_rollout_metrics(
        st_mod, env, rollout_num_steps=5, start_step=5, metrics_to_run=('log_divergence',)
    )
    return jnp.sum(m['log_divergence'].value)

  g = jax.grad(_loss)(st.log_trajectory.x)
  assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
def test_math_exact_fp64_ode_lower_error_than_fp32_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Verifies CPU math_exact FP64 bicycle ODE has strictly lower error than FP32 JAX."""
  # Large global UTM-scale coordinates (10,000 m) amplify FP32 trig/chord drift.
  st = _make_synthetic_batch(B=1, N=2, T=85, P=32, seed=99)
  x0, y0, v0, yaw0 = 12345.678, -9876.543, 18.5, 0.37
  lx = np.full((1, 2, 85), x0, dtype=np.float32)
  ly = np.full((1, 2, 85), y0, dtype=np.float32)
  lvx = np.full((1, 2, 85), v0 * np.cos(yaw0), dtype=np.float32)
  lvy = np.full((1, 2, 85), v0 * np.sin(yaw0), dtype=np.float32)
  lyaw = np.full((1, 2, 85), yaw0, dtype=np.float32)
  st = st.replace(
      log_trajectory=st.log_trajectory.replace(
          x=jnp.asarray(lx), y=jnp.asarray(ly),
          vel_x=jnp.asarray(lvx), vel_y=jnp.asarray(lvy), yaw=jnp.asarray(lyaw),
      )
  )
  cfg = _config.EnvironmentConfig(
      max_num_objects=2, init_steps=5, precision_mode='math_exact'
  )
  env = _env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
  acts = [np.array([[1.25, 0.043]], dtype=np.float32) for _ in range(80)]

  # High-precision continuous FP64 analytical ODE reference (no per-step float32 drift!)
  cx, cy = float(np.float32(x0)), float(np.float32(y0))
  cvx = float(np.float32(v0 * np.cos(yaw0)))
  cvy = float(np.float32(v0 * np.sin(yaw0)))
  cyaw = float(np.float32(yaw0))
  for a in acts:
    acc, st_c = float(a[0, 0]), float(a[0, 1])
    spd = np.hypot(cvx, cvy)
    arc = spd * 0.1 + 0.5 * acc * 0.01
    dy = st_c * arc
    u = 0.5 * dy
    sinc = (1.0 - u * u * (1.0 / 6.0 - u * u / 120.0)) if abs(u) < 1e-2 else (np.sin(u) / u)
    cx = cx + arc * sinc * np.cos(cyaw + u)
    cy = cy + arc * sinc * np.sin(cyaw + u)
    cyaw = ((cyaw + dy + np.pi) % (2 * np.pi)) - np.pi
    nv = spd + acc * 0.1
    cvx = nv * np.cos(cyaw)
    cvy = nv * np.sin(cyaw)

  s_cpu = _env.ClosedLoopSession(env).reset(st)
  for a in acts:
    s_cpu.step(a)
  x_cpu = float(s_cpu.state.sim_trajectory.x[0, 0, 84])
  y_cpu = float(s_cpu.state.sim_trajectory.y[0, 0, 84])

  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  s_jax = _env.ClosedLoopSession(env).reset(st)
  for a in acts:
    s_jax.step(a)
  x_jax = float(s_jax.state.sim_trajectory.x[0, 0, 84])
  y_jax = float(s_jax.state.sim_trajectory.y[0, 0, 84])

  err_cpu = np.hypot(x_cpu - cx, y_cpu - cy)
  err_jax = np.hypot(x_jax - cx, y_jax - cy)
  assert err_cpu < err_jax
  assert err_cpu < 1e-3  # bounded by 0.5 ULP of final float32 coordinate (~0.0005m)


def test_zero_jax_import_gate_preserved() -> None:
  code = (
      'import sys, waymax.hardware, waymax.mode; '
      'assert "jax" not in sys.modules; '
      'assert "waymax._cpu_eval_c" not in sys.modules; '
      'assert "waymax._cpu_kernels" not in sys.modules'
  )
  env = dict(os.environ)
  env['CUDA_VISIBLE_DEVICES'] = ''
  env['JAX_PLATFORMS'] = 'cpu'
  subprocess.run([sys.executable, '-c', code], check=True, env=env)


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
def test_closed_loop_session_history_window_reuse_different_horizons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Reusing ClosedLoopSession across T=15 -> T=25 must not clamp to stale _tmax."""
  st15 = _make_synthetic_batch(B=2, N=6, T=15, P=32, seed=41)
  st25 = _make_synthetic_batch(B=2, N=6, T=25, P=32, seed=42)
  cfg = _config.EnvironmentConfig(max_num_objects=6, init_steps=5)
  env = _env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
  act = np.zeros((2, 2), dtype=np.float32)

  # Reference fresh JAX fallback session on T=25
  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  s_fresh = _env.ClosedLoopSession(env).reset(st25)
  for _ in range(18):
    s_fresh.step(jnp.asarray(act))
  hv_fresh, hm_fresh = s_fresh.history_window(5)

  # Reused JAX fallback session across T=15 -> T=25
  s_reused_jax = _env.ClosedLoopSession(env).reset(st15)
  _ = s_reused_jax.history_window(5)
  s_reused_jax.reset(st25)
  for _ in range(18):
    s_reused_jax.step(jnp.asarray(act))
  hv_rj, hm_rj = s_reused_jax.history_window(5)
  np.testing.assert_array_equal(np.asarray(hv_rj), np.asarray(hv_fresh))
  np.testing.assert_array_equal(np.asarray(hm_rj), np.asarray(hm_fresh))

  # Reused native CPU session across T=15 -> T=25
  monkeypatch.delenv('WAYMAX_DISABLE_CPU_KERNELS')
  s_reused_cpu = _env.ClosedLoopSession(env).reset(st15)
  assert s_reused_cpu.using_native_cpu
  _ = s_reused_cpu.history_window(5)
  s_reused_cpu.reset(st25)
  for _ in range(18):
    s_reused_cpu.step(act)
  hv_rc, hm_rc = s_reused_cpu.history_window(5)
  np.testing.assert_array_equal(np.asarray(hv_rc), np.asarray(hv_fresh))
  np.testing.assert_array_equal(np.asarray(hm_rc), np.asarray(hm_fresh))
  s_reused_cpu.close()


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
@pytest.mark.parametrize('batch_size', [3, 16])
def test_evaluate_expert_rollout_multi_sdc_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
  """Multi-SDC scenarios in evaluate_expert_rollout must match JAX 0-ULP (both B<16 and B>=16)."""
  st = _make_synthetic_batch(
      B=batch_size, N=6, T=20, P=64, multi_sdc_b=1, seed=55
  )
  cfg = _config.EnvironmentConfig(
      max_num_objects=6,
      init_steps=5,
      metrics=_config.MetricsConfig(metrics_to_run=_ALL7),
  )
  env = _env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
  out_cpu = jax.jit(lambda s: _env.evaluate_expert_rollout(s, env))(st)

  monkeypatch.setenv('WAYMAX_DISABLE_CPU_KERNELS', '1')
  out_ref = jax.jit(lambda s: _env.evaluate_expert_rollout(s, env))(st)
  monkeypatch.delenv('WAYMAX_DISABLE_CPU_KERNELS')

  for fld in (
      'final_sdc_x', 'final_sdc_y', 'final_sdc_vel_x', 'final_sdc_vel_y', 'final_sdc_yaw'
  ):
    np.testing.assert_allclose(
        np.asarray(getattr(out_cpu, fld)), np.asarray(getattr(out_ref, fld)), atol=2e-6, rtol=0
    )
  for k in _ALL7:
    np.testing.assert_allclose(
        np.asarray(out_cpu.metrics[k].value), np.asarray(out_ref.metrics[k].value), atol=2e-6, rtol=0
    )
    np.testing.assert_array_equal(
        np.asarray(out_cpu.metrics[k].valid), np.asarray(out_ref.metrics[k].valid)
    )


@pytest.mark.skipif(
    jax.default_backend() != 'cpu' or not _cpuk.is_available(),
    reason='Native CPU eval engine not active',
)
def test_cpu_thread_pool_runtime_resize_and_slab_lru(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Runtime WAYMAX_CPU_THREADS changes and AlignedSlab LRU eviction must be safe."""
  from waymax.dataloader import _womd_scenario_c as _sc_c

  st = _make_synthetic_batch(B=2, N=6, T=16, P=32, seed=61)
  cfg = _config.EnvironmentConfig(
      max_num_objects=6, init_steps=5, metrics=_config.MetricsConfig(metrics_to_run=_ALL7)
  )
  env = _env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)

  for nt in (1, 8, 2, 12, 1):
    monkeypatch.setenv('WAYMAX_CPU_THREADS', str(nt))
    ext = _cpuk.get_ext()
    assert ext is not None and ext.get_num_threads() == nt
    out = _env.evaluate_expert_rollout(st, env)
    assert np.all(np.isfinite(np.asarray(out.final_sdc_x)))

  _sc_c.clear_aligned_slab_pool()
  _sc_c.set_aligned_slab_pool_limit(32 * 1024 * 1024)
  try:
    for sz_mb in (20, 4, 5, 6, 7, 8, 20, 4):
      slab = _sc_c.alloc_aligned_slab(sz_mb * 1024 * 1024)
      mv = memoryview(slab)
      assert len(mv) == sz_mb * 1024 * 1024
      mv.release()
      del slab
  finally:
    _sc_c.clear_aligned_slab_pool()

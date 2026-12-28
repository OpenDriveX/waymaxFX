# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Reproducible external/custom model closed-loop benchmark & profiler for waymaxFX.

Benchmarks PyTorch, JAX, and NumPy external neural policies (plus pure simulator
overhead) using ``ClosedLoopSession`` and ``evaluate_policy_rollout`` on real
WOMD v1.3.1 Scenario TFRecords or bundled testdata, reporting per-phase timings
and exact numerical parity against the pure-JAX reference path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import waymax
from waymax import config, dataloader, datatypes, dynamics, env
from waymax.utils import test_utils

ALL7_METRICS = (
    'offroad',
    'overlap',
    'log_divergence',
    'kinematic_infeasibility',
    'sdc_wrongway',
    'sdc_progression',
    'sdc_off_route',
)


def _sync_torch(torch_mod: Any) -> None:
  if torch_mod is not None and torch_mod.cuda.is_available():
    torch_mod.cuda.synchronize()


def _make_numpy_mlp_weights(in_dim: int, hidden: int = 64, out_dim: int = 2, seed: int = 0):
  rng = np.random.default_rng(seed)
  w1 = (rng.standard_normal((in_dim, hidden)) * (1.0 / np.sqrt(in_dim))).astype(np.float32)
  b1 = np.zeros((hidden,), dtype=np.float32)
  w2 = (rng.standard_normal((hidden, out_dim)) * (0.2 / np.sqrt(hidden))).astype(np.float32)
  b2 = np.zeros((out_dim,), dtype=np.float32)
  return w1, b1, w2, b2


def _bench_pytorch_session(
    plan_env: env.PlanningAgentEnvironment,
    batches: list[datatypes.SimulatorState],
    *,
    rollout_steps: int,
    hist_len: int,
    rg_topk: int,
    use_rg: bool,
    neural: bool,
    mode: str,
) -> dict[str, Any]:
  import torch  # type: ignore[import-not-found]

  is_gpu = jax.default_backend() == 'gpu' and torch.cuda.is_available()
  device = torch.device('cuda:0' if is_gpu else 'cpu')
  in_dim = 6 * hist_len + (6 if use_rg else 0)
  w1_np, b1_np, w2_np, b2_np = _make_numpy_mlp_weights(in_dim, 64, 2, seed=42)
  w1 = torch.from_numpy(w1_np).to(device)
  b1 = torch.from_numpy(b1_np).to(device)
  w2 = torch.from_numpy(w2_np).to(device)
  b2 = torch.from_numpy(b2_np).to(device)

  @torch.no_grad()
  def _policy_torch(hist_vals: torch.Tensor, hist_valid: torch.Tensor, rg_dict: dict | None):
    # hist_vals: [B, 6, N, H]; pool over agents weighted by valid mask.
    if not neural:
      return torch.zeros((hist_vals.shape[0], 2), dtype=torch.float32, device=hist_vals.device)
    m = hist_valid.to(torch.float32).unsqueeze(1)
    denom = m.sum(dim=2).clamp_min(1.0)
    pooled = (hist_vals * m).sum(dim=2) / denom  # [B, 6, H]
    feat = pooled.reshape(hist_vals.shape[0], -1)
    if rg_dict is not None:
      rv = rg_dict['valid'].to(torch.float32)
      rdenom = rv.sum(dim=1, keepdim=True).clamp_min(1.0)
      rg_f = torch.stack(
          [
              (rg_dict['x'] * rv).sum(dim=1, keepdim=True) / rdenom,
              (rg_dict['y'] * rv).sum(dim=1, keepdim=True) / rdenom,
              (rg_dict['z'] * rv).sum(dim=1, keepdim=True) / rdenom,
              (rg_dict['dir_x'] * rv).sum(dim=1, keepdim=True) / rdenom,
              (rg_dict['dir_y'] * rv).sum(dim=1, keepdim=True) / rdenom,
              rv.mean(dim=1, keepdim=True),
          ],
          dim=-1,
      ).squeeze(1)
      feat = torch.cat([feat, rg_f], dim=-1)
    h = torch.tanh(feat @ w1 + b1)
    return torch.tanh(h @ w2 + b2) * torch.tensor([2.0, 0.15], device=hist_vals.device)

  with waymax.precision_mode(mode):
    sess = env.ClosedLoopSession(plan_env)
    # Warmup on batch 0
    sess.reset(batches[0])
    for _ in range(min(3, rollout_steps)):
      hv, hm = sess.history_window(hist_len, as_torch=True)
      rg = sess.roadgraph_topk(rg_topk, as_torch=True) if use_rg else None
      act = _policy_torch(hv, hm, rg)
      sess.step(act)
    m_warm = sess.evaluate_metrics(as_torch=True)
    _sync_torch(torch)
    del m_warm

    t_reset = t_hw = t_rg = t_pol = t_step = t_met = 0.0
    total_sc = 0
    t_total0 = time.perf_counter()
    for st in batches:
      total_sc += int(st.shape[0])
      t0 = time.perf_counter()
      sess.reset(st)
      _sync_torch(torch)
      t_reset += time.perf_counter() - t0

      for _ in range(rollout_steps):
        t0 = time.perf_counter()
        hv, hm = sess.history_window(hist_len, as_torch=True)
        _sync_torch(torch)
        t_hw += time.perf_counter() - t0

        rg = None
        if use_rg:
          t0 = time.perf_counter()
          rg = sess.roadgraph_topk(rg_topk, as_torch=True)
          _sync_torch(torch)
          t_rg += time.perf_counter() - t0

        t0 = time.perf_counter()
        act = _policy_torch(hv, hm, rg)
        _sync_torch(torch)
        t_pol += time.perf_counter() - t0

        t0 = time.perf_counter()
        sess.step(act)
        _sync_torch(torch)
        t_step += time.perf_counter() - t0

      t0 = time.perf_counter()
      m_out = sess.evaluate_metrics(as_torch=True)
      _sync_torch(torch)
      t_met += time.perf_counter() - t0
      del m_out

    # Also measure pipelined (un-synced per-step) true end-to-end wall time!
    t_pipe0 = time.perf_counter()
    for st in batches:
      sess.reset(st)
      for _ in range(rollout_steps):
        hv, hm = sess.history_window(hist_len, as_torch=True)
        rg = sess.roadgraph_topk(rg_topk, as_torch=True) if use_rg else None
        act = _policy_torch(hv, hm, rg)
        sess.step(act)
      sess.evaluate_metrics(as_torch=True)
    _sync_torch(torch)
    t_pipe = time.perf_counter() - t_pipe0
    sess.close()

    return {
        'framework': 'torch',
        'neural': neural,
        'use_rg': use_rg,
        'using_direct_cuda': bool(is_gpu),
        'scenarios': total_sc,
        'rollout_steps': rollout_steps,
        'pipelined_total_ms': t_pipe * 1000.0,
        'scenarios_per_s': total_sc / t_pipe,
        'env_steps_per_s': (total_sc * rollout_steps) / t_pipe,
        'breakdown_ms': {
            'reset': t_reset * 1000.0,
            'history_window': t_hw * 1000.0,
            'roadgraph_topk': t_rg * 1000.0,
            'policy': t_pol * 1000.0,
            'step': t_step * 1000.0,
            'evaluate_metrics': t_met * 1000.0,
            'synced_sum': (time.perf_counter() - t_total0) * 1000.0,
        },
    }


def _bench_jax_session(
    plan_env: env.PlanningAgentEnvironment,
    batches: list[datatypes.SimulatorState],
    *,
    rollout_steps: int,
    hist_len: int,
    rg_topk: int,
    use_rg: bool,
    mode: str,
) -> dict[str, Any]:
  in_dim = 6 * hist_len + (6 if use_rg else 0)
  w1_np, b1_np, w2_np, b2_np = _make_numpy_mlp_weights(in_dim, 64, 2, seed=42)
  w1, b1, w2, b2 = jnp.asarray(w1_np), jnp.asarray(b1_np), jnp.asarray(w2_np), jnp.asarray(b2_np)
  scale = jnp.asarray([2.0, 0.15], dtype=jnp.float32)

  @jax.jit
  def _pol_no_rg(hv, hm):
    m = hm.astype(jnp.float32)[:, None, :, :]
    pooled = jnp.sum(hv * m, axis=2) / jnp.maximum(jnp.sum(m, axis=2), 1.0)
    feat = pooled.reshape((hv.shape[0], -1))
    return jnp.tanh(jnp.tanh(feat @ w1 + b1) @ w2 + b2) * scale

  @jax.jit
  def _pol_rg(hv, hm, rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_v):
    m = hm.astype(jnp.float32)[:, None, :, :]
    pooled = jnp.sum(hv * m, axis=2) / jnp.maximum(jnp.sum(m, axis=2), 1.0)
    feat = pooled.reshape((hv.shape[0], -1))
    rv = rg_v.astype(jnp.float32)
    rd = jnp.maximum(jnp.sum(rv, axis=1, keepdims=True), 1.0)
    rg_f = jnp.concatenate(
        [
            jnp.sum(rg_x * rv, axis=1, keepdims=True) / rd,
            jnp.sum(rg_y * rv, axis=1, keepdims=True) / rd,
            jnp.sum(rg_z * rv, axis=1, keepdims=True) / rd,
            jnp.sum(rg_dx * rv, axis=1, keepdims=True) / rd,
            jnp.sum(rg_dy * rv, axis=1, keepdims=True) / rd,
            jnp.mean(rv, axis=1, keepdims=True),
        ],
        axis=-1,
    )
    feat = jnp.concatenate([feat, rg_f], axis=-1)
    return jnp.tanh(jnp.tanh(feat @ w1 + b1) @ w2 + b2) * scale

  with waymax.precision_mode(mode):
    sess = env.ClosedLoopSession(plan_env)
    sess.reset(batches[0])
    for _ in range(min(3, rollout_steps)):
      hv, hm = sess.history_window(hist_len, as_torch=False)
      if use_rg:
        rg = sess.roadgraph_topk(rg_topk, as_torch=False)
        act = _pol_rg(hv, hm, rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.valid)
      else:
        act = _pol_no_rg(hv, hm)
      sess.step(act)
    jax.block_until_ready(sess.evaluate_metrics(as_torch=False))

    t_pipe0 = time.perf_counter()
    total_sc = 0
    for st in batches:
      total_sc += int(st.shape[0])
      sess.reset(st)
      for _ in range(rollout_steps):
        hv, hm = sess.history_window(hist_len, as_torch=False)
        if use_rg:
          rg = sess.roadgraph_topk(rg_topk, as_torch=False)
          act = _pol_rg(hv, hm, rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.valid)
        else:
          act = _pol_no_rg(hv, hm)
        sess.step(act)
      m_out = sess.evaluate_metrics(as_torch=False)
    jax.block_until_ready(m_out)
    t_pipe = time.perf_counter() - t_pipe0
    sess.close()
    return {
        'framework': 'jax_session',
        'use_rg': use_rg,
        'scenarios': total_sc,
        'rollout_steps': rollout_steps,
        'pipelined_total_ms': t_pipe * 1000.0,
        'scenarios_per_s': total_sc / t_pipe,
        'env_steps_per_s': (total_sc * rollout_steps) / t_pipe,
    }


def _bench_numpy_session(
    plan_env: env.PlanningAgentEnvironment,
    batches: list[datatypes.SimulatorState],
    *,
    rollout_steps: int,
    hist_len: int,
    rg_topk: int = 2000,
    use_rg: bool = False,
    as_numpy: bool = False,
    mode: str,
) -> dict[str, Any]:
  in_dim = 6 * hist_len + (6 if use_rg else 0)
  w1, b1, w2, b2 = _make_numpy_mlp_weights(in_dim, 64, 2, seed=42)
  scale = np.array([2.0, 0.15], dtype=np.float32)

  def _pol_np(hv_np: np.ndarray, hm_np: np.ndarray, rg_d: dict[str, np.ndarray] | None) -> np.ndarray:
    m = hm_np.astype(np.float32)[:, None, :, :]
    pooled = (hv_np * m).sum(axis=2) / np.maximum(m.sum(axis=2), 1.0)
    feat = pooled.reshape((hv_np.shape[0], -1))
    if rg_d is not None:
      rv = rg_d['valid'].astype(np.float32)
      rd = np.maximum(rv.sum(axis=1, keepdims=True), 1.0)
      rg_f = np.concatenate(
          [
              (rg_d['x'] * rv).sum(axis=1, keepdims=True) / rd,
              (rg_d['y'] * rv).sum(axis=1, keepdims=True) / rd,
              (rg_d['z'] * rv).sum(axis=1, keepdims=True) / rd,
              (rg_d['dir_x'] * rv).sum(axis=1, keepdims=True) / rd,
              (rg_d['dir_y'] * rv).sum(axis=1, keepdims=True) / rd,
              rv.mean(axis=1, keepdims=True),
          ],
          axis=-1,
      )
      feat = np.concatenate([feat, rg_f], axis=-1)
    return (np.tanh(np.tanh(feat @ w1 + b1) @ w2 + b2) * scale).astype(np.float32)

  with waymax.precision_mode(mode):
    sess = env.ClosedLoopSession(plan_env)
    sess.reset(batches[0])
    hv, hm = sess.history_window(hist_len, as_numpy=as_numpy)
    rg_w = sess.roadgraph_topk(rg_topk, as_numpy=as_numpy) if use_rg else None
    if not as_numpy:
      hv, hm = np.asarray(hv), np.asarray(hm)
      if rg_w is not None:
        rg_w = {
            'x': np.asarray(rg_w.x), 'y': np.asarray(rg_w.y), 'z': np.asarray(rg_w.z),
            'dir_x': np.asarray(rg_w.dir_x), 'dir_y': np.asarray(rg_w.dir_y), 'valid': np.asarray(rg_w.valid),
        }
    sess.step(_pol_np(hv, hm, rg_w))
    m_w = sess.evaluate_metrics(as_numpy=as_numpy)
    if not as_numpy:
      jax.block_until_ready(m_w)

    t0 = time.perf_counter()
    total_sc = 0
    for st in batches:
      total_sc += int(st.shape[0])
      sess.reset(st)
      for _ in range(rollout_steps):
        hv, hm = sess.history_window(hist_len, as_numpy=as_numpy)
        rg_cur = sess.roadgraph_topk(rg_topk, as_numpy=as_numpy) if use_rg else None
        if not as_numpy:
          hv, hm = np.asarray(hv), np.asarray(hm)
          if rg_cur is not None:
            rg_cur = {
                'x': np.asarray(rg_cur.x), 'y': np.asarray(rg_cur.y), 'z': np.asarray(rg_cur.z),
                'dir_x': np.asarray(rg_cur.dir_x), 'dir_y': np.asarray(rg_cur.dir_y),
                'valid': np.asarray(rg_cur.valid),
            }
        act = _pol_np(hv, hm, rg_cur)
        sess.step(act)
      m_out = sess.evaluate_metrics(as_numpy=as_numpy)
    if not as_numpy:
      jax.block_until_ready(m_out)
    dt = time.perf_counter() - t0
    sess.close()
    return {
        'framework': 'numpy_session',
        'as_numpy': as_numpy,
        'use_rg': use_rg,
        'scenarios': total_sc,
        'rollout_steps': rollout_steps,
        'pipelined_total_ms': dt * 1000.0,
        'scenarios_per_s': total_sc / dt,
        'env_steps_per_s': (total_sc * rollout_steps) / dt,
    }


def _check_parity(
    plan_env: env.PlanningAgentEnvironment,
    st: datatypes.SimulatorState,
    *,
    rollout_steps: int,
    hist_len: int,
    rg_topk: int,
    mode: str,
) -> dict[str, Any]:
  rng = np.random.default_rng(123)
  acts_np = rng.uniform(-0.8, 0.8, size=(rollout_steps, int(st.shape[0]), 2)).astype(np.float32)
  with waymax.precision_mode(mode):
    prev = os.environ.get('WAYMAX_DISABLE_CUDA_KERNELS')
    os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = '1'
    try:
      @jax.jit
      def _ref(sc, aseq):
        s0 = plan_env.reset(sc)
        def body(s, a):
          sn = plan_env.step(s, datatypes.Action(data=a, valid=jnp.ones((*sc.shape, 1), jnp.bool_)))
          return sn, plan_env.metrics(sn)
        return jax.lax.scan(body, s0, aseq)

      _, m_ref = _ref(st, jnp.asarray(acts_np))
      jax.block_until_ready(m_ref)
    finally:
      if prev is None:
        os.environ.pop('WAYMAX_DISABLE_CUDA_KERNELS', None)
      else:
        os.environ['WAYMAX_DISABLE_CUDA_KERNELS'] = prev

    sess = env.ClosedLoopSession(plan_env, st)
    hv_jax, hm_jax = sess.history_window(hist_len, as_torch=False)
    hv_np, hm_np = sess.history_window(hist_len, as_numpy=True)
    rg_jax = sess.roadgraph_topk(rg_topk, as_torch=False)
    rg_np = sess.roadgraph_topk(rg_topk, as_numpy=True)
    for t in range(rollout_steps):
      sess.step(acts_np[t])
    m_sess = sess.evaluate_metrics(as_torch=False)
    m_sess_np = sess.evaluate_metrics(as_numpy=True)
    jax.block_until_ready(m_sess)
    sess.close()

    max_abs = 0.0
    as_numpy_max_abs = float(np.nanmax(np.abs(np.asarray(hv_jax) - hv_np)))
    as_numpy_max_abs = max(as_numpy_max_abs, float(np.nanmax(np.abs(np.asarray(rg_jax.x) - rg_np['x']))))
    as_numpy_max_abs = max(as_numpy_max_abs, float(np.sum(np.asarray(hm_jax) != hm_np)))
    as_numpy_max_abs = max(as_numpy_max_abs, float(np.sum(np.asarray(rg_jax.valid) != rg_np['valid'])))
    for k in ALL7_METRICS:
      a = np.asarray(m_sess[k].value)
      b = np.asarray(m_ref[k].value)
      c = m_sess_np[k][0]
      diff = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
      max_abs = max(max_abs, diff)
      if a.size:
        as_numpy_max_abs = max(as_numpy_max_abs, float(np.nanmax(np.abs(a - c))))
    return {
        'max_abs_metric_diff_vs_pure_jax': max_abs,
        'as_numpy_max_abs_diff': as_numpy_max_abs,
    }


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--data', default=test_utils.ROUTE_DATA_PATH)
  parser.add_argument('--batch-size', type=int, default=64)
  parser.add_argument('--num-batches', type=int, default=2)
  parser.add_argument('--rollout-steps', type=int, default=80)
  parser.add_argument('--hist-len', type=int, default=11)
  parser.add_argument('--rg-topk', type=int, default=2000)
  parser.add_argument('--mode', default='algo_exact', choices=['algo_exact', 'math_exact'])
  parser.add_argument('--skip-parity', action='store_true')
  args = parser.parse_args(argv)

  t_dl0 = time.perf_counter()
  batches: list[datatypes.SimulatorState] = []
  total_sc = 0
  if os.path.isdir(args.data) or 'validation.tfrecord' in args.data or 'training.tfrecord' in args.data:
    for st, vc, _ in dataloader.iter_scenario_batches(
        args.data,
        batch_dims=(args.batch_size,),
        max_scenarios=args.batch_size * args.num_batches,
        pad_last_batch=True,
    ):
      jax.block_until_ready(st)
      batches.append(st)
      total_sc += vc
      if len(batches) >= args.num_batches:
        break
  else:
    ds_cfg = config.DatasetConfig(
        path=args.data,
        max_num_objects=128,
        max_num_rg_points=30000,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(args.batch_size,),
        repeat=None,
    )
    gen = dataloader.simulator_state_generator(ds_cfg)
    for _ in range(args.num_batches):
      st = next(gen)
      jax.block_until_ready(st)
      batches.append(st)
      total_sc += args.batch_size
  dl_ms = (time.perf_counter() - t_dl0) * 1000.0

  dyn = dynamics.InvertibleBicycleModel(normalize_actions=False)
  env_cfg = config.EnvironmentConfig(
      max_num_objects=128,
      metrics=config.MetricsConfig(metrics_to_run=ALL7_METRICS),
      init_steps=11,
      precision_mode=args.mode,
  )
  plan_env = env.PlanningAgentEnvironment(dyn, env_cfg)

  results: dict[str, Any] = {
      'backend': jax.default_backend(),
      'mode': args.mode,
      'batch_size': args.batch_size,
      'num_batches': len(batches),
      'dataloader_total_ms': dl_ms,
      'dataloader_scenarios_per_s': total_sc / max(dl_ms / 1000.0, 1e-9),
  }

  try:
    import torch  # noqa: F401
    has_torch = True
  except ImportError:
    has_torch = False

  if has_torch:
    results['torch_hw_only_sim_overhead'] = _bench_pytorch_session(
        plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
        rg_topk=args.rg_topk, use_rg=False, neural=False, mode=args.mode,
    )
    results['torch_hw_plus_rg_neural'] = _bench_pytorch_session(
        plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
        rg_topk=args.rg_topk, use_rg=True, neural=True, mode=args.mode,
    )
  results['jax_session_hw_only'] = _bench_jax_session(
      plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
      rg_topk=args.rg_topk, use_rg=False, mode=args.mode,
  )
  results['jax_session_hw_plus_rg'] = _bench_jax_session(
      plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
      rg_topk=args.rg_topk, use_rg=True, mode=args.mode,
  )
  results['numpy_session_hw_only'] = _bench_numpy_session(
      plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
      as_numpy=False, mode=args.mode,
  )
  results['numpy_session_as_numpy'] = _bench_numpy_session(
      plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
      as_numpy=True, mode=args.mode,
  )
  results['numpy_session_as_numpy_plus_rg'] = _bench_numpy_session(
      plan_env, batches, rollout_steps=args.rollout_steps, hist_len=args.hist_len,
      rg_topk=args.rg_topk, use_rg=True, as_numpy=True, mode=args.mode,
  )
  if not args.skip_parity:
    sub = jax.tree.map(lambda a: a[: min(4, int(batches[0].shape[0]))], batches[0])
    results['parity'] = _check_parity(
        plan_env, sub, rollout_steps=min(20, args.rollout_steps),
        hist_len=args.hist_len, rg_topk=min(128, args.rg_topk), mode=args.mode,
    )
  print(json.dumps(results, indent=2))


if __name__ == '__main__':
  main()

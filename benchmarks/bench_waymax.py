# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Reproducible waymaxFX micro- and 80-step rollout benchmark (algo_exact & math_exact)."""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

import waymax
from waymax import agents, config, dataloader, datatypes, dynamics, env, metrics
from waymax.utils import test_utils


def _bench(fn, *args, n: int = 10) -> float:
  out = fn(*args)
  jax.block_until_ready(out)
  times = []
  for _ in range(n):
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    times.append((time.perf_counter() - t0) * 1000.0)
  return float(np.median(times))


def run_benchmark(
    data_path: str,
    batch_size: int,
    mode: str,
    num_paths: int = test_utils.ROUTE_NUM_PATHS,
    num_points_per_path: int = test_utils.ROUTE_NUM_POINTS_PER_PATH,
) -> dict[str, float]:
  with waymax.precision_mode(mode):
    ds_cfg = config.DatasetConfig(
        path=data_path,
        max_num_objects=128,
        max_num_rg_points=30000,
        include_sdc_paths=True,
        num_paths=num_paths,
        num_points_per_path=num_points_per_path,
        batch_dims=(batch_size,),
        repeat=None,
    )
    t0 = time.perf_counter()
    state0 = next(dataloader.simulator_state_generator(ds_cfg))
    jax.block_until_ready(state0)
    dl_ms = (time.perf_counter() - t0) * 1000.0

    dyn = dynamics.InvertibleBicycleModel(normalize_actions=False)
    m_cfg = config.MetricsConfig(
        metrics_to_run=(
            'log_divergence', 'overlap', 'offroad',
            'sdc_wrongway', 'sdc_progression', 'sdc_off_route',
            'kinematic_infeasibility',
        )
    )
    env_cfg = config.EnvironmentConfig(
        max_num_objects=128, metrics=m_cfg, init_steps=11, precision_mode=mode
    )
    plan_env = env.PlanningAgentEnvironment(dyn, env_cfg)
    idm = agents.IDMRoutePolicy(is_controlled_func=lambda s: ~s.object_metadata.is_sdc)
    plan_env_idm = env.PlanningAgentEnvironment(
        dyn, env_cfg, sim_agent_actors=[idm], sim_agent_params=[{}]
    )

    s0 = jax.jit(plan_env.reset)(state0)
    s0_idm = jax.jit(plan_env_idm.reset)(state0)
    act = datatypes.Action(
        data=jnp.broadcast_to(jnp.array([1.0, 0.05], jnp.float32), (batch_size, 2)),
        valid=jnp.ones((batch_size, 1), jnp.bool_),
    )

    def rollout_80(s_init):
      def body(s, _):
        s_next = plan_env.step(s, act)
        m = plan_env.metrics(s_next)
        return s_next, {k: mr.value for k, mr in m.items()}
      return jax.lax.scan(body, s_init, None, length=80)

    step_ms = _bench(jax.jit(plan_env.step), s0, act)
    idm_ms = _bench(jax.jit(plan_env_idm.step), s0_idm, act)
    metrics_ms = _bench(jax.jit(plan_env.metrics), s0)
    rollout_ms = _bench(jax.jit(rollout_80), s0)
    obs_ms = _bench(
        jax.jit(lambda s: datatypes.sdc_observation_from_state(s, obs_num_steps=5, roadgraph_top_k=2000)),
        s0,
    )
    ov_ms = _bench(jax.jit(metrics.OverlapMetric().compute), s0)
    or_ms = _bench(jax.jit(metrics.OffroadMetric().compute), s0)

    return {
        'mode': mode,
        'batch_size': batch_size,
        'first_batch_load_ms': dl_ms,
        'step_no_sim_ms': step_ms,
        'step_idm_ms': idm_ms,
        'metrics_all7_ms': metrics_ms,
        'sdc_obs_ms': obs_ms,
        'overlap_all128_ms': ov_ms,
        'offroad_all128_ms': or_ms,
        'rollout_80_ms': rollout_ms,
        'rollout_80_env_steps_per_s': (batch_size * 80) / (rollout_ms / 1000.0),
    }


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser()
  parser.add_argument('--data', default=test_utils.ROUTE_DATA_PATH)
  parser.add_argument('--batch-size', type=int, default=16)
  parser.add_argument('--num-paths', type=int, default=test_utils.ROUTE_NUM_PATHS)
  parser.add_argument(
      '--num-points-per-path',
      type=int,
      default=test_utils.ROUTE_NUM_POINTS_PER_PATH,
  )
  parser.add_argument(
      '--trackio',
      action='store_true',
      default=False,
      help='Opt-in local-only Trackio evaluation summary logging (default: off).',
  )
  parser.add_argument(
      '--trackio-dir',
      type=str,
      default=None,
      help='Local directory for Trackio SQLite storage.',
  )
  parser.add_argument(
      '--trackio-project',
      type=str,
      default='waymaxfx-eval',
      help='Local Trackio project name (default: waymaxfx-eval).',
  )
  parser.add_argument(
      '--trackio-run-name',
      type=str,
      default=None,
      help='Optional local Trackio run name.',
  )
  return parser


def main(argv: list[str] | None = None):
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  out = {
      'algo_exact': run_benchmark(
          args.data,
          args.batch_size,
          'algo_exact',
          args.num_paths,
          args.num_points_per_path,
      ),
      'math_exact': run_benchmark(
          args.data,
          args.batch_size,
          'math_exact',
          args.num_paths,
          args.num_points_per_path,
      ),
  }
  print(json.dumps(out, indent=2))
  if args.trackio:
    from waymax.tracking import log_eval_summary_trackio

    log_eval_summary_trackio(
        out,
        enabled=True,
        project=args.trackio_project,
        run_name=args.trackio_run_name,
        trackio_dir=args.trackio_dir,
        config={
            'benchmark': 'bench_waymax',
            'data': args.data,
            'batch_size': args.batch_size,
            'num_paths': args.num_paths,
            'num_points_per_path': args.num_points_per_path,
        },
    )


if __name__ == '__main__':
  main()

# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Dual-mode accuracy (algo_exact vs math_exact) and JIT cache isolation tests."""

import inspect
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import waymax
from waymax import config, dataloader, datatypes, dynamics, env, metrics
from waymax.env.wrappers import dm_env_wrapper
from waymax.metrics import roadgraph as rg_metrics
from waymax.utils import geometry, test_utils


def _make_single_traj(x, y, yaw, vx, vy):
  return datatypes.Trajectory(
      x=jnp.asarray(x, jnp.float32)[:, None],
      y=jnp.asarray(y, jnp.float32)[:, None],
      z=jnp.zeros((len(x), 1), jnp.float32),
      vel_x=jnp.asarray(vx, jnp.float32)[:, None],
      vel_y=jnp.asarray(vy, jnp.float32)[:, None],
      yaw=jnp.asarray(yaw, jnp.float32)[:, None],
      valid=jnp.ones((len(x), 1), jnp.bool_),
      timestamp_micros=jnp.zeros((len(x), 1), jnp.int32),
      length=jnp.full((len(x), 1), 4.5, jnp.float32),
      width=jnp.full((len(x), 1), 2.0, jnp.float32),
      height=jnp.full((len(x), 1), 1.5, jnp.float32),
  )


def test_bicycle_ode_math_exact_matches_scipy_dop853():
  dt = 0.1
  rng = np.random.default_rng(7)
  n = 32
  x0 = rng.uniform(-200, 200, n).astype(np.float32)
  y0 = rng.uniform(-200, 200, n).astype(np.float32)
  yaw0 = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
  v0 = rng.uniform(2.0, 25.0, n).astype(np.float32)
  vx0, vy0 = v0 * np.cos(yaw0), v0 * np.sin(yaw0)
  accel = rng.uniform(-4.0, 4.0, n).astype(np.float32)
  steer = rng.uniform(-0.2, 0.2, n).astype(np.float32)

  gt_xy = []
  for i in range(n):
    a_i, k_i = float(accel[i]), float(steer[i])
    v_i = float(np.hypot(float(vx0[i]), float(vy0[i])))

    def rhs(t, st, _a=a_i, _k=k_i, _v=v_i):
      vt = _v + _a * t
      return [vt * np.cos(st[2]), vt * np.sin(st[2]), vt * _k]

    sol = solve_ivp(
        rhs,
        [0.0, dt],
        [float(x0[i]), float(y0[i]), float(yaw0[i])],
        method='DOP853',
        rtol=1e-13,
        atol=1e-14,
    )
    gt_xy.append(sol.y[:2, -1])
  gt_xy = np.asarray(gt_xy)

  traj = _make_single_traj(x0, y0, yaw0, vx0, vy0)
  act = datatypes.Action(
      data=jnp.stack([jnp.asarray(accel), jnp.asarray(steer)], axis=-1),
      valid=jnp.ones((n, 1), jnp.bool_),
  )
  dyn = dynamics.InvertibleBicycleModel(dt=dt, normalize_actions=False)

  with waymax.precision_mode('algo_exact'):
    u_algo = dyn.compute_update(act, traj)
  with waymax.precision_mode('math_exact'):
    u_math = dyn.compute_update(act, traj)

  pos_algo = np.stack([np.asarray(u_algo.x[:, 0]), np.asarray(u_algo.y[:, 0])], axis=-1)
  pos_math = np.stack([np.asarray(u_math.x[:, 0]), np.asarray(u_math.y[:, 0])], axis=-1)
  err_algo = np.linalg.norm(pos_algo - gt_xy, axis=-1)
  err_math = np.linalg.norm(pos_math - gt_xy, axis=-1)

  assert err_math.max() < 1e-4
  assert err_math.mean() < 2e-5
  assert err_algo.max() > 100.0 * err_math.max()


def test_continuous_road_edge_convex_concave_polygon_and_isolated_point():
  # Non-convex CCW polygon with sharp convex (>90 deg left turns) and concave (>90 deg right turn) corners.
  # CCW ordering => interior is to the LEFT of directed edges => negative signed distance (on-road).
  # Exterior is to the RIGHT => positive signed distance (off-road).
  verts = np.array(
      [
          [0.0, 0.0],
          [10.0, 0.0],
          [6.0, 4.0],   # sharp >90 deg left turn then concave right turn
          [10.0, 10.0],
          [0.0, 8.0],
          [0.0, 0.0],
      ],
      dtype=np.float32,
  )
  n_v = len(verts)
  dirs = np.zeros_like(verts)
  for i in range(n_v - 1):
    d = verts[i + 1] - verts[i]
    dirs[i] = d / np.linalg.norm(d)
  dirs[-1] = dirs[-2]

  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(verts[:, 0]),
      y=jnp.asarray(verts[:, 1]),
      z=jnp.zeros(n_v, jnp.float32),
      dir_x=jnp.asarray(dirs[:, 0]),
      dir_y=jnp.asarray(dirs[:, 1]),
      dir_z=jnp.zeros(n_v, jnp.float32),
      types=jnp.full(n_v, datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32),
      ids=jnp.ones(n_v, dtype=jnp.int32),
      valid=jnp.ones(n_v, dtype=jnp.bool_),
  )

  # Sample 1,000 random queries around the polygon and compare against exact ray-casting + segment distance.
  rng = np.random.default_rng(123)
  q_xy = rng.uniform(-5.0, 15.0, size=(1000, 2)).astype(np.float32)

  def _exact_polygon_sd(pts):
    n_seg = n_v - 1
    out = np.empty(len(pts), dtype=np.float64)
    for k, p in enumerate(pts):
      px, py = float(p[0]), float(p[1])
      min_d = np.inf
      inside = False
      for i in range(n_seg):
        ax, ay = float(verts[i, 0]), float(verts[i, 1])
        bx, by = float(verts[i + 1, 0]), float(verts[i + 1, 1])
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        d = np.hypot(px - (ax + t * vx), py - (ay + t * vy))
        min_d = min(min_d, d)
        if (ay > py) != (by > py):
          x_int = ax + (py - ay) * (bx - ax) / (by - ay)
          if px < x_int:
            inside = not inside
      out[k] = -min_d if inside else min_d
    return out

  gt_sd = _exact_polygon_sd(q_xy)
  # Exclude queries essentially on the boundary (< 1e-3 m)
  away = np.abs(gt_sd) > 1e-3
  q_3d = jnp.asarray(np.column_stack([q_xy, np.zeros(len(q_xy), np.float32)]))
  with waymax.precision_mode('math_exact'):
    got_sd = np.asarray(rg_metrics.compute_signed_distance_to_nearest_road_edge_point(q_3d, rg))

  sign_flips = np.sum(np.sign(got_sd[away]) != np.sign(gt_sd[away]))
  assert sign_flips == 0
  np.testing.assert_allclose(got_sd[away], gt_sd[away], atol=1e-4)

  # Mixed multi-point road edge + isolated single-point road edge must both compete.
  mixed_x = jnp.array([0.0, 10.0, 50.0], jnp.float32)
  mixed_y = jnp.array([0.0, 0.0, 0.0], jnp.float32)
  mixed_rg = datatypes.RoadgraphPoints(
      x=mixed_x,
      y=mixed_y,
      z=jnp.zeros(3, jnp.float32),
      dir_x=jnp.ones(3, jnp.float32),
      dir_y=jnp.zeros(3, jnp.float32),
      dir_z=jnp.zeros(3, jnp.float32),
      types=jnp.full(3, datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32),
      ids=jnp.array([1, 1, 2], dtype=jnp.int32),
      valid=jnp.ones(3, dtype=jnp.bool_),
  )
  # Query at (50.0, -2.0): distance 2.0 to isolated point id=2 (offroad +2.0), distance >40 to segment id=1.
  q_iso = jnp.array([[50.0, -2.0, 0.0], [5.0, 1.0, 0.0]], jnp.float32)
  with waymax.precision_mode('math_exact'):
    sd_mixed = np.asarray(rg_metrics.compute_signed_distance_to_nearest_road_edge_point(q_iso, mixed_rg))
  np.testing.assert_allclose(sd_mixed, np.array([2.0, -1.0], jnp.float32), atol=1e-5)


def test_route_metrics_math_exact_respect_path_ids():
  # Construct discontinuous sdc_paths: id=1 at x in [0, 10], id=2 at x in [50, 60] (40 m jump!).
  # Query at midpoint (30, 0) must NOT project onto a hallucinated segment between (10,0) and (50,0).
  px = jnp.array([[0.0, 10.0, 50.0, 60.0]], jnp.float32)
  py = jnp.zeros_like(px)
  paths = datatypes.Paths(
      x=px,
      y=py,
      z=jnp.zeros_like(px),
      ids=jnp.array([[1, 1, 2, 2]], jnp.int32),
      valid=jnp.ones_like(px, dtype=jnp.bool_),
      arc_length=jnp.array([[0.0, 10.0, 10.0, 20.0]], jnp.float32),
      on_route=jnp.array([[True]], jnp.bool_),
  )
  min_sq, _, _, _ = geometry.project_point_to_polyline(
      jnp.array([[30.0, 0.0]], jnp.float32), paths.xy, paths.valid, poly_ids=paths.ids
  )
  np.testing.assert_allclose(float(jnp.sqrt(min_sq[0])), 20.0, atol=1e-5)

  # Verify real ROUTE_DATA_PATH OffRouteMetric & ProgressionMetric run cleanly with poly_ids.
  ds_cfg = config.DatasetConfig(
      path=test_utils.ROUTE_DATA_PATH,
      max_num_rg_points=30000,
      include_sdc_paths=True,
      num_paths=test_utils.ROUTE_NUM_PATHS,
      num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
      batch_dims=(2,),
  )
  st = next(dataloader.simulator_state_generator(ds_cfg))
  with waymax.precision_mode('math_exact'):
    prog = metrics.ProgressionMetric().compute(st)
    offr = metrics.OffRouteMetric().compute(st)
  assert jnp.all(jnp.isfinite(prog.value))
  assert jnp.all(jnp.isfinite(offr.value))


def test_degenerate_zero_extent_obb_overlap_strict_positive_area():
  # Positive-area boxes vs degenerate zero-length / zero-width / point boxes.
  boxes = jnp.array(
      [
          [0.0, 0.0, 4.0, 2.0, 0.0],     # 0: regular box
          [0.0, 0.0, 4.0, 2.0, 0.7],     # 1: rotated overlapping box
          [0.0, 0.0, 0.0, 2.0, 0.0],     # 2: zero-length (yaw=0)
          [0.0, 0.0, 0.0, 2.0, 0.7],     # 3: zero-length (yaw=0.7)
          [0.0, 0.0, 4.0, 0.0, 0.3],     # 4: zero-width
          [0.0, 0.0, 0.0, 0.0, 0.0],     # 5: zero-point
          [4.0, 0.0, 4.0, 2.0, 0.0],     # 6: touching edge (no positive area)
      ],
      dtype=jnp.float32,
  )
  pw = geometry.compute_pairwise_overlaps(boxes)
  assert bool(pw[0, 1])
  assert not bool(pw[0, 6])
  for deg_idx in (2, 3, 4, 5):
    assert not bool(jnp.any(pw[deg_idx]))
    assert not bool(jnp.any(pw[:, deg_idx]))
  # Explicit allow_degenerate=True supports line-segment vs OBB queries cleanly.
  seg_ov = geometry.compute_one_to_all_overlaps(boxes[2], boxes, allow_degenerate=True)
  assert bool(seg_ov[0]) and bool(seg_ov[1])


def test_dataloader_shuffle_seed_with_jax_012_typed_key():
  ds_cfg = config.DatasetConfig(
      path=test_utils.ROUTE_DATA_PATH,
      max_num_rg_points=30000,
      include_sdc_paths=True,
      num_paths=test_utils.ROUTE_NUM_PATHS,
      num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
      shuffle_seed=42,
      shuffle_buffer_size=4,
      batch_dims=(2,),
      repeat=1,
  )
  st = next(dataloader.simulator_state_generator(ds_cfg))
  assert st.shape == (2,)


def test_cross_mode_jit_method_descriptor_dmenv_and_config_validation():
  # 1. Invalid EnvironmentConfig.precision_mode must fail fast.
  with pytest.raises(ValueError, match='Unsupported precision mode'):
    config.EnvironmentConfig(precision_mode='bogus_mode')

  # 2. waymax.mode must have zero V-Max coupling; generic fallback env var registration works.
  src_mode = inspect.getsource(waymax.mode)
  assert 'VMAX' not in src_mode

  # 3. @waymax.jit works on regular class methods with strict per-mode cache isolation.
  class _Stepper:
    def __init__(self, dyn):
      self.dyn = dyn

    @waymax.jit
    def next_x(self, a, tr):
      return self.dyn.compute_update(a, tr).x

  traj = _make_single_traj([0.0], [0.0], [0.0], [20.0], [0.0])
  act = datatypes.Action(data=jnp.array([[2.0, 0.2]], jnp.float32), valid=jnp.ones((1, 1), jnp.bool_))
  dyn = dynamics.InvertibleBicycleModel(dt=0.1, normalize_actions=False)
  stepper = _Stepper(dyn)

  with waymax.precision_mode('algo_exact'):
    x_a1 = np.asarray(stepper.next_x(act, traj))
  with waymax.precision_mode('math_exact'):
    x_m1 = np.asarray(stepper.next_x(act, traj))
  with waymax.precision_mode('algo_exact'):
    x_a2 = np.asarray(stepper.next_x(act, traj))

  assert np.max(np.abs(x_a1 - x_m1)) > 1e-3
  assert np.array_equal(x_a1, x_a2)
  assert len(stepper.next_x.cached_modes) == 2

  # 4. Env var switch isolation
  prev_env = os.environ.get('WAYMAX_PRECISION_MODE')
  try:
    os.environ['WAYMAX_PRECISION_MODE'] = 'math_exact'
    waymax.set_precision_mode(None)
    assert np.array_equal(np.asarray(stepper.next_x(act, traj)), x_m1)
    os.environ['WAYMAX_PRECISION_MODE'] = 'algo_exact'
    assert np.array_equal(np.asarray(stepper.next_x(act, traj)), x_a1)
  finally:
    if prev_env is None:
      os.environ.pop('WAYMAX_PRECISION_MODE', None)
    else:
      os.environ['WAYMAX_PRECISION_MODE'] = prev_env
    waymax.set_precision_mode(None)

  # 5. DMEnvWrapper cross-mode isolation (no stale jax.jit cache across modes)
  ds_cfg = config.DatasetConfig(
      path=test_utils.ROUTE_DATA_PATH,
      max_num_rg_points=30000,
      include_sdc_paths=True,
      num_paths=test_utils.ROUTE_NUM_PATHS,
      num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
      repeat=None,
  )
  env_cfg = config.EnvironmentConfig(
      max_num_objects=128,
      metrics=config.MetricsConfig(metrics_to_run=('offroad', 'overlap')),
      rewards=config.LinearCombinationRewardConfig(rewards={'offroad': -1.0}),
  )
  plan_env = env.PlanningAgentEnvironment(dyn, env_cfg)
  dm = dm_env_wrapper.DMEnvWrapper(
      dataloader.simulator_state_generator(ds_cfg), plan_env
  )
  dm.reset()
  s_init = dm.simulation_state
  dm_act = jnp.array([2.0, 0.2], jnp.float32)

  with waymax.precision_mode('algo_exact'):
    dm._cur_state = s_init
    dm._done = False
    dm.step(dm_act)
    sx_algo = np.asarray(dm.simulation_state.current_sim_trajectory.x)
  with waymax.precision_mode('math_exact'):
    dm._cur_state = s_init
    dm._done = False
    dm.step(dm_act)
    sx_math = np.asarray(dm.simulation_state.current_sim_trajectory.x)
  with waymax.precision_mode('algo_exact'):
    dm._cur_state = s_init
    dm._done = False
    dm.step(dm_act)
    sx_algo2 = np.asarray(dm.simulation_state.current_sim_trajectory.x)

  assert np.max(np.abs(sx_algo - sx_math)) > 1e-4
  assert np.array_equal(sx_algo, sx_algo2)

  # 6. EnvironmentConfig.precision_mode also applies to reward()
  cfg_math = config.EnvironmentConfig(
      max_num_objects=128,
      precision_mode='math_exact',
      rewards=config.LinearCombinationRewardConfig(rewards={'offroad': -1.0}),
  )
  env_math = env.PlanningAgentEnvironment(dyn, cfg_math)
  with waymax.precision_mode('algo_exact'):
    r_val = env_math.reward(
        s_init,
        datatypes.Action(data=dm_act, valid=jnp.ones((1,), jnp.bool_)),
    )
  assert jnp.isfinite(r_val)


def test_batched_math_exact_offroad_matches_unbatched_with_rings():
  """Batch-native math_exact SDF matches unbatched path across Q<=16 and Q>16."""
  from waymax.metrics import roadgraph as rg_mod

  # Closed square with an internal zero-length degenerate edge; covers both
  # ring-wrap-triggered and wrap-skipped batches across small Q=4 and large Q=20.
  pts_x = jnp.array([0.0, 10.0, 10.0, 10.0, 0.0, 0.0], dtype=jnp.float32)
  pts_y = jnp.array([0.0, 0.0, 0.0, 10.0, 10.0, 0.0], dtype=jnp.float32)
  pts_z = jnp.zeros_like(pts_x)
  edge_mask = jnp.ones(pts_x.shape, dtype=jnp.bool_)
  dir_x = jnp.array([1.0, 0.0, 0.0, -1.0, 0.0, 1.0], dtype=jnp.float32)
  dir_y = jnp.array([0.0, 1.0, 1.0, 0.0, -1.0, 0.0], dtype=jnp.float32)
  ids = jnp.ones(pts_x.shape, dtype=jnp.int32)

  # Batch of 3: scene 0 hits corner (0,0) ring wrap, scenes 1-2 hit interiors.
  rg_single = datatypes.RoadgraphPoints(
      x=pts_x,
      y=pts_y,
      z=pts_z,
      dir_x=dir_x,
      dir_y=dir_y,
      dir_z=pts_z,
      types=jnp.full(pts_x.shape, datatypes.MapElementIds.ROAD_EDGE_BOUNDARY),
      ids=ids,
      valid=edge_mask,
  )
  batch_size = 3
  p0x = jnp.broadcast_to(pts_x, (batch_size, pts_x.shape[0]))
  p0y = jnp.broadcast_to(pts_y, (batch_size, pts_y.shape[0]))
  p0z = jnp.broadcast_to(pts_z, (batch_size, pts_z.shape[0]))
  dx_b = jnp.broadcast_to(dir_x, (batch_size, dir_x.shape[0]))
  dy_b = jnp.broadcast_to(dir_y, (batch_size, dir_y.shape[0]))
  ids_b = jnp.broadcast_to(ids, (batch_size, ids.shape[0]))
  em_b = jnp.broadcast_to(edge_mask, (batch_size, edge_mask.shape[0]))

  with waymax.precision_mode('math_exact'):
    for num_q in (4, 20):
      # Case 1: triggers closed-ring wrap on scene 0 (near vertex (0,0)).
      q_wrap = jnp.stack([
          jnp.linspace(-2.0, 12.0, num_q, dtype=jnp.float32),
          jnp.linspace(-2.0, 12.0, num_q, dtype=jnp.float32),
          jnp.zeros(num_q, dtype=jnp.float32),
      ], axis=-1)
      q_interior = jnp.stack([
          jnp.full(num_q, 5.0, dtype=jnp.float32),
          jnp.linspace(1.0, 9.0, num_q, dtype=jnp.float32),
          jnp.zeros(num_q, dtype=jnp.float32),
      ], axis=-1)
      for q_batch in (
          jnp.stack([q_wrap, q_interior, q_interior], axis=0),
          jnp.stack([q_interior, q_interior, q_interior], axis=0),
      ):
        got = rg_mod._signed_dist_batched_math_exact(
            q_batch[..., 0],
            q_batch[..., 1],
            q_batch[..., 2],
            p0x,
            p0y,
            p0z,
            em_b,
            dx_b,
            dy_b,
            ids_b,
            2.0,
        )
        ref = jax.vmap(
            lambda q: rg_mod.compute_signed_distance_to_nearest_road_edge_point(
                q, rg_single
            )
        )(q_batch)
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(ref), atol=1e-6, rtol=0.0
        )

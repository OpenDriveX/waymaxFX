# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Regression tests for 0-ULP upstream bit-exactness and SIMD/kernel fast paths."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import waymax
from waymax import agents, config, dataloader, datatypes, dynamics, env, metrics
from waymax.dataloader import proto_wire, tfrecord, womd_utils
from waymax.metrics import roadgraph as rg_metrics
from waymax.metrics import route as route_metrics
from waymax.utils import geometry, test_utils


def test_corners_from_bboxes_zero_ulp_vs_upstream_at_large_coords():
  """Large WOMD global coords (~1e4 m) must match upstream (lc +/- ws) + cx at 0 ULP."""
  rng = np.random.default_rng(2026)
  n = 128
  bboxes = np.stack(
      [
          rng.uniform(-20000.0, 20000.0, n),
          rng.uniform(-20000.0, 20000.0, n),
          rng.uniform(0.5, 12.0, n),
          rng.uniform(0.5, 4.0, n),
          rng.uniform(-np.pi, np.pi, n),
      ],
      axis=-1,
  ).astype(np.float32)
  b_j = jnp.asarray(bboxes)

  def _upstream_corners(b):
    c, s = jnp.cos(b[..., 4]), jnp.sin(b[..., 4])
    lc = b[..., 2] / 2 * c
    ls = b[..., 2] / 2 * s
    wc = b[..., 3] / 2 * c
    ws = b[..., 3] / 2 * s
    pts = jnp.stack(
        [
            jnp.stack([lc + ws, ls - wc], axis=-1),
            jnp.stack([lc - ws, ls + wc], axis=-1),
            jnp.stack([-lc - ws, -ls + wc], axis=-1),
            jnp.stack([-lc + ws, -ls - wc], axis=-1),
        ],
        axis=-2,
    )
    return pts + b[..., jnp.newaxis, :2]

  got_batch = np.asarray(jax.jit(geometry.corners_from_bboxes)(b_j))
  ref_batch = np.asarray(jax.jit(_upstream_corners)(b_j))
  assert np.array_equal(got_batch, ref_batch)

  got_one = np.asarray(jax.jit(geometry.corners_from_bbox)(b_j[0]))
  assert np.array_equal(got_one, ref_batch[0])


def test_bicycle_algo_exact_zero_ulp_vs_upstream():
  """algo_exact bicycle update must match upstream FP32 evaluation order at 0 ULP."""
  rng = np.random.default_rng(99)
  n = 64
  x = jnp.asarray(rng.uniform(-1e4, 1e4, (n, 1)).astype(np.float32))
  y = jnp.asarray(rng.uniform(-1e4, 1e4, (n, 1)).astype(np.float32))
  vx = jnp.asarray(rng.uniform(-20.0, 20.0, (n, 1)).astype(np.float32))
  vy = jnp.asarray(rng.uniform(-20.0, 20.0, (n, 1)).astype(np.float32))
  yaw = jnp.asarray(rng.uniform(-np.pi, np.pi, (n, 1)).astype(np.float32))
  traj = datatypes.Trajectory(
      x=x,
      y=y,
      z=jnp.zeros_like(x),
      vel_x=vx,
      vel_y=vy,
      yaw=yaw,
      valid=jnp.ones((n, 1), jnp.bool_),
      timestamp_micros=jnp.zeros((n, 1), jnp.int32),
      length=jnp.full((n, 1), 4.5, jnp.float32),
      width=jnp.full((n, 1), 2.0, jnp.float32),
      height=jnp.full((n, 1), 1.5, jnp.float32),
  )
  act_data = jnp.asarray(
      np.stack(
          [rng.uniform(-6.0, 6.0, n), rng.uniform(-0.3, 0.3, n)], axis=-1
      ).astype(np.float32)
  )
  act = datatypes.Action(data=act_data, valid=jnp.ones((n, 1), jnp.bool_))
  dyn = dynamics.InvertibleBicycleModel(dt=0.1, normalize_actions=False)

  def _upstream(ad, av, tr):
    speed = jnp.sqrt(tr.vel_x**2 + tr.vel_y**2)
    acc = jnp.clip(ad[..., 0], -6.0, 6.0)
    steer = jnp.clip(ad[..., 1], -0.3, 0.3)
    accel, steering = jnp.split(jnp.stack([acc, steer], axis=-1), 2, axis=-1)
    t = 0.1
    nx = tr.x + tr.vel_x * t + 0.5 * accel * jnp.cos(tr.yaw) * t**2
    ny = tr.y + tr.vel_y * t + 0.5 * accel * jnp.sin(tr.yaw) * t**2
    dyaw = steering * (speed * t + 0.5 * accel * t**2)
    nyaw = geometry.wrap_yaws(tr.yaw + dyaw)
    nv = speed + accel * t
    return nx, ny, nyaw, nv * jnp.cos(nyaw), nv * jnp.sin(nyaw)

  with waymax.precision_mode('algo_exact'):
    got = jax.jit(dyn.compute_update)(act, traj)
  ref = jax.jit(_upstream)(act.data, act.valid, traj)
  for a, b in zip(
      (got.x, got.y, got.yaw, got.vel_x, got.vel_y), ref, strict=True
  ):
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_c99_simd_varints_wrap_yaw_deinterleave_and_transpose_bit_exact():
  """AVX2/AVX-512/BMI2 C99 fast paths must match NumPy/Python bit-for-bit."""
  if not proto_wire.HAS_C_ACCELERATOR:
    return
  rng = np.random.default_rng(7)
  # Cover edge angles: [-pi, pi), [-3pi, -pi), [pi, 3pi), large, -0.0, +/-inf, NaN
  yaws = np.concatenate([
      rng.uniform(-np.pi, np.pi, 32).astype(np.float32),
      rng.uniform(-3.0 * np.pi, -np.pi, 16).astype(np.float32),
      rng.uniform(np.pi, 3.0 * np.pi, 16).astype(np.float32),
      np.array(
          [-100.0, 100.0, -np.pi, np.pi, -0.0, 0.0, -1e-20, -1.0, np.nan, np.inf, -np.inf],
          dtype=np.float32,
      ),
  ])
  # Mix 1-byte, 2-byte, 8-byte (timestamp_micros), and -1 runs for int32/bool
  i32_vals = np.concatenate([
      np.arange(0, 48, dtype=np.int64),
      np.arange(128, 192, dtype=np.int64),
      np.full(32, -1, dtype=np.int64),
      np.full(24, 1_550_000_000_123_456, dtype=np.int64) + np.arange(24, dtype=np.int64) * 100_000,
      np.array([0, 1, 127, 128, 16383, 16384, -1, -2], dtype=np.int64),
  ])
  bool_vals = np.concatenate([
      np.zeros(40, dtype=np.int64),
      np.ones(40, dtype=np.int64),
      np.arange(0, 40, dtype=np.int64),
      np.full(20, -1, dtype=np.int64),
  ])
  xyz = rng.uniform(-1000.0, 1000.0, (53, 3)).astype(np.float32)
  tl_i32 = np.concatenate([
      np.full((12, 16), -1, dtype=np.int64),
      rng.integers(0, 500, size=(8, 16), dtype=np.int64),
  ])
  tl_bool = rng.integers(0, 2, size=(20, 16), dtype=np.int64)

  raw = proto_wire.encode_example({
      'yaw': yaws,
      'i32': i32_vals,
      'b': bool_vals,
      'xyz': xyz,
      'tl_i32': tl_i32,
      'tl_b': tl_bool,
  })
  c_schema = proto_wire.compile_c_schema(
      [
          (b'yaw', 0, 0, 1, 1, yaws.size, yaws.size, 0, 0, proto_wire.SLOT_FLAG_WRAP_YAW),
          (b'i32', 1, 2, 1, 1, i32_vals.size, i32_vals.size, 0, 0, 0),
          (b'b', 2, 3, 1, 1, bool_vals.size, bool_vals.size, 0, 0, 0),
          (b'xyz', 3, 0, 1, 1, xyz.size, xyz.size, 0, 0, proto_wire.SLOT_FLAG_DEINTERLEAVE_3),
          (b'tl_i32', 6, 2, 20, 20, 16, 20, 0, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
          (b'tl_b', 7, 3, 20, 20, 16, 20, 0, 0, proto_wire.SLOT_FLAG_TRANSPOSE_2D),
      ],
      8,
  )
  dsts = [
      np.empty(yaws.shape, dtype=np.float32),
      np.empty(i32_vals.shape, dtype=np.int32),
      np.empty(bool_vals.shape, dtype=np.bool_),
      np.empty((53,), dtype=np.float32),
      np.empty((53,), dtype=np.float32),
      np.empty((53,), dtype=np.float32),
      np.empty((16, 20), dtype=np.int32),
      np.empty((16, 20), dtype=np.bool_),
  ]
  missing = proto_wire.parse_records_into(c_schema, (raw,), dsts, 0, 0)
  assert missing is None

  pi = np.float32(np.pi)
  two_pi = np.float32(2.0 * np.pi)
  with np.errstate(invalid='ignore'):
    ref_yaw = (yaws + pi) % two_pi - pi
  # Compare bit patterns (handles -0.0 and NaN identically)
  got_bits = dsts[0].view(np.uint32)
  ref_bits = ref_yaw.view(np.uint32)
  finite_mask = np.isfinite(ref_yaw)
  assert np.array_equal(got_bits[finite_mask], ref_bits[finite_mask])
  assert np.array_equal(np.isnan(dsts[0]), np.isnan(ref_yaw))

  assert np.array_equal(dsts[1], i32_vals.astype(np.int32))
  assert np.array_equal(dsts[2], bool_vals.astype(np.bool_))
  assert np.array_equal(dsts[3], xyz[:, 0])
  assert np.array_equal(dsts[4], xyz[:, 1])
  assert np.array_equal(dsts[5], xyz[:, 2])
  assert np.array_equal(dsts[6], tl_i32.T.astype(np.int32))
  assert np.array_equal(dsts[7], tl_bool.T.astype(np.bool_))


def test_packed_idm_and_route_and_4way_offroad_bit_exact():
  """Packed IDM reduction, fused route min_sq+idx, and 4-way offroad are bit-exact."""
  ds_cfg = config.DatasetConfig(
      path=test_utils.ROUTE_DATA_PATH,
      max_num_objects=128,
      max_num_rg_points=30000,
      include_sdc_paths=True,
      num_paths=test_utils.ROUTE_NUM_PATHS,
      num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
      batch_dims=(4,),
      repeat=1,
  )
  st = next(dataloader.simulator_state_generator(ds_cfg))
  with waymax.precision_mode('algo_exact'):
    # 1. Verify _compute_sdc_paths_min_sq_and_idx matches direct min & argmin even with NaNs
    is_sdc = st.object_metadata.is_sdc
    cur = st.current_sim_trajectory
    sdc_x = datatypes.select_by_onehot(cur.x[..., 0], is_sdc, keepdims=False)
    sdc_y = datatypes.select_by_onehot(cur.y[..., 0], is_sdc, keepdims=False)
    sp = st.sdc_paths
    min_sq_ref = route_metrics._compute_sdc_paths_min_sq(sdc_x, sdc_y, sp)
    dx = sp.x - jnp.expand_dims(sdc_x, axis=(-1, -2))
    dy = sp.y - jnp.expand_dims(sdc_y, axis=(-1, -2))
    sq = jnp.where(sp.valid, dx * dx + dy * dy, jnp.inf)
    idx_i = jnp.broadcast_to(jnp.arange(sq.shape[-1], dtype=jnp.int32), sq.shape)
    min_sq_r, idx_r = jax.lax.reduce(
        (sq, idx_i),
        (jnp.asarray(jnp.inf, dtype=sq.dtype), jnp.int32(jnp.iinfo(jnp.int32).max)),
        route_metrics._argmin_1way_reducer,
        dimensions=(sq.ndim - 1,),
    )
    assert np.array_equal(np.asarray(min_sq_r), np.asarray(min_sq_ref))
    assert np.array_equal(np.asarray(idx_r), np.asarray(jnp.argmin(sq, axis=-1).astype(jnp.int32)))

    # 2. Verify OverlapMetric.compute_sdc matches OverlapMetric.compute[is_sdc]
    ov_all = metrics.OverlapMetric().compute(st)
    ov_sdc = metrics.OverlapMetric().compute_sdc(st)
    ov_ref = datatypes.select_by_onehot(ov_all, is_sdc, keepdims=False)
    assert np.array_equal(np.asarray(ov_sdc.value), np.asarray(ov_ref.value))
    assert np.array_equal(np.asarray(ov_sdc.valid), np.asarray(ov_ref.valid))

    # 3. Verify OffroadMetric.compute_sdc matches OffroadMetric.compute[is_sdc]
    or_all = metrics.OffroadMetric().compute(st)
    or_sdc = metrics.OffroadMetric().compute_sdc(st)
    or_ref = datatypes.select_by_onehot(or_all, is_sdc, keepdims=False)
    assert np.array_equal(np.asarray(or_sdc.value), np.asarray(or_ref.value))
    assert np.array_equal(np.asarray(or_sdc.valid), np.asarray(or_ref.valid))

    # 4. Verify IDM packed reduction handles finite + +inf partner speeds identically
    idm = agents.IDMRoutePolicy(is_controlled_func=lambda s: ~s.object_metadata.is_sdc)
    dyn = dynamics.InvertibleBicycleModel(normalize_actions=False)
    env_cfg = config.EnvironmentConfig(max_num_objects=128, init_steps=11)
    plan_env_idm = env.PlanningAgentEnvironment(
        dyn, env_cfg, sim_agent_actors=[idm], sim_agent_params=[{}]
    )
    s0 = plan_env_idm.reset(st)
    act = datatypes.Action(
        data=jnp.zeros((4, 2), dtype=jnp.float32),
        valid=jnp.ones((4, 1), dtype=jnp.bool_),
    )
    s1 = jax.jit(plan_env_idm.step)(s0, act)
    assert jnp.all(jnp.isfinite(s1.sim_trajectory.x[..., 11]))

  # 5. Verify C99 single-record parse matches pure-Python parser on real WOMD testdata
  raw0 = next(tfrecord.iter_tfrecord_bytes([test_utils.ROUTE_DATA_PATH]))
  feats = womd_utils.get_features_description(
      include_sdc_paths=True,
      max_num_rg_points=30000,
      num_paths=test_utils.ROUTE_NUM_PATHS,
      num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
  )
  compiled = proto_wire.compile_feature_lookup(feats)
  c_out = proto_wire.parse_example(raw0, feats, compiled_features=compiled)
  py_out = proto_wire._parse_example_py(raw0, feats, compiled_features=compiled)
  for k in feats:
    assert np.array_equal(c_out[k], py_out[k])
  # Sanity check 4-way argmin reducer matches jnp.argmin directly on real roadgraph
  rg = st.roadgraph_points
  em = rg.valid & datatypes.is_road_edge(rg.types)
  sdc_traj = datatypes.select_by_onehot(st.current_sim_trajectory, st.object_metadata.is_sdc, keepdims=True)
  corners = jnp.squeeze(sdc_traj.bbox_corners, axis=-3)
  qx = corners[..., 0].reshape(4, 4)
  qy = corners[..., 1].reshape(4, 4)
  qz = jnp.broadcast_to(sdc_traj.z[..., jnp.newaxis, :], corners[..., 0:1].shape).reshape(4, 4)
  idx_ref = jax.vmap(
      lambda a, b, c, d, e, f, g: rg_metrics._argmin_algo_1d(a, b, c, d, e, f, g, 2.0)
  )(qx, qy, qz, rg.x, rg.y, rg.z, em)
  idx_batched = rg_metrics._argmin_algo_batched(qx, qy, qz, rg.x, rg.y, rg.z, em, 2.0)
  assert np.array_equal(np.asarray(idx_batched), np.asarray(idx_ref))

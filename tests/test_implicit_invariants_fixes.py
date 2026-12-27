# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests covering implicit-invariant fixes CE-1..CE-39 + INV-01."""

from __future__ import annotations

import gc
import math
import struct
import subprocess
import sys
import weakref

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from waymax import agents, config, datatypes, dynamics, env, mode
from waymax.dataloader import _proto_wire_c, dataloader_utils, proto_wire
from waymax.env import base_environment, session
from waymax.env.wrappers import dm_env_wrapper
from waymax.metrics import comfort as comfort_mod
from waymax.metrics import overlap as overlap_mod
from waymax.metrics import roadgraph as rg_metrics
from waymax.metrics import route as route_metrics
from waymax.utils import geometry
from waymax.visualization import viz


def _make_min_state(
    *,
    num_objects: int = 2,
    num_timesteps: int = 12,
    num_rg: int = 8,
    num_paths: int = 2,
    num_path_pts: int = 8,
    timestep: int = 10,
    is_sdc: np.ndarray | None = None,
) -> datatypes.SimulatorState:
  t_arr = np.arange(num_timesteps, dtype=np.float32) * 0.1
  x = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  y = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  z = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  vx = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  vy = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  yaw = np.zeros((num_objects, num_timesteps), dtype=np.float32)
  for i in range(num_objects):
    x[i] = 10.0 * i + 2.0 * t_arr
    vx[i] = 2.0
  traj = datatypes.Trajectory(
      x=jnp.asarray(x),
      y=jnp.asarray(y),
      z=jnp.asarray(z),
      vel_x=jnp.asarray(vx),
      vel_y=jnp.asarray(vy),
      yaw=jnp.asarray(yaw),
      valid=jnp.ones((num_objects, num_timesteps), dtype=jnp.bool_),
      timestamp_micros=jnp.broadcast_to(
          (jnp.arange(num_timesteps, dtype=jnp.int32) * 100_000)[None, :],
          (num_objects, num_timesteps),
      ),
      length=jnp.full((num_objects, num_timesteps), 4.0, dtype=jnp.float32),
      width=jnp.full((num_objects, num_timesteps), 2.0, dtype=jnp.float32),
      height=jnp.full((num_objects, num_timesteps), 1.5, dtype=jnp.float32),
  )
  sdc_mask = (
      np.asarray(is_sdc, dtype=np.bool_)
      if is_sdc is not None
      else np.array([i == 0 for i in range(num_objects)], dtype=np.bool_)
  )
  meta = datatypes.ObjectMetadata(
      ids=jnp.arange(num_objects, dtype=jnp.int32),
      object_types=jnp.ones((num_objects,), dtype=jnp.int32),
      is_sdc=jnp.asarray(sdc_mask),
      is_modeled=jnp.ones((num_objects,), dtype=jnp.bool_),
      is_valid=jnp.ones((num_objects,), dtype=jnp.bool_),
      objects_of_interest=jnp.zeros((num_objects,), dtype=jnp.bool_),
      is_controlled=jnp.asarray(sdc_mask),
  )
  rg = datatypes.RoadgraphPoints(
      x=jnp.linspace(0.0, 20.0, num_rg, dtype=jnp.float32),
      y=jnp.full((num_rg,), 5.0, dtype=jnp.float32),
      z=jnp.zeros((num_rg,), dtype=jnp.float32),
      dir_x=jnp.ones((num_rg,), dtype=jnp.float32),
      dir_y=jnp.zeros((num_rg,), dtype=jnp.float32),
      dir_z=jnp.zeros((num_rg,), dtype=jnp.float32),
      types=jnp.full((num_rg,), datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, dtype=jnp.int32),
      ids=jnp.ones((num_rg,), dtype=jnp.int32),
      valid=jnp.ones((num_rg,), dtype=jnp.bool_),
  )
  tl = datatypes.TrafficLights(
      x=jnp.zeros((1, num_timesteps), dtype=jnp.float32),
      y=jnp.zeros((1, num_timesteps), dtype=jnp.float32),
      z=jnp.zeros((1, num_timesteps), dtype=jnp.float32),
      state=jnp.zeros((1, num_timesteps), dtype=jnp.int32),
      lane_ids=jnp.zeros((1, num_timesteps), dtype=jnp.int32),
      valid=jnp.zeros((1, num_timesteps), dtype=jnp.bool_),
  )
  px = jnp.broadcast_to(jnp.linspace(0.0, 20.0, num_path_pts, dtype=jnp.float32)[None, :], (num_paths, num_path_pts))
  py = jnp.stack([jnp.full((num_path_pts,), 10.0 * p, dtype=jnp.float32) for p in range(num_paths)], axis=0)
  sp = datatypes.Paths(
      x=px,
      y=py,
      z=jnp.zeros((num_paths, num_path_pts), dtype=jnp.float32),
      ids=jnp.ones((num_paths, num_path_pts), dtype=jnp.int32),
      valid=jnp.ones((num_paths, num_path_pts), dtype=jnp.bool_),
      arc_length=px,
      on_route=jnp.array([[p == 0] for p in range(num_paths)], dtype=jnp.bool_),
  )
  return datatypes.SimulatorState(
      sim_trajectory=traj,
      log_trajectory=traj,
      log_traffic_light=tl,
      object_metadata=meta,
      timestep=jnp.int32(timestep),
      roadgraph_points=rg,
      sdc_paths=sp,
  )


def _varint(val: int) -> bytes:
  val &= (1 << 64) - 1
  out = bytearray()
  while True:
    b = val & 0x7F
    val >>= 7
    if val:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


def _tfrecord_frame(payload: bytes) -> bytes:
  """Wrap payload in an unverified-CRC TFRecord frame (waymaxFX ignores CRCs)."""
  return struct.pack("<QI", len(payload), 0) + payload + struct.pack("<I", 0)


# ---------------------------------------------------------------------------
# CE-1, CE-2, CE-3: Polyline / road-edge projection math_exact fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), 2e38])
def test_ce01_invalid_neighbor_no_nan_poisoning(bad_val: float):
  px = jnp.array([[1.0, bad_val]], dtype=jnp.float32)
  py = jnp.array([[0.0, 0.0]], dtype=jnp.float32)
  pv = jnp.array([[True, False]], dtype=jnp.bool_)
  qx = jnp.array([0.0], dtype=jnp.float32)
  qy = jnp.array([0.0], dtype=jnp.float32)

  sq_proj, idx, _, _ = geometry._project_point_to_polyline_xy(qx, qy, px, py, pv)
  sq_min = geometry._polyline_min_sq_xy(qx, qy, px, py, pv)
  assert float(sq_proj[0]) == pytest.approx(1.0)
  assert int(idx[0]) == 0
  assert float(sq_min[0]) == pytest.approx(1.0)

  rg = datatypes.RoadgraphPoints(
      x=jnp.array([1.0, bad_val], dtype=jnp.float32),
      y=jnp.array([0.0, 0.0], dtype=jnp.float32),
      z=jnp.array([0.0, 0.0], dtype=jnp.float32),
      dir_x=jnp.array([0.0, 0.0], dtype=jnp.float32),
      dir_y=jnp.array([1.0, 1.0], dtype=jnp.float32),
      dir_z=jnp.array([0.0, 0.0], dtype=jnp.float32),
      types=jnp.array([15, 15], dtype=jnp.int32),
      ids=jnp.array([1, 1], dtype=jnp.int32),
      valid=jnp.array([True, False], dtype=jnp.bool_),
  )
  with mode.precision_mode("math_exact"):
    sd = rg_metrics.compute_signed_distance_to_nearest_road_edge_point(
        jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32),
        rg,
    )
    assert np.isfinite(float(sd[0]))
    assert float(sd[0]) == pytest.approx(-1.0)


def test_ce02_segment_eps_parity_jax_vs_cpu():
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=2, num_paths=1, num_path_pts=2, timestep=10)
  # Segment of length 1e-4 (len_sq = 1e-8), sitting between old 1e-10 and 1e-6.
  rg = datatypes.RoadgraphPoints(
      x=jnp.array([1.0, 1.0], dtype=jnp.float32),
      y=jnp.array([0.0, -1e-4], dtype=jnp.float32),
      z=jnp.zeros((2,), dtype=jnp.float32),
      dir_x=jnp.array([0.0, 0.0], dtype=jnp.float32),
      dir_y=jnp.array([1.0, 1.0], dtype=jnp.float32),
      dir_z=jnp.zeros((2,), dtype=jnp.float32),
      types=jnp.array([15, 15], dtype=jnp.int32),
      ids=jnp.array([1, 1], dtype=jnp.int32),
      valid=jnp.array([True, True], dtype=jnp.bool_),
  )
  zero_traj = st.log_trajectory.replace(
      x=jnp.zeros((1, 12), dtype=jnp.float32),
      y=jnp.zeros((1, 12), dtype=jnp.float32),
      vel_x=jnp.zeros((1, 12), dtype=jnp.float32),
      length=jnp.full((1, 12), 0.1, dtype=jnp.float32),
      width=jnp.full((1, 12), 0.1, dtype=jnp.float32),
  )
  st = st.replace(sim_trajectory=zero_traj, log_trajectory=zero_traj, roadgraph_points=rg)
  with mode.precision_mode("math_exact"):
    jax_off = float(rg_metrics.OffroadMetric().compute(st).value[0])
    cpu_m = env.evaluate_rollout_metrics(
        jax.tree.map(lambda a: a[None, ...], st),
        env=None,
        metrics_to_run=("offroad",),
    )
    cpu_off = float(cpu_m["offroad"].value[0, 10])
    assert cpu_off == jax_off


def test_ce03_final_isolated_nan_and_empty_polyline():
  # num_pts == 0 no longer crashes.
  empty = jnp.zeros((1, 0), dtype=jnp.float32)
  empty_v = jnp.zeros((1, 0), dtype=jnp.bool_)
  sq, idx, t_val, is_seg = geometry._project_point_to_polyline_xy(
      jnp.array([0.0], dtype=jnp.float32),
      jnp.array([0.0], dtype=jnp.float32),
      empty,
      empty,
      empty_v,
  )
  assert math.isinf(float(sq[0])) and int(idx[0]) == 0 and float(t_val[0]) == 0.0 and not bool(is_seg[0])

  # Final isolated NaN matches _polyline_min_sq_xy (propagates NaN).
  px = jnp.array([[5.0, 6.0, float("nan")]], dtype=jnp.float32)
  py = jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32)
  pv = jnp.array([[True, False, True]], dtype=jnp.bool_)
  pid = jnp.array([[1, 1, 2]], dtype=jnp.int32)
  sq_p, _, _, _ = geometry._project_point_to_polyline_xy(
      jnp.array([0.0], dtype=jnp.float32),
      jnp.array([0.0], dtype=jnp.float32),
      px,
      py,
      pv,
      pid,
  )
  sq_m = geometry._polyline_min_sq_xy(
      jnp.array([0.0], dtype=jnp.float32),
      jnp.array([0.0], dtype=jnp.float32),
      px,
      py,
      pv,
      pid,
  )
  assert math.isnan(float(sq_p[0])) and math.isnan(float(sq_m[0]))


# ---------------------------------------------------------------------------
# CE-4, CE-5, CE-6, CE-25, INV-01: CPU spatial grid / argmin / pruning fixes
# ---------------------------------------------------------------------------


def test_ce04_topk_large_radius_no_int32_ub():
  p_n = 512
  rx = np.concatenate([
      np.full(100, -2e11, dtype=np.float32),
      np.zeros(300, dtype=np.float32),
      np.full(100, 200.0, dtype=np.float32),
      np.full(12, -1e12, dtype=np.float32),
  ])
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=p_n, timestep=10)
  rg = st.roadgraph_points.replace(
      x=jnp.asarray(rx),
      y=jnp.zeros((p_n,), dtype=jnp.float32),
      z=jnp.zeros((p_n,), dtype=jnp.float32),
      valid=jnp.ones((p_n,), dtype=jnp.bool_),
  )
  st = st.replace(roadgraph_points=rg)
  cfg = config.EnvironmentConfig(
      max_num_objects=1,
      metrics=config.MetricsConfig(metrics_to_run=("offroad",)),
      init_steps=11,
  )
  pae = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
  sess = session.ClosedLoopSession(pae)
  sess.reset(st)
  _ = sess.roadgraph_topk(400, ref_xy=jnp.array([-1.05e11, 0.0], dtype=jnp.float32))
  got = sess.roadgraph_topk(400, ref_xy=jnp.array([-0.8e11, 0.0], dtype=jnp.float32))
  ref = datatypes.filter_topk_roadgraph_points(rg, jnp.array([-0.8e11, 0.0], dtype=jnp.float32), topk=400)
  assert int(np.sum(np.asarray(got.x) == 200.0)) == int(np.sum(np.asarray(ref.x) == 200.0)) == 100


def test_ce05_far_rz_nan_segment_not_pruned():
  p_n = 302
  rx = np.full(p_n, 1.0, dtype=np.float32)
  ry = np.linspace(-2.0, 2.0, p_n, dtype=np.float32)
  rz = np.zeros(p_n, dtype=np.float32)
  rids = np.arange(p_n, dtype=np.int32)
  rx[300], rx[301] = 200.0, 201.0
  ry[300], ry[301] = 0.0, 0.0
  rz[301] = np.float32(np.nan)
  rids[300], rids[301] = 9999, 9999
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=p_n, timestep=10)
  zero_traj = st.log_trajectory.replace(
      x=jnp.zeros((1, 12), dtype=jnp.float32),
      y=jnp.zeros((1, 12), dtype=jnp.float32),
      vel_x=jnp.zeros((1, 12), dtype=jnp.float32),
  )
  rg = datatypes.RoadgraphPoints(
      x=jnp.asarray(rx),
      y=jnp.asarray(ry),
      z=jnp.asarray(rz),
      dir_x=jnp.zeros((p_n,), dtype=jnp.float32),
      dir_y=jnp.full((p_n,), -1.0, dtype=jnp.float32),
      dir_z=jnp.zeros((p_n,), dtype=jnp.float32),
      types=jnp.full((p_n,), 15, dtype=jnp.int32),
      ids=jnp.asarray(rids),
      valid=jnp.ones((p_n,), dtype=jnp.bool_),
  )
  st = st.replace(sim_trajectory=zero_traj, log_trajectory=zero_traj, roadgraph_points=rg)
  with mode.precision_mode("math_exact"):
    jax_off = float(rg_metrics.OffroadMetric().compute(st).value[0])
    cpu_m = env.evaluate_rollout_metrics(
        jax.tree.map(lambda a: a[None, ...], st),
        env=None,
        metrics_to_run=("offroad",),
    )
    assert float(cpu_m["offroad"].value[0, 10]) == jax_off


def test_ce06_all_inf_argmin_selects_index_0():
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=2, timestep=10)
  far_traj = st.log_trajectory.replace(
      x=jnp.full((1, 12), -1e20, dtype=jnp.float32),
      y=jnp.zeros((1, 12), dtype=jnp.float32),
  )
  rg = datatypes.RoadgraphPoints(
      x=jnp.array([0.0, 0.0], dtype=jnp.float32),
      y=jnp.array([0.0, 0.0], dtype=jnp.float32),
      z=jnp.zeros((2,), dtype=jnp.float32),
      dir_x=jnp.zeros((2,), dtype=jnp.float32),
      dir_y=jnp.array([-1.0, 1.0], dtype=jnp.float32),
      dir_z=jnp.zeros((2,), dtype=jnp.float32),
      types=jnp.array([15, 15], dtype=jnp.int32),
      ids=jnp.array([1, 2], dtype=jnp.int32),
      valid=jnp.array([False, True], dtype=jnp.bool_),
  )
  st = st.replace(sim_trajectory=far_traj, log_trajectory=far_traj, roadgraph_points=rg)
  with mode.precision_mode("algo_exact"):
    jax_off = float(rg_metrics.OffroadMetric().compute(st).value[0])
    cpu_m = env.evaluate_rollout_metrics(
        jax.tree.map(lambda a: a[None, ...], st),
        env=None,
        metrics_to_run=("offroad",),
    )
    assert float(cpu_m["offroad"].value[0, 10]) == jax_off


def test_ce25_path_order_and_grid_origin_invariance_at_huge_coords():
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=8, num_paths=2, num_path_pts=2, timestep=10)
  tr = st.log_trajectory.replace(x=jnp.full((1, 12), 3e19, dtype=jnp.float32), y=jnp.zeros((1, 12), dtype=jnp.float32))
  sp_a = datatypes.Paths(
      x=jnp.array([[0.0, 10.0], [1e19, 1e19]], dtype=jnp.float32),
      y=jnp.array([[0.0, 0.0], [0.0, 1e13]], dtype=jnp.float32),
      z=jnp.zeros((2, 2), dtype=jnp.float32),
      ids=jnp.array([[1, 1], [2, 2]], dtype=jnp.int32),
      valid=jnp.ones((2, 2), dtype=jnp.bool_),
      arc_length=jnp.array([[0.0, 10.0], [0.0, 1e13]], dtype=jnp.float32),
      on_route=jnp.array([[True], [True]], dtype=jnp.bool_),
  )
  sp_b = jax.tree.map(lambda a: a[::-1], sp_a)
  st_a = jax.tree.map(lambda a: a[None, ...], st.replace(sim_trajectory=tr, log_trajectory=tr, sdc_paths=sp_a))
  st_b = jax.tree.map(lambda a: a[None, ...], st.replace(sim_trajectory=tr, log_trajectory=tr, sdc_paths=sp_b))
  with mode.precision_mode("math_exact"):
    ma = env.evaluate_rollout_metrics(st_a, env=None, metrics_to_run=("sdc_off_route", "sdc_wrongway"))
    mb = env.evaluate_rollout_metrics(st_b, env=None, metrics_to_run=("sdc_off_route", "sdc_wrongway"))
    np.testing.assert_allclose(np.asarray(ma["sdc_off_route"].value), np.asarray(mb["sdc_off_route"].value))
    np.testing.assert_allclose(np.asarray(ma["sdc_wrongway"].value), np.asarray(mb["sdc_wrongway"].value))


# ---------------------------------------------------------------------------
# CE-7, CE-9..CE-17, CE-24, CE-26, CE-28..CE-32, CE-35..CE-39
# ---------------------------------------------------------------------------


def test_ce07_overlap_compute_matches_compute_sdc_at_utm_1e6():
  st = _make_min_state(num_objects=2, num_timesteps=12, timestep=10)
  yaw = np.deg2rad(17.0)
  c, s = np.cos(yaw), np.sin(yaw)
  gap = 4.0 - 0.0440
  x0, y0 = 1e6, 1e6
  tr = st.sim_trajectory.replace(
      x=jnp.array([[x0] * 12, [x0 + gap * c] * 12], dtype=jnp.float32),
      y=jnp.array([[y0] * 12, [y0 + gap * s] * 12], dtype=jnp.float32),
      yaw=jnp.full((2, 12), yaw, dtype=jnp.float32),
  )
  st = st.replace(sim_trajectory=tr, log_trajectory=tr)
  for pm in ("algo_exact", "math_exact"):
    with mode.precision_mode(pm):
      m_all = float(overlap_mod.OverlapMetric().compute(st).value[0])
      m_sdc = float(overlap_mod.OverlapMetric().compute_sdc(st).value)
      assert m_all == m_sdc


def test_ce09_planning_agent_dynamics_forward_multi_object():
  st = _make_min_state(num_objects=3, num_timesteps=12, timestep=10)
  pad = env.planning_agent_types.PlanningAgentDynamics(dynamics.DeltaGlobal())
  act = datatypes.Action(
      data=jnp.zeros((3,), dtype=jnp.float32),
      valid=jnp.ones((1,), dtype=jnp.bool_),
  )
  upd = pad.forward(act, st.sim_trajectory, st.log_trajectory, st.object_metadata.is_sdc, st.timestep)
  assert upd.shape == (3, 12)


def test_ce10_idm_policy_tiling_parity_with_nan_speed_partner():
  st = _make_min_state(num_objects=3, num_timesteps=12, timestep=10)
  tr = st.sim_trajectory.replace(
      x=jnp.array([[0.0] * 12, [5.0] * 12, [5.0] * 12], dtype=jnp.float32),
      y=jnp.zeros((3, 12), dtype=jnp.float32),
      vel_x=jnp.array([[5.0] * 12, [float("nan")] * 12, [5.0] * 12], dtype=jnp.float32),
      vel_y=jnp.zeros((3, 12), dtype=jnp.float32),
      yaw=jnp.zeros((3, 12), dtype=jnp.float32),
  )
  st = st.replace(sim_trajectory=tr, log_trajectory=tr)
  p32 = agents.IDMRoutePolicy(is_controlled_func=lambda s: s.object_metadata.is_sdc, additional_lookahead_points=32)
  p33 = agents.IDMRoutePolicy(is_controlled_func=lambda s: s.object_metadata.is_sdc, additional_lookahead_points=33)
  a32 = float(p32.select_action({}, st, None, None).action.data[0, 0])
  a33 = float(p33.select_action({}, st, None, None).action.data[0, 0])
  assert a32 == pytest.approx(a33, abs=1e-4)


def test_ce11_multi_sdc_parity():
  st = _make_min_state(num_objects=2, num_timesteps=12, timestep=10, is_sdc=np.array([True, True]))
  sim_x = st.log_trajectory.x.at[0].add(3.0).at[1].add(7.0)
  st = st.replace(sim_trajectory=st.sim_trajectory.replace(x=sim_x))
  st_b = jax.tree.map(lambda a: a[None, ...], st)
  # Eager and jitted evaluate_rollout_metrics(env=None) must agree with each other
  # AND with PlanningAgentEnvironment.metrics (first-True SDC selection = 3.0).
  pae = env.PlanningAgentEnvironment(
      dynamics.DeltaGlobal(),
      config.EnvironmentConfig(
          max_num_objects=2,
          metrics=config.MetricsConfig(metrics_to_run=("log_divergence",)),
          rewards=config.LinearCombinationRewardConfig(rewards={"log_divergence": -1.0}),
      ),
  )
  eager_m = env.evaluate_rollout_metrics(st_b, env=None, metrics_to_run=("log_divergence",))
  jit_m = jax.jit(
      lambda s: env.evaluate_rollout_metrics(s, env=None, metrics_to_run=("log_divergence",))
  )(st_b)
  pae_m = pae.metrics(st)
  assert float(pae_m["log_divergence"].value) == pytest.approx(3.0, abs=1e-5)
  assert float(eager_m["log_divergence"].value[10, 0]) == pytest.approx(3.0, abs=1e-5)
  assert float(jit_m["log_divergence"].value[10, 0]) == pytest.approx(3.0, abs=1e-5)

  # Reward fast-path must match LinearCombinationReward.compute + select_by_onehot
  # on multi-SDC in both eager and jax.jit (-3.0 + -7.0 = -10.0).
  act = datatypes.Action(data=jnp.zeros((3,), dtype=jnp.float32), valid=jnp.ones((1,), dtype=jnp.bool_))
  rew_eager = float(pae.reward(st, act))
  rew_jit = float(jax.jit(pae.reward)(st, act))
  assert rew_eager == pytest.approx(-10.0, abs=1e-5)
  assert rew_jit == pytest.approx(-10.0, abs=1e-5)


def test_ce12_discretizer_shape_mismatch_raises():
  with pytest.raises(ValueError):
    dynamics.Discretizer(
        min_value=jnp.zeros((3,)),
        max_value=jnp.ones((3,)),
        bins=jnp.array([2]),
    )


def test_ce13_delta_global_max_dyaw_and_delta_local_inverse():
  dg = dynamics.DeltaGlobal(max_dx=6.0, max_dy=6.0, max_dyaw=0.5)
  st = _make_min_state(num_objects=1, num_timesteps=12, timestep=10)
  traj_yaw = st.log_trajectory.replace(yaw=st.log_trajectory.yaw.at[0, 11].set(2.0))
  act_g = dg.inverse(traj_yaw, st.object_metadata, jnp.int32(10))
  assert abs(float(act_g.data[0, 2])) <= 0.5 + 1e-6

  dl = dynamics.DeltaLocal(max_dx=6.0, max_dy=1.0, max_dyaw=1.0)
  # Facing +y (yaw=pi/2), moving +5m along +y (forward locally).
  t_loc = st.log_trajectory.replace(
      x=jnp.zeros((1, 12), dtype=jnp.float32),
      y=jnp.zeros((1, 12), dtype=jnp.float32).at[0, 11].set(5.0),
      yaw=jnp.full((1, 12), math.pi / 2.0, dtype=jnp.float32),
  )
  act_l = dl.inverse(t_loc, st.object_metadata, jnp.int32(10))
  assert float(act_l.data[0, 0]) == pytest.approx(5.0, abs=1e-4)
  assert float(act_l.data[0, 1]) == pytest.approx(0.0, abs=1e-4)


def test_ce14_observation_for_obj_and_empty_batch_geometry():
  st = _make_min_state(num_objects=3, num_timesteps=12, num_rg=8, timestep=10)
  obs = datatypes.sdc_observation_from_state(st, roadgraph_top_k=4)
  o0 = obs.for_obj(0)
  assert o0.shape == (1,)
  o0.validate()

  # Empty batch (0, 5) no longer raises ZeroDivisionError.
  pts = jnp.zeros((0, 5, 2), dtype=jnp.float32)
  rmat = geometry.rotation_matrix_2d(jnp.zeros((0,), dtype=jnp.float32))
  rot = geometry.rotate_points(rmat, pts)
  assert rot.shape == (0, 5, 2)
  mat = jnp.zeros((0, 3, 3), dtype=jnp.float32)
  tr = geometry.transform_points(mat, pts)
  assert tr.shape == (0, 5, 2)


def test_ce15_and_ce16_dm_env_reward_action_and_empty_reward_dtype():
  class _ActionInspectEnv(env.PlanningAgentEnvironment):
    def reward(self, state, action):
      assert hasattr(action, "valid") and hasattr(action, "data")
      return super().reward(state, action)

  st = _make_min_state(num_objects=2, num_timesteps=12, timestep=10)
  cfg = config.EnvironmentConfig(
      max_num_objects=2,
      init_steps=10,
      rewards=config.LinearCombinationRewardConfig(rewards={}),
  )
  pae = _ActionInspectEnv(dynamics.DeltaGlobal(), cfg)
  rew = pae.reward(st, datatypes.Action(data=jnp.zeros((3,)), valid=jnp.ones((1,), dtype=jnp.bool_)))
  assert rew.dtype == jnp.float32

  be = env.BaseEnvironment(dynamics.DeltaGlobal(), cfg)
  rew_be = be.reward(st, datatypes.Action(data=jnp.zeros((2, 3)), valid=jnp.ones((2, 1), dtype=jnp.bool_)))
  assert rew_be.dtype == jnp.float32

  wrapped = dm_env_wrapper.DMEnvWrapper(iter([st, st]), pae)
  _ = wrapped.reset()
  ts = wrapped.step(jnp.zeros((3,), dtype=jnp.float32))
  assert np.isfinite(float(ts.reward))


def test_ce17_wrap_yaws_float64_upper_bound():
  # Subprocess with jax_enable_x64=True to avoid mutating global x64 state.
  code = (
      "import jax, numpy as np; jax.config.update('jax_enable_x64', True);"
      "from waymax.utils import geometry;"
      "a = np.nextafter(np.float64(-np.pi), np.float64(-np.inf));"
      "w = float(geometry.wrap_yaws(a));"
      "assert -np.pi <= w < np.pi, f'got {w}'"
  )
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, res.stderr


def test_ce18_and_ce33_corrupt_tfrecord_and_proto_no_hang(tmp_path):
  # CE-18: rlen = 2^64 - 16 must fail cleanly without hanging.
  bad_tfrec = tmp_path / "bad_rlen.tfrecord"
  bad_tfrec.write_bytes(struct.pack("<QII", 0xFFFFFFFFFFFFFFF0, 0, 0))
  code1 = (
      "from waymax.dataloader import _womd_scenario_c\n"
      f"r = _womd_scenario_c.ScenarioReader(['{bad_tfrec}'], 2, 16, 4, 2, 10, 1, 1)\n"
      "try:\n"
      "  r.next_batch_dense()\n"
      "except Exception:\n"
      "  pass\n"
  )
  res1 = subprocess.run([sys.executable, "-c", code1], timeout=5.0, capture_output=True, text=True, check=False)
  assert res1.returncode == 0, res1.stderr

  # CE-33: protobuf length-delimited field with ln = 2^64 - 11 must not hang.
  bad_proto_payload = b"\x7a" + _varint((1 << 64) - 11)
  bad_proto = tmp_path / "bad_proto.tfrecord"
  bad_proto.write_bytes(_tfrecord_frame(bad_proto_payload))
  code2 = (
      "from waymax.dataloader import _womd_scenario_c\n"
      f"r = _womd_scenario_c.ScenarioReader(['{bad_proto}'], 2, 16, 4, 2, 10, 1, 1)\n"
      "try:\n"
      "  r.next_batch_dense()\n"
      "except Exception:\n"
      "  pass\n"
  )
  res2 = subprocess.run([sys.executable, "-c", code2], timeout=5.0, capture_output=True, text=True, check=False)
  assert res2.returncode == 0, res2.stderr


def test_ce21_proto_wire_duplicate_keys_and_split_packed():
  # Build tf.train.Example with duplicate key 'a' ([1.0], then [99.0]) and split packed 'b' ([1.0,2.0] + [3.0,4.0]).
  def _len_field(fnum: int, data: bytes) -> bytes:
    return _varint((fnum << 3) | 2) + _varint(len(data)) + data

  def _float_list_entry(key: str, chunks: list[list[float]]) -> bytes:
    fl_bytes = b"".join(_len_field(1, struct.pack(f"<{len(c)}f", *c)) for c in chunks)
    feat = _len_field(2, fl_bytes)  # Feature.float_list = field 2
    entry = _len_field(1, key.encode()) + _len_field(2, feat)
    return _len_field(1, entry)  # Features.feature = field 1

  features_bytes = (
      _float_list_entry("a", [[1.0]])
      + _float_list_entry("a", [[99.0]])
      + _float_list_entry("b", [[1.0, 2.0], [3.0, 4.0]])
  )
  example_bytes = _len_field(1, features_bytes)  # Example.features = field 1

  spec = {
      "a": proto_wire.FixedLenFeature((1,), np.float32),
      "b": proto_wire.FixedLenFeature((4,), np.float32),
  }
  out_py = proto_wire._parse_example_py(example_bytes, spec)
  assert float(out_py["a"][0]) == pytest.approx(99.0)
  np.testing.assert_allclose(out_py["b"], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

  if _proto_wire_c is not None:
    out_c = proto_wire.parse_example(example_bytes, spec)
    assert float(out_c["a"][0]) == pytest.approx(99.0)
    np.testing.assert_allclose(out_c["b"], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))


def test_ce24_topk_smallest_indices_f16_bf16_zero_tie_parity():
  arr = np.array([np.inf, np.nan, -np.nan, +0.0, -0.0] + [10.0 + i for i in range(300)], dtype=np.float32)
  for dt in (jnp.float16, jnp.bfloat16):
    x = jnp.asarray(arr, dtype=dt)
    k5 = np.asarray(datatypes.roadgraph._topk_smallest_indices(x, 5))
    k256 = np.asarray(datatypes.roadgraph._topk_smallest_indices(x, 256))[:5]
    np.testing.assert_array_equal(k5, k256)


def test_ce26_closed_loop_session_mode_switch_no_stale_cache():
  st = _make_min_state(num_objects=1, num_timesteps=12, num_rg=2, timestep=10)
  rg = datatypes.RoadgraphPoints(
      x=jnp.array([1.0, 1.0], dtype=jnp.float32),
      y=jnp.array([0.0, -1.0], dtype=jnp.float32),
      z=jnp.zeros((2,), dtype=jnp.float32),
      dir_x=jnp.zeros((2,), dtype=jnp.float32),
      dir_y=jnp.array([1.0, 1.0], dtype=jnp.float32),
      dir_z=jnp.zeros((2,), dtype=jnp.float32),
      types=jnp.array([15, 15], dtype=jnp.int32),
      ids=jnp.array([1, 1], dtype=jnp.int32),
      valid=jnp.array([True, True], dtype=jnp.bool_),
  )
  tr = st.log_trajectory.replace(
      x=jnp.zeros((1, 12), dtype=jnp.float32),
      y=jnp.zeros((1, 12), dtype=jnp.float32),
      vel_x=jnp.zeros((1, 12), dtype=jnp.float32),
      length=jnp.full((1, 12), 0.1, dtype=jnp.float32),
      width=jnp.full((1, 12), 0.1, dtype=jnp.float32),
  )
  st = st.replace(sim_trajectory=tr, log_trajectory=tr, roadgraph_points=rg)
  cfg = config.EnvironmentConfig(
      max_num_objects=1,
      init_steps=11,
      metrics=config.MetricsConfig(metrics_to_run=("offroad",)),
  )
  pae = env.PlanningAgentEnvironment(dynamics.InvertibleBicycleModel(), cfg)
  with mode.precision_mode("algo_exact"):
    s1 = session.ClosedLoopSession(pae)
    s1.reset(st)
    assert float(s1.step_metrics()["offroad"].value) == 0.0
  with mode.precision_mode("math_exact"):
    s2 = session.ClosedLoopSession(pae)
    s2.reset(st)
    assert float(s2.step_metrics()["offroad"].value) == 1.0


def test_ce28_closed_loop_session_base_env_raw_action():
  st = _make_min_state(num_objects=2, num_timesteps=12, timestep=10)
  cfg = config.EnvironmentConfig(
      max_num_objects=2,
      init_steps=10,
      metrics=config.MetricsConfig(metrics_to_run=("log_divergence",)),
  )
  be = env.BaseEnvironment(dynamics.DeltaGlobal(), cfg)
  sess = session.ClosedLoopSession(be)
  sess.reset(st)
  next_st = sess.step(np.zeros((2, 3), dtype=np.float32))
  assert int(next_st.timestep) == 10


def test_ce29_and_ce30_no_memory_leaks():
  class _Box:
    def __init__(self, bias: float = 1.0) -> None:
      self.bias = bias

    @mode.mode_aware_jit
    def f(self, x):
      return x + self.bias

    @mode.mode_aware_jit(static_argnums=(1, -1))
    def scale(self, k: int, x: jax.Array, add_bias: bool) -> jax.Array:
      return x * k + (self.bias if add_bias else 0.0)

    @mode.mode_aware_jit(static_argnames=('add_bias',))
    def scale_kw(self, x: jax.Array, add_bias: bool = False) -> jax.Array:
      return x + (self.bias if add_bias else 0.0)

  # Temporary / chained instances and static_argnums=(-1,) / static_argnames must work.
  assert float(_Box(2.5).f(jnp.array(1.0))) == pytest.approx(3.5)
  assert float(_Box(2.5).scale(3, jnp.array(2.0), True)) == pytest.approx(8.5)
  assert float(_Box(2.5).scale_kw(jnp.array(2.0), True)) == pytest.approx(4.5)

  # Detached bound method must keep its instance alive until the bound method drops.
  tmp = _Box(4.0)
  tmp_ref = weakref.ref(tmp)
  fn = tmp.f
  del tmp
  gc.collect()
  assert float(fn(jnp.array(1.0))) == pytest.approx(5.0)
  del fn
  gc.collect()
  assert tmp_ref() is None

  # Instances whose bound methods are no longer held must be garbage-collected.
  refs = []
  for _ in range(4):
    obj = _Box()
    refs.append(weakref.ref(obj))
    _ = obj.f(jnp.array(1.0))
    del obj
  gc.collect()
  assert all(r() is None for r in refs)

  class _Sentinel:
    pass

  sent = _Sentinel()
  sent_ref = weakref.ref(sent)
  actor = agents.create_constant_speed_actor(
      dynamics_model=dynamics.DeltaGlobal(),
      is_controlled_func=lambda s, _s=sent: s.object_metadata.is_sdc,
      speed=1.0,
  )
  del sent
  del actor
  gc.collect()
  assert sent_ref() is None


def test_ce31_masked_mean_all_axes():
  x = jnp.array([[1.0, 10.0], [3.0, 30.0]], dtype=jnp.float32)
  v = jnp.ones((2, 2), dtype=jnp.bool_)
  out0 = datatypes.operations.masked_mean(x, v, axis=0)
  np.testing.assert_allclose(np.asarray(out0), np.array([[2.0, 20.0], [2.0, 20.0]], dtype=np.float32))
  x34 = jnp.ones((3, 4), dtype=jnp.float32)
  out34 = datatypes.operations.masked_mean(x34, jnp.ones((3, 4), dtype=jnp.bool_), axis=0)
  assert out34.shape == (3, 4)


def test_ce32_control_mask_non_sdc_and_state_validate_sdc_paths():
  st = _make_min_state(num_objects=3, num_timesteps=12, timestep=10)
  mask = datatypes.get_control_mask(st.object_metadata, config.ObjectType.NON_SDC)
  np.testing.assert_array_equal(np.asarray(mask), np.array([False, True, True]))

  bad_sp = jax.tree.map(lambda a: jnp.broadcast_to(a[None, ...], (2, *a.shape)), st.sdc_paths)
  bad_st = st.replace(sdc_paths=bad_sp)
  with pytest.raises(AssertionError):
    bad_st.validate()


def test_ce35_shuffle_seed_zero_and_at_in_parent_dir(tmp_path):
  ds = dataloader_utils.tf_examples_dataset(
      path=["a", "b", "c", "d", "e"],
      data_format=config.DataFormat.TFRECORD,
      preprocess_fn=lambda x: x,
      shuffle_seed=0,
  )
  assert ds._files != ["a", "b", "c", "d", "e"]

  parent = tmp_path / "dir@home"
  parent.mkdir()
  f = parent / "shard.tfrecord"
  f.write_bytes(b"")
  assert dataloader_utils.generate_sharded_filenames(str(f)) == [str(f)]


def test_ce36_visualization_defaults_and_center_agent():
  st = _make_min_state(num_objects=2, num_timesteps=12, timestep=10)
  img = viz.plot_simulator_state(st, viz_config={"center_agent_idx": 1})
  assert img.ndim == 3 and img.shape[2] == 3


def test_ce37_and_ce38_empty_paths_and_boundary_timesteps():
  st = _make_min_state(num_objects=2, num_timesteps=12, num_paths=2, num_path_pts=0, timestep=10)
  msq, _ = route_metrics._compute_sdc_paths_min_sq_and_idx(
      jnp.array(0.0, dtype=jnp.float32),
      jnp.array(0.0, dtype=jnp.float32),
      st.sdc_paths,
  )
  assert msq.shape == (2,) and bool(jnp.all(jnp.isinf(msq)))

  # CE-38: KinematicsInfeasibilityMetric at timestep=0 -> valid=False.
  st0 = _make_min_state(num_objects=2, num_timesteps=12, timestep=0)
  kin = comfort_mod.KinematicsInfeasibilityMetric().compute(st0)
  assert not bool(jnp.any(kin.valid))

  # CE-38: BaseEnvironment._get_control_mask with init_steps=0.
  cfg0 = config.EnvironmentConfig(
      max_num_objects=2,
      init_steps=0,
      controlled_object=config.ObjectType.VALID,
      allow_new_objects_after_warmup=False,
  )
  assert not bool(jnp.any(base_environment._get_control_mask(st0, cfg0)))


def test_ce39_config_mutable_default_and_fork_safety():
  c1 = config.EnvironmentConfig()
  c2 = config.EnvironmentConfig()
  assert c1.rewards.rewards is not c2.rewards.rewards

  # CpuThreadPool must not deadlock in child process after os.fork() even when
  # worker threads have already executed parallel_for in the parent process.
  code = (
      "import os\n"
      "os.environ['JAX_PLATFORMS'] = 'cpu'\n"
      "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
      "import jax, jax.numpy as jnp, numpy as np\n"
      "from waymax import _cpu_eval_c, config, datatypes, dynamics, env\n"
      "_cpu_eval_c.set_num_threads(2)\n"
      "B, N, T, P = 4, 2, 12, 8\n"
      "z = jnp.zeros((B, N, T), dtype=jnp.float32)\n"
      "o = jnp.ones((B, N, T), dtype=jnp.float32)\n"
      "tr = datatypes.Trajectory(\n"
      "    x=z, y=z, z=z, vel_x=o, vel_y=z, yaw=z,\n"
      "    valid=jnp.ones((B, N, T), dtype=jnp.bool_),\n"
      "    timestamp_micros=jnp.zeros((B, N, T), dtype=jnp.int32),\n"
      "    length=jnp.full((B, N, T), 4.0, dtype=jnp.float32),\n"
      "    width=jnp.full((B, N, T), 2.0, dtype=jnp.float32),\n"
      "    height=jnp.full((B, N, T), 1.5, dtype=jnp.float32),\n"
      ")\n"
      "is_sdc = np.zeros((B, N), dtype=bool); is_sdc[:, 0] = True\n"
      "meta = datatypes.ObjectMetadata(\n"
      "    ids=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N)),\n"
      "    object_types=jnp.ones((B, N), dtype=jnp.int32),\n"
      "    is_sdc=jnp.asarray(is_sdc), is_modeled=jnp.asarray(is_sdc),\n"
      "    is_valid=jnp.ones((B, N), dtype=jnp.bool_),\n"
      "    objects_of_interest=jnp.zeros((B, N), dtype=jnp.bool_),\n"
      "    is_controlled=jnp.asarray(is_sdc),\n"
      ")\n"
      "rg = datatypes.RoadgraphPoints(\n"
      "    x=jnp.broadcast_to(jnp.linspace(0.0, 10.0, P, dtype=jnp.float32), (B, P)),\n"
      "    y=jnp.zeros((B, P), dtype=jnp.float32), z=jnp.zeros((B, P), dtype=jnp.float32),\n"
      "    dir_x=jnp.ones((B, P), dtype=jnp.float32), dir_y=jnp.zeros((B, P), dtype=jnp.float32),\n"
      "    dir_z=jnp.zeros((B, P), dtype=jnp.float32), types=jnp.full((B, P), 15, dtype=jnp.int32),\n"
      "    ids=jnp.ones((B, P), dtype=jnp.int32), valid=jnp.ones((B, P), dtype=jnp.bool_),\n"
      ")\n"
      "tl = datatypes.TrafficLights(\n"
      "    x=jnp.zeros((B, 1, T), dtype=jnp.float32), y=jnp.zeros((B, 1, T), dtype=jnp.float32),\n"
      "    z=jnp.zeros((B, 1, T), dtype=jnp.float32), state=jnp.zeros((B, 1, T), dtype=jnp.int32),\n"
      "    lane_ids=jnp.zeros((B, 1, T), dtype=jnp.int32), valid=jnp.zeros((B, 1, T), dtype=jnp.bool_),\n"
      ")\n"
      "st = datatypes.SimulatorState(\n"
      "    sim_trajectory=tr, log_trajectory=tr, log_traffic_light=tl,\n"
      "    object_metadata=meta, timestep=jnp.full((B,), 10, dtype=jnp.int32),\n"
      "    roadgraph_points=rg,\n"
      ")\n"
      "m_parent = env.evaluate_rollout_metrics(st, env=None, metrics_to_run=('offroad', 'log_divergence'))\n"
      "assert m_parent['offroad'].value.shape == (11, B)\n"
      "pid = os.fork()\n"
      "if pid == 0:\n"
      "  m_child = env.evaluate_rollout_metrics(st, env=None, metrics_to_run=('offroad', 'log_divergence'))\n"
      "  assert m_child['offroad'].value.shape == (11, B)\n"
      "  os._exit(0)\n"
      "_, status = os.waitpid(pid, 0)\n"
      "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0\n"
  )
  res = subprocess.run([sys.executable, "-c", code], timeout=20.0, capture_output=True, text=True, check=False)
  assert res.returncode == 0, res.stderr


def test_proto_wire_skips_unknown_fields_in_lists():
  import struct

  def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
      b = n & 0x7F
      n >>= 7
      if n:
        out.append(b | 0x80)
      else:
        out.append(b)
        break
    return bytes(out)

  def _ld(field_num: int, payload: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload

  # FloatList containing an unknown field #2 (wire type 2) + real field #1 (packed float32).
  unknown_f2 = _ld(2, b"\x00\x00\x80\x3f")
  fl_payload = unknown_f2 + _ld(1, struct.pack("<2f", 1.5, 2.5)) + unknown_f2
  feat_fl = _ld(2, fl_payload)
  entry_fl = _ld(1, b"f") + _ld(2, feat_fl)

  # Int64List containing an unknown field #3 (wire type 0) + real field #1 (packed int64).
  unknown_i3 = _varint((3 << 3) | 0) + _varint(999)
  il_payload = unknown_i3 + _ld(1, _varint(7) + _varint(8)) + unknown_i3
  feat_il = _ld(3, il_payload)
  entry_il = _ld(1, b"i") + _ld(2, feat_il)

  example_bytes = _ld(1, _ld(1, entry_fl) + _ld(1, entry_il))
  specs = {
      "f": proto_wire.FixedLenFeature(shape=(2,), dtype=np.float32),
      "i": proto_wire.FixedLenFeature(shape=(2,), dtype=np.int64),
  }
  parsed_py = proto_wire._parse_example_py(example_bytes, specs)
  np.testing.assert_allclose(parsed_py["f"], np.array([1.5, 2.5], dtype=np.float32))
  np.testing.assert_array_equal(parsed_py["i"], np.array([7, 8], dtype=np.int64))

  # Verify C extension fast path matches Python reference on the exact same wire bytes.
  assert proto_wire.HAS_C_ACCELERATOR
  parsed_c = proto_wire.parse_example(example_bytes, specs)
  np.testing.assert_allclose(parsed_c["f"], np.array([1.5, 2.5], dtype=np.float32))
  np.testing.assert_array_equal(parsed_c["i"], np.array([7, 8], dtype=np.int64))

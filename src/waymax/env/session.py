# Copyright 2026 waymaxFX Contributors.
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

"""Zero-overhead closed-loop session for external custom models (PyTorch/JAX/ONNX/NumPy/CPU).

External models (such as PyTorch, ONNX, NumPy, or Python-loop JAX policies)
cannot always be traced inside ``jax.lax.scan``. Calling ``jax.jit(env.step)``
80 times per batch from Python pays two large penalties per step:
  1. Without buffer donation, copying all 11 ``sim_trajectory`` tensors
     (~240 MiB at BS=512) on every step.
  2. Even with buffer donation, flattening/unflattening a 52-leaf
     ``SimulatorState`` PyTree through XLA's Python dispatcher (~230 us/step).

:class:`ClosedLoopSession` eliminates both penalties while preserving 0-ULP
bit-exact parity with :class:`~waymax.env.PlanningAgentEnvironment`:
  - On CUDA GPU (``algo_exact``, float32, built-in ``InvertibleBicycleModel`` or
    ``StateDynamics``, single/zero SDC, no reactive sim agents), keeps only a
    compact reusable ``(B, 5, T)`` SDC trajectory buffer (avoiding full
    ``(B, N, T)`` reset copies), builds a lazy certified-exact 2D spatial
    roadgraph grid for ``roadgraph_topk`` and ``offroad``, and dispatches
    directly onto PyTorch's active CUDA stream (or a private CUDA stream with
    recycled pinned-host DMA for NumPy/ONNX models via ``as_numpy=True``).
  - On CPU, ``math_exact``, float64, multi-SDC, reactive sim agents, or custom
    dynamics, uses native C++ ``CpuSession`` (when eligible) or transparently
    falls back to exact JAX execution (donating only the session's private
    ``sim_trajectory`` buffers so the caller's input scenario is never mutated).
  - Has zero hard dependency on PyTorch (uses duck-typed
    ``__cuda_array_interface__`` and ``sys.modules.get('torch')`` only when
    PyTorch tensors are passed or ``as_torch=True`` is requested).
"""

from __future__ import annotations

import ctypes
import functools
import math
import sys
from collections.abc import Sequence
from typing import Any

import jax
import numpy as np
from jax import numpy as jnp

from waymax import _cpu_kernels as _cpuk
from waymax import _cuda_kernels as _ck
from waymax import config as _config
from waymax import datatypes, dynamics
from waymax import metrics as _metrics
from waymax import mode as _mode
from waymax.dataloader import _pinned_host
from waymax.dataloader import womd_scenario as _womd_sc
from waymax.env import abstract_environment
from waymax.env import planning_agent_environment as _pae
from waymax.env import typedefs as types
from waymax.env.rollout import evaluate_rollout_metrics as _evaluate_rollout_metrics
from waymax.metrics import comfort as _comfort_metrics
from waymax.metrics import imitation as _imitation_metrics
from waymax.metrics import metric_factory as _metric_factory
from waymax.metrics import overlap as _overlap_metrics
from waymax.metrics import roadgraph as _roadgraph_metrics
from waymax.metrics import route as _route_metrics

_STD_METRIC_ORDER = _pae._STD_ALL7_ORDER
_RG_DICT_KEYS = ('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'ids', 'types', 'valid')
_F32, _I32, _B = jnp.float32, jnp.int32, jnp.bool_
_ACT_RING_SLOTS = 128
_NULL_VP = ctypes.c_void_p(0)


def _vps(ptrs: Sequence[int]) -> list[ctypes.c_void_p]:
  return [ctypes.c_void_p(p) for p in ptrs]


def _log7_args(t: datatypes.Trajectory) -> tuple[jax.Array, ...]:
  return (t.x, t.y, t.vel_x, t.vel_y, t.yaw, t.valid, t.timestamp_micros)


def _rg_ok(rg: Any) -> bool:
  return (
      rg is not None
      and rg.num_points > 0
      and all(a.dtype == _F32 for a in (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.dir_z))
      and rg.ids.dtype == _I32
      and rg.types.dtype == _I32
      and rg.valid.dtype == _B
  )


def _sp_ok(sp: Any, *, check_ids: bool = False) -> bool:
  return (
      sp is not None
      and sp.num_paths > 0
      and sp.num_points_per_path > 0
      and all(a.dtype == _F32 for a in (sp.x, sp.y, sp.arc_length))
      and sp.valid.dtype == _B
      and sp.on_route.dtype == _B
      and (not check_ids or sp.ids.dtype == _I32)
  )


def _log_is_sdc_ok(log_t: datatypes.Trajectory, is_sdc: jax.Array) -> bool:
  return (
      all(
          a.dtype == _F32
          for a in (
              log_t.x, log_t.y, log_t.z, log_t.vel_x, log_t.vel_y,
              log_t.yaw, log_t.length, log_t.width, log_t.height,
          )
      )
      and log_t.valid.dtype == _B
      and log_t.timestamp_micros.dtype == _I32
      and is_sdc.dtype == _B
  )


def _cuda_ptr(arr: Any) -> int | None:
  """Extracts raw CUDA device pointer if ``arr`` is C-contiguous on CUDA."""
  cai = getattr(arr, '__cuda_array_interface__', None)
  if cai is None:
    return None
  strides = cai.get('strides')
  if strides is not None:
    shape = cai['shape']
    itemsize = np.dtype(cai['typestr']).itemsize
    expected = itemsize
    for dim, st in zip(reversed(shape), reversed(strides)):
      if dim > 1 and st != expected:
        return None
      expected *= max(1, dim)
  data = cai.get('data')
  if not data or not data[0]:
    return None
  return int(data[0])


def _get_torch_if_loaded() -> Any | None:
  return sys.modules.get('torch')


def _get_torch_required() -> Any:
  mod = sys.modules.get('torch')
  if mod is not None:
    return mod
  import torch  # type: ignore[import-not-found]

  return torch


def _jax_to_torch(arr: jax.Array, torch_mod: Any) -> Any:
  try:
    # Ensure producer JAX GPU kernels complete before PyTorch's stream reads
    # the exported DLPack buffer (required for non-default PyTorch streams).
    arr.block_until_ready()
    return torch_mod.from_dlpack(arr)
  except Exception:  # noqa: BLE001
    return torch_mod.from_numpy(np.asarray(arr))


def _prepare_aligned_layout(
    specs: Sequence[tuple[tuple[int, ...], Any]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[np.dtype, ...], int]:
  """Precomputes 64-byte-aligned slab offsets and dtypes for repeated allocations."""
  shapes: list[tuple[int, ...]] = []
  offsets: list[int] = []
  dtypes: list[np.dtype] = []
  cur = 0
  for shape, dt_in in specs:
    dt = np.dtype(dt_in)
    nbytes = math.prod(shape) * dt.itemsize
    cur = (cur + 63) & ~63
    shapes.append(shape)
    offsets.append(cur)
    dtypes.append(dt)
    cur += nbytes
  return tuple(shapes), tuple(offsets), tuple(dtypes), max(64, (cur + 63) & ~63)


def _alloc_aligned_views_precomputed(
    shapes: Sequence[tuple[int, ...]],
    offsets: Sequence[int],
    dtypes: Sequence[np.dtype],
    total_bytes: int,
    alloc_fn: Any,
) -> list[np.ndarray]:
  if alloc_fn is not None:
    slab = alloc_fn(total_bytes)
    return [
        np.ndarray(sh, dtype=dt, buffer=slab, offset=off)
        for sh, off, dt in zip(shapes, offsets, dtypes)
    ]
  return [np.empty(sh, dtype=dt) for sh, dt in zip(shapes, dtypes)]


def _alloc_aligned_host_views(
    specs: Sequence[tuple[tuple[int, ...], Any]],
) -> list[np.ndarray]:
  """Carves 64-byte-aligned C-contiguous host views from one recycled slab."""
  alloc_fn = (
      getattr(_womd_sc._womd_scenario_c, 'alloc_aligned_slab', None)
      if _womd_sc.HAS_C_SCENARIO_DECODER
      else None
  )
  if alloc_fn is not None:
    _womd_sc._ensure_slab_pool_configured()
  shapes, offsets, dtypes, total_bytes = _prepare_aligned_layout(specs)
  return _alloc_aligned_views_precomputed(
      shapes, offsets, dtypes, total_bytes, alloc_fn
  )


def _as_c_host_array(arr: Any, dtype: Any | None = None) -> np.ndarray:
  np_arr = np.asarray(arr)
  if dtype is not None and np_arr.dtype != dtype:
    np_arr = np_arr.astype(dtype, copy=False)
  if not np_arr.flags.c_contiguous:
    np_arr = np.ascontiguousarray(np_arr)
  return np_arr


def _acquire_d2h_host_slab(total_bytes: int) -> np.ndarray:
  """Acquires a refcount-recycled CUDA-pinned uint8 slab (or plain fallback)."""
  slab = _pinned_host.acquire_pinned_buffer(total_bytes)
  if slab is not None:
    return slab
  return np.empty((total_bytes,), dtype=np.uint8)


# ---------------- Module-Level Cached Stateless JIT Helpers ----------------


@functools.lru_cache(maxsize=8)
def _get_jit_mask_after_t():
  def _fn(sim_traj: datatypes.Trajectory, t_cur: jax.Array):
    keep = jnp.arange(sim_traj.num_timesteps, dtype=jnp.int32) <= t_cur
    f32_m1 = jnp.float32(-1.0)
    return _pae._traj_from_11(
        tuple(
            jnp.where(
                keep,
                arr,
                f32_m1
                if arr.dtype == jnp.float32
                else (False if arr.dtype == jnp.bool_ else jnp.int32(-1)),
            )
            for arr in _pae._sim11_args(sim_traj)
        )
    )

  return jax.jit(_fn)


@functools.lru_cache(maxsize=16)
def _get_jit_hist_win(hist_len: int):
  @jax.jit
  def _slice_win(
      sx: jax.Array,
      sy: jax.Array,
      syaw: jax.Array,
      svx: jax.Array,
      svy: jax.Array,
      sl: jax.Array,
      sv: jax.Array,
      ws: jax.Array,
      _h: int = hist_len,
  ):
    t_max = sx.shape[-1] - 1
    idx = jnp.clip(jnp.arange(_h, dtype=jnp.int32) + ws, 0, t_max)
    vals = jnp.stack(
        [
            jnp.take(sx, idx, axis=-1),
            jnp.take(sy, idx, axis=-1),
            jnp.take(syaw, idx, axis=-1),
            jnp.take(svx, idx, axis=-1),
            jnp.take(svy, idx, axis=-1),
            jnp.take(sl, idx, axis=-1),
        ],
        axis=-3,
    )
    return vals, jnp.take(sv, idx, axis=-1)

  return _slice_win


@functools.lru_cache(maxsize=16)
def _get_jit_cuda_hist_win(hist_len: int):
  @jax.jit
  def _cslice_win(
      sx: jax.Array,
      sy: jax.Array,
      syaw: jax.Array,
      svx: jax.Array,
      svy: jax.Array,
      sl: jax.Array,
      sv: jax.Array,
      ws: jax.Array,
      _h: int = hist_len,
  ):
    return _ck.slice_window_cuda(sx, sy, syaw, svx, svy, sl, sv, ws, hist_len=_h)

  return _cslice_win


@functools.lru_cache(maxsize=32)
def _get_jit_compact_slice_win(hist_len: int, init_steps: int, allow_injection: bool):
  @jax.jit
  def _fn(
      sdc_f32: jax.Array,
      sdc_v: jax.Array,
      sdc_idx: jax.Array,
      non_sdc_finv: jax.Array,
      lx: jax.Array,
      ly: jax.Array,
      lyaw: jax.Array,
      lvx: jax.Array,
      lvy: jax.Array,
      ll: jax.Array,
      lv: jax.Array,
      ws: jax.Array,
  ):
    return _ck.slice_window_compact_cuda(
        sdc_f32, sdc_v, sdc_idx, non_sdc_finv,
        lx, ly, lyaw, lvx, lvy, ll, lv, ws,
        hist_len=hist_len,
        init_steps=init_steps,
        allow_injection=allow_injection,
    )

  return _fn


@functools.lru_cache(maxsize=16)
def _get_jit_compact_materialize(init_steps: int, allow_injection: bool):
  @jax.jit
  def _fn(
      sdc_f32: jax.Array,
      sdc_v: jax.Array,
      sdc_idx: jax.Array,
      non_sdc_finv: jax.Array,
      log_traj: datatypes.Trajectory,
      t_cur: jax.Array,
  ):
    u11 = _ck.materialize_sim_compact_cuda(
        sdc_f32, sdc_v, sdc_idx, non_sdc_finv,
        *_pae._sim11_args(log_traj),
        t_cur,
        init_steps=init_steps,
        allow_injection=allow_injection,
    )
    return _pae._traj_from_11(u11)

  return _fn


@functools.lru_cache(maxsize=32)
def _get_jit_compact_step(
    dyn_kind: str,
    dt: float,
    max_acc: float,
    max_steer: float,
    norm_act: int,
    allow_inj: int,
):
  if dyn_kind == 'bicycle':
    def _jstep(sdc_f32, sdc_v, log_v, act_raw, sdc_idx, t_cur):
      return _ck.bicycle_step_compact_cuda(
          sdc_f32, sdc_v, log_v, act_raw, sdc_idx, t_cur,
          dt=dt, max_accel=max_acc, max_steering=max_steer,
          normalize_actions=bool(norm_act), allow_injection=bool(allow_inj),
      )
  else:
    def _jstep(sdc_f32, sdc_v, log_v, act_raw, sdc_idx, t_cur):
      return _ck.state_step_compact_cuda(
          sdc_f32, sdc_v, log_v, act_raw, sdc_idx, t_cur,
          allow_injection=bool(allow_inj),
      )

  return jax.jit(_jstep, donate_argnums=(0, 1))


@functools.lru_cache(maxsize=16)
def _get_jit_build_rg_grid(init_steps: int):
  @jax.jit
  def _fn(rg_pts: datatypes.RoadgraphPoints, sdc_f32: jax.Array, sdc_idx: jax.Array):
    return _ck.build_rg_grid_cuda(
        rg_pts.x, rg_pts.y, rg_pts.z, rg_pts.types, rg_pts.valid,
        sdc_f32, sdc_idx,
        init_steps=init_steps,
    )

  return _fn


@functools.lru_cache(maxsize=32)
def _get_jit_rg_topk_grid(topk: int, has_ext_ref: bool):
  if has_ext_ref:
    @jax.jit
    def _fn_ref(rg_pts, g_pts, g_offs, g_meta, ref_pts):
      o = _ck.rg_topk_grid_cuda(
          rg_pts.x, rg_pts.y, rg_pts.z,
          rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
          rg_pts.types, rg_pts.ids, rg_pts.valid,
          g_pts, g_offs, g_meta, ref_pts,
          topk=topk,
      )
      return datatypes.RoadgraphPoints(
          x=o[0], y=o[1], z=o[2],
          dir_x=o[3], dir_y=o[4], dir_z=o[5],
          types=o[6], ids=o[7], valid=o[8],
      )

    return _fn_ref

  @jax.jit
  def _fn_sdc(sdc_f32, sdc_idx, tc, rg_pts, g_pts, g_offs, g_meta):
    o = _ck.rg_topk_grid_sdc_cuda(
        sdc_f32, sdc_idx, tc,
        rg_pts.x, rg_pts.y, rg_pts.z,
        rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
        rg_pts.types, rg_pts.ids, rg_pts.valid,
        g_pts, g_offs, g_meta,
        topk=topk,
    )
    return datatypes.RoadgraphPoints(
        x=o[0], y=o[1], z=o[2],
        dir_x=o[3], dir_y=o[4], dir_z=o[5],
        types=o[6], ids=o[7], valid=o[8],
    )

  return _fn_sdc


@functools.lru_cache(maxsize=32)
def _get_jit_cuda_rg_topk(topk: int, has_ext_ref: bool):
  if has_ext_ref:
    @jax.jit
    def _crg_topk_ref(rg_pts, ref_pts):
      o = _ck.rg_topk_cuda(
          rg_pts.x, rg_pts.y, rg_pts.z,
          rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
          rg_pts.types, rg_pts.ids, rg_pts.valid,
          ref_pts, topk=topk,
      )
      return datatypes.RoadgraphPoints(
          x=o[0], y=o[1], z=o[2],
          dir_x=o[3], dir_y=o[4], dir_z=o[5],
          types=o[6], ids=o[7], valid=o[8],
      )

    return _crg_topk_ref

  @jax.jit
  def _crg_topk_sdc(sx, sy, sdc_i, tc, rg_pts):
    o = _ck.rg_topk_sdc_cuda(
        sx, sy, sdc_i, tc,
        rg_pts.x, rg_pts.y, rg_pts.z,
        rg_pts.dir_x, rg_pts.dir_y, rg_pts.dir_z,
        rg_pts.types, rg_pts.ids, rg_pts.valid,
        topk=topk,
    )
    return datatypes.RoadgraphPoints(
        x=o[0], y=o[1], z=o[2],
        dir_x=o[3], dir_y=o[4], dir_z=o[5],
        types=o[6], ids=o[7], valid=o[8],
    )

  return _crg_topk_sdc


@functools.lru_cache(maxsize=32)
def _get_jit_rg_topk_fallback(topk: int, has_ext_ref: bool):
  from waymax.datatypes import roadgraph as _rg

  if has_ext_ref:
    @jax.jit
    def _rg_topk_ref(rg_pts, ref_pts):
      return _rg.filter_topk_roadgraph_points(rg_pts, ref_pts, topk)

    return _rg_topk_ref

  @jax.jit
  def _rg_topk_sdc(sx, sy, is_sdc_m, ts_i, rg_pts):
    cx = datatypes.dynamic_slice(sx, ts_i, 1, axis=-1)[..., 0]
    cy = datatypes.dynamic_slice(sy, ts_i, 1, axis=-1)[..., 0]
    ref_x = datatypes.select_by_onehot(cx, is_sdc_m, keepdims=False)
    ref_y = datatypes.select_by_onehot(cy, is_sdc_m, keepdims=False)
    ref_pts = jnp.stack([ref_x, ref_y], axis=-1)
    return _rg.filter_topk_roadgraph_points(rg_pts, ref_pts, topk)

  return _rg_topk_sdc


@functools.lru_cache(maxsize=32)
def _get_jit_compact_eval_metrics(
    start_step: int,
    rollout_steps: int,
    init_steps: int,
    allow_injection: bool,
    metric_mask: int,
    has_sp: bool,
    has_rg_grid: bool,
    kim_dt: float,
    kim_max_acc: float,
    kim_max_steer: float,
):
  @jax.jit
  def _fn(
      sdc_f32, sdc_v, sdc_idx, non_sdc_finv,
      log_x, log_y, log_z, log_yaw, log_l, log_w, log_v,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      g_pts, g_offs, g_meta,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
  ):
    return _ck.eval_rollout_metrics_compact_cuda(
        sdc_f32, sdc_v, sdc_idx, non_sdc_finv,
        log_x, log_y, log_z, log_yaw, log_l, log_w, log_v,
        rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        g_pts if has_rg_grid else None,
        g_offs if has_rg_grid else None,
        g_meta if has_rg_grid else None,
        sp_x if has_sp else None,
        sp_y if has_sp else None,
        sp_arc if has_sp else None,
        sp_valid if has_sp else None,
        sp_on_route if has_sp else None,
        start_step=start_step,
        rollout_steps=rollout_steps,
        init_steps=init_steps,
        allow_injection=allow_injection,
        metric_mask=metric_mask,
        kim_dt=kim_dt,
        kim_max_acc=kim_max_acc,
        kim_max_steer=kim_max_steer,
    )

  return _fn


class ClosedLoopSession:
  """Stateful high-throughput closed-loop session for external custom models.

  Example (PyTorch custom model)::

    session = waymax.env.ClosedLoopSession(env)
    for batch_state, valid_count, _ in iter_scenario_batches(path):
      session.reset(batch_state)
      for _ in range(80):
        hist_vals, hist_valid = session.history_window(11, as_torch=True)
        action_t = my_pytorch_model(hist_vals, hist_valid)  # CUDA float32 [B, 2]
        session.step(action_t)
      metrics_t = session.evaluate_metrics(as_torch=True)
  """

  def __init__(
      self,
      env: abstract_environment.AbstractEnvironment,
      state: datatypes.SimulatorState | None = None,
  ) -> None:
    self._env = env
    self._state: Any = None
    self._t: int = 0
    self._init_steps: int = int(
        getattr(getattr(env, 'config', None), 'init_steps', 1)
    )
    self._batch_shape: tuple[int, ...] = ()
    self._ts_shape: tuple[int, ...] = ()
    self._B: int = 0
    self._N: int = 0
    self._T: int = 0
    self._P: int = 0
    self._M_paths: int = 0
    self._L_pts: int = 0
    self._device_id: int = 0
    self._jax_device: Any = None
    self._torch_mod: Any = None

    self._direct_active: bool = False
    self._compact_gpu: bool = False
    self._prefilled_nonsdc: bool = False
    self._direct_lib: Any = None
    self._cpu_active: bool = False
    self._cpu_sess: Any = None
    self._cpu_math_exact: int = 0
    self._cpu_host_refs: tuple[Any, ...] = ()
    self._cpu_jax_device: Any = None
    self._cpu_dlpack_fn: Any = None
    self._cpu_slab_alloc_fn: Any = None
    self._cpu_hw_layout_key: tuple[Any, ...] = ()
    self._cpu_hw_layout: tuple[Any, ...] | None = None
    self._cpu_rg_layout_key: tuple[Any, ...] = ()
    self._cpu_rg_layout: tuple[Any, ...] | None = None
    self._cpu_exp_act_shape: tuple[int, ...] = ()
    self._exp_act_shape: tuple[int, ...] = ()
    self._dyn_kind: str = ''  # 'bicycle' or 'state'
    self._dyn_params: tuple[float, float, float, int, int] = (0.1, 6.0, 0.3, 0, 1)
    self._dirty: bool = False
    self._jax_dirty: bool = False
    self._jax_grid_dirty: bool = False
    self._jax_read_token: Any = None
    self._last_stream: int = 0
    self._state_exposed: bool = False
    self._gpu_i32_cache: dict[tuple[Any, int], jax.Array] = {}
    self._in_flight_refs: list[Any] = []

    # Reusable compact GPU SDC state buffers (owned by session, never exposed).
    self._csdc_f32: Any = None
    self._csdc_v: Any = None
    self._csdc_idx: Any = None
    self._cnon_sdc_finv: Any = None
    self._cmulti_flag: Any = None
    self._csdc_key: tuple[Any, ...] = ()
    self._vp_csdc_f32: ctypes.c_void_p = _NULL_VP
    self._vp_csdc_v: ctypes.c_void_p = _NULL_VP
    self._vp_csdc_idx: ctypes.c_void_p = _NULL_VP
    self._vp_cnon_sdc_finv: ctypes.c_void_p = _NULL_VP
    self._vp_cmulti_flag: ctypes.c_void_p = _NULL_VP

    # Reusable lazy 2D roadgraph spatial grid buffers.
    self._rg_grid_pts: Any = None
    self._rg_grid_offs: Any = None
    self._rg_grid_meta: Any = None
    self._rg_grid_key: tuple[Any, ...] = ()
    self._rg_grid_built: bool = False
    self._vp_rg_grid: tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] = (
        _NULL_VP, _NULL_VP, _NULL_VP
    )

    # Lazily allocated direct-CUDA host-bridge resources (for NumPy/ONNX GPU).
    self._direct_stream: int = 0
    self._direct_stream_vp: ctypes.c_void_p = _NULL_VP
    self._direct_stream_dev: int = -1
    self._act_dev_ring: int = 0
    self._act_dev_ring_cap: int = 0
    self._act_dev_ring_dev: int = -1
    self._act_host_ring: np.ndarray | None = None
    self._act_ring_slot: int = 0
    self._act_ring_wrapped: bool = False
    self._d2h_dev_slab: int = 0
    self._d2h_dev_slab_cap: int = 0
    self._d2h_dev_slab_dev: int = -1
    self._ref_dev_buf: int = 0
    self._ref_dev_cap: int = 0
    self._ref_dev_dev: int = -1

    # Cached raw device pointers (valid for lifetime of current self._state).
    self._sim_ptrs: tuple[int, ...] = ()
    self._log_ptrs: tuple[int, ...] = ()
    self._log11_ptrs: tuple[int, ...] = ()
    self._vp_log11: tuple[ctypes.c_void_p, ...] = ()
    self._is_sdc_ptr: int = 0
    self._vp_is_sdc: ctypes.c_void_p = _NULL_VP
    self._sdc_idx_arr: Any = None
    self._sdc_idx_ptr: int = 0
    self._rg_ptrs: tuple[int, ...] = ()
    self._rg_dz_ptr: int = 0
    self._vp_rg9_topk: tuple[ctypes.c_void_p, ...] = ()
    self._vp_rg8_met: tuple[ctypes.c_void_p, ...] = ()
    self._sp_ptrs: tuple[int, ...] = ()
    self._vp_sp5: tuple[ctypes.c_void_p, ...] = ()

    # Environment-bound JAX helpers (lazily created only if fallback is reached).
    self._jit_reset_fn: Any = None
    self._jit_step_nodonate_fn: Any = None
    self._jit_step_donate_sim_fn: Any = None
    self._jit_metrics_fn: Any = None
    self._jit_eval_rollout_cache: dict[tuple[Any, ...], Any] = {}

    if state is not None:
      self.reset(state)

  @property
  def _jit_reset(self):
    if self._jit_reset_fn is None:
      self._jit_reset_fn = _mode.mode_aware_jit(self._env.reset)
    return self._jit_reset_fn

  @property
  def _jit_step_nodonate(self):
    if self._jit_step_nodonate_fn is None:
      self._jit_step_nodonate_fn = _mode.mode_aware_jit(self._env.step)
    return self._jit_step_nodonate_fn

  @property
  def _jit_step_donate_sim(self):
    if self._jit_step_donate_sim_fn is None:
      env = self._env
      def _fn(sim_traj, state_shell, action, rng):
        st = state_shell.replace(sim_trajectory=sim_traj)
        return env.step(st, action, rng)

      self._jit_step_donate_sim_fn = _mode.mode_aware_jit(_fn, donate_argnums=(0,))
    return self._jit_step_donate_sim_fn

  @property
  def _jit_metrics(self):
    if self._jit_metrics_fn is None:
      self._jit_metrics_fn = _mode.mode_aware_jit(self._env.metrics)
    return self._jit_metrics_fn

  def _active_math_exact(self) -> int:
    env_prec = getattr(getattr(self._env, 'config', None), 'precision_mode', None)
    return 1 if _mode.is_math_exact(env_prec) else 0

  @property
  def env(self) -> abstract_environment.AbstractEnvironment:
    return self._env

  @property
  def timestep(self) -> int:
    return self._t

  @property
  def is_done(self) -> bool:
    return self._state is not None and self._t >= self._T - 1

  @property
  def using_direct_cuda(self) -> bool:
    return self._direct_active

  @property
  def using_native_cpu(self) -> bool:
    return self._cpu_active

  @property
  def batch_shape(self) -> tuple[int, ...]:
    return self._batch_shape

  def sync(self) -> None:
    """Synchronizes pending direct-CUDA stream operations if any."""
    if self._dirty and self._direct_lib is not None:
      err = int(
          self._direct_lib.WaymaxDirectStreamSync(
              int(self._device_id), ctypes.c_void_p(self._last_stream)
          )
      )
      if err != 0:
        raise RuntimeError(f'WaymaxDirectStreamSync failed with CUDA error {err}')
      self._dirty = False
      self._in_flight_refs.clear()

  def _free_direct_cuda_resources(self, _c_void_p: Any = ctypes.c_void_p) -> None:
    """Frees privately owned direct-CUDA stream and staging buffers."""
    lib = self._direct_lib
    if lib is None or _c_void_p is None:
      return
    try:
      self.sync()
    except Exception:  # noqa: BLE001, S110
      pass
    if self._act_dev_ring:
      try:
        lib.WaymaxDirectFreeDevice(int(self._act_dev_ring_dev), _c_void_p(self._act_dev_ring))
      except Exception:  # noqa: BLE001, S110
        pass
      self._act_dev_ring = 0
      self._act_dev_ring_cap = 0
      self._act_dev_ring_dev = -1
    if self._d2h_dev_slab:
      try:
        lib.WaymaxDirectFreeDevice(int(self._d2h_dev_slab_dev), _c_void_p(self._d2h_dev_slab))
      except Exception:  # noqa: BLE001, S110
        pass
      self._d2h_dev_slab = 0
      self._d2h_dev_slab_cap = 0
      self._d2h_dev_slab_dev = -1
    if self._ref_dev_buf:
      try:
        lib.WaymaxDirectFreeDevice(int(self._ref_dev_dev), _c_void_p(self._ref_dev_buf))
      except Exception:  # noqa: BLE001, S110
        pass
      self._ref_dev_buf = 0
      self._ref_dev_cap = 0
      self._ref_dev_dev = -1
    if self._direct_stream:
      try:
        lib.WaymaxDirectDestroyStream(int(self._direct_stream_dev), _c_void_p(self._direct_stream))
      except Exception:  # noqa: BLE001, S110
        pass
      self._direct_stream = 0
      self._direct_stream_vp = _c_void_p(0)
      self._direct_stream_dev = -1
    self._act_host_ring = None
    self._act_ring_slot = 0
    self._act_ring_wrapped = False

  def __del__(self) -> None:
    try:
      self._free_direct_cuda_resources()
    except Exception:  # noqa: BLE001, S110
      pass

  def _ensure_direct_stream(self) -> tuple[int, ctypes.c_void_p]:
    dev_id = int(self._device_id)
    if self._direct_stream and self._direct_stream_dev == dev_id:
      return self._direct_stream, self._direct_stream_vp
    if self._direct_stream:
      self.sync()
      self._direct_lib.WaymaxDirectDestroyStream(
          int(self._direct_stream_dev), ctypes.c_void_p(self._direct_stream)
      )
      self._direct_stream = 0
      self._direct_stream_vp = _NULL_VP
    out_st = ctypes.c_void_p(0)
    self._check_cuda_err(
        'WaymaxDirectCreateStream',
        int(self._direct_lib.WaymaxDirectCreateStream(dev_id, ctypes.byref(out_st))),
    )
    self._direct_stream = int(out_st.value or 0)
    self._direct_stream_vp = ctypes.c_void_p(self._direct_stream)
    self._direct_stream_dev = dev_id
    return self._direct_stream, self._direct_stream_vp

  def _ensure_d2h_dev_slab(self, nbytes: int) -> int:
    dev_id = int(self._device_id)
    req = max(64, (int(nbytes) + 255) & ~255)
    if self._d2h_dev_slab and self._d2h_dev_slab_dev == dev_id and self._d2h_dev_slab_cap >= req:
      return self._d2h_dev_slab
    if self._d2h_dev_slab:
      self.sync()
      self._direct_lib.WaymaxDirectFreeDevice(
          int(self._d2h_dev_slab_dev), ctypes.c_void_p(self._d2h_dev_slab)
      )
      self._d2h_dev_slab = 0
      self._d2h_dev_slab_cap = 0
    out_p = ctypes.c_void_p(0)
    self._check_cuda_err(
        'WaymaxDirectAllocDevice(d2h_slab)',
        int(self._direct_lib.WaymaxDirectAllocDevice(dev_id, req, ctypes.byref(out_p))),
    )
    self._d2h_dev_slab = int(out_p.value or 0)
    self._d2h_dev_slab_cap = req
    self._d2h_dev_slab_dev = dev_id
    return self._d2h_dev_slab

  def _ensure_ref_dev_buf(self, nbytes: int) -> int:
    dev_id = int(self._device_id)
    req = max(64, (int(nbytes) + 63) & ~63)
    if self._ref_dev_buf and self._ref_dev_dev == dev_id and self._ref_dev_cap >= req:
      return self._ref_dev_buf
    if self._ref_dev_buf:
      self.sync()
      self._direct_lib.WaymaxDirectFreeDevice(
          int(self._ref_dev_dev), ctypes.c_void_p(self._ref_dev_buf)
      )
      self._ref_dev_buf = 0
      self._ref_dev_cap = 0
    out_p = ctypes.c_void_p(0)
    self._check_cuda_err(
        'WaymaxDirectAllocDevice(ref_buf)',
        int(self._direct_lib.WaymaxDirectAllocDevice(dev_id, req, ctypes.byref(out_p))),
    )
    self._ref_dev_buf = int(out_p.value or 0)
    self._ref_dev_cap = req
    self._ref_dev_dev = dev_id
    return self._ref_dev_buf

  def _ensure_act_ring(self, act_bytes: int) -> tuple[np.ndarray, int, int]:
    dev_id = int(self._device_id)
    slot_stride = max(64, (int(act_bytes) + 63) & ~63)
    total_bytes = _ACT_RING_SLOTS * slot_stride
    if (
        self._act_dev_ring
        and self._act_dev_ring_dev == dev_id
        and self._act_dev_ring_cap >= total_bytes
        and self._act_host_ring is not None
        and self._act_host_ring.nbytes >= total_bytes
    ):
      return self._act_host_ring, self._act_dev_ring, slot_stride
    if self._act_dev_ring:
      self.sync()
      self._direct_lib.WaymaxDirectFreeDevice(
          int(self._act_dev_ring_dev), ctypes.c_void_p(self._act_dev_ring)
      )
      self._act_dev_ring = 0
      self._act_dev_ring_cap = 0
    out_p = ctypes.c_void_p(0)
    self._check_cuda_err(
        'WaymaxDirectAllocDevice(act_ring)',
        int(self._direct_lib.WaymaxDirectAllocDevice(dev_id, total_bytes, ctypes.byref(out_p))),
    )
    self._act_dev_ring = int(out_p.value or 0)
    self._act_dev_ring_cap = total_bytes
    self._act_dev_ring_dev = dev_id
    self._act_host_ring = _acquire_d2h_host_slab(total_bytes)
    self._act_ring_slot = 0
    self._act_ring_wrapped = False
    return self._act_host_ring, self._act_dev_ring, slot_stride

  def _refresh_sim_ptrs(self, sim_t: datatypes.Trajectory) -> bool:
    s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
    if any(p is None for p in s_ptrs):
      self._direct_active = False
      return False
    self._sim_ptrs = tuple(int(p) for p in s_ptrs)  # type: ignore[arg-type]
    return True

  def _refresh_compact_ptrs(self) -> bool:
    p_f32 = _cuda_ptr(self._csdc_f32)
    p_v = _cuda_ptr(self._csdc_v)
    p_idx = _cuda_ptr(self._csdc_idx)
    p_finv = _cuda_ptr(self._cnon_sdc_finv)
    p_mf = _cuda_ptr(self._cmulti_flag)
    if any(p is None for p in (p_f32, p_v, p_idx, p_finv, p_mf)):
      return False
    self._vp_csdc_f32 = ctypes.c_void_p(int(p_f32))  # type: ignore[arg-type]
    self._vp_csdc_v = ctypes.c_void_p(int(p_v))  # type: ignore[arg-type]
    self._vp_csdc_idx = ctypes.c_void_p(int(p_idx))  # type: ignore[arg-type]
    self._vp_cnon_sdc_finv = ctypes.c_void_p(int(p_finv))  # type: ignore[arg-type]
    self._vp_cmulti_flag = ctypes.c_void_p(int(p_mf))  # type: ignore[arg-type]
    return True

  def _refresh_rg_grid_ptrs(self) -> bool:
    p0 = _cuda_ptr(self._rg_grid_pts)
    p1 = _cuda_ptr(self._rg_grid_offs)
    p2 = _cuda_ptr(self._rg_grid_meta)
    if p0 is None or p1 is None or p2 is None:
      return False
    self._vp_rg_grid = (
        ctypes.c_void_p(int(p0)),
        ctypes.c_void_p(int(p1)),
        ctypes.c_void_p(int(p2)),
    )
    return True

  def _sync_jax_for_direct(self) -> None:
    """Orders direct-CUDA stream ops after pending async JAX-stream ops."""
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    if self._jax_grid_dirty:
      if self._rg_grid_meta is not None:
        jax.block_until_ready(self._rg_grid_meta)
        self._refresh_rg_grid_ptrs()
      self._jax_grid_dirty = False
    if not self._jax_dirty or self._state is None:
      return
    if self._compact_gpu:
      jax.block_until_ready((self._csdc_f32, self._csdc_v))
      self._refresh_compact_ptrs()
    else:
      jax.block_until_ready(self._state.sim_trajectory)
      self._refresh_sim_ptrs(self._state.sim_trajectory)
    self._jax_dirty = False

  def _ensure_on_jax_device(self, arr: jax.Array) -> jax.Array:
    """Transfers ``arr`` onto ``self._jax_device`` if on a different device."""
    if self._jax_device is None:
      return arr
    devs = arr.devices()
    if not devs or next(iter(devs)) != self._jax_device:
      return jax.device_put(arr, self._jax_device)
    return arr

  def _convert_ref_xy_to_jax(self, ref_xy: Any) -> jax.Array:
    """Converts external ``ref_xy`` to float32 ``jax.Array`` on session device."""
    torch_mod = self._torch_mod or _get_torch_if_loaded()
    if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
      ref_t = ref_xy.detach()
      if ref_t.dtype != torch_mod.float32:
        ref_t = ref_t.to(dtype=torch_mod.float32)
      if ref_t.is_cuda:
        if not ref_t.is_contiguous():
          ref_t = ref_t.contiguous()
        torch_mod.cuda.current_stream(ref_t.device).synchronize()
        ref_j = jnp.from_dlpack(ref_t)
      else:
        ref_j = jnp.asarray(ref_t.numpy(), dtype=jnp.float32)
    elif isinstance(ref_xy, jax.Array) and ref_xy.dtype == jnp.float32:
      ref_j = ref_xy
    else:
      ref_j = jnp.asarray(ref_xy, dtype=jnp.float32)
    ref_j = self._ensure_on_jax_device(ref_j)
    exp_ref_shape = (*self._batch_shape, 2)
    if tuple(ref_j.shape) != exp_ref_shape:
      raise ValueError(
          f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_j.shape)}'
      )
    return ref_j

  def _gpu_i32(self, val: int) -> jax.Array:
    """Returns a cached device int32 scalar avoiding per-step H2D transfers."""
    v = int(val)
    key = (self._jax_device, v)
    arr = self._gpu_i32_cache.get(key)
    if arr is not None:
      return arr
    arr = (
        jax.device_put(np.int32(v), self._jax_device)
        if self._jax_device is not None
        else jnp.int32(v)
    )
    if -64 <= v <= 512:
      if len(self._gpu_i32_cache) >= 2048:
        self._gpu_i32_cache.clear()
      self._gpu_i32_cache[key] = arr
    return arr

  def _make_ts(self) -> jax.Array:
    if not self._ts_shape:
      return jnp.asarray(self._t, dtype=jnp.int32)
    return jnp.full(self._ts_shape, self._t, dtype=jnp.int32)

  def _wrap_cpu_jax(self, arr: np.ndarray) -> jax.Array:
    dl_fn = self._cpu_dlpack_fn
    cpu_dev = self._cpu_jax_device
    if (
        dl_fn is not None
        and cpu_dev is not None
        and arr.flags.c_contiguous
        and (arr.ctypes.data & 63) == 0
    ):
      try:
        return dl_fn(arr.__dlpack__(), cpu_dev, None, False, 1, None)
      except Exception:  # noqa: BLE001, S110
        pass
    return _womd_sc._wrap_host_array_for_device(arr, cpu_dev, True, cpu_dev)

  def _wrap_cpu_jax_aligned(self, arr: np.ndarray) -> jax.Array:
    dl_fn = self._cpu_dlpack_fn
    cpu_dev = self._cpu_jax_device
    if dl_fn is not None and cpu_dev is not None:
      return dl_fn(arr.__dlpack__(), cpu_dev, None, False, 1, None)
    return _womd_sc._wrap_host_array_for_device(arr, cpu_dev, True, cpu_dev)

  def _materialize_cpu_state(self) -> datatypes.SimulatorState:
    assert self._cpu_sess is not None and self._state is not None
    full_shape = (*self._batch_shape, self._N, self._T)
    dts = (np.float32,) * 6 + (np.bool_, np.int32) + (np.float32,) * 3
    views = _alloc_aligned_host_views([(full_shape, dt) for dt in dts])
    self._cpu_sess.materialize_sim(views)
    sim_traj = _pae._traj_from_11(tuple(self._wrap_cpu_jax(v) for v in views))
    return _pae.PlanningAgentSimulatorState(
        sim_trajectory=sim_traj,
        log_trajectory=self._state.log_trajectory,
        log_traffic_light=self._state.log_traffic_light,
        object_metadata=self._state.object_metadata,
        timestep=self._make_ts(),
        roadgraph_points=self._state.roadgraph_points,
        sdc_paths=self._state.sdc_paths,
        sim_agent_actor_states=[],
    )

  def _materialize_compact_state(self) -> datatypes.SimulatorState:
    """Lazily builds a fresh immutable SimulatorState from compact GPU SDC buffers."""
    assert self._state is not None
    self.sync()
    allow_inj = bool(self._dyn_params[4])
    mat_fn = _get_jit_compact_materialize(self._init_steps, allow_inj)
    sim_traj = mat_fn(
        self._csdc_f32,
        self._csdc_v,
        self._csdc_idx,
        self._cnon_sdc_finv,
        self._state.log_trajectory,
        self._gpu_i32(self._t),
    )
    self._jax_read_token = sim_traj.valid
    return _pae.PlanningAgentSimulatorState(
        sim_trajectory=sim_traj,
        log_trajectory=self._state.log_trajectory,
        log_traffic_light=self._state.log_traffic_light,
        object_metadata=self._state.object_metadata,
        timestep=self._make_ts(),
        roadgraph_points=self._state.roadgraph_points,
        sdc_paths=self._state.sdc_paths,
        sim_agent_actor_states=[],
    )

  def _exit_compact_to_full_state(self) -> None:
    """Exits compact GPU mode by materializing full sim_trajectory into self._state."""
    if not self._compact_gpu:
      return
    st = self._materialize_compact_state()
    jax.block_until_ready(st.sim_trajectory)
    self._jax_read_token = None
    self._jax_dirty = False
    self._state = st
    self._compact_gpu = False
    self._direct_active = False
    self._prefilled_nonsdc = False

  def _close_cpu_session(self, *, materialize: bool = False) -> None:
    if materialize and self._cpu_active:
      self._state = self._materialize_cpu_state()
    self._cpu_active = False
    if self._cpu_sess is not None:
      self._cpu_sess.close()
    self._cpu_host_refs = ()

  def _snapshot_state(self, *, expose: bool) -> datatypes.SimulatorState:
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    if self._cpu_active:
      return self._materialize_cpu_state()
    if self._compact_gpu:
      return self._materialize_compact_state()
    self.sync()
    cur_ts = self._make_ts()
    if self._prefilled_nonsdc and self._t < self._T - 1:
      masked_sim = _get_jit_mask_after_t()(self._state.sim_trajectory, jnp.int32(self._t))
      self._jax_read_token = masked_sim.valid
      return self._state.replace(sim_trajectory=masked_sim, timestep=cur_ts)
    self._state = self._state.replace(timestep=cur_ts)
    if expose:
      self._state_exposed = True
    return self._state

  def _clone_private_sim_trajectory(self) -> None:
    """Clones sim_trajectory before in-place CUDA writes if previously exposed."""
    if not self._state_exposed or self._state is None or self._compact_gpu:
      return
    self.sync()
    cloned_sim = jax.tree.map(lambda a: jnp.array(a, copy=True), self._state.sim_trajectory)
    jax.block_until_ready(cloned_sim)
    self._state = self._state.replace(sim_trajectory=cloned_sim)
    self._state_exposed = False
    self._jax_dirty = False
    self._jax_read_token = None
    self._refresh_sim_ptrs(cloned_sim)

  @property
  def state(self) -> datatypes.SimulatorState:
    """Returns an up-to-date Waymax ``SimulatorState`` (syncing stream once)."""
    return self._snapshot_state(expose=True)

  def _env_supports_native(self, *, platform: str) -> Any:
    handle = _cpuk.get_ext() if platform == 'cpu' else _ck.get_direct_lib()
    if handle is None:
      return None
    env = self._env
    if (
        type(env) is not _pae.PlanningAgentEnvironment
        or type(env).reset is not _pae.PlanningAgentEnvironment.reset
        or type(env).step is not _pae.PlanningAgentEnvironment.step
        or 'reset' in env.__dict__
        or 'step' in env.__dict__
        or bool(env._sim_agent_actors)
        or type(env._planning_agent_dynamics) is not _pae.PlanningAgentDynamics
        or 'compute_update' in env._planning_agent_dynamics.__dict__
    ):
      return None

    with _pae._precision_ctx(env.config.precision_mode):
      is_math = _mode.is_math_exact()
    if platform == 'cpu':
      self._cpu_math_exact = 1 if is_math else 0
    elif is_math:
      return None

    wdyn = env._planning_agent_dynamics.wrapped_dynamics
    if 'compute_update' in wdyn.__dict__:
      return None
    allow_inj = 1 if bool(env.config.allow_new_objects_after_warmup) else 0
    if type(wdyn) is dynamics.InvertibleBicycleModel:
      self._dyn_kind = 'bicycle'
      self._dyn_params = (
          float(wdyn._dt), float(wdyn._max_accel), float(wdyn._max_steering),
          1 if bool(wdyn._normalize_actions) else 0, allow_inj,
      )
    elif type(wdyn) is dynamics.StateDynamics:
      self._dyn_kind = 'state'
      self._dyn_params = (0.1, 0.0, 0.0, 0, allow_inj)
    else:
      return None
    if platform == 'cuda':
      self._direct_lib = handle
    return handle

  def _env_supports_cpu_ext(self) -> Any:
    return self._env_supports_native(platform='cpu')

  def _env_supports_direct_cuda(self) -> bool:
    return bool(self._env_supports_native(platform='cuda'))

  def _check_session_metric_mask(
      self, req_metrics: Sequence[str], *, platform: str
  ) -> tuple[bool, int, tuple[str, ...], float, float, float]:
    """Checks metric registry & geometry availability for native CPU/GPU metrics."""
    fail = (False, 0, (), 0.1, 10.4, 0.3)
    env = self._env
    if (
        type(env) is not _pae.PlanningAgentEnvironment
        or type(env).metrics is not _pae.PlanningAgentEnvironment.metrics
        or 'metrics' in env.__dict__
    ):
      return fail
    if platform == 'cuda' and self._active_math_exact() != 0:
      return fail
    mask = 0
    custom_names: list[str] = []
    reg = _metric_factory._METRICS_REGISTRY
    for name in req_metrics:
      if (bit := _ck._METRIC_NAME_TO_BIT.get(name)) is not None:
        mask |= bit
      else:
        custom_names.append(name)
    if mask == 0:
      return False, 0, tuple(custom_names), 0.1, 10.4, 0.3
    if (
        ((mask & 0x01) and self._P <= 0)
        or ((mask & 0x08) and self._T < 2)
        or (
            (mask & _ck._ROUTE_METRIC_MASK)
            and (
                self._M_paths <= 0
                or self._L_pts <= 0
                or (platform == 'cuda' and self._M_paths > 128)
            )
        )
    ):
      return fail
    expected = (
        (0x01, 'offroad', _roadgraph_metrics.OffroadMetric),
        (0x02, 'overlap', _overlap_metrics.OverlapMetric),
        (0x04, 'log_divergence', _imitation_metrics.LogDivergenceMetric),
        (0x20, 'sdc_progression', _route_metrics.ProgressionMetric),
    )
    if any((mask & b) and type(reg.get(k)) is not cls for b, k, cls in expected):
      return fail
    kim_dt, kim_max_acc, kim_max_steer = 0.1, 10.4, 0.3
    if mask & 0x08:
      m_km = reg.get('kinematic_infeasibility')
      if type(m_km) is not _comfort_metrics.KinematicsInfeasibilityMetric:
        return fail
      kim_dt, kim_max_acc, kim_max_steer = float(m_km._dt), float(m_km._max_acc), float(m_km._max_steering)
    if mask & 0x10:
      m_ww = reg.get('sdc_wrongway')
      if type(m_ww) is not _roadgraph_metrics.WrongWayMetric or m_ww.WRONG_WAY_THRES != 3.5:
        return fail
    if mask & 0x40:
      m_of = reg.get('sdc_off_route')
      if (
          type(m_of) is not _route_metrics.OffRouteMetric
          or m_of.MAX_DISTANCE_TO_ROUTE_PATH != 5
          or m_of.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH != 2
      ):
        return fail
    return True, mask, tuple(custom_names), kim_dt, kim_max_acc, kim_max_steer

  def _ensure_compact_gpu_buffers(self, b_flat: int, n_obj: int, t_len: int, dev: Any) -> bool:
    key = (b_flat, n_obj, t_len, dev)
    need_alloc = (
        self._csdc_key != key
        or self._csdc_f32 is None
        or self._csdc_v is None
        or self._csdc_idx is None
        or self._cnon_sdc_finv is None
        or self._cmulti_flag is None
        or self._csdc_f32.is_deleted()
        or self._csdc_v.is_deleted()
    )
    if need_alloc:
      self._csdc_f32 = jnp.zeros((b_flat, 5, t_len), dtype=jnp.float32, device=dev)
      self._csdc_v = jnp.zeros((b_flat, t_len), dtype=jnp.bool_, device=dev)
      self._csdc_idx = jnp.zeros((b_flat,), dtype=jnp.int32, device=dev)
      self._cnon_sdc_finv = jnp.zeros((b_flat, n_obj), dtype=jnp.int32, device=dev)
      self._cmulti_flag = jnp.zeros((1,), dtype=jnp.int32, device=dev)
      jax.block_until_ready((
          self._csdc_f32, self._csdc_v, self._csdc_idx,
          self._cnon_sdc_finv, self._cmulti_flag,
      ))
      self._csdc_key = key
    return self._refresh_compact_ptrs()

  def _ensure_rg_grid_buffers(self) -> bool:
    key = (self._batch_shape, self._P, self._jax_device)
    need_alloc = (
        self._rg_grid_key != key
        or self._rg_grid_pts is None
        or self._rg_grid_offs is None
        or self._rg_grid_meta is None
        or self._rg_grid_pts.is_deleted()
    )
    if need_alloc:
      dev = self._jax_device
      self._rg_grid_pts = jnp.zeros((*self._batch_shape, self._P, 4), dtype=jnp.float32, device=dev)
      self._rg_grid_offs = jnp.zeros((*self._batch_shape, 2, 1027), dtype=jnp.int32, device=dev)
      self._rg_grid_meta = jnp.zeros((*self._batch_shape, 2), dtype=jnp.float32, device=dev)
      jax.block_until_ready((self._rg_grid_pts, self._rg_grid_offs, self._rg_grid_meta))
      self._rg_grid_key = key
    return self._refresh_rg_grid_ptrs()

  def _ensure_rg_grid_direct(self, stream_ptr: int) -> bool:
    """Lazily builds the 2D roadgraph grid on ``stream_ptr`` once per batch."""
    if not self._rg_ptrs or self._P <= 0:
      return False
    if self._rg_grid_built:
      return True
    if not self._ensure_rg_grid_buffers():
      return False
    rgp = self._vp_rg8_met
    # rgp order: (x, y, z, dir_x, dir_y, ids, types, valid)
    err = int(
        self._direct_lib.WaymaxDirectBuildRgGrid(
            int(self._device_id),
            ctypes.c_void_p(stream_ptr),
            rgp[0], rgp[1], rgp[2], rgp[6], rgp[7],
            self._vp_csdc_f32, _NULL_VP, _NULL_VP, self._vp_csdc_idx,
            self._vp_rg_grid[0], self._vp_rg_grid[1], self._vp_rg_grid[2],
            int(self._B), int(self._N), int(self._T), int(self._P),
            int(self._init_steps),
        )
    )
    self._check_cuda_err('WaymaxDirectBuildRgGrid', err)
    self._rg_grid_built = True
    self._dirty = True
    self._last_stream = stream_ptr
    return True

  def _ensure_rg_grid_jax(self) -> bool:
    """Lazily builds the 2D roadgraph grid on JAX's stream once per batch."""
    if not self._rg_ptrs or self._P <= 0:
      return False
    if self._rg_grid_built:
      return True
    self.sync()
    g_pts, g_offs, g_meta = _get_jit_build_rg_grid(self._init_steps)(
        self._state.roadgraph_points, self._csdc_f32, self._csdc_idx
    )
    self._rg_grid_pts = g_pts
    self._rg_grid_offs = g_offs
    self._rg_grid_meta = g_meta
    self._rg_grid_key = (self._batch_shape, self._P, self._jax_device)
    self._rg_grid_built = True
    self._jax_grid_dirty = True
    return True

  def _cache_rg_sp_cuda_pointers(self, st: Any) -> None:
    rg = st.roadgraph_points
    self._rg_ptrs, self._rg_dz_ptr, self._P = (), 0, 0
    self._vp_rg9_topk, self._vp_rg8_met = (), ()
    if _rg_ok(rg):
      rg_arrs = (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid)
      jax.block_until_ready((*rg_arrs, rg.dir_z))
      rg_p, dz_p = tuple(_cuda_ptr(a) for a in rg_arrs), _cuda_ptr(rg.dir_z)
      if all(p is not None for p in rg_p) and dz_p is not None:
        self._rg_ptrs = tuple(int(p) for p in rg_p)  # type: ignore[arg-type]
        self._rg_dz_ptr = int(dz_p)
        self._P = int(rg.num_points)
        self._vp_rg8_met = tuple(ctypes.c_void_p(p) for p in self._rg_ptrs)
        vp = self._vp_rg8_met
        # topk kernel order: x, y, z, dx, dy, dz, types, ids, valid
        self._vp_rg9_topk = (
            vp[0], vp[1], vp[2], vp[3], vp[4],
            ctypes.c_void_p(self._rg_dz_ptr),
            vp[6], vp[5], vp[7],
        )

    sp = st.sdc_paths
    self._sp_ptrs, self._M_paths, self._L_pts = (), 0, 0
    self._vp_sp5 = ()
    if _sp_ok(sp):
      sp_arrs = (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route)
      jax.block_until_ready(sp_arrs)
      sp_p = tuple(_cuda_ptr(a) for a in sp_arrs)
      if all(p is not None for p in sp_p):
        self._sp_ptrs = tuple(int(p) for p in sp_p)  # type: ignore[arg-type]
        self._vp_sp5 = tuple(ctypes.c_void_p(p) for p in self._sp_ptrs)
        self._M_paths, self._L_pts = int(sp.num_paths), int(sp.num_points_per_path)

  def _cache_cuda_pointers(
      self, st: Any, *, sdc_idx_arr: Any = None, already_synced: bool = False
  ) -> bool:
    sim_t, log_t = st.sim_trajectory, st.log_trajectory
    if (
        self._B <= 0
        or sim_t.num_objects <= 0
        or sim_t.num_timesteps <= 0
        or not _log_is_sdc_ok(sim_t, st.object_metadata.is_sdc)
        or not _log_is_sdc_ok(log_t, st.object_metadata.is_sdc)
    ):
      return False

    if not already_synced:
      jax.block_until_ready(sim_t)
    s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
    l_ptrs = tuple(_cuda_ptr(a) for a in _log7_args(log_t))
    is_sdc_p = _cuda_ptr(st.object_metadata.is_sdc)
    if any(p is None for p in s_ptrs) or any(p is None for p in l_ptrs) or is_sdc_p is None:
      return False
    if s_ptrs[0] == l_ptrs[0]:
      sim_t = jax.tree.map(jnp.array, sim_t)
      jax.block_until_ready(sim_t)
      self._state = st.replace(sim_trajectory=sim_t)
      s_ptrs = tuple(_cuda_ptr(a) for a in _pae._sim11_args(sim_t))
      if any(p is None for p in s_ptrs) or s_ptrs[0] == l_ptrs[0]:
        return False

    devs = list(sim_t.x.devices())
    self._jax_device = devs[0] if devs else None
    self._device_id = int(getattr(devs[0], 'local_hardware_id', devs[0].id)) if devs else 0
    self._sim_ptrs = tuple(int(p) for p in s_ptrs)  # type: ignore[arg-type]
    self._log_ptrs = tuple(int(p) for p in l_ptrs)  # type: ignore[arg-type]
    self._is_sdc_ptr = int(is_sdc_p)
    self._vp_is_sdc = ctypes.c_void_p(self._is_sdc_ptr)
    self._sdc_idx_arr = sdc_idx_arr
    self._sdc_idx_ptr = int(_cuda_ptr(sdc_idx_arr) or 0) if sdc_idx_arr is not None else 0
    self._cache_rg_sp_cuda_pointers(st)
    return True

  def _check_direct_cuda_eligibility(self, st: Any) -> bool:
    if not self._env_supports_direct_cuda():
      return False
    return self._cache_cuda_pointers(st, sdc_idx_arr=None)

  def reset(
      self,
      state: datatypes.SimulatorState,
      rng: jax.Array | None = None,
  ) -> ClosedLoopSession:
    """Resets the session onto a new scenario or batch without mutating ``state``."""
    self.sync()
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    if self._jax_dirty and self._compact_gpu and self._csdc_f32 is not None:
      jax.block_until_ready((self._csdc_f32, self._csdc_v))
    if self._jax_grid_dirty and self._rg_grid_meta is not None:
      jax.block_until_ready(self._rg_grid_meta)
    self._dirty = False
    self._jax_dirty = False
    self._jax_grid_dirty = False
    self._rg_grid_built = False
    self._last_stream = 0
    self._state_exposed = False
    self._prefilled_nonsdc = False
    self._direct_active = False
    self._compact_gpu = False
    self._cpu_active = False
    self._close_cpu_session()
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0
    self._act_ring_slot = 0
    self._act_ring_wrapped = False

    if rng is None and (cpu_ext := self._env_supports_cpu_ext()) is not None:
      log_t, is_sdc = state.log_trajectory, state.object_metadata.is_sdc
      batch_shape = tuple(state.shape)
      b_flat = math.prod(batch_shape) if batch_shape else 1
      if (
          b_flat > 0
          and not isinstance(log_t.x, jax.core.Tracer)
          and log_t.num_objects == int(self._env.config.max_num_objects)
          and log_t.num_objects > 0
          and log_t.num_timesteps >= self._init_steps >= 1
          and _log_is_sdc_ok(log_t, is_sdc)
      ):
        log_bufs = tuple(_as_c_host_array(a) for a in _pae._sim11_args(log_t))
        is_sdc_np = _as_c_host_array(is_sdc)
        rg, sp = state.roadgraph_points, state.sdc_paths
        rg_bufs = (
            tuple(
                _as_c_host_array(a)
                for a in (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.dir_z, rg.ids, rg.types, rg.valid)
            )
            if _rg_ok(rg)
            else None
        )
        sp_bufs = (
            tuple(
                _as_c_host_array(a)
                for a in (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route, sp.ids)
            )
            if _sp_ok(sp, check_ids=True)
            else None
        )
        p_pts = int(rg.num_points) if rg_bufs is not None else 0
        m_paths, l_pts = (int(sp.num_paths), int(sp.num_points_per_path)) if sp_bufs is not None else (0, 0)

        if self._cpu_sess is None:
          self._cpu_sess = cpu_ext.CpuSession()
        dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
        if self._cpu_sess.reset(
            log_bufs, is_sdc_np, rg_bufs, sp_bufs,
            int(b_flat), int(log_t.num_objects), int(log_t.num_timesteps),
            p_pts, m_paths, l_pts, int(self._init_steps),
            0 if self._dyn_kind == 'bicycle' else 1, int(norm_act), int(allow_inj),
            int(self._cpu_math_exact), float(dt), float(max_acc), float(max_steer),
        ):
          self._state, self._batch_shape, self._ts_shape = state, batch_shape, ()
          self._B, self._N, self._T = b_flat, int(log_t.num_objects), int(log_t.num_timesteps)
          self._P, self._M_paths, self._L_pts = p_pts, m_paths, l_pts
          self._t = self._init_steps - 1
          self._cpu_host_refs = (log_bufs, is_sdc_np, rg_bufs, sp_bufs)
          devs = list(log_t.x.devices())
          self._cpu_jax_device = devs[0] if devs else jax.devices('cpu')[0]
          self._cpu_dlpack_fn = _womd_sc._get_raw_dlpack_to_buf()
          if _womd_sc.HAS_C_SCENARIO_DECODER:
            _womd_sc._ensure_slab_pool_configured()
            self._cpu_slab_alloc_fn = getattr(_womd_sc._womd_scenario_c, 'alloc_aligned_slab', None)
          else:
            self._cpu_slab_alloc_fn = None
          self._cpu_exp_act_shape = (*batch_shape, 2 if self._dyn_kind == 'bicycle' else 5)
          self._cpu_active = True
          return self

    # Compact GPU fast path: zero 28-240 MiB full sim_trajectory reset copy!
    if rng is None and self._env_supports_direct_cuda():
      log_t, is_sdc = state.log_trajectory, state.object_metadata.is_sdc
      batch_shape = tuple(state.shape)
      b_flat = math.prod(batch_shape) if batch_shape else 1
      if (
          b_flat > 0
          and not isinstance(log_t.x, jax.core.Tracer)
          and log_t.num_objects == int(self._env.config.max_num_objects)
          and log_t.num_objects > 0
          and log_t.num_timesteps >= self._init_steps >= 1
          and _log_is_sdc_ok(log_t, is_sdc)
          and hasattr(log_t.x, '__cuda_array_interface__')
      ):
        log11 = _pae._sim11_args(log_t)
        jax.block_until_ready((*log11, is_sdc))
        l11_ptrs = tuple(_cuda_ptr(a) for a in log11)
        is_sdc_p = _cuda_ptr(is_sdc)
        if all(p is not None for p in l11_ptrs) and is_sdc_p is not None:
          devs = list(log_t.x.devices())
          jax_dev = devs[0] if devs else None
          dev_id = int(getattr(jax_dev, 'local_hardware_id', jax_dev.id)) if jax_dev is not None else 0
          n_obj = int(log_t.num_objects)
          t_len = int(log_t.num_timesteps)
          if self._ensure_compact_gpu_buffers(b_flat, n_obj, t_len, jax_dev):
            allow_inj = int(self._dyn_params[4])
            multi_flag = ctypes.c_int32(0)
            vp_l11 = tuple(ctypes.c_void_p(int(p)) for p in l11_ptrs)  # type: ignore[arg-type]
            vp_sdc = ctypes.c_void_p(int(is_sdc_p))
            err = int(
                self._direct_lib.WaymaxDirectInitCompactSdc(
                    dev_id,
                    _NULL_VP,
                    vp_l11[0], vp_l11[1], vp_l11[3], vp_l11[4], vp_l11[5], vp_l11[6],
                    vp_sdc,
                    self._vp_csdc_f32, self._vp_csdc_v, self._vp_csdc_idx,
                    self._vp_cnon_sdc_finv, self._vp_cmulti_flag,
                    ctypes.byref(multi_flag),
                    int(b_flat), n_obj, t_len, int(self._init_steps), allow_inj,
                )
            )
            self._check_cuda_err('WaymaxDirectInitCompactSdc', err)
            if multi_flag.value == 0:
              self._state = state
              self._batch_shape = batch_shape
              self._ts_shape = ()
              self._B, self._N, self._T = b_flat, n_obj, t_len
              self._t = self._init_steps - 1
              self._jax_device = jax_dev
              self._device_id = dev_id
              self._log11_ptrs = tuple(int(p) for p in l11_ptrs)  # type: ignore[arg-type]
              self._vp_log11 = vp_l11
              self._is_sdc_ptr = int(is_sdc_p)
              self._vp_is_sdc = vp_sdc
              self._exp_act_shape = (*batch_shape, 2 if self._dyn_kind == 'bicycle' else 5)
              self._cache_rg_sp_cuda_pointers(state)
              self._direct_active = True
              self._compact_gpu = True
              return self

    st = self._jit_reset(state) if rng is None else self._jit_reset(state, rng)
    self._state = st
    self._batch_shape = tuple(st.shape)
    self._ts_shape = tuple(st.timestep.shape)
    self._B = math.prod(self._batch_shape) if self._batch_shape else 1
    self._N = int(st.sim_trajectory.num_objects)
    self._T = int(st.sim_trajectory.num_timesteps)
    ts_np = np.asarray(st.timestep)
    self._t = int(ts_np.flat[0]) if ts_np.size > 0 else (self._init_steps - 1)
    st_devs = list(st.sim_trajectory.x.devices())
    self._jax_device = st_devs[0] if st_devs else None
    self._direct_active = self._check_direct_cuda_eligibility(st)
    if self._direct_active:
      self._exp_act_shape = (*self._batch_shape, 2 if self._dyn_kind == 'bicycle' else 5)
    return self

  def _ensure_stream_order(self, stream_ptr: int) -> None:
    if self._dirty and stream_ptr != self._last_stream:
      self.sync()

  def _begin_direct_torch_stream(self) -> tuple[Any, Any, Any, int]:
    torch_mod = self._torch_mod
    if torch_mod is None:
      torch_mod = _get_torch_required()
      self._torch_mod = torch_mod
    dev = torch_mod.device('cuda', self._device_id)
    cur_stream = torch_mod.cuda.current_stream(dev)
    stream_ptr = int(cur_stream.cuda_stream)
    self._sync_jax_for_direct()
    self._ensure_stream_order(stream_ptr)
    return torch_mod, dev, cur_stream, stream_ptr

  @staticmethod
  def _check_cuda_err(op: str, err: int) -> None:
    if err != 0:
      raise RuntimeError(f'{op} failed with CUDA error {err}')

  def _alloc_cpu_cached(self, kind: str, key: Any, specs: Sequence[tuple[tuple[int, ...], Any]]) -> tuple[list[np.ndarray], Any]:
    k_attr, l_attr = f'_cpu_{kind}_layout_key', f'_cpu_{kind}_layout'
    if getattr(self, k_attr) != key or getattr(self, l_attr) is None:
      setattr(self, l_attr, _prepare_aligned_layout(specs))
      setattr(self, k_attr, key)
    shapes, offsets, dtypes, total_bytes = getattr(self, l_attr)
    alloc_fn = self._cpu_slab_alloc_fn
    return _alloc_aligned_views_precomputed(shapes, offsets, dtypes, total_bytes, alloc_fn), alloc_fn

  def _wrap_cpu_outs(
      self, outs: Sequence[np.ndarray], alloc_fn: Any, *, as_torch: bool, as_numpy: bool = False
  ) -> list[Any]:
    if as_numpy:
      return list(outs)
    if as_torch:
      torch_mod = self._torch_mod or _get_torch_required()
      self._torch_mod = torch_mod
      return [torch_mod.from_numpy(a) for a in outs]
    wrap = self._wrap_cpu_jax_aligned if alloc_fn is not None else self._wrap_cpu_jax
    return [wrap(a) for a in outs]

  def _launch_compact_step(
      self,
      stream_ptr: int,
      act_ptr: int,
      *,
      act_dev_staging: int = 0,
      act_is_host: int = 0,
  ) -> None:
    dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
    if self._dyn_kind == 'bicycle':
      err = int(
          self._direct_lib.WaymaxDirectBicycleStepCompact(
              int(self._device_id),
              ctypes.c_void_p(stream_ptr),
              self._vp_csdc_f32,
              self._vp_csdc_v,
              self._vp_log11[6],
              ctypes.c_void_p(act_ptr),
              ctypes.c_void_p(act_dev_staging),
              self._vp_csdc_idx,
              int(self._B), int(self._N), int(self._T), int(self._t),
              int(act_is_host),
              float(dt), float(max_acc), float(max_steer),
              int(norm_act), int(allow_inj),
          )
      )
    else:
      err = int(
          self._direct_lib.WaymaxDirectStateStepCompact(
              int(self._device_id),
              ctypes.c_void_p(stream_ptr),
              self._vp_csdc_f32,
              self._vp_csdc_v,
              self._vp_log11[6],
              ctypes.c_void_p(act_ptr),
              ctypes.c_void_p(act_dev_staging),
              self._vp_csdc_idx,
              int(self._B), int(self._N), int(self._T), int(self._t),
              int(act_is_host), int(allow_inj),
          )
      )
    self._check_cuda_err('WaymaxDirect compact step', err)
    self._t += 1
    self._dirty = True
    self._last_stream = stream_ptr

  def _launch_direct_step(self, stream_ptr: int, act_ptr: int) -> None:
    if self._compact_gpu:
      self._launch_compact_step(stream_ptr, act_ptr)
      return
    lib, sp, lp = self._direct_lib, self._sim_ptrs, self._log_ptrs
    dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
    sdc_only = self._prefilled_nonsdc and self._sdc_idx_ptr != 0
    ptr_args = (
        (*sp, lp[5], lp[6], act_ptr, self._sdc_idx_ptr)
        if sdc_only
        else (*sp, *lp, act_ptr, self._is_sdc_ptr)
    )
    dims = (int(self._B), int(self._N), int(self._T), int(self._t))
    if self._dyn_kind == 'bicycle':
      fn = lib.WaymaxDirectBicycleStepSdcOnly if sdc_only else lib.WaymaxDirectBicycleStepSdc
      scalars = (*dims, float(dt), float(max_acc), float(max_steer), int(norm_act), int(allow_inj))
    else:
      fn = lib.WaymaxDirectStateStepSdcOnly if sdc_only else lib.WaymaxDirectStateStepSdc
      scalars = (*dims, int(allow_inj))
    err = int(fn(int(self._device_id), ctypes.c_void_p(stream_ptr), *_vps(ptr_args), *scalars))
    self._check_cuda_err('WaymaxDirect step', err)
    self._t += 1
    self._dirty = True
    self._last_stream = stream_ptr

  def step(
      self,
      action: Any,
      rng: jax.Array | None = None,
  ) -> ClosedLoopSession:
    """Advances the episode by 1 step.

    ``action`` may be a PyTorch CUDA ``Tensor``, ``jax.Array``, ``np.ndarray``,
    or :class:`~waymax.datatypes.Action` of shape ``(*batch_shape, action_dim)``.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')

    if self._cpu_active:
      if rng is not None or self._active_math_exact() != self._cpu_math_exact:
        self._close_cpu_session(materialize=True)
      else:
        act_raw = action.data if isinstance(action, datatypes.Action) else action
        if (
            isinstance(act_raw, np.ndarray)
            and act_raw.dtype == np.float32
            and act_raw.shape == self._cpu_exp_act_shape
            and act_raw.flags.c_contiguous
        ):
          self._cpu_sess.step(act_raw)
          self._t += 1
          return self
        if (
            isinstance(act_raw, jax.Array)
            and act_raw.dtype == jnp.float32
            and act_raw.shape == self._cpu_exp_act_shape
            and (mv := memoryview(act_raw)).c_contiguous
        ):
          self._cpu_sess.step(mv)
          self._t += 1
          return self
        if hasattr(act_raw, 'shape') and tuple(act_raw.shape) == self._cpu_exp_act_shape:
          torch_mod = self._torch_mod or _get_torch_if_loaded()
          arr_in = (
              act_raw.detach().cpu().numpy()
              if (torch_mod is not None and isinstance(act_raw, torch_mod.Tensor))
              else act_raw
          )
          self._cpu_sess.step(_as_c_host_array(arr_in, np.float32))
          self._t += 1
          return self
        self._close_cpu_session(materialize=True)

    if self._direct_active and rng is None and self._active_math_exact() == 0:
      act_raw = action.data if isinstance(action, datatypes.Action) else action
      if hasattr(act_raw, 'shape') and tuple(act_raw.shape) == self._exp_act_shape:
        if self._state_exposed and not self._compact_gpu:
          self._clone_private_sim_trajectory()
        if self._direct_active:
          torch_mod = self._torch_mod or _get_torch_if_loaded()
          if torch_mod is not None and isinstance(act_raw, torch_mod.Tensor):
            self._torch_mod = torch_mod
            orig_act = act_raw
            if not act_raw.is_cuda or act_raw.device.index != self._device_id:
              act_raw = act_raw.detach().to(
                  device=torch_mod.device('cuda', self._device_id), dtype=torch_mod.float32
              )
            else:
              act_raw = act_raw.detach()
              if act_raw.dtype != torch_mod.float32:
                act_raw = act_raw.to(torch_mod.float32)
            if not act_raw.is_contiguous():
              act_raw = act_raw.contiguous()
            cur_stream = torch_mod.cuda.current_stream(act_raw.device)
            stream_ptr = int(cur_stream.cuda_stream)
            self._sync_jax_for_direct()
            self._ensure_stream_order(stream_ptr)
            act_raw.record_stream(cur_stream)
            self._launch_direct_step(stream_ptr, int(act_raw.data_ptr()))
            if act_raw is not orig_act:
              self._in_flight_refs.append(act_raw)
            return self

          if isinstance(act_raw, jax.Array) and act_raw.dtype == jnp.float32:
            act_raw = self._ensure_on_jax_device(act_raw)
            if self._compact_gpu:
              self.sync()
              dt, max_acc, max_steer, norm_act, allow_inj = self._dyn_params
              step_fn = _get_jit_compact_step(
                  self._dyn_kind, dt, max_acc, max_steer, norm_act, allow_inj
              )
              out_f32, out_v = step_fn(
                  self._csdc_f32,
                  self._csdc_v,
                  self._state.log_trajectory.valid,
                  act_raw,
                  self._csdc_idx,
                  self._gpu_i32(self._t),
              )
              self._csdc_f32 = out_f32
              self._csdc_v = out_v
              self._t += 1
              self._jax_dirty = True
              return self
            act_raw.block_until_ready()
            if (act_ptr := _cuda_ptr(act_raw)) is not None:
              self._sync_jax_for_direct()
              self._ensure_stream_order(0)
              self._launch_direct_step(0, act_ptr)
              self._in_flight_refs.append(act_raw)
              return self

          if isinstance(act_raw, np.ndarray) and self._compact_gpu:
            act_np = _as_c_host_array(act_raw, np.float32)
            act_nbytes = int(act_np.nbytes)
            stream_ptr, _ = self._ensure_direct_stream()
            self._sync_jax_for_direct()
            self._ensure_stream_order(stream_ptr)
            host_ring, dev_ring, slot_stride = self._ensure_act_ring(act_nbytes)
            slot = self._act_ring_slot
            if slot == 0 and self._act_ring_wrapped and self._dirty:
              self.sync()
            off = slot * slot_stride
            host_slot = np.ndarray((act_np.size,), dtype=np.float32, buffer=host_ring, offset=off)
            np.copyto(host_slot, act_np.ravel())
            self._launch_compact_step(
                stream_ptr,
                int(host_slot.ctypes.data),
                act_dev_staging=dev_ring + off,
                act_is_host=1,
            )
            nxt = slot + 1
            if nxt >= _ACT_RING_SLOTS:
              self._act_ring_slot = 0
              self._act_ring_wrapped = True
            else:
              self._act_ring_slot = nxt
            return self

          if (
              hasattr(act_raw, '__cuda_array_interface__')
              and np.dtype(act_raw.__cuda_array_interface__['typestr']) == np.float32
              and (act_ptr := _cuda_ptr(act_raw)) is not None
          ):
            self._sync_jax_for_direct()
            self._ensure_stream_order(0)
            self._launch_direct_step(0, act_ptr)
            self._in_flight_refs.append(act_raw)
            return self

          if isinstance(act_raw, np.ndarray) and self._jax_device is not None:
            act_j = jax.device_put(
                np.ascontiguousarray(act_raw, dtype=np.float32), self._jax_device
            )
            act_j.block_until_ready()
            if (act_ptr := _cuda_ptr(act_j)) is not None:
              self._sync_jax_for_direct()
              self._ensure_stream_order(0)
              self._launch_direct_step(0, act_ptr)
              self._in_flight_refs.append(act_j)
              return self

    # Fallback path (CPU, math_exact, reactive sim agents, custom dynamics, or
    # non-CUDA / non-float32 / all-object action).
    self.sync()
    if self._compact_gpu:
      self._exit_compact_to_full_state()
    elif self._direct_active:
      cur_ts = self._make_ts()
      if self._prefilled_nonsdc and self._t < self._T - 1:
        masked_sim = _get_jit_mask_after_t()(
            self._state.sim_trajectory, jnp.int32(self._t)
        )
        self._state = self._state.replace(sim_trajectory=masked_sim, timestep=cur_ts)
        self._prefilled_nonsdc = False
      else:
        self._state = self._state.replace(timestep=cur_ts)

    if isinstance(action, datatypes.Action):
      wm_act = (
          jax.tree.map(self._ensure_on_jax_device, action)
          if self._jax_device is not None
          else action
      )
    else:
      torch_mod = self._torch_mod or _get_torch_if_loaded()
      if torch_mod is not None and isinstance(action, torch_mod.Tensor):
        if action.is_cuda:
          act_t = action.detach().contiguous()
          torch_mod.cuda.current_stream(act_t.device).synchronize()
          act_j = jnp.from_dlpack(act_t)
        else:
          act_j = jnp.asarray(action.detach().numpy())
      else:
        act_j = jnp.asarray(action)
      act_j = self._ensure_on_jax_device(act_j)
      if (
          isinstance(self._env, _pae.PlanningAgentEnvironment)
          and act_j.shape[:-1] == (*self._batch_shape, self._N)
      ):
        act_j = datatypes.select_by_onehot(
            act_j, self._state.object_metadata.is_sdc, keepdims=False
        )
      wm_act = datatypes.Action(
          data=act_j,
          valid=self._ensure_on_jax_device(
              jnp.ones((*act_j.shape[:-1], 1), dtype=jnp.bool_)
          ),
      )

    if not self._state_exposed and not self._direct_active:
      sim_traj = self._state.sim_trajectory
      state_shell = self._state.replace(sim_trajectory=None)
      self._state = self._jit_step_donate_sim(sim_traj, state_shell, wm_act, rng)
    else:
      self._state = self._jit_step_nodonate(self._state, wm_act, rng)
      self._state_exposed = False
      if self._direct_active:
        self._jax_dirty = False
        self._jax_read_token = None
        self._direct_active = self._check_direct_cuda_eligibility(self._state)

    self._t += 1
    return self

  def history_window(
      self,
      hist_len: int = 11,
      *,
      as_torch: bool = False,
      as_numpy: bool = False,
  ) -> tuple[Any, Any]:
    """Extracts the most recent ``hist_len`` simulated steps for all agents.

    Returns ``(vals, valid)`` where:
      - ``vals`` has shape ``(*batch_shape, 6, N, hist_len)`` float32
        containing ``(x, y, yaw, vel_x, vel_y, length)``.
      - ``valid`` has shape ``(*batch_shape, N, hist_len)`` bool.
    Timesteps outside ``[0, T - 1]`` are clamped to ``[0, T - 1]``.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    if as_torch and as_numpy:
      raise ValueError('as_torch and as_numpy cannot both be True.')
    hist_len = int(hist_len)
    if hist_len < 1:
      raise ValueError(f'hist_len must be >= 1, got {hist_len}')
    w_start = self._t - hist_len + 1

    if self._cpu_active:
      outs, alloc_fn = self._alloc_cpu_cached(
          'hw',
          (self._batch_shape, self._N, hist_len),
          (((*self._batch_shape, 6, self._N, hist_len), np.float32), ((*self._batch_shape, self._N, hist_len), np.bool_)),
      )
      self._cpu_sess.history_window(hist_len, outs[0], outs[1])
      return tuple(self._wrap_cpu_outs(outs, alloc_fn, as_torch=as_torch, as_numpy=as_numpy))

    if self._compact_gpu:
      allow_inj = int(self._dyn_params[4])
      vp_l = self._vp_log11
      if as_torch:
        torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()
        vals = torch_mod.empty((*self._batch_shape, 6, self._N, hist_len), dtype=torch_mod.float32, device=dev)
        valid = torch_mod.empty((*self._batch_shape, self._N, hist_len), dtype=torch_mod.bool, device=dev)
        self._check_cuda_err(
            'WaymaxDirectSliceWindowCompact',
            int(
                self._direct_lib.WaymaxDirectSliceWindowCompact(
                    int(self._device_id), ctypes.c_void_p(stream_ptr),
                    self._vp_csdc_f32, self._vp_csdc_v, self._vp_csdc_idx, self._vp_cnon_sdc_finv,
                    vp_l[0], vp_l[1], vp_l[5], vp_l[3], vp_l[4], vp_l[8], vp_l[6],
                    ctypes.c_void_p(int(vals.data_ptr())),
                    ctypes.c_void_p(int(valid.data_ptr())),
                    int(self._B), int(self._N), int(self._T), int(hist_len),
                    int(w_start), int(self._init_steps), allow_inj,
                )
            ),
        )
        self._dirty, self._last_stream = True, stream_ptr
        return vals, valid

      if as_numpy:
        stream_ptr, stream_vp = self._ensure_direct_stream()
        self._sync_jax_for_direct()
        self._ensure_stream_order(stream_ptr)
        vals_shape = (*self._batch_shape, 6, self._N, hist_len)
        valid_shape = (*self._batch_shape, self._N, hist_len)
        vals_bytes = math.prod(vals_shape) * 4
        valid_off = (vals_bytes + 63) & ~63
        valid_bytes = math.prod(valid_shape)
        total_bytes = (valid_off + valid_bytes + 63) & ~63
        dev_slab = self._ensure_d2h_dev_slab(total_bytes)
        host_slab = _acquire_d2h_host_slab(total_bytes)
        self._check_cuda_err(
            'WaymaxDirectSliceWindowCompactToHost',
            int(
                self._direct_lib.WaymaxDirectSliceWindowCompactToHost(
                    int(self._device_id), stream_vp,
                    self._vp_csdc_f32, self._vp_csdc_v, self._vp_csdc_idx, self._vp_cnon_sdc_finv,
                    vp_l[0], vp_l[1], vp_l[5], vp_l[3], vp_l[4], vp_l[8], vp_l[6],
                    ctypes.c_void_p(dev_slab), ctypes.c_void_p(int(host_slab.ctypes.data)),
                    int(valid_off), int(total_bytes),
                    int(self._B), int(self._N), int(self._T), int(hist_len),
                    int(w_start), int(self._init_steps), allow_inj,
                )
            ),
        )
        self._dirty = False
        self._in_flight_refs.clear()
        vals_np = np.ndarray(vals_shape, dtype=np.float32, buffer=host_slab, offset=0)
        valid_np = np.ndarray(valid_shape, dtype=np.bool_, buffer=host_slab, offset=valid_off)
        return vals_np, valid_np

      self.sync()
      log_t = self._state.log_trajectory
      vals_j, valid_j = _get_jit_compact_slice_win(
          hist_len, self._init_steps, bool(allow_inj)
      )(
          self._csdc_f32, self._csdc_v, self._csdc_idx, self._cnon_sdc_finv,
          log_t.x, log_t.y, log_t.yaw, log_t.vel_x, log_t.vel_y, log_t.length, log_t.valid,
          self._gpu_i32(w_start),
      )
      self._jax_read_token = valid_j
      return vals_j, valid_j

    if self._direct_active and as_torch:
      torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()
      vals = torch_mod.empty((*self._batch_shape, 6, self._N, hist_len), dtype=torch_mod.float32, device=dev)
      valid = torch_mod.empty((*self._batch_shape, self._N, hist_len), dtype=torch_mod.bool, device=dev)
      sp = self._sim_ptrs
      in_ptrs = (sp[0], sp[1], sp[5], sp[3], sp[4], sp[8], sp[6], int(vals.data_ptr()), int(valid.data_ptr()))
      self._check_cuda_err(
          'WaymaxDirectSliceWindow',
          int(self._direct_lib.WaymaxDirectSliceWindow(
              int(self._device_id), ctypes.c_void_p(stream_ptr), *_vps(in_ptrs),
              int(self._B), int(self._N), int(self._T), int(hist_len), int(w_start),
          )),
      )
      self._dirty, self._last_stream = True, stream_ptr
      return vals, valid

    if self._direct_active and not as_torch:
      self.sync()
      sim_t = self._state.sim_trajectory
      vals_j, valid_j = _get_jit_cuda_hist_win(hist_len)(
          sim_t.x, sim_t.y, sim_t.yaw, sim_t.vel_x, sim_t.vel_y, sim_t.length, sim_t.valid,
          self._gpu_i32(w_start),
      )
      if as_numpy:
        return tuple(jax.device_get((vals_j, valid_j)))
      self._jax_read_token = valid_j
      return vals_j, valid_j

    self.sync()
    sim_t = self._state.sim_trajectory
    vals_j, valid_j = _get_jit_hist_win(hist_len)(
        sim_t.x, sim_t.y, sim_t.yaw, sim_t.vel_x, sim_t.vel_y, sim_t.length, sim_t.valid,
        jnp.int32(w_start),
    )
    if as_torch:
      torch_mod = self._torch_mod or _get_torch_required()
      self._torch_mod = torch_mod
      return _jax_to_torch(vals_j, torch_mod), _jax_to_torch(valid_j, torch_mod)
    if as_numpy:
      return tuple(jax.device_get((vals_j, valid_j)))
    self._jax_read_token = valid_j
    return vals_j, valid_j

  def roadgraph_topk(
      self,
      topk: int = 2000,
      *,
      ref_xy: Any = None,
      as_torch: bool = False,
      as_numpy: bool = False,
  ) -> Any:
    """Returns the ``topk`` closest roadgraph points to SDC (or ``ref_xy``).

    When ``as_torch=True`` on the direct CUDA path (``1 <= topk <= 2048``),
    runs directly on PyTorch's active CUDA stream with zero host sync and
    returns a dict ``{'x','y','z','dir_x','dir_y','dir_z','types','ids','valid'}``
    of PyTorch CUDA tensors. When ``as_numpy=True``, returns the same dict
    of C-contiguous ``np.ndarray``s (using recycled pinned-host DMA on GPU and
    zero-copy views on CPU). When both are ``False``, returns a Waymax
    :class:`~waymax.datatypes.RoadgraphPoints`.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    if as_torch and as_numpy:
      raise ValueError('as_torch and as_numpy cannot both be True.')
    topk = int(topk)

    if self._cpu_active and self._P > 0:
      if topk > self._P:
        raise NotImplementedError('Not enough points in roadgraph.')
      if topk == self._P and not as_torch and not as_numpy:
        return self._state.roadgraph_points
      if topk == self._P and as_numpy:
        rg = self._state.roadgraph_points
        return {k: np.asarray(getattr(rg, k)) for k in _RG_DICT_KEYS}
      if 1 <= topk < self._P:
        ref_np: np.ndarray | None = None
        if ref_xy is not None:
          torch_mod = self._torch_mod or _get_torch_if_loaded()
          if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
            ref_np = _as_c_host_array(
                ref_xy.detach().cpu().numpy(), np.float32
            )
          else:
            ref_np = _as_c_host_array(ref_xy, np.float32)
          exp_ref_shape = (*self._batch_shape, 2)
          if tuple(ref_np.shape) != exp_ref_shape:
            raise ValueError(
                f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_np.shape)}'
            )
        out_shape = (*self._batch_shape, topk)
        dts = (np.float32,) * 6 + (np.int32, np.int32, np.bool_)
        outs, alloc_fn = self._alloc_cpu_cached(
            'rg', (self._batch_shape, topk), [(out_shape, dt) for dt in dts]
        )
        self._cpu_sess.roadgraph_topk(topk, ref_np, outs)
        wrapped = self._wrap_cpu_outs(outs, alloc_fn, as_torch=as_torch, as_numpy=as_numpy)
        if as_torch or as_numpy:
          return dict(zip(_RG_DICT_KEYS, wrapped))
        return datatypes.RoadgraphPoints(
            x=wrapped[0], y=wrapped[1], z=wrapped[2],
            dir_x=wrapped[3], dir_y=wrapped[4], dir_z=wrapped[5],
            ids=wrapped[6], types=wrapped[7], valid=wrapped[8],
        )

    # Certified-exact 2D-grid top-k on compact GPU path!
    if (
        self._compact_gpu
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
    ):
      if as_torch:
        torch_mod, dev, cur_stream, stream_ptr = self._begin_direct_torch_stream()
        self._ensure_rg_grid_direct(stream_ptr)
        ref_vp = _NULL_VP
        ref_t: Any = None
        if ref_xy is not None:
          if isinstance(ref_xy, torch_mod.Tensor):
            ref_t = ref_xy.detach().to(device=dev, dtype=torch_mod.float32).contiguous()
          elif isinstance(ref_xy, jax.Array):
            ref_j = ref_xy if ref_xy.dtype == jnp.float32 else ref_xy.astype(jnp.float32)
            ref_t = _jax_to_torch(ref_j, torch_mod).to(device=dev, dtype=torch_mod.float32).contiguous()
          else:
            ref_t = torch_mod.as_tensor(
                np.ascontiguousarray(ref_xy, dtype=np.float32), dtype=torch_mod.float32, device=dev
            ).contiguous()
          exp_ref_shape = (*self._batch_shape, 2)
          if tuple(ref_t.shape) != exp_ref_shape:
            raise ValueError(f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_t.shape)}')
          ref_t.record_stream(cur_stream)
          ref_vp = ctypes.c_void_p(int(ref_t.data_ptr()))
        out_shape = (*self._batch_shape, topk)
        out_dts = (torch_mod.float32,) * 6 + (torch_mod.int32, torch_mod.int32, torch_mod.bool)
        out_ts = [torch_mod.empty(out_shape, dtype=dt, device=dev) for dt in out_dts]
        self._check_cuda_err(
            'WaymaxDirectRgTopkGrid',
            int(
                self._direct_lib.WaymaxDirectRgTopkGrid(
                    int(self._device_id), ctypes.c_void_p(stream_ptr),
                    *self._vp_rg9_topk,
                    *self._vp_rg_grid,
                    ref_vp, self._vp_csdc_f32, self._vp_csdc_idx,
                    *(ctypes.c_void_p(int(t.data_ptr())) for t in out_ts),
                    int(self._B), int(self._T), int(self._P), int(topk), int(self._t),
                )
            ),
        )
        if ref_t is not None:
          self._in_flight_refs.append(ref_t)
        self._dirty, self._last_stream = True, stream_ptr
        return dict(zip(('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'types', 'ids', 'valid'), out_ts))

      if as_numpy:
        stream_ptr, stream_vp = self._ensure_direct_stream()
        self._sync_jax_for_direct()
        self._ensure_stream_order(stream_ptr)
        self._ensure_rg_grid_direct(stream_ptr)
        ref_vp = _NULL_VP
        ref_staging_vp = _NULL_VP
        ref_is_host = 0
        ref_keep: Any = None
        if ref_xy is not None:
          torch_mod = self._torch_mod or _get_torch_if_loaded()
          if torch_mod is not None and isinstance(ref_xy, torch_mod.Tensor):
            ref_np = _as_c_host_array(ref_xy.detach().cpu().numpy(), np.float32)
          else:
            ref_np = _as_c_host_array(ref_xy, np.float32)
          exp_ref_shape = (*self._batch_shape, 2)
          if tuple(ref_np.shape) != exp_ref_shape:
            raise ValueError(f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_np.shape)}')
          ref_keep = ref_np
          ref_vp = ctypes.c_void_p(int(ref_np.ctypes.data))
          ref_staging_vp = ctypes.c_void_p(self._ensure_ref_dev_buf(ref_np.nbytes))
          ref_is_host = 1
        out_shape = (*self._batch_shape, topk)
        f32_bytes = math.prod(out_shape) * 4
        stride_f32 = (f32_bytes + 63) & ~63
        valid_bytes = math.prod(out_shape)
        total_bytes = (8 * stride_f32 + valid_bytes + 63) & ~63
        dev_slab = self._ensure_d2h_dev_slab(total_bytes)
        host_slab = _acquire_d2h_host_slab(total_bytes)
        self._check_cuda_err(
            'WaymaxDirectRgTopkGridToHost',
            int(
                self._direct_lib.WaymaxDirectRgTopkGridToHost(
                    int(self._device_id), stream_vp,
                    *self._vp_rg9_topk,
                    *self._vp_rg_grid,
                    ref_vp, ref_staging_vp, int(ref_is_host),
                    self._vp_csdc_f32, self._vp_csdc_idx,
                    ctypes.c_void_p(dev_slab), ctypes.c_void_p(int(host_slab.ctypes.data)),
                    int(stride_f32), int(total_bytes),
                    int(self._B), int(self._T), int(self._P), int(topk), int(self._t),
                )
            ),
        )
        del ref_keep
        self._dirty = False
        self._in_flight_refs.clear()
        dts = (np.float32,) * 6 + (np.int32, np.int32, np.bool_)
        return {
            key: np.ndarray(out_shape, dtype=dt, buffer=host_slab, offset=i * stride_f32)
            for i, (key, dt) in enumerate(zip(_RG_DICT_KEYS, dts))
        }

      # JAX compact GPU path with 2D spatial grid!
      self.sync()
      self._ensure_rg_grid_jax()
      has_ext_ref = ref_xy is not None
      rg_pts = self._state.roadgraph_points
      fn = _get_jit_rg_topk_grid(topk, has_ext_ref)
      if has_ext_ref:
        ref_j = self._convert_ref_xy_to_jax(ref_xy)
        out_rg = fn(rg_pts, self._rg_grid_pts, self._rg_grid_offs, self._rg_grid_meta, ref_j)
        self._jax_read_token = out_rg.valid
        return out_rg
      out_rg = fn(
          self._csdc_f32, self._csdc_idx, self._gpu_i32(self._t),
          rg_pts, self._rg_grid_pts, self._rg_grid_offs, self._rg_grid_meta,
      )
      self._jax_read_token = out_rg.valid
      return out_rg

    if (
        self._direct_active
        and as_torch
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
        and (ref_xy is not None or self._sdc_idx_ptr != 0)
    ):
      torch_mod, dev, cur_stream, stream_ptr = self._begin_direct_torch_stream()
      if ref_xy is None:
        ref_t = torch_mod.empty((*self._batch_shape, 2), dtype=torch_mod.float32, device=dev)
        self._check_cuda_err(
            'WaymaxDirectGatherSdcXy',
            int(self._direct_lib.WaymaxDirectGatherSdcXy(
                int(self._device_id), ctypes.c_void_p(stream_ptr),
                *_vps((self._sim_ptrs[0], self._sim_ptrs[1], self._sdc_idx_ptr, int(ref_t.data_ptr()))),
                int(self._B), int(self._N), int(self._T), int(self._t),
            )),
        )
      else:
        if isinstance(ref_xy, torch_mod.Tensor):
          ref_t = ref_xy.detach().to(device=dev, dtype=torch_mod.float32).contiguous()
        elif isinstance(ref_xy, jax.Array):
          ref_j = ref_xy if ref_xy.dtype == jnp.float32 else ref_xy.astype(jnp.float32)
          ref_t = _jax_to_torch(ref_j, torch_mod).to(device=dev, dtype=torch_mod.float32).contiguous()
        else:
          ref_t = torch_mod.as_tensor(np.ascontiguousarray(ref_xy, dtype=np.float32), dtype=torch_mod.float32, device=dev).contiguous()
        exp_ref_shape = (*self._batch_shape, 2)
        if tuple(ref_t.shape) != exp_ref_shape:
          raise ValueError(f'ref_xy shape must be {exp_ref_shape}, got {tuple(ref_t.shape)}')
        ref_t.record_stream(cur_stream)
      out_shape = (*self._batch_shape, topk)
      out_dts = (torch_mod.float32,) * 6 + (torch_mod.int32, torch_mod.int32, torch_mod.bool)
      out_ts = [torch_mod.empty(out_shape, dtype=dt, device=dev) for dt in out_dts]
      self._check_cuda_err(
          'WaymaxDirectRgTopk',
          int(self._direct_lib.WaymaxDirectRgTopk(
              int(self._device_id), ctypes.c_void_p(stream_ptr),
              *self._vp_rg9_topk, ctypes.c_void_p(int(ref_t.data_ptr())),
              *(ctypes.c_void_p(int(t.data_ptr())) for t in out_ts), int(self._B), int(self._P), int(topk),
          )),
      )
      self._in_flight_refs.append(ref_t)
      self._dirty, self._last_stream = True, stream_ptr
      return dict(zip(('x', 'y', 'z', 'dir_x', 'dir_y', 'dir_z', 'types', 'ids', 'valid'), out_ts))

    if (
        self._direct_active
        and not self._compact_gpu
        and not as_torch
        and 1 <= topk <= 2048
        and self._P > topk
        and bool(self._rg_ptrs)
        and self._rg_dz_ptr != 0
        and (ref_xy is not None or self._sdc_idx_arr is not None)
    ):
      self.sync()
      has_ext_ref = ref_xy is not None
      crg_fn = _get_jit_cuda_rg_topk(topk, has_ext_ref)
      rg_pts = self._state.roadgraph_points
      if has_ext_ref:
        ref_j = self._convert_ref_xy_to_jax(ref_xy)
        out_rg = crg_fn(rg_pts, ref_j)
      else:
        sim_t = self._state.sim_trajectory
        out_rg = crg_fn(
            sim_t.x, sim_t.y, self._sdc_idx_arr, self._gpu_i32(self._t), rg_pts
        )
      if as_numpy:
        vals_np = jax.device_get(tuple(getattr(out_rg, k) for k in _RG_DICT_KEYS))
        return dict(zip(_RG_DICT_KEYS, vals_np))
      self._jax_read_token = out_rg.valid
      return out_rg

    # General fallback (e.g., topk == P, topk > 2048, CPU fallback, multi-SDC).
    self.sync()
    has_ext_ref = ref_xy is not None
    rg_fn = _get_jit_rg_topk_fallback(topk, has_ext_ref)
    if has_ext_ref:
      ref_j = self._convert_ref_xy_to_jax(ref_xy)
      filtered = rg_fn(self._state.roadgraph_points, ref_j)
    else:
      st = self._snapshot_state(expose=False)
      filtered = rg_fn(
          st.sim_trajectory.x,
          st.sim_trajectory.y,
          st.object_metadata.is_sdc,
          self._gpu_i32(self._t) if self._direct_active else jnp.int32(self._t),
          st.roadgraph_points,
      )
      if not as_torch and not as_numpy:
        self._jax_read_token = filtered.valid
    if as_torch:
      torch_mod = self._torch_mod or _get_torch_required()
      self._torch_mod = torch_mod
      return {k: _jax_to_torch(getattr(filtered, k), torch_mod) for k in _RG_DICT_KEYS}
    if as_numpy:
      vals_np = jax.device_get(tuple(getattr(filtered, k) for k in _RG_DICT_KEYS))
      return dict(zip(_RG_DICT_KEYS, vals_np))
    return filtered

  def step_metrics(self) -> types.Metrics:
    """Computes single-step ``env.metrics(state)`` at the current timestep."""
    res = self._jit_metrics(self._snapshot_state(expose=False))
    if res and not self._cpu_active:
      self._jax_read_token = next(iter(res.values())).valid
    return res

  def evaluate_metrics(
      self,
      metrics_to_run: Sequence[str] | None = None,
      *,
      rollout_num_steps: int | None = None,
      start_step: int | None = None,
      as_torch: bool = False,
      as_numpy: bool = False,
  ) -> dict[str, Any]:
    """Evaluates all rollout step metrics in a single fused pass.

    When ``as_torch=False`` and ``as_numpy=False`` (default), returns
    ``dict[str, MetricResult]`` with per-field shape
    ``(rollout_num_steps, *batch_shape)``.
    When ``as_torch=True``, returns ``dict[str, tuple[torch.Tensor, torch.Tensor]]``
    mapping ``metric_name -> (value, valid)`` directly on PyTorch's active CUDA
    stream with zero host synchronization when on the direct CUDA path.
    When ``as_numpy=True``, returns ``dict[str, tuple[np.ndarray, np.ndarray]]``
    using recycled pinned-host DMA on GPU and zero-copy views on CPU.
    """
    if self._state is None:
      raise RuntimeError('ClosedLoopSession.reset() must be called first.')
    if as_torch and as_numpy:
      raise ValueError('as_torch and as_numpy cannot both be True.')
    eff_init = self._init_steps
    eff_start = int(start_step) if start_step is not None else eff_init
    eff_steps = (
        int(rollout_num_steps)
        if rollout_num_steps is not None
        else max(1, self._t - eff_start + 1)
    )
    if eff_steps < 1:
      raise ValueError(f'rollout_num_steps must be >= 1, got {eff_steps}')

    if metrics_to_run is not None:
      req_metrics = tuple(metrics_to_run)
    elif hasattr(self._env, 'config'):
      req_metrics = tuple(self._env.config.metrics.metrics_to_run)
    else:
      req_metrics = tuple(_config.MetricsConfig().metrics_to_run)

    if (
        self._cpu_active
        and eff_start >= 0
        and (eff_start + eff_steps - 1) <= self._t
        and self._active_math_exact() == self._cpu_math_exact
    ):
      eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
          self._check_session_metric_mask(req_metrics, platform='cpu')
      )
      if eligible:
        out_shape = (eff_steps, *self._batch_shape)
        active_specs: list[tuple[tuple[int, ...], Any]] = []
        active_slots: list[int] = []
        for idx_m in range(7):
          if mask & (1 << idx_m):
            active_specs.append((out_shape, np.float32))
            active_specs.append((out_shape, np.bool_))
            active_slots.append(idx_m)
        views = _alloc_aligned_host_views(active_specs)
        out_list: list[np.ndarray | None] = [None] * 14
        for pos, idx_m in enumerate(active_slots):
          out_list[2 * idx_m] = views[2 * pos]
          out_list[2 * idx_m + 1] = views[2 * pos + 1]
        self._cpu_sess.evaluate_metrics(
            int(eff_start),
            int(eff_steps),
            int(eff_init),
            int(mask),
            float(kim_dt),
            float(kim_max_acc),
            float(kim_max_steer),
            out_list,
        )
        res_map: dict[str, Any] = {}
        if as_numpy:
          for pos, idx_m in enumerate(active_slots):
            res_map[_STD_METRIC_ORDER[idx_m]] = (views[2 * pos], views[2 * pos + 1])
        elif as_torch:
          torch_mod = self._torch_mod or _get_torch_required()
          self._torch_mod = torch_mod
          for pos, idx_m in enumerate(active_slots):
            res_map[_STD_METRIC_ORDER[idx_m]] = (
                torch_mod.from_numpy(views[2 * pos]),
                torch_mod.from_numpy(views[2 * pos + 1]),
            )
        else:
          for pos, idx_m in enumerate(active_slots):
            res_map[_STD_METRIC_ORDER[idx_m]] = _metrics.MetricResult.create_and_validate(
                self._wrap_cpu_jax(views[2 * pos]),
                self._wrap_cpu_jax(views[2 * pos + 1]),
            )
        if custom_names:
          st = self._materialize_cpu_state()
          custom_res = _evaluate_rollout_metrics(
              st,
              self._env,
              rollout_num_steps=eff_steps,
              start_step=eff_start,
              metrics_to_run=custom_names,
              init_steps=eff_init,
          )
          if as_numpy:
            for k, v in custom_res.items():
              res_map[k] = tuple(jax.device_get((v.value, v.valid)))
          elif as_torch:
            torch_mod = self._torch_mod or _get_torch_required()
            self._torch_mod = torch_mod
            for k, v in custom_res.items():
              res_map[k] = (
                  _jax_to_torch(v.value, torch_mod),
                  _jax_to_torch(v.valid, torch_mod),
              )
          else:
            res_map.update(custom_res)
        return {name: res_map[name] for name in req_metrics}

    # Compact GPU path: handles PyTorch (zero-sync), NumPy (1 pinned DMA), and JAX (zero materialize)!
    if (
        self._compact_gpu
        and eff_start >= 0
        and (eff_start + eff_steps - 1) <= self._t
    ):
      eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
          self._check_session_metric_mask(req_metrics, platform='cuda')
      )
      need_route = bool(mask & _ck._ROUTE_METRIC_MASK)
      need_offroad = bool(mask & 0x01)
      if (
          eligible
          and not custom_names
          and (not need_offroad or bool(self._rg_ptrs))
          and (not need_route or bool(self._sp_ptrs))
      ):
        allow_inj = int(self._dyn_params[4])
        has_sp = 1 if (need_route and bool(self._sp_ptrs)) else 0
        vp_l = self._vp_log11
        vp_rg = self._vp_rg8_met if self._rg_ptrs else (_NULL_VP,) * 8
        vp_sp = self._vp_sp5 if has_sp else (_NULL_VP,) * 5

        if as_torch:
          torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()
          use_grid = need_offroad and self._ensure_rg_grid_direct(stream_ptr)
          vp_g = self._vp_rg_grid if use_grid else (_NULL_VP, _NULL_VP, _NULL_VP)
          in_vps = (
              self._vp_csdc_f32, self._vp_csdc_v, self._vp_csdc_idx, self._vp_cnon_sdc_finv,
              vp_l[0], vp_l[1], vp_l[2], vp_l[5], vp_l[8], vp_l[9], vp_l[6],
              *vp_rg, *vp_g, *vp_sp,
          )
          chunk_results: list[dict[str, tuple[Any, Any]]] = []
          for off in range(0, eff_steps, 128):
            c_len = min(128, eff_steps - off)
            out_shape = (*self._batch_shape, c_len)
            val_bufs: list[Any] = []
            msk_bufs: list[Any] = []
            out_vps: list[ctypes.c_void_p] = []
            for idx_m in range(7):
              if mask & (1 << idx_m):
                vb = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
                mb = torch_mod.empty(out_shape, dtype=torch_mod.bool, device=dev)
                val_bufs.append(vb)
                msk_bufs.append(mb)
                out_vps.extend((ctypes.c_void_p(int(vb.data_ptr())), ctypes.c_void_p(int(mb.data_ptr()))))
              else:
                val_bufs.append(None)
                msk_bufs.append(None)
                out_vps.extend((_NULL_VP, _NULL_VP))
            self._check_cuda_err(
                'WaymaxDirectEvalRolloutMetricsCompact',
                int(
                    self._direct_lib.WaymaxDirectEvalRolloutMetricsCompact(
                        int(self._device_id), ctypes.c_void_p(stream_ptr),
                        *in_vps, *out_vps,
                        int(self._B), int(self._N), int(self._T), int(self._P),
                        int(self._M_paths if has_sp else 0), int(self._L_pts if has_sp else 0),
                        int(eff_start + off), int(c_len), int(eff_init), allow_inj,
                        float(kim_dt), float(kim_max_acc), float(kim_max_steer),
                        int(mask), int(has_sp),
                    )
                ),
            )
            chunk_results.append({
                name: (val_bufs[idx_m].movedim(-1, 0), msk_bufs[idx_m].movedim(-1, 0))
                for idx_m, name in enumerate(_STD_METRIC_ORDER)
                if mask & (1 << idx_m)
            })
          self._dirty = True
          self._last_stream = stream_ptr
          if len(chunk_results) == 1:
            return {name: chunk_results[0][name] for name in req_metrics}
          return {
              name: (
                  torch_mod.cat([c[name][0] for c in chunk_results], dim=0),
                  torch_mod.cat([c[name][1] for c in chunk_results], dim=0),
              )
              for name in req_metrics
          }

        if as_numpy:
          stream_ptr, stream_vp = self._ensure_direct_stream()
          self._sync_jax_for_direct()
          self._ensure_stream_order(stream_ptr)
          use_grid = need_offroad and self._ensure_rg_grid_direct(stream_ptr)
          vp_g = self._vp_rg_grid if use_grid else (_NULL_VP, _NULL_VP, _NULL_VP)
          in_vps = (
              self._vp_csdc_f32, self._vp_csdc_v, self._vp_csdc_idx, self._vp_cnon_sdc_finv,
              vp_l[0], vp_l[1], vp_l[2], vp_l[5], vp_l[8], vp_l[9], vp_l[6],
              *vp_rg, *vp_g, *vp_sp,
          )
          chunk_results_np: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
          for off in range(0, eff_steps, 128):
            c_len = min(128, eff_steps - off)
            out_shape = (*self._batch_shape, c_len)
            specs: list[tuple[tuple[int, ...], Any]] = []
            active_slots: list[int] = []
            for idx_m in range(7):
              if mask & (1 << idx_m):
                specs.append((out_shape, np.float32))
                specs.append((out_shape, np.bool_))
                active_slots.append(idx_m)
            _, offsets, _, total_bytes = _prepare_aligned_layout(specs)
            dev_slab = self._ensure_d2h_dev_slab(total_bytes)
            host_slab = _acquire_d2h_host_slab(total_bytes)
            out_vps = [_NULL_VP] * 14
            for pos, idx_m in enumerate(active_slots):
              out_vps[2 * idx_m] = ctypes.c_void_p(dev_slab + offsets[2 * pos])
              out_vps[2 * idx_m + 1] = ctypes.c_void_p(dev_slab + offsets[2 * pos + 1])
            self._check_cuda_err(
                'WaymaxDirectEvalRolloutMetricsCompact',
                int(
                    self._direct_lib.WaymaxDirectEvalRolloutMetricsCompact(
                        int(self._device_id), stream_vp,
                        *in_vps, *out_vps,
                        int(self._B), int(self._N), int(self._T), int(self._P),
                        int(self._M_paths if has_sp else 0), int(self._L_pts if has_sp else 0),
                        int(eff_start + off), int(c_len), int(eff_init), allow_inj,
                        float(kim_dt), float(kim_max_acc), float(kim_max_steer),
                        int(mask), int(has_sp),
                    )
                ),
            )
            self._check_cuda_err(
                'WaymaxDirectMemcpyD2HAndSync',
                int(
                    self._direct_lib.WaymaxDirectMemcpyD2HAndSync(
                        int(self._device_id), stream_vp,
                        ctypes.c_void_p(int(host_slab.ctypes.data)),
                        ctypes.c_void_p(dev_slab),
                        int(total_bytes),
                    )
                ),
            )
            c_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for pos, idx_m in enumerate(active_slots):
              v_arr = np.ndarray(out_shape, dtype=np.float32, buffer=host_slab, offset=offsets[2 * pos])
              m_arr = np.ndarray(out_shape, dtype=np.bool_, buffer=host_slab, offset=offsets[2 * pos + 1])
              c_map[_STD_METRIC_ORDER[idx_m]] = (np.moveaxis(v_arr, -1, 0), np.moveaxis(m_arr, -1, 0))
            chunk_results_np.append(c_map)
          self._dirty = False
          self._in_flight_refs.clear()
          if len(chunk_results_np) == 1:
            return {name: chunk_results_np[0][name] for name in req_metrics}
          return {
              name: (
                  np.concatenate([c[name][0] for c in chunk_results_np], axis=0),
                  np.concatenate([c[name][1] for c in chunk_results_np], axis=0),
              )
              for name in req_metrics
          }

        # JAX compact GPU path (zero full sim_trajectory materialization!)
        self.sync()
        use_grid = need_offroad and self._ensure_rg_grid_jax()
        log_t = self._state.log_trajectory
        rg = self._state.roadgraph_points
        if self._rg_ptrs and rg is not None:
          rg_args = (rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid)
        else:
          z_f = jnp.zeros((*self._batch_shape, 1), dtype=jnp.float32, device=self._jax_device)
          z_i = jnp.zeros((*self._batch_shape, 1), dtype=jnp.int32, device=self._jax_device)
          z_b = jnp.zeros((*self._batch_shape, 1), dtype=jnp.bool_, device=self._jax_device)
          rg_args = (z_f, z_f, z_f, z_f, z_f, z_i, z_i, z_b)
        if use_grid:
          g_args = (self._rg_grid_pts, self._rg_grid_offs, self._rg_grid_meta)
        else:
          g_args = (
              jnp.zeros((1,), dtype=jnp.float32, device=self._jax_device),
              jnp.zeros((1,), dtype=jnp.int32, device=self._jax_device),
              jnp.zeros((1,), dtype=jnp.float32, device=self._jax_device),
          )
        sp = self._state.sdc_paths
        if has_sp and sp is not None:
          sp_args = (sp.x, sp.y, sp.arc_length, sp.valid, sp.on_route)
        else:
          z_f = jnp.zeros((*self._batch_shape, 1, 1), dtype=jnp.float32, device=self._jax_device)
          z_b = jnp.zeros((*self._batch_shape, 1, 1), dtype=jnp.bool_, device=self._jax_device)
          sp_args = (z_f, z_f, z_f, z_b, z_b)

        chunk_res_j: list[dict[str, _metrics.MetricResult]] = []
        for off in range(0, eff_steps, 128):
          c_len = min(128, eff_steps - off)
          eval_fn = _get_jit_compact_eval_metrics(
              eff_start + off, c_len, eff_init, bool(allow_inj),
              mask, bool(has_sp), bool(use_grid),
              float(kim_dt), float(kim_max_acc), float(kim_max_steer),
          )
          raw14 = eval_fn(
              self._csdc_f32, self._csdc_v, self._csdc_idx, self._cnon_sdc_finv,
              log_t.x, log_t.y, log_t.z, log_t.yaw, log_t.length, log_t.width, log_t.valid,
              *rg_args, *g_args, *sp_args,
          )
          chunk_res_j.append({
              name: _metrics.MetricResult.create_and_validate(
                  raw14[2 * idx_m], raw14[2 * idx_m + 1]
              )
              for idx_m, name in enumerate(_STD_METRIC_ORDER)
              if mask & (1 << idx_m)
          })
        if len(chunk_res_j) == 1:
          out_map = {name: chunk_res_j[0][name] for name in req_metrics}
        else:
          out_map = {
              name: _metrics.MetricResult.create_and_validate(
                  jnp.concatenate([c[name].value for c in chunk_res_j], axis=0),
                  jnp.concatenate([c[name].valid for c in chunk_res_j], axis=0),
              )
              for name in req_metrics
          }
        if out_map:
          self._jax_read_token = next(iter(out_map.values())).valid
        return out_map

    # Non-compact direct CUDA stream path for PyTorch consumers.
    if (
        self._direct_active
        and not self._compact_gpu
        and as_torch
        and eff_start >= 0
        and (not self._prefilled_nonsdc or (eff_start + eff_steps - 1) <= self._t)
    ):
      with _pae._precision_ctx(self._env.config.precision_mode):
        eligible, mask, custom_names, kim_dt, kim_max_acc, kim_max_steer = (
            _pae._check_fused_sdc_cuda_eligibility(
                req_metrics, self._state, require_all7=False
            )
        )
      need_route, need_offroad = bool(mask & _ck._ROUTE_METRIC_MASK), bool(mask & 0x01)
      if (
          eligible
          and not custom_names
          and (not need_offroad or bool(self._rg_ptrs))
          and (not need_route or bool(self._sp_ptrs))
      ):
        torch_mod, dev, _, stream_ptr = self._begin_direct_torch_stream()
        sp, lp = self._sim_ptrs, self._log_ptrs
        rgp = self._rg_ptrs if self._rg_ptrs else (0,) * 8
        has_sp = 1 if (need_route and bool(self._sp_ptrs)) else 0
        spp = self._sp_ptrs if has_sp else (0,) * 5
        in_ptrs = (
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[8], sp[9], sp[6],
            lp[0], lp[1], lp[5], self._is_sdc_ptr, *rgp, *spp,
        )
        chunk_results_legacy: list[dict[str, tuple[Any, Any]]] = []
        for off in range(0, eff_steps, 128):
          c_len = min(128, eff_steps - off)
          out_shape = (*self._batch_shape, c_len)
          val_bufs = []
          msk_bufs = []
          out_ptrs: list[int] = []
          for idx_m in range(7):
            if mask & (1 << idx_m):
              vb = torch_mod.empty(out_shape, dtype=torch_mod.float32, device=dev)
              mb = torch_mod.empty(out_shape, dtype=torch_mod.bool, device=dev)
              val_bufs.append(vb)
              msk_bufs.append(mb)
              out_ptrs.extend((int(vb.data_ptr()), int(mb.data_ptr())))
            else:
              val_bufs.append(None)
              msk_bufs.append(None)
              out_ptrs.extend((0, 0))
          self._check_cuda_err(
              'WaymaxDirectEvalRolloutMetricsSdc',
              int(self._direct_lib.WaymaxDirectEvalRolloutMetricsSdc(
                  int(self._device_id), ctypes.c_void_p(stream_ptr),
                  *_vps(in_ptrs), *_vps(out_ptrs),
                  int(self._B), int(self._N), int(self._T), int(self._P),
                  int(self._M_paths if has_sp else 0), int(self._L_pts if has_sp else 0),
                  int(eff_start + off), int(c_len), int(eff_init),
                  float(kim_dt), float(kim_max_acc), float(kim_max_steer),
                  int(mask), int(has_sp),
              )),
          )
          chunk_results_legacy.append({
              name: (val_bufs[idx_m].movedim(-1, 0), msk_bufs[idx_m].movedim(-1, 0))
              for idx_m, name in enumerate(_STD_METRIC_ORDER)
              if mask & (1 << idx_m)
          })
        self._dirty = True
        self._last_stream = stream_ptr
        if len(chunk_results_legacy) == 1:
          return {name: chunk_results_legacy[0][name] for name in req_metrics}
        return {
            name: (
                torch_mod.cat([c[name][0] for c in chunk_results_legacy], dim=0),
                torch_mod.cat([c[name][1] for c in chunk_results_legacy], dim=0),
            )
            for name in req_metrics
        }

    # General / JAX fallback path.
    st = self._snapshot_state(expose=False)
    active_mode = _mode.get_precision_mode(
        getattr(getattr(self._env, 'config', None), 'precision_mode', None)
    )
    cache_key = (req_metrics, eff_steps, eff_start, eff_init, active_mode)
    eval_fn = self._jit_eval_rollout_cache.get(cache_key)
    if eval_fn is None:
      def _eval(s, _m=req_metrics, _n=eff_steps, _st=eff_start, _in=eff_init):
        return _evaluate_rollout_metrics(
            s,
            self._env,
            rollout_num_steps=_n,
            start_step=_st,
            metrics_to_run=_m,
            init_steps=_in,
        )

      eval_fn = _mode.mode_aware_jit(_eval)
      self._jit_eval_rollout_cache[cache_key] = eval_fn

    res: dict[str, _metrics.MetricResult] = eval_fn(st)
    if as_torch:
      torch_mod = self._torch_mod or _get_torch_required()
      self._torch_mod = torch_mod
      return {
          k: (_jax_to_torch(v.value, torch_mod), _jax_to_torch(v.valid, torch_mod))
          for k, v in res.items()
      }
    if as_numpy:
      keys = list(res.keys())
      pairs = jax.device_get([(res[k].value, res[k].valid) for k in keys])
      return dict(zip(keys, pairs))
    if res and not self._cpu_active:
      self._jax_read_token = next(iter(res.values())).valid
    return res

  def close(self) -> None:
    """Synchronizes pending GPU work and releases cached state references."""
    self.sync()
    if self._jax_read_token is not None:
      jax.block_until_ready(self._jax_read_token)
      self._jax_read_token = None
    self._free_direct_cuda_resources()
    self._state = None
    self._direct_active = False
    self._compact_gpu = False
    self._prefilled_nonsdc = False
    self._jax_dirty = False
    self._jax_grid_dirty = False
    self._rg_grid_built = False
    self._jax_device = None
    self._gpu_i32_cache.clear()
    self._close_cpu_session()
    self._csdc_f32 = None
    self._csdc_v = None
    self._csdc_idx = None
    self._cnon_sdc_finv = None
    self._cmulti_flag = None
    self._csdc_key = ()
    self._rg_grid_pts = None
    self._rg_grid_offs = None
    self._rg_grid_meta = None
    self._rg_grid_key = ()
    self._sim_ptrs = ()
    self._log_ptrs = ()
    self._log11_ptrs = ()
    self._vp_log11 = ()
    self._rg_ptrs = ()
    self._rg_dz_ptr = 0
    self._vp_rg9_topk = ()
    self._vp_rg8_met = ()
    self._sp_ptrs = ()
    self._vp_sp5 = ()
    self._is_sdc_ptr = 0
    self._vp_is_sdc = _NULL_VP
    self._sdc_idx_arr = None
    self._sdc_idx_ptr = 0
    self._in_flight_refs.clear()

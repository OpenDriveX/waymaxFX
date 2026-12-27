# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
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

"""JIT-able geometry util functions on arrays (data_struct agnostic)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from waymax.utils import checks as chex

EPS = 1e-10


def rotation_matrix_2d(angle: jax.Array) -> jax.Array:
  """Returns a 2D rotation matrix with shape ``(*angle.shape, 2, 2)``."""
  angle = jnp.asarray(angle)
  cos = jnp.cos(angle)
  sin = jnp.sin(angle)
  return jnp.stack([cos, -sin, sin, cos], axis=-1).reshape(angle.shape + (2, 2))


@jax.jit
def rotate_points(matrix: jax.Array, points: jax.Array) -> jax.Array:
  """Rotates points by a rotation matrix."""
  prefix_len = matrix.ndim - 2
  chex.assert_equal_shape_prefix((matrix, points), prefix_len)

  num_dof = matrix.shape[-1]
  matrix_p = matrix.reshape(-1, num_dof, num_dof)
  n_pts = math.prod(points.shape[prefix_len:-1])
  points_p = points.reshape(matrix_p.shape[0], n_pts, num_dof)
  if num_dof == 2:
    ox = (
        points_p[..., 0] * matrix_p[:, jnp.newaxis, 0, 0]
        + points_p[..., 1] * matrix_p[:, jnp.newaxis, 0, 1]
    )
    oy = (
        points_p[..., 0] * matrix_p[:, jnp.newaxis, 1, 0]
        + points_p[..., 1] * matrix_p[:, jnp.newaxis, 1, 1]
    )
    return jnp.stack([ox, oy], axis=-1).reshape(points.shape)
  return jnp.einsum(
      'pab,pnb->pna', matrix_p, points_p, precision='float32'
  ).reshape(points.shape)


def invert_se2(pose_matrix: jax.Array) -> jax.Array:
  """Analytical inverse of 2D rigid homogeneous transform(s) ``(..., 3, 3)``.

  Avoids ``jnp.linalg.inv`` LU factorization by exploiting orthogonality of the
  upper-left 2x2 rotation block: ``inv([R, t; 0, 1]) = [R^T, -R^T t; 0, 1]``.
  """
  rot = pose_matrix[..., :2, :2]
  trans = pose_matrix[..., :2, 2:3]
  rot_t = jnp.swapaxes(rot, -1, -2)
  inv_trans = -jnp.matmul(rot_t, trans, precision='float32')
  top = jnp.concatenate([rot_t, inv_trans], axis=-1)
  bottom_row = jnp.broadcast_to(
      jnp.array([0.0, 0.0, 1.0], dtype=pose_matrix.dtype),
      pose_matrix.shape[:-2] + (1, 3),
  )
  return jnp.concatenate([top, bottom_row], axis=-2)


@jax.jit
def pose_from_xy_yaw(
    xy: jax.Array, yaw: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Gets 2D transformation matrix and delta yaw with any prefix shape."""
  prefix_len = xy.ndim - 1
  chex.assert_equal_shape_prefix((xy, yaw), prefix_len)

  pose_yaw = -jnp.asarray(yaw, dtype=jnp.float32)
  c = jnp.cos(pose_yaw)
  s = jnp.sin(pose_yaw)
  xy_f = jnp.asarray(xy, dtype=jnp.float32)
  x = xy_f[..., 0]
  y = xy_f[..., 1]
  tx = -(c * x - s * y)
  ty = -(s * x + c * y)
  zeros = jnp.zeros_like(c)
  ones = jnp.ones_like(c)

  row0 = jnp.stack([c, -s, tx], axis=-1)
  row1 = jnp.stack([s, c, ty], axis=-1)
  row2 = jnp.stack([zeros, zeros, ones], axis=-1)
  pose_matrix = jnp.stack([row0, row1, row2], axis=-2)
  return pose_matrix, pose_yaw


def _transform_points(matrix: jax.Array, pts: jax.Array) -> jax.Array:
  """Direct affine 2D/ND transform without homogeneous padding allocation."""
  dof = pts.shape[-1]
  rot = matrix[:dof, :dof]
  trans = matrix[:dof, dof]
  out_pts = jnp.matmul(pts, rot.T, precision='float32') + trans
  chex.assert_equal_shape((pts, out_pts))
  return out_pts


@jax.jit
@jax.named_scope('transform_points')
def transform_points(pose_matrix: jax.Array, pts: jax.Array) -> jax.Array:
  """Transforms points into new coordinates with any prefix shape."""
  prefix_len = pose_matrix.ndim - 2
  chex.assert_equal_shape_prefix((pose_matrix, pts), prefix_len)
  dof = pts.shape[-1]
  rot = pose_matrix[..., :dof, :dof]
  trans = pose_matrix[..., :dof, dof]
  if prefix_len == 0:
    if dof == 2:
      ox = pts[..., 0] * rot[0, 0] + pts[..., 1] * rot[0, 1] + trans[0]
      oy = pts[..., 0] * rot[1, 0] + pts[..., 1] * rot[1, 1] + trans[1]
      return jnp.stack([ox, oy], axis=-1)
    return jnp.matmul(pts, rot.T, precision='float32') + trans

  rot_p = rot.reshape(-1, dof, dof)
  trans_p = trans.reshape(-1, 1, dof)
  n_pts = math.prod(pts.shape[prefix_len:-1])
  pts_p = pts.reshape(rot_p.shape[0], n_pts, dof)
  if dof == 2:
    ox = (
        pts_p[..., 0] * rot_p[:, jnp.newaxis, 0, 0]
        + pts_p[..., 1] * rot_p[:, jnp.newaxis, 0, 1]
        + trans_p[..., 0]
    )
    oy = (
        pts_p[..., 0] * rot_p[:, jnp.newaxis, 1, 0]
        + pts_p[..., 1] * rot_p[:, jnp.newaxis, 1, 1]
        + trans_p[..., 1]
    )
    return jnp.stack([ox, oy], axis=-1).reshape(pts.shape)
  out_p = jnp.einsum('pnb,pab->pna', pts_p, rot_p, precision='float32') + trans_p
  return out_p.reshape(pts.shape)


def transform_yaw(pose_yaw: jax.Array, yaw: jax.Array) -> jax.Array:
  """Transforms yaw with any prefix shape."""
  return yaw + pose_yaw


@jax.named_scope('transform_trajectories')
def transform_trajectories(
    traj: jax.Array, pose_matrix: jax.Array, pose_yaw: jax.Array
) -> jax.Array:
  """Transforms trajectories by given pose with any prefix shape."""
  prefix_len = pose_matrix.ndim - 2
  chex.assert_equal_shape_prefix((traj, pose_matrix, pose_yaw), prefix_len)

  dof = traj.shape[-1]
  if dof not in (5, 7):
    raise ValueError(
        f'Trajectory must have degree of freedom 5 or 7, got {dof}'
    )

  out_xy = transform_points(pose_matrix, traj[..., :2])
  expand_axes = tuple(range(prefix_len, traj.ndim - 1))
  expanded_yaw = jnp.expand_dims(pose_yaw, axis=expand_axes) if expand_axes else pose_yaw
  out_yaw = traj[..., 4:5] + expanded_yaw[..., jnp.newaxis]
  if dof == 5:
    return jnp.concatenate([out_xy, traj[..., 2:4], out_yaw], axis=-1)

  out_vel_xy = rotate_points(pose_matrix[..., :2, :2], traj[..., 5:7])
  return jnp.concatenate([out_xy, traj[..., 2:4], out_yaw, out_vel_xy], axis=-1)


@jax.named_scope('transform_direction')
def transform_direction(
    pose_matrix: jax.Array, pts_dir: jax.Array
) -> jax.Array:
  """Transforms direction with any prefix shape."""
  prefix_len = pose_matrix.ndim - 2
  chex.assert_equal_shape_prefix((pts_dir, pose_matrix), prefix_len)
  return rotate_points(pose_matrix[..., :2, :2], pts_dir)


def corners_from_bbox(bbox: jax.Array) -> jax.Array:
  """Computes corners for one 5 dof bbox."""
  chex.assert_shape(bbox, (5,))
  c, s = jnp.cos(bbox[4]), jnp.sin(bbox[4])
  hl = bbox[2] * 0.5
  hw = bbox[3] * 0.5
  lc = hl * c
  ls = hl * s
  wc = hw * c
  ws = hw * s
  cx, cy = bbox[0], bbox[1]
  return jnp.array([
      [(lc + ws) + cx, (ls - wc) + cy],
      [(lc - ws) + cx, (ls + wc) + cy],
      [(-lc - ws) + cx, (-ls + wc) + cy],
      [(-lc + ws) + cx, (-ls - wc) + cy],
  ])


def corners_from_bboxes(bboxes: jax.Array) -> jax.Array:
  """Computes corners for 5 dof bboxes with any prefix shape (vectorized, no vmap)."""
  chex.assert_shape(bboxes, (..., 5))
  cx = bboxes[..., 0]
  cy = bboxes[..., 1]
  hl = bboxes[..., 2] * 0.5
  hw = bboxes[..., 3] * 0.5
  yaw = bboxes[..., 4]
  c = jnp.cos(yaw)
  s = jnp.sin(yaw)
  lc = hl * c
  ls = hl * s
  wc = hw * c
  ws = hw * s
  xs = jnp.stack(
      [(lc + ws) + cx, (lc - ws) + cx, (-lc - ws) + cx, (-lc + ws) + cx],
      axis=-1,
  )
  ys = jnp.stack(
      [(ls - wc) + cy, (ls + wc) + cy, (-ls + wc) + cy, (-ls - wc) + cy],
      axis=-1,
  )
  return jnp.stack([xs, ys], axis=-1)


def _sat_overlap_from_precomputed(
    xa: jax.Array,
    ya: jax.Array,
    hla: jax.Array,
    hwa: jax.Array,
    ca: jax.Array,
    sa: jax.Array,
    xb: jax.Array,
    yb: jax.Array,
    hlb: jax.Array,
    hwb: jax.Array,
    cb: jax.Array,
    sb: jax.Array,
    *,
    allow_degenerate: bool = False,
) -> jax.Array:
  """Exact analytical 4-axis 2D OBB SAT without corner tensor materialization.

  Uses ``abs(half_extent)`` to preserve exact upstream corner-projection
  semantics even on unmasked invalid placeholder boxes (``length = width = -1``).
  By default (``allow_degenerate=False``), strictly positive-area overlap is
  required (zero-length or zero-width degenerate boxes return ``False``),
  matching upstream's ``min(max_a, max_b) - max(min_a, min_b) > 0`` definition.
  """
  dx = xb - xa
  dy = yb - ya
  # |cos(yaw_b - yaw_a)| and |sin(yaw_b - yaw_a)|
  r_cc = jnp.abs(ca * cb + sa * sb)
  r_cs = jnp.abs(ca * sb - sa * cb)

  # Project relative center onto A's local axes.
  proj_a1 = jnp.abs(dx * ca + dy * sa)
  proj_a2 = jnp.abs(-dx * sa + dy * ca)
  sep_a1 = proj_a1 < (hla + hlb * r_cc + hwb * r_cs)
  sep_a2 = proj_a2 < (hwa + hlb * r_cs + hwb * r_cc)

  # Project relative center onto B's local axes.
  proj_b1 = jnp.abs(dx * cb + dy * sb)
  proj_b2 = jnp.abs(-dx * sb + dy * cb)
  sep_b1 = proj_b1 < (hlb + hla * r_cc + hwa * r_cs)
  sep_b2 = proj_b2 < (hwb + hla * r_cs + hwa * r_cc)

  ov = sep_a1 & sep_a2 & sep_b1 & sep_b2
  if not allow_degenerate:
    ov = ov & (hla > 0.0) & (hwa > 0.0) & (hlb > 0.0) & (hwb > 0.0)
  return ov


def _unpack_obb(bboxes: jax.Array):
  x = bboxes[..., 0]
  y = bboxes[..., 1]
  hl = 0.5 * jnp.abs(bboxes[..., 2])
  hw = 0.5 * jnp.abs(bboxes[..., 3])
  yaw = bboxes[..., 4]
  return x, y, hl, hw, jnp.cos(yaw), jnp.sin(yaw)


def _upstream_4corner_overlap(
    bboxes_a: jax.Array, bboxes_b: jax.Array
) -> jax.Array:
  """Exact upstream 4-corner global-coordinate projection SAT (algo_exact)."""
  corners_a = corners_from_bboxes(bboxes_a)
  corners_b = corners_from_bboxes(bboxes_b)

  def _proj_overlap(first_yaw, c_first, c_second):
    c = jnp.cos(first_yaw)
    s = jnp.sin(first_yaw)
    # normals_t = [[c, -s], [s, c]]
    # axis 0: x*c + y*s, axis 1: x*(-s) + y*c
    pa0 = c_first[..., 0] * c[..., jnp.newaxis] + c_first[..., 1] * s[..., jnp.newaxis]
    pa1 = c_first[..., 0] * (-s[..., jnp.newaxis]) + c_first[..., 1] * c[..., jnp.newaxis]
    pb0 = c_second[..., 0] * c[..., jnp.newaxis] + c_second[..., 1] * s[..., jnp.newaxis]
    pb1 = c_second[..., 0] * (-s[..., jnp.newaxis]) + c_second[..., 1] * c[..., jnp.newaxis]
    d0 = jnp.minimum(jnp.max(pa0, axis=-1), jnp.max(pb0, axis=-1)) - jnp.maximum(
        jnp.min(pa0, axis=-1), jnp.min(pb0, axis=-1)
    )
    d1 = jnp.minimum(jnp.max(pa1, axis=-1), jnp.max(pb1, axis=-1)) - jnp.maximum(
        jnp.min(pa1, axis=-1), jnp.min(pb1, axis=-1)
    )
    return (d0 > 0) & (d1 > 0)

  non_deg = (
      (bboxes_a[..., 2] != 0.0)
      & (bboxes_a[..., 3] != 0.0)
      & (bboxes_b[..., 2] != 0.0)
      & (bboxes_b[..., 3] != 0.0)
  )
  return (
      non_deg
      & _proj_overlap(bboxes_a[..., 4], corners_a, corners_b)
      & _proj_overlap(bboxes_b[..., 4], corners_b, corners_a)
  )


def has_overlap(bboxes_a: jax.Array, bboxes_b: jax.Array) -> jax.Array:
  """Checks if 5 dof bboxes (with any prefix shape) overlap with each other."""
  chex.assert_shape(bboxes_a, (..., 5))
  chex.assert_equal_shape((bboxes_a, bboxes_b))
  xa, ya, hla, hwa, ca, sa = _unpack_obb(bboxes_a)
  xb, yb, hlb, hwb, cb, sb = _unpack_obb(bboxes_b)
  return _sat_overlap_from_precomputed(
      xa, ya, hla, hwa, ca, sa, xb, yb, hlb, hwb, cb, sb
  )


@jax.named_scope('compute_one_to_all_overlaps')
def compute_one_to_all_overlaps(
    query_bbox: jax.Array,
    all_bboxes: jax.Array,
    *,
    allow_degenerate: bool = False,
) -> jax.Array:
  """Computes OBB overlap between 1 query box ``(..., 5)`` and ``(..., N, 5)``.

  O(N) trig and SAT work — 128x faster than ``compute_pairwise_overlaps`` when
  only one ego/SDC agent's overlaps are needed.
  """
  chex.assert_shape(query_bbox, (..., 5))
  chex.assert_shape(all_bboxes, (..., 5))
  xa, ya, hla, hwa, ca, sa = _unpack_obb(query_bbox[..., jnp.newaxis, :])
  xb, yb, hlb, hwb, cb, sb = _unpack_obb(all_bboxes)
  return _sat_overlap_from_precomputed(
      xa,
      ya,
      hla,
      hwa,
      ca,
      sa,
      xb,
      yb,
      hlb,
      hwb,
      cb,
      sb,
      allow_degenerate=allow_degenerate,
  )


@jax.named_scope('compute_pairwise_overlaps_two_sets')
def compute_pairwise_overlaps_two_sets(
    bboxes_a: jax.Array, bboxes_b: jax.Array
) -> jax.Array:
  """Computes overlaps between ``(..., N_a, L, 5)`` and ``(..., N_b, 1_or_L, 5)``.

  Precomputes trig and half-extents before expanding across ``N_a x N_b``,
  returning shape ``(..., N_a, N_b, L)``.
  """
  xa, ya, hla, hwa, ca, sa = _unpack_obb(bboxes_a)
  xb, yb, hlb, hwb, cb, sb = _unpack_obb(bboxes_b)
  return _sat_overlap_from_precomputed(
      xa[..., :, jnp.newaxis, :],
      ya[..., :, jnp.newaxis, :],
      hla[..., :, jnp.newaxis, :],
      hwa[..., :, jnp.newaxis, :],
      ca[..., :, jnp.newaxis, :],
      sa[..., :, jnp.newaxis, :],
      xb[..., jnp.newaxis, :, :],
      yb[..., jnp.newaxis, :, :],
      hlb[..., jnp.newaxis, :, :],
      hwb[..., jnp.newaxis, :, :],
      cb[..., jnp.newaxis, :, :],
      sb[..., jnp.newaxis, :, :],
  )


@jax.named_scope('compute_pairwise_overlaps')
def compute_pairwise_overlaps(traj: jax.Array) -> jax.Array:
  """Computes an overlap mask among all agent pairs using O(N) precomputed SAT."""
  chex.assert_shape(traj, (..., 5))
  num_agents = traj.shape[-2]
  x, y, hl, hw, c, s = _unpack_obb(traj)
  overlaps = _sat_overlap_from_precomputed(
      x[..., :, jnp.newaxis],
      y[..., :, jnp.newaxis],
      hl[..., :, jnp.newaxis],
      hw[..., :, jnp.newaxis],
      c[..., :, jnp.newaxis],
      s[..., :, jnp.newaxis],
      x[..., jnp.newaxis, :],
      y[..., jnp.newaxis, :],
      hl[..., jnp.newaxis, :],
      hw[..., jnp.newaxis, :],
      c[..., jnp.newaxis, :],
      s[..., jnp.newaxis, :],
  )
  self_mask = jnp.eye(num_agents, dtype=jnp.bool_)
  return jnp.where(self_mask, False, overlaps)


def _project_point_to_polyline_xy(
    qx: jax.Array,
    qy: jax.Array,
    px: jax.Array,
    py: jax.Array,
    poly_valid: jax.Array,
    poly_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Scalar-component polyline projection avoiding xy stack & HBM intermediates."""
  num_pts = px.shape[-1]

  if num_pts == 0:
    return (
        jnp.full(qx.shape, jnp.inf, dtype=px.dtype),
        jnp.zeros(qx.shape, dtype=jnp.int32),
        jnp.zeros(qx.shape, dtype=px.dtype),
        jnp.zeros(qx.shape, dtype=jnp.bool_),
    )
  if num_pts == 1:
    dx = qx[..., jnp.newaxis] - px
    dy = qy[..., jnp.newaxis] - py
    v_sq = jnp.where(poly_valid, dx * dx + dy * dy, jnp.inf)
    v_best = jnp.argmin(v_sq, axis=-1)
    v_min = jnp.take_along_axis(v_sq, v_best[..., jnp.newaxis], axis=-1)[..., 0]
    return (
        v_min,
        v_best.astype(jnp.int32),
        jnp.zeros_like(v_min),
        jnp.zeros_like(v_best, dtype=jnp.bool_),
    )

  # Zero-roll slice pass over the P-1 segments [p_k, p_{k+1}] (plus isolated
  # vertices at k < P-1), followed by an O(1) check of the final vertex P-1.
  # Avoiding jnp.roll/jnp.pad eliminates (..., P) concatenate copies in XLA.
  px_a = px[..., :-1]
  py_a = py[..., :-1]
  v_a = poly_valid[..., :-1]
  seg_valid = v_a & poly_valid[..., 1:]
  if poly_ids is not None:
    seg_valid = seg_valid & (poly_ids[..., :-1] == poly_ids[..., 1:])
  sx = jnp.where(seg_valid, px[..., 1:] - px_a, 0.0)
  sy = jnp.where(seg_valid, py[..., 1:] - py_a, 0.0)
  seg_len_sq = sx * sx + sy * sy

  zero_first = jnp.zeros(poly_valid.shape[:-1] + (1,), dtype=jnp.bool_)
  prev_seg_valid = jnp.concatenate([zero_first, seg_valid[..., :-1]], axis=-1)
  cand_valid = seg_valid | (v_a & (~prev_seg_valid))
  pos_len = seg_valid & (seg_len_sq > EPS)
  sx = jnp.where(pos_len, sx, 0.0)
  sy = jnp.where(pos_len, sy, 0.0)
  inv_len_sq = jnp.where(
      pos_len, 1.0 / jnp.where(pos_len, seg_len_sq, 1.0), 0.0
  )

  rx = qx[..., jnp.newaxis] - px_a
  ry = qy[..., jnp.newaxis] - py_a
  t = jnp.clip((rx * sx + ry * sy) * inv_len_sq, 0.0, 1.0)
  dx = rx - t * sx
  dy = ry - t * sy
  cand_sq = jnp.where(cand_valid, dx * dx + dy * dy, jnp.inf)

  best_idx = jnp.argmin(cand_sq, axis=-1).astype(jnp.int32)
  idx0 = best_idx[..., jnp.newaxis]
  idx1 = (best_idx + 1)[..., jnp.newaxis]
  idx_prev = jnp.maximum(best_idx - 1, 0)[..., jnp.newaxis]

  px_b = jnp.take_along_axis(px, idx0, axis=-1)[..., 0]
  py_b = jnp.take_along_axis(py, idx0, axis=-1)[..., 0]
  px_1 = jnp.take_along_axis(px, idx1, axis=-1)[..., 0]
  py_1 = jnp.take_along_axis(py, idx1, axis=-1)[..., 0]
  v0 = jnp.take_along_axis(poly_valid, idx0, axis=-1)[..., 0]
  v1 = jnp.take_along_axis(poly_valid, idx1, axis=-1)[..., 0]
  v_prev = jnp.take_along_axis(poly_valid, idx_prev, axis=-1)[..., 0]

  is_seg = v0 & v1
  prev_sv_b = (best_idx > 0) & v_prev & v0
  if poly_ids is not None:
    id0 = jnp.take_along_axis(poly_ids, idx0, axis=-1)[..., 0]
    id1 = jnp.take_along_axis(poly_ids, idx1, axis=-1)[..., 0]
    id_prev = jnp.take_along_axis(poly_ids, idx_prev, axis=-1)[..., 0]
    is_seg = is_seg & (id0 == id1)
    prev_sv_b = prev_sv_b & (id_prev == id0)
  is_valid = is_seg | (v0 & (~prev_sv_b))

  sx_b = jnp.where(is_seg, px_1 - px_b, 0.0)
  sy_b = jnp.where(is_seg, py_1 - py_b, 0.0)
  len_sq_b = sx_b * sx_b + sy_b * sy_b
  pos_b = is_seg & (len_sq_b > EPS)
  sx_b = jnp.where(pos_b, sx_b, 0.0)
  sy_b = jnp.where(pos_b, sy_b, 0.0)
  inv_b = jnp.where(pos_b, 1.0 / jnp.where(pos_b, len_sq_b, 1.0), 0.0)

  rx_b = qx - px_b
  ry_b = qy - py_b
  best_t = jnp.clip((rx_b * sx_b + ry_b * sy_b) * inv_b, 0.0, 1.0)
  dx_b = rx_b - best_t * sx_b
  dy_b = ry_b - best_t * sy_b
  min_sq = jnp.where(is_valid, dx_b * dx_b + dy_b * dy_b, jnp.inf)

  # O(1) check of the final vertex P-1 if it is an isolated valid vertex.
  last_sv = poly_valid[..., -2] & poly_valid[..., -1]
  if poly_ids is not None:
    last_sv = last_sv & (poly_ids[..., -2] == poly_ids[..., -1])
  last_iso = poly_valid[..., -1] & (~last_sv)
  dlx = qx - px[..., -1]
  dly = qy - py[..., -1]
  last_sq = jnp.where(last_iso, dlx * dlx + dly * dly, jnp.inf)
  take_last = last_iso & (~jnp.isnan(min_sq)) & (jnp.isnan(last_sq) | (last_sq < min_sq))

  min_sq = jnp.where(take_last, last_sq, min_sq)
  best_idx = jnp.where(take_last, jnp.int32(num_pts - 1), best_idx)
  is_seg = jnp.where(take_last, False, is_seg)
  return min_sq, best_idx, jnp.where(is_seg, best_t, 0.0), is_seg


def _polyline_min_sq_xy(
    qx: jax.Array,
    qy: jax.Array,
    px: jax.Array,
    py: jax.Array,
    poly_valid: jax.Array,
    poly_ids: jax.Array | None = None,
) -> jax.Array:
  """Minimum squared 2D distance from query point(s) to polyline(s).

  Mathematically identical to ``_project_point_to_polyline_xy(...)[0]`` while
  avoiding ``argmin``, ``prev_seg_valid`` concatenation, and post-argmin
  ``take_along_axis`` gathers when only the minimum squared distance is needed.
  """
  num_pts = px.shape[-1]
  if num_pts == 0:
    return jnp.full(qx.shape, jnp.inf, dtype=px.dtype)
  if num_pts == 1:
    dx = qx - px[..., 0]
    dy = qy - py[..., 0]
    return jnp.where(poly_valid[..., 0], dx * dx + dy * dy, jnp.inf)

  px_a = px[..., :-1]
  py_a = py[..., :-1]
  v_a = poly_valid[..., :-1]
  seg_valid = v_a & poly_valid[..., 1:]
  if poly_ids is not None:
    seg_valid = seg_valid & (poly_ids[..., :-1] == poly_ids[..., 1:])
  sx = jnp.where(seg_valid, px[..., 1:] - px_a, 0.0)
  sy = jnp.where(seg_valid, py[..., 1:] - py_a, 0.0)
  seg_len_sq = sx * sx + sy * sy
  pos_len = seg_valid & (seg_len_sq > EPS)
  sx = jnp.where(pos_len, sx, 0.0)
  sy = jnp.where(pos_len, sy, 0.0)
  inv_len_sq = jnp.where(
      pos_len, 1.0 / jnp.where(pos_len, seg_len_sq, 1.0), 0.0
  )

  rx = qx[..., jnp.newaxis] - px_a
  ry = qy[..., jnp.newaxis] - py_a
  t = jnp.clip((rx * sx + ry * sy) * inv_len_sq, 0.0, 1.0)
  dx = rx - t * sx
  dy = ry - t * sy
  cand_sq = jnp.where(v_a, dx * dx + dy * dy, jnp.inf)
  min_sq = jnp.min(cand_sq, axis=-1)

  dlx = qx - px[..., -1]
  dly = qy - py[..., -1]
  last_sq = jnp.where(poly_valid[..., -1], dlx * dlx + dly * dly, jnp.inf)
  return jnp.minimum(min_sq, last_sq)


def project_point_to_polyline(
    query_xy: jax.Array,
    poly_xy: jax.Array,
    poly_valid: jax.Array,
    poly_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Continuous projection of query point(s) onto piecewise-linear polyline(s).

  Args:
    query_xy: ``(..., 2)`` query 2D coordinate(s).
    poly_xy: ``(..., P, 2)`` polyline vertices along axis ``-2``.
    poly_valid: ``(..., P)`` boolean validity mask for vertices.
    poly_ids: Optional ``(..., P)`` integer feature IDs; segments only connect
      consecutive vertices with equal ID.

  Returns:
    ``(min_sq_dist, best_seg_idx, best_t, best_is_seg)`` where:
      - ``min_sq_dist``: ``(...)`` minimum squared Euclidean distance to the
        continuous piecewise-linear curve (or ``inf`` if no valid vertex exists).
      - ``best_seg_idx``: ``(...)`` int32 index ``k`` of the closest segment
        ``[p_k, p_{k+1}]`` (or vertex ``k`` when ``best_is_seg`` is False).
      - ``best_t``: ``(...)`` float32 interpolation factor ``t in [0, 1]`` along
        segment ``[p_k, p_{k+1}]`` (``0.0`` for isolated vertex match).
      - ``best_is_seg``: ``(...)`` bool indicating whether the closest match is
        on segment ``(k, k+1)`` vs an isolated vertex ``k``.
  """
  return _project_point_to_polyline_xy(
      query_xy[..., 0],
      query_xy[..., 1],
      poly_xy[..., 0],
      poly_xy[..., 1],
      poly_valid,
      poly_ids,
  )


def wrap_yaws(yaws: jax.typing.ArrayLike) -> jax.Array:
  """Wraps yaw angles between -pi (inclusive) and pi (exclusive) radians."""
  yaws_arr = jnp.asarray(yaws)
  wrapped = (yaws_arr + jnp.pi) % (2 * jnp.pi) - jnp.pi
  if wrapped.dtype == jnp.float64:
    wrapped = jnp.where(wrapped >= jnp.pi, -jnp.pi, wrapped)
  return wrapped

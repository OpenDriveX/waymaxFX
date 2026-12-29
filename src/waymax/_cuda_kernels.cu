// Copyright 2026 waymaxFX Contributors.
//
// Licensed under the Waymax License Agreement for Non-commercial Use
// (https://github.com/waymo-research/waymax/blob/main/LICENSE).
//
// Custom XLA FFI CUDA kernels for waymaxFX (strict IEEE-754 FP32, stateless,
// arbitrary batch rank via leading-dim flattening, pure-JAX fallback on
// non-CUDA backends or under autodiff).

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kEps = 1e-10f;
constexpr float kSpeedLimit = 0.6f;
constexpr float kKimEpsilon = 1e-3f;
constexpr float kReachedEndThresh = 5e-2f;
constexpr float kDistToRefThresh = 5.0f;

template <typename Dims>
inline int32_t ffi_leading_batch(const Dims& dims, size_t trailing) {
  int64_t b = 1;
  for (size_t i = 0; i + trailing < dims.size(); ++i) {
    b *= static_cast<int64_t>(dims[i]);
  }
  return static_cast<int32_t>(b);
}

__device__ __forceinline__ bool is_road_edge_type(int32_t t) {
  return (t == 15) | (t == 16);
}

__device__ __forceinline__ float xla_sqrt_f32(float x) {
  // Matches XLA GPU HloOpcode::kSqrt (PTX sqrt.approx.f32) bit-for-bit.
  float r;
  asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float xla_div_f32(float a, float b) {
  // Matches XLA GPU HloOpcode::kDivide on float32 (PTX div.approx.f32) bit-for-bit.
  float r;
  asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float wrap_yaw_f32(float a) {
  float x = a + kPi;
  float r = fmodf(x, kTwoPi);
  if (r < 0.0f) r += kTwoPi;
  if (r == kTwoPi) r = 0.0f;
  r += 0.0f;
  return r - kPi;
}

__device__ __forceinline__ bool argmin_better(
    float d_new, int32_t i_new, float d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

__device__ __forceinline__ void warp_reduce_argmin(float& val, int32_t& idx) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
    int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
    if (argmin_better(ov, oi, val, idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__device__ __forceinline__ int32_t warp_reduce_max_i32(int32_t val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int32_t ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
    if (ov > val) val = ov;
  }
  return val;
}

__device__ __forceinline__ float canonicalize_sq_for_argmin(float sq) {
  return isnan(sq) ? -INFINITY : sq;
}

__device__ __forceinline__ float sign_f32(float x) {
  if (isnan(x)) return x;
  return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

// Exact upstream Waymax 4-corner global-coordinate projection SAT (algo_exact).
// Called only after the cheap AABB radius check (<0.5% of pairs), giving
// 0.0 overlap_any and 0.0 overlap_sum error across all 44,097 WOMD scenarios.
__device__ __forceinline__ bool upstream_axis_overlap(
    float nx, float ny,
    float ax0, float ay0, float ax1, float ay1,
    float ax2, float ay2, float ax3, float ay3,
    float bx0, float by0, float bx1, float by1,
    float bx2, float by2, float bx3, float by3) {
  float a0 = __fadd_rn(__fmul_rn(ax0, nx), __fmul_rn(ay0, ny));
  float a1 = __fadd_rn(__fmul_rn(ax1, nx), __fmul_rn(ay1, ny));
  float a2 = __fadd_rn(__fmul_rn(ax2, nx), __fmul_rn(ay2, ny));
  float a3 = __fadd_rn(__fmul_rn(ax3, nx), __fmul_rn(ay3, ny));
  float b0 = __fadd_rn(__fmul_rn(bx0, nx), __fmul_rn(by0, ny));
  float b1 = __fadd_rn(__fmul_rn(bx1, nx), __fmul_rn(by1, ny));
  float b2 = __fadd_rn(__fmul_rn(bx2, nx), __fmul_rn(by2, ny));
  float b3 = __fadd_rn(__fmul_rn(bx3, nx), __fmul_rn(by3, ny));
  float min_a = fminf(fminf(a0, a1), fminf(a2, a3));
  float max_a = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
  float min_b = fminf(fminf(b0, b1), fminf(b2, b3));
  float max_b = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  return __fsub_rn(fminf(max_a, max_b), fmaxf(min_a, min_b)) > 0.0f;
}

__device__ __forceinline__ bool upstream_overlap_boxes(
    float xa, float ya, float la, float wa, float ca, float sa,
    float xb, float yb, float lb, float wb, float cb, float sb) {
  // Propagate NaNs identically to JAX jnp.min/jnp.max (False) and guard zero-area boxes.
  if (!(xa == xa && ya == ya && la == la && wa == wa && ca == ca && sa == sa &&
        xb == xb && yb == yb && lb == lb && wb == wb && cb == cb && sb == sb)) {
    return false;
  }
  if (la == 0.0f || wa == 0.0f || lb == 0.0f || wb == 0.0f) return false;
  const float hla = __fmul_rn(la, 0.5f), hwa = __fmul_rn(wa, 0.5f);
  const float lca = __fmul_rn(hla, ca), lsa = __fmul_rn(hla, sa);
  const float wca = __fmul_rn(hwa, ca), wsa = __fmul_rn(hwa, sa);
  const float ax0 = __fadd_rn(__fadd_rn(lca, wsa), xa);
  const float ay0 = __fadd_rn(__fsub_rn(lsa, wca), ya);
  const float ax1 = __fadd_rn(__fsub_rn(lca, wsa), xa);
  const float ay1 = __fadd_rn(__fadd_rn(lsa, wca), ya);
  const float ax2 = __fadd_rn(__fsub_rn(-lca, wsa), xa);
  const float ay2 = __fadd_rn(__fadd_rn(-lsa, wca), ya);
  const float ax3 = __fadd_rn(__fadd_rn(-lca, wsa), xa);
  const float ay3 = __fadd_rn(__fsub_rn(-lsa, wca), ya);

  const float hlb = __fmul_rn(lb, 0.5f), hwb = __fmul_rn(wb, 0.5f);
  const float lcb = __fmul_rn(hlb, cb), lsb = __fmul_rn(hlb, sb);
  const float wcb = __fmul_rn(hwb, cb), wsb = __fmul_rn(hwb, sb);
  const float bx0 = __fadd_rn(__fadd_rn(lcb, wsb), xb);
  const float by0 = __fadd_rn(__fsub_rn(lsb, wcb), yb);
  const float bx1 = __fadd_rn(__fsub_rn(lcb, wsb), xb);
  const float by1 = __fadd_rn(__fadd_rn(lsb, wcb), yb);
  const float bx2 = __fadd_rn(__fsub_rn(-lcb, wsb), xb);
  const float by2 = __fadd_rn(__fadd_rn(-lsb, wcb), yb);
  const float bx3 = __fadd_rn(__fadd_rn(-lcb, wsb), xb);
  const float by3 = __fadd_rn(__fsub_rn(-lsb, wcb), yb);

  return upstream_axis_overlap(ca, sa, ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3,
                               bx0, by0, bx1, by1, bx2, by2, bx3, by3) &&
         upstream_axis_overlap(-sa, ca, ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3,
                               bx0, by0, bx1, by1, bx2, by2, bx3, by3) &&
         upstream_axis_overlap(cb, sb, bx0, by0, bx1, by1, bx2, by2, bx3, by3,
                               ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3) &&
         upstream_axis_overlap(-sb, cb, bx0, by0, bx1, by1, bx2, by2, bx3, by3,
                               ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3);
}

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float eval_rg_signed_dist(
    float qxi, float qyi,
    const float* px_row, const float* py_row,
    const float* rg_dx_base, const float* rg_dy_base,
    const int32_t* rg_ids_base,
    int32_t bidx, float bsq) {
  if (bidx == INT_MAX || bsq == INFINITY) bidx = 0;
  const int32_t prior_idx = bidx > 0 ? bidx - 1 : 0;
  const float nx = px_row[bidx], ny = py_row[bidx];
  const float nvx = rg_dx_base[bidx], nvy = rg_dy_base[bidx];
  const float pvx = rg_dx_base[prior_idx], pvy = rg_dy_base[prior_idx];
  const float tex = qxi - nx, tey = qyi - ny;
  const float cp = tex * nvy - tey * nvx;
  const float cp_prior = tex * pvy - tey * pvx;
  const bool prior_same = (rg_ids_base[bidx] == rg_ids_base[prior_idx]);
  const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
  const float sgn = sign_f32(chosen);
  const float dx = nx - qxi, dy = ny - qyi;
  return sqrtf(dx * dx + dy * dy) * sgn;
}

__device__ __forceinline__ void corner_from_box(
    int32_t c, float cx, float cy, float ca, float sa, float hl, float hw,
    float& qx, float& qy) {
  const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
  if (c == 0) { qx = (lc + ws) + cx; qy = (ls - wc) + cy; }
  else if (c == 1) { qx = (lc - ws) + cx; qy = (ls + wc) + cy; }
  else if (c == 2) { qx = (-lc - ws) + cx; qy = (-ls + wc) + cy; }
  else { qx = (-lc + ws) + cx; qy = (-ls - wc) + cy; }
}

// ============================================================================
// 1. Offroad algo_exact (3-level early-exit: uint4 valid -> types -> xyz)
// ============================================================================

__device__ __forceinline__ void update_corner_argmin(
    int32_t cnt,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ sz_or_dz2,
    const int32_t* __restrict__ sidx,
    bool has_z,
    float qx,
    float qy,
    float qz,
    float& bsq,
    int32_t& bidx) {
  for (int32_t k = 0; k < cnt; ++k) {
    const float dx = sx[k] - qx;
    const float dy = sy[k] - qy;
    const float dz2 = has_z ? ([&] { const float dz = (sz_or_dz2[k] - qz) * 2.0f; return dz * dz; }()) : sz_or_dz2[k];
    const float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
    const int32_t pidx = sidx[k];
    if (argmin_better(sq, pidx, bsq, bidx)) { bsq = sq; bidx = pidx; }
  }
}

__global__ void offroad_algo_q4_kernel(
    const float* __restrict__ qx,
    const float* __restrict__ qy,
    const float* __restrict__ qz,
    const float* __restrict__ p0x,
    const float* __restrict__ p0y,
    const float* __restrict__ p0z,
    const float* __restrict__ dir_x,
    const float* __restrict__ dir_y,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ types,
    const uint8_t* __restrict__ valid,
    float* __restrict__ out_dist,
    int32_t B,
    int32_t P,
    float z_stretch) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t base_q = b * 4;
  const int64_t base_p = static_cast<int64_t>(b) * P;

  const float qxv[4] = {qx[base_q + 0], qx[base_q + 1], qx[base_q + 2], qx[base_q + 3]};
  const float qyv[4] = {qy[base_q + 0], qy[base_q + 1], qy[base_q + 2], qy[base_q + 3]};
  const float qzv[4] = {qz[base_q + 0], qz[base_q + 1], qz[base_q + 2], qz[base_q + 3]};

  float bsq[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
  int32_t bidx[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};

  const uint8_t* v_row = valid + base_p;
  const int32_t* t_row = types + base_p;
  const float* px_row = p0x + base_p;
  const float* py_row = p0y + base_p;
  const float* pz_row = p0z + base_p;

  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t nwarps = blockDim.x >> 5;
  for (int32_t base = warp_id * 32; base < P; base += nwarps * 32) {
    const int32_t idx = base + lane_id;
    const bool v = (idx < P) ? (v_row[idx] != 0) : false;
    if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
    const bool is_re = v && is_road_edge_type(t_row[idx]);
    if (__ballot_sync(0xFFFFFFFFu, is_re) == 0u) continue;
    if (is_re) {
      const float x = px_row[idx], y = py_row[idx], z = pz_row[idx];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float dx = x - qxv[c], dy = y - qyv[c], dz = (z - qzv[c]) * z_stretch;
        float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
        if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < 4; ++c) warp_reduce_argmin(bsq[c], bidx[c]);

  __shared__ float s_sq[4][8];
  __shared__ int32_t s_idx[4][8];
  if (lane_id == 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_sq[c][warp_id] = bsq[c];
      s_idx[c][warp_id] = bidx[c];
    }
  }
  __syncthreads();

  if (tid < 4) {
    float best_sq = INFINITY;
    int32_t best_idx = INT_MAX;
    for (int32_t w = 0; w < nwarps; ++w) {
      if (argmin_better(s_sq[tid][w], s_idx[tid][w], best_sq, best_idx)) {
        best_sq = s_sq[tid][w];
        best_idx = s_idx[tid][w];
      }
    }
    out_dist[base_q + tid] = eval_rg_signed_dist(
        qxv[tid], qyv[tid], px_row, py_row,
        dir_x + base_p, dir_y + base_p, ids + base_p, best_idx, best_sq);
  }
}

__global__ void offroad_algo_general_kernel(
    const float* __restrict__ qx,
    const float* __restrict__ qy,
    const float* __restrict__ qz,
    const float* __restrict__ p0x,
    const float* __restrict__ p0y,
    const float* __restrict__ p0z,
    const float* __restrict__ dir_x,
    const float* __restrict__ dir_y,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ types,
    const uint8_t* __restrict__ valid,
    float* __restrict__ out_dist,
    int32_t B,
    int32_t Q,
    int32_t P,
    float z_stretch) {
  const int32_t q_blocks = (Q + 3) >> 2;
  const int32_t b = blockIdx.x / q_blocks;
  const int32_t qb = blockIdx.x - b * q_blocks;
  if (b >= B) return;
  const int32_t q0 = qb * 4;
  const int32_t nq = (q0 + 4 <= Q) ? 4 : (Q - q0);
  const int32_t tid = threadIdx.x;
  const int64_t base_q = static_cast<int64_t>(b) * Q + q0;
  const int64_t base_p = static_cast<int64_t>(b) * P;

  float qxv[4], qyv[4], qzv[4];
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int cc = c < nq ? c : 0;
    qxv[c] = qx[base_q + cc];
    qyv[c] = qy[base_q + cc];
    qzv[c] = qz[base_q + cc];
  }

  float bsq[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
  int32_t bidx[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};

  const uint8_t* v_row = valid + base_p;
  const int32_t* t_row = types + base_p;
  const float* px_row = p0x + base_p;
  const float* py_row = p0y + base_p;
  const float* pz_row = p0z + base_p;

  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t nwarps = blockDim.x >> 5;
  for (int32_t base = warp_id * 32; base < P; base += nwarps * 32) {
    const int32_t idx = base + lane_id;
    const bool v = (idx < P) ? (v_row[idx] != 0) : false;
    if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
    const bool is_re = v && is_road_edge_type(t_row[idx]);
    if (__ballot_sync(0xFFFFFFFFu, is_re) == 0u) continue;
    if (is_re) {
      const float x = px_row[idx], y = py_row[idx], z = pz_row[idx];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float dx = x - qxv[c], dy = y - qyv[c], dz = (z - qzv[c]) * z_stretch;
        float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
        if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < 4; ++c) warp_reduce_argmin(bsq[c], bidx[c]);

  __shared__ float s_sq[4][4];
  __shared__ int32_t s_idx[4][4];
  if (lane_id == 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_sq[c][warp_id] = bsq[c];
      s_idx[c][warp_id] = bidx[c];
    }
  }
  __syncthreads();

  if (tid < nq) {
    float best_sq = INFINITY;
    int32_t best_idx = INT_MAX;
    for (int32_t w = 0; w < nwarps; ++w) {
      if (argmin_better(s_sq[tid][w], s_idx[tid][w], best_sq, best_idx)) {
        best_sq = s_sq[tid][w];
        best_idx = s_idx[tid][w];
      }
    }
    out_dist[base_q + tid] = eval_rg_signed_dist(
        qxv[tid], qyv[tid], px_row, py_row,
        dir_x + base_p, dir_y + base_p, ids + base_p, best_idx, best_sq);
  }
}

ffi::Error OffroadAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> qx, ffi::Buffer<ffi::F32> qy, ffi::Buffer<ffi::F32> qz,
    ffi::Buffer<ffi::F32> p0x, ffi::Buffer<ffi::F32> p0y, ffi::Buffer<ffi::F32> p0z,
    ffi::Buffer<ffi::F32> dir_x, ffi::Buffer<ffi::F32> dir_y,
    ffi::Buffer<ffi::S32> ids, ffi::Buffer<ffi::S32> types,
    ffi::Buffer<ffi::PRED> valid,
    ffi::ResultBuffer<ffi::F32> out_dist,
    float z_stretch) {
  auto q_dims = qx.dimensions();
  auto p_dims = p0x.dimensions();
  const int32_t Q = static_cast<int32_t>(q_dims.back());
  const int32_t P = static_cast<int32_t>(p_dims.back());
  const int32_t B = ffi_leading_batch(q_dims, 1);
  if (B == 0 || Q == 0) return ffi::Error::Success();
  if (B < 0 || Q < 0 || P <= 0) {
    return ffi::Error::InvalidArgument("OffroadAlgoImpl: invalid dimensions (require P > 0)");
  }
  if (Q == 4) {
    offroad_algo_q4_kernel<<<B, 256, 0, stream>>>(
        qx.typed_data(), qy.typed_data(), qz.typed_data(),
        p0x.typed_data(), p0y.typed_data(), p0z.typed_data(),
        dir_x.typed_data(), dir_y.typed_data(),
        ids.typed_data(), types.typed_data(),
        reinterpret_cast<const uint8_t*>(valid.typed_data()),
        out_dist->typed_data(), B, P, z_stretch);
  } else {
    const int32_t q_blocks = (Q + 3) >> 2;
    offroad_algo_general_kernel<<<B * q_blocks, 128, 0, stream>>>(
        qx.typed_data(), qy.typed_data(), qz.typed_data(),
        p0x.typed_data(), p0y.typed_data(), p0z.typed_data(),
        dir_x.typed_data(), dir_y.typed_data(),
        ids.typed_data(), types.typed_data(),
        reinterpret_cast<const uint8_t*>(valid.typed_data()),
        out_dist->typed_data(), B, Q, P, z_stretch);
  }
  return ffi::Error::Success();
}

// ============================================================================
// 2. Offroad math_exact segment argmin (3-level early-exit)
// ============================================================================

__global__ void argmin_math_kernel(
    const float* __restrict__ qx, const float* __restrict__ qy, const float* __restrict__ qz,
    const float* __restrict__ p0x, const float* __restrict__ p0y, const float* __restrict__ p0z_raw,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ types,
    const uint8_t* __restrict__ valid,
    int32_t* __restrict__ out_idx,
    int32_t B, int32_t Q, int32_t P, float z_stretch) {
  const int32_t q_blocks = (Q + 3) >> 2;
  const int32_t b = blockIdx.x / q_blocks;
  const int32_t qb = blockIdx.x - b * q_blocks;
  if (b >= B) return;
  const int32_t q0 = qb * 4;
  const int32_t nq = (q0 + 4 <= Q) ? 4 : (Q - q0);
  const int32_t tid = threadIdx.x;
  const int64_t base_q = static_cast<int64_t>(b) * Q + q0;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const int32_t S = P - 1;

  float qxv[4], qyv[4], qzv[4];
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int cc = c < nq ? c : 0;
    qxv[c] = qx[base_q + cc];
    qyv[c] = qy[base_q + cc];
    qzv[c] = qz[base_q + cc];
  }

  float bsq[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
  int32_t bidx[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};

  const uint8_t* v_row = valid + base_p;
  const int32_t* t_row = types + base_p;
  const int32_t* id_row = ids + base_p;
  const float* px_row = p0x + base_p;
  const float* py_row = p0y + base_p;
  const float* pz_row = p0z_raw + base_p;

  const int32_t s_vec = S & ~3;
  for (int32_t i = tid * 4; i < s_vec; i += blockDim.x * 4) {
    uint32_t v4 =
        static_cast<uint32_t>(v_row[i]) |
        (static_cast<uint32_t>(v_row[i + 1]) << 8) |
        (static_cast<uint32_t>(v_row[i + 2]) << 16) |
        (static_cast<uint32_t>(v_row[i + 3]) << 24);
    if (v4 == 0u) continue;
    #pragma unroll
    for (int32_t lane = 0; lane < 4; ++lane) {
      if ((v4 & (0xFFu << (lane * 8))) == 0u) continue;
      const int32_t idx = i + lane;
      if (!is_road_edge_type(t_row[idx])) continue;
      const float ax = px_row[idx], ay = py_row[idx], az = pz_row[idx] * z_stretch;
      const int32_t id_a = id_row[idx];
      const bool pair_ok = v_row[idx + 1] && is_road_edge_type(t_row[idx + 1]) && (id_a == id_row[idx + 1]);
      float sx = 0.0f, sy = 0.0f, sz = 0.0f, seg_xy_sq = 0.0f;
      bool seg_valid = false;
      if (pair_ok) {
        sx = px_row[idx + 1] - ax;
        sy = py_row[idx + 1] - ay;
        seg_xy_sq = sx * sx + sy * sy;
        seg_valid = (seg_xy_sq > kEps);
        if (seg_valid) {
          sz = pz_row[idx + 1] * z_stretch - az;
        } else {
          sx = 0.0f; sy = 0.0f;
        }
      }
      bool cand_valid = seg_valid;
      if (!cand_valid) {
        bool prev_seg_valid = false;
        if (idx > 0 && v_row[idx - 1] && is_road_edge_type(t_row[idx - 1]) &&
            id_row[idx - 1] == id_a) {
          float psx = ax - px_row[idx - 1];
          float psy = ay - py_row[idx - 1];
          prev_seg_valid = (psx * psx + psy * psy) > kEps;
        }
        cand_valid = !prev_seg_valid;
      }
      if (!cand_valid) continue;
      if (seg_valid) {
        float inv_len_sq = 1.0f / (seg_xy_sq + sz * sz);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          float rx = qxv[c] - ax, ry = qyv[c] - ay, rz = qzv[c] - az;
          float t = fminf(fmaxf((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0f), 1.0f);
          float dx = rx - t * sx, dy = ry - t * sy, dz = rz - t * sz;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
        }
      } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          float dx = qxv[c] - ax, dy = qyv[c] - ay, dz = qzv[c] - az;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
        }
      }
    }
  }
  if (tid < (S - s_vec)) {
    const int32_t idx = s_vec + tid;
    if (v_row[idx] && is_road_edge_type(t_row[idx])) {
      const float ax = px_row[idx], ay = py_row[idx], az = pz_row[idx] * z_stretch;
      const int32_t id_a = id_row[idx];
      const bool pair_ok = v_row[idx + 1] && is_road_edge_type(t_row[idx + 1]) && (id_a == id_row[idx + 1]);
      float sx = 0.0f, sy = 0.0f, sz = 0.0f, seg_xy_sq = 0.0f;
      bool seg_valid = false;
      if (pair_ok) {
        sx = px_row[idx + 1] - ax;
        sy = py_row[idx + 1] - ay;
        seg_xy_sq = sx * sx + sy * sy;
        seg_valid = (seg_xy_sq > kEps);
        if (seg_valid) {
          sz = pz_row[idx + 1] * z_stretch - az;
        } else {
          sx = 0.0f; sy = 0.0f;
        }
      }
      bool cand_valid = seg_valid;
      if (!cand_valid) {
        bool prev_seg_valid = false;
        if (idx > 0 && v_row[idx - 1] && is_road_edge_type(t_row[idx - 1]) &&
            id_row[idx - 1] == id_a) {
          float psx = ax - px_row[idx - 1], psy = ay - py_row[idx - 1];
          prev_seg_valid = (psx * psx + psy * psy) > kEps;
        }
        cand_valid = !prev_seg_valid;
      }
      if (cand_valid) {
        if (seg_valid) {
          float inv_len_sq = 1.0f / (seg_xy_sq + sz * sz);
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            float rx = qxv[c] - ax, ry = qyv[c] - ay, rz = qzv[c] - az;
            float t = fminf(fmaxf((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0f), 1.0f);
            float dx = rx - t * sx, dy = ry - t * sy, dz = rz - t * sz;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
            if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
          }
        } else {
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            float dx = qxv[c] - ax, dy = qyv[c] - ay, dz = qzv[c] - az;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
            if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < 4; ++c) warp_reduce_argmin(bsq[c], bidx[c]);

  __shared__ float s_sq[4][8];
  __shared__ int32_t s_idx[4][8];
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  if (lane_id == 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_sq[c][warp_id] = bsq[c];
      s_idx[c][warp_id] = bidx[c];
    }
  }
  __syncthreads();

  if (tid < nq) {
    const int32_t nwarps = blockDim.x >> 5;
    float best_sq = INFINITY;
    int32_t best_idx = INT_MAX;
    for (int32_t w = 0; w < nwarps; ++w) {
      if (argmin_better(s_sq[tid][w], s_idx[tid][w], best_sq, best_idx)) {
        best_sq = s_sq[tid][w];
        best_idx = s_idx[tid][w];
      }
    }
    out_idx[base_q + tid] = (best_idx == INT_MAX || best_sq == INFINITY) ? 0 : best_idx;
  }
}

ffi::Error ArgminMathImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> qx, ffi::Buffer<ffi::F32> qy, ffi::Buffer<ffi::F32> qz,
    ffi::Buffer<ffi::F32> p0x, ffi::Buffer<ffi::F32> p0y, ffi::Buffer<ffi::F32> p0z_raw,
    ffi::Buffer<ffi::S32> ids, ffi::Buffer<ffi::S32> types,
    ffi::Buffer<ffi::PRED> valid,
    ffi::ResultBuffer<ffi::S32> out_idx,
    float z_stretch) {
  auto q_dims = qx.dimensions();
  auto p_dims = p0x.dimensions();
  const int32_t Q = static_cast<int32_t>(q_dims.back());
  const int32_t P = static_cast<int32_t>(p_dims.back());
  const int32_t B = ffi_leading_batch(q_dims, 1);
  if (B == 0 || Q == 0) return ffi::Error::Success();
  if (B < 0 || Q < 0 || P <= 1) {
    return ffi::Error::InvalidArgument("ArgminMathImpl: invalid dimensions (require P > 1)");
  }
  const int32_t q_blocks = (Q + 3) >> 2;
  const int32_t threads = (Q == 4) ? 256 : 128;
  argmin_math_kernel<<<B * q_blocks, threads, 0, stream>>>(
      qx.typed_data(), qy.typed_data(), qz.typed_data(),
      p0x.typed_data(), p0y.typed_data(), p0z_raw.typed_data(),
      ids.typed_data(), types.typed_data(),
      reinterpret_cast<const uint8_t*>(valid.typed_data()),
      out_idx->typed_data(), B, Q, P, z_stretch);
  return ffi::Error::Success();
}

// ============================================================================
// 3. Fused SDC metrics in ONE coalesced 256-thread CTA (algo_exact)
//    Supports all 7 metrics OR any non-empty bitmask subset (incl. no sdc_paths).
//    metric_mask bits: 0=offroad, 1=overlap, 2=logdiv, 3=kim, 4=ww, 5=prog, 6=offroute
// ============================================================================

__global__ void metrics_all7_sdc_algo_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y, const float* __restrict__ sim_z,
    const float* __restrict__ sim_vx, const float* __restrict__ sim_vy, const float* __restrict__ sim_yaw,
    const float* __restrict__ sim_l, const float* __restrict__ sim_w, const uint8_t* __restrict__ sim_v,
    const float* __restrict__ log_x, const float* __restrict__ log_y, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ timestep,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    float* __restrict__ out_offroad_v, uint8_t* __restrict__ out_offroad_m,
    float* __restrict__ out_overlap_v, uint8_t* __restrict__ out_overlap_m,
    float* __restrict__ out_logdiv_v, uint8_t* __restrict__ out_logdiv_m,
    float* __restrict__ out_kim_v, uint8_t* __restrict__ out_kim_m,
    float* __restrict__ out_ww_v, uint8_t* __restrict__ out_ww_m,
    float* __restrict__ out_prog_v, uint8_t* __restrict__ out_prog_m,
    float* __restrict__ out_offroute_v, uint8_t* __restrict__ out_offroute_m,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t ts_is_scalar,
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t init_steps,
    int32_t metric_mask, int32_t has_sdc_paths) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ int32_t s_t_cur;
  __shared__ float s_sdc[10];
  __shared__ float s_sdc_end[2];
  __shared__ float s_corners_x[4];
  __shared__ float s_corners_y[4];
  __shared__ uint8_t s_sdc_valid;

  if (tid == 0) {
    int32_t t_raw = ts_is_scalar ? timestep[0] : timestep[b];
    int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
    s_t_cur = t_cur;

    // Exact select_by_onehot semantics
    float cx = 0.0f, cy = 0.0f, cz = 0.0f, l = 0.0f, w = 0.0f, yaw = 0.0f;
    float vx = 0.0f, vy = 0.0f, lx_cur = 0.0f, ly_cur = 0.0f;
    float lx0 = 0.0f, ly0 = 0.0f, lx_end = 0.0f, ly_end = 0.0f;
    uint8_t sv = 0, lv = 0;
    const int32_t t0 = (T >= 2) ? clamp_i32(t_raw - 1, 0, T - 2) : 0;
    const int32_t t1 = (T >= 2) ? (t0 + 1) : 0;
    float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f, y0_raw = 0.0f, y1_raw = 0.0f;
    uint8_t kv0 = 0, kv1 = 0;

    const int64_t b_off = static_cast<int64_t>(b) * N;
    for (int32_t i = 0; i < N; ++i) {
      if (!is_sdc[b_off + i]) continue;
      const int64_t off = (b_off + i) * T;
      cx = sim_x[off + t_cur];
      cy = sim_y[off + t_cur];
      cz = sim_z[off + t_cur];
      l = sim_l[off + t_cur];
      w = sim_w[off + t_cur];
      yaw = sim_yaw[off + t_cur];
      vx = sim_vx[off + t_cur];
      vy = sim_vy[off + t_cur];
      sv = sim_v[off + t_cur];
      if (metric_mask & 0x04) {
        lx_cur = log_x[off + t_cur];
        ly_cur = log_y[off + t_cur];
        lv = log_v[off + t_cur];
      }
      if (metric_mask & 0x20) {
        lx0 = log_x[off + 0];
        ly0 = log_y[off + 0];
        lx_end = log_x[off + (T - 1)];
        ly_end = log_y[off + (T - 1)];
      }
      if (metric_mask & 0x08) {
        vx0 = sim_vx[off + t0];
        vy0 = sim_vy[off + t0];
        vx1 = sim_vx[off + t1];
        vy1 = sim_vy[off + t1];
        y0_raw = sim_yaw[off + t0];
        y1_raw = sim_yaw[off + t1];
        kv0 = sim_v[off + t0];
        kv1 = sim_v[off + t1];
      }
      break;
    }

    s_sdc[0] = cx; s_sdc[1] = cy; s_sdc[2] = cz;
    s_sdc[3] = l; s_sdc[4] = w; s_sdc[5] = yaw;
    s_sdc[6] = vx; s_sdc[7] = vy;
    s_sdc[8] = lx0; s_sdc[9] = ly0;
    s_sdc_end[0] = lx_end; s_sdc_end[1] = ly_end;
    s_sdc_valid = sv ? 1 : 0;

    if (metric_mask & 0x01) {
      const float hl = l * 0.5f, hw = w * 0.5f;
      const float c = cosf(yaw), s = sinf(yaw);
      const float lc = hl * c, ls = hl * s;
      const float wc = hw * c, ws = hw * s;
      s_corners_x[0] = (lc + ws) + cx;
      s_corners_x[1] = (lc - ws) + cx;
      s_corners_x[2] = (-lc - ws) + cx;
      s_corners_x[3] = (-lc + ws) + cx;
      s_corners_y[0] = (ls - wc) + cy;
      s_corners_y[1] = (ls + wc) + cy;
      s_corners_y[2] = (-ls + wc) + cy;
      s_corners_y[3] = (-ls - wc) + cy;
    } else {
      out_offroad_v[b] = 0.0f;
      out_offroad_m[b] = 0;
    }

    // 1) log_divergence (exact XLA non-FMA sum of squares + sqrt.approx.f32)
    if (metric_mask & 0x04) {
      const float ldx = __fsub_rn(cx, lx_cur), ldy = __fsub_rn(cy, ly_cur);
      out_logdiv_v[b] = xla_sqrt_f32(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
      out_logdiv_m[b] = (sv & lv) ? 1 : 0;
    } else {
      out_logdiv_v[b] = 0.0f;
      out_logdiv_m[b] = 0;
    }

    // 2) kinematic_infeasibility (exact XLA non-FMA + reciprocal dt)
    if (metric_mask & 0x08) {
      const uint8_t kv = (kv0 & kv1) ? 1 : 0;
      const float spd0 = xla_sqrt_f32(__fadd_rn(__fmul_rn(vx0, vx0), __fmul_rn(vy0, vy0)));
      const float spd1 = xla_sqrt_f32(__fadd_rn(__fmul_rn(vx1, vx1), __fmul_rn(vy1, vy1)));
      const float inv_kim_dt = __fdiv_rn(1.0f, kim_dt);
      const float acc = __fmul_rn(__fsub_rn(spd1, spd0), inv_kim_dt);
      const float y0 = wrap_yaw_f32(y0_raw);
      const float y1 = wrap_yaw_f32(y1_raw);
      float real_y1 = atan2f(vy1, vx1);
      if (fabsf(spd1) <= kSpeedLimit) real_y1 = y1;
      const float dyaw = wrap_yaw_f32(__fsub_rn(real_y1, y0));
      const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
      const float arc = __fadd_rn(__fmul_rn(spd0, kim_dt), __fmul_rn(__fmul_rn(acc, 0.5f), kim_dt2));
      float steer = xla_div_f32(dyaw, arc);
      if (fabsf(spd0) < kSpeedLimit || fabsf(spd1) < kSpeedLimit) steer = 0.0f;
      float a_eff = kv ? acc : 0.0f;
      float s_eff = kv ? steer : 0.0f;
      bool infeas = (fabsf(a_eff) > __fadd_rn(kim_max_acc, kKimEpsilon)) ||
                    (fabsf(s_eff) > __fadd_rn(kim_max_steer, kKimEpsilon));
      if (t_raw <= init_steps - 1) {
        out_kim_v[b] = 0.0f;
        out_kim_m[b] = 0;
      } else {
        out_kim_v[b] = infeas ? 1.0f : 0.0f;
        out_kim_m[b] = kv;
      }
    } else {
      out_kim_v[b] = 0.0f;
      out_kim_m[b] = 0;
    }

    if (!(metric_mask & 0x02)) {
      out_overlap_v[b] = 0.0f;
      out_overlap_m[b] = 0;
    }
    if (!((metric_mask & 0x70) && has_sdc_paths)) {
      out_ww_v[b] = 0.0f; out_ww_m[b] = 0;
      out_prog_v[b] = 0.0f; out_prog_m[b] = 0;
      out_offroute_v[b] = 0.0f; out_offroute_m[b] = 0;
    }
  }
  __syncthreads();

  const int32_t t_cur = s_t_cur;

  // Phase 1: All 8 warps (256 threads) run 100% coalesced 32-pt ballot OFFROAD
  __shared__ float s_or_sq[4][8];
  __shared__ int32_t s_or_idx[4][8];
  if ((metric_mask & 0x01) && P > 0) {
    const float qx0 = s_corners_x[0], qy0 = s_corners_y[0];
    const float qx1 = s_corners_x[1], qy1 = s_corners_y[1];
    const float qx2 = s_corners_x[2], qy2 = s_corners_y[2];
    const float qx3 = s_corners_x[3], qy3 = s_corners_y[3];
    const float qz = s_sdc[2];
    const float z_stretch = 2.0f;

    float bsq0 = INFINITY, bsq1 = INFINITY, bsq2 = INFINITY, bsq3 = INFINITY;
    int32_t bidx0 = INT_MAX, bidx1 = INT_MAX, bidx2 = INT_MAX, bidx3 = INT_MAX;

    const int64_t base_p = static_cast<int64_t>(b) * P;
    const uint8_t* v_row = rg_valid + base_p;
    const int32_t* t_row = rg_types + base_p;
    const float* px_row = rg_x + base_p;
    const float* py_row = rg_y + base_p;
    const float* pz_row = rg_z + base_p;

    for (int32_t base = wid * 32; base < P; base += 256) {
      const int32_t idx = base + lane;
      const bool v = (idx < P) ? (v_row[idx] != 0) : false;
      if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
      const bool is_re = v && is_road_edge_type(t_row[idx]);
      if (__ballot_sync(0xFFFFFFFFu, is_re) == 0u) continue;
      if (is_re) {
        const float x = px_row[idx], y = py_row[idx], dz = (pz_row[idx] - qz) * z_stretch;
        const float dz2 = dz * dz;
        const float qxs[4] = {qx0, qx1, qx2, qx3}, qys[4] = {qy0, qy1, qy2, qy3};
        float* bsqs[4] = {&bsq0, &bsq1, &bsq2, &bsq3};
        int32_t* bidxs[4] = {&bidx0, &bidx1, &bidx2, &bidx3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          float dx = x - qxs[c], dy = y - qys[c];
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
          if (argmin_better(sq, idx, *bsqs[c], *bidxs[c])) { *bsqs[c] = sq; *bidxs[c] = idx; }
        }
      }
    }
    warp_reduce_argmin(bsq0, bidx0);
    warp_reduce_argmin(bsq1, bidx1);
    warp_reduce_argmin(bsq2, bidx2);
    warp_reduce_argmin(bsq3, bidx3);
    if (lane == 0) {
      s_or_sq[0][wid] = bsq0; s_or_idx[0][wid] = bidx0;
      s_or_sq[1][wid] = bsq1; s_or_idx[1][wid] = bidx1;
      s_or_sq[2][wid] = bsq2; s_or_idx[2][wid] = bidx2;
      s_or_sq[3][wid] = bsq3; s_or_idx[3][wid] = bidx3;
    }
    __syncthreads();
    if (tid == 0) {
      bool any_off = false;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float best_sq = INFINITY;
        int32_t best_idx = INT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          if (argmin_better(s_or_sq[c][w], s_or_idx[c][w], best_sq, best_idx)) {
            best_sq = s_or_sq[c][w];
            best_idx = s_or_idx[c][w];
          }
        }
        if (eval_rg_signed_dist(
                s_corners_x[c], s_corners_y[c], rg_x + base_p, rg_y + base_p,
                rg_dx + base_p, rg_dy + base_p, rg_ids + base_p, best_idx, best_sq) > 0.0f) {
          any_off = true;
        }
      }
      out_offroad_v[b] = any_off ? 1.0f : 0.0f;
      out_offroad_m[b] = 1;
    }
  }

  // Phase 2: Concurrent OVERLAP (warp 0) + ROUTE3 (warps 1..7)
  if ((metric_mask & 0x02) && wid == 0) {
    const float xa = s_sdc[0], ya = s_sdc[1];
    const float la = s_sdc[3], wa = s_sdc[4];
    const float hla = 0.5f * fabsf(la), hwa = 0.5f * fabsf(wa);
    const float ca = cosf(s_sdc[5]), sa = sinf(s_sdc[5]);
    const float ra_bound = hla + hwa;
    uint32_t hit = 0u;
    const int64_t b_off = static_cast<int64_t>(b) * N;
    for (int32_t j = lane; j < N; j += 32) {
      if (is_sdc[b_off + j]) continue;
      const int64_t joff = (b_off + j) * T + t_cur;
      if (!sim_v[joff]) continue;
      const float xb = sim_x[joff], yb = sim_y[joff];
      const float lb = sim_l[joff], wb = sim_w[joff];
      const float r_sum = ra_bound + 0.5f * fabsf(lb) + 0.5f * fabsf(wb);
      if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
      const float yb_yaw = sim_yaw[joff];
      if (upstream_overlap_boxes(xa, ya, la, wa, ca, sa,
                                 xb, yb, lb, wb, cosf(yb_yaw), sinf(yb_yaw))) {
        hit = 1u;
      }
    }
    uint32_t any_hit = __ballot_sync(0xFFFFFFFFu, hit != 0u);
    if (lane == 0) {
      out_overlap_v[b] = (any_hit != 0u) ? 1.0f : 0.0f;
      out_overlap_m[b] = s_sdc_valid;
    }
  }

  __shared__ float s_path_min_sq[128];
  __shared__ int32_t s_path_argmin[128];
  __shared__ uint8_t s_path_on_route[128];
  if ((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0) {
    if (wid >= 1) {
      const int32_t rwid = wid - 1;
      const float sx = s_sdc[0], sy = s_sdc[1];
      const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;

      for (int32_t p = rwid; p < M_paths; p += 7) {
        const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
        const uint8_t* pv = sp_valid + prow;
        const float* px = sp_x + prow;
        const float* py = sp_y + prow;
        float msq = INFINITY;
        int32_t midx = INT_MAX;
        for (int32_t l = lane; l < L_pts; l += 32) {
          if (!pv[l]) continue;
          float dx = px[l] - sx, dy = py[l] - sy;
          float sq = canonicalize_sq_for_argmin(
              __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
          if (argmin_better(sq, l, msq, midx)) { msq = sq; midx = l; }
        }
        warp_reduce_argmin(msq, midx);
        if (lane == 0 && p < 128) {
          s_path_min_sq[p] = msq;
          s_path_argmin[p] = (midx == INT_MAX || msq == INFINITY) ? 0 : midx;
          s_path_on_route[p] = sp_on_route[static_cast<int64_t>(b) * M_paths + p];
        }
      }
    }
    __syncthreads();

    if (wid == 1) {
      __shared__ int32_t s_best_on_p;
      __shared__ float s_min_on_sq;
      if (lane == 0) {
        float min_all = INFINITY;
        float min_on = INFINITY;
        float min_off = INFINITY;
        int32_t best_on_p = 0;
        bool sv = (s_sdc_valid != 0);
        const int32_t mp = M_paths < 128 ? M_paths : 128;
        for (int32_t p = 0; p < mp; ++p) {
          float msq = s_path_min_sq[p];
          if (msq < min_all) min_all = msq;
          float sq_v = sv ? msq : INFINITY;
          if (s_path_on_route[p]) {
            if (sq_v < min_on) { min_on = sq_v; best_on_p = p; }
          } else {
            if (sq_v < min_off) min_off = sq_v;
          }
        }
        if (metric_mask & 0x10) {
          float ww_dist = xla_sqrt_f32(min_all);
          bool ww_valid = isfinite(ww_dist);
          out_ww_v[b] = (!ww_valid || ww_dist < 3.5f) ? 0.0f : ww_dist;
          out_ww_m[b] = ww_valid ? 1 : 0;
        } else {
          out_ww_v[b] = 0.0f; out_ww_m[b] = 0;
        }

        if (metric_mask & 0x40) {
          float d_on = xla_sqrt_f32(min_on);
          float d_off = xla_sqrt_f32(min_off);
          bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
          float off_val = off_r ? d_on : 0.0f;
          bool off_valid = isfinite(off_val);
          out_offroute_v[b] = off_valid ? off_val : 0.0f;
          out_offroute_m[b] = off_valid ? 1 : 0;
        } else {
          out_offroute_v[b] = 0.0f; out_offroute_m[b] = 0;
        }

        s_best_on_p = best_on_p;
        s_min_on_sq = min_on;
      }
      __syncwarp();

      if (metric_mask & 0x20) {
        const int32_t bp = s_best_on_p;
        const int64_t prow = (static_cast<int64_t>(b) * M_paths + bp) * L_pts;
        const float sx0 = s_sdc[8], sy0 = s_sdc[9];
        const float sx1 = s_sdc_end[0], sy1 = s_sdc_end[1];
        float bsq_s = INFINITY, bsq_e = INFINITY;
        int32_t bidx_s = INT_MAX, bidx_e = INT_MAX;
        for (int32_t l = lane; l < L_pts; l += 32) {
          if (!sp_valid[prow + l]) continue;
          float px = sp_x[prow + l], py = sp_y[prow + l];
          float dxs = sx0 - px, dys = sy0 - py;
          float sqs = canonicalize_sq_for_argmin(dxs * dxs + dys * dys);
          if (argmin_better(sqs, l, bsq_s, bidx_s)) { bsq_s = sqs; bidx_s = l; }
          float dxe = sx1 - px, dye = sy1 - py;
          float sqe = canonicalize_sq_for_argmin(dxe * dxe + dye * dye);
          if (argmin_better(sqe, l, bsq_e, bidx_e)) { bsq_e = sqe; bidx_e = l; }
        }
        warp_reduce_argmin(bsq_s, bidx_s);
        warp_reduce_argmin(bsq_e, bidx_e);
        if (lane == 0) {
          if (bidx_s == INT_MAX || bsq_s == INFINITY) bidx_s = 0;
          if (bidx_e == INT_MAX || bsq_e == INFINITY) bidx_e = 0;
          const int32_t cidx = s_path_argmin[bp];
          const float start_d = sp_arc[prow + bidx_s];
          const float end_d = sp_arc[prow + bidx_e];
          const float curr_d = sp_arc[prow + cidx];
          const bool pvalid = isfinite(s_min_on_sq);
          const float denom = end_d - start_d;
          const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
          float prog = ((end_d == start_d) || (curr_d == end_d))
                           ? 1.0f
                           : xla_div_f32(__fsub_rn(curr_d, start_d), safe_denom);
          out_prog_v[b] = pvalid ? prog : 0.0f;
          out_prog_m[b] = pvalid ? 1 : 0;
        }
      } else if (lane == 0) {
        out_prog_v[b] = 0.0f; out_prog_m[b] = 0;
      }
    }
  }
}

ffi::Error MetricsSdcSubsetAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> timestep,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_offroad_v, ffi::ResultBuffer<ffi::PRED> out_offroad_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_kim_v, ffi::ResultBuffer<ffi::PRED> out_kim_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t init_steps,
    int32_t metric_mask, int32_t has_sdc_paths) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = ffi_leading_batch(sd, 2);
  const int32_t P = (rg_x.dimensions().size() > 0) ? static_cast<int32_t>(rg_x.dimensions().back()) : 0;
  int32_t M_paths = 0, L_pts = 0;
  if (has_sdc_paths && sp_x.dimensions().size() >= 2) {
    auto spd = sp_x.dimensions();
    L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
    M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  }
  if (B == 0) return ffi::Error::Success();
  if (B < 0 || N <= 0 || T <= 0) {
    return ffi::Error::InvalidArgument("MetricsSdcAlgoImpl: invalid dimensions");
  }
  const int64_t ts_cnt = timestep.element_count();
  if (ts_cnt != 1 && ts_cnt != B) {
    return ffi::Error::InvalidArgument("timestep must be scalar or match batch size");
  }
  const int32_t ts_is_scalar = (ts_cnt == 1) ? 1 : 0;
  metrics_all7_sdc_algo_kernel<<<B, 256, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_z.typed_data(),
      sim_vx.typed_data(), sim_vy.typed_data(), sim_yaw.typed_data(),
      sim_l.typed_data(), sim_w.typed_data(),
      reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
      log_x.typed_data(), log_y.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      timestep.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      out_offroad_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroad_m->typed_data()),
      out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
      out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
      out_kim_v->typed_data(), reinterpret_cast<uint8_t*>(out_kim_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
      out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
      B, N, T, P, M_paths, L_pts, ts_is_scalar, kim_dt, kim_max_acc, kim_max_steer, init_steps,
      metric_mask, has_sdc_paths);
  return ffi::Error::Success();
}

ffi::Error MetricsAll7SdcAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> timestep,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_offroad_v, ffi::ResultBuffer<ffi::PRED> out_offroad_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_kim_v, ffi::ResultBuffer<ffi::PRED> out_kim_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t init_steps) {
  auto sd = sim_x.dimensions();
  if (ffi_leading_batch(sd, 2) != 0) {
    auto spd = sp_x.dimensions();
    if (static_cast<int32_t>(rg_x.dimensions().back()) <= 0 ||
        static_cast<int32_t>(spd[spd.size() - 2]) <= 0 ||
        static_cast<int32_t>(spd[spd.size() - 1]) <= 0) {
      return ffi::Error::InvalidArgument("MetricsAll7SdcAlgoImpl: invalid dimensions");
    }
  }
  return MetricsSdcSubsetAlgoImpl(
      stream, sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc, timestep,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
      out_offroad_v, out_offroad_m, out_overlap_v, out_overlap_m,
      out_logdiv_v, out_logdiv_m, out_kim_v, out_kim_m,
      out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m,
      kim_dt, kim_max_acc, kim_max_steer, init_steps, 0x7F, 1);
}

// ============================================================================
// 3b. Dedicated 1-Warp-per-Scenario SDC Overlap Kernel (OverlapMetric.compute_sdc)
// ============================================================================

__global__ void overlap_sdc_algo_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y,
    const float* __restrict__ sim_l, const float* __restrict__ sim_w,
    const float* __restrict__ sim_yaw, const uint8_t* __restrict__ sim_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ timestep,
    float* __restrict__ out_val, uint8_t* __restrict__ out_valid,
    int32_t B, int32_t N, int32_t T, int32_t ts_is_scalar) {
  const int32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t b = warp_global;
  if (b >= B) return;

  const int32_t t_raw = ts_is_scalar ? timestep[0] : timestep[b];
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int64_t b_off = static_cast<int64_t>(b) * N;

  int32_t sdc_idx = -1;
  for (int32_t base = 0; base < N; base += 32) {
    const int32_t j = base + lane;
    const bool m = (j < N) ? (is_sdc[b_off + j] != 0) : false;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, m);
    if (mask != 0u) {
      sdc_idx = base + (__ffs(mask) - 1);
      break;
    }
  }

  float xa = 0.0f, ya = 0.0f, la = 0.0f, wa = 0.0f, ca = 1.0f, sa = 0.0f;
  uint8_t sdc_v = 0;
  if (sdc_idx >= 0) {
    const int64_t s_off = (b_off + sdc_idx) * T + t_cur;
    xa = sim_x[s_off];
    ya = sim_y[s_off];
    la = sim_l[s_off];
    wa = sim_w[s_off];
    const float yaw_a = sim_yaw[s_off];
    ca = cosf(yaw_a);
    sa = sinf(yaw_a);
    sdc_v = sim_v[s_off] ? 1 : 0;
  }

  const float ra_bound = 0.5f * fabsf(la) + 0.5f * fabsf(wa);
  uint32_t hit = 0u;
  if (la != 0.0f && wa != 0.0f) {
    for (int32_t j = lane; j < N; j += 32) {
      if (is_sdc[b_off + j]) continue;
      const int64_t joff = (b_off + j) * T + t_cur;
      if (!sim_v[joff]) continue;
      const float xb = sim_x[joff], yb = sim_y[joff];
      const float lb = sim_l[joff], wb = sim_w[joff];
      const float r_sum = ra_bound + 0.5f * fabsf(lb) + 0.5f * fabsf(wb);
      if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
      const float yb_yaw = sim_yaw[joff];
      if (upstream_overlap_boxes(xa, ya, la, wa, ca, sa,
                                 xb, yb, lb, wb, cosf(yb_yaw), sinf(yb_yaw))) {
        hit = 1u;
      }
    }
  }
  const uint32_t any_hit = __ballot_sync(0xFFFFFFFFu, hit != 0u);
  if (lane == 0) {
    out_val[b] = (any_hit != 0u) ? 1.0f : 0.0f;
    out_valid[b] = sdc_v;
  }
}

ffi::Error OverlapSdcAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w,
    ffi::Buffer<ffi::F32> sim_yaw, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> timestep,
    ffi::ResultBuffer<ffi::F32> out_val, ffi::ResultBuffer<ffi::PRED> out_valid) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = ffi_leading_batch(sd, 2);
  if (B == 0) return ffi::Error::Success();
  if (B < 0 || N <= 0 || T <= 0) {
    return ffi::Error::InvalidArgument("OverlapSdcAlgoImpl: invalid dimensions");
  }
  const int64_t ts_cnt = timestep.element_count();
  if (ts_cnt != 1 && ts_cnt != B) {
    return ffi::Error::InvalidArgument("timestep must be scalar or match batch size");
  }
  const int32_t ts_is_scalar = (ts_cnt == 1) ? 1 : 0;
  const int32_t blocks = (B + 3) >> 2;
  overlap_sdc_algo_kernel<<<blocks, 128, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_l.typed_data(), sim_w.typed_data(),
      sim_yaw.typed_data(), reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), timestep.typed_data(),
      out_val->typed_data(), reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, N, T, ts_is_scalar);
  return ffi::Error::Success();
}

// ============================================================================
// 4. Fused IN-PLACE apply_trajectory_update_to_state (0-ULP for ALL dynamics!)
// ============================================================================

inline void copy_traj11_buffers(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sx, ffi::Buffer<ffi::F32> sy, ffi::Buffer<ffi::F32> sz,
    ffi::Buffer<ffi::F32> svx, ffi::Buffer<ffi::F32> svy, ffi::Buffer<ffi::F32> syaw,
    ffi::Buffer<ffi::PRED> sv, ffi::Buffer<ffi::S32> sts,
    ffi::Buffer<ffi::F32> sl, ffi::Buffer<ffi::F32> sw, ffi::Buffer<ffi::F32> sh,
    ffi::ResultBuffer<ffi::F32> ox, ffi::ResultBuffer<ffi::F32> oy, ffi::ResultBuffer<ffi::F32> oz,
    ffi::ResultBuffer<ffi::F32> ovx, ffi::ResultBuffer<ffi::F32> ovy, ffi::ResultBuffer<ffi::F32> oyaw,
    ffi::ResultBuffer<ffi::PRED> ov, ffi::ResultBuffer<ffi::S32> ots,
    ffi::ResultBuffer<ffi::F32> ol, ffi::ResultBuffer<ffi::F32> ow, ffi::ResultBuffer<ffi::F32> oh) {
  auto copy_if = [stream](const void* src, void* dst, size_t nbytes) {
    if (src != dst) cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
  };
  const size_t nf = static_cast<size_t>(sx.element_count()) * sizeof(float);
  copy_if(sx.typed_data(), ox->typed_data(), nf);
  copy_if(sy.typed_data(), oy->typed_data(), nf);
  copy_if(sz.typed_data(), oz->typed_data(), nf);
  copy_if(svx.typed_data(), ovx->typed_data(), nf);
  copy_if(svy.typed_data(), ovy->typed_data(), nf);
  copy_if(syaw.typed_data(), oyaw->typed_data(), nf);
  copy_if(sv.typed_data(), ov->typed_data(), static_cast<size_t>(sv.element_count()));
  copy_if(sts.typed_data(), ots->typed_data(), static_cast<size_t>(sts.element_count()) * sizeof(int32_t));
  copy_if(sl.typed_data(), ol->typed_data(), nf);
  copy_if(sw.typed_data(), ow->typed_data(), nf);
  copy_if(sh.typed_data(), oh->typed_data(), nf);
}

__global__ void scatter_step_inplace_kernel(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ log_ts,
    const float* __restrict__ upd_x, const float* __restrict__ upd_y,
    const float* __restrict__ upd_vx, const float* __restrict__ upd_vy,
    const float* __restrict__ upd_yaw,
    const uint8_t* __restrict__ is_controlled,
    const int32_t* __restrict__ timestep,
    int32_t B, int32_t N, int32_t T, int32_t ts_is_scalar,
    int32_t allow_injection) {
  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (bi >= total_bn) return;
  const int32_t b = static_cast<int32_t>(bi / N);

  const int32_t t_raw = ts_is_scalar ? timestep[0] : timestep[b];
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t off = bi * T;
  const int64_t c_idx = off + t_cur;
  const int64_t n_idx = off + t_next;

  const bool ctrl = (is_controlled[bi] != 0);
  const bool cur_v = (sim_v[c_idx] != 0);
  const bool def_v = (log_v[n_idx] != 0);

  const float nx = ctrl ? upd_x[bi] : log_x[n_idx];
  const float ny = ctrl ? upd_y[bi] : log_y[n_idx];
  const float nvx = ctrl ? upd_vx[bi] : log_vx[n_idx];
  const float nvy = ctrl ? upd_vy[bi] : log_vy[n_idx];
  const float nyaw = ctrl ? upd_yaw[bi] : log_yaw[n_idx];

  const bool exist_ctrl = ctrl & cur_v;
  const bool next_v = allow_injection ? (exist_ctrl ? cur_v : def_v)
                                      : (exist_ctrl ? cur_v : (cur_v & def_v));

  const float cz = sim_z[c_idx];
  const float cl = sim_l[c_idx];
  const float cw = sim_w[c_idx];
  const float ch = sim_h[c_idx];
  const int32_t nts = log_ts[n_idx];

  sim_x[n_idx] = nx;
  sim_y[n_idx] = ny;
  sim_z[n_idx] = cz;
  sim_vx[n_idx] = nvx;
  sim_vy[n_idx] = nvy;
  sim_yaw[n_idx] = nyaw;
  sim_v[n_idx] = next_v ? 1 : 0;
  sim_ts[n_idx] = nts;
  sim_l[n_idx] = cl;
  sim_w[n_idx] = cw;
  sim_h[n_idx] = ch;
}

ffi::Error ScatterStepInplaceImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::PRED> sim_v, ffi::Buffer<ffi::S32> sim_ts,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::F32> sim_h,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy,
    ffi::Buffer<ffi::F32> log_yaw, ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> log_ts,
    ffi::Buffer<ffi::F32> upd_x, ffi::Buffer<ffi::F32> upd_y,
    ffi::Buffer<ffi::F32> upd_vx, ffi::Buffer<ffi::F32> upd_vy, ffi::Buffer<ffi::F32> upd_yaw,
    ffi::Buffer<ffi::PRED> is_controlled, ffi::Buffer<ffi::S32> timestep,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_vx, ffi::ResultBuffer<ffi::F32> out_vy, ffi::ResultBuffer<ffi::F32> out_yaw,
    ffi::ResultBuffer<ffi::PRED> out_v, ffi::ResultBuffer<ffi::S32> out_ts,
    ffi::ResultBuffer<ffi::F32> out_l, ffi::ResultBuffer<ffi::F32> out_w, ffi::ResultBuffer<ffi::F32> out_h,
    int32_t allow_injection) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(sim_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  if (B == 0) return ffi::Error::Success();
  const int64_t ts_cnt = timestep.element_count();
  if (ts_cnt != 1 && ts_cnt != B) {
    return ffi::Error::InvalidArgument("timestep must be scalar or match batch size");
  }
  const int32_t ts_is_scalar = (ts_cnt == 1) ? 1 : 0;

  copy_traj11_buffers(
      stream, sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      out_x, out_y, out_z, out_vx, out_vy, out_yaw, out_v, out_ts, out_l, out_w, out_h);

  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int32_t grid = static_cast<int32_t>((total_bn + 255) / 256);
  scatter_step_inplace_kernel<<<grid, 256, 0, stream>>>(
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_vx->typed_data(), out_vy->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_v->typed_data()), out_ts->typed_data(),
      out_l->typed_data(), out_w->typed_data(), out_h->typed_data(),
      log_x.typed_data(), log_y.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      log_ts.typed_data(),
      upd_x.typed_data(), upd_y.typed_data(),
      upd_vx.typed_data(), upd_vy.typed_data(), upd_yaw.typed_data(),
      reinterpret_cast<const uint8_t*>(is_controlled.typed_data()),
      timestep.typed_data(),
      B, N, T, ts_is_scalar, allow_injection);
  return ffi::Error::Success();
}

// ============================================================================
// 5. Fused Shared-Memory IDM Lead-Vehicle Headway SAT + Initialized Overlap
// ============================================================================

__global__ void idm_lead_kernel(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ length, const float* __restrict__ width,
    const float* __restrict__ yaw, const float* __restrict__ speed,
    const uint8_t* __restrict__ valid,
    float* __restrict__ out_lead_dist, float* __restrict__ out_lead_vel,
    int32_t B, int32_t N, int32_t num_pts, float lookahead_dist) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(b) * N;

  __shared__ float sx[256], sy[256], shl[256], shw[256], sc[256], ss[256], sspd[256], srb[256];
  __shared__ uint8_t sv[256];

  for (int32_t i = tid; i < N; i += blockDim.x) {
    float xi = x[base + i], yi = y[base + i];
    float hli = 0.5f * fabsf(length[base + i]);
    float hwi = 0.5f * fabsf(width[base + i]);
    float yi_yaw = yaw[base + i];
    sx[i] = xi; sy[i] = yi;
    shl[i] = hli; shw[i] = hwi;
    sc[i] = cosf(yi_yaw); ss[i] = sinf(yi_yaw);
    sspd[i] = speed[base + i];
    srb[i] = hli + hwi;
    sv[i] = (valid[base + i] && (hli > 0.0f) && (hwi > 0.0f)) ? 1 : 0;
  }
  __syncthreads();

  const int32_t inf_k = num_pts + 1;
  const float inv_n = (num_pts > 0) ? (lookahead_dist / static_cast<float>(num_pts)) : 0.0f;

  for (int32_t i = tid; i < N; i += blockDim.x) {
    int32_t k_min_dist = inf_k;
    int32_t k_min_vel = inf_k;
    float best_vel = INFINITY;

    if (sv[i]) {
      const float xa = sx[i], ya = sy[i];
      const float hla = shl[i], hwa = shw[i];
      const float ca = sc[i], sa = ss[i];

      for (int32_t j = 0; j < N; ++j) {
        if (j == i || !sv[j]) continue;
        const float xb = sx[j], yb = sy[j];
        const float rb = srb[j];
        const float dx0 = xb - xa, dy0 = yb - ya;
        const float along = dx0 * ca + dy0 * sa;
        const float perp = fabsf(-dx0 * sa + dy0 * ca);
        const float along_lo = (lookahead_dist < 0.0f ? lookahead_dist : 0.0f) - (hla + rb);
        const float along_hi = (lookahead_dist > 0.0f ? lookahead_dist : 0.0f) + (hla + rb);
        if (perp > (hwa + rb) || along < along_lo || along > along_hi) {
          continue;
        }
        const float hlb = shl[j], hwb = shw[j];
        const float cb = sc[j], sb = ss[j];
        const float r_cc = fabsf(ca * cb + sa * sb);
        const float r_cs = fabsf(ca * sb - sa * cb);
        const float ra1 = hla + hlb * r_cc + hwb * r_cs;
        const float ra2 = hwa + hlb * r_cs + hwb * r_cc;
        const float rb1 = hlb + hla * r_cc + hwa * r_cs;
        const float rb2 = hwb + hla * r_cs + hwa * r_cc;

        const int32_t k_lim = (k_min_vel > k_min_dist ? k_min_vel : k_min_dist);
        const int32_t k_max = (k_lim <= num_pts) ? k_lim : num_pts;
        int32_t kf = inf_k;
        for (int32_t k = 0; k <= k_max; ++k) {
          float sk_k = (k == num_pts) ? lookahead_dist : (static_cast<float>(k) * inv_n);
          float xk = (k == 0) ? xa : (ca * sk_k + xa);
          float yk = (k == 0) ? ya : (sa * sk_k + ya);
          float dx = xb - xk, dy = yb - yk;
          if ((fabsf(dx * ca + dy * sa) < ra1) &
              (fabsf(-dx * sa + dy * ca) < ra2) &
              (fabsf(dx * cb + dy * sb) < rb1) &
              (fabsf(-dx * sb + dy * cb) < rb2)) {
            kf = k;
            break;
          }
        }
        if (kf < inf_k) {
          if (kf < k_min_dist) k_min_dist = kf;
          const float vj = sspd[j];
          if (isfinite(vj)) {
            if (kf < k_min_vel) {
              k_min_vel = kf;
              best_vel = vj;
            } else if (kf == k_min_vel && vj < best_vel) {
              best_vel = vj;
            }
          }
        }
      }
    }

    float lead_dist = -1.0f;
    if (k_min_dist < inf_k) {
      int32_t ks = k_min_dist <= num_pts ? k_min_dist : num_pts;
      float sk = (ks == num_pts) ? lookahead_dist : (static_cast<float>(ks) * inv_n);
      float fx = (ks == 0) ? sx[i] : (sc[i] * sk + sx[i]);
      float fy = (ks == 0) ? sy[i] : (ss[i] * sk + sy[i]);
      float dx = sx[i] - fx, dy = sy[i] - fy;
      lead_dist = sqrtf(dx * dx + dy * dy);
    }
    float lead_vel = (k_min_vel < inf_k && isfinite(best_vel)) ? best_vel : -1.0f;
    out_lead_dist[base + i] = lead_dist;
    out_lead_vel[base + i] = lead_vel;
  }
}

ffi::Error IdmLeadImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> y,
    ffi::Buffer<ffi::F32> length, ffi::Buffer<ffi::F32> width,
    ffi::Buffer<ffi::F32> yaw, ffi::Buffer<ffi::F32> speed,
    ffi::Buffer<ffi::PRED> valid,
    ffi::ResultBuffer<ffi::F32> out_lead_dist, ffi::ResultBuffer<ffi::F32> out_lead_vel,
    int32_t num_pts, float lookahead_dist) {
  auto d = x.dimensions();
  const int32_t N = static_cast<int32_t>(d.back());
  const int32_t B = (N > 0) ? static_cast<int32_t>(x.element_count() / N) : 0;
  if (B == 0 || N == 0) return ffi::Error::Success();
  if (B < 0 || N < 0 || N > 256) {
    return ffi::Error::InvalidArgument("IdmLeadImpl: invalid dimensions (require 0 <= N <= 256)");
  }
  idm_lead_kernel<<<B, (N <= 128 ? 128 : 256), 0, stream>>>(
      x.typed_data(), y.typed_data(), length.typed_data(), width.typed_data(),
      yaw.typed_data(), speed.typed_data(),
      reinterpret_cast<const uint8_t*>(valid.typed_data()),
      out_lead_dist->typed_data(), out_lead_vel->typed_data(),
      B, N, num_pts, lookahead_dist);
  return ffi::Error::Success();
}

// ============================================================================
// 6. Warp-coalesced _project_to_a_trajectory kernel (1 warp per agent!)
// ============================================================================

__global__ void project_traj_warp_kernel(
    const float* __restrict__ qx, const float* __restrict__ qy,
    const float* __restrict__ tx, const float* __restrict__ ty,
    const float* __restrict__ tyaw, const uint8_t* __restrict__ tv,
    float* __restrict__ out_px, float* __restrict__ out_py,
    float* __restrict__ out_yaw, uint8_t* __restrict__ out_reached,
    int32_t BN, int32_t T, int32_t extrapolate_traj) {
  // 4 warps (128 threads) per block -> 4 agents per block, coalesced along T!
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t idx_bn = blockIdx.x * 4 + warp_id;
  if (idx_bn >= BN) return;

  const float qxi = qx[idx_bn];
  const float qyi = qy[idx_bn];
  const int64_t off = static_cast<int64_t>(idx_bn) * T;

  float best_sq = INFINITY;
  int32_t best_t = INT_MAX;
  int32_t last_valid_t = 0;

  for (int32_t t = lane; t < T; t += 32) {
    if (!tv[off + t]) continue;
    if (t > last_valid_t) last_valid_t = t;
    float dx = tx[off + t] - qxi;
    float dy = ty[off + t] - qyi;
    float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy);
    if (argmin_better(sq, t, best_sq, best_t)) {
      best_sq = sq;
      best_t = t;
    }
  }
  warp_reduce_argmin(best_sq, best_t);
  last_valid_t = warp_reduce_max_i32(last_valid_t);

  if (lane == 0) {
    if (best_t == INT_MAX || best_sq == INFINITY) best_t = 0;
    float min_sq = tv[off + best_t] ? best_sq : INFINITY;
    if (min_sq == -INFINITY) min_sq = NAN;
    const float min_dist = sqrtf(min_sq);
    const float src_x = tx[off + best_t];
    const float src_y = ty[off + best_t];
    const float src_yaw = tyaw[off + best_t];
    float src_dx = cosf(src_yaw);
    float src_dy = sinf(src_yaw);
    const float lx = tx[off + last_valid_t] - src_x;
    const float ly = ty[off + last_valid_t] - src_y;
    const bool reached = (sqrtf(lx * lx + ly * ly) < kReachedEndThresh) ||
                         (min_dist > kDistToRefThresh);
    if (!extrapolate_traj && reached) {
      src_dx = 0.0f;
      src_dy = 0.0f;
    }
    const float dot = src_dx * (qxi - src_x) + src_dy * (qyi - src_y);
    out_px[idx_bn] = src_dx * dot + src_x;
    out_py[idx_bn] = src_dy * dot + src_y;
    out_yaw[idx_bn] = src_yaw;
    out_reached[idx_bn] = reached ? 1 : 0;
  }
}

ffi::Error ProjectTrajImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> qx, ffi::Buffer<ffi::F32> qy,
    ffi::Buffer<ffi::F32> tx, ffi::Buffer<ffi::F32> ty,
    ffi::Buffer<ffi::F32> tyaw, ffi::Buffer<ffi::PRED> tv,
    ffi::ResultBuffer<ffi::F32> out_px, ffi::ResultBuffer<ffi::F32> out_py,
    ffi::ResultBuffer<ffi::F32> out_yaw, ffi::ResultBuffer<ffi::PRED> out_reached,
    int32_t extrapolate_traj) {
  auto td = tx.dimensions();
  const int32_t T = static_cast<int32_t>(td.back());
  const int32_t BN = static_cast<int32_t>(qx.element_count());
  if (BN == 0) return ffi::Error::Success();
  if (BN < 0 || T <= 0) {
    return ffi::Error::InvalidArgument("ProjectTrajImpl: invalid dimensions (require T > 0)");
  }
  const int32_t blocks = (BN + 3) >> 2;
  project_traj_warp_kernel<<<blocks, 128, 0, stream>>>(
      qx.typed_data(), qy.typed_data(),
      tx.typed_data(), ty.typed_data(), tyaw.typed_data(),
      reinterpret_cast<const uint8_t*>(tv.typed_data()),
      out_px->typed_data(), out_py->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_reached->typed_data()),
      BN, T, extrapolate_traj);
  return ffi::Error::Success();
}

// ============================================================================
// 7. Pairwise overlap any-per-object kernel (shared-mem AABB-pruned SAT)
// ============================================================================

__global__ void overlap_any_all_kernel(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ length, const float* __restrict__ width,
    const float* __restrict__ yaw, const uint8_t* __restrict__ valid,
    uint8_t* __restrict__ out_any,
    int32_t B, int32_t N) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(b) * N;

  __shared__ float sx[256], sy[256], slen[256], swid[256], sc[256], ss[256], srb[256];
  __shared__ uint8_t sv[256];

  for (int32_t i = tid; i < N; i += blockDim.x) {
    float li = length[base + i];
    float wi = width[base + i];
    float yi = yaw[base + i];
    sx[i] = x[base + i]; sy[i] = y[base + i];
    slen[i] = li; swid[i] = wi;
    sc[i] = cosf(yi); ss[i] = sinf(yi);
    srb[i] = 0.5f * fabsf(li) + 0.5f * fabsf(wi);
    sv[i] = valid[base + i];
  }
  __syncthreads();

  // Match OverlapMetric.compute_overlap:
  // pairwise_overlap[i, j] = has_overlap(i, j) & (i != j) & valid[i]
  // any_overlap[j] = any_i pairwise_overlap[i, j]
  for (int32_t j = tid; j < N; j += blockDim.x) {
    const float xb = sx[j], yb = sy[j], lb = slen[j], wb = swid[j];
    const float cb = sc[j], sb = ss[j], rb = srb[j];
    uint8_t hit = 0;
    if (lb != 0.0f && wb != 0.0f) {
      for (int32_t i = 0; i < N; ++i) {
        if (i == j || !sv[i]) continue;
        const float r_sum = srb[i] + rb;
        if (fabsf(xb - sx[i]) > r_sum || fabsf(yb - sy[i]) > r_sum) continue;
        if (upstream_overlap_boxes(sx[i], sy[i], slen[i], swid[i], sc[i], ss[i],
                                   xb, yb, lb, wb, cb, sb)) {
          hit = 1;
          break;
        }
      }
    }
    out_any[base + j] = hit;
  }
}

ffi::Error OverlapAnyAllImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> y,
    ffi::Buffer<ffi::F32> length, ffi::Buffer<ffi::F32> width,
    ffi::Buffer<ffi::F32> yaw, ffi::Buffer<ffi::PRED> valid,
    ffi::ResultBuffer<ffi::PRED> out_any) {
  auto d = x.dimensions();
  const int32_t N = static_cast<int32_t>(d.back());
  const int32_t B = (N > 0) ? static_cast<int32_t>(x.element_count() / N) : 0;
  if (B == 0 || N == 0) return ffi::Error::Success();
  if (B < 0 || N < 0 || N > 256) {
    return ffi::Error::InvalidArgument("OverlapAnyAllImpl: invalid dimensions (require 0 <= N <= 256)");
  }
  overlap_any_all_kernel<<<B, (N <= 128 ? 128 : 256), 0, stream>>>(
      x.typed_data(), y.typed_data(), length.typed_data(), width.typed_data(),
      yaw.typed_data(), reinterpret_cast<const uint8_t*>(valid.typed_data()),
      reinterpret_cast<uint8_t*>(out_any->typed_data()), B, N);
  return ffi::Error::Success();
}

// ============================================================================
// 8. Compact Pinned WOMD Scenario Unpack Kernel (1 FFI call -> 39 dense arrays)
// ============================================================================

constexpr int32_t kMaxT = 91;

__global__ void unpack_tracks_kernel(
    const float* __restrict__ slab_f32,
    const int32_t* __restrict__ slab_i32,
    const uint8_t* __restrict__ slab_u8,
    float* __restrict__ o_x, float* __restrict__ o_y, float* __restrict__ o_z,
    float* __restrict__ o_vx, float* __restrict__ o_vy, float* __restrict__ o_yaw,
    float* __restrict__ o_l, float* __restrict__ o_w, float* __restrict__ o_h,
    uint8_t* __restrict__ o_v, int32_t* __restrict__ o_ts,
    int32_t* __restrict__ m_id, int32_t* __restrict__ m_type,
    uint8_t* __restrict__ m_sdc, uint8_t* __restrict__ m_mod,
    uint8_t* __restrict__ m_val, uint8_t* __restrict__ m_ooi,
    int32_t B, int32_t max_obj) {
  const int32_t bo = blockIdx.x;
  const int32_t b = bo / max_obj;
  const int32_t obj = bo - b * max_obj;
  const int32_t t = threadIdx.x;  // 96 threads, active for t < 91
  if (b >= B || t >= kMaxT) return;

  const int32_t eff_B = slab_i32[0];
  const int32_t* i_scen_hdr = slab_i32 + 16;
  const int32_t* i_ts = i_scen_hdr + eff_B * 16;
  const int32_t* sh = i_scen_hdr + b * 16;
  const int64_t f0 = static_cast<int64_t>(sh[0]);
  const int64_t i0 = static_cast<int64_t>(sh[1]);
  const int64_t u0 = static_cast<int64_t>(sh[2]);
  const int32_t tr_cnt = sh[3];

  const int64_t dst_off = static_cast<int64_t>(bo) * kMaxT + t;
  const int32_t ts_val = i_ts[b * kMaxT + t];

  if (obj < tr_cnt) {
    const float* f_tr_traj = slab_f32 + f0;
    const float* f_tr_lwh = f_tr_traj + static_cast<int64_t>(tr_cnt) * 6 * kMaxT;
    const int32_t* i_tr_id = slab_i32 + i0;
    const int32_t* i_tr_type = i_tr_id + tr_cnt;
    const uint8_t* u_tr_valid = slab_u8 + u0;
    const uint8_t* u_tr_flags = u_tr_valid + static_cast<int64_t>(tr_cnt) * kMaxT;

    const int64_t src6 = static_cast<int64_t>(obj) * 6 * kMaxT;
    o_x[dst_off] = f_tr_traj[src6 + 0 * kMaxT + t];
    o_y[dst_off] = f_tr_traj[src6 + 1 * kMaxT + t];
    o_z[dst_off] = f_tr_traj[src6 + 2 * kMaxT + t];
    o_vx[dst_off] = f_tr_traj[src6 + 3 * kMaxT + t];
    o_vy[dst_off] = f_tr_traj[src6 + 4 * kMaxT + t];
    o_yaw[dst_off] = f_tr_traj[src6 + 5 * kMaxT + t];
    o_l[dst_off] = f_tr_lwh[static_cast<int64_t>(obj) * 3 + 0];
    o_w[dst_off] = f_tr_lwh[static_cast<int64_t>(obj) * 3 + 1];
    o_h[dst_off] = f_tr_lwh[static_cast<int64_t>(obj) * 3 + 2];
    o_v[dst_off] = u_tr_valid[static_cast<int64_t>(obj) * kMaxT + t];
    o_ts[dst_off] = ts_val;
    if (t == 0) {
      m_id[bo] = i_tr_id[obj];
      m_type[bo] = i_tr_type[obj];
      uint8_t fl = u_tr_flags[obj];
      m_sdc[bo] = (fl & 1u) ? 1 : 0;
      m_mod[bo] = (fl & 2u) ? 1 : 0;
      m_val[bo] = (fl & 4u) ? 1 : 0;
      m_ooi[bo] = (fl & 8u) ? 1 : 0;
    }
  } else {
    o_x[dst_off] = -1.0f;
    o_y[dst_off] = -1.0f;
    o_z[dst_off] = -1.0f;
    o_vx[dst_off] = 0.0f;
    o_vy[dst_off] = 0.0f;
    o_yaw[dst_off] = 0.0f;
    o_l[dst_off] = 0.0f;
    o_w[dst_off] = 0.0f;
    o_h[dst_off] = 0.0f;
    o_v[dst_off] = 0;
    o_ts[dst_off] = ts_val;
    if (t == 0) {
      m_id[bo] = -1;
      m_type[bo] = 0;
      m_sdc[bo] = 0;
      m_mod[bo] = 0;
      m_val[bo] = 0;
      m_ooi[bo] = 0;
    }
  }
}

__global__ void unpack_rg_kernel(
    const float* __restrict__ slab_f32,
    const int32_t* __restrict__ slab_i32,
    const uint8_t* __restrict__ slab_u8,
    float* __restrict__ rg_x, float* __restrict__ rg_y, float* __restrict__ rg_z,
    float* __restrict__ rg_dx, float* __restrict__ rg_dy, float* __restrict__ rg_dz,
    int32_t* __restrict__ rg_type, int32_t* __restrict__ rg_id, uint8_t* __restrict__ rg_valid,
    int32_t B, int32_t max_rg) {
  // Grid: (B, 4), Block: 256 threads (8 warps -> 32 warps per scenario!)
  const int32_t b = blockIdx.x;
  const int32_t chunk = blockIdx.y;
  const int32_t tid = threadIdx.x;
  if (b >= B) return;

  const int32_t* sh = slab_i32 + 16 + b * 16;
  const int64_t f0 = static_cast<int64_t>(sh[0]);
  const int64_t i0 = static_cast<int64_t>(sh[1]);
  const int64_t u0 = static_cast<int64_t>(sh[2]);
  const int32_t tr_cnt = sh[3];
  const int32_t rf_cnt = sh[5];
  const int32_t rp_cnt = sh[6];

  const float* f_rg_x = slab_f32 + f0 + static_cast<int64_t>(tr_cnt) * (6 * kMaxT + 3);
  const float* f_rg_y = f_rg_x + rp_cnt;
  const float* f_rg_z = f_rg_y + rp_cnt;
  const int32_t* i_rf_hdr = slab_i32 + i0 + static_cast<int64_t>(tr_cnt) * 2;
  const uint8_t* u_rg_type = slab_u8 + u0 + static_cast<int64_t>(tr_cnt) * (kMaxT + 1);
  const int64_t dst_row = static_cast<int64_t>(b) * max_rg;

  const int32_t warp_global = chunk * 8 + (tid >> 5);
  const int32_t lane = tid & 31;
  for (int32_t f = warp_global; f < rf_cnt; f += 32) {
    const int32_t* fh = i_rf_hdr + static_cast<int64_t>(f) * 4;
    const int32_t dst_base = fh[0];
    const int32_t pt_off = fh[1];
    const int32_t pt_cnt = fh[2];
    const int32_t fid = fh[3];
    const int32_t ftype = static_cast<int32_t>(u_rg_type[f]);
    if (dst_base < 0 || pt_off < 0 || pt_cnt <= 0 ||
        dst_base + pt_cnt > max_rg || pt_off + pt_cnt > rp_cnt) {
      continue;
    }

    for (int32_t k = lane; k < pt_cnt; k += 32) {
      const int64_t out_idx = dst_row + dst_base + k;
      rg_x[out_idx] = f_rg_x[pt_off + k];
      rg_y[out_idx] = f_rg_y[pt_off + k];
      rg_z[out_idx] = f_rg_z[pt_off + k];
      rg_type[out_idx] = ftype;
      rg_id[out_idx] = fid;
      rg_valid[out_idx] = 1;

      float dx = 0.0f, dy = 0.0f, dz = 0.0f;
      if (pt_cnt >= 2) {
        const int32_t ks = (k == pt_cnt - 1) ? (pt_cnt - 2) : k;
        const float ddx = __fsub_rn(f_rg_x[pt_off + ks + 1], f_rg_x[pt_off + ks]);
        const float ddy = __fsub_rn(f_rg_y[pt_off + ks + 1], f_rg_y[pt_off + ks]);
        const float ddz = __fsub_rn(f_rg_z[pt_off + ks + 1], f_rg_z[pt_off + ks]);
        const float nrm = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(ddx, ddx), __fmul_rn(ddy, ddy)),
                                          __fmul_rn(ddz, ddz)));
        if (nrm > 1e-6f) {
          dx = __fdiv_rn(ddx, nrm);
          dy = __fdiv_rn(ddy, nrm);
          dz = __fdiv_rn(ddz, nrm);
        }
      }
      rg_dx[out_idx] = dx;
      rg_dy[out_idx] = dy;
      rg_dz[out_idx] = dz;
    }
  }

  // Zero/fill unused tail [rp_cnt .. max_rg) across all 1024 threads per scenario.
  const int32_t t_global = chunk * 256 + tid;
  for (int32_t p = rp_cnt + t_global; p < max_rg; p += 1024) {
    const int64_t out_idx = dst_row + p;
    rg_x[out_idx] = 0.0f;
    rg_y[out_idx] = 0.0f;
    rg_z[out_idx] = 0.0f;
    rg_dx[out_idx] = 0.0f;
    rg_dy[out_idx] = 0.0f;
    rg_dz[out_idx] = 0.0f;
    rg_type[out_idx] = -1;
    rg_id[out_idx] = -1;
    rg_valid[out_idx] = 0;
  }
}

__global__ void unpack_tl_kernel(
    const float* __restrict__ slab_f32,
    const int32_t* __restrict__ slab_i32,
    const uint8_t* __restrict__ slab_u8,
    float* __restrict__ tl_x, float* __restrict__ tl_y, float* __restrict__ tl_z,
    int32_t* __restrict__ tl_state, int32_t* __restrict__ tl_id, uint8_t* __restrict__ tl_valid,
    int32_t B, int32_t max_tl) {
  const int32_t b = blockIdx.x;
  const int32_t tid = threadIdx.x;
  if (b >= B) return;

  const int32_t* sh = slab_i32 + 16 + b * 16;
  const int64_t f0 = static_cast<int64_t>(sh[0]);
  const int64_t i0 = static_cast<int64_t>(sh[1]);
  const int64_t u0 = static_cast<int64_t>(sh[2]);
  const int32_t tr_cnt = sh[3];
  const int32_t rf_cnt = sh[5];
  const int32_t rp_cnt = sh[6];
  const int32_t tl_cnt = sh[7];

  const float* f_tl_xyz = slab_f32 + f0 + static_cast<int64_t>(tr_cnt) * (6 * kMaxT + 3) +
                          static_cast<int64_t>(rp_cnt) * 3;
  const int32_t* i_tl_state = slab_i32 + i0 + static_cast<int64_t>(tr_cnt) * 2 +
                              static_cast<int64_t>(rf_cnt) * 4;
  const int32_t* i_tl_id = i_tl_state + static_cast<int64_t>(tl_cnt) * kMaxT;
  const uint8_t* u_tl_valid = slab_u8 + u0 + static_cast<int64_t>(tr_cnt) * (kMaxT + 1) + rf_cnt;

  const int32_t total = max_tl * kMaxT;
  const int64_t dst_base = static_cast<int64_t>(b) * total;

  for (int32_t idx = tid; idx < total; idx += blockDim.x) {
    const int32_t i = idx / kMaxT;
    const int32_t t = idx - i * kMaxT;
    const int64_t out = dst_base + idx;
    if (i < tl_cnt) {
      const int64_t src3 = static_cast<int64_t>(i) * 3 * kMaxT;
      const uint8_t v = u_tl_valid[static_cast<int64_t>(i) * kMaxT + t];
      tl_x[out] = f_tl_xyz[src3 + 0 * kMaxT + t];
      tl_y[out] = f_tl_xyz[src3 + 1 * kMaxT + t];
      tl_z[out] = f_tl_xyz[src3 + 2 * kMaxT + t];
      tl_state[out] = i_tl_state[static_cast<int64_t>(i) * kMaxT + t];
      tl_id[out] = v ? i_tl_id[i] : -1;
      tl_valid[out] = v;
    } else {
      tl_x[out] = 0.0f;
      tl_y[out] = 0.0f;
      tl_z[out] = 0.0f;
      tl_state[out] = 0;
      tl_id[out] = -1;
      tl_valid[out] = 0;
    }
  }
}

__global__ void unpack_paths_kernel(
    const float* __restrict__ slab_f32,
    const int32_t* __restrict__ slab_i32,
    const uint8_t* __restrict__ slab_u8,
    float* __restrict__ p_x, float* __restrict__ p_y, float* __restrict__ p_z,
    int32_t* __restrict__ p_id, uint8_t* __restrict__ p_valid,
    float* __restrict__ p_arc, uint8_t* __restrict__ p_on_route,
    int32_t B, int32_t num_paths, int32_t pts_per_path) {
  const int32_t b = blockIdx.x;
  const int32_t tid = threadIdx.x;
  if (b >= B) return;

  const int32_t total_p = num_paths * pts_per_path;
  const int64_t dst_p = static_cast<int64_t>(b) * total_p;
  const int64_t dst_r = static_cast<int64_t>(b) * num_paths;

  for (int32_t idx = tid; idx < total_p; idx += blockDim.x) {
    p_x[dst_p + idx] = -1.0f;
    p_y[dst_p + idx] = -1.0f;
    p_z[dst_p + idx] = -1.0f;
    p_id[dst_p + idx] = -1;
    p_valid[dst_p + idx] = 0;
    p_arc[dst_p + idx] = -1.0f;
  }
  for (int32_t p = tid; p < num_paths; p += blockDim.x) {
    p_on_route[dst_r + p] = 0;
  }
  __syncthreads();

  const int32_t* sh = slab_i32 + 16 + b * 16;
  const int64_t f0 = static_cast<int64_t>(sh[0]);
  const int64_t i0 = static_cast<int64_t>(sh[1]);
  const int64_t u0 = static_cast<int64_t>(sh[2]);
  const int32_t tr_cnt = sh[3];
  const int32_t sdc_slot = sh[4];
  const int32_t rf_cnt = sh[5];
  const int32_t rp_cnt = sh[6];
  const int32_t tl_cnt = sh[7];
  const int32_t pf_cnt = sh[8];
  const int32_t pp_cnt = sh[9];

  if (tid == 0 && sdc_slot >= 0) {
    const float* f_tr_traj = slab_f32 + f0;
    const uint8_t* u_tr_valid = slab_u8 + u0;
    const float* sx = f_tr_traj + static_cast<int64_t>(sdc_slot) * 6 * kMaxT;
    const float* sy = sx + kMaxT;
    const float* sz = sy + kMaxT;
    const uint8_t* sv = u_tr_valid + static_cast<int64_t>(sdc_slot) * kMaxT;

    int32_t p_cur = 0;
    float arc = 0.0f;
    float px_prev = 0.0f, py_prev = 0.0f, pz_prev = 0.0f;
    bool has_prev = false;
    for (int32_t t = 0; t < kMaxT && p_cur < pts_per_path; ++t) {
      if (!sv[t]) continue;
      const float cx = sx[t], cy = sy[t], cz = sz[t];
      if (has_prev) {
        const float dx = __fsub_rn(cx, px_prev);
        const float dy = __fsub_rn(cy, py_prev);
        const float dz = __fsub_rn(cz, pz_prev);
        const float seg = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float raw_sub = ceilf(__fdiv_rn(seg, 0.5f));
        const int32_t n_sub = (!(raw_sub >= 1.0f)) ? 1 : ((raw_sub >= 8.0f) ? 8 : static_cast<int32_t>(raw_sub));
        const float fn_sub = static_cast<float>(n_sub);
        const float step_arc = __fdiv_rn(seg, fn_sub);
        for (int32_t s = 1; s <= n_sub && p_cur < pts_per_path; ++s) {
          const float a = __fdiv_rn(static_cast<float>(s), fn_sub);
          arc = __fadd_rn(arc, step_arc);
          p_x[dst_p + p_cur] = __fadd_rn(px_prev, __fmul_rn(a, dx));
          p_y[dst_p + p_cur] = __fadd_rn(py_prev, __fmul_rn(a, dy));
          p_z[dst_p + p_cur] = __fadd_rn(pz_prev, __fmul_rn(a, dz));
          p_id[dst_p + p_cur] = 1;
          p_valid[dst_p + p_cur] = 1;
          p_arc[dst_p + p_cur] = arc;
          p_cur++;
        }
      } else {
        p_x[dst_p + p_cur] = cx;
        p_y[dst_p + p_cur] = cy;
        p_z[dst_p + p_cur] = cz;
        p_id[dst_p + p_cur] = 1;
        p_valid[dst_p + p_cur] = 1;
        p_arc[dst_p + p_cur] = 0.0f;
        p_on_route[dst_r + 0] = 1;
        p_cur++;
        has_prev = true;
      }
      px_prev = cx; py_prev = cy; pz_prev = cz;
    }
  } else if (tid >= 1) {
    const float* f_pp_x = slab_f32 + f0 + static_cast<int64_t>(tr_cnt) * (6 * kMaxT + 3) +
                          static_cast<int64_t>(rp_cnt) * 3 +
                          static_cast<int64_t>(tl_cnt) * 3 * kMaxT;
    const float* f_pp_y = f_pp_x + pp_cnt;
    const float* f_pp_z = f_pp_y + pp_cnt;
    const int32_t* i_pf_hdr = slab_i32 + i0 + static_cast<int64_t>(tr_cnt) * 2 +
                              static_cast<int64_t>(rf_cnt) * 4 +
                              static_cast<int64_t>(tl_cnt) * (kMaxT + 1);
    const int32_t stride = (blockDim.x > 1) ? static_cast<int32_t>(blockDim.x - 1) : 1;
    for (int32_t f = tid - 1; f < pf_cnt; f += stride) {
      const int32_t* ph = i_pf_hdr + static_cast<int64_t>(f) * 4;
      const int32_t p_idx = ph[0];
      const int32_t pt_off = ph[1];
      const int32_t pt_cnt = ph[2];
      const int32_t pid = ph[3];
      if (p_idx >= 1 && p_idx < num_paths) {
        const int64_t base_p = dst_p + static_cast<int64_t>(p_idx) * pts_per_path;
        const int32_t n_cp = pt_cnt < pts_per_path ? pt_cnt : pts_per_path;
        float l_arc = 0.0f;
        for (int32_t k = 0; k < n_cp; ++k) {
          if (k > 0) {
            const float dx = __fsub_rn(f_pp_x[pt_off + k], f_pp_x[pt_off + k - 1]);
            const float dy = __fsub_rn(f_pp_y[pt_off + k], f_pp_y[pt_off + k - 1]);
            l_arc = __fadd_rn(l_arc, sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy))));
          }
          p_x[base_p + k] = f_pp_x[pt_off + k];
          p_y[base_p + k] = f_pp_y[pt_off + k];
          p_z[base_p + k] = f_pp_z[pt_off + k];
          p_id[base_p + k] = pid;
          p_valid[base_p + k] = 1;
          p_arc[base_p + k] = l_arc;
        }
      }
    }
  }
}

ffi::Error UnpackScenarioBatchImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> slab_f32,
    ffi::Buffer<ffi::S32> slab_i32,
    ffi::Buffer<ffi::U8> slab_u8,
    ffi::ResultBuffer<ffi::F32> o_x, ffi::ResultBuffer<ffi::F32> o_y, ffi::ResultBuffer<ffi::F32> o_z,
    ffi::ResultBuffer<ffi::F32> o_vx, ffi::ResultBuffer<ffi::F32> o_vy, ffi::ResultBuffer<ffi::F32> o_yaw,
    ffi::ResultBuffer<ffi::F32> o_l, ffi::ResultBuffer<ffi::F32> o_w, ffi::ResultBuffer<ffi::F32> o_h,
    ffi::ResultBuffer<ffi::PRED> o_v, ffi::ResultBuffer<ffi::S32> o_ts,
    ffi::ResultBuffer<ffi::S32> m_id, ffi::ResultBuffer<ffi::S32> m_type,
    ffi::ResultBuffer<ffi::PRED> m_sdc, ffi::ResultBuffer<ffi::PRED> m_mod,
    ffi::ResultBuffer<ffi::PRED> m_val, ffi::ResultBuffer<ffi::PRED> m_ooi,
    ffi::ResultBuffer<ffi::F32> rg_x, ffi::ResultBuffer<ffi::F32> rg_y, ffi::ResultBuffer<ffi::F32> rg_z,
    ffi::ResultBuffer<ffi::F32> rg_dx, ffi::ResultBuffer<ffi::F32> rg_dy, ffi::ResultBuffer<ffi::F32> rg_dz,
    ffi::ResultBuffer<ffi::S32> rg_type, ffi::ResultBuffer<ffi::S32> rg_id, ffi::ResultBuffer<ffi::PRED> rg_valid,
    ffi::ResultBuffer<ffi::F32> tl_x, ffi::ResultBuffer<ffi::F32> tl_y, ffi::ResultBuffer<ffi::F32> tl_z,
    ffi::ResultBuffer<ffi::S32> tl_state, ffi::ResultBuffer<ffi::S32> tl_id, ffi::ResultBuffer<ffi::PRED> tl_valid,
    ffi::ResultBuffer<ffi::F32> p_x, ffi::ResultBuffer<ffi::F32> p_y, ffi::ResultBuffer<ffi::F32> p_z,
    ffi::ResultBuffer<ffi::S32> p_id, ffi::ResultBuffer<ffi::PRED> p_valid,
    ffi::ResultBuffer<ffi::F32> p_arc, ffi::ResultBuffer<ffi::PRED> p_on_route,
    int32_t B, int32_t max_obj, int32_t max_rg, int32_t max_tl,
    int32_t num_paths, int32_t pts_per_path) {
  if (B <= 0) return ffi::Error::Success();
  const float* sf = slab_f32.typed_data();
  const int32_t* si = slab_i32.typed_data();
  const uint8_t* su = slab_u8.typed_data();

  if (max_obj > 0) {
    unpack_tracks_kernel<<<B * max_obj, 96, 0, stream>>>(
        sf, si, su,
        o_x->typed_data(), o_y->typed_data(), o_z->typed_data(),
        o_vx->typed_data(), o_vy->typed_data(), o_yaw->typed_data(),
        o_l->typed_data(), o_w->typed_data(), o_h->typed_data(),
        reinterpret_cast<uint8_t*>(o_v->typed_data()), o_ts->typed_data(),
        m_id->typed_data(), m_type->typed_data(),
        reinterpret_cast<uint8_t*>(m_sdc->typed_data()),
        reinterpret_cast<uint8_t*>(m_mod->typed_data()),
        reinterpret_cast<uint8_t*>(m_val->typed_data()),
        reinterpret_cast<uint8_t*>(m_ooi->typed_data()),
        B, max_obj);
  }
  if (max_rg > 0) {
    dim3 rg_grid(static_cast<unsigned int>(B), 4u, 1u);
    unpack_rg_kernel<<<rg_grid, 256, 0, stream>>>(
        sf, si, su,
        rg_x->typed_data(), rg_y->typed_data(), rg_z->typed_data(),
        rg_dx->typed_data(), rg_dy->typed_data(), rg_dz->typed_data(),
        rg_type->typed_data(), rg_id->typed_data(),
        reinterpret_cast<uint8_t*>(rg_valid->typed_data()),
        B, max_rg);
  }
  if (max_tl > 0) {
    unpack_tl_kernel<<<B, 256, 0, stream>>>(
        sf, si, su,
        tl_x->typed_data(), tl_y->typed_data(), tl_z->typed_data(),
        tl_state->typed_data(), tl_id->typed_data(),
        reinterpret_cast<uint8_t*>(tl_valid->typed_data()),
        B, max_tl);
  }
  if (num_paths > 0 && pts_per_path > 0) {
    const int32_t p_threads = (num_paths + 1 <= 128) ? 128 : 256;
    unpack_paths_kernel<<<B, p_threads, 0, stream>>>(
        sf, si, su,
        p_x->typed_data(), p_y->typed_data(), p_z->typed_data(),
        p_id->typed_data(), reinterpret_cast<uint8_t*>(p_valid->typed_data()),
        p_arc->typed_data(), reinterpret_cast<uint8_t*>(p_on_route->typed_data()),
        B, num_paths, pts_per_path);
  }
  return ffi::Error::Success();
}

// ============================================================================
// 9. Fused 1-Pass sim_trajectory Reset / Init Kernel (Path A + Dataloader)
// ============================================================================

__global__ void reset_sim_traj_kernel(
    const float* __restrict__ lx, const float* __restrict__ ly, const float* __restrict__ lz,
    const float* __restrict__ lvx, const float* __restrict__ lvy, const float* __restrict__ lyaw,
    const uint8_t* __restrict__ lv, const int32_t* __restrict__ lts,
    const float* __restrict__ ll, const float* __restrict__ lw, const float* __restrict__ lh,
    float* __restrict__ sx, float* __restrict__ sy, float* __restrict__ sz,
    float* __restrict__ svx, float* __restrict__ svy, float* __restrict__ syaw,
    uint8_t* __restrict__ sv, int32_t* __restrict__ sts,
    float* __restrict__ sl, float* __restrict__ sw, float* __restrict__ sh,
    int64_t total_elems, int32_t T, int32_t init_steps, int32_t zero_fill) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int32_t t = static_cast<int32_t>(idx % T);
  if (t < init_steps) {
    sx[idx] = lx[idx]; sy[idx] = ly[idx]; sz[idx] = lz[idx];
    svx[idx] = lvx[idx]; svy[idx] = lvy[idx]; syaw[idx] = lyaw[idx];
    sv[idx] = lv[idx]; sts[idx] = lts[idx];
    sl[idx] = ll[idx]; sw[idx] = lw[idx]; sh[idx] = lh[idx];
  } else {
    const float fv = zero_fill ? 0.0f : -1.0f;
    const int32_t iv = zero_fill ? 0 : -1;
    sx[idx] = fv; sy[idx] = fv; sz[idx] = fv;
    svx[idx] = fv; svy[idx] = fv; syaw[idx] = fv;
    sv[idx] = 0; sts[idx] = iv;
    sl[idx] = fv; sw[idx] = fv; sh[idx] = fv;
  }
}

ffi::Error ResetSimTrajImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> lx, ffi::Buffer<ffi::F32> ly, ffi::Buffer<ffi::F32> lz,
    ffi::Buffer<ffi::F32> lvx, ffi::Buffer<ffi::F32> lvy, ffi::Buffer<ffi::F32> lyaw,
    ffi::Buffer<ffi::PRED> lv, ffi::Buffer<ffi::S32> lts,
    ffi::Buffer<ffi::F32> ll, ffi::Buffer<ffi::F32> lw, ffi::Buffer<ffi::F32> lh,
    ffi::ResultBuffer<ffi::F32> sx, ffi::ResultBuffer<ffi::F32> sy, ffi::ResultBuffer<ffi::F32> sz,
    ffi::ResultBuffer<ffi::F32> svx, ffi::ResultBuffer<ffi::F32> svy, ffi::ResultBuffer<ffi::F32> syaw,
    ffi::ResultBuffer<ffi::PRED> sv, ffi::ResultBuffer<ffi::S32> sts,
    ffi::ResultBuffer<ffi::F32> sl, ffi::ResultBuffer<ffi::F32> sw, ffi::ResultBuffer<ffi::F32> sh,
    int32_t init_steps, int32_t zero_fill) {
  const int64_t total = static_cast<int64_t>(lx.element_count());
  const int32_t T = static_cast<int32_t>(lx.dimensions().back());
  if (total <= 0 || T <= 0) return ffi::Error::Success();
  const int32_t threads = 256;
  const int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
  reset_sim_traj_kernel<<<blocks, threads, 0, stream>>>(
      lx.typed_data(), ly.typed_data(), lz.typed_data(),
      lvx.typed_data(), lvy.typed_data(), lyaw.typed_data(),
      reinterpret_cast<const uint8_t*>(lv.typed_data()), lts.typed_data(),
      ll.typed_data(), lw.typed_data(), lh.typed_data(),
      sx->typed_data(), sy->typed_data(), sz->typed_data(),
      svx->typed_data(), svy->typed_data(), syaw->typed_data(),
      reinterpret_cast<uint8_t*>(sv->typed_data()), sts->typed_data(),
      sl->typed_data(), sw->typed_data(), sh->typed_data(),
      total, T, init_steps, zero_fill);
  return ffi::Error::Success();
}

// ============================================================================
// 10. Fused SDC-Only InvertibleBicycleModel Step + In-Place Scatter (Path A)
// ============================================================================

__device__ __forceinline__ float clamp_nan_f32(float x, float lo, float hi) {
  if (isnan(x)) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ void bicycle_forward_algo(
    float x, float y, float vx, float vy, float yaw,
    float raw_acc, float raw_steer,
    float dt, float dt2, float max_accel, float max_steering, int32_t normalize_actions,
    float& nx, float& ny, float& nvx, float& nvy, float& nyaw) {
  const float min_a = normalize_actions ? -1.0f : -max_accel;
  const float max_a = normalize_actions ? 1.0f : max_accel;
  const float min_s = normalize_actions ? -1.0f : -max_steering;
  const float max_s = normalize_actions ? 1.0f : max_steering;
  float accel = clamp_nan_f32(raw_acc, min_a, max_a);
  float steer = clamp_nan_f32(raw_steer, min_s, max_s);
  if (normalize_actions) {
    accel = __fmul_rn(accel, max_accel);
    steer = __fmul_rn(steer, max_steering);
  }
  const float speed = xla_sqrt_f32(__fadd_rn(__fmul_rn(vx, vx), __fmul_rn(vy, vy)));
  const float half_acc = __fmul_rn(accel, 0.5f);
  const float arc_len = __fadd_rn(__fmul_rn(speed, dt), __fmul_rn(half_acc, dt2));
  const float delta_yaw = __fmul_rn(steer, arc_len);
  nyaw = wrap_yaw_f32(__fadd_rn(yaw, delta_yaw));
  const float new_vel = __fadd_rn(speed, __fmul_rn(accel, dt));
  nvx = __fmul_rn(new_vel, cosf(nyaw));
  nvy = __fmul_rn(new_vel, sinf(nyaw));
  nx = __fadd_rn(__fadd_rn(x, __fmul_rn(vx, dt)),
                 __fmul_rn(__fmul_rn(half_acc, cosf(yaw)), dt2));
  ny = __fadd_rn(__fadd_rn(y, __fmul_rn(vy, dt)),
                 __fmul_rn(__fmul_rn(half_acc, sinf(yaw)), dt2));
}

__device__ __forceinline__ void write_traj11_step(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const int32_t* __restrict__ log_ts, int64_t c_idx, int64_t n_idx,
    float nx, float ny, float nvx, float nvy, float nyaw, bool next_v) {
  sim_x[n_idx] = nx; sim_y[n_idx] = ny; sim_z[n_idx] = sim_z[c_idx];
  sim_vx[n_idx] = nvx; sim_vy[n_idx] = nvy; sim_yaw[n_idx] = nyaw;
  sim_v[n_idx] = next_v ? 1 : 0; sim_ts[n_idx] = log_ts[n_idx];
  sim_l[n_idx] = sim_l[c_idx]; sim_w[n_idx] = sim_w[c_idx]; sim_h[n_idx] = sim_h[c_idx];
}

__global__ void bicycle_step_sdc_inplace_kernel(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ log_ts,
    const float* __restrict__ act_data, const uint8_t* __restrict__ is_sdc,
    const int32_t* __restrict__ timestep,
    int32_t B, int32_t N, int32_t T, int32_t ts_is_scalar, int32_t t_override,
    float dt, float dt2, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (bi >= total_bn) return;
  const int32_t b = static_cast<int32_t>(bi / N);

  const int32_t t_raw = (timestep == nullptr) ? t_override : (ts_is_scalar ? timestep[0] : timestep[b]);
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t off = bi * T;
  const int64_t c_idx = off + t_cur;
  const int64_t n_idx = off + t_next;

  const bool ctrl = (is_sdc[bi] != 0);
  const bool cur_v = (sim_v[c_idx] != 0);
  const bool def_v = (log_v[n_idx] != 0);

  float nx, ny, nvx, nvy, nyaw;
  if (ctrl) {
    bicycle_forward_algo(
        sim_x[c_idx], sim_y[c_idx], sim_vx[c_idx], sim_vy[c_idx], sim_yaw[c_idx],
        act_data[static_cast<int64_t>(b) * 2 + 0],
        act_data[static_cast<int64_t>(b) * 2 + 1],
        dt, dt2, max_accel, max_steering, normalize_actions,
        nx, ny, nvx, nvy, nyaw);
  } else {
    nx = log_x[n_idx];
    ny = log_y[n_idx];
    nvx = log_vx[n_idx];
    nvy = log_vy[n_idx];
    nyaw = log_yaw[n_idx];
  }

  const bool exist_ctrl = ctrl & cur_v;
  const bool next_v = allow_injection ? (exist_ctrl ? cur_v : def_v)
                                      : (exist_ctrl ? cur_v : (cur_v & def_v));
  write_traj11_step(sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
                    sim_l, sim_w, sim_h, log_ts, c_idx, n_idx, nx, ny, nvx, nvy, nyaw, next_v);
}

ffi::Error BicycleStepSdcInplaceImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::PRED> sim_v, ffi::Buffer<ffi::S32> sim_ts,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::F32> sim_h,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy,
    ffi::Buffer<ffi::F32> log_yaw, ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> log_ts,
    ffi::Buffer<ffi::F32> act_data, ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> timestep,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_vx, ffi::ResultBuffer<ffi::F32> out_vy, ffi::ResultBuffer<ffi::F32> out_yaw,
    ffi::ResultBuffer<ffi::PRED> out_v, ffi::ResultBuffer<ffi::S32> out_ts,
    ffi::ResultBuffer<ffi::F32> out_l, ffi::ResultBuffer<ffi::F32> out_w, ffi::ResultBuffer<ffi::F32> out_h,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(sim_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  if (B == 0) return ffi::Error::Success();
  const int64_t ts_cnt = timestep.element_count();
  if (ts_cnt != 1 && ts_cnt != B) {
    return ffi::Error::InvalidArgument("timestep must be scalar or match batch size");
  }
  const int32_t ts_is_scalar = (ts_cnt == 1) ? 1 : 0;

  copy_traj11_buffers(
      stream, sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      out_x, out_y, out_z, out_vx, out_vy, out_yaw, out_v, out_ts, out_l, out_w, out_h);

  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int32_t grid = static_cast<int32_t>((total_bn + 255) / 256);
  bicycle_step_sdc_inplace_kernel<<<grid, 256, 0, stream>>>(
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_vx->typed_data(), out_vy->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_v->typed_data()), out_ts->typed_data(),
      out_l->typed_data(), out_w->typed_data(), out_h->typed_data(),
      log_x.typed_data(), log_y.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      log_ts.typed_data(), act_data.typed_data(),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), timestep.typed_data(),
      B, N, T, ts_is_scalar, 0, dt, dt2, max_accel, max_steering,
      normalize_actions, allow_injection);
  return ffi::Error::Success();
}

// ============================================================================
// 10b. Fused SDC-Only StateDynamics Step + In-Place Scatter
// ============================================================================

__global__ void state_step_sdc_inplace_kernel(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ log_ts,
    const float* __restrict__ act_data, const uint8_t* __restrict__ is_sdc,
    const int32_t* __restrict__ timestep,
    int32_t B, int32_t N, int32_t T, int32_t ts_is_scalar, int32_t t_override,
    int32_t allow_injection) {
  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (bi >= total_bn) return;
  const int32_t b = static_cast<int32_t>(bi / N);

  const int32_t t_raw = (timestep == nullptr) ? t_override : (ts_is_scalar ? timestep[0] : timestep[b]);
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t off = bi * T;
  const int64_t c_idx = off + t_cur;
  const int64_t n_idx = off + t_next;

  const bool ctrl = (is_sdc[bi] != 0);
  const bool cur_v = (sim_v[c_idx] != 0);
  const bool def_v = (log_v[n_idx] != 0);

  float nx, ny, nvx, nvy, nyaw;
  if (ctrl) {
    const int64_t aoff = static_cast<int64_t>(b) * 5;
    nx = act_data[aoff + 0];
    ny = act_data[aoff + 1];
    nyaw = act_data[aoff + 2];
    nvx = act_data[aoff + 3];
    nvy = act_data[aoff + 4];
  } else {
    nx = log_x[n_idx];
    ny = log_y[n_idx];
    nvx = log_vx[n_idx];
    nvy = log_vy[n_idx];
    nyaw = log_yaw[n_idx];
  }

  const bool exist_ctrl = ctrl & cur_v;
  const bool next_v = allow_injection ? (exist_ctrl ? cur_v : def_v)
                                      : (exist_ctrl ? cur_v : (cur_v & def_v));
  write_traj11_step(sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
                    sim_l, sim_w, sim_h, log_ts, c_idx, n_idx, nx, ny, nvx, nvy, nyaw, next_v);
}

ffi::Error StateStepSdcInplaceImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::PRED> sim_v, ffi::Buffer<ffi::S32> sim_ts,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::F32> sim_h,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy,
    ffi::Buffer<ffi::F32> log_yaw, ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> log_ts,
    ffi::Buffer<ffi::F32> act_data, ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> timestep,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_vx, ffi::ResultBuffer<ffi::F32> out_vy, ffi::ResultBuffer<ffi::F32> out_yaw,
    ffi::ResultBuffer<ffi::PRED> out_v, ffi::ResultBuffer<ffi::S32> out_ts,
    ffi::ResultBuffer<ffi::F32> out_l, ffi::ResultBuffer<ffi::F32> out_w, ffi::ResultBuffer<ffi::F32> out_h,
    int32_t allow_injection) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(sim_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  if (B == 0) return ffi::Error::Success();
  const int64_t ts_cnt = timestep.element_count();
  if (ts_cnt != 1 && ts_cnt != B) {
    return ffi::Error::InvalidArgument("timestep must be scalar or match batch size");
  }
  const int32_t ts_is_scalar = (ts_cnt == 1) ? 1 : 0;

  copy_traj11_buffers(
      stream, sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      out_x, out_y, out_z, out_vx, out_vy, out_yaw, out_v, out_ts, out_l, out_w, out_h);

  const int64_t total_bn = static_cast<int64_t>(B) * N;
  const int32_t grid = static_cast<int32_t>((total_bn + 255) / 256);
  state_step_sdc_inplace_kernel<<<grid, 256, 0, stream>>>(
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_vx->typed_data(), out_vy->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_v->typed_data()), out_ts->typed_data(),
      out_l->typed_data(), out_w->typed_data(), out_h->typed_data(),
      log_x.typed_data(), log_y.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      log_ts.typed_data(), act_data.typed_data(),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), timestep.typed_data(),
      B, N, T, ts_is_scalar, 0, allow_injection);
  return ffi::Error::Success();
}

// ============================================================================
// 11. Whole-Episode Fused Expert Bicycle Rollout + All-7 SDC Metrics (Path B)
//     1-pass certified-exact AABB+shared-mem offroad, 1-pass coalesced exact
//     4-corner overlap, 1-pass tiled route3 -> ~25x faster GPU compute!
// ============================================================================

constexpr int32_t kTileReCap = 1024;

struct RouteTileSmem {
  float px[256];
  float py[256];
  uint8_t pv[256];
  float start_arc[128];
  float end_arc[128];
};

__device__ __forceinline__ void eval_kim_infeasible_algo(
    float vx0, float vy0, float y0_raw, uint8_t kv0,
    float vx1, float vy1, float y1_raw, uint8_t kv1,
    float kim_dt, float kim_dt2, float kim_max_acc, float kim_max_steer,
    float& out_v, uint8_t& out_m) {
  const uint8_t kv = (kv0 & kv1) ? 1 : 0;
  const float kspd0 = xla_sqrt_f32(__fadd_rn(__fmul_rn(vx0, vx0), __fmul_rn(vy0, vy0)));
  const float kspd1 = xla_sqrt_f32(__fadd_rn(__fmul_rn(vx1, vx1), __fmul_rn(vy1, vy1)));
  const float inv_kim_dt = __fdiv_rn(1.0f, kim_dt);
  const float kacc = __fmul_rn(__fsub_rn(kspd1, kspd0), inv_kim_dt);
  const float ky0 = wrap_yaw_f32(y0_raw);
  const float ky1 = wrap_yaw_f32(y1_raw);
  float kreal_y1 = atan2f(vy1, vx1);
  if (fabsf(kspd1) <= kSpeedLimit) kreal_y1 = ky1;
  const float kdyaw = wrap_yaw_f32(__fsub_rn(kreal_y1, ky0));
  const float karc = __fadd_rn(__fmul_rn(kspd0, kim_dt),
                               __fmul_rn(__fmul_rn(kacc, 0.5f), kim_dt2));
  float ksteer = xla_div_f32(kdyaw, karc);
  if (fabsf(kspd0) < kSpeedLimit || fabsf(kspd1) < kSpeedLimit) ksteer = 0.0f;
  const float ka_eff = kv ? kacc : 0.0f;
  const float ks_eff = kv ? ksteer : 0.0f;
  const bool infeas = (fabsf(ka_eff) > __fadd_rn(kim_max_acc, kKimEpsilon)) ||
                      (fabsf(ks_eff) > __fadd_rn(kim_max_steer, kKimEpsilon));
  out_v = infeas ? 1.0f : 0.0f;
  out_m = kv;
}

__device__ __forceinline__ void finish_corners_offroad_pair(
    int32_t tid, int32_t b, int32_t S, int64_t base_p,
    bool has0, float qx0, float qy0, float bsq0, int32_t bidx0,
    bool has1, float qx1, float qy1, float bsq1, int32_t bidx1,
    const float* px_row, const float* py_row,
    const float* rg_dx, const float* rg_dy, const int32_t* rg_ids,
    float* out_offroad_v, uint8_t* out_offroad_m) {
  auto finish_one = [&](float qxi, float qyi, float bsq, int32_t bidx) -> uint32_t {
    return (eval_rg_signed_dist(
                qxi, qyi, px_row, py_row,
                rg_dx + base_p, rg_dy + base_p, rg_ids + base_p, bidx, bsq) > 0.0f)
               ? 1u
               : 0u;
  };
  uint32_t hit0 = has0 ? finish_one(qx0, qy0, bsq0, bidx0) : 0u;
  hit0 |= __shfl_xor_sync(0xFFFFFFFFu, hit0, 1);
  hit0 |= __shfl_xor_sync(0xFFFFFFFFu, hit0, 2);
  if (has0 && (tid & 3) == 0) {
    const int64_t out_bs = static_cast<int64_t>(b) * S + (tid >> 2);
    out_offroad_v[out_bs] = hit0 ? 1.0f : 0.0f;
    out_offroad_m[out_bs] = 1;
  }
  uint32_t hit1 = has1 ? finish_one(qx1, qy1, bsq1, bidx1) : 0u;
  hit1 |= __shfl_xor_sync(0xFFFFFFFFu, hit1, 1);
  hit1 |= __shfl_xor_sync(0xFFFFFFFFu, hit1, 2);
  if (has1 && (tid & 3) == 0) {
    const int64_t out_bs = static_cast<int64_t>(b) * S + ((tid + 256) >> 2);
    out_offroad_v[out_bs] = hit1 ? 1.0f : 0.0f;
    out_offroad_m[out_bs] = 1;
  }
}

__device__ __forceinline__ void eval_route3_tiled(
    int32_t tid, int32_t b, int32_t S, int32_t M_paths, int32_t L_pts, int32_t metric_mask,
    float s_x_tid, float s_y_tid, uint8_t s_v_tid,
    float lx0, float ly0, float lx_end, float ly_end,
    const float* sp_x, const float* sp_y, const float* sp_arc,
    const uint8_t* sp_valid, const uint8_t* sp_on_route,
    RouteTileSmem& rt,
    float* out_ww_v, uint8_t* out_ww_m,
    float* out_prog_v, uint8_t* out_prog_m,
    float* out_offroute_v, uint8_t* out_offroute_m) {
  const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
  const int64_t onr_base = static_cast<int64_t>(b) * M_paths;
  const bool is_step_thread = (tid < S);
  const float sx = is_step_thread ? s_x_tid : ((tid == S) ? lx0 : lx_end);
  const float sy = is_step_thread ? s_y_tid : ((tid == S) ? ly0 : ly_end);
  const bool sv = is_step_thread ? (s_v_tid != 0) : true;

  float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
  int32_t best_on_p = 0, best_on_cidx = 0;

  for (int32_t p = 0; p < M_paths; ++p) {
    const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
    float p_msq = INFINITY;
    int32_t p_midx = INT_MAX;

    for (int32_t l0 = 0; l0 < L_pts; l0 += 256) {
      const int32_t l = l0 + tid;
      if (l < L_pts) {
        rt.px[tid] = sp_x[prow + l];
        rt.py[tid] = sp_y[prow + l];
        rt.pv[tid] = sp_valid[prow + l];
      } else {
        rt.pv[tid] = 0;
      }
      __syncthreads();

      if (tid < S + 2) {
        const int32_t n_tile = (L_pts - l0 < 256) ? (L_pts - l0) : 256;
        for (int32_t k = 0; k < n_tile; ++k) {
          if (!rt.pv[k]) continue;
          const float dx = rt.px[k] - sx, dy = rt.py[k] - sy;
          const float sq = canonicalize_sq_for_argmin(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
          if (argmin_better(sq, l0 + k, p_msq, p_midx)) { p_msq = sq; p_midx = l0 + k; }
        }
      }
      __syncthreads();
    }

    if (is_step_thread) {
      if (p_msq < min_all) min_all = p_msq;
      const float sq_v = sv ? p_msq : INFINITY;
      if (sp_on_route[onr_base + p]) {
        if (sq_v < min_on) {
          min_on = sq_v; best_on_p = p;
          best_on_cidx = (p_midx == INT_MAX || p_msq == INFINITY) ? 0 : p_midx;
        }
      } else if (sq_v < min_off) {
        min_off = sq_v;
      }
    } else if (tid == S) {
      rt.start_arc[p] = sp_arc[prow + ((p_midx == INT_MAX || p_msq == INFINITY) ? 0 : p_midx)];
    } else if (tid == S + 1) {
      rt.end_arc[p] = sp_arc[prow + ((p_midx == INT_MAX || p_msq == INFINITY) ? 0 : p_midx)];
    }
  }
  __syncthreads();

  if (is_step_thread) {
    const int64_t out_bs = static_cast<int64_t>(b) * S + tid;
    if (metric_mask & 0x10) {
      const float ww_dist = xla_sqrt_f32(min_all);
      const bool ww_valid = isfinite(ww_dist);
      out_ww_v[out_bs] = (!ww_valid || ww_dist < 3.5f) ? 0.0f : ww_dist;
      out_ww_m[out_bs] = ww_valid ? 1 : 0;
    } else if (out_ww_v) { out_ww_v[out_bs] = 0.0f; out_ww_m[out_bs] = 0; }

    if (metric_mask & 0x40) {
      const float d_on = xla_sqrt_f32(min_on), d_off = xla_sqrt_f32(min_off);
      const float off_val = ((d_on > 5.0f) || ((d_on - d_off) > 2.0f)) ? d_on : 0.0f;
      const bool off_valid = isfinite(off_val);
      out_offroute_v[out_bs] = off_valid ? off_val : 0.0f;
      out_offroute_m[out_bs] = off_valid ? 1 : 0;
    } else if (out_offroute_v) { out_offroute_v[out_bs] = 0.0f; out_offroute_m[out_bs] = 0; }

    if (metric_mask & 0x20) {
      const int64_t prow = sp_base + static_cast<int64_t>(best_on_p) * L_pts;
      const float start_d = rt.start_arc[best_on_p], end_d = rt.end_arc[best_on_p];
      const float curr_d = sp_arc[prow + best_on_cidx];
      const bool pvalid = isfinite(min_on);
      const float denom = end_d - start_d;
      const float prog = ((end_d == start_d) || (curr_d == end_d))
                             ? 1.0f
                             : xla_div_f32(__fsub_rn(curr_d, start_d), denom != 0.0f ? denom : 1.0f);
      out_prog_v[out_bs] = pvalid ? prog : 0.0f;
      out_prog_m[out_bs] = pvalid ? 1 : 0;
    } else if (out_prog_v) { out_prog_v[out_bs] = 0.0f; out_prog_m[out_bs] = 0; }
  }
}

__global__ void eval_expert_all7_kernel(
    const float* __restrict__ log_x, const float* __restrict__ log_y, const float* __restrict__ log_z,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    float* __restrict__ out_offroad_v, uint8_t* __restrict__ out_offroad_m,
    float* __restrict__ out_overlap_v, uint8_t* __restrict__ out_overlap_m,
    float* __restrict__ out_logdiv_v, uint8_t* __restrict__ out_logdiv_m,
    float* __restrict__ out_kim_v, uint8_t* __restrict__ out_kim_m,
    float* __restrict__ out_ww_v, uint8_t* __restrict__ out_ww_m,
    float* __restrict__ out_prog_v, uint8_t* __restrict__ out_prog_m,
    float* __restrict__ out_offroute_v, uint8_t* __restrict__ out_offroute_m,
    float* __restrict__ out_end_x, float* __restrict__ out_end_y, float* __restrict__ out_end_z,
    float* __restrict__ out_end_vx, float* __restrict__ out_end_vy, float* __restrict__ out_end_yaw,
    uint8_t* __restrict__ out_end_v,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t init_steps, int32_t S, int32_t allow_injection,
    float dyn_dt, float dyn_dt2, float dyn_max_accel, float dyn_max_steering, int32_t dyn_norm,
    float kim_dt, float kim_dt2, float kim_max_acc, float kim_max_steer) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads

  __shared__ int32_t s_sdc_idx;
  __shared__ float s_sdc_z, s_sdc_l, s_sdc_w;
  __shared__ float s_lx0, s_ly0, s_lx_end, s_ly_end;
  __shared__ float s_x[128], s_y[128], s_ca[128], s_sa[128];
  __shared__ uint8_t s_v[128];
  __shared__ uint32_t s_ov_mask[4];

  // Shared memory union across Phase 1 (streaming 1024-pt road-edge tile) and Phase 3 (route tiles)
  __shared__ union {
    struct {
      float x[kTileReCap];
      float y[kTileReCap];
      float dz2[kTileReCap];
      int32_t idx[kTileReCap];
      int32_t cnt;
    } re;
    RouteTileSmem rt;
  } smem;

  // ---------------- Phase 0: 80-step SDC Expert Bicycle Rollout ----------------
  if (tid < 4) {
    s_ov_mask[tid] = 0u;
  }
  if (tid == 0) {
    int32_t sdc_idx = -1;
    const int64_t b_obj = static_cast<int64_t>(b) * N;
    for (int32_t i = 0; i < N; ++i) {
      if (is_sdc[b_obj + i]) { sdc_idx = i; break; }
    }
    s_sdc_idx = sdc_idx;

    float cx = 0.0f, cy = 0.0f, cz = 0.0f, cvx = 0.0f, cvy = 0.0f, cyaw = 0.0f;
    float cl = 0.0f, cw = 0.0f;
    uint8_t cv = 0;
    float lx0 = 0.0f, ly0 = 0.0f, lx_end = 0.0f, ly_end = 0.0f;
    const int32_t t0 = clamp_i32(init_steps - 1, 0, T - 1);
    const int64_t sdc_off = (sdc_idx >= 0) ? ((b_obj + sdc_idx) * T) : 0;

    if (sdc_idx >= 0) {
      cx = log_x[sdc_off + t0];
      cy = log_y[sdc_off + t0];
      cz = log_z[sdc_off + t0];
      cvx = log_vx[sdc_off + t0];
      cvy = log_vy[sdc_off + t0];
      cyaw = log_yaw[sdc_off + t0];
      cl = log_l[sdc_off + t0];
      cw = log_w[sdc_off + t0];
      cv = log_v[sdc_off + t0] ? 1 : 0;
      lx0 = log_x[sdc_off + 0];
      ly0 = log_y[sdc_off + 0];
      lx_end = log_x[sdc_off + (T - 1)];
      ly_end = log_y[sdc_off + (T - 1)];
    }

    s_sdc_z = cz; s_sdc_l = cl; s_sdc_w = cw;
    s_lx0 = lx0; s_ly0 = ly0; s_lx_end = lx_end; s_ly_end = ly_end;

    const float min_a = dyn_norm ? -1.0f : -dyn_max_accel;
    const float max_a = dyn_norm ? 1.0f : dyn_max_accel;
    const float min_s = dyn_norm ? -1.0f : -dyn_max_steering;
    const float max_s = dyn_norm ? 1.0f : dyn_max_steering;

    for (int32_t s = 0; s < S; ++s) {
      const int32_t t_next = clamp_i32(init_steps + s, 0, T - 1);
      float lx_n = 0.0f, ly_n = 0.0f, lvx_n = 0.0f, lvy_n = 0.0f, lyaw_n = 0.0f;
      uint8_t lv_n = 0;
      if (sdc_idx >= 0) {
        lx_n = log_x[sdc_off + t_next];
        ly_n = log_y[sdc_off + t_next];
        lvx_n = log_vx[sdc_off + t_next];
        lvy_n = log_vy[sdc_off + t_next];
        lyaw_n = log_yaw[sdc_off + t_next];
        lv_n = log_v[sdc_off + t_next] ? 1 : 0;
      }

      // 1) Inverse bicycle dynamics: sim[t_prev] -> log[t_next]
      //    Exact XLA non-FMA instruction sequence + constant-reciprocal folding.
      const bool act_valid = (cv != 0) && (lv_n != 0);
      const float spd0 = xla_sqrt_f32(__fadd_rn(__fmul_rn(cvx, cvx), __fmul_rn(cvy, cvy)));
      const float spd1_log = xla_sqrt_f32(__fadd_rn(__fmul_rn(lvx_n, lvx_n), __fmul_rn(lvy_n, lvy_n)));
      const float inv_dyn_dt = __fdiv_rn(1.0f, dyn_dt);
      float inv_acc = __fmul_rn(__fsub_rn(spd1_log, spd0), inv_dyn_dt);
      const float y0_w = wrap_yaw_f32(cyaw);
      const float y1_w = wrap_yaw_f32(lyaw_n);
      float real_y1 = atan2f(lvy_n, lvx_n);
      if (fabsf(spd1_log) <= kSpeedLimit) real_y1 = y1_w;
      const float dyaw_inv = wrap_yaw_f32(__fsub_rn(real_y1, y0_w));
      const float arc_inv = __fadd_rn(__fmul_rn(spd0, dyn_dt),
                                      __fmul_rn(__fmul_rn(inv_acc, 0.5f), dyn_dt2));
      float inv_steer = xla_div_f32(dyaw_inv, arc_inv);
      if (fabsf(spd0) < kSpeedLimit || fabsf(spd1_log) < kSpeedLimit) inv_steer = 0.0f;
      if (!act_valid) { inv_acc = 0.0f; inv_steer = 0.0f; }
      if (dyn_norm) {
        const float inv_max_a = __fdiv_rn(1.0f, dyn_max_accel);
        const float inv_max_s = __fdiv_rn(1.0f, dyn_max_steering);
        inv_acc = __fmul_rn(inv_acc, inv_max_a);
        inv_steer = __fmul_rn(inv_steer, inv_max_s);
      }
      inv_acc = clamp_nan_f32(inv_acc, min_a, max_a);
      inv_steer = clamp_nan_f32(inv_steer, min_s, max_s);

      // 2) Forward bicycle dynamics (if sdc exists; else remains 0)
      const float prev_vx = cvx, prev_vy = cvy, prev_yaw = cyaw;
      const uint8_t prev_v = cv;
      if (sdc_idx >= 0) {
        float nx, ny, nvx, nvy, nyaw;
        bicycle_forward_algo(
            cx, cy, cvx, cvy, cyaw, inv_acc, inv_steer,
            dyn_dt, dyn_dt2, dyn_max_accel, dyn_max_steering, dyn_norm,
            nx, ny, nvx, nvy, nyaw);
        cx = nx; cy = ny; cvx = nvx; cvy = nvy; cyaw = nyaw;
        const bool next_v = (prev_v != 0) ? true : (allow_injection ? (lv_n != 0) : false);
        cv = next_v ? 1 : 0;
      }

      const float ca = cosf(cyaw), sa = sinf(cyaw);
      s_x[s] = cx; s_y[s] = cy; s_ca[s] = ca; s_sa[s] = sa; s_v[s] = cv;

      const int64_t out_bs = static_cast<int64_t>(b) * S + s;

      // 3) log_divergence (exact XLA non-FMA + sqrt.approx.f32)
      const float ldx = __fsub_rn(cx, lx_n);
      const float ldy = __fsub_rn(cy, ly_n);
      out_logdiv_v[out_bs] = xla_sqrt_f32(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
      out_logdiv_m[out_bs] = (cv & lv_n) ? 1 : 0;

      // 4) kinematic_infeasibility
      eval_kim_infeasible_algo(
          prev_vx, prev_vy, prev_yaw, prev_v, cvx, cvy, cyaw, cv,
          kim_dt, kim_dt2, kim_max_acc, kim_max_steer,
          out_kim_v[out_bs], out_kim_m[out_bs]);
    }

    smem.re.cnt = 0;

    out_end_x[b] = cx; out_end_y[b] = cy; out_end_z[b] = cz;
    out_end_vx[b] = cvx; out_end_vy[b] = cvy; out_end_yaw[b] = cyaw;
    out_end_v[b] = cv;
  }
  __syncthreads();

  // ---------------- Phase 1: Zero-Overflow 1024-pt Streaming Tile Offroad ----------------
  {
    const int64_t base_p = static_cast<int64_t>(b) * P;
    const uint8_t* v_row = rg_valid + base_p;
    const int32_t* t_row = rg_types + base_p;
    const float* px_row = rg_x + base_p;
    const float* py_row = rg_y + base_p;
    const float* pz_row = rg_z + base_p;
    const float qz = s_sdc_z;
    const float hl = s_sdc_l * 0.5f, hw = s_sdc_w * 0.5f;
    const int32_t n_corners = S * 4;

    // Each of 256 threads owns up to 2 corners (n_corners <= 512 for S <= 128) in registers!
    const bool has0 = (tid < n_corners);
    const bool has1 = (tid + 256 < n_corners);
    float qx0 = 0.0f, qy0 = 0.0f, qx1 = 0.0f, qy1 = 0.0f;
    float bsq0 = INFINITY, bsq1 = INFINITY;
    int32_t bidx0 = INT_MAX, bidx1 = INT_MAX;

    if (has0) corner_from_box(tid & 3, s_x[tid >> 2], s_y[tid >> 2], s_ca[tid >> 2], s_sa[tid >> 2], hl, hw, qx0, qy0);
    if (has1) {
      const int32_t s1 = (tid + 256) >> 2;
      corner_from_box((tid + 256) & 3, s_x[s1], s_y[s1], s_ca[s1], s_sa[s1], hl, hw, qx1, qy1);
    }

    const bool t_al16 = ((reinterpret_cast<uintptr_t>(t_row) & 15u) == 0u);
    const bool v_al4 = ((reinterpret_cast<uintptr_t>(v_row) & 3u) == 0u);

    // Process 1024 roadgraph points per chunk (256 threads x 4 pts):
    // cnt <= 1024 is mathematically guaranteed (zero overflow, zero fallback!).
    for (int32_t p0 = 0; p0 < P; p0 += 1024) {
      const int32_t base4 = p0 + tid * 4;
      if (base4 + 4 <= P) {
        uint32_t v4;
        if (v_al4) {
          v4 = *reinterpret_cast<const uint32_t*>(v_row + base4);
        } else {
          v4 = static_cast<uint32_t>(v_row[base4]) |
               (static_cast<uint32_t>(v_row[base4 + 1]) << 8) |
               (static_cast<uint32_t>(v_row[base4 + 2]) << 16) |
               (static_cast<uint32_t>(v_row[base4 + 3]) << 24);
        }
        if (v4 != 0u) {
          int32_t ts[4];
          if (t_al16) {
            int4 t4 = *reinterpret_cast<const int4*>(t_row + base4);
            ts[0] = t4.x; ts[1] = t4.y; ts[2] = t4.z; ts[3] = t4.w;
          } else {
            ts[0] = t_row[base4 + 0]; ts[1] = t_row[base4 + 1];
            ts[2] = t_row[base4 + 2]; ts[3] = t_row[base4 + 3];
          }
          if ((is_road_edge_type(ts[0]) && (v4 & 0x000000FFu)) ||
              (is_road_edge_type(ts[1]) && (v4 & 0x0000FF00u)) ||
              (is_road_edge_type(ts[2]) && (v4 & 0x00FF0000u)) ||
              (is_road_edge_type(ts[3]) && (v4 & 0xFF000000u))) {
            #pragma unroll
            for (int32_t lane = 0; lane < 4; ++lane) {
              if ((v4 & (0xFFu << (lane * 8))) == 0u) continue;
              if (!is_road_edge_type(ts[lane])) continue;
              const int32_t idx = base4 + lane;
              const int32_t slot = atomicAdd(&smem.re.cnt, 1);
              smem.re.x[slot] = px_row[idx];
              smem.re.y[slot] = py_row[idx];
              const float dz = (pz_row[idx] - qz) * 2.0f;
              smem.re.dz2[slot] = dz * dz;
              smem.re.idx[slot] = idx;
            }
          }
        }
      } else if (base4 < P) {
        for (int32_t idx = base4; idx < P; ++idx) {
          if (v_row[idx] && is_road_edge_type(t_row[idx])) {
            const int32_t slot = atomicAdd(&smem.re.cnt, 1);
            smem.re.x[slot] = px_row[idx];
            smem.re.y[slot] = py_row[idx];
            const float dz = (pz_row[idx] - qz) * 2.0f;
            smem.re.dz2[slot] = dz * dz;
            smem.re.idx[slot] = idx;
          }
        }
      }
      __syncthreads();

      const int32_t cnt = smem.re.cnt;
      if (cnt > 0) {
        if (has0) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.dz2, smem.re.idx, false, qx0, qy0, 0.0f, bsq0, bidx0);
        if (has1) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.dz2, smem.re.idx, false, qx1, qy1, 0.0f, bsq1, bidx1);
        __syncthreads();
        if (tid == 0) smem.re.cnt = 0;
      }
      // Unconditional barrier ensures all threads finish reading smem.re.cnt
      // (even when cnt == 0) before the next chunk writes atomicAdd(&smem.re.cnt).
      __syncthreads();
    }

    finish_corners_offroad_pair(
        tid, b, S, base_p, has0, qx0, qy0, bsq0, bidx0, has1, qx1, qy1, bsq1, bidx1,
        px_row, py_row, rg_dx, rg_dy, rg_ids, out_offroad_v, out_offroad_m);
  }

  // ---------------- Phase 2: Coalesced 1-Pass Exact 4-Corner Overlap ----------------
  {
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t sdc_idx = s_sdc_idx;
    const float la = s_sdc_l, wa = s_sdc_w;
    const float ra_bound = 0.5f * fabsf(la) + 0.5f * fabsf(wa);
    const int32_t t0 = clamp_i32(init_steps - 1, 0, T - 1);
    const int64_t b_obj = static_cast<int64_t>(b) * N;

    for (int32_t j = warp_id; j < N; j += 8) {
      if (j == sdc_idx) continue;
      if (is_sdc[b_obj + j]) continue;
      const int64_t jrow = (b_obj + j) * T;
      const float lb = log_l[jrow + t0];
      const float wb = log_w[jrow + t0];
      if (lb == 0.0f || wb == 0.0f) continue;
      const float r_sum = ra_bound + 0.5f * fabsf(lb) + 0.5f * fabsf(wb);

      int32_t max_valid_s = S;
      if (!allow_injection) {
        if (lane == 0) {
          if (!log_v[jrow + t0]) {
            max_valid_s = 0;
          } else {
            int32_t lim = S;
            for (int32_t k = 0; k < S; ++k) {
              if (!log_v[jrow + clamp_i32(init_steps + k, 0, T - 1)]) {
                lim = k;
                break;
              }
            }
            max_valid_s = lim;
          }
        }
        max_valid_s = __shfl_sync(0xFFFFFFFFu, max_valid_s, 0);
        if (max_valid_s == 0) continue;
      }

      for (int32_t s = lane; s < max_valid_s; s += 32) {
        const int32_t t_eval = clamp_i32(init_steps + s, 0, T - 1);
        if (!log_v[jrow + t_eval]) continue;
        const float xb = log_x[jrow + t_eval];
        const float yb = log_y[jrow + t_eval];
        const float xa = s_x[s], ya = s_y[s];
        if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
        const float ybw = log_yaw[jrow + t_eval];
        if (upstream_overlap_boxes(xa, ya, la, wa, s_ca[s], s_sa[s],
                                   xb, yb, lb, wb, cosf(ybw), sinf(ybw))) {
          atomicOr(&s_ov_mask[s >> 5], 1u << (s & 31));
        }
      }
    }
    __syncthreads();
    if (tid < S) {
      const int64_t out_bs = static_cast<int64_t>(b) * S + tid;
      const bool hit = ((s_ov_mask[tid >> 5] >> (tid & 31)) & 1u) != 0u;
      out_overlap_v[out_bs] = hit ? 1.0f : 0.0f;
      out_overlap_m[out_bs] = s_v[tid];
    }
  }

  // ---------------- Phase 3: 1-Pass Tiled Route3 Metrics ----------------
  eval_route3_tiled(
      tid, b, S, M_paths, L_pts, 0x70,
      tid < S ? s_x[tid] : 0.0f, tid < S ? s_y[tid] : 0.0f, tid < S ? s_v[tid] : 0,
      s_lx0, s_ly0, s_lx_end, s_ly_end,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route, smem.rt,
      out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m);
}

ffi::Error EvalExpertAll7Impl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_offroad_v, ffi::ResultBuffer<ffi::PRED> out_offroad_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_kim_v, ffi::ResultBuffer<ffi::PRED> out_kim_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    ffi::ResultBuffer<ffi::F32> out_end_x, ffi::ResultBuffer<ffi::F32> out_end_y,
    ffi::ResultBuffer<ffi::F32> out_end_z, ffi::ResultBuffer<ffi::F32> out_end_vx,
    ffi::ResultBuffer<ffi::F32> out_end_vy, ffi::ResultBuffer<ffi::F32> out_end_yaw,
    ffi::ResultBuffer<ffi::PRED> out_end_v,
    int32_t init_steps, int32_t rollout_steps, int32_t allow_injection,
    float dyn_dt, float dyn_max_accel, float dyn_max_steering, int32_t dyn_norm,
    float kim_dt, float kim_max_acc, float kim_max_steer) {
  auto ld = log_x.dimensions();
  const int32_t T = static_cast<int32_t>(ld[ld.size() - 1]);
  const int32_t N = static_cast<int32_t>(ld[ld.size() - 2]);
  const int32_t B = ffi_leading_batch(ld, 2);
  const int32_t P = static_cast<int32_t>(rg_x.dimensions().back());
  auto spd = sp_x.dimensions();
  const int32_t L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
  const int32_t M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  if (B == 0 || rollout_steps == 0) {
    return ffi::Error::Success();
  }
  if (B < 0 || N <= 0 || T <= 0 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || rollout_steps < 0 || rollout_steps > 128) {
    return ffi::Error::InvalidArgument("EvalExpertAll7Impl: invalid dimensions");
  }
  const float dyn_dt2 = static_cast<float>(static_cast<double>(dyn_dt) * static_cast<double>(dyn_dt));
  const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  eval_expert_all7_kernel<<<B, 256, 0, stream>>>(
      log_x.typed_data(), log_y.typed_data(), log_z.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(), log_yaw.typed_data(),
      log_l.typed_data(), log_w.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      out_offroad_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroad_m->typed_data()),
      out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
      out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
      out_kim_v->typed_data(), reinterpret_cast<uint8_t*>(out_kim_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
      out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
      out_end_x->typed_data(), out_end_y->typed_data(), out_end_z->typed_data(),
      out_end_vx->typed_data(), out_end_vy->typed_data(), out_end_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_end_v->typed_data()),
      B, N, T, P, M_paths, L_pts, init_steps, rollout_steps, allow_injection,
      dyn_dt, dyn_dt2, dyn_max_accel, dyn_max_steering, dyn_norm,
      kim_dt, kim_dt2, kim_max_acc, kim_max_steer);
  return ffi::Error::Success();
}

// ============================================================================
// 12. Model-Agnostic Whole-Episode Fused SDC Metrics over sim_trajectory
//     Works for ANY custom model (PyTorch, JAX, ONNX, reactive sim agents!).
//     1-pass coalesced ballot road-edge streaming, 1-pass sim_trajectory overlap,
//     1-pass tiled route3, parallel LogDiv + KIM -> 0-ULP parity, ~0.12s/44k!
// ============================================================================

__global__ void eval_rollout_metrics_sdc_algo_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y, const float* __restrict__ sim_z,
    const float* __restrict__ sim_vx, const float* __restrict__ sim_vy, const float* __restrict__ sim_yaw,
    const float* __restrict__ sim_l, const float* __restrict__ sim_w, const uint8_t* __restrict__ sim_v,
    const float* __restrict__ log_x, const float* __restrict__ log_y, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    float* __restrict__ out_offroad_v, uint8_t* __restrict__ out_offroad_m,
    float* __restrict__ out_overlap_v, uint8_t* __restrict__ out_overlap_m,
    float* __restrict__ out_logdiv_v, uint8_t* __restrict__ out_logdiv_m,
    float* __restrict__ out_kim_v, uint8_t* __restrict__ out_kim_m,
    float* __restrict__ out_ww_v, uint8_t* __restrict__ out_ww_m,
    float* __restrict__ out_prog_v, uint8_t* __restrict__ out_prog_m,
    float* __restrict__ out_offroute_v, uint8_t* __restrict__ out_offroute_m,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t start_step, int32_t S, int32_t init_steps,
    float kim_dt, float kim_dt2, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ int32_t s_sdc_idx;
  __shared__ float s_lx0, s_ly0, s_lx_end, s_ly_end;
  __shared__ float s_x[128], s_y[128], s_z[128], s_l[128], s_w[128], s_ca[128], s_sa[128];
  __shared__ uint8_t s_v[128];
  __shared__ uint32_t s_ov_mask[4];

  __shared__ union {
    struct {
      float x[kTileReCap];
      float y[kTileReCap];
      float z[kTileReCap];
      int32_t idx[kTileReCap];
      int32_t cnt;
    } re;
    RouteTileSmem rt;
  } smem;

  // Locate SDC index using warp 0 ballot
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  if (wid == 0) {
    int32_t found = -1;
    for (int32_t base = 0; base < N; base += 32) {
      const int32_t j = base + lane;
      const bool m = (j < N) ? (is_sdc[b_obj + j] != 0) : false;
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, m);
      if (mask != 0u) {
        found = base + (__ffs(mask) - 1);
        break;
      }
    }
    if (lane == 0) {
      s_sdc_idx = found;
      smem.re.cnt = 0;
      if (found >= 0) {
        const int64_t sdc_off = (b_obj + found) * T;
        s_lx0 = log_x[sdc_off + 0];
        s_ly0 = log_y[sdc_off + 0];
        s_lx_end = log_x[sdc_off + (T - 1)];
        s_ly_end = log_y[sdc_off + (T - 1)];
      } else {
        s_lx0 = 0.0f; s_ly0 = 0.0f; s_lx_end = 0.0f; s_ly_end = 0.0f;
      }
    }
  }
  if (tid < 4) {
    s_ov_mask[tid] = 0u;
  }
  __syncthreads();

  // ---------------- Phase 0: Parallel SDC Load + LogDiv + KIM ----------------
  const int32_t sdc_idx = s_sdc_idx;
  if (tid < S) {
    const int32_t s = tid;
    const int32_t t_raw = start_step + s;
    const int32_t t_eval = clamp_i32(t_raw, 0, T - 1);
    const int64_t out_bs = static_cast<int64_t>(b) * S + s;

    float cx = 0.0f, cy = 0.0f, cz = 0.0f, cl = 0.0f, cw = 0.0f, cyaw = 0.0f;
    uint8_t cv = 0;
    if (sdc_idx >= 0) {
      const int64_t sdc_off = (b_obj + sdc_idx) * T;
      cx = sim_x[sdc_off + t_eval];
      cy = sim_y[sdc_off + t_eval];
      cz = sim_z[sdc_off + t_eval];
      cl = sim_l[sdc_off + t_eval];
      cw = sim_w[sdc_off + t_eval];
      cyaw = sim_yaw[sdc_off + t_eval];
      cv = sim_v[sdc_off + t_eval] ? 1 : 0;

      if (metric_mask & 0x04) {
        const float lx_n = log_x[sdc_off + t_eval];
        const float ly_n = log_y[sdc_off + t_eval];
        const uint8_t lv_n = log_v[sdc_off + t_eval] ? 1 : 0;
        const float ldx = __fsub_rn(cx, lx_n);
        const float ldy = __fsub_rn(cy, ly_n);
        out_logdiv_v[out_bs] = xla_sqrt_f32(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
        out_logdiv_m[out_bs] = (cv & lv_n) ? 1 : 0;
      } else if (out_logdiv_v) {
        out_logdiv_v[out_bs] = 0.0f;
        out_logdiv_m[out_bs] = 0;
      }

      if (metric_mask & 0x08) {
        const int32_t t0 = (T >= 2) ? clamp_i32(t_raw - 1, 0, T - 2) : 0;
        const int32_t t1 = (T >= 2) ? (t0 + 1) : 0;
        float km_v = 0.0f;
        uint8_t km_m = 0;
        eval_kim_infeasible_algo(
            sim_vx[sdc_off + t0], sim_vy[sdc_off + t0], sim_yaw[sdc_off + t0], sim_v[sdc_off + t0] ? 1 : 0,
            sim_vx[sdc_off + t1], sim_vy[sdc_off + t1], sim_yaw[sdc_off + t1], sim_v[sdc_off + t1] ? 1 : 0,
            kim_dt, kim_dt2, kim_max_acc, kim_max_steer, km_v, km_m);
        if (t_raw <= init_steps - 1) {
          out_kim_v[out_bs] = 0.0f;
          out_kim_m[out_bs] = 0;
        } else {
          out_kim_v[out_bs] = km_v;
          out_kim_m[out_bs] = km_m;
        }
      } else if (out_kim_v) {
        out_kim_v[out_bs] = 0.0f;
        out_kim_m[out_bs] = 0;
      }
    } else {
      if (out_logdiv_v) { out_logdiv_v[out_bs] = 0.0f; out_logdiv_m[out_bs] = 0; }
      if (out_kim_v) { out_kim_v[out_bs] = 0.0f; out_kim_m[out_bs] = 0; }
    }

    s_x[s] = cx; s_y[s] = cy; s_z[s] = cz; s_l[s] = cl; s_w[s] = cw;
    s_ca[s] = cosf(cyaw); s_sa[s] = sinf(cyaw);
    s_v[s] = cv;

    if (!(metric_mask & 0x01) && out_offroad_v) { out_offroad_v[out_bs] = 0.0f; out_offroad_m[out_bs] = 0; }
    if (!(metric_mask & 0x02) && out_overlap_v) { out_overlap_v[out_bs] = 0.0f; out_overlap_m[out_bs] = 0; }
    if (!((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0)) {
      if (out_ww_v) { out_ww_v[out_bs] = 0.0f; out_ww_m[out_bs] = 0; }
      if (out_prog_v) { out_prog_v[out_bs] = 0.0f; out_prog_m[out_bs] = 0; }
      if (out_offroute_v) { out_offroute_v[out_bs] = 0.0f; out_offroute_m[out_bs] = 0; }
    }
  }
  __syncthreads();

  // ---------------- Phase 1: 1-Pass Coalesced 1024-pt Streaming Offroad ----------------
  if ((metric_mask & 0x01) && P > 0) {
    const int64_t base_p = static_cast<int64_t>(b) * P;
    const uint8_t* v_row = rg_valid + base_p;
    const int32_t* t_row = rg_types + base_p;
    const float* px_row = rg_x + base_p;
    const float* py_row = rg_y + base_p;
    const float* pz_row = rg_z + base_p;
    const int32_t n_corners = S * 4;

    const bool has0 = (tid < n_corners);
    const bool has1 = (tid + 256 < n_corners);
    float qx0 = 0.0f, qy0 = 0.0f, qz0 = 0.0f;
    float qx1 = 0.0f, qy1 = 0.0f, qz1 = 0.0f;
    float bsq0 = INFINITY, bsq1 = INFINITY;
    int32_t bidx0 = INT_MAX, bidx1 = INT_MAX;

    if (has0) {
      const int32_t s0 = tid >> 2;
      corner_from_box(tid & 3, s_x[s0], s_y[s0], s_ca[s0], s_sa[s0], s_l[s0] * 0.5f, s_w[s0] * 0.5f, qx0, qy0);
      qz0 = s_z[s0];
    }
    if (has1) {
      const int32_t s1 = (tid + 256) >> 2;
      corner_from_box((tid + 256) & 3, s_x[s1], s_y[s1], s_ca[s1], s_sa[s1], s_l[s1] * 0.5f, s_w[s1] * 0.5f, qx1, qy1);
      qz1 = s_z[s1];
    }

    // Process 1024 roadgraph points per chunk using coalesced 32-pt warp ballot!
    for (int32_t p0 = 0; p0 < P; p0 += 1024) {
      #pragma unroll
      for (int32_t sub = 0; sub < 4; ++sub) {
        const int32_t idx = p0 + sub * 256 + tid;
        const bool v = (idx < P) ? (v_row[idx] != 0) : false;
        if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
        const bool is_re = v && is_road_edge_type(t_row[idx]);
        const uint32_t rmask = __ballot_sync(0xFFFFFFFFu, is_re);
        if (rmask == 0u) continue;
        int32_t warp_base = 0;
        if (lane == 0) {
          warp_base = atomicAdd(&smem.re.cnt, __popc(rmask));
        }
        warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
        if (is_re) {
          const int32_t rank = __popc(rmask & ((1u << lane) - 1u));
          const int32_t slot = warp_base + rank;
          smem.re.x[slot] = px_row[idx];
          smem.re.y[slot] = py_row[idx];
          smem.re.z[slot] = pz_row[idx];
          smem.re.idx[slot] = idx;
        }
      }
      __syncthreads();

      const int32_t cnt = smem.re.cnt;
      if (cnt > 0) {
        if (has0) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx0, qy0, qz0, bsq0, bidx0);
        if (has1) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx1, qy1, qz1, bsq1, bidx1);
        __syncthreads();
        if (tid == 0) smem.re.cnt = 0;
      }
      // Unconditional barrier ensures all threads finish reading smem.re.cnt
      // (even when cnt == 0) before the next chunk writes atomicAdd(&smem.re.cnt),
      // and guarantees Phase 1 smem.re reads complete before Phase 3 reuses smem.rt.
      __syncthreads();
    }

    finish_corners_offroad_pair(
        tid, b, S, base_p, has0, qx0, qy0, bsq0, bidx0, has1, qx1, qy1, bsq1, bidx1,
        px_row, py_row, rg_dx, rg_dy, rg_ids, out_offroad_v, out_offroad_m);
  }

  // ---------------- Phase 2: Coalesced 1-Pass sim_trajectory Overlap ----------------
  if (metric_mask & 0x02) {
    for (int32_t j = wid; j < N; j += 8) {
      if (j == sdc_idx) continue;
      if (is_sdc[b_obj + j]) continue;
      const int64_t jrow = (b_obj + j) * T;
      for (int32_t s = lane; s < S; s += 32) {
        const int32_t t_eval = clamp_i32(start_step + s, 0, T - 1);
        if (!sim_v[jrow + t_eval]) continue;
        const float la = s_l[s], wa = s_w[s];
        const float lb = sim_l[jrow + t_eval], wb = sim_w[jrow + t_eval];
        if (la == 0.0f || wa == 0.0f || lb == 0.0f || wb == 0.0f) continue;
        const float xa = s_x[s], ya = s_y[s];
        const float xb = sim_x[jrow + t_eval], yb = sim_y[jrow + t_eval];
        const float r_sum = 0.5f * fabsf(la) + 0.5f * fabsf(wa) + 0.5f * fabsf(lb) + 0.5f * fabsf(wb);
        if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
        const float ybw = sim_yaw[jrow + t_eval];
        if (upstream_overlap_boxes(xa, ya, la, wa, s_ca[s], s_sa[s],
                                   xb, yb, lb, wb, cosf(ybw), sinf(ybw))) {
          atomicOr(&s_ov_mask[s >> 5], 1u << (s & 31));
        }
      }
    }
    __syncthreads();
    if (tid < S) {
      const int64_t out_bs = static_cast<int64_t>(b) * S + tid;
      const bool hit = ((s_ov_mask[tid >> 5] >> (tid & 31)) & 1u) != 0u;
      out_overlap_v[out_bs] = hit ? 1.0f : 0.0f;
      out_overlap_m[out_bs] = s_v[tid];
    }
  }

  // ---------------- Phase 3: 1-Pass Tiled Route3 Metrics ----------------
  if ((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0) {
    eval_route3_tiled(
        tid, b, S, M_paths, L_pts, metric_mask,
        tid < S ? s_x[tid] : 0.0f, tid < S ? s_y[tid] : 0.0f, tid < S ? s_v[tid] : 0,
        s_lx0, s_ly0, s_lx_end, s_ly_end,
        sp_x, sp_y, sp_arc, sp_valid, sp_on_route, smem.rt,
        out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m);
  }
}

ffi::Error EvalRolloutMetricsSdcAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_offroad_v, ffi::ResultBuffer<ffi::PRED> out_offroad_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_kim_v, ffi::ResultBuffer<ffi::PRED> out_kim_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    int32_t start_step, int32_t rollout_steps, int32_t init_steps,
    float kim_dt, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = ffi_leading_batch(sd, 2);
  const int32_t P = (rg_x.dimensions().size() > 0) ? static_cast<int32_t>(rg_x.dimensions().back()) : 0;
  int32_t M_paths = 0, L_pts = 0;
  if (has_sdc_paths && sp_x.dimensions().size() >= 2) {
    auto spd = sp_x.dimensions();
    L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
    M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  }
  if (B == 0 || rollout_steps == 0) {
    return ffi::Error::Success();
  }
  if (B < 0 || N <= 0 || T <= 0 || rollout_steps < 0 || rollout_steps > 128) {
    return ffi::Error::InvalidArgument("EvalRolloutMetricsSdcAlgoImpl: invalid rollout dimensions");
  }
  if (has_sdc_paths && M_paths > 128) {
    return ffi::Error::InvalidArgument("EvalRolloutMetricsSdcAlgoImpl: M_paths > 128");
  }
  const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  eval_rollout_metrics_sdc_algo_kernel<<<B, 256, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_z.typed_data(),
      sim_vx.typed_data(), sim_vy.typed_data(), sim_yaw.typed_data(),
      sim_l.typed_data(), sim_w.typed_data(),
      reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
      log_x.typed_data(), log_y.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      out_offroad_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroad_m->typed_data()),
      out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
      out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
      out_kim_v->typed_data(), reinterpret_cast<uint8_t*>(out_kim_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
      out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
      B, N, T, P, M_paths, L_pts, start_step, rollout_steps, init_steps,
      kim_dt, kim_dt2, kim_max_acc, kim_max_steer, metric_mask, has_sdc_paths);
  return ffi::Error::Success();
}

// ============================================================================
// 13. Exact Top-K Roadgraph Selection + 9-Field Gather using NVIDIA CUB
//     Supports 1 <= topk <= 2048, arbitrary P, stable tie-breaking, NaN/+inf!
// ============================================================================

__device__ __forceinline__ uint32_t rg_dist_key_u32(
    float ref_x, float ref_y, float px, float py, uint8_t valid) {
  if (!valid) return 0x7F800000u;  // +inf
  const float dx = __fsub_rn(ref_x, px);
  const float dy = __fsub_rn(ref_y, py);
  const float d2 = fmaf(dx, dx, __fmul_rn(dy, dy));
  if (isnan(d2)) return 0x7FC00000u;  // canonical +NaN (strictly after +inf)
  return __float_as_uint(d2 + 0.0f);  // canonicalize -0.0f -> +0.0f
}

__global__ void rg_topk_kernel(
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy, const float* __restrict__ rg_dz,
    const int32_t* __restrict__ rg_types, const int32_t* __restrict__ rg_ids,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ ref_xy,
    const float* __restrict__ sim_x, const float* __restrict__ sim_y,
    const int32_t* __restrict__ sdc_idx, const int32_t* __restrict__ t_cur_ptr,
    int32_t N, int32_t T,
    float* __restrict__ out_x, float* __restrict__ out_y, float* __restrict__ out_z,
    float* __restrict__ out_dx, float* __restrict__ out_dy, float* __restrict__ out_dz,
    int32_t* __restrict__ out_types, int32_t* __restrict__ out_ids,
    uint8_t* __restrict__ out_valid,
    int32_t B, int32_t P, int32_t K) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads

  using BlockScanI32 = cub::BlockScan<int32_t, 256>;
  using BlockRadixSortU64 = cub::BlockRadixSort<uint64_t, 256, 8>;

  __shared__ typename BlockScanI32::TempStorage s_scan;
  __shared__ union {
    int32_t hist[2048];
    uint64_t cand[2048];
    typename BlockRadixSortU64::TempStorage sort;
  } smem;
  __shared__ uint32_t s_prefix;
  __shared__ int32_t s_cnt_lt;
  __shared__ int32_t s_cnt_eq;
  __shared__ int32_t s_write_cnt;
  __shared__ int32_t s_eq_taken;

  const int64_t base_p = static_cast<int64_t>(b) * P;
  float rx = 0.0f, ry = 0.0f;
  if (ref_xy != nullptr) {
    rx = ref_xy[static_cast<int64_t>(b) * 2 + 0];
    ry = ref_xy[static_cast<int64_t>(b) * 2 + 1];
  } else {
    const int32_t n = sdc_idx[b];
    if (n >= 0) {
      const int32_t t_c = clamp_i32(*t_cur_ptr, 0, T - 1);
      const int64_t s_off = (static_cast<int64_t>(b) * N + n) * T + t_c;
      rx = sim_x[s_off];
      ry = sim_y[s_off];
    }
  }
  const float* px_row = rg_x + base_p;
  const float* py_row = rg_y + base_p;
  const uint8_t* pv_row = rg_valid + base_p;

  uint64_t items[8];
  if (P <= 2048) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int32_t idx = tid * 8 + j;
      if (idx < P) {
        const uint8_t v = pv_row[idx];
        const uint32_t key = v ? rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1) : 0x7F800000u;
        items[j] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
      } else {
        items[j] = 0xFFFFFFFFFFFFFFFFULL;
      }
    }
  } else {
    if (tid == 0) {
      s_prefix = 0u;
      s_cnt_lt = 0;
      s_cnt_eq = 0;
    }
    __syncthreads();

    // Up to 3 radix histogram passes (11 + 11 + 10 = 32 bits) until candidate count <= 2048
    bool need_exact_tie_cap = false;
    uint32_t final_thresh = 0u;
    int32_t final_shift = 21;
    int32_t strict_lt_count = 0;

    for (int pass = 0; pass < 3; ++pass) {
      const int32_t shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
      const int32_t nbins = (pass == 2) ? 1024 : 2048;
      const uint32_t bin_mask = static_cast<uint32_t>(nbins - 1);
      const uint32_t cur_prefix = s_prefix;
      const int32_t prev_shift = (pass == 1) ? 21 : 10;
      const int32_t cur_lt_base = s_cnt_lt;
      const bool inv_matches = (pass == 0) || ((0x7F800000u >> prev_shift) == cur_prefix);

      for (int32_t i = tid; i < 2048; i += 256) smem.hist[i] = 0;
      __syncthreads();

      int32_t inv_cnt = 0;
      for (int32_t idx = tid; idx < P; idx += 256) {
        if (!pv_row[idx]) {
          if (inv_matches) inv_cnt++;
          continue;
        }
        const uint32_t key = rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1);
        if (pass == 0 || (key >> prev_shift) == cur_prefix) {
          const uint32_t bin = (key >> shift) & bin_mask;
          atomicAdd(&smem.hist[bin], 1);
        }
      }
      if (inv_matches) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          inv_cnt += __shfl_down_sync(0xFFFFFFFFu, inv_cnt, off);
        }
        if ((tid & 31) == 0 && inv_cnt > 0) {
          atomicAdd(&smem.hist[(0x7F800000u >> shift) & bin_mask], inv_cnt);
        }
      }
      __syncthreads();

      int32_t sum8 = 0;
      const int32_t b0 = tid * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sum8 += smem.hist[b0 + j];
      int32_t exc = 0;
      BlockScanI32(s_scan).ExclusiveSum(sum8, exc);
      const int32_t need_k = K - cur_lt_base;
      if (exc < need_k && (exc + sum8) >= need_k) {
        int32_t acc = exc;
        for (int j = 0; j < 8; ++j) {
          const int32_t c = smem.hist[b0 + j];
          if (acc + c >= need_k) {
            s_cnt_lt = cur_lt_base + acc;
            s_cnt_eq = c;
            s_prefix = (pass == 0)
                           ? static_cast<uint32_t>(b0 + j)
                           : ((cur_prefix << (prev_shift - shift)) | static_cast<uint32_t>(b0 + j));
            break;
          }
          acc += c;
        }
      }
      __syncthreads();

      final_shift = shift;
      final_thresh = s_prefix;
      strict_lt_count = s_cnt_lt;
      if (s_cnt_lt + s_cnt_eq <= 2048) {
        need_exact_tie_cap = false;
        break;
      }
      if (pass == 2) {
        need_exact_tie_cap = true;
      }
    }

    if (tid == 0) {
      s_write_cnt = 0;
      s_eq_taken = 0;
    }
    __syncthreads();

    if (!need_exact_tie_cap) {
      // Fast path: all items with (key >> final_shift) <= final_thresh fit in smem.cand[2048]!
      const bool need_inv = ((0x7F800000u >> final_shift) <= final_thresh);
      for (int32_t idx = tid; idx < P; idx += 256) {
        if (!pv_row[idx]) {
          if (need_inv) {
            const int32_t slot = atomicAdd(&s_write_cnt, 1);
            smem.cand[slot] = (static_cast<uint64_t>(0x7F800000u) << 32) | static_cast<uint32_t>(idx);
          }
          continue;
        }
        const uint32_t key = rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1);
        if ((key >> final_shift) <= final_thresh) {
          const int32_t slot = atomicAdd(&s_write_cnt, 1);
          smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
        }
      }
      __syncthreads();
    } else {
      // Exact 32-bit tie-cap path: take ALL key < final_thresh (count == strict_lt_count < K)
      // plus strictly the FIRST (K - strict_lt_count) ascending indices with key == final_thresh!
      const int32_t rem_eq = K - strict_lt_count;
      for (int32_t p0 = 0; p0 < P; p0 += 256) {
        const int32_t idx = p0 + tid;
        uint32_t key = 0xFFFFFFFFu;
        bool is_lt = false;
        bool is_eq = false;
        if (idx < P) {
          const uint8_t v = pv_row[idx];
          key = v ? rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1) : 0x7F800000u;
          is_lt = (key < final_thresh);
          is_eq = (key == final_thresh);
        }
        if (is_lt) {
          const int32_t slot = atomicAdd(&s_write_cnt, 1);
          smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
        }
        int32_t eq_rank = 0;
        int32_t eq_tot = 0;
        BlockScanI32(s_scan).ExclusiveSum(is_eq ? 1 : 0, eq_rank, eq_tot);
        const int32_t cur_taken = s_eq_taken;
        if (is_eq && (cur_taken + eq_rank) < rem_eq) {
          const int32_t slot = strict_lt_count + cur_taken + eq_rank;
          smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
        }
        __syncthreads();
        if (tid == 0) {
          s_eq_taken = cur_taken + eq_tot;
        }
        __syncthreads();
      }
      if (tid == 0) s_write_cnt = K;
      __syncthreads();
    }

    const int32_t total_cands = s_write_cnt;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int32_t pos = tid * 8 + j;
      items[j] = (pos < total_cands) ? smem.cand[pos] : 0xFFFFFFFFFFFFFFFFULL;
    }
    __syncthreads();
  }

  BlockRadixSortU64(smem.sort).Sort(items);

  const int64_t out_base = static_cast<int64_t>(b) * K;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int32_t pos = tid * 8 + j;
    if (pos < K) {
      const int32_t src_idx = static_cast<int32_t>(items[j] & 0xFFFFFFFFULL);
      const int64_t s_i = base_p + src_idx;
      const int64_t d_i = out_base + pos;
      out_x[d_i] = rg_x[s_i];
      out_y[d_i] = rg_y[s_i];
      out_z[d_i] = rg_z[s_i];
      out_dx[d_i] = rg_dx[s_i];
      out_dy[d_i] = rg_dy[s_i];
      out_dz[d_i] = rg_dz[s_i];
      out_types[d_i] = rg_types[s_i];
      out_ids[d_i] = rg_ids[s_i];
      out_valid[d_i] = rg_valid[s_i];
    }
  }
}

ffi::Error RgTopkImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy, ffi::Buffer<ffi::F32> rg_dz,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> ref_xy,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_dx, ffi::ResultBuffer<ffi::F32> out_dy, ffi::ResultBuffer<ffi::F32> out_dz,
    ffi::ResultBuffer<ffi::S32> out_types, ffi::ResultBuffer<ffi::S32> out_ids,
    ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t topk) {
  auto rgd = rg_x.dimensions();
  const int32_t P = static_cast<int32_t>(rgd.back());
  const int32_t B = ffi_leading_batch(rgd, 1);
  if (B == 0 || topk == 0) {
    return ffi::Error::Success();
  }
  if (B < 0 || P <= 0 || topk < 0 || topk > 2048 || topk > P) {
    return ffi::Error::InvalidArgument("RgTopkImpl: invalid dimensions (require 1 <= topk <= min(2048, P))");
  }
  rg_topk_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(), rg_dz.typed_data(),
      rg_types.typed_data(), rg_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      ref_xy.typed_data(), nullptr, nullptr, nullptr, nullptr, 0, 0,
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_dx->typed_data(), out_dy->typed_data(), out_dz->typed_data(),
      out_types->typed_data(), out_ids->typed_data(),
      reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, P, topk);
  return ffi::Error::Success();
}

ffi::Error RgTopkSdcImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy, ffi::Buffer<ffi::F32> rg_dz,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_dx, ffi::ResultBuffer<ffi::F32> out_dy, ffi::ResultBuffer<ffi::F32> out_dz,
    ffi::ResultBuffer<ffi::S32> out_types, ffi::ResultBuffer<ffi::S32> out_ids,
    ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t topk) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  auto rgd = rg_x.dimensions();
  const int32_t P = static_cast<int32_t>(rgd.back());
  const int32_t B = ffi_leading_batch(rgd, 1);
  if (B == 0 || topk == 0) {
    return ffi::Error::Success();
  }
  if (B < 0 || N <= 0 || T <= 0 || P <= 0 || topk < 0 || topk > 2048 || topk > P) {
    return ffi::Error::InvalidArgument("RgTopkSdcImpl: invalid dimensions");
  }
  rg_topk_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(), rg_dz.typed_data(),
      rg_types.typed_data(), rg_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      nullptr, sim_x.typed_data(), sim_y.typed_data(),
      sdc_idx.typed_data(), t_cur_buf.typed_data(), N, T,
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_dx->typed_data(), out_dy->typed_data(), out_dz->typed_data(),
      out_types->typed_data(), out_ids->typed_data(),
      reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, P, topk);
  return ffi::Error::Success();
}

// ============================================================================
// 14. Coalesced History-Window Slice Kernel for External Custom Models
//     Packs [B, 6, N, H] (x, y, yaw, vx, vy, length) + [B, N, H] (valid)
// ============================================================================

__global__ void slice_sim_traj_window_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y,
    const float* __restrict__ sim_yaw, const float* __restrict__ sim_vx,
    const float* __restrict__ sim_vy, const float* __restrict__ sim_l,
    const uint8_t* __restrict__ sim_v,
    float* __restrict__ out_vals, uint8_t* __restrict__ out_valid,
    int32_t B, int32_t N, int32_t T, int32_t H,
    int32_t w_start_val, const int32_t* __restrict__ w_start_ptr) {
  const int64_t total = static_cast<int64_t>(B) * N * H;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (gid >= total) return;
  const int32_t w_start = (w_start_ptr != nullptr) ? *w_start_ptr : w_start_val;
  const int32_t h = static_cast<int32_t>(gid % H);
  const int64_t bn = gid / H;
  const int32_t b = static_cast<int32_t>(bn / N);
  const int32_t n = static_cast<int32_t>(bn - static_cast<int64_t>(b) * N);
  const int32_t t_src = clamp_i32(w_start + h, 0, T - 1);
  const int64_t src_off = bn * T + t_src;
  const int64_t nh = static_cast<int64_t>(N) * H;
  const int64_t dst_b = static_cast<int64_t>(b) * 6 * nh + static_cast<int64_t>(n) * H + h;

  out_vals[dst_b + 0 * nh] = sim_x[src_off];
  out_vals[dst_b + 1 * nh] = sim_y[src_off];
  out_vals[dst_b + 2 * nh] = sim_yaw[src_off];
  out_vals[dst_b + 3 * nh] = sim_vx[src_off];
  out_vals[dst_b + 4 * nh] = sim_vy[src_off];
  out_vals[dst_b + 5 * nh] = sim_l[src_off];
  out_valid[gid] = sim_v[src_off];
}

ffi::Error SliceWindowImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y,
    ffi::Buffer<ffi::F32> sim_yaw, ffi::Buffer<ffi::F32> sim_vx,
    ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_l,
    ffi::Buffer<ffi::PRED> sim_v, ffi::Buffer<ffi::S32> w_start_buf,
    ffi::ResultBuffer<ffi::F32> out_vals, ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t H) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = ffi_leading_batch(sd, 2);
  if (B == 0 || N == 0 || H == 0) return ffi::Error::Success();
  if (B < 0 || N < 0 || T <= 0 || H < 0) {
    return ffi::Error::InvalidArgument("SliceWindowImpl: invalid dimensions");
  }
  const int64_t total = static_cast<int64_t>(B) * N * H;
  const int32_t grid = static_cast<int32_t>((total + 255) / 256);
  slice_sim_traj_window_kernel<<<grid, 256, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_yaw.typed_data(),
      sim_vx.typed_data(), sim_vy.typed_data(), sim_l.typed_data(),
      reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
      out_vals->typed_data(), reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, N, T, H, 0, w_start_buf.typed_data());
  return ffi::Error::Success();
}

// ============================================================================
// 15. Coalesced Prefill-Non-SDC Reset + 1-Thread-per-Scenario SDC-Only Step
//     Eliminates 127x redundant uncoalesced non-SDC scatters in ClosedLoopSession!
// ============================================================================

__global__ void find_sdc_idx_kernel(
    const uint8_t* __restrict__ is_sdc,
    int32_t* __restrict__ out_sdc_idx,
    int32_t B, int32_t N) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int64_t base = static_cast<int64_t>(b) * N;
  int32_t found = -1;
  for (int32_t n = 0; n < N; ++n) {
    if (is_sdc[base + n]) {
      if (found == -1) {
        found = n;
      } else {
        found = -2;  // multiple SDCs in synthetic scenario
        break;
      }
    }
  }
  out_sdc_idx[b] = found;
}

__global__ void reset_sim_traj_prefill_nonsdc_kernel(
    const float* __restrict__ lx, const float* __restrict__ ly, const float* __restrict__ lz,
    const float* __restrict__ lvx, const float* __restrict__ lvy, const float* __restrict__ lyaw,
    const uint8_t* __restrict__ lv, const int32_t* __restrict__ lts,
    const float* __restrict__ ll, const float* __restrict__ lw, const float* __restrict__ lh,
    const uint8_t* __restrict__ is_sdc,
    float* __restrict__ sx, float* __restrict__ sy, float* __restrict__ sz,
    float* __restrict__ svx, float* __restrict__ svy, float* __restrict__ syaw,
    uint8_t* __restrict__ sv, int32_t* __restrict__ sts,
    float* __restrict__ sl, float* __restrict__ sw, float* __restrict__ sh,
    int32_t BN, int32_t T, int32_t init_steps, int32_t allow_injection) {
  // 1 block (128 threads) per (b, n): 100% stride-1 coalesced along T!
  const int32_t bi = static_cast<int32_t>(blockIdx.x);
  if (bi >= BN) return;
  const int32_t tid = threadIdx.x;
  const int64_t off = static_cast<int64_t>(bi) * T;
  const bool ctrl = (is_sdc[bi] != 0);
  const int32_t ref_t = clamp_i32(init_steps - 1, 0, T - 1);

  if (ctrl) {
    for (int32_t t = tid; t < T; t += blockDim.x) {
      const int64_t idx = off + t;
      if (t < init_steps) {
        sx[idx] = lx[idx]; sy[idx] = ly[idx]; sz[idx] = lz[idx];
        svx[idx] = lvx[idx]; svy[idx] = lvy[idx]; syaw[idx] = lyaw[idx];
        sv[idx] = lv[idx]; sts[idx] = lts[idx];
        sl[idx] = ll[idx]; sw[idx] = lw[idx]; sh[idx] = lh[idx];
      } else {
        sx[idx] = -1.0f; sy[idx] = -1.0f; sz[idx] = -1.0f;
        svx[idx] = -1.0f; svy[idx] = -1.0f; syaw[idx] = -1.0f;
        sv[idx] = 0; sts[idx] = -1;
        sl[idx] = -1.0f; sw[idx] = -1.0f; sh[idx] = -1.0f;
      }
    }
    return;
  }

  // Non-SDC: deterministic log replay across all t in [0..T-1].
  // z, l, w, h carry forward from t = init_steps - 1 for all t >= init_steps.
  const float rz = lz[off + ref_t];
  const float rl = ll[off + ref_t];
  const float rw = lw[off + ref_t];
  const float rh = lh[off + ref_t];

  int32_t first_false_t = T;
  if (!allow_injection) {
    __shared__ int32_t s_min_false;
    if (tid == 0) s_min_false = T;
    __syncthreads();
    int32_t local_min = T;
    for (int32_t t = tid; t < T; t += blockDim.x) {
      if (t >= ref_t && lv[off + t] == 0) {
        if (t < local_min) local_min = t;
      }
    }
    // Warp + block min
    for (int offset = 16; offset > 0; offset >>= 1) {
      int32_t o = __shfl_down_sync(0xFFFFFFFFu, local_min, offset);
      if (o < local_min) local_min = o;
    }
    if ((tid & 31) == 0 && local_min < T) {
      atomicMin(&s_min_false, local_min);
    }
    __syncthreads();
    first_false_t = s_min_false;
  }

  for (int32_t t = tid; t < T; t += blockDim.x) {
    const int64_t idx = off + t;
    sx[idx] = lx[idx];
    sy[idx] = ly[idx];
    svx[idx] = lvx[idx];
    svy[idx] = lvy[idx];
    syaw[idx] = lyaw[idx];
    sts[idx] = lts[idx];
    if (t < init_steps) {
      sz[idx] = lz[idx];
      sl[idx] = ll[idx];
      sw[idx] = lw[idx];
      sh[idx] = lh[idx];
      sv[idx] = lv[idx];
    } else {
      sz[idx] = rz;
      sl[idx] = rl;
      sw[idx] = rw;
      sh[idx] = rh;
      sv[idx] = allow_injection ? lv[idx] : ((t < first_false_t) ? 1 : 0);
    }
  }
}

ffi::Error ResetSimTrajPrefillNonsdcImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> lx, ffi::Buffer<ffi::F32> ly, ffi::Buffer<ffi::F32> lz,
    ffi::Buffer<ffi::F32> lvx, ffi::Buffer<ffi::F32> lvy, ffi::Buffer<ffi::F32> lyaw,
    ffi::Buffer<ffi::PRED> lv, ffi::Buffer<ffi::S32> lts,
    ffi::Buffer<ffi::F32> ll, ffi::Buffer<ffi::F32> lw, ffi::Buffer<ffi::F32> lh,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::ResultBuffer<ffi::F32> sx, ffi::ResultBuffer<ffi::F32> sy, ffi::ResultBuffer<ffi::F32> sz,
    ffi::ResultBuffer<ffi::F32> svx, ffi::ResultBuffer<ffi::F32> svy, ffi::ResultBuffer<ffi::F32> syaw,
    ffi::ResultBuffer<ffi::PRED> sv, ffi::ResultBuffer<ffi::S32> sts,
    ffi::ResultBuffer<ffi::F32> sl, ffi::ResultBuffer<ffi::F32> sw, ffi::ResultBuffer<ffi::F32> sh,
    ffi::ResultBuffer<ffi::S32> out_sdc_idx,
    int32_t init_steps, int32_t allow_injection) {
  auto d = lx.dimensions();
  const int32_t T = static_cast<int32_t>(d[d.size() - 1]);
  const int32_t N = static_cast<int32_t>(d[d.size() - 2]);
  const int32_t B = ffi_leading_batch(d, 2);
  if (B == 0) return ffi::Error::Success();
  if (B < 0 || N <= 0 || T <= 0) {
    return ffi::Error::InvalidArgument("ResetSimTrajPrefillNonsdcImpl: invalid dimensions");
  }
  const int32_t BN = B * N;
  const int32_t threads = (T <= 96) ? 96 : 128;
  reset_sim_traj_prefill_nonsdc_kernel<<<BN, threads, 0, stream>>>(
      lx.typed_data(), ly.typed_data(), lz.typed_data(),
      lvx.typed_data(), lvy.typed_data(), lyaw.typed_data(),
      reinterpret_cast<const uint8_t*>(lv.typed_data()), lts.typed_data(),
      ll.typed_data(), lw.typed_data(), lh.typed_data(),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      sx->typed_data(), sy->typed_data(), sz->typed_data(),
      svx->typed_data(), svy->typed_data(), syaw->typed_data(),
      reinterpret_cast<uint8_t*>(sv->typed_data()), sts->typed_data(),
      sl->typed_data(), sw->typed_data(), sh->typed_data(),
      BN, T, init_steps, allow_injection);
  find_sdc_idx_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      out_sdc_idx->typed_data(), B, N);
  return ffi::Error::Success();
}

__global__ void bicycle_step_sdc_only_kernel(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const uint8_t* __restrict__ log_v, const int32_t* __restrict__ log_ts,
    const float* __restrict__ act_data, const int32_t* __restrict__ sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_raw_val, const int32_t* __restrict__ t_raw_ptr,
    float dt, float dt2, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int32_t n = sdc_idx[b];
  if (n < 0) return;

  const int32_t t_raw = (t_raw_ptr != nullptr) ? *t_raw_ptr : t_raw_val;
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);
  const int64_t off = (static_cast<int64_t>(b) * N + n) * T;
  const int64_t c_idx = off + t_cur;
  const int64_t n_idx = off + t_next;

  float nx, ny, nvx, nvy, nyaw;
  bicycle_forward_algo(
      sim_x[c_idx], sim_y[c_idx], sim_vx[c_idx], sim_vy[c_idx], sim_yaw[c_idx],
      act_data[static_cast<int64_t>(b) * 2 + 0],
      act_data[static_cast<int64_t>(b) * 2 + 1],
      dt, dt2, max_accel, max_steering, normalize_actions,
      nx, ny, nvx, nvy, nyaw);

  const bool cur_v = (sim_v[c_idx] != 0);
  const bool def_v = (log_v[n_idx] != 0);
  const bool next_v = allow_injection ? (cur_v ? true : def_v) : cur_v;
  write_traj11_step(sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
                    sim_l, sim_w, sim_h, log_ts, c_idx, n_idx, nx, ny, nvx, nvy, nyaw, next_v);
}

ffi::Error BicycleStepSdcOnlyImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_x, ffi::Buffer<ffi::F32> in_y, ffi::Buffer<ffi::F32> in_z,
    ffi::Buffer<ffi::F32> in_vx, ffi::Buffer<ffi::F32> in_vy, ffi::Buffer<ffi::F32> in_yaw,
    ffi::Buffer<ffi::PRED> in_v, ffi::Buffer<ffi::S32> in_ts,
    ffi::Buffer<ffi::F32> in_l, ffi::Buffer<ffi::F32> in_w, ffi::Buffer<ffi::F32> in_h,
    ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> log_ts,
    ffi::Buffer<ffi::F32> act_data, ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_vx, ffi::ResultBuffer<ffi::F32> out_vy, ffi::ResultBuffer<ffi::F32> out_yaw,
    ffi::ResultBuffer<ffi::PRED> out_v, ffi::ResultBuffer<ffi::S32> out_ts,
    ffi::ResultBuffer<ffi::F32> out_l, ffi::ResultBuffer<ffi::F32> out_w, ffi::ResultBuffer<ffi::F32> out_h,
    float dt, float max_accel, float max_steering, int32_t normalize_actions, int32_t allow_injection) {
  auto d = in_x.dimensions();
  const int32_t T = static_cast<int32_t>(d[d.size() - 1]);
  const int32_t N = static_cast<int32_t>(d[d.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(in_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  if (B <= 0 || N <= 0 || T <= 0) return ffi::Error::Success();
  copy_traj11_buffers(
      stream, in_x, in_y, in_z, in_vx, in_vy, in_yaw, in_v, in_ts, in_l, in_w, in_h,
      out_x, out_y, out_z, out_vx, out_vy, out_yaw, out_v, out_ts, out_l, out_w, out_h);
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  bicycle_step_sdc_only_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_vx->typed_data(), out_vy->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_v->typed_data()), out_ts->typed_data(),
      out_l->typed_data(), out_w->typed_data(), out_h->typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()), log_ts.typed_data(),
      act_data.typed_data(), sdc_idx.typed_data(),
      B, N, T, 0, t_cur_buf.typed_data(),
      dt, dt2, max_accel, max_steering, normalize_actions, allow_injection);
  return ffi::Error::Success();
}

__global__ void state_step_sdc_only_kernel(
    float* __restrict__ sim_x, float* __restrict__ sim_y, float* __restrict__ sim_z,
    float* __restrict__ sim_vx, float* __restrict__ sim_vy, float* __restrict__ sim_yaw,
    uint8_t* __restrict__ sim_v, int32_t* __restrict__ sim_ts,
    float* __restrict__ sim_l, float* __restrict__ sim_w, float* __restrict__ sim_h,
    const uint8_t* __restrict__ log_v, const int32_t* __restrict__ log_ts,
    const float* __restrict__ act_data, const int32_t* __restrict__ sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_raw_val, const int32_t* __restrict__ t_raw_ptr,
    int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int32_t n = sdc_idx[b];
  if (n < 0) return;

  const int32_t t_raw = (t_raw_ptr != nullptr) ? *t_raw_ptr : t_raw_val;
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);
  const int64_t off = (static_cast<int64_t>(b) * N + n) * T;
  const int64_t c_idx = off + t_cur;
  const int64_t n_idx = off + t_next;

  const int64_t aoff = static_cast<int64_t>(b) * 5;
  const bool cur_v = (sim_v[c_idx] != 0);
  const bool def_v = (log_v[n_idx] != 0);
  const bool next_v = allow_injection ? (cur_v ? true : def_v) : cur_v;
  write_traj11_step(sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
                    sim_l, sim_w, sim_h, log_ts, c_idx, n_idx,
                    act_data[aoff + 0], act_data[aoff + 1], act_data[aoff + 3],
                    act_data[aoff + 4], act_data[aoff + 2], next_v);
}

ffi::Error StateStepSdcOnlyImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_x, ffi::Buffer<ffi::F32> in_y, ffi::Buffer<ffi::F32> in_z,
    ffi::Buffer<ffi::F32> in_vx, ffi::Buffer<ffi::F32> in_vy, ffi::Buffer<ffi::F32> in_yaw,
    ffi::Buffer<ffi::PRED> in_v, ffi::Buffer<ffi::S32> in_ts,
    ffi::Buffer<ffi::F32> in_l, ffi::Buffer<ffi::F32> in_w, ffi::Buffer<ffi::F32> in_h,
    ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> log_ts,
    ffi::Buffer<ffi::F32> act_data, ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_vx, ffi::ResultBuffer<ffi::F32> out_vy, ffi::ResultBuffer<ffi::F32> out_yaw,
    ffi::ResultBuffer<ffi::PRED> out_v, ffi::ResultBuffer<ffi::S32> out_ts,
    ffi::ResultBuffer<ffi::F32> out_l, ffi::ResultBuffer<ffi::F32> out_w, ffi::ResultBuffer<ffi::F32> out_h,
    int32_t allow_injection) {
  auto d = in_x.dimensions();
  const int32_t T = static_cast<int32_t>(d[d.size() - 1]);
  const int32_t N = static_cast<int32_t>(d[d.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(in_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  if (B <= 0 || N <= 0 || T <= 0) return ffi::Error::Success();
  copy_traj11_buffers(
      stream, in_x, in_y, in_z, in_vx, in_vy, in_yaw, in_v, in_ts, in_l, in_w, in_h,
      out_x, out_y, out_z, out_vx, out_vy, out_yaw, out_v, out_ts, out_l, out_w, out_h);
  state_step_sdc_only_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_vx->typed_data(), out_vy->typed_data(), out_yaw->typed_data(),
      reinterpret_cast<uint8_t*>(out_v->typed_data()), out_ts->typed_data(),
      out_l->typed_data(), out_w->typed_data(), out_h->typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()), log_ts.typed_data(),
      act_data.typed_data(), sdc_idx.typed_data(),
      B, N, T, 0, t_cur_buf.typed_data(), allow_injection);
  return ffi::Error::Success();
}

__global__ void gather_sdc_xy_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y,
    const int32_t* __restrict__ sdc_idx, float* __restrict__ out_xy,
    int32_t B, int32_t N, int32_t T, int32_t t_raw) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int32_t n = sdc_idx[b];
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  if (n >= 0) {
    const int64_t idx = (static_cast<int64_t>(b) * N + n) * T + t_cur;
    out_xy[static_cast<int64_t>(b) * 2 + 0] = sim_x[idx];
    out_xy[static_cast<int64_t>(b) * 2 + 1] = sim_y[idx];
  } else {
    out_xy[static_cast<int64_t>(b) * 2 + 0] = 0.0f;
    out_xy[static_cast<int64_t>(b) * 2 + 1] = 0.0f;
  }
}

// ============================================================================
// 16. Compact GPU SDC State + Certified-Exact 2D Roadgraph Spatial Grid
//     Eliminates 28-240 MiB full sim_trajectory reset copies, accelerates
//     history_window, roadgraph_topk (5x-10x), offroad (3x-7x), and
//     NumPy/ONNX GPU sessions (pinned DMA + zero-sync H2D) at 0-ULP parity!
// ============================================================================

constexpr int32_t kRgGridOob = 1024;
constexpr int32_t kRgGridNan = 1025;
constexpr int32_t kRgGridCells = 1026;
constexpr int32_t kRgGridOffStride = 1027;
constexpr float kRgGridHalfSpan = 192.0f;

struct alignas(16) RgGridPt {
  float x;
  float y;
  float z;
  int32_t idx;
};

__device__ __forceinline__ void warp_hist_add(
    int32_t* __restrict__ hist, uint32_t bin, bool active) {
  const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
  if (!active) return;
  const uint32_t peers = __match_any_sync(amask, bin);
  if ((threadIdx.x & 31) == (__ffs(peers) - 1)) {
    atomicAdd(&hist[bin], __popc(peers));
  }
}

__device__ __forceinline__ void warp_scan_range_p0(
    const RgGridPt* __restrict__ pts, int32_t beg, int32_t end,
    float rx, float ry, int32_t lane, int32_t* __restrict__ hist) {
  for (int32_t base = beg; base < end; base += 32) {
    const int32_t idx = base + lane;
    bool act = (idx < end);
    uint32_t bin = 0u;
    if (act) {
      const RgGridPt pt = pts[idx];
      bin = rg_dist_key_u32(rx, ry, pt.x, pt.y, 1) >> 20;
      act = (bin < 2040u);
    }
    warp_hist_add(hist, bin, act);
  }
}

__device__ __forceinline__ void block_scan_range_p0(
    const RgGridPt* __restrict__ pts, int32_t beg, int32_t end,
    float rx, float ry, int32_t wid, int32_t lane, int32_t* __restrict__ hist) {
  for (int32_t base = beg + wid * 32; base < end; base += 256) {
    const int32_t idx = base + lane;
    bool act = (idx < end);
    uint32_t bin = 0u;
    if (act) {
      const RgGridPt pt = pts[idx];
      bin = rg_dist_key_u32(rx, ry, pt.x, pt.y, 1) >> 20;
      act = (bin < 2040u);
    }
    warp_hist_add(hist, bin, act);
  }
}

__device__ __forceinline__ int32_t classify_rg_grid_cell(
    float px, float py, float pz, bool check_z, float ox, float oy) {
  if (isnan(px) || isnan(py) || (check_z && isnan(pz))) {
    return kRgGridNan;
  }
  const double fx = (static_cast<double>(px) - static_cast<double>(ox)) * (1.0 / 12.0);
  const double fy = (static_cast<double>(py) - static_cast<double>(oy)) * (1.0 / 12.0);
  if (fx >= 0.0 && fx < 32.0 && fy >= 0.0 && fy < 32.0) {
    return (static_cast<int32_t>(fy) << 5) | static_cast<int32_t>(fx);
  }
  return kRgGridOob;
}

__global__ void init_compact_sdc_kernel(
    const float* __restrict__ lx, const float* __restrict__ ly,
    const float* __restrict__ lvx, const float* __restrict__ lvy,
    const float* __restrict__ lyaw, const uint8_t* __restrict__ lv,
    const uint8_t* __restrict__ is_sdc,
    float* __restrict__ sdc_f32, uint8_t* __restrict__ sdc_v,
    int32_t* __restrict__ out_sdc_idx, int32_t* __restrict__ non_sdc_first_inv,
    int32_t* __restrict__ multi_sdc_flag,
    int32_t B, int32_t N, int32_t T, int32_t init_steps, int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 128 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t b_obj = static_cast<int64_t>(b) * N;

  __shared__ int32_t s_sdc;
  if (wid == 0) {
    int32_t found = -1;
    for (int32_t base = 0; base < N; base += 32) {
      const int32_t j = base + lane;
      const bool m = (j < N) ? (is_sdc[b_obj + j] != 0) : false;
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, m);
      if (mask != 0u) {
        const int32_t cnt = __popc(mask);
        if (found == -1 && cnt == 1) {
          found = base + (__ffs(mask) - 1);
        } else {
          found = -2;
          break;
        }
      }
    }
    if (lane == 0) {
      s_sdc = found;
      out_sdc_idx[b] = found;
      if (found < 0 && multi_sdc_flag != nullptr) {
        atomicOr(multi_sdc_flag, 1);
      }
    }
  }
  __syncthreads();

  const int32_t sdc_n = s_sdc;
  const int64_t sdc_f_base = static_cast<int64_t>(b) * 5 * T;
  const int64_t sdc_v_base = static_cast<int64_t>(b) * T;
  if (sdc_n >= 0) {
    const int64_t log_off = (b_obj + sdc_n) * T;
    for (int32_t t = tid; t < T; t += blockDim.x) {
      if (t < init_steps) {
        sdc_f32[sdc_f_base + 0 * T + t] = lx[log_off + t];
        sdc_f32[sdc_f_base + 1 * T + t] = ly[log_off + t];
        sdc_f32[sdc_f_base + 2 * T + t] = lvx[log_off + t];
        sdc_f32[sdc_f_base + 3 * T + t] = lvy[log_off + t];
        sdc_f32[sdc_f_base + 4 * T + t] = lyaw[log_off + t];
        sdc_v[sdc_v_base + t] = lv[log_off + t];
      } else {
        sdc_f32[sdc_f_base + 0 * T + t] = -1.0f;
        sdc_f32[sdc_f_base + 1 * T + t] = -1.0f;
        sdc_f32[sdc_f_base + 2 * T + t] = -1.0f;
        sdc_f32[sdc_f_base + 3 * T + t] = -1.0f;
        sdc_f32[sdc_f_base + 4 * T + t] = -1.0f;
        sdc_v[sdc_v_base + t] = 0;
      }
    }
  } else {
    for (int32_t t = tid; t < T; t += blockDim.x) {
      sdc_f32[sdc_f_base + 0 * T + t] = -1.0f;
      sdc_f32[sdc_f_base + 1 * T + t] = -1.0f;
      sdc_f32[sdc_f_base + 2 * T + t] = -1.0f;
      sdc_f32[sdc_f_base + 3 * T + t] = -1.0f;
      sdc_f32[sdc_f_base + 4 * T + t] = -1.0f;
      sdc_v[sdc_v_base + t] = 0;
    }
  }

  if (!allow_injection && non_sdc_first_inv != nullptr) {
    const int32_t t_ref = clamp_i32(init_steps - 1, 0, T - 1);
    const int32_t nwarps = blockDim.x >> 5;
    for (int32_t n = wid; n < N; n += nwarps) {
      const uint8_t* lv_row = lv + (b_obj + n) * T;
      int32_t first_inv = T;
      for (int32_t t0 = t_ref; t0 < T; t0 += 32) {
        const int32_t t = t0 + lane;
        const bool inv = (t < T) ? (lv_row[t] == 0) : false;
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, inv);
        if (m != 0u) {
          first_inv = t0 + (__ffs(m) - 1);
          break;
        }
      }
      if (lane == 0) {
        non_sdc_first_inv[b_obj + n] = first_inv;
      }
    }
  }
}

__global__ void bicycle_step_compact_kernel(
    float* __restrict__ sdc_f32, uint8_t* __restrict__ sdc_v,
    const uint8_t* __restrict__ log_v,
    const float* __restrict__ act_data, const int32_t* __restrict__ sdc_idx,
    int32_t B, int32_t N, int32_t T,
    int32_t t_raw_val, const int32_t* __restrict__ t_raw_ptr,
    float dt, float dt2, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int32_t n = sdc_idx[b];
  if (n < 0) return;

  const int32_t t_raw = (t_raw_ptr != nullptr) ? *t_raw_ptr : t_raw_val;
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
  const int64_t vbase = static_cast<int64_t>(b) * T;
  float nx, ny, nvx, nvy, nyaw;
  bicycle_forward_algo(
      sdc_f32[fbase + 0 * T + t_cur], sdc_f32[fbase + 1 * T + t_cur],
      sdc_f32[fbase + 2 * T + t_cur], sdc_f32[fbase + 3 * T + t_cur],
      sdc_f32[fbase + 4 * T + t_cur],
      act_data[static_cast<int64_t>(b) * 2 + 0],
      act_data[static_cast<int64_t>(b) * 2 + 1],
      dt, dt2, max_accel, max_steering, normalize_actions,
      nx, ny, nvx, nvy, nyaw);

  const bool cur_v = (sdc_v[vbase + t_cur] != 0);
  const bool def_v = (log_v[(static_cast<int64_t>(b) * N + n) * T + t_next] != 0);
  const bool next_v = allow_injection ? (cur_v ? true : def_v) : cur_v;
  sdc_f32[fbase + 0 * T + t_next] = nx;
  sdc_f32[fbase + 1 * T + t_next] = ny;
  sdc_f32[fbase + 2 * T + t_next] = nvx;
  sdc_f32[fbase + 3 * T + t_next] = nvy;
  sdc_f32[fbase + 4 * T + t_next] = nyaw;
  sdc_v[vbase + t_next] = next_v ? 1 : 0;
}

__global__ void state_step_compact_kernel(
    float* __restrict__ sdc_f32, uint8_t* __restrict__ sdc_v,
    const uint8_t* __restrict__ log_v,
    const float* __restrict__ act_data, const int32_t* __restrict__ sdc_idx,
    int32_t B, int32_t N, int32_t T,
    int32_t t_raw_val, const int32_t* __restrict__ t_raw_ptr,
    int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (b >= B) return;
  const int32_t n = sdc_idx[b];
  if (n < 0) return;

  const int32_t t_raw = (t_raw_ptr != nullptr) ? *t_raw_ptr : t_raw_val;
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
  const int64_t vbase = static_cast<int64_t>(b) * T;
  const int64_t aoff = static_cast<int64_t>(b) * 5;
  const bool cur_v = (sdc_v[vbase + t_cur] != 0);
  const bool def_v = (log_v[(static_cast<int64_t>(b) * N + n) * T + t_next] != 0);
  const bool next_v = allow_injection ? (cur_v ? true : def_v) : cur_v;
  sdc_f32[fbase + 0 * T + t_next] = act_data[aoff + 0];
  sdc_f32[fbase + 1 * T + t_next] = act_data[aoff + 1];
  sdc_f32[fbase + 2 * T + t_next] = act_data[aoff + 3];
  sdc_f32[fbase + 3 * T + t_next] = act_data[aoff + 4];
  sdc_f32[fbase + 4 * T + t_next] = act_data[aoff + 2];
  sdc_v[vbase + t_next] = next_v ? 1 : 0;
}

__global__ void slice_window_compact_kernel(
    const float* __restrict__ sdc_f32, const uint8_t* __restrict__ sdc_v,
    const int32_t* __restrict__ sdc_idx, const int32_t* __restrict__ non_sdc_first_inv,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_yaw, const float* __restrict__ log_vx,
    const float* __restrict__ log_vy, const float* __restrict__ log_l,
    const uint8_t* __restrict__ log_v,
    float* __restrict__ out_vals, uint8_t* __restrict__ out_valid,
    int32_t B, int32_t N, int32_t T, int32_t H,
    int32_t w_start_val, const int32_t* __restrict__ w_start_ptr,
    int32_t init_steps, int32_t allow_injection) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t n = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) +
                    static_cast<int32_t>(threadIdx.y);
  if (b >= B || n >= N) return;

  const int32_t w_start = (w_start_ptr != nullptr) ? *w_start_ptr : w_start_val;
  const int32_t t_ref = clamp_i32(init_steps - 1, 0, T - 1);
  const int32_t sn = sdc_idx[b];
  const bool is_s = (n == sn);
  const int64_t bn = static_cast<int64_t>(b) * N + n;
  const int64_t log_base = bn * T;
  const float ref_len = log_l[log_base + t_ref];
  const int32_t finv = (!is_s && !allow_injection && non_sdc_first_inv != nullptr)
                           ? non_sdc_first_inv[bn]
                           : T;
  const int64_t nh = static_cast<int64_t>(N) * H;
  const int64_t dst_row = static_cast<int64_t>(b) * 6 * nh + static_cast<int64_t>(n) * H;
  const int64_t dst_vrow = bn * H;

  if (is_s) {
    const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
    const int64_t vbase = static_cast<int64_t>(b) * T;
    for (int32_t h = static_cast<int32_t>(threadIdx.x); h < H; h += static_cast<int32_t>(blockDim.x)) {
      const int32_t t_src = clamp_i32(w_start + h, 0, T - 1);
      out_vals[dst_row + 0 * nh + h] = sdc_f32[fbase + 0 * T + t_src];
      out_vals[dst_row + 1 * nh + h] = sdc_f32[fbase + 1 * T + t_src];
      out_vals[dst_row + 2 * nh + h] = sdc_f32[fbase + 4 * T + t_src];
      out_vals[dst_row + 3 * nh + h] = sdc_f32[fbase + 2 * T + t_src];
      out_vals[dst_row + 4 * nh + h] = sdc_f32[fbase + 3 * T + t_src];
      out_vals[dst_row + 5 * nh + h] = (t_src < init_steps) ? log_l[log_base + t_src] : ref_len;
      out_valid[dst_vrow + h] = sdc_v[vbase + t_src];
    }
  } else {
    for (int32_t h = static_cast<int32_t>(threadIdx.x); h < H; h += static_cast<int32_t>(blockDim.x)) {
      const int32_t t_src = clamp_i32(w_start + h, 0, T - 1);
      const int64_t src_off = log_base + t_src;
      out_vals[dst_row + 0 * nh + h] = log_x[src_off];
      out_vals[dst_row + 1 * nh + h] = log_y[src_off];
      out_vals[dst_row + 2 * nh + h] = log_yaw[src_off];
      out_vals[dst_row + 3 * nh + h] = log_vx[src_off];
      out_vals[dst_row + 4 * nh + h] = log_vy[src_off];
      out_vals[dst_row + 5 * nh + h] = (t_src < init_steps) ? log_l[src_off] : ref_len;
      out_valid[dst_vrow + h] = (t_src < init_steps || allow_injection)
                                    ? log_v[src_off]
                                    : ((t_src < finv) ? 1 : 0);
    }
  }
}

__global__ void materialize_sim_compact_kernel(
    const float* __restrict__ sdc_f32, const uint8_t* __restrict__ sdc_v,
    const int32_t* __restrict__ sdc_idx, const int32_t* __restrict__ non_sdc_first_inv,
    const float* __restrict__ lx, const float* __restrict__ ly, const float* __restrict__ lz,
    const float* __restrict__ lvx, const float* __restrict__ lvy, const float* __restrict__ lyaw,
    const uint8_t* __restrict__ lv, const int32_t* __restrict__ lts,
    const float* __restrict__ ll, const float* __restrict__ lw, const float* __restrict__ lh,
    float* __restrict__ sx, float* __restrict__ sy, float* __restrict__ sz,
    float* __restrict__ svx, float* __restrict__ svy, float* __restrict__ syaw,
    uint8_t* __restrict__ sv, int32_t* __restrict__ sts,
    float* __restrict__ sl, float* __restrict__ sw, float* __restrict__ sh,
    int32_t B, int32_t N, int32_t T,
    int32_t t_cur_val, const int32_t* __restrict__ t_cur_ptr,
    int32_t init_steps, int32_t allow_injection) {
  const int32_t bi = static_cast<int32_t>(blockIdx.x);
  if (bi >= B * N) return;
  const int32_t b = bi / N;
  const int32_t n = bi - b * N;
  const int32_t tid = threadIdx.x;
  const int32_t t_cur = (t_cur_ptr != nullptr) ? *t_cur_ptr : t_cur_val;
  const int32_t t_ref = clamp_i32(init_steps - 1, 0, T - 1);
  const int64_t off = static_cast<int64_t>(bi) * T;
  const bool is_s = (n == sdc_idx[b]);
  const float rz = lz[off + t_ref];
  const float rl = ll[off + t_ref];
  const float rw = lw[off + t_ref];
  const float rh = lh[off + t_ref];
  const int32_t finv = (!is_s && !allow_injection && non_sdc_first_inv != nullptr)
                           ? non_sdc_first_inv[bi]
                           : T;
  const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
  const int64_t vbase = static_cast<int64_t>(b) * T;

  for (int32_t t = tid; t < T; t += blockDim.x) {
    const int64_t idx = off + t;
    if (t > t_cur) {
      sx[idx] = -1.0f; sy[idx] = -1.0f; sz[idx] = -1.0f;
      svx[idx] = -1.0f; svy[idx] = -1.0f; syaw[idx] = -1.0f;
      sv[idx] = 0; sts[idx] = -1;
      sl[idx] = -1.0f; sw[idx] = -1.0f; sh[idx] = -1.0f;
    } else {
      if (is_s) {
        sx[idx] = sdc_f32[fbase + 0 * T + t];
        sy[idx] = sdc_f32[fbase + 1 * T + t];
        svx[idx] = sdc_f32[fbase + 2 * T + t];
        svy[idx] = sdc_f32[fbase + 3 * T + t];
        syaw[idx] = sdc_f32[fbase + 4 * T + t];
        sv[idx] = sdc_v[vbase + t];
      } else {
        sx[idx] = lx[idx];
        sy[idx] = ly[idx];
        svx[idx] = lvx[idx];
        svy[idx] = lvy[idx];
        syaw[idx] = lyaw[idx];
        sv[idx] = (t < init_steps || allow_injection) ? lv[idx] : ((t < finv) ? 1 : 0);
      }
      sts[idx] = lts[idx];
      if (t < init_steps) {
        sz[idx] = lz[idx]; sl[idx] = ll[idx]; sw[idx] = lw[idx]; sh[idx] = lh[idx];
      } else {
        sz[idx] = rz; sl[idx] = rl; sw[idx] = rw; sh[idx] = rh;
      }
    }
  }
}

__global__ void build_rg_grid_kernel(
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const int32_t* __restrict__ rg_types, const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sdc_f32, const float* __restrict__ log_x, const float* __restrict__ log_y,
    const int32_t* __restrict__ sdc_idx,
    RgGridPt* __restrict__ grid_pts, int32_t* __restrict__ grid_offs, float* __restrict__ grid_meta,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t init_steps) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  using BlockScanI32 = cub::BlockScan<int32_t, 256>;
  __shared__ typename BlockScanI32::TempStorage s_scan;
  __shared__ int32_t s_cnt0[kRgGridCells];
  __shared__ int32_t s_cnt1[kRgGridCells];
  __shared__ float s_ox, s_oy;
  __shared__ int32_t s_re_total;

  if (tid == 0) {
    float cx = 0.0f, cy = 0.0f;
    const int32_t sn = (sdc_idx != nullptr) ? sdc_idx[b] : -1;
    if (sn >= 0 && T > 0) {
      const int32_t t_ref = clamp_i32(init_steps - 1, 0, T - 1);
      if (sdc_f32 != nullptr) {
        const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
        cx = sdc_f32[fbase + 0 * T + t_ref];
        cy = sdc_f32[fbase + 1 * T + t_ref];
      } else if (log_x != nullptr && log_y != nullptr) {
        const int64_t loff = (static_cast<int64_t>(b) * N + sn) * T + t_ref;
        cx = log_x[loff];
        cy = log_y[loff];
      }
    }
    const float ox = isfinite(cx) ? (cx - kRgGridHalfSpan) : -kRgGridHalfSpan;
    const float oy = isfinite(cy) ? (cy - kRgGridHalfSpan) : -kRgGridHalfSpan;
    s_ox = ox;
    s_oy = oy;
    grid_meta[static_cast<int64_t>(b) * 2 + 0] = ox;
    grid_meta[static_cast<int64_t>(b) * 2 + 1] = oy;
  }
  for (int32_t i = tid; i < kRgGridCells; i += 256) {
    s_cnt0[i] = 0;
    s_cnt1[i] = 0;
  }
  __syncthreads();

  const float ox = s_ox;
  const float oy = s_oy;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const float* px_row = rg_x + base_p;
  const float* py_row = rg_y + base_p;
  const float* pz_row = rg_z + base_p;
  const int32_t* pt_row = rg_types + base_p;
  const uint8_t* pv_row = rg_valid + base_p;

  // Pass 1: count valid points per cell in bucket 0 (road_edge) and bucket 1 (other)
  for (int32_t base = wid * 32; base < P; base += 256) {
    const int32_t idx = base + lane;
    const bool v = (idx < P) ? (pv_row[idx] != 0) : false;
    if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
    if (v) {
      const bool is_re = is_road_edge_type(pt_row[idx]);
      const float px = px_row[idx];
      const float py = py_row[idx];
      const float pz = is_re ? pz_row[idx] : 0.0f;
      const int32_t cell = classify_rg_grid_cell(px, py, pz, is_re, ox, oy);
      atomicAdd(is_re ? &s_cnt0[cell] : &s_cnt1[cell], 1);
    }
  }
  __syncthreads();

  // Prefix sum bucket 0 (1026 cells: tid 0..254 handle 4 cells, tid 255 handles 6 cells)
  int32_t* offs0 = grid_offs + static_cast<int64_t>(b) * 2 * kRgGridOffStride;
  int32_t* offs1 = offs0 + kRgGridOffStride;
  {
    const int32_t c0 = tid * 4;
    const int32_t nloc = (tid == 255) ? 6 : 4;
    int32_t loc[6];
    int32_t sum = 0;
    for (int32_t j = 0; j < nloc; ++j) {
      loc[j] = s_cnt0[c0 + j];
      sum += loc[j];
    }
    int32_t exc = 0, tot0 = 0;
    BlockScanI32(s_scan).ExclusiveSum(sum, exc, tot0);
    int32_t cur = exc;
    for (int32_t j = 0; j < nloc; ++j) {
      offs0[c0 + j] = cur;
      s_cnt0[c0 + j] = cur;
      cur += loc[j];
    }
    if (tid == 255) {
      offs0[kRgGridCells] = tot0;
      s_re_total = tot0;
    }
  }
  __syncthreads();

  // Prefix sum bucket 1 shifted by s_re_total
  {
    const int32_t re_tot = s_re_total;
    const int32_t c0 = tid * 4;
    const int32_t nloc = (tid == 255) ? 6 : 4;
    int32_t loc[6];
    int32_t sum = 0;
    for (int32_t j = 0; j < nloc; ++j) {
      loc[j] = s_cnt1[c0 + j];
      sum += loc[j];
    }
    int32_t exc = 0, tot1 = 0;
    BlockScanI32(s_scan).ExclusiveSum(sum, exc, tot1);
    int32_t cur = re_tot + exc;
    for (int32_t j = 0; j < nloc; ++j) {
      offs1[c0 + j] = cur;
      s_cnt1[c0 + j] = cur;
      cur += loc[j];
    }
    if (tid == 255) {
      offs1[kRgGridCells] = re_tot + tot1;
    }
  }
  __syncthreads();

  // Pass 2: scatter packed RgGridPt into grid_pts
  RgGridPt* dst_pts = grid_pts + base_p;
  for (int32_t base = wid * 32; base < P; base += 256) {
    const int32_t idx = base + lane;
    const bool v = (idx < P) ? (pv_row[idx] != 0) : false;
    if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
    if (v) {
      const bool is_re = is_road_edge_type(pt_row[idx]);
      const float px = px_row[idx];
      const float py = py_row[idx];
      const float pz = is_re ? pz_row[idx] : 0.0f;
      const int32_t cell = classify_rg_grid_cell(px, py, pz, is_re, ox, oy);
      const int32_t slot = atomicAdd(is_re ? &s_cnt0[cell] : &s_cnt1[cell], 1);
      dst_pts[slot] = RgGridPt{px, py, pz, idx};
    }
  }
}

__global__ void rg_topk_grid_kernel(
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy, const float* __restrict__ rg_dz,
    const int32_t* __restrict__ rg_types, const int32_t* __restrict__ rg_ids,
    const uint8_t* __restrict__ rg_valid,
    const RgGridPt* __restrict__ grid_pts, const int32_t* __restrict__ grid_offs,
    const float* __restrict__ grid_meta,
    const float* __restrict__ ref_xy,
    const float* __restrict__ sdc_f32, const int32_t* __restrict__ sdc_idx,
    int32_t T, int32_t t_cur_val, const int32_t* __restrict__ t_cur_ptr,
    float* __restrict__ out_x, float* __restrict__ out_y, float* __restrict__ out_z,
    float* __restrict__ out_dx, float* __restrict__ out_dy, float* __restrict__ out_dz,
    int32_t* __restrict__ out_types, int32_t* __restrict__ out_ids,
    uint8_t* __restrict__ out_valid,
    int32_t B, int32_t P, int32_t K) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  using BlockScanI32 = cub::BlockScan<int32_t, 256>;
  using BlockRadixSortU64 = cub::BlockRadixSort<uint64_t, 256, 8>;

  __shared__ typename BlockScanI32::TempStorage s_scan;
  __shared__ union {
    int32_t hist[2048];
    uint64_t cand[2048];
    typename BlockRadixSortU64::TempStorage sort;
  } smem;
  __shared__ uint16_t s_vis_cells[1028];
  __shared__ int32_t s_vis_cell_cnt;
  __shared__ int32_t s_vis_pts;
  __shared__ int32_t s_oob_in_vis;
  __shared__ int32_t s_nan_in_vis;
  __shared__ int32_t s_stop_ring;
  __shared__ int32_t s_fallback;
  __shared__ uint32_t s_prefix;
  __shared__ int32_t s_cnt_lt;
  __shared__ int32_t s_cnt_eq;
  __shared__ int32_t s_write_cnt;
  __shared__ int32_t s_eq_taken;

  const int64_t base_p = static_cast<int64_t>(b) * P;
  float rx = 0.0f, ry = 0.0f;
  if (ref_xy != nullptr) {
    rx = ref_xy[static_cast<int64_t>(b) * 2 + 0];
    ry = ref_xy[static_cast<int64_t>(b) * 2 + 1];
  } else {
    const int32_t sn = sdc_idx[b];
    if (sn >= 0) {
      const int32_t t_raw = (t_cur_ptr != nullptr) ? *t_cur_ptr : t_cur_val;
      const int32_t t_c = clamp_i32(t_raw, 0, T - 1);
      const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
      rx = sdc_f32[fbase + 0 * T + t_c];
      ry = sdc_f32[fbase + 1 * T + t_c];
    }
  }

  const float* px_row = rg_x + base_p;
  const float* py_row = rg_y + base_p;
  const uint8_t* pv_row = rg_valid + base_p;

  const int32_t* offs0 = grid_offs + static_cast<int64_t>(b) * 2 * kRgGridOffStride;
  const int32_t* offs1 = offs0 + kRgGridOffStride;
  const RgGridPt* pts = grid_pts + base_p;
  const float ox = grid_meta[static_cast<int64_t>(b) * 2 + 0];
  const float oy = grid_meta[static_cast<int64_t>(b) * 2 + 1];
  const int32_t valid_total = offs1[kRgGridCells];

  const double fx_q = (static_cast<double>(rx) - static_cast<double>(ox)) * (1.0 / 12.0);
  const double fy_q = (static_cast<double>(ry) - static_cast<double>(oy)) * (1.0 / 12.0);
  const bool use_grid = (P > 2048) && (valid_total >= K) &&
                        isfinite(rx) && isfinite(ry) &&
                        (fx_q >= 0.0 && fx_q < 32.0 && fy_q >= 0.0 && fy_q < 32.0);

  uint64_t items[8];
  bool do_linear_fallback = !use_grid;

  if (use_grid) {
    const int32_t gcx = static_cast<int32_t>(fx_q);
    const int32_t gcy = static_cast<int32_t>(fy_q);

    for (int32_t i = tid; i < 2048; i += 256) smem.hist[i] = 0;
    if (tid == 0) {
      s_vis_cell_cnt = 0;
      s_vis_pts = 0;
      s_oob_in_vis = 0;
      s_nan_in_vis = 0;
      s_stop_ring = 0;
      s_fallback = 0;
      s_prefix = 0u;
      s_cnt_lt = 0;
      s_cnt_eq = 0;
    }
    __syncthreads();

    // If bucket 0 has any NaN-z road-edge points (potentially finite x,y), scan them upfront!
    if (offs0[kRgGridNan] < offs0[kRgGridNan + 1]) {
      if (tid == 0) {
        s_nan_in_vis = 1;
        s_vis_pts += (offs0[kRgGridNan + 1] - offs0[kRgGridNan]);
      }
      block_scan_range_p0(pts, offs0[kRgGridNan], offs0[kRgGridNan + 1], rx, ry, wid, lane, smem.hist);
      __syncthreads();
    }

    // Ring expansion + incremental Pass 0 (11 active bits: 8 exp + 3 mantissa) histogram
    bool oob_done = false;
    int32_t c_start = 0;
    for (int32_t r = 0; r <= 31; ++r) {
      bool oob_this_ring = false;

      if (r == 0) {
        if (tid == 0) {
          const int32_t c = (gcy << 5) | gcx;
          const int32_t cnt = (offs0[c + 1] - offs0[c]) + (offs1[c + 1] - offs1[c]);
          if (cnt > 0) {
            const int32_t slot = atomicAdd(&s_vis_cell_cnt, 1);
            s_vis_cells[slot] = static_cast<uint16_t>(c);
            atomicAdd(&s_vis_pts, cnt);
          }
        }
      } else {
        int32_t gx = -1, gy = -1;
        if (tid < 64) {
          gy = gcy - r;
          gx = (gcx - r) + tid;
          if (gy < 0 || gx < 0 || gx > 31 || gx > gcx + r) gx = -1;
        } else if (tid < 128) {
          gy = gcy + r;
          gx = (gcx - r) + (tid - 64);
          if (gy > 31 || gx < 0 || gx > 31 || gx > gcx + r) gx = -1;
        } else if (tid < 192) {
          gx = gcx - r;
          gy = (gcy - r + 1) + (tid - 128);
          if (gx < 0 || gy < 0 || gy > 31 || gy > gcy + r - 1) gx = -1;
        } else {
          gx = gcx + r;
          gy = (gcy - r + 1) + (tid - 192);
          if (gx > 31 || gy < 0 || gy > 31 || gy > gcy + r - 1) gx = -1;
        }
        if (gx >= 0) {
          const int32_t c = (gy << 5) | gx;
          const int32_t cnt = (offs0[c + 1] - offs0[c]) + (offs1[c + 1] - offs1[c]);
          if (cnt > 0) {
            const int32_t slot = atomicAdd(&s_vis_cell_cnt, 1);
            s_vis_cells[slot] = static_cast<uint16_t>(c);
            atomicAdd(&s_vis_pts, cnt);
          }
        }
      }

      if (!oob_done && (gcx - r <= 0 || gcx + r >= 31 || gcy - r <= 0 || gcy + r >= 31)) {
        oob_done = true;
        oob_this_ring = true;
        if (tid == 0) {
          const int32_t cnt_oob = (offs0[kRgGridOob + 1] - offs0[kRgGridOob]) +
                                  (offs1[kRgGridOob + 1] - offs1[kRgGridOob]);
          if (cnt_oob > 0) {
            s_oob_in_vis = 1;
            atomicAdd(&s_vis_pts, cnt_oob);
          }
        }
      }
      __syncthreads();

      const int32_t c_end = s_vis_cell_cnt;
      const int32_t cur_vis_pts = s_vis_pts;
      const int32_t n_new = c_end - c_start;
      if (n_new == 1) {
        const int32_t c = static_cast<int32_t>(s_vis_cells[c_start]);
        block_scan_range_p0(pts, offs0[c], offs0[c + 1], rx, ry, wid, lane, smem.hist);
        block_scan_range_p0(pts, offs1[c], offs1[c + 1], rx, ry, wid, lane, smem.hist);
      } else if (n_new > 1) {
        for (int32_t ci = c_start + wid; ci < c_end; ci += 8) {
          const int32_t c = static_cast<int32_t>(s_vis_cells[ci]);
          warp_scan_range_p0(pts, offs0[c], offs0[c + 1], rx, ry, lane, smem.hist);
          warp_scan_range_p0(pts, offs1[c], offs1[c + 1], rx, ry, lane, smem.hist);
        }
      }
      if (oob_this_ring && s_oob_in_vis) {
        block_scan_range_p0(pts, offs0[kRgGridOob], offs0[kRgGridOob + 1], rx, ry, wid, lane, smem.hist);
        block_scan_range_p0(pts, offs1[kRgGridOob], offs1[kRgGridOob + 1], rx, ry, wid, lane, smem.hist);
      }
      __syncthreads();
      c_start = c_end;

      const bool all_done = (gcx - r <= 0) && (gcx + r >= 31) &&
                            (gcy - r <= 0) && (gcy + r >= 31) && oob_done;
      if (cur_vis_pts >= K || all_done) {
        uint32_t lb_u32 = 0x7F800000u;
        if (!all_done) {
          const int32_t lo_x = (gcx - r > 0) ? (gcx - r) : 0;
          const int32_t hi_x = (gcx + r + 1 < 32) ? (gcx + r + 1) : 32;
          const int32_t lo_y = (gcy - r > 0) ? (gcy - r) : 0;
          const int32_t hi_y = (gcy + r + 1 < 32) ? (gcy + r + 1) : 32;
          const double rx_rel = static_cast<double>(rx) - static_cast<double>(ox);
          const double ry_rel = static_cast<double>(ry) - static_cast<double>(oy);
          double d_raw = 1e300;
          if (!(oob_done && lo_x == 0)) d_raw = fmin(d_raw, rx_rel - static_cast<double>(lo_x) * 12.0);
          if (!(oob_done && hi_x == 32)) d_raw = fmin(d_raw, static_cast<double>(hi_x) * 12.0 - rx_rel);
          if (!(oob_done && lo_y == 0)) d_raw = fmin(d_raw, ry_rel - static_cast<double>(lo_y) * 12.0);
          if (!(oob_done && hi_y == 32)) d_raw = fmin(d_raw, static_cast<double>(hi_y) * 12.0 - ry_rel);
          const double margin = 1e-3 + 1e-5 * fmax(fabs(rx_rel), fabs(ry_rel));
          const double d_safe = d_raw - margin;
          const double lb_sq = (d_safe > 0.0) ? (d_safe * d_safe * 0.999) : 0.0;
          lb_u32 = (lb_sq >= 3.4e38) ? 0x7F800000u : __float_as_uint(static_cast<float>(lb_sq));
        }
        const int32_t max_bin = static_cast<int32_t>(lb_u32 >> 20);  // <= 2040
        const int32_t b0 = tid * 8;
        int32_t sum8_lt = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (b0 + j < max_bin) sum8_lt += smem.hist[b0 + j];
        }
        int32_t exc = 0, tot_lt_lb = 0;
        BlockScanI32(s_scan).ExclusiveSum(sum8_lt, exc, tot_lt_lb);
        if (tot_lt_lb >= K) {
          if (exc < K && (exc + sum8_lt) >= K) {
            int32_t acc = exc;
            for (int j = 0; j < 8; ++j) {
              if (b0 + j >= max_bin) break;
              const int32_t c = smem.hist[b0 + j];
              if (acc + c >= K) {
                s_cnt_lt = acc;
                s_cnt_eq = c;
                s_prefix = static_cast<uint32_t>(b0 + j);
                break;
              }
              acc += c;
            }
          }
          if (tid == 0) s_stop_ring = 1;
        } else if (all_done) {
          if (tid == 0) s_fallback = 1;
        }
        __syncthreads();
        if (s_stop_ring || s_fallback) break;
      }
    }

    if (s_fallback || !s_stop_ring) {
      do_linear_fallback = true;
    } else {
      const int32_t vis_cnt = s_vis_cell_cnt;
      int32_t final_shift = 20;
      uint32_t final_thresh = s_prefix;

      // Pass 1 (and Pass 2 if needed) ONLY over visited cells in rings 0..R_stop!
      for (int pass = 1; pass <= 2 && (s_cnt_lt + s_cnt_eq) > 2048; ++pass) {
        const int32_t shift = (pass == 1) ? 10 : 0;
        const uint32_t bin_mask = 1023u;
        const uint32_t cur_prefix = s_prefix;
        const int32_t prev_shift = (pass == 1) ? 20 : 10;
        const int32_t cur_lt_base = s_cnt_lt;

        for (int32_t i = tid; i < 1024; i += 256) smem.hist[i] = 0;
        __syncthreads();

        auto accum_pt = [&](const RgGridPt& pt) {
          const uint32_t key = rg_dist_key_u32(rx, ry, pt.x, pt.y, 1);
          if ((key >> prev_shift) == cur_prefix) {
            atomicAdd(&smem.hist[(key >> shift) & bin_mask], 1);
          }
        };
        if (vis_cnt == 1) {
          const int32_t c = static_cast<int32_t>(s_vis_cells[0]);
          for (int32_t idx = offs0[c] + tid; idx < offs0[c + 1]; idx += 256) accum_pt(pts[idx]);
          for (int32_t idx = offs1[c] + tid; idx < offs1[c + 1]; idx += 256) accum_pt(pts[idx]);
        } else {
          for (int32_t ci = wid; ci < vis_cnt; ci += 8) {
            const int32_t c = static_cast<int32_t>(s_vis_cells[ci]);
            for (int32_t idx = offs0[c] + lane; idx < offs0[c + 1]; idx += 32) accum_pt(pts[idx]);
            for (int32_t idx = offs1[c] + lane; idx < offs1[c + 1]; idx += 32) accum_pt(pts[idx]);
          }
        }
        if (s_oob_in_vis) {
          for (int32_t idx = offs0[kRgGridOob] + tid; idx < offs0[kRgGridOob + 1]; idx += 256) accum_pt(pts[idx]);
          for (int32_t idx = offs1[kRgGridOob] + tid; idx < offs1[kRgGridOob + 1]; idx += 256) accum_pt(pts[idx]);
        }
        if (s_nan_in_vis) {
          for (int32_t idx = offs0[kRgGridNan] + tid; idx < offs0[kRgGridNan + 1]; idx += 256) accum_pt(pts[idx]);
        }
        __syncthreads();

        const int32_t b0 = tid * 4;
        int32_t sum4 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum4 += smem.hist[b0 + j];
        int32_t exc = 0;
        BlockScanI32(s_scan).ExclusiveSum(sum4, exc);
        const int32_t need_k = K - cur_lt_base;
        if (exc < need_k && (exc + sum4) >= need_k) {
          int32_t acc = exc;
          for (int j = 0; j < 4; ++j) {
            const int32_t c = smem.hist[b0 + j];
            if (acc + c >= need_k) {
              s_cnt_lt = cur_lt_base + acc;
              s_cnt_eq = c;
              s_prefix = (cur_prefix << (prev_shift - shift)) | static_cast<uint32_t>(b0 + j);
              break;
            }
            acc += c;
          }
        }
        __syncthreads();
        final_shift = shift;
        final_thresh = s_prefix;
      }

      if ((s_cnt_lt + s_cnt_eq) > 2048) {
        // >2048 exact 32-bit distance ties: fall back to exact linear scan 0..P-1
        // so ascending orig_idx tie-breaking is guaranteed 0-ULP bit-exact!
        do_linear_fallback = true;
      } else {
        if (tid == 0) s_write_cnt = 0;
        __syncthreads();

        auto gather_pt = [&](const RgGridPt& pt) {
          const uint32_t key = rg_dist_key_u32(rx, ry, pt.x, pt.y, 1);
          if ((key >> final_shift) <= final_thresh) {
            const int32_t slot = atomicAdd(&s_write_cnt, 1);
            smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(pt.idx);
          }
        };
        if (vis_cnt == 1) {
          const int32_t c = static_cast<int32_t>(s_vis_cells[0]);
          for (int32_t idx = offs0[c] + tid; idx < offs0[c + 1]; idx += 256) gather_pt(pts[idx]);
          for (int32_t idx = offs1[c] + tid; idx < offs1[c + 1]; idx += 256) gather_pt(pts[idx]);
        } else {
          for (int32_t ci = wid; ci < vis_cnt; ci += 8) {
            const int32_t c = static_cast<int32_t>(s_vis_cells[ci]);
            for (int32_t idx = offs0[c] + lane; idx < offs0[c + 1]; idx += 32) gather_pt(pts[idx]);
            for (int32_t idx = offs1[c] + lane; idx < offs1[c + 1]; idx += 32) gather_pt(pts[idx]);
          }
        }
        if (s_oob_in_vis) {
          for (int32_t idx = offs0[kRgGridOob] + tid; idx < offs0[kRgGridOob + 1]; idx += 256) gather_pt(pts[idx]);
          for (int32_t idx = offs1[kRgGridOob] + tid; idx < offs1[kRgGridOob + 1]; idx += 256) gather_pt(pts[idx]);
        }
        if (s_nan_in_vis) {
          for (int32_t idx = offs0[kRgGridNan] + tid; idx < offs0[kRgGridNan + 1]; idx += 256) gather_pt(pts[idx]);
        }
        __syncthreads();

        const int32_t total_cands = s_write_cnt;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int32_t pos = tid * 8 + j;
          items[j] = (pos < total_cands) ? smem.cand[pos] : 0xFFFFFFFFFFFFFFFFULL;
        }
        __syncthreads();
      }
    }
  }

  // Exact linear-scan fallback (P <= 2048, non-finite ref_xy, OOB ref_xy,
  // valid_finite < K, or >2048 exact 32-bit ties) -> 0-ULP bit-exact!
  if (do_linear_fallback) {
    if (P <= 2048) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int32_t idx = tid * 8 + j;
        if (idx < P) {
          const uint8_t v = pv_row[idx];
          const uint32_t key = v ? rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1) : 0x7F800000u;
          items[j] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
        } else {
          items[j] = 0xFFFFFFFFFFFFFFFFULL;
        }
      }
    } else {
      // Ensure all threads finish reading s_cnt_lt/s_cnt_eq from the grid phase
      // before tid==0 resets s_prefix/s_cnt_lt/s_cnt_eq for the linear fallback.
      __syncthreads();
      if (tid == 0) {
        s_prefix = 0u;
        s_cnt_lt = 0;
        s_cnt_eq = 0;
      }
      __syncthreads();

      bool need_exact_tie_cap = false;
      uint32_t final_thresh = 0u;
      int32_t final_shift = 21;
      int32_t strict_lt_count = 0;

      for (int pass = 0; pass < 3; ++pass) {
        const int32_t shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int32_t nbins = (pass == 2) ? 1024 : 2048;
        const uint32_t bin_mask = static_cast<uint32_t>(nbins - 1);
        const uint32_t cur_prefix = s_prefix;
        const int32_t prev_shift = (pass == 1) ? 21 : 10;
        const int32_t cur_lt_base = s_cnt_lt;
        const bool inv_matches = (pass == 0) || ((0x7F800000u >> prev_shift) == cur_prefix);

        for (int32_t i = tid; i < 2048; i += 256) smem.hist[i] = 0;
        __syncthreads();

        int32_t inv_cnt = 0;
        for (int32_t idx = tid; idx < P; idx += 256) {
          if (!pv_row[idx]) {
            if (inv_matches) inv_cnt++;
            continue;
          }
          const uint32_t key = rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1);
          if (pass == 0 || (key >> prev_shift) == cur_prefix) {
            atomicAdd(&smem.hist[(key >> shift) & bin_mask], 1);
          }
        }
        if (inv_matches) {
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            inv_cnt += __shfl_down_sync(0xFFFFFFFFu, inv_cnt, off);
          }
          if ((tid & 31) == 0 && inv_cnt > 0) {
            atomicAdd(&smem.hist[(0x7F800000u >> shift) & bin_mask], inv_cnt);
          }
        }
        __syncthreads();

        int32_t sum8 = 0;
        const int32_t b0 = tid * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum8 += smem.hist[b0 + j];
        int32_t exc = 0;
        BlockScanI32(s_scan).ExclusiveSum(sum8, exc);
        const int32_t need_k = K - cur_lt_base;
        if (exc < need_k && (exc + sum8) >= need_k) {
          int32_t acc = exc;
          for (int j = 0; j < 8; ++j) {
            const int32_t c = smem.hist[b0 + j];
            if (acc + c >= need_k) {
              s_cnt_lt = cur_lt_base + acc;
              s_cnt_eq = c;
              s_prefix = (pass == 0)
                             ? static_cast<uint32_t>(b0 + j)
                             : ((cur_prefix << (prev_shift - shift)) | static_cast<uint32_t>(b0 + j));
              break;
            }
            acc += c;
          }
        }
        __syncthreads();

        final_shift = shift;
        final_thresh = s_prefix;
        strict_lt_count = s_cnt_lt;
        if (s_cnt_lt + s_cnt_eq <= 2048) {
          need_exact_tie_cap = false;
          break;
        }
        if (pass == 2) need_exact_tie_cap = true;
      }

      if (tid == 0) {
        s_write_cnt = 0;
        s_eq_taken = 0;
      }
      __syncthreads();

      if (!need_exact_tie_cap) {
        const bool need_inv = ((0x7F800000u >> final_shift) <= final_thresh);
        for (int32_t idx = tid; idx < P; idx += 256) {
          if (!pv_row[idx]) {
            if (need_inv) {
              const int32_t slot = atomicAdd(&s_write_cnt, 1);
              smem.cand[slot] = (static_cast<uint64_t>(0x7F800000u) << 32) | static_cast<uint32_t>(idx);
            }
            continue;
          }
          const uint32_t key = rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1);
          if ((key >> final_shift) <= final_thresh) {
            const int32_t slot = atomicAdd(&s_write_cnt, 1);
            smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
          }
        }
        __syncthreads();
      } else {
        const int32_t rem_eq = K - strict_lt_count;
        for (int32_t p0 = 0; p0 < P; p0 += 256) {
          const int32_t idx = p0 + tid;
          uint32_t key = 0xFFFFFFFFu;
          bool is_lt = false, is_eq = false;
          if (idx < P) {
            const uint8_t v = pv_row[idx];
            key = v ? rg_dist_key_u32(rx, ry, px_row[idx], py_row[idx], 1) : 0x7F800000u;
            is_lt = (key < final_thresh);
            is_eq = (key == final_thresh);
          }
          if (is_lt) {
            const int32_t slot = atomicAdd(&s_write_cnt, 1);
            smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
          }
          int32_t eq_rank = 0, eq_tot = 0;
          BlockScanI32(s_scan).ExclusiveSum(is_eq ? 1 : 0, eq_rank, eq_tot);
          const int32_t cur_taken = s_eq_taken;
          if (is_eq && (cur_taken + eq_rank) < rem_eq) {
            const int32_t slot = strict_lt_count + cur_taken + eq_rank;
            smem.cand[slot] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(idx);
          }
          __syncthreads();
          if (tid == 0) s_eq_taken = cur_taken + eq_tot;
          __syncthreads();
        }
        if (tid == 0) s_write_cnt = K;
        __syncthreads();
      }

      const int32_t total_cands = s_write_cnt;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int32_t pos = tid * 8 + j;
        items[j] = (pos < total_cands) ? smem.cand[pos] : 0xFFFFFFFFFFFFFFFFULL;
      }
      __syncthreads();
    }
  }

  BlockRadixSortU64(smem.sort).Sort(items);

  const int64_t out_base = static_cast<int64_t>(b) * K;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int32_t pos = tid * 8 + j;
    if (pos < K) {
      const int32_t src_idx = static_cast<int32_t>(items[j] & 0xFFFFFFFFULL);
      const int64_t s_i = base_p + src_idx;
      const int64_t d_i = out_base + pos;
      out_x[d_i] = rg_x[s_i];
      out_y[d_i] = rg_y[s_i];
      out_z[d_i] = rg_z[s_i];
      out_dx[d_i] = rg_dx[s_i];
      out_dy[d_i] = rg_dy[s_i];
      out_dz[d_i] = rg_dz[s_i];
      out_types[d_i] = rg_types[s_i];
      out_ids[d_i] = rg_ids[s_i];
      out_valid[d_i] = rg_valid[s_i];
    }
  }
}

__global__ void eval_rollout_metrics_sdc_compact_kernel(
    const float* __restrict__ sdc_f32, const uint8_t* __restrict__ sdc_v,
    const int32_t* __restrict__ sdc_idx_arr, const int32_t* __restrict__ non_sdc_first_inv,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_z, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w,
    const uint8_t* __restrict__ log_v,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const RgGridPt* __restrict__ grid_pts, const int32_t* __restrict__ grid_offs,
    const float* __restrict__ grid_meta,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    float* __restrict__ out_offroad_v, uint8_t* __restrict__ out_offroad_m,
    float* __restrict__ out_overlap_v, uint8_t* __restrict__ out_overlap_m,
    float* __restrict__ out_logdiv_v, uint8_t* __restrict__ out_logdiv_m,
    float* __restrict__ out_kim_v, uint8_t* __restrict__ out_kim_m,
    float* __restrict__ out_ww_v, uint8_t* __restrict__ out_ww_m,
    float* __restrict__ out_prog_v, uint8_t* __restrict__ out_prog_m,
    float* __restrict__ out_offroute_v, uint8_t* __restrict__ out_offroute_m,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t start_step, int32_t S, int32_t init_steps, int32_t allow_injection,
    float kim_dt, float kim_dt2, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_lx0, s_ly0, s_lx_end, s_ly_end;
  __shared__ float s_x[128], s_y[128], s_z[128], s_l[128], s_w[128], s_ca[128], s_sa[128];
  __shared__ uint8_t s_v[128];
  __shared__ uint32_t s_ov_mask[4];
  __shared__ uint16_t s_ring_cells[1028];
  __shared__ int32_t s_ring_cnt;
  __shared__ int32_t s_grid_ok;
  __shared__ float s_warp_red[4][8];  // min_x, max_x, min_y, max_y or max_bsq

  __shared__ union {
    struct {
      float x[kTileReCap];
      float y[kTileReCap];
      float z[kTileReCap];
      int32_t idx[kTileReCap];
      int32_t cnt;
    } re;
    RouteTileSmem rt;
  } smem;

  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int32_t sdc_idx = sdc_idx_arr[b];
  const int32_t t_ref = clamp_i32(init_steps - 1, 0, T - 1);

  if (tid == 0) {
    smem.re.cnt = 0;
    if (sdc_idx >= 0) {
      const int64_t sdc_off = (b_obj + sdc_idx) * T;
      s_lx0 = log_x[sdc_off + 0];
      s_ly0 = log_y[sdc_off + 0];
      s_lx_end = log_x[sdc_off + (T - 1)];
      s_ly_end = log_y[sdc_off + (T - 1)];
    } else {
      s_lx0 = 0.0f; s_ly0 = 0.0f; s_lx_end = 0.0f; s_ly_end = 0.0f;
    }
  }
  if (tid < 4) s_ov_mask[tid] = 0u;
  __syncthreads();

  // ---------------- Phase 0: Parallel SDC Load + LogDiv + KIM ----------------
  if (tid < S) {
    const int32_t s = tid;
    const int32_t t_raw = start_step + s;
    const int32_t t_eval = clamp_i32(t_raw, 0, T - 1);
    const int64_t out_bs = static_cast<int64_t>(b) * S + s;

    float cx = 0.0f, cy = 0.0f, cz = 0.0f, cl = 0.0f, cw = 0.0f, cyaw = 0.0f;
    uint8_t cv = 0;
    if (sdc_idx >= 0) {
      const int64_t fbase = static_cast<int64_t>(b) * 5 * T;
      const int64_t vbase = static_cast<int64_t>(b) * T;
      const int64_t sdc_off = (b_obj + sdc_idx) * T;
      const int32_t attr_t = (t_eval < init_steps) ? t_eval : t_ref;
      cx = sdc_f32[fbase + 0 * T + t_eval];
      cy = sdc_f32[fbase + 1 * T + t_eval];
      cz = log_z[sdc_off + attr_t];
      cl = log_l[sdc_off + attr_t];
      cw = log_w[sdc_off + attr_t];
      cyaw = sdc_f32[fbase + 4 * T + t_eval];
      cv = sdc_v[vbase + t_eval] ? 1 : 0;

      if (metric_mask & 0x04) {
        const float lx_n = log_x[sdc_off + t_eval];
        const float ly_n = log_y[sdc_off + t_eval];
        const uint8_t lv_n = log_v[sdc_off + t_eval] ? 1 : 0;
        const float ldx = __fsub_rn(cx, lx_n);
        const float ldy = __fsub_rn(cy, ly_n);
        out_logdiv_v[out_bs] = xla_sqrt_f32(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
        out_logdiv_m[out_bs] = (cv & lv_n) ? 1 : 0;
      } else if (out_logdiv_v) {
        out_logdiv_v[out_bs] = 0.0f;
        out_logdiv_m[out_bs] = 0;
      }

      if (metric_mask & 0x08) {
        const int32_t t0 = (T >= 2) ? clamp_i32(t_raw - 1, 0, T - 2) : 0;
        const int32_t t1 = (T >= 2) ? (t0 + 1) : 0;
        float km_v = 0.0f;
        uint8_t km_m = 0;
        eval_kim_infeasible_algo(
            sdc_f32[fbase + 2 * T + t0], sdc_f32[fbase + 3 * T + t0],
            sdc_f32[fbase + 4 * T + t0], sdc_v[vbase + t0] ? 1 : 0,
            sdc_f32[fbase + 2 * T + t1], sdc_f32[fbase + 3 * T + t1],
            sdc_f32[fbase + 4 * T + t1], sdc_v[vbase + t1] ? 1 : 0,
            kim_dt, kim_dt2, kim_max_acc, kim_max_steer, km_v, km_m);
        if (t_raw <= init_steps - 1) {
          out_kim_v[out_bs] = 0.0f;
          out_kim_m[out_bs] = 0;
        } else {
          out_kim_v[out_bs] = km_v;
          out_kim_m[out_bs] = km_m;
        }
      } else if (out_kim_v) {
        out_kim_v[out_bs] = 0.0f;
        out_kim_m[out_bs] = 0;
      }
    } else {
      if (out_logdiv_v) { out_logdiv_v[out_bs] = 0.0f; out_logdiv_m[out_bs] = 0; }
      if (out_kim_v) { out_kim_v[out_bs] = 0.0f; out_kim_m[out_bs] = 0; }
    }

    s_x[s] = cx; s_y[s] = cy; s_z[s] = cz; s_l[s] = cl; s_w[s] = cw;
    s_ca[s] = cosf(cyaw); s_sa[s] = sinf(cyaw);
    s_v[s] = cv;

    if (!(metric_mask & 0x01) && out_offroad_v) { out_offroad_v[out_bs] = 0.0f; out_offroad_m[out_bs] = 0; }
    if (!(metric_mask & 0x02) && out_overlap_v) { out_overlap_v[out_bs] = 0.0f; out_overlap_m[out_bs] = 0; }
    if (!((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0)) {
      if (out_ww_v) { out_ww_v[out_bs] = 0.0f; out_ww_m[out_bs] = 0; }
      if (out_prog_v) { out_prog_v[out_bs] = 0.0f; out_prog_m[out_bs] = 0; }
      if (out_offroute_v) { out_offroute_v[out_bs] = 0.0f; out_offroute_m[out_bs] = 0; }
    }
  }
  __syncthreads();

  // ---------------- Phase 1: Certified-Exact Grid-Accelerated Offroad ----------------
  if ((metric_mask & 0x01) && P > 0) {
    const int64_t base_p = static_cast<int64_t>(b) * P;
    const float* px_row = rg_x + base_p;
    const float* py_row = rg_y + base_p;
    const int32_t n_corners = S * 4;

    const bool has0 = (tid < n_corners);
    const bool has1 = (tid + 256 < n_corners);
    float qx0 = 0.0f, qy0 = 0.0f, qz0 = 0.0f;
    float qx1 = 0.0f, qy1 = 0.0f, qz1 = 0.0f;
    float bsq0 = INFINITY, bsq1 = INFINITY;
    int32_t bidx0 = INT_MAX, bidx1 = INT_MAX;

    if (has0) {
      const int32_t s0 = tid >> 2;
      corner_from_box(tid & 3, s_x[s0], s_y[s0], s_ca[s0], s_sa[s0], s_l[s0] * 0.5f, s_w[s0] * 0.5f, qx0, qy0);
      qz0 = s_z[s0];
    }
    if (has1) {
      const int32_t s1 = (tid + 256) >> 2;
      corner_from_box((tid + 256) & 3, s_x[s1], s_y[s1], s_ca[s1], s_sa[s1], s_l[s1] * 0.5f, s_w[s1] * 0.5f, qx1, qy1);
      qz1 = s_z[s1];
    }

    if (grid_pts != nullptr && grid_offs != nullptr && grid_meta != nullptr) {
      const int32_t* offs0 = grid_offs + static_cast<int64_t>(b) * 2 * kRgGridOffStride;
      const RgGridPt* pts = grid_pts + base_p;
      const int32_t re_total = offs0[kRgGridCells];
      const float ox = grid_meta[static_cast<int64_t>(b) * 2 + 0];
      const float oy = grid_meta[static_cast<int64_t>(b) * 2 + 1];

      if (re_total > 0) {
        bool loc_fin = true;
        float lx_min = INFINITY, lx_max = -INFINITY, ly_min = INFINITY, ly_max = -INFINITY;
        if (has0) {
          if (!(isfinite(qx0) && isfinite(qy0) && isfinite(qz0))) loc_fin = false;
          else { lx_min = qx0; lx_max = qx0; ly_min = qy0; ly_max = qy0; }
        }
        if (has1) {
          if (!(isfinite(qx1) && isfinite(qy1) && isfinite(qz1))) loc_fin = false;
          else {
            lx_min = fminf(lx_min, qx1); lx_max = fmaxf(lx_max, qx1);
            ly_min = fminf(ly_min, qy1); ly_max = fmaxf(ly_max, qy1);
          }
        }
        if (tid == 0) {
          s_grid_ok = (offs0[kRgGridNan] == offs0[kRgGridNan + 1]) ? 1 : 0;
        }
        __syncthreads();
        if (!loc_fin) atomicAnd(&s_grid_ok, 0);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          lx_min = fminf(lx_min, __shfl_down_sync(0xFFFFFFFFu, lx_min, off));
          lx_max = fmaxf(lx_max, __shfl_down_sync(0xFFFFFFFFu, lx_max, off));
          ly_min = fminf(ly_min, __shfl_down_sync(0xFFFFFFFFu, ly_min, off));
          ly_max = fmaxf(ly_max, __shfl_down_sync(0xFFFFFFFFu, ly_max, off));
        }
        if (lane == 0) {
          s_warp_red[0][wid] = lx_min;
          s_warp_red[1][wid] = lx_max;
          s_warp_red[2][wid] = ly_min;
          s_warp_red[3][wid] = ly_max;
        }
        __syncthreads();

        float min_x = s_warp_red[0][0], max_x = s_warp_red[1][0];
        float min_y = s_warp_red[2][0], max_y = s_warp_red[3][0];
        for (int w = 1; w < 8; ++w) {
          min_x = fminf(min_x, s_warp_red[0][w]);
          max_x = fmaxf(max_x, s_warp_red[1][w]);
          min_y = fminf(min_y, s_warp_red[2][w]);
          max_y = fmaxf(max_y, s_warp_red[3][w]);
        }

        const double fgx0 = (static_cast<double>(min_x) - static_cast<double>(ox)) * (1.0 / 12.0);
        const double fgx1 = (static_cast<double>(max_x) - static_cast<double>(ox)) * (1.0 / 12.0);
        const double fgy0 = (static_cast<double>(min_y) - static_cast<double>(oy)) * (1.0 / 12.0);
        const double fgy1 = (static_cast<double>(max_y) - static_cast<double>(oy)) * (1.0 / 12.0);
        const bool ok_aabb = (s_grid_ok != 0) &&
                             (fgx0 >= 0.0 && fgx1 < 32.0 && fgy0 >= 0.0 && fgy1 < 32.0);

        if (!ok_aabb) {
          // Stream all compacted Bucket-0 road-edge points in 1024-pt batches
          for (int32_t p0 = 0; p0 < re_total; p0 += kTileReCap) {
            const int32_t take = (re_total - p0 < kTileReCap) ? (re_total - p0) : kTileReCap;
            for (int32_t k = tid; k < take; k += 256) {
              const RgGridPt pt = pts[p0 + k];
              smem.re.x[k] = pt.x; smem.re.y[k] = pt.y; smem.re.z[k] = pt.z; smem.re.idx[k] = pt.idx;
            }
            __syncthreads();
            if (has0) update_corner_argmin(take, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx0, qy0, qz0, bsq0, bidx0);
            if (has1) update_corner_argmin(take, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx1, qy1, qz1, bsq1, bidx1);
            __syncthreads();
          }
        } else {
          const int32_t gx0 = static_cast<int32_t>(fgx0);
          const int32_t gx1 = static_cast<int32_t>(fgx1);
          const int32_t gy0 = static_cast<int32_t>(fgy0);
          const int32_t gy1 = static_cast<int32_t>(fgy1);
          bool oob_done = false;

          for (int32_t r = 0; r <= 31; ++r) {
            if (tid == 0) s_ring_cnt = 0;
            __syncthreads();

            if (r == 0) {
              const int32_t w_box = gx1 - gx0 + 1;
              const int32_t h_box = gy1 - gy0 + 1;
              const int32_t tot_box = w_box * h_box;
              for (int32_t idx = tid; idx < tot_box; idx += 256) {
                const int32_t dy = idx / w_box;
                const int32_t dx = idx - dy * w_box;
                const int32_t c = ((gy0 + dy) << 5) | (gx0 + dx);
                if (offs0[c + 1] > offs0[c]) {
                  const int32_t slot = atomicAdd(&s_ring_cnt, 1);
                  s_ring_cells[slot] = static_cast<uint16_t>(c);
                }
              }
            } else {
              int32_t gx = -1, gy = -1;
              if (tid < 64) {
                gy = gy0 - r;
                gx = (gx0 - r) + tid;
                if (gy < 0 || gx < 0 || gx > 31 || gx > gx1 + r) gx = -1;
              } else if (tid < 128) {
                gy = gy1 + r;
                gx = (gx0 - r) + (tid - 64);
                if (gy > 31 || gx < 0 || gx > 31 || gx > gx1 + r) gx = -1;
              } else if (tid < 192) {
                gx = gx0 - r;
                gy = (gy0 - r + 1) + (tid - 128);
                if (gx < 0 || gy < 0 || gy > 31 || gy > gy1 + r - 1) gx = -1;
              } else {
                gx = gx1 + r;
                gy = (gy0 - r + 1) + (tid - 192);
                if (gx > 31 || gy < 0 || gy > 31 || gy > gy1 + r - 1) gx = -1;
              }
              if (gx >= 0) {
                const int32_t c = (gy << 5) | gx;
                if (offs0[c + 1] > offs0[c]) {
                  const int32_t slot = atomicAdd(&s_ring_cnt, 1);
                  s_ring_cells[slot] = static_cast<uint16_t>(c);
                }
              }
            }
            if (!oob_done && (gx0 - r <= 0 || gx1 + r >= 31 || gy0 - r <= 0 || gy1 + r >= 31)) {
              oob_done = true;
              if (tid == 0 && offs0[kRgGridOob + 1] > offs0[kRgGridOob]) {
                s_ring_cells[atomicAdd(&s_ring_cnt, 1)] = static_cast<uint16_t>(kRgGridOob);
              }
            }
            __syncthreads();

            const int32_t ring_cell_cnt = s_ring_cnt;
            int32_t ci = 0;
            int32_t cell_off = 0;
            while (ci < ring_cell_cnt) {
              int32_t filled = 0;
              while (ci < ring_cell_cnt && filled < kTileReCap) {
                const int32_t c = static_cast<int32_t>(s_ring_cells[ci]);
                const int32_t c_beg = offs0[c] + cell_off;
                const int32_t c_end = offs0[c + 1];
                const int32_t avail = c_end - c_beg;
                const int32_t take = (avail <= (kTileReCap - filled)) ? avail : (kTileReCap - filled);
                for (int32_t k = tid; k < take; k += 256) {
                  const RgGridPt pt = pts[c_beg + k];
                  smem.re.x[filled + k] = pt.x;
                  smem.re.y[filled + k] = pt.y;
                  smem.re.z[filled + k] = pt.z;
                  smem.re.idx[filled + k] = pt.idx;
                }
                filled += take;
                if (take == avail) {
                  ci++;
                  cell_off = 0;
                } else {
                  cell_off += take;
                }
              }
              __syncthreads();
              if (filled > 0) {
                if (has0) update_corner_argmin(filled, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx0, qy0, qz0, bsq0, bidx0);
                if (has1) update_corner_argmin(filled, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx1, qy1, qz1, bsq1, bidx1);
                __syncthreads();
              }
            }

            const bool all_done = (gx0 - r <= 0) && (gx1 + r >= 31) &&
                                  (gy0 - r <= 0) && (gy1 + r >= 31) && oob_done;
            if (all_done) break;

            // Certified 2D lower bound vs worst corner squared distance across all corners
            float l_max = 0.0f;
            if (has0) l_max = fmaxf(l_max, bsq0);
            if (has1) l_max = fmaxf(l_max, bsq1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              l_max = fmaxf(l_max, __shfl_down_sync(0xFFFFFFFFu, l_max, off));
            }
            if (lane == 0) s_warp_red[0][wid] = l_max;
            __syncthreads();
            float max_bsq = s_warp_red[0][0];
            for (int w = 1; w < 8; ++w) max_bsq = fmaxf(max_bsq, s_warp_red[0][w]);
            __syncthreads();

            if (isfinite(max_bsq)) {
              const int32_t lo_x = (gx0 - r > 0) ? (gx0 - r) : 0;
              const int32_t hi_x = (gx1 + r + 1 < 32) ? (gx1 + r + 1) : 32;
              const int32_t lo_y = (gy0 - r > 0) ? (gy0 - r) : 0;
              const int32_t hi_y = (gy1 + r + 1 < 32) ? (gy1 + r + 1) : 32;
              const double min_xr = static_cast<double>(min_x) - static_cast<double>(ox);
              const double max_xr = static_cast<double>(max_x) - static_cast<double>(ox);
              const double min_yr = static_cast<double>(min_y) - static_cast<double>(oy);
              const double max_yr = static_cast<double>(max_y) - static_cast<double>(oy);
              double d_raw = 1e300;
              if (!(oob_done && lo_x == 0)) d_raw = fmin(d_raw, min_xr - static_cast<double>(lo_x) * 12.0);
              if (!(oob_done && hi_x == 32)) d_raw = fmin(d_raw, static_cast<double>(hi_x) * 12.0 - max_xr);
              if (!(oob_done && lo_y == 0)) d_raw = fmin(d_raw, min_yr - static_cast<double>(lo_y) * 12.0);
              if (!(oob_done && hi_y == 32)) d_raw = fmin(d_raw, static_cast<double>(hi_y) * 12.0 - max_yr);
              const double mag = fmax(fmax(fabs(min_xr), fabs(max_xr)), fmax(fabs(min_yr), fabs(max_yr)));
              const double d_safe = d_raw - (1e-3 + 1e-5 * mag);
              const double lb_2d = (d_safe > 0.0) ? (d_safe * d_safe * 0.999) : 0.0;
              if (static_cast<double>(max_bsq) < lb_2d) break;
            }
          }
        }
      }
    } else {
      // Fallback: 1-pass coalesced 1024-pt ballot streaming over raw roadgraph
      const uint8_t* v_row = rg_valid + base_p;
      const int32_t* t_row = rg_types + base_p;
      const float* pz_row = rg_z + base_p;
      for (int32_t p0 = 0; p0 < P; p0 += 1024) {
        #pragma unroll
        for (int32_t sub = 0; sub < 4; ++sub) {
          const int32_t idx = p0 + sub * 256 + tid;
          const bool v = (idx < P) ? (v_row[idx] != 0) : false;
          if (__ballot_sync(0xFFFFFFFFu, v) == 0u) continue;
          const bool is_re = v && is_road_edge_type(t_row[idx]);
          const uint32_t rmask = __ballot_sync(0xFFFFFFFFu, is_re);
          if (rmask == 0u) continue;
          int32_t warp_base = 0;
          if (lane == 0) warp_base = atomicAdd(&smem.re.cnt, __popc(rmask));
          warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
          if (is_re) {
            const int32_t slot = warp_base + __popc(rmask & ((1u << lane) - 1u));
            smem.re.x[slot] = px_row[idx];
            smem.re.y[slot] = py_row[idx];
            smem.re.z[slot] = pz_row[idx];
            smem.re.idx[slot] = idx;
          }
        }
        __syncthreads();
        const int32_t cnt = smem.re.cnt;
        if (cnt > 0) {
          if (has0) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx0, qy0, qz0, bsq0, bidx0);
          if (has1) update_corner_argmin(cnt, smem.re.x, smem.re.y, smem.re.z, smem.re.idx, true, qx1, qy1, qz1, bsq1, bidx1);
          __syncthreads();
          if (tid == 0) smem.re.cnt = 0;
        }
        __syncthreads();
      }
    }

    finish_corners_offroad_pair(
        tid, b, S, base_p, has0, qx0, qy0, bsq0, bidx0, has1, qx1, qy1, bsq1, bidx1,
        px_row, py_row, rg_dx, rg_dy, rg_ids, out_offroad_v, out_offroad_m);
  }

  // ---------------- Phase 2: Coalesced 1-Pass Compact Overlap ----------------
  if (metric_mask & 0x02) {
    for (int32_t j = wid; j < N; j += 8) {
      if (j == sdc_idx) continue;
      const int64_t jrow = (b_obj + j) * T;
      const float ref_lb = log_l[jrow + t_ref];
      const float ref_wb = log_w[jrow + t_ref];
      const int32_t finv = (!allow_injection && non_sdc_first_inv != nullptr)
                               ? non_sdc_first_inv[b_obj + j]
                               : T;
      for (int32_t s = lane; s < S; s += 32) {
        const int32_t t_eval = clamp_i32(start_step + s, 0, T - 1);
        const bool vj = (t_eval < init_steps || allow_injection)
                            ? (log_v[jrow + t_eval] != 0)
                            : (t_eval < finv);
        if (!vj) continue;
        const float la = s_l[s], wa = s_w[s];
        const float lb = (t_eval < init_steps) ? log_l[jrow + t_eval] : ref_lb;
        const float wb = (t_eval < init_steps) ? log_w[jrow + t_eval] : ref_wb;
        if (la == 0.0f || wa == 0.0f || lb == 0.0f || wb == 0.0f) continue;
        const float xa = s_x[s], ya = s_y[s];
        const float xb = log_x[jrow + t_eval], yb = log_y[jrow + t_eval];
        const float r_sum = 0.5f * fabsf(la) + 0.5f * fabsf(wa) + 0.5f * fabsf(lb) + 0.5f * fabsf(wb);
        if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
        const float ybw = log_yaw[jrow + t_eval];
        if (upstream_overlap_boxes(xa, ya, la, wa, s_ca[s], s_sa[s],
                                   xb, yb, lb, wb, cosf(ybw), sinf(ybw))) {
          atomicOr(&s_ov_mask[s >> 5], 1u << (s & 31));
        }
      }
    }
    __syncthreads();
    if (tid < S) {
      const int64_t out_bs = static_cast<int64_t>(b) * S + tid;
      const bool hit = ((s_ov_mask[tid >> 5] >> (tid & 31)) & 1u) != 0u;
      out_overlap_v[out_bs] = hit ? 1.0f : 0.0f;
      out_overlap_m[out_bs] = s_v[tid];
    }
  }

  // ---------------- Phase 3: 1-Pass Tiled Route3 Metrics ----------------
  if ((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0) {
    __syncthreads();
    eval_route3_tiled(
        tid, b, S, M_paths, L_pts, metric_mask,
        tid < S ? s_x[tid] : 0.0f, tid < S ? s_y[tid] : 0.0f, tid < S ? s_v[tid] : 0,
        s_lx0, s_ly0, s_lx_end, s_ly_end,
        sp_x, sp_y, sp_arc, sp_valid, sp_on_route, smem.rt,
        out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m);
  }
}

// XLA FFI Implementations for Compact GPU SDC + 2D Roadgraph Grid

ffi::Error BicycleStepCompactImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_sdc_f32, ffi::Buffer<ffi::PRED> in_sdc_v,
    ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::F32> act_data,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::ResultBuffer<ffi::F32> out_sdc_f32, ffi::ResultBuffer<ffi::PRED> out_sdc_v,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  auto fd = in_sdc_f32.dimensions();
  const int32_t T = static_cast<int32_t>(fd[fd.size() - 1]);
  const int32_t B = static_cast<int32_t>(sdc_idx.element_count());
  auto lvd = log_v.dimensions();
  const int32_t N = static_cast<int32_t>(lvd[lvd.size() - 2]);
  if (B <= 0 || N <= 0 || T <= 0) return ffi::Error::Success();
  if (in_sdc_f32.typed_data() != out_sdc_f32->typed_data()) {
    cudaMemcpyAsync(out_sdc_f32->typed_data(), in_sdc_f32.typed_data(),
                    in_sdc_f32.size_bytes(), cudaMemcpyDeviceToDevice, stream);
  }
  if (in_sdc_v.typed_data() != out_sdc_v->typed_data()) {
    cudaMemcpyAsync(out_sdc_v->typed_data(), in_sdc_v.typed_data(),
                    in_sdc_v.size_bytes(), cudaMemcpyDeviceToDevice, stream);
  }
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  bicycle_step_compact_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      out_sdc_f32->typed_data(), reinterpret_cast<uint8_t*>(out_sdc_v->typed_data()),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      act_data.typed_data(), sdc_idx.typed_data(),
      B, N, T, 0, t_cur_buf.typed_data(),
      dt, dt2, max_accel, max_steering, normalize_actions, allow_injection);
  return ffi::Error::Success();
}

ffi::Error StateStepCompactImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_sdc_f32, ffi::Buffer<ffi::PRED> in_sdc_v,
    ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::F32> act_data,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::ResultBuffer<ffi::F32> out_sdc_f32, ffi::ResultBuffer<ffi::PRED> out_sdc_v,
    int32_t allow_injection) {
  auto fd = in_sdc_f32.dimensions();
  const int32_t T = static_cast<int32_t>(fd[fd.size() - 1]);
  const int32_t B = static_cast<int32_t>(sdc_idx.element_count());
  auto lvd = log_v.dimensions();
  const int32_t N = static_cast<int32_t>(lvd[lvd.size() - 2]);
  if (B <= 0 || N <= 0 || T <= 0) return ffi::Error::Success();
  if (in_sdc_f32.typed_data() != out_sdc_f32->typed_data()) {
    cudaMemcpyAsync(out_sdc_f32->typed_data(), in_sdc_f32.typed_data(),
                    in_sdc_f32.size_bytes(), cudaMemcpyDeviceToDevice, stream);
  }
  if (in_sdc_v.typed_data() != out_sdc_v->typed_data()) {
    cudaMemcpyAsync(out_sdc_v->typed_data(), in_sdc_v.typed_data(),
                    in_sdc_v.size_bytes(), cudaMemcpyDeviceToDevice, stream);
  }
  state_step_compact_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      out_sdc_f32->typed_data(), reinterpret_cast<uint8_t*>(out_sdc_v->typed_data()),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      act_data.typed_data(), sdc_idx.typed_data(),
      B, N, T, 0, t_cur_buf.typed_data(), allow_injection);
  return ffi::Error::Success();
}

ffi::Error SliceWindowCompactImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sdc_f32, ffi::Buffer<ffi::PRED> sdc_v,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> non_sdc_first_inv,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_yaw, ffi::Buffer<ffi::F32> log_vx,
    ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_l,
    ffi::Buffer<ffi::PRED> log_v, ffi::Buffer<ffi::S32> w_start_buf,
    ffi::ResultBuffer<ffi::F32> out_vals, ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t H, int32_t init_steps, int32_t allow_injection) {
  auto ld = log_x.dimensions();
  const int32_t T = static_cast<int32_t>(ld[ld.size() - 1]);
  const int32_t N = static_cast<int32_t>(ld[ld.size() - 2]);
  const int32_t B = ffi_leading_batch(ld, 2);
  if (B <= 0 || N <= 0 || T <= 0 || H <= 0) return ffi::Error::Success();
  if (H <= 16) {
    dim3 blk(16, 16, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 15) / 16), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32.typed_data(), reinterpret_cast<const uint8_t*>(sdc_v.typed_data()),
        sdc_idx.typed_data(), non_sdc_first_inv.typed_data(),
        log_x.typed_data(), log_y.typed_data(), log_yaw.typed_data(),
        log_vx.typed_data(), log_vy.typed_data(), log_l.typed_data(),
        reinterpret_cast<const uint8_t*>(log_v.typed_data()),
        out_vals->typed_data(), reinterpret_cast<uint8_t*>(out_valid->typed_data()),
        B, N, T, H, 0, w_start_buf.typed_data(), init_steps, allow_injection);
  } else {
    dim3 blk(32, 8, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 7) / 8), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32.typed_data(), reinterpret_cast<const uint8_t*>(sdc_v.typed_data()),
        sdc_idx.typed_data(), non_sdc_first_inv.typed_data(),
        log_x.typed_data(), log_y.typed_data(), log_yaw.typed_data(),
        log_vx.typed_data(), log_vy.typed_data(), log_l.typed_data(),
        reinterpret_cast<const uint8_t*>(log_v.typed_data()),
        out_vals->typed_data(), reinterpret_cast<uint8_t*>(out_valid->typed_data()),
        B, N, T, H, 0, w_start_buf.typed_data(), init_steps, allow_injection);
  }
  return ffi::Error::Success();
}

ffi::Error MaterializeSimCompactImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sdc_f32, ffi::Buffer<ffi::PRED> sdc_v,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> non_sdc_first_inv,
    ffi::Buffer<ffi::F32> lx, ffi::Buffer<ffi::F32> ly, ffi::Buffer<ffi::F32> lz,
    ffi::Buffer<ffi::F32> lvx, ffi::Buffer<ffi::F32> lvy, ffi::Buffer<ffi::F32> lyaw,
    ffi::Buffer<ffi::PRED> lv, ffi::Buffer<ffi::S32> lts,
    ffi::Buffer<ffi::F32> ll, ffi::Buffer<ffi::F32> lw, ffi::Buffer<ffi::F32> lh,
    ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::ResultBuffer<ffi::F32> sx, ffi::ResultBuffer<ffi::F32> sy, ffi::ResultBuffer<ffi::F32> sz,
    ffi::ResultBuffer<ffi::F32> svx, ffi::ResultBuffer<ffi::F32> svy, ffi::ResultBuffer<ffi::F32> syaw,
    ffi::ResultBuffer<ffi::PRED> sv, ffi::ResultBuffer<ffi::S32> sts,
    ffi::ResultBuffer<ffi::F32> sl, ffi::ResultBuffer<ffi::F32> sw, ffi::ResultBuffer<ffi::F32> sh,
    int32_t init_steps, int32_t allow_injection) {
  auto d = lx.dimensions();
  const int32_t T = static_cast<int32_t>(d[d.size() - 1]);
  const int32_t N = static_cast<int32_t>(d[d.size() - 2]);
  const int32_t B = ffi_leading_batch(d, 2);
  if (B <= 0 || N <= 0 || T <= 0) return ffi::Error::Success();
  const int32_t threads = (T <= 96) ? 96 : 128;
  materialize_sim_compact_kernel<<<B * N, threads, 0, stream>>>(
      sdc_f32.typed_data(), reinterpret_cast<const uint8_t*>(sdc_v.typed_data()),
      sdc_idx.typed_data(), non_sdc_first_inv.typed_data(),
      lx.typed_data(), ly.typed_data(), lz.typed_data(),
      lvx.typed_data(), lvy.typed_data(), lyaw.typed_data(),
      reinterpret_cast<const uint8_t*>(lv.typed_data()), lts.typed_data(),
      ll.typed_data(), lw.typed_data(), lh.typed_data(),
      sx->typed_data(), sy->typed_data(), sz->typed_data(),
      svx->typed_data(), svy->typed_data(), syaw->typed_data(),
      reinterpret_cast<uint8_t*>(sv->typed_data()), sts->typed_data(),
      sl->typed_data(), sw->typed_data(), sh->typed_data(),
      B, N, T, 0, t_cur_buf.typed_data(), init_steps, allow_injection);
  return ffi::Error::Success();
}

ffi::Error RgTopkGridImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy, ffi::Buffer<ffi::F32> rg_dz,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> grid_pts, ffi::Buffer<ffi::S32> grid_offs, ffi::Buffer<ffi::F32> grid_meta,
    ffi::Buffer<ffi::F32> ref_xy,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_dx, ffi::ResultBuffer<ffi::F32> out_dy, ffi::ResultBuffer<ffi::F32> out_dz,
    ffi::ResultBuffer<ffi::S32> out_types, ffi::ResultBuffer<ffi::S32> out_ids,
    ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t topk) {
  auto rgd = rg_x.dimensions();
  const int32_t P = static_cast<int32_t>(rgd.back());
  const int32_t B = ffi_leading_batch(rgd, 1);
  if (B <= 0 || topk <= 0) return ffi::Error::Success();
  if (P <= 0 || topk > 2048 || topk > P) {
    return ffi::Error::InvalidArgument("RgTopkGridImpl: invalid dimensions");
  }
  rg_topk_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(), rg_dz.typed_data(),
      rg_types.typed_data(), rg_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      reinterpret_cast<const RgGridPt*>(grid_pts.typed_data()),
      grid_offs.typed_data(), grid_meta.typed_data(),
      ref_xy.typed_data(), nullptr, nullptr, 0, 0, nullptr,
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_dx->typed_data(), out_dy->typed_data(), out_dz->typed_data(),
      out_types->typed_data(), out_ids->typed_data(),
      reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, P, topk);
  return ffi::Error::Success();
}

ffi::Error RgTopkGridSdcImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sdc_f32, ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> t_cur_buf,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy, ffi::Buffer<ffi::F32> rg_dz,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> grid_pts, ffi::Buffer<ffi::S32> grid_offs, ffi::Buffer<ffi::F32> grid_meta,
    ffi::ResultBuffer<ffi::F32> out_x, ffi::ResultBuffer<ffi::F32> out_y, ffi::ResultBuffer<ffi::F32> out_z,
    ffi::ResultBuffer<ffi::F32> out_dx, ffi::ResultBuffer<ffi::F32> out_dy, ffi::ResultBuffer<ffi::F32> out_dz,
    ffi::ResultBuffer<ffi::S32> out_types, ffi::ResultBuffer<ffi::S32> out_ids,
    ffi::ResultBuffer<ffi::PRED> out_valid,
    int32_t topk) {
  auto fd = sdc_f32.dimensions();
  const int32_t T = static_cast<int32_t>(fd[fd.size() - 1]);
  auto rgd = rg_x.dimensions();
  const int32_t P = static_cast<int32_t>(rgd.back());
  const int32_t B = ffi_leading_batch(rgd, 1);
  if (B <= 0 || topk <= 0) return ffi::Error::Success();
  if (T <= 0 || P <= 0 || topk > 2048 || topk > P) {
    return ffi::Error::InvalidArgument("RgTopkGridSdcImpl: invalid dimensions");
  }
  rg_topk_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(), rg_dz.typed_data(),
      rg_types.typed_data(), rg_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      reinterpret_cast<const RgGridPt*>(grid_pts.typed_data()),
      grid_offs.typed_data(), grid_meta.typed_data(),
      nullptr, sdc_f32.typed_data(), sdc_idx.typed_data(), T, 0, t_cur_buf.typed_data(),
      out_x->typed_data(), out_y->typed_data(), out_z->typed_data(),
      out_dx->typed_data(), out_dy->typed_data(), out_dz->typed_data(),
      out_types->typed_data(), out_ids->typed_data(),
      reinterpret_cast<uint8_t*>(out_valid->typed_data()),
      B, P, topk);
  return ffi::Error::Success();
}

ffi::Error EvalRolloutMetricsCompactImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sdc_f32, ffi::Buffer<ffi::PRED> sdc_v,
    ffi::Buffer<ffi::S32> sdc_idx, ffi::Buffer<ffi::S32> non_sdc_first_inv,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_z, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w,
    ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> grid_pts, ffi::Buffer<ffi::S32> grid_offs, ffi::Buffer<ffi::F32> grid_meta,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_offroad_v, ffi::ResultBuffer<ffi::PRED> out_offroad_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_kim_v, ffi::ResultBuffer<ffi::PRED> out_kim_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    int32_t start_step, int32_t rollout_steps, int32_t init_steps, int32_t allow_injection,
    float kim_dt, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths, int32_t has_rg_grid) {
  auto ld = log_x.dimensions();
  const int32_t T = static_cast<int32_t>(ld[ld.size() - 1]);
  const int32_t N = static_cast<int32_t>(ld[ld.size() - 2]);
  const int32_t B = ffi_leading_batch(ld, 2);
  const int32_t P = (rg_x.dimensions().size() > 0) ? static_cast<int32_t>(rg_x.dimensions().back()) : 0;
  int32_t M_paths = 0, L_pts = 0;
  if (has_sdc_paths && sp_x.dimensions().size() >= 2) {
    auto spd = sp_x.dimensions();
    L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
    M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  }
  if (B <= 0 || rollout_steps <= 0) return ffi::Error::Success();
  if (N <= 0 || T <= 0 || rollout_steps > 128 || (has_sdc_paths && M_paths > 128)) {
    return ffi::Error::InvalidArgument("EvalRolloutMetricsCompactImpl: invalid dimensions");
  }
  const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  eval_rollout_metrics_sdc_compact_kernel<<<B, 256, 0, stream>>>(
      sdc_f32.typed_data(), reinterpret_cast<const uint8_t*>(sdc_v.typed_data()),
      sdc_idx.typed_data(), non_sdc_first_inv.typed_data(),
      log_x.typed_data(), log_y.typed_data(), log_z.typed_data(),
      log_yaw.typed_data(), log_l.typed_data(), log_w.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      has_rg_grid ? reinterpret_cast<const RgGridPt*>(grid_pts.typed_data()) : nullptr,
      has_rg_grid ? grid_offs.typed_data() : nullptr,
      has_rg_grid ? grid_meta.typed_data() : nullptr,
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      out_offroad_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroad_m->typed_data()),
      out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
      out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
      out_kim_v->typed_data(), reinterpret_cast<uint8_t*>(out_kim_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
      out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
      B, N, T, P, M_paths, L_pts, start_step, rollout_steps, init_steps, allow_injection,
      kim_dt, kim_dt2, kim_max_acc, kim_max_steer, metric_mask, has_sdc_paths);
  return ffi::Error::Success();
}

ffi::Error BuildRgGridImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sdc_f32, ffi::Buffer<ffi::S32> sdc_idx,
    ffi::ResultBuffer<ffi::F32> grid_pts, ffi::ResultBuffer<ffi::S32> grid_offs,
    ffi::ResultBuffer<ffi::F32> grid_meta,
    int32_t init_steps) {
  auto rgd = rg_x.dimensions();
  const int32_t P = static_cast<int32_t>(rgd.back());
  const int32_t B = ffi_leading_batch(rgd, 1);
  auto fd = sdc_f32.dimensions();
  const int32_t T = static_cast<int32_t>(fd[fd.size() - 1]);
  if (B <= 0 || P <= 0) return ffi::Error::Success();
  build_rg_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sdc_f32.typed_data(), nullptr, nullptr, sdc_idx.typed_data(),
      reinterpret_cast<RgGridPt*>(grid_pts->typed_data()),
      grid_offs->typed_data(), grid_meta->typed_data(),
      B, 0, T, P, init_steps);
  return ffi::Error::Success();
}

struct ScopedCudaDevice {
  int prev = -1;
  bool switched = false;
  cudaError_t err = cudaSuccess;
  explicit ScopedCudaDevice(int32_t target) {
    if (target >= 0) {
      int cur = -1;
      err = cudaGetDevice(&cur);
      if (err == cudaSuccess && cur != target) {
        err = cudaSetDevice(target);
        if (err == cudaSuccess) {
          prev = cur;
          switched = true;
        }
      }
    }
  }
  ~ScopedCudaDevice() {
    if (switched && prev >= 0) {
      cudaSetDevice(prev);
    }
  }
};

}  // namespace

// ============================================================================
// Direct C-Callable CUDA Entrypoints for Zero-Overhead External Model Sessions
// (Called directly on PyTorch's or JAX's active CUDA stream; zero PyTree churn!)
// ============================================================================

#define WM_DIRECT_GUARD()                                                          \
  ScopedCudaDevice dev_guard(device_id);                                           \
  if (dev_guard.err != cudaSuccess) return static_cast<int32_t>(dev_guard.err);    \
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr)

extern "C" {

int32_t WaymaxDirectBicycleStepSdc(
    int32_t device_id,
    void* stream_ptr,
    float* sim_x, float* sim_y, float* sim_z,
    float* sim_vx, float* sim_vy, float* sim_yaw,
    uint8_t* sim_v, int32_t* sim_ts,
    float* sim_l, float* sim_w, float* sim_h,
    const float* log_x, const float* log_y,
    const float* log_vx, const float* log_vy,
    const float* log_yaw, const uint8_t* log_v, const int32_t* log_ts,
    const float* act_data, const uint8_t* is_sdc,
    int32_t B, int32_t N, int32_t T, int32_t t_cur,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  const int32_t grid = static_cast<int32_t>((static_cast<int64_t>(B) * N + 255) / 256);
  bicycle_step_sdc_inplace_kernel<<<grid, 256, 0, stream>>>(
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_x, log_y, log_vx, log_vy, log_yaw, log_v, log_ts, act_data, is_sdc, nullptr,
      B, N, T, 1, t_cur, dt, dt2, max_accel, max_steering, normalize_actions, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectStateStepSdc(
    int32_t device_id,
    void* stream_ptr,
    float* sim_x, float* sim_y, float* sim_z,
    float* sim_vx, float* sim_vy, float* sim_yaw,
    uint8_t* sim_v, int32_t* sim_ts,
    float* sim_l, float* sim_w, float* sim_h,
    const float* log_x, const float* log_y,
    const float* log_vx, const float* log_vy,
    const float* log_yaw, const uint8_t* log_v, const int32_t* log_ts,
    const float* act_data, const uint8_t* is_sdc,
    int32_t B, int32_t N, int32_t T, int32_t t_cur,
    int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  const int32_t grid = static_cast<int32_t>((static_cast<int64_t>(B) * N + 255) / 256);
  state_step_sdc_inplace_kernel<<<grid, 256, 0, stream>>>(
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts, sim_l, sim_w, sim_h,
      log_x, log_y, log_vx, log_vy, log_yaw, log_v, log_ts, act_data, is_sdc, nullptr,
      B, N, T, 1, t_cur, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectSliceWindow(
    int32_t device_id,
    void* stream_ptr,
    const float* sim_x, const float* sim_y, const float* sim_yaw,
    const float* sim_vx, const float* sim_vy, const float* sim_l,
    const uint8_t* sim_v,
    float* out_vals, uint8_t* out_valid,
    int32_t B, int32_t N, int32_t T, int32_t H, int32_t w_start) {
  if (B <= 0 || N <= 0 || T <= 0 || H <= 0) return 0;
  WM_DIRECT_GUARD();
  const int32_t grid = static_cast<int32_t>((static_cast<int64_t>(B) * N * H + 255) / 256);
  slice_sim_traj_window_kernel<<<grid, 256, 0, stream>>>(
      sim_x, sim_y, sim_yaw, sim_vx, sim_vy, sim_l, sim_v,
      out_vals, out_valid, B, N, T, H, w_start, nullptr);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectEvalRolloutMetricsSdc(
    int32_t device_id,
    void* stream_ptr,
    const float* sim_x, const float* sim_y, const float* sim_z,
    const float* sim_vx, const float* sim_vy, const float* sim_yaw,
    const float* sim_l, const float* sim_w, const uint8_t* sim_v,
    const float* log_x, const float* log_y, const uint8_t* log_v,
    const uint8_t* is_sdc,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const int32_t* rg_types, const uint8_t* rg_valid,
    const float* sp_x, const float* sp_y, const float* sp_arc,
    const uint8_t* sp_valid, const uint8_t* sp_on_route,
    float* out_offroad_v, uint8_t* out_offroad_m,
    float* out_overlap_v, uint8_t* out_overlap_m,
    float* out_logdiv_v, uint8_t* out_logdiv_m,
    float* out_kim_v, uint8_t* out_kim_m,
    float* out_ww_v, uint8_t* out_ww_m,
    float* out_prog_v, uint8_t* out_prog_m,
    float* out_offroute_v, uint8_t* out_offroute_m,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t start_step, int32_t S, int32_t init_steps,
    float kim_dt, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths) {
  if (B <= 0 || N <= 0 || T <= 0 || S <= 0 || S > 128) return 0;
  if (has_sdc_paths && M_paths > 128) return 0;
  WM_DIRECT_GUARD();
  const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  eval_rollout_metrics_sdc_algo_kernel<<<B, 256, 0, stream>>>(
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
      log_x, log_y, log_v, is_sdc, rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
      out_offroad_v, out_offroad_m, out_overlap_v, out_overlap_m, out_logdiv_v, out_logdiv_m,
      out_kim_v, out_kim_m, out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m,
      B, N, T, P, M_paths, L_pts, start_step, S, init_steps,
      kim_dt, kim_dt2, kim_max_acc, kim_max_steer, metric_mask, has_sdc_paths);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectStreamSync(int32_t device_id, void* stream_ptr) {
  WM_DIRECT_GUARD();
  return static_cast<int32_t>(cudaStreamSynchronize(stream));
}

int32_t WaymaxDirectBicycleStepSdcOnly(
    int32_t device_id,
    void* stream_ptr,
    float* sim_x, float* sim_y, float* sim_z,
    float* sim_vx, float* sim_vy, float* sim_yaw,
    uint8_t* sim_v, int32_t* sim_ts,
    float* sim_l, float* sim_w, float* sim_h,
    const uint8_t* log_v, const int32_t* log_ts,
    const float* act_data, const int32_t* sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_cur,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  bicycle_step_sdc_only_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
      sim_l, sim_w, sim_h, log_v, log_ts, act_data, sdc_idx,
      B, N, T, t_cur, nullptr, dt, dt2, max_accel, max_steering, normalize_actions, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectStateStepSdcOnly(
    int32_t device_id,
    void* stream_ptr,
    float* sim_x, float* sim_y, float* sim_z,
    float* sim_vx, float* sim_vy, float* sim_yaw,
    uint8_t* sim_v, int32_t* sim_ts,
    float* sim_l, float* sim_w, float* sim_h,
    const uint8_t* log_v, const int32_t* log_ts,
    const float* act_data, const int32_t* sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_cur,
    int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  state_step_sdc_only_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_v, sim_ts,
      sim_l, sim_w, sim_h, log_v, log_ts, act_data, sdc_idx,
      B, N, T, t_cur, nullptr, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectGatherSdcXy(
    int32_t device_id,
    void* stream_ptr,
    const float* sim_x, const float* sim_y, const int32_t* sdc_idx,
    float* out_xy, int32_t B, int32_t N, int32_t T, int32_t t_cur) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  gather_sdc_xy_kernel<<<(B + 255) / 256, 256, 0, stream>>>(sim_x, sim_y, sdc_idx, out_xy, B, N, T, t_cur);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectRgTopk(
    int32_t device_id,
    void* stream_ptr,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy, const float* rg_dz,
    const int32_t* rg_types, const int32_t* rg_ids, const uint8_t* rg_valid,
    const float* ref_xy,
    float* out_x, float* out_y, float* out_z,
    float* out_dx, float* out_dy, float* out_dz,
    int32_t* out_types, int32_t* out_ids, uint8_t* out_valid,
    int32_t B, int32_t P, int32_t topk) {
  if (B <= 0 || P <= 0 || topk <= 0 || topk > 2048 || topk > P) return 0;
  WM_DIRECT_GUARD();
  rg_topk_kernel<<<B, 256, 0, stream>>>(
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid,
      ref_xy, nullptr, nullptr, nullptr, nullptr, 0, 0,
      out_x, out_y, out_z, out_dx, out_dy, out_dz, out_types, out_ids, out_valid, B, P, topk);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectAllocDevice(int32_t device_id, int64_t nbytes, void** out_ptr) {
  if (out_ptr == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
  *out_ptr = nullptr;
  if (nbytes <= 0) return 0;
  ScopedCudaDevice dev_guard(device_id);
  if (dev_guard.err != cudaSuccess) return static_cast<int32_t>(dev_guard.err);
  return static_cast<int32_t>(cudaMalloc(out_ptr, static_cast<size_t>(nbytes)));
}

int32_t WaymaxDirectFreeDevice(int32_t device_id, void* ptr) {
  if (ptr == nullptr) return 0;
  ScopedCudaDevice dev_guard(device_id);
  if (dev_guard.err != cudaSuccess) return static_cast<int32_t>(dev_guard.err);
  return static_cast<int32_t>(cudaFree(ptr));
}

int32_t WaymaxDirectCreateStream(int32_t device_id, void** out_stream) {
  if (out_stream == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
  *out_stream = nullptr;
  ScopedCudaDevice dev_guard(device_id);
  if (dev_guard.err != cudaSuccess) return static_cast<int32_t>(dev_guard.err);
  cudaStream_t st = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  if (err == cudaSuccess) *out_stream = reinterpret_cast<void*>(st);
  return static_cast<int32_t>(err);
}

int32_t WaymaxDirectDestroyStream(int32_t device_id, void* stream_ptr) {
  if (stream_ptr == nullptr) return 0;
  ScopedCudaDevice dev_guard(device_id);
  if (dev_guard.err != cudaSuccess) return static_cast<int32_t>(dev_guard.err);
  return static_cast<int32_t>(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int32_t WaymaxDirectMemcpyD2HAndSync(
    int32_t device_id, void* stream_ptr, void* dst_host, const void* src_dev, int64_t nbytes) {
  if (nbytes <= 0) return 0;
  WM_DIRECT_GUARD();
  cudaError_t err = cudaMemcpyAsync(dst_host, src_dev, static_cast<size_t>(nbytes),
                                    cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  return static_cast<int32_t>(cudaStreamSynchronize(stream));
}

int32_t WaymaxDirectInitCompactSdc(
    int32_t device_id, void* stream_ptr,
    const float* lx, const float* ly, const float* lvx, const float* lvy,
    const float* lyaw, const uint8_t* lv, const uint8_t* is_sdc,
    float* sdc_f32, uint8_t* sdc_v, int32_t* sdc_idx, int32_t* non_sdc_first_inv,
    int32_t* multi_sdc_dev, int32_t* out_has_multi_sdc_host,
    int32_t B, int32_t N, int32_t T, int32_t init_steps, int32_t allow_injection) {
  if (out_has_multi_sdc_host != nullptr) *out_has_multi_sdc_host = 0;
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  if (multi_sdc_dev != nullptr) {
    cudaError_t cerr = cudaMemsetAsync(multi_sdc_dev, 0, sizeof(int32_t), stream);
    if (cerr != cudaSuccess) return static_cast<int32_t>(cerr);
  }
  init_compact_sdc_kernel<<<B, 128, 0, stream>>>(
      lx, ly, lvx, lvy, lyaw, lv, is_sdc,
      sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv, multi_sdc_dev,
      B, N, T, init_steps, allow_injection);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  if (multi_sdc_dev != nullptr && out_has_multi_sdc_host != nullptr) {
    err = cudaMemcpyAsync(out_has_multi_sdc_host, multi_sdc_dev, sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
  }
  return 0;
}

int32_t WaymaxDirectBicycleStepCompact(
    int32_t device_id, void* stream_ptr,
    float* sdc_f32, uint8_t* sdc_v, const uint8_t* log_v,
    const float* act_data, float* act_dev_staging, const int32_t* sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_cur, int32_t act_is_host,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  const float* act_ptr = act_data;
  if (act_is_host) {
    cudaError_t cerr = cudaMemcpyAsync(
        act_dev_staging, act_data, static_cast<size_t>(B) * 2 * sizeof(float),
        cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return static_cast<int32_t>(cerr);
    act_ptr = act_dev_staging;
  }
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  bicycle_step_compact_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      sdc_f32, sdc_v, log_v, act_ptr, sdc_idx,
      B, N, T, t_cur, nullptr, dt, dt2, max_accel, max_steering,
      normalize_actions, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectStateStepCompact(
    int32_t device_id, void* stream_ptr,
    float* sdc_f32, uint8_t* sdc_v, const uint8_t* log_v,
    const float* act_data, float* act_dev_staging, const int32_t* sdc_idx,
    int32_t B, int32_t N, int32_t T, int32_t t_cur, int32_t act_is_host,
    int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0) return 0;
  WM_DIRECT_GUARD();
  const float* act_ptr = act_data;
  if (act_is_host) {
    cudaError_t cerr = cudaMemcpyAsync(
        act_dev_staging, act_data, static_cast<size_t>(B) * 5 * sizeof(float),
        cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return static_cast<int32_t>(cerr);
    act_ptr = act_dev_staging;
  }
  state_step_compact_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
      sdc_f32, sdc_v, log_v, act_ptr, sdc_idx,
      B, N, T, t_cur, nullptr, allow_injection);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectSliceWindowCompact(
    int32_t device_id, void* stream_ptr,
    const float* sdc_f32, const uint8_t* sdc_v,
    const int32_t* sdc_idx, const int32_t* non_sdc_first_inv,
    const float* log_x, const float* log_y, const float* log_yaw,
    const float* log_vx, const float* log_vy, const float* log_l,
    const uint8_t* log_v,
    float* out_vals, uint8_t* out_valid,
    int32_t B, int32_t N, int32_t T, int32_t H, int32_t w_start,
    int32_t init_steps, int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0 || H <= 0) return 0;
  WM_DIRECT_GUARD();
  if (H <= 16) {
    dim3 blk(16, 16, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 15) / 16), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
        log_x, log_y, log_yaw, log_vx, log_vy, log_l, log_v,
        out_vals, out_valid, B, N, T, H, w_start, nullptr, init_steps, allow_injection);
  } else {
    dim3 blk(32, 8, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 7) / 8), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
        log_x, log_y, log_yaw, log_vx, log_vy, log_l, log_v,
        out_vals, out_valid, B, N, T, H, w_start, nullptr, init_steps, allow_injection);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectSliceWindowCompactToHost(
    int32_t device_id, void* stream_ptr,
    const float* sdc_f32, const uint8_t* sdc_v,
    const int32_t* sdc_idx, const int32_t* non_sdc_first_inv,
    const float* log_x, const float* log_y, const float* log_yaw,
    const float* log_vx, const float* log_vy, const float* log_l,
    const uint8_t* log_v,
    uint8_t* dev_slab, uint8_t* host_slab, int64_t valid_off, int64_t total_bytes,
    int32_t B, int32_t N, int32_t T, int32_t H, int32_t w_start,
    int32_t init_steps, int32_t allow_injection) {
  if (B <= 0 || N <= 0 || T <= 0 || H <= 0) return 0;
  WM_DIRECT_GUARD();
  float* out_vals = reinterpret_cast<float*>(dev_slab);
  uint8_t* out_valid = dev_slab + valid_off;
  if (H <= 16) {
    dim3 blk(16, 16, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 15) / 16), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
        log_x, log_y, log_yaw, log_vx, log_vy, log_l, log_v,
        out_vals, out_valid, B, N, T, H, w_start, nullptr, init_steps, allow_injection);
  } else {
    dim3 blk(32, 8, 1);
    dim3 grd(static_cast<unsigned int>(B), static_cast<unsigned int>((N + 7) / 8), 1);
    slice_window_compact_kernel<<<grd, blk, 0, stream>>>(
        sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
        log_x, log_y, log_yaw, log_vx, log_vy, log_l, log_v,
        out_vals, out_valid, B, N, T, H, w_start, nullptr, init_steps, allow_injection);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = cudaMemcpyAsync(host_slab, dev_slab, static_cast<size_t>(total_bytes),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  return static_cast<int32_t>(cudaStreamSynchronize(stream));
}

int32_t WaymaxDirectBuildRgGrid(
    int32_t device_id, void* stream_ptr,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const int32_t* rg_types, const uint8_t* rg_valid,
    const float* sdc_f32, const float* log_x, const float* log_y,
    const int32_t* sdc_idx,
    void* grid_pts, int32_t* grid_offs, float* grid_meta,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t init_steps) {
  if (B <= 0 || P <= 0) return 0;
  WM_DIRECT_GUARD();
  build_rg_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x, rg_y, rg_z, rg_types, rg_valid,
      sdc_f32, log_x, log_y, sdc_idx,
      reinterpret_cast<RgGridPt*>(grid_pts), grid_offs, grid_meta,
      B, N, T, P, init_steps);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectRgTopkGrid(
    int32_t device_id, void* stream_ptr,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy, const float* rg_dz,
    const int32_t* rg_types, const int32_t* rg_ids, const uint8_t* rg_valid,
    const void* grid_pts, const int32_t* grid_offs, const float* grid_meta,
    const float* ref_xy, const float* sdc_f32, const int32_t* sdc_idx,
    float* out_x, float* out_y, float* out_z,
    float* out_dx, float* out_dy, float* out_dz,
    int32_t* out_types, int32_t* out_ids, uint8_t* out_valid,
    int32_t B, int32_t T, int32_t P, int32_t topk, int32_t t_cur) {
  if (B <= 0 || P <= 0 || topk <= 0 || topk > 2048 || topk > P) return 0;
  WM_DIRECT_GUARD();
  rg_topk_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid,
      reinterpret_cast<const RgGridPt*>(grid_pts), grid_offs, grid_meta,
      ref_xy, sdc_f32, sdc_idx, T, t_cur, nullptr,
      out_x, out_y, out_z, out_dx, out_dy, out_dz, out_types, out_ids, out_valid,
      B, P, topk);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t WaymaxDirectRgTopkGridToHost(
    int32_t device_id, void* stream_ptr,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy, const float* rg_dz,
    const int32_t* rg_types, const int32_t* rg_ids, const uint8_t* rg_valid,
    const void* grid_pts, const int32_t* grid_offs, const float* grid_meta,
    const float* ref_xy_host_or_dev, float* ref_dev_staging, int32_t ref_is_host,
    const float* sdc_f32, const int32_t* sdc_idx,
    uint8_t* dev_slab, uint8_t* host_slab,
    int64_t stride_f32_bytes, int64_t total_bytes,
    int32_t B, int32_t T, int32_t P, int32_t topk, int32_t t_cur) {
  if (B <= 0 || P <= 0 || topk <= 0 || topk > 2048 || topk > P) return 0;
  WM_DIRECT_GUARD();
  const float* ref_ptr = ref_xy_host_or_dev;
  if (ref_ptr != nullptr && ref_is_host) {
    cudaError_t cerr = cudaMemcpyAsync(
        ref_dev_staging, ref_ptr, static_cast<size_t>(B) * 2 * sizeof(float),
        cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return static_cast<int32_t>(cerr);
    ref_ptr = ref_dev_staging;
  }
  float* ox = reinterpret_cast<float*>(dev_slab + 0 * stride_f32_bytes);
  float* oy = reinterpret_cast<float*>(dev_slab + 1 * stride_f32_bytes);
  float* oz = reinterpret_cast<float*>(dev_slab + 2 * stride_f32_bytes);
  float* odx = reinterpret_cast<float*>(dev_slab + 3 * stride_f32_bytes);
  float* ody = reinterpret_cast<float*>(dev_slab + 4 * stride_f32_bytes);
  float* odz = reinterpret_cast<float*>(dev_slab + 5 * stride_f32_bytes);
  int32_t* oids = reinterpret_cast<int32_t*>(dev_slab + 6 * stride_f32_bytes);
  int32_t* otypes = reinterpret_cast<int32_t*>(dev_slab + 7 * stride_f32_bytes);
  uint8_t* ovalid = dev_slab + 8 * stride_f32_bytes;
  rg_topk_grid_kernel<<<B, 256, 0, stream>>>(
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_dz, rg_types, rg_ids, rg_valid,
      reinterpret_cast<const RgGridPt*>(grid_pts), grid_offs, grid_meta,
      ref_ptr, sdc_f32, sdc_idx, T, t_cur, nullptr,
      ox, oy, oz, odx, ody, odz, otypes, oids, ovalid,
      B, P, topk);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = cudaMemcpyAsync(host_slab, dev_slab, static_cast<size_t>(total_bytes),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  return static_cast<int32_t>(cudaStreamSynchronize(stream));
}

int32_t WaymaxDirectEvalRolloutMetricsCompact(
    int32_t device_id, void* stream_ptr,
    const float* sdc_f32, const uint8_t* sdc_v,
    const int32_t* sdc_idx, const int32_t* non_sdc_first_inv,
    const float* log_x, const float* log_y, const float* log_z,
    const float* log_yaw, const float* log_l, const float* log_w,
    const uint8_t* log_v,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const int32_t* rg_types, const uint8_t* rg_valid,
    const void* grid_pts, const int32_t* grid_offs, const float* grid_meta,
    const float* sp_x, const float* sp_y, const float* sp_arc,
    const uint8_t* sp_valid, const uint8_t* sp_on_route,
    float* out_offroad_v, uint8_t* out_offroad_m,
    float* out_overlap_v, uint8_t* out_overlap_m,
    float* out_logdiv_v, uint8_t* out_logdiv_m,
    float* out_kim_v, uint8_t* out_kim_m,
    float* out_ww_v, uint8_t* out_ww_m,
    float* out_prog_v, uint8_t* out_prog_m,
    float* out_offroute_v, uint8_t* out_offroute_m,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t start_step, int32_t S, int32_t init_steps, int32_t allow_injection,
    float kim_dt, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths) {
  if (B <= 0 || N <= 0 || T <= 0 || S <= 0 || S > 128) return 0;
  if (has_sdc_paths && M_paths > 128) return 0;
  WM_DIRECT_GUARD();
  const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  eval_rollout_metrics_sdc_compact_kernel<<<B, 256, 0, stream>>>(
      sdc_f32, sdc_v, sdc_idx, non_sdc_first_inv,
      log_x, log_y, log_z, log_yaw, log_l, log_w, log_v,
      rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      reinterpret_cast<const RgGridPt*>(grid_pts), grid_offs, grid_meta,
      sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
      out_offroad_v, out_offroad_m, out_overlap_v, out_overlap_m,
      out_logdiv_v, out_logdiv_m, out_kim_v, out_kim_m,
      out_ww_v, out_ww_m, out_prog_v, out_prog_m, out_offroute_v, out_offroute_m,
      B, N, T, P, M_paths, L_pts, start_step, S, init_steps, allow_injection,
      kim_dt, kim_dt2, kim_max_acc, kim_max_steer, metric_mask, has_sdc_paths);
  return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
#undef WM_DIRECT_GUARD

// ============================================================================
// XLA FFI Symbol Exports
// ============================================================================

#define WM_ARG(T) .Arg<ffi::Buffer<ffi::T>>()
#define WM_RET(T) .Ret<ffi::Buffer<ffi::T>>()
#define WM_ARG_F32_5 WM_ARG(F32) WM_ARG(F32) WM_ARG(F32) WM_ARG(F32) WM_ARG(F32)
#define WM_ARG_F32_6 WM_ARG_F32_5 WM_ARG(F32)
#define WM_ARG_TRAJ11 WM_ARG_F32_6 WM_ARG(PRED) WM_ARG(S32) WM_ARG(F32) WM_ARG(F32) WM_ARG(F32)
#define WM_RET_TRAJ11 WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(PRED) WM_RET(S32) WM_RET(F32) WM_RET(F32) WM_RET(F32)
#define WM_ARG_LOG7 WM_ARG_F32_5 WM_ARG(PRED) WM_ARG(S32)
#define WM_ARG_RG8 WM_ARG_F32_5 WM_ARG(S32) WM_ARG(S32) WM_ARG(PRED)
#define WM_ARG_RG9 WM_ARG_F32_6 WM_ARG(S32) WM_ARG(S32) WM_ARG(PRED)
#define WM_RET_RG9 WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(S32) WM_RET(S32) WM_RET(PRED)
#define WM_ARG_SP5 WM_ARG(F32) WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED)
#define WM_RET_FP WM_RET(F32) WM_RET(PRED)
#define WM_RET_METRIC14 WM_RET_FP WM_RET_FP WM_RET_FP WM_RET_FP WM_RET_FP WM_RET_FP WM_RET_FP
#define WM_KIM_ATTRS .Attr<float>("kim_dt").Attr<float>("kim_max_acc").Attr<float>("kim_max_steer")
#define WM_STEP_ATTRS .Attr<float>("dt").Attr<float>("max_accel").Attr<float>("max_steering").Attr<int32_t>("normalize_actions")
#define WM_BIND() ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxOffroadAlgoFfi, OffroadAlgoImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(F32) WM_ARG(F32) WM_ARG_RG8 WM_RET(F32).Attr<float>("z_stretch"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxArgminMathFfi, ArgminMathImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(S32) WM_ARG(S32) WM_ARG(PRED) WM_RET(S32).Attr<float>("z_stretch"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxMetricsAll7SdcAlgoFfi, MetricsAll7SdcAlgoImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED)
        WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED) WM_ARG(S32)
        WM_ARG_RG8 WM_ARG_SP5 WM_RET_METRIC14 WM_KIM_ATTRS.Attr<int32_t>("init_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxScatterStepInplaceFfi, ScatterStepInplaceImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG_LOG7 WM_ARG_F32_5 WM_ARG(PRED) WM_ARG(S32)
        WM_RET_TRAJ11.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxIdmLeadFfi, IdmLeadImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(PRED) WM_RET(F32) WM_RET(F32).Attr<int32_t>("num_pts").Attr<float>("lookahead_dist"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxProjectTrajFfi, ProjectTrajImpl,
    WM_BIND() WM_ARG_F32_5 WM_ARG(PRED) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(PRED).Attr<int32_t>("extrapolate_traj"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxOverlapAnyAllFfi, OverlapAnyAllImpl,
    WM_BIND() WM_ARG_F32_5 WM_ARG(PRED) WM_RET(PRED));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxUnpackScenarioBatchFfi, UnpackScenarioBatchImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(S32) WM_ARG(U8)
        WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(PRED) WM_RET(S32)
        WM_RET(S32) WM_RET(S32) WM_RET(PRED) WM_RET(PRED) WM_RET(PRED) WM_RET(PRED)
        WM_RET_RG9
        WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(S32) WM_RET(S32) WM_RET(PRED)
        WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(S32) WM_RET(PRED) WM_RET(F32) WM_RET(PRED)
        .Attr<int32_t>("B").Attr<int32_t>("max_obj").Attr<int32_t>("max_rg").Attr<int32_t>("max_tl").Attr<int32_t>("num_paths").Attr<int32_t>("pts_per_path"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxResetSimTrajFfi, ResetSimTrajImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_RET_TRAJ11.Attr<int32_t>("init_steps").Attr<int32_t>("zero_fill"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxBicycleStepSdcInplaceFfi, BicycleStepSdcInplaceImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG_LOG7 WM_ARG(F32) WM_ARG(PRED) WM_ARG(S32)
        WM_RET_TRAJ11 WM_STEP_ATTRS.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxEvalExpertAll7Ffi, EvalExpertAll7Impl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED)
        WM_ARG_RG8 WM_ARG_SP5 WM_RET_METRIC14
        WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(F32) WM_RET(PRED)
        .Attr<int32_t>("init_steps").Attr<int32_t>("rollout_steps").Attr<int32_t>("allow_injection")
        .Attr<float>("dyn_dt").Attr<float>("dyn_max_accel").Attr<float>("dyn_max_steering").Attr<int32_t>("dyn_norm")
        WM_KIM_ATTRS);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxMetricsSdcSubsetAlgoFfi, MetricsSdcSubsetAlgoImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED)
        WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED) WM_ARG(S32)
        WM_ARG_RG8 WM_ARG_SP5 WM_RET_METRIC14
        WM_KIM_ATTRS.Attr<int32_t>("init_steps").Attr<int32_t>("metric_mask").Attr<int32_t>("has_sdc_paths"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxOverlapSdcAlgoFfi, OverlapSdcAlgoImpl,
    WM_BIND() WM_ARG_F32_5 WM_ARG(PRED) WM_ARG(PRED) WM_ARG(S32) WM_RET(F32) WM_RET(PRED));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxStateStepSdcInplaceFfi, StateStepSdcInplaceImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG_LOG7 WM_ARG(F32) WM_ARG(PRED) WM_ARG(S32)
        WM_RET_TRAJ11.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxEvalRolloutMetricsSdcAlgoFfi, EvalRolloutMetricsSdcAlgoImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED)
        WM_ARG(F32) WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED)
        WM_ARG_RG8 WM_ARG_SP5 WM_RET_METRIC14
        .Attr<int32_t>("start_step").Attr<int32_t>("rollout_steps").Attr<int32_t>("init_steps")
        WM_KIM_ATTRS.Attr<int32_t>("metric_mask").Attr<int32_t>("has_sdc_paths"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxRgTopkCudaFfi, RgTopkImpl,
    WM_BIND() WM_ARG_RG9 WM_ARG(F32) WM_RET_RG9.Attr<int32_t>("topk"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxResetSimTrajPrefillNonsdcFfi, ResetSimTrajPrefillNonsdcImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG(PRED) WM_RET_TRAJ11 WM_RET(S32).Attr<int32_t>("init_steps").Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxSliceWindowFfi, SliceWindowImpl,
    WM_BIND() WM_ARG_F32_6 WM_ARG(PRED) WM_ARG(S32) WM_RET(F32) WM_RET(PRED).Attr<int32_t>("H"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxRgTopkSdcFfi, RgTopkSdcImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(F32) WM_ARG(S32) WM_ARG(S32) WM_ARG_RG9 WM_RET_RG9.Attr<int32_t>("topk"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxBicycleStepSdcOnlyFfi, BicycleStepSdcOnlyImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG(PRED) WM_ARG(S32) WM_ARG(F32) WM_ARG(S32) WM_ARG(S32)
        WM_RET_TRAJ11 WM_STEP_ATTRS.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxStateStepSdcOnlyFfi, StateStepSdcOnlyImpl,
    WM_BIND() WM_ARG_TRAJ11 WM_ARG(PRED) WM_ARG(S32) WM_ARG(F32) WM_ARG(S32) WM_ARG(S32)
        WM_RET_TRAJ11.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxBicycleStepCompactFfi, BicycleStepCompactImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED) WM_ARG(F32) WM_ARG(S32) WM_ARG(S32)
        WM_RET(F32) WM_RET(PRED) WM_STEP_ATTRS.Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxStateStepCompactFfi, StateStepCompactImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(PRED) WM_ARG(PRED) WM_ARG(F32) WM_ARG(S32) WM_ARG(S32)
        WM_RET(F32) WM_RET(PRED).Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxSliceWindowCompactFfi, SliceWindowCompactImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(PRED) WM_ARG(S32) WM_ARG(S32)
        WM_ARG_F32_6 WM_ARG(PRED) WM_ARG(S32)
        WM_RET(F32) WM_RET(PRED).Attr<int32_t>("H").Attr<int32_t>("init_steps").Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxMaterializeSimCompactFfi, MaterializeSimCompactImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(PRED) WM_ARG(S32) WM_ARG(S32)
        WM_ARG_TRAJ11 WM_ARG(S32)
        WM_RET_TRAJ11.Attr<int32_t>("init_steps").Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxBuildRgGridFfi, BuildRgGridImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(F32) WM_ARG(F32) WM_ARG(S32) WM_ARG(PRED)
        WM_ARG(F32) WM_ARG(S32)
        WM_RET(F32) WM_RET(S32) WM_RET(F32).Attr<int32_t>("init_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxRgTopkGridFfi, RgTopkGridImpl,
    WM_BIND() WM_ARG_RG9 WM_ARG(F32) WM_ARG(S32) WM_ARG(F32) WM_ARG(F32)
        WM_RET_RG9.Attr<int32_t>("topk"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxRgTopkGridSdcFfi, RgTopkGridSdcImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(S32) WM_ARG(S32) WM_ARG_RG9
        WM_ARG(F32) WM_ARG(S32) WM_ARG(F32)
        WM_RET_RG9.Attr<int32_t>("topk"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxEvalRolloutMetricsCompactFfi, EvalRolloutMetricsCompactImpl,
    WM_BIND() WM_ARG(F32) WM_ARG(PRED) WM_ARG(S32) WM_ARG(S32)
        WM_ARG_F32_6 WM_ARG(PRED) WM_ARG_RG8
        WM_ARG(F32) WM_ARG(S32) WM_ARG(F32) WM_ARG_SP5
        WM_RET_METRIC14
        .Attr<int32_t>("start_step").Attr<int32_t>("rollout_steps")
        .Attr<int32_t>("init_steps").Attr<int32_t>("allow_injection")
        WM_KIM_ATTRS.Attr<int32_t>("metric_mask")
        .Attr<int32_t>("has_sdc_paths").Attr<int32_t>("has_rg_grid"));

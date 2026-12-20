// Copyright 2026 waymaxFX Contributors.
//
// Licensed under the Waymax License Agreement for Non-commercial Use
// (https://github.com/waymo-research/waymax/blob/main/LICENSE).
//
// Custom XLA FFI CUDA kernels for waymaxFX (strict IEEE-754 FP32, stateless,
// arbitrary batch rank via leading-dim flattening, pure-JAX fallback on
// non-CUDA backends or under autodiff).

#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kEps = 1e-6f;
constexpr float kSpeedLimit = 0.6f;
constexpr float kKimEpsilon = 1e-3f;
constexpr float kReachedEndThresh = 5e-2f;
constexpr float kDistToRefThresh = 5.0f;

__device__ __forceinline__ bool is_road_edge_type(int32_t t) {
  return (t == 15) | (t == 16);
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

__device__ __forceinline__ bool sat_overlap_boxes(
    float xa, float ya, float hla, float hwa, float ca, float sa,
    float xb, float yb, float hlb, float hwb, float cb, float sb) {
  float r_cc = fabsf(ca * cb + sa * sb);
  float r_cs = fabsf(ca * sb - sa * cb);
  float ra1 = hla + hlb * r_cc + hwb * r_cs;
  float ra2 = hwa + hlb * r_cs + hwb * r_cc;
  float rb1 = hlb + hla * r_cc + hwa * r_cs;
  float rb2 = hwb + hla * r_cs + hwa * r_cc;
  float dx = xb - xa;
  float dy = yb - ya;
  return (fabsf(dx * ca + dy * sa) < ra1) &
         (fabsf(-dx * sa + dy * ca) < ra2) &
         (fabsf(dx * cb + dy * sb) < rb1) &
         (fabsf(-dx * sb + dy * cb) < rb2);
}

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================================
// 1. Offroad algo_exact (3-level early-exit: uint4 valid -> types -> xyz)
// ============================================================================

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

  const float qx0 = qx[base_q + 0], qy0 = qy[base_q + 0], qz0 = qz[base_q + 0];
  const float qx1 = qx[base_q + 1], qy1 = qy[base_q + 1], qz1 = qz[base_q + 1];
  const float qx2 = qx[base_q + 2], qy2 = qy[base_q + 2], qz2 = qz[base_q + 2];
  const float qx3 = qx[base_q + 3], qy3 = qy[base_q + 3], qz3 = qz[base_q + 3];

  float bsq0 = INFINITY, bsq1 = INFINITY, bsq2 = INFINITY, bsq3 = INFINITY;
  int32_t bidx0 = INT_MAX, bidx1 = INT_MAX, bidx2 = INT_MAX, bidx3 = INT_MAX;

  const uint8_t* v_row = valid + base_p;
  const int32_t* t_row = types + base_p;
  const float* px_row = p0x + base_p;
  const float* py_row = p0y + base_p;
  const float* pz_row = p0z + base_p;

  const int32_t p_vec = P & ~15;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u);
  for (int32_t i = tid * 16; i < p_vec; i += blockDim.x * 16) {
    uint4 v16;
    if (aligned16) {
      v16 = *reinterpret_cast<const uint4*>(v_row + i);
    } else {
      uint32_t w[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int32_t o = i + k * 4;
        w[k] = static_cast<uint32_t>(v_row[o]) |
               (static_cast<uint32_t>(v_row[o + 1]) << 8) |
               (static_cast<uint32_t>(v_row[o + 2]) << 16) |
               (static_cast<uint32_t>(v_row[o + 3]) << 24);
      }
      v16 = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
    uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t v4 = words[k];
      if (v4 == 0u) continue;
      int32_t base4 = i + k * 4;
      #pragma unroll
      for (int32_t lane = 0; lane < 4; ++lane) {
        if ((v4 & (0xFFu << (lane * 8))) == 0u) continue;
        const int32_t idx = base4 + lane;
        if (!is_road_edge_type(t_row[idx])) continue;
        const float x = px_row[idx], y = py_row[idx], z = pz_row[idx];
        {
          float dx = x - qx0, dy = y - qy0, dz = (z - qz0) * z_stretch;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq0, bidx0)) { bsq0 = sq; bidx0 = idx; }
        }
        {
          float dx = x - qx1, dy = y - qy1, dz = (z - qz1) * z_stretch;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq1, bidx1)) { bsq1 = sq; bidx1 = idx; }
        }
        {
          float dx = x - qx2, dy = y - qy2, dz = (z - qz2) * z_stretch;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq2, bidx2)) { bsq2 = sq; bidx2 = idx; }
        }
        {
          float dx = x - qx3, dy = y - qy3, dz = (z - qz3) * z_stretch;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq3, bidx3)) { bsq3 = sq; bidx3 = idx; }
        }
      }
    }
  }
  if (tid < (P - p_vec)) {
    const int32_t idx = p_vec + tid;
    if (v_row[idx] && is_road_edge_type(t_row[idx])) {
      const float x = px_row[idx], y = py_row[idx], z = pz_row[idx];
      float dx0 = x - qx0, dy0 = y - qy0, dz0 = (z - qz0) * z_stretch;
      float sq0 = canonicalize_sq_for_argmin(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
      if (argmin_better(sq0, idx, bsq0, bidx0)) { bsq0 = sq0; bidx0 = idx; }
      float dx1 = x - qx1, dy1 = y - qy1, dz1 = (z - qz1) * z_stretch;
      float sq1 = canonicalize_sq_for_argmin(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
      if (argmin_better(sq1, idx, bsq1, bidx1)) { bsq1 = sq1; bidx1 = idx; }
      float dx2 = x - qx2, dy2 = y - qy2, dz2 = (z - qz2) * z_stretch;
      float sq2 = canonicalize_sq_for_argmin(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
      if (argmin_better(sq2, idx, bsq2, bidx2)) { bsq2 = sq2; bidx2 = idx; }
      float dx3 = x - qx3, dy3 = y - qy3, dz3 = (z - qz3) * z_stretch;
      float sq3 = canonicalize_sq_for_argmin(dx3 * dx3 + dy3 * dy3 + dz3 * dz3);
      if (argmin_better(sq3, idx, bsq3, bidx3)) { bsq3 = sq3; bidx3 = idx; }
    }
  }

  warp_reduce_argmin(bsq0, bidx0);
  warp_reduce_argmin(bsq1, bidx1);
  warp_reduce_argmin(bsq2, bidx2);
  warp_reduce_argmin(bsq3, bidx3);

  __shared__ float s_sq[4][8];
  __shared__ int32_t s_idx[4][8];
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  if (lane_id == 0) {
    s_sq[0][warp_id] = bsq0; s_idx[0][warp_id] = bidx0;
    s_sq[1][warp_id] = bsq1; s_idx[1][warp_id] = bidx1;
    s_sq[2][warp_id] = bsq2; s_idx[2][warp_id] = bidx2;
    s_sq[3][warp_id] = bsq3; s_idx[3][warp_id] = bidx3;
  }
  __syncthreads();

  if (tid < 4) {
    const int32_t nwarps = blockDim.x >> 5;
    float best_sq = INFINITY;
    int32_t best_idx = INT_MAX;
    for (int32_t w = 0; w < nwarps; ++w) {
      if (argmin_better(s_sq[tid][w], s_idx[tid][w], best_sq, best_idx)) {
        best_sq = s_sq[tid][w];
        best_idx = s_idx[tid][w];
      }
    }
    if (best_idx == INT_MAX) best_idx = 0;
    const int32_t prior_idx = best_idx > 0 ? best_idx - 1 : 0;
    const float qxi = qx[base_q + tid];
    const float qyi = qy[base_q + tid];
    const float nx = px_row[best_idx];
    const float ny = py_row[best_idx];
    const float nvx = dir_x[base_p + best_idx];
    const float nvy = dir_y[base_p + best_idx];
    const float pvx = dir_x[base_p + prior_idx];
    const float pvy = dir_y[base_p + prior_idx];
    const float tex = qxi - nx;
    const float tey = qyi - ny;
    const float cp = tex * nvy - tey * nvx;
    const float cp_prior = tex * pvy - tey * pvx;
    const bool prior_same = (ids[base_p + best_idx] == ids[base_p + prior_idx]);
    const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
    const float sgn = sign_f32(chosen);
    const float dx = nx - qxi;
    const float dy = ny - qyi;
    out_dist[base_q + tid] = sqrtf(dx * dx + dy * dy) * sgn;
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

  const int32_t p_vec = P & ~15;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u);
  for (int32_t i = tid * 16; i < p_vec; i += blockDim.x * 16) {
    uint4 v16;
    if (aligned16) {
      v16 = *reinterpret_cast<const uint4*>(v_row + i);
    } else {
      uint32_t w[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int32_t o = i + k * 4;
        w[k] = static_cast<uint32_t>(v_row[o]) |
               (static_cast<uint32_t>(v_row[o + 1]) << 8) |
               (static_cast<uint32_t>(v_row[o + 2]) << 16) |
               (static_cast<uint32_t>(v_row[o + 3]) << 24);
      }
      v16 = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
    uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t v4 = words[k];
      if (v4 == 0u) continue;
      int32_t base4 = i + k * 4;
      #pragma unroll
      for (int32_t lane = 0; lane < 4; ++lane) {
        if ((v4 & (0xFFu << (lane * 8))) == 0u) continue;
        const int32_t idx = base4 + lane;
        if (!is_road_edge_type(t_row[idx])) continue;
        const float x = px_row[idx], y = py_row[idx], z = pz_row[idx];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          float dx = x - qxv[c], dy = y - qyv[c], dz = (z - qzv[c]) * z_stretch;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
        }
      }
    }
  }
  if (tid < (P - p_vec)) {
    const int32_t idx = p_vec + tid;
    if (v_row[idx] && is_road_edge_type(t_row[idx])) {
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
    if (best_idx == INT_MAX) best_idx = 0;
    const int32_t prior_idx = best_idx > 0 ? best_idx - 1 : 0;
    const float qxi = qxv[tid], qyi = qyv[tid];
    const float nx = px_row[best_idx], ny = py_row[best_idx];
    const float nvx = dir_x[base_p + best_idx], nvy = dir_y[base_p + best_idx];
    const float pvx = dir_x[base_p + prior_idx], pvy = dir_y[base_p + prior_idx];
    const float tex = qxi - nx, tey = qyi - ny;
    const float cp = tex * nvy - tey * nvx;
    const float cp_prior = tex * pvy - tey * pvx;
    const bool prior_same = (ids[base_p + best_idx] == ids[base_p + prior_idx]);
    const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
    const float sgn = sign_f32(chosen);
    const float dx = nx - qxi, dy = ny - qyi;
    out_dist[base_q + tid] = sqrtf(dx * dx + dy * dy) * sgn;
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
  const int32_t B = (Q > 0) ? static_cast<int32_t>(qx.element_count() / Q) : 0;
  if (B == 0 || Q == 0 || P <= 0) return ffi::Error::Success();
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
      bool em_next = v_row[idx + 1] && is_road_edge_type(t_row[idx + 1]);
      float sx = px_row[idx + 1] - ax;
      float sy = py_row[idx + 1] - ay;
      float sz = pz_row[idx + 1] * z_stretch - az;
      float seg_xy_sq = sx * sx + sy * sy;
      bool seg_valid = em_next && (id_a == id_row[idx + 1]) && (seg_xy_sq > kEps);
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
      float inv_len_sq = seg_valid ? (1.0f / (seg_xy_sq + sz * sz)) : 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float rx = qxv[c] - ax, ry = qyv[c] - ay, rz = qzv[c] - az;
        float t = fminf(fmaxf((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0f), 1.0f);
        float dx = rx - t * sx, dy = ry - t * sy, dz = rz - t * sz;
        float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
        if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
      }
    }
  }
  if (tid < (S - s_vec)) {
    const int32_t idx = s_vec + tid;
    if (v_row[idx] && is_road_edge_type(t_row[idx])) {
      const float ax = px_row[idx], ay = py_row[idx], az = pz_row[idx] * z_stretch;
      const int32_t id_a = id_row[idx];
      bool em_next = v_row[idx + 1] && is_road_edge_type(t_row[idx + 1]);
      float sx = px_row[idx + 1] - ax, sy = py_row[idx + 1] - ay;
      float sz = pz_row[idx + 1] * z_stretch - az;
      float seg_xy_sq = sx * sx + sy * sy;
      bool seg_valid = em_next && (id_a == id_row[idx + 1]) && (seg_xy_sq > kEps);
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
        float inv_len_sq = seg_valid ? (1.0f / (seg_xy_sq + sz * sz)) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          float rx = qxv[c] - ax, ry = qyv[c] - ay, rz = qzv[c] - az;
          float t = fminf(fmaxf((rx * sx + ry * sy + rz * sz) * inv_len_sq, 0.0f), 1.0f);
          float dx = rx - t * sx, dy = ry - t * sy, dz = rz - t * sz;
          float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz * dz);
          if (argmin_better(sq, idx, bsq[c], bidx[c])) { bsq[c] = sq; bidx[c] = idx; }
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
    out_idx[base_q + tid] = (best_idx == INT_MAX) ? 0 : best_idx;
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
  const int32_t B = (Q > 0) ? static_cast<int32_t>(qx.element_count() / Q) : 0;
  if (B == 0 || Q == 0 || P <= 1) return ffi::Error::Success();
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
// 3. Fused ALL-7 SDC metrics in ONE concurrent 256-thread CTA (algo_exact)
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
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t init_steps) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads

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

    // Exact select_by_onehot semantics (handles 0, 1, or multi-SDC identically)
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
      lx_cur = log_x[off + t_cur];
      ly_cur = log_y[off + t_cur];
      lv = log_v[off + t_cur];
      lx0 = log_x[off + 0];
      ly0 = log_y[off + 0];
      lx_end = log_x[off + (T - 1)];
      ly_end = log_y[off + (T - 1)];
      vx0 = sim_vx[off + t0];
      vy0 = sim_vy[off + t0];
      vx1 = sim_vx[off + t1];
      vy1 = sim_vy[off + t1];
      y0_raw = sim_yaw[off + t0];
      y1_raw = sim_yaw[off + t1];
      kv0 = sim_v[off + t0];
      kv1 = sim_v[off + t1];
      break;
    }

    s_sdc[0] = cx; s_sdc[1] = cy; s_sdc[2] = cz;
    s_sdc[3] = l; s_sdc[4] = w; s_sdc[5] = yaw;
    s_sdc[6] = vx; s_sdc[7] = vy;
    s_sdc[8] = lx0; s_sdc[9] = ly0;
    s_sdc_end[0] = lx_end; s_sdc_end[1] = ly_end;
    s_sdc_valid = sv ? 1 : 0;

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

    // 1) log_divergence (exact non-FMA sum of squares matching XLA)
    const float ldx = cx - lx_cur, ldy = cy - ly_cur;
    out_logdiv_v[b] = sqrtf(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
    out_logdiv_m[b] = (sv & lv) ? 1 : 0;

    // 2) kinematic_infeasibility
    const uint8_t kv = (kv0 & kv1) ? 1 : 0;
    const float spd0 = sqrtf(vx0 * vx0 + vy0 * vy0);
    const float spd1 = sqrtf(vx1 * vx1 + vy1 * vy1);
    const float acc = (spd1 - spd0) / kim_dt;
    const float y0 = wrap_yaw_f32(y0_raw);
    const float y1 = wrap_yaw_f32(y1_raw);
    float real_y1 = atan2f(vy1, vx1);
    if (fabsf(spd1) <= kSpeedLimit) real_y1 = y1;
    const float dyaw = wrap_yaw_f32(real_y1 - y0);
    const float kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
    const float arc = spd0 * kim_dt + 0.5f * acc * kim_dt2;
    float steer = dyaw / arc;
    if (fabsf(spd0) < kSpeedLimit || fabsf(spd1) < kSpeedLimit) steer = 0.0f;
    float a_eff = kv ? acc : 0.0f;
    float s_eff = kv ? steer : 0.0f;
    bool infeas = (fabsf(a_eff) > kim_max_acc + kKimEpsilon) ||
                  (fabsf(s_eff) > kim_max_steer + kKimEpsilon);
    if (t_raw <= init_steps - 1) {
      out_kim_v[b] = 0.0f;
      out_kim_m[b] = 0;
    } else {
      out_kim_v[b] = infeas ? 1.0f : 0.0f;
      out_kim_m[b] = kv;
    }
  }
  __syncthreads();

  const int32_t t_cur = s_t_cur;

  // Concurrent Phase:
  //   Warps 0..3 (0..127):   OFFROAD (uint4 16-pt early-exit scan)
  //   Warp  4    (128..159): OVERLAP (1-vs-N AABB-pruned SAT)
  //   Warps 5..7 (160..255): ROUTE3  (sdc_paths min_sq + argmin)
  __shared__ float s_or_sq[4][4];
  __shared__ int32_t s_or_idx[4][4];
  if (tid < 128) {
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

    const int32_t p_vec = P & ~15;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(v_row) & 15u) == 0u);
    for (int32_t i = tid * 16; i < p_vec; i += 128 * 16) {
      uint4 v16;
      if (aligned16) {
        v16 = *reinterpret_cast<const uint4*>(v_row + i);
      } else {
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          int32_t o = i + k * 4;
          w[k] = static_cast<uint32_t>(v_row[o]) |
                 (static_cast<uint32_t>(v_row[o + 1]) << 8) |
                 (static_cast<uint32_t>(v_row[o + 2]) << 16) |
                 (static_cast<uint32_t>(v_row[o + 3]) << 24);
        }
        v16 = make_uint4(w[0], w[1], w[2], w[3]);
      }
      if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
      uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t v4 = words[k];
        if (v4 == 0u) continue;
        int32_t base4 = i + k * 4;
        #pragma unroll
        for (int32_t lane = 0; lane < 4; ++lane) {
          if ((v4 & (0xFFu << (lane * 8))) == 0u) continue;
          const int32_t idx = base4 + lane;
          if (!is_road_edge_type(t_row[idx])) continue;
          const float x = px_row[idx], y = py_row[idx], dz = (pz_row[idx] - qz) * z_stretch;
          const float dz2 = dz * dz;
          {
            float dx = x - qx0, dy = y - qy0;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
            if (argmin_better(sq, idx, bsq0, bidx0)) { bsq0 = sq; bidx0 = idx; }
          }
          {
            float dx = x - qx1, dy = y - qy1;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
            if (argmin_better(sq, idx, bsq1, bidx1)) { bsq1 = sq; bidx1 = idx; }
          }
          {
            float dx = x - qx2, dy = y - qy2;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
            if (argmin_better(sq, idx, bsq2, bidx2)) { bsq2 = sq; bidx2 = idx; }
          }
          {
            float dx = x - qx3, dy = y - qy3;
            float sq = canonicalize_sq_for_argmin(dx * dx + dy * dy + dz2);
            if (argmin_better(sq, idx, bsq3, bidx3)) { bsq3 = sq; bidx3 = idx; }
          }
        }
      }
    }
    if (tid < (P - p_vec)) {
      const int32_t idx = p_vec + tid;
      if (v_row[idx] && is_road_edge_type(t_row[idx])) {
        const float x = px_row[idx], y = py_row[idx], dz = (pz_row[idx] - qz) * z_stretch;
        const float dz2 = dz * dz;
        float sq0 = canonicalize_sq_for_argmin((x - qx0) * (x - qx0) + (y - qy0) * (y - qy0) + dz2);
        if (argmin_better(sq0, idx, bsq0, bidx0)) { bsq0 = sq0; bidx0 = idx; }
        float sq1 = canonicalize_sq_for_argmin((x - qx1) * (x - qx1) + (y - qy1) * (y - qy1) + dz2);
        if (argmin_better(sq1, idx, bsq1, bidx1)) { bsq1 = sq1; bidx1 = idx; }
        float sq2 = canonicalize_sq_for_argmin((x - qx2) * (x - qx2) + (y - qy2) * (y - qy2) + dz2);
        if (argmin_better(sq2, idx, bsq2, bidx2)) { bsq2 = sq2; bidx2 = idx; }
        float sq3 = canonicalize_sq_for_argmin((x - qx3) * (x - qx3) + (y - qy3) * (y - qy3) + dz2);
        if (argmin_better(sq3, idx, bsq3, bidx3)) { bsq3 = sq3; bidx3 = idx; }
      }
    }
    warp_reduce_argmin(bsq0, bidx0);
    warp_reduce_argmin(bsq1, bidx1);
    warp_reduce_argmin(bsq2, bidx2);
    warp_reduce_argmin(bsq3, bidx3);
    const int32_t wid = tid >> 5;
    if ((tid & 31) == 0) {
      s_or_sq[0][wid] = bsq0; s_or_idx[0][wid] = bidx0;
      s_or_sq[1][wid] = bsq1; s_or_idx[1][wid] = bidx1;
      s_or_sq[2][wid] = bsq2; s_or_idx[2][wid] = bidx2;
      s_or_sq[3][wid] = bsq3; s_or_idx[3][wid] = bidx3;
    }
  }

  if (tid >= 128 && tid < 160) {
    const int32_t lane = tid - 128;
    const float xa = s_sdc[0], ya = s_sdc[1];
    const float hla = 0.5f * fabsf(s_sdc[3]), hwa = 0.5f * fabsf(s_sdc[4]);
    const float ca = cosf(s_sdc[5]), sa = sinf(s_sdc[5]);
    const float ra_bound = hla + hwa;
    uint32_t hit = 0u;
    const int64_t b_off = static_cast<int64_t>(b) * N;
    for (int32_t j = lane; j < N; j += 32) {
      if (is_sdc[b_off + j]) continue;
      const int64_t joff = (b_off + j) * T + t_cur;
      if (!sim_v[joff]) continue;
      const float xb = sim_x[joff], yb = sim_y[joff];
      const float hlb = 0.5f * fabsf(sim_l[joff]), hwb = 0.5f * fabsf(sim_w[joff]);
      const float r_sum = ra_bound + hlb + hwb;
      if (fabsf(xb - xa) > r_sum || fabsf(yb - ya) > r_sum) continue;
      const float yb_yaw = sim_yaw[joff];
      if (sat_overlap_boxes(xa, ya, hla, hwa, ca, sa,
                            xb, yb, hlb, hwb, cosf(yb_yaw), sinf(yb_yaw))) {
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
  if (tid >= 160) {
    const int32_t rtid = tid - 160;
    const int32_t rwid = rtid >> 5;
    const int32_t rlane = rtid & 31;
    const float sx = s_sdc[0], sy = s_sdc[1];
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;

    for (int32_t p = rwid; p < M_paths; p += 3) {
      const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
      const uint8_t* pv = sp_valid + prow;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      float msq = INFINITY;
      int32_t midx = INT_MAX;
      for (int32_t l = rlane; l < L_pts; l += 32) {
        if (!pv[l]) continue;
        float dx = px[l] - sx, dy = py[l] - sy;
        float sq = canonicalize_sq_for_argmin(
            __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, l, msq, midx)) { msq = sq; midx = l; }
      }
      warp_reduce_argmin(msq, midx);
      if (rlane == 0 && p < 128) {
        s_path_min_sq[p] = msq;
        s_path_argmin[p] = (midx == INT_MAX) ? 0 : midx;
        s_path_on_route[p] = sp_on_route[static_cast<int64_t>(b) * M_paths + p];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int64_t base_p = static_cast<int64_t>(b) * P;
    bool any_off = false;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      float best_sq = INFINITY;
      int32_t best_idx = INT_MAX;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (argmin_better(s_or_sq[c][w], s_or_idx[c][w], best_sq, best_idx)) {
          best_sq = s_or_sq[c][w];
          best_idx = s_or_idx[c][w];
        }
      }
      if (best_idx == INT_MAX) best_idx = 0;
      const int32_t prior_idx = best_idx > 0 ? best_idx - 1 : 0;
      const float qxi = s_corners_x[c], qyi = s_corners_y[c];
      const float nx = rg_x[base_p + best_idx], ny = rg_y[base_p + best_idx];
      const float nvx = rg_dx[base_p + best_idx], nvy = rg_dy[base_p + best_idx];
      const float pvx = rg_dx[base_p + prior_idx], pvy = rg_dy[base_p + prior_idx];
      const float tex = qxi - nx, tey = qyi - ny;
      const float cp = tex * nvy - tey * nvx;
      const float cp_prior = tex * pvy - tey * pvx;
      const bool prior_same = (rg_ids[base_p + best_idx] == rg_ids[base_p + prior_idx]);
      const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
      const float sgn = sign_f32(chosen);
      const float dx = nx - qxi, dy = ny - qyi;
      const float dist = sqrtf(dx * dx + dy * dy) * sgn;
      if (dist > 0.0f) any_off = true;
    }
    out_offroad_v[b] = any_off ? 1.0f : 0.0f;
    out_offroad_m[b] = 1;
  }

  if (tid >= 160 && tid < 192) {
    const int32_t lane = tid - 160;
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
      float ww_dist = sqrtf(min_all);
      bool ww_valid = isfinite(ww_dist);
      out_ww_v[b] = (!ww_valid || ww_dist < 3.5f) ? 0.0f : ww_dist;
      out_ww_m[b] = ww_valid ? 1 : 0;

      float d_on = sqrtf(min_on);
      float d_off = sqrtf(min_off);
      bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
      float off_val = off_r ? d_on : 0.0f;
      bool off_valid = isfinite(off_val);
      out_offroute_v[b] = off_valid ? off_val : 0.0f;
      out_offroute_m[b] = off_valid ? 1 : 0;

      s_best_on_p = best_on_p;
      s_min_on_sq = min_on;
    }
    __syncwarp();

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
      if (bidx_s == INT_MAX) bidx_s = 0;
      if (bidx_e == INT_MAX) bidx_e = 0;
      const int32_t cidx = s_path_argmin[bp];
      const float start_d = sp_arc[prow + bidx_s];
      const float end_d = sp_arc[prow + bidx_e];
      const float curr_d = sp_arc[prow + cidx];
      const bool pvalid = isfinite(s_min_on_sq);
      const float denom = end_d - start_d;
      const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
      float prog = ((end_d == start_d) || (curr_d == end_d))
                       ? 1.0f
                       : __fdiv_rn(__fsub_rn(curr_d, start_d), safe_denom);
      out_prog_v[b] = pvalid ? prog : 0.0f;
      out_prog_m[b] = pvalid ? 1 : 0;
    }
  }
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
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(sim_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  const int32_t P = static_cast<int32_t>(rg_x.dimensions().back());
  auto spd = sp_x.dimensions();
  const int32_t L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
  const int32_t M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  const int32_t ts_is_scalar = (timestep.element_count() == 1) ? 1 : 0;
  if (B == 0 || N == 0 || T == 0 || P == 0 || M_paths == 0 || L_pts == 0) {
    return ffi::Error::Success();
  }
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
      B, N, T, P, M_paths, L_pts, ts_is_scalar, kim_dt, kim_max_acc, kim_max_steer, init_steps);
  return ffi::Error::Success();
}

// ============================================================================
// 4. Fused IN-PLACE apply_trajectory_update_to_state (0-ULP for ALL dynamics!)
// ============================================================================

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
  const int32_t n_blocks = (N + 31) >> 5;
  const int32_t b = blockIdx.x / n_blocks;
  const int32_t nb = blockIdx.x - b * n_blocks;
  if (b >= B) return;
  const int32_t i = nb * 32 + threadIdx.x;
  if (i >= N) return;

  const int32_t t_raw = ts_is_scalar ? timestep[0] : timestep[b];
  const int32_t t_cur = clamp_i32(t_raw, 0, T - 1);
  const int32_t t_next = clamp_i32(t_raw + 1, 0, T - 1);

  const int64_t bi = static_cast<int64_t>(b) * N + i;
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
  const int32_t ts_is_scalar = (timestep.element_count() == 1) ? 1 : 0;

  auto ensure_copy = [stream](const void* src, void* dst, size_t nbytes) {
    if (src != dst) cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
  };
  const size_t nf = sim_x.element_count() * sizeof(float);
  const size_t nb = sim_v.element_count() * sizeof(uint8_t);
  const size_t ni = sim_ts.element_count() * sizeof(int32_t);
  ensure_copy(sim_x.typed_data(), out_x->typed_data(), nf);
  ensure_copy(sim_y.typed_data(), out_y->typed_data(), nf);
  ensure_copy(sim_z.typed_data(), out_z->typed_data(), nf);
  ensure_copy(sim_vx.typed_data(), out_vx->typed_data(), nf);
  ensure_copy(sim_vy.typed_data(), out_vy->typed_data(), nf);
  ensure_copy(sim_yaw.typed_data(), out_yaw->typed_data(), nf);
  ensure_copy(sim_v.typed_data(), out_v->typed_data(), nb);
  ensure_copy(sim_ts.typed_data(), out_ts->typed_data(), ni);
  ensure_copy(sim_l.typed_data(), out_l->typed_data(), nf);
  ensure_copy(sim_w.typed_data(), out_w->typed_data(), nf);
  ensure_copy(sim_h.typed_data(), out_h->typed_data(), nf);

  const int32_t n_blocks = (N + 31) >> 5;
  scatter_step_inplace_kernel<<<B * n_blocks, 32, 0, stream>>>(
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
        if (perp > (hwa + rb) || along < -(hla + rb) || along > (lookahead_dist + hla + rb)) {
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
  if (B == 0 || N == 0 || N > 256) return ffi::Error::Success();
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
    if (best_t == INT_MAX) best_t = 0;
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
  if (BN == 0 || T == 0) return ffi::Error::Success();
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

  __shared__ float sx[256], sy[256], shl[256], shw[256], sc[256], ss[256], srb[256];
  __shared__ uint8_t sv[256];

  for (int32_t i = tid; i < N; i += blockDim.x) {
    float hli = 0.5f * fabsf(length[base + i]);
    float hwi = 0.5f * fabsf(width[base + i]);
    float yi = yaw[base + i];
    sx[i] = x[base + i]; sy[i] = y[base + i];
    shl[i] = hli; shw[i] = hwi;
    sc[i] = cosf(yi); ss[i] = sinf(yi);
    srb[i] = hli + hwi;
    sv[i] = valid[base + i];
  }
  __syncthreads();

  // Match OverlapMetric.compute_overlap:
  // pairwise_overlap[i, j] = has_overlap(i, j) & (i != j) & valid[i]
  // any_overlap[j] = any_i pairwise_overlap[i, j]
  for (int32_t j = tid; j < N; j += blockDim.x) {
    const float xb = sx[j], yb = sy[j], hlb = shl[j], hwb = shw[j];
    const float cb = sc[j], sb = ss[j], rb = srb[j];
    uint8_t hit = 0;
    if (hlb > 0.0f && hwb > 0.0f) {
      for (int32_t i = 0; i < N; ++i) {
        if (i == j || !sv[i]) continue;
        const float r_sum = srb[i] + rb;
        if (fabsf(xb - sx[i]) > r_sum || fabsf(yb - sy[i]) > r_sum) continue;
        if (shl[i] > 0.0f && shw[i] > 0.0f &&
            sat_overlap_boxes(sx[i], sy[i], shl[i], shw[i], sc[i], ss[i],
                              xb, yb, hlb, hwb, cb, sb)) {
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
  if (B == 0 || N == 0 || N > 256) return ffi::Error::Success();
  overlap_any_all_kernel<<<B, (N <= 128 ? 128 : 256), 0, stream>>>(
      x.typed_data(), y.typed_data(), length.typed_data(), width.typed_data(),
      yaw.typed_data(), reinterpret_cast<const uint8_t*>(valid.typed_data()),
      reinterpret_cast<uint8_t*>(out_any->typed_data()), B, N);
  return ffi::Error::Success();
}

}  // namespace

// ============================================================================
// XLA FFI Symbol Exports
// ============================================================================

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxOffroadAlgoFfi, OffroadAlgoImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Attr<float>("z_stretch"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxArgminMathFfi, ArgminMathImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Attr<float>("z_stretch"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxMetricsAll7SdcAlgoFfi, MetricsAll7SdcAlgoImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Attr<float>("kim_dt")
        .Attr<float>("kim_max_acc")
        .Attr<float>("kim_max_steer")
        .Attr<int32_t>("init_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxScatterStepInplaceFfi, ScatterStepInplaceImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // 0: sim_x
        .Arg<ffi::Buffer<ffi::F32>>()   // 1: sim_y
        .Arg<ffi::Buffer<ffi::F32>>()   // 2: sim_z
        .Arg<ffi::Buffer<ffi::F32>>()   // 3: sim_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // 4: sim_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // 5: sim_yaw
        .Arg<ffi::Buffer<ffi::PRED>>()  // 6: sim_v
        .Arg<ffi::Buffer<ffi::S32>>()   // 7: sim_ts
        .Arg<ffi::Buffer<ffi::F32>>()   // 8: sim_l
        .Arg<ffi::Buffer<ffi::F32>>()   // 9: sim_w
        .Arg<ffi::Buffer<ffi::F32>>()   // 10: sim_h
        .Arg<ffi::Buffer<ffi::F32>>()   // 11: log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // 12: log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // 13: log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // 14: log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // 15: log_yaw
        .Arg<ffi::Buffer<ffi::PRED>>()  // 16: log_v
        .Arg<ffi::Buffer<ffi::S32>>()   // 17: log_ts
        .Arg<ffi::Buffer<ffi::F32>>()   // 18: upd_x
        .Arg<ffi::Buffer<ffi::F32>>()   // 19: upd_y
        .Arg<ffi::Buffer<ffi::F32>>()   // 20: upd_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // 21: upd_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // 22: upd_yaw
        .Arg<ffi::Buffer<ffi::PRED>>()  // 23: is_controlled
        .Arg<ffi::Buffer<ffi::S32>>()   // 24: timestep
        .Ret<ffi::Buffer<ffi::F32>>()   // 0: out_x
        .Ret<ffi::Buffer<ffi::F32>>()   // 1: out_y
        .Ret<ffi::Buffer<ffi::F32>>()   // 2: out_z
        .Ret<ffi::Buffer<ffi::F32>>()   // 3: out_vx
        .Ret<ffi::Buffer<ffi::F32>>()   // 4: out_vy
        .Ret<ffi::Buffer<ffi::F32>>()   // 5: out_yaw
        .Ret<ffi::Buffer<ffi::PRED>>()  // 6: out_v
        .Ret<ffi::Buffer<ffi::S32>>()   // 7: out_ts
        .Ret<ffi::Buffer<ffi::F32>>()   // 8: out_l
        .Ret<ffi::Buffer<ffi::F32>>()   // 9: out_w
        .Ret<ffi::Buffer<ffi::F32>>()   // 10: out_h
        .Attr<int32_t>("allow_injection"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxIdmLeadFfi, IdmLeadImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_pts")
        .Attr<float>("lookahead_dist"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxProjectTrajFfi, ProjectTrajImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Attr<int32_t>("extrapolate_traj"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxOverlapAnyAllFfi, OverlapAnyAllImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::PRED>>());

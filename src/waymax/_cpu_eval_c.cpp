/*
 * Copyright 2026 waymaxFX Contributors.
 *
 * Licensed under the Waymax License Agreement for Non-commercial Use
 * (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at
 *
 *     https://github.com/waymo-research/waymax/blob/main/LICENSE
 *
 * High-throughput multi-threaded C++17/AVX2 CPU simulation, observation, and
 * metrics engine for waymaxFX (both direct Python C-API and XLA CPU FFI).
 *
 * Highlights:
 *   - Certified exact 32x32 + overflow + NaN 2D spatial roadgraph grid built
 *     once per scenario with AVX2 32-byte early-exit over rg_valid.
 *   - Exact 32-point chunk-AABB pruning for sdc_paths route metrics.
 *   - Compact (B, 6, T) SDC buffer in CpuSession (eliminating 240 MiB full
 *     sim_trajectory copies in reset() and step()).
 *   - Both algo_exact (0-ULP upstream non-FMA FP32 parity) and math_exact
 *     (IEEE-754 FP64 analytical bicycle ODE & continuous point-to-segment
 *     road-edge signed distance).
 *   - Zero CUDA, PyTorch, or NumPy C-API dependencies (uses Python buffer
 *     protocol + optional xla/ffi/api/ffi.h).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#define WM_CPU_HAVE_POSIX 1
#else
#define WM_CPU_HAVE_POSIX 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define WM_CPU_HAVE_X86_SIMD 1
static int g_has_avx2 = 0;
static int g_has_fma = 0;

static __attribute__((target("fma"))) inline float hw_fmaf(float a, float b, float c) {
  return std::fmaf(a, b, c);
}

static inline float xla_fmaf(float a, float b, float c) {
  if (g_has_fma) return hw_fmaf(a, b, c);
  return a * b + c;
}

static __attribute__((target("avx2"))) inline uint32_t avx2_nonzero_mask32(const uint8_t* ptr) {
  __m256i v32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  __m256i zr = _mm256_cmpeq_epi8(v32, _mm256_setzero_si256());
  return ~static_cast<uint32_t>(_mm256_movemask_epi8(zr));
}

static __attribute__((target("avx2"))) inline bool avx2_chunk32_bbox(
    const float* px, const float* py,
    float& out_mnx, float& out_mxx, float& out_mny, float& out_mxy) {
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  const __m256 vsign = _mm256_set1_ps(-0.0f);
  __m256 vmnx = _mm256_loadu_ps(px);
  __m256 vmxx = vmnx;
  __m256 vmny = _mm256_loadu_ps(py);
  __m256 vmxy = vmny;
  __m256 vbad = _mm256_or_ps(
      _mm256_cmp_ps(_mm256_andnot_ps(vsign, vmnx), vinf, _CMP_NLT_UQ),
      _mm256_cmp_ps(_mm256_andnot_ps(vsign, vmny), vinf, _CMP_NLT_UQ));
  for (int k = 8; k < 32; k += 8) {
    __m256 vx = _mm256_loadu_ps(px + k);
    __m256 vy = _mm256_loadu_ps(py + k);
    vmnx = _mm256_min_ps(vmnx, vx);
    vmxx = _mm256_max_ps(vmxx, vx);
    vmny = _mm256_min_ps(vmny, vy);
    vmxy = _mm256_max_ps(vmxy, vy);
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(_mm256_andnot_ps(vsign, vx), vinf, _CMP_NLT_UQ));
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(_mm256_andnot_ps(vsign, vy), vinf, _CMP_NLT_UQ));
  }
  if (_mm256_movemask_ps(vbad) != 0) return false;
  alignas(32) float bx0[8], bx1[8], by0[8], by1[8];
  _mm256_store_ps(bx0, vmnx); _mm256_store_ps(bx1, vmxx);
  _mm256_store_ps(by0, vmny); _mm256_store_ps(by1, vmxy);
  float mnx = bx0[0], mxx = bx1[0], mny = by0[0], mxy = by1[0];
  for (int k = 1; k < 8; ++k) {
    if (bx0[k] < mnx) mnx = bx0[k];
    if (bx1[k] > mxx) mxx = bx1[k];
    if (by0[k] < mny) mny = by0[k];
    if (by1[k] > mxy) mxy = by1[k];
  }
  out_mnx = mnx; out_mxx = mxx; out_mny = mny; out_mxy = mxy;
  return true;
}

static __attribute__((target("avx2"))) inline uint32_t avx2_road_edge_mask8(
    const uint8_t* rv, const int32_t* rt) {
  __m256i vt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rt));
  __m256i eq15 = _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(15));
  __m256i eq16 = _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(16));
  uint32_t tm = static_cast<uint32_t>(
      _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(eq15, eq16))));
  if (tm == 0u) return 0u;
  uint64_t rv8 = 0;
  std::memcpy(&rv8, rv, 8);
  if (rv8 == 0ULL) return 0u;
  uint32_t out = 0u;
  while (tm != 0u) {
    int b = __builtin_ctz(tm);
    tm &= tm - 1u;
    if (rv[b]) out |= (1u << b);
  }
  return out;
}

static __attribute__((target("avx2,fma"))) void avx2_fma_scan_topk_cell(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const bool finite_tau = std::isfinite(tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px + i);
    __m256 vy = _mm256_loadu_ps(py + i);
    __m256 dx = _mm256_sub_ps(vrx, vx);
    __m256 dy = _mm256_sub_ps(vry, vy);
    __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
    if (finite_tau) {
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vtau, _CMP_LE_OQ));
      if (mask == 0) continue;
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      while (mask != 0) {
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));
        mask &= mask - 1;
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          if (k <= tau_u32) {
            cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
          }
        }
      }
    } else {
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      for (int bit = 0; bit < 8; ++bit) {
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    float dx = rx - px[i], dy = ry - py[i];
    float d2 = std::fmaf(dx, dx, dy * dy);
    if (std::isfinite(d2) && (!finite_tau || d2 <= tau_f)) {
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]));
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_ed_cell_4corners(
    const float* px_p, const float* py_p, const float* pz_p, const int32_t* pi_p,
    int32_t s0, int32_t s1, float qz, const float qx[4], const float qy[4],
    float bd[4], int32_t bi[4]) {
  const __m256 vqz = _mm256_set1_ps(qz);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 vqx0 = _mm256_set1_ps(qx[0]), vqy0 = _mm256_set1_ps(qy[0]);
  const __m256 vqx1 = _mm256_set1_ps(qx[1]), vqy1 = _mm256_set1_ps(qy[1]);
  const __m256 vqx2 = _mm256_set1_ps(qx[2]), vqy2 = _mm256_set1_ps(qy[2]);
  const __m256 vqx3 = _mm256_set1_ps(qx[3]), vqy3 = _mm256_set1_ps(qy[3]);
  __m256 vbd0 = _mm256_set1_ps(bd[0]), vbd1 = _mm256_set1_ps(bd[1]);
  __m256 vbd2 = _mm256_set1_ps(bd[2]), vbd3 = _mm256_set1_ps(bd[3]);

  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px_p + i);
    __m256 vy = _mm256_loadu_ps(py_p + i);
    __m256 dz = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pz_p + i), vqz), v2);
    __m256 dz2 = _mm256_mul_ps(dz, dz);

#define WM_AVX2_ED_CORNER(C, VQX, VQY, VBD)                                        \
  do {                                                                              \
    __m256 dx = _mm256_sub_ps(vx, (VQX));                                           \
    __m256 dy = _mm256_sub_ps(vy, (VQY));                                           \
    __m256 sq = _mm256_add_ps(                                                      \
        _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), dz2);          \
    int mask = _mm256_movemask_ps(_mm256_cmp_ps(sq, (VBD), _CMP_NGT_UQ));           \
    if (mask != 0) {                                                                \
      alignas(32) float buf[8];                                                     \
      _mm256_store_ps(buf, sq);                                                     \
      while (mask != 0) {                                                           \
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));                       \
        mask &= mask - 1;                                                           \
        float v = std::isnan(buf[bit]) ? -INFINITY : buf[bit];                      \
        int32_t pi = pi_p[i + bit];                                                 \
        if ((v < bd[(C)]) | ((v == bd[(C)]) & (pi < bi[(C)]))) {                    \
          bd[(C)] = v;                                                              \
          bi[(C)] = pi;                                                             \
        }                                                                           \
      }                                                                             \
      (VBD) = _mm256_set1_ps(bd[(C)]);                                              \
    }                                                                               \
  } while (0)
    WM_AVX2_ED_CORNER(0, vqx0, vqy0, vbd0);
    WM_AVX2_ED_CORNER(1, vqx1, vqy1, vbd1);
    WM_AVX2_ED_CORNER(2, vqx2, vqy2, vbd2);
    WM_AVX2_ED_CORNER(3, vqx3, vqy3, vbd3);
#undef WM_AVX2_ED_CORNER
  }
  for (; i < s1; ++i) {
    const float px = px_p[i], py = py_p[i];
    const float dz = (pz_p[i] - qz) * 2.0f;
    const float dz2 = dz * dz;
    const int32_t pi = pi_p[i];
    for (int c = 0; c < 4; ++c) {
      const float dx = px - qx[c], dy = py - qy[c];
      const float raw = dx * dx + dy * dy + dz2;
      const float sq = std::isnan(raw) ? -INFINITY : raw;
      if ((sq < bd[c]) | ((sq == bd[c]) & (pi < bi[c]))) {
        bd[c] = sq;
        bi[c] = pi;
      }
    }
  }
}

static __attribute__((target("avx2,fma"))) bool avx2_fma_rescore_prev_hist(
    const float* px, const float* py, const int32_t* pidx, int32_t K,
    float rx, float ry, float scale, int32_t num_buckets,
    uint64_t* cand, uint16_t* bkt, uint16_t* cnt, uint32_t& out_max_u32) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vsc = _mm256_set1_ps(scale);
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i vhi = _mm256_set1_epi32(num_buckets - 1);
  const __m256i vzi = _mm256_setzero_si256();
  __m256 vmax = _mm256_setzero_ps();
  __m256 vbad = _mm256_setzero_ps();
  int32_t i = 0;
  for (; i + 8 <= K; i += 8) {
    __m256 dx = _mm256_sub_ps(vrx, _mm256_loadu_ps(px + i));
    __m256 dy = _mm256_sub_ps(vry, _mm256_loadu_ps(py + i));
    __m256 d2 = _mm256_add_ps(_mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy)), vzero);
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(d2, vinf, _CMP_NLT_UQ));
    vmax = _mm256_max_ps(vmax, d2);
    __m256i vb = _mm256_min_epi32(vhi, _mm256_max_epi32(vzi, _mm256_cvttps_epi32(_mm256_mul_ps(d2, vsc))));
    alignas(32) uint32_t ubuf[8];
    alignas(32) int32_t bbuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ubuf), _mm256_castps_si256(d2));
    _mm256_store_si256(reinterpret_cast<__m256i*>(bbuf), vb);
    for (int bit = 0; bit < 8; ++bit) {
      const int32_t sl = i + bit;
      cand[sl] = (static_cast<uint64_t>(ubuf[bit]) << 32) |
                 (static_cast<uint64_t>(static_cast<uint32_t>(pidx[sl])) << 16) |
                 static_cast<uint64_t>(static_cast<uint32_t>(sl));
      const uint16_t bk = static_cast<uint16_t>(bbuf[bit]);
      bkt[sl] = bk;
      cnt[bk]++;
    }
  }
  if (_mm256_movemask_ps(vbad) != 0) return false;
  alignas(32) float mbuf[8];
  _mm256_store_ps(mbuf, vmax);
  float mf = 0.0f;
  for (int b = 0; b < 8; ++b) if (mbuf[b] > mf) mf = mbuf[b];
  for (; i < K; ++i) {
    const float dx = rx - px[i], dy = ry - py[i];
    const float d2 = std::fmaf(dx, dx, dy * dy) + 0.0f;
    if (!std::isfinite(d2)) return false;
    if (d2 > mf) mf = d2;
    uint32_t k;
    std::memcpy(&k, &d2, 4);
    cand[i] = (static_cast<uint64_t>(k) << 32) |
              (static_cast<uint64_t>(static_cast<uint32_t>(pidx[i])) << 16) |
              static_cast<uint64_t>(static_cast<uint32_t>(i));
    int bk = static_cast<int>(d2 * scale);
    if (bk < 0) bk = 0;
    else if (bk >= num_buckets) bk = num_buckets - 1;
    bkt[i] = static_cast<uint16_t>(bk);
    cnt[bk]++;
  }
  if (!std::isfinite(mf)) return false;
  float mfp = mf + 0.0f;
  std::memcpy(&out_max_u32, &mfp, 4);
  return true;
}

static __attribute__((target("avx2"))) bool avx2_rescore_prev_hist(
    const float* px, const float* py, const int32_t* pidx, int32_t K,
    float rx, float ry, float scale, int32_t num_buckets,
    uint64_t* cand, uint16_t* bkt, uint16_t* cnt, uint32_t& out_max_u32) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vsc = _mm256_set1_ps(scale);
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i vhi = _mm256_set1_epi32(num_buckets - 1);
  const __m256i vzi = _mm256_setzero_si256();
  __m256 vmax = _mm256_setzero_ps();
  __m256 vbad = _mm256_setzero_ps();
  int32_t i = 0;
  for (; i + 8 <= K; i += 8) {
    __m256 dx = _mm256_sub_ps(vrx, _mm256_loadu_ps(px + i));
    __m256 dy = _mm256_sub_ps(vry, _mm256_loadu_ps(py + i));
    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), vzero);
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(d2, vinf, _CMP_NLT_UQ));
    vmax = _mm256_max_ps(vmax, d2);
    __m256i vb = _mm256_min_epi32(vhi, _mm256_max_epi32(vzi, _mm256_cvttps_epi32(_mm256_mul_ps(d2, vsc))));
    alignas(32) uint32_t ubuf[8];
    alignas(32) int32_t bbuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ubuf), _mm256_castps_si256(d2));
    _mm256_store_si256(reinterpret_cast<__m256i*>(bbuf), vb);
    for (int bit = 0; bit < 8; ++bit) {
      const int32_t sl = i + bit;
      cand[sl] = (static_cast<uint64_t>(ubuf[bit]) << 32) |
                 (static_cast<uint64_t>(static_cast<uint32_t>(pidx[sl])) << 16) |
                 static_cast<uint64_t>(static_cast<uint32_t>(sl));
      const uint16_t bk = static_cast<uint16_t>(bbuf[bit]);
      bkt[sl] = bk;
      cnt[bk]++;
    }
  }
  if (_mm256_movemask_ps(vbad) != 0) return false;
  alignas(32) float mbuf[8];
  _mm256_store_ps(mbuf, vmax);
  float mf = 0.0f;
  for (int b = 0; b < 8; ++b) if (mbuf[b] > mf) mf = mbuf[b];
  for (; i < K; ++i) {
    const float dx = rx - px[i], dy = ry - py[i];
    const float d2 = (dx * dx + dy * dy) + 0.0f;
    if (!std::isfinite(d2)) return false;
    if (d2 > mf) mf = d2;
    uint32_t k;
    std::memcpy(&k, &d2, 4);
    cand[i] = (static_cast<uint64_t>(k) << 32) |
              (static_cast<uint64_t>(static_cast<uint32_t>(pidx[i])) << 16) |
              static_cast<uint64_t>(static_cast<uint32_t>(i));
    int bk = static_cast<int>(d2 * scale);
    if (bk < 0) bk = 0;
    else if (bk >= num_buckets) bk = num_buckets - 1;
    bkt[i] = static_cast<uint16_t>(bk);
    cnt[bk]++;
  }
  if (!std::isfinite(mf)) return false;
  float mfp = mf + 0.0f;
  std::memcpy(&out_max_u32, &mfp, 4);
  return true;
}

static __attribute__((target("avx2,fma"))) void avx2_fma_scan_topk_cell_bitset(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    float pqx, float pqy, float prev_tau_f,
    const uint64_t* prev_bits, std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const __m256 vpqx = _mm256_set1_ps(pqx);
  const __m256 vpqy = _mm256_set1_ps(pqy);
  const __m256 vptau = _mm256_set1_ps(prev_tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    const __m256 vx = _mm256_loadu_ps(px + i);
    const __m256 vy = _mm256_loadu_ps(py + i);
    const __m256 dx = _mm256_sub_ps(vrx, vx);
    const __m256 dy = _mm256_sub_ps(vry, vy);
    const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
    const __m256 m_new = _mm256_cmp_ps(d2, vtau, _CMP_LE_OQ);
    const __m256 dxp = _mm256_sub_ps(vpqx, vx);
    const __m256 dyp = _mm256_sub_ps(vpqy, vy);
    const __m256 d2p = _mm256_fmadd_ps(dxp, dxp, _mm256_mul_ps(dyp, dyp));
    const __m256 m_out = _mm256_cmp_ps(d2p, vptau, _CMP_GE_OQ);
    int mask = _mm256_movemask_ps(_mm256_and_ps(m_new, m_out));
    if (mask == 0) continue;
    alignas(32) float buf[8];
    _mm256_store_ps(buf, d2);
    while (mask != 0) {
      const int bit = __builtin_ctz(static_cast<uint32_t>(mask));
      mask &= mask - 1;
      const int32_t idx = pidx[i + bit];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      const float v = buf[bit];
      if (std::isfinite(v)) {
        uint32_t k;
        float vp = v + 0.0f;
        std::memcpy(&k, &vp, 4);
        if (k <= tau_u32) {
          cand.push_back((static_cast<uint64_t>(k) << 32) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 16) | 0xFFFFULL);
        }
      }
    }
  }
  for (; i < s1; ++i) {
    const float vx = px[i], vy = py[i];
    const float dx = rx - vx, dy = ry - vy;
    const float d2 = std::fmaf(dx, dx, dy * dy);
    if (d2 <= tau_f && std::isfinite(d2)) {
      const float dxp = pqx - vx, dyp = pqy - vy;
      const float d2p = std::fmaf(dxp, dxp, dyp * dyp);
      if (d2p < prev_tau_f) continue;
      const int32_t idx = pidx[i];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) |
                       (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 16) | 0xFFFFULL);
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_topk_cell_bitset(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    float pqx, float pqy, float prev_tau_f,
    const uint64_t* prev_bits, std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const __m256 vpqx = _mm256_set1_ps(pqx);
  const __m256 vpqy = _mm256_set1_ps(pqy);
  const __m256 vptau = _mm256_set1_ps(prev_tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    const __m256 vx = _mm256_loadu_ps(px + i);
    const __m256 vy = _mm256_loadu_ps(py + i);
    const __m256 dx = _mm256_sub_ps(vrx, vx);
    const __m256 dy = _mm256_sub_ps(vry, vy);
    const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    const __m256 m_new = _mm256_cmp_ps(d2, vtau, _CMP_LE_OQ);
    const __m256 dxp = _mm256_sub_ps(vpqx, vx);
    const __m256 dyp = _mm256_sub_ps(vpqy, vy);
    const __m256 d2p = _mm256_add_ps(_mm256_mul_ps(dxp, dxp), _mm256_mul_ps(dyp, dyp));
    const __m256 m_out = _mm256_cmp_ps(d2p, vptau, _CMP_GE_OQ);
    int mask = _mm256_movemask_ps(_mm256_and_ps(m_new, m_out));
    if (mask == 0) continue;
    alignas(32) float buf[8];
    _mm256_store_ps(buf, d2);
    while (mask != 0) {
      const int bit = __builtin_ctz(static_cast<uint32_t>(mask));
      mask &= mask - 1;
      const int32_t idx = pidx[i + bit];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      const float v = buf[bit];
      if (std::isfinite(v)) {
        uint32_t k;
        float vp = v + 0.0f;
        std::memcpy(&k, &vp, 4);
        if (k <= tau_u32) {
          cand.push_back((static_cast<uint64_t>(k) << 32) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 16) | 0xFFFFULL);
        }
      }
    }
  }
  for (; i < s1; ++i) {
    const float vx = px[i], vy = py[i];
    const float dx = rx - vx, dy = ry - vy;
    const float d2 = dx * dx + dy * dy;
    if (d2 <= tau_f && std::isfinite(d2)) {
      const float dxp = pqx - vx, dyp = pqy - vy;
      const float d2p = dxp * dxp + dyp * dyp;
      if (d2p < prev_tau_f) continue;
      const int32_t idx = pidx[i];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) |
                       (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 16) | 0xFFFFULL);
      }
    }
  }
}

static __attribute__((target("avx2"))) inline uint32_t avx2_classify_tk8(
    const float* px, const float* py, float ox, float oy, uint16_t out_c[8]) {
  const __m256 vox = _mm256_set1_ps(ox);
  const __m256 voy = _mm256_set1_ps(oy);
  const __m256 vinv = _mm256_set1_ps(0.125f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 v64 = _mm256_set1_ps(64.0f);
  __m256 fx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px), vox), vinv);
  __m256 fy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(py), voy), vinv);
  __m256 ok = _mm256_and_ps(
      _mm256_and_ps(_mm256_cmp_ps(fx, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fx, v64, _CMP_LT_OQ)),
      _mm256_and_ps(_mm256_cmp_ps(fy, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fy, v64, _CMP_LT_OQ)));
  uint32_t ok_mask = static_cast<uint32_t>(_mm256_movemask_ps(ok));
  if (ok_mask != 0u) {
    __m256i ix = _mm256_cvttps_epi32(fx);
    __m256i iy = _mm256_cvttps_epi32(fy);
    __m256i ic = _mm256_or_si256(_mm256_slli_epi32(iy, 6), ix);
    alignas(32) int32_t cbuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(cbuf), ic);
    for (int k = 0; k < 8; ++k) out_c[k] = static_cast<uint16_t>(cbuf[k]);
  }
  return ok_mask;
}

static __attribute__((target("avx2"))) void avx2_copy_rows_h11_f32(
    float* __restrict__ dst_b, const float* __restrict__ src_b, int32_t N, int32_t T) {
  for (int32_t n = 0; n < N; ++n) {
    const float* s = src_b + static_cast<int64_t>(n) * T;
    float* d = dst_b + static_cast<int64_t>(n) * 11;
    __m256 v0 = _mm256_loadu_ps(s);
    __m128 v1 = _mm_loadu_ps(s + 7);
    _mm256_storeu_ps(d, v0);
    _mm_storeu_ps(d + 7, v1);
  }
}

static __attribute__((target("avx2"))) void avx2_fill_rows_h11_f32(
    float* __restrict__ dst_b, const float* __restrict__ src_b, int32_t N, int32_t T, int32_t t0_dim) {
  for (int32_t n = 0; n < N; ++n) {
    const float v = src_b[static_cast<int64_t>(n) * T + t0_dim];
    float* d = dst_b + static_cast<int64_t>(n) * 11;
    _mm256_storeu_ps(d, _mm256_set1_ps(v));
    _mm_storeu_ps(d + 7, _mm_set1_ps(v));
  }
}

static __attribute__((target("avx2"))) void avx2_scan_topk_cell(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const bool finite_tau = std::isfinite(tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px + i);
    __m256 vy = _mm256_loadu_ps(py + i);
    __m256 dx = _mm256_sub_ps(vx, vrx);
    __m256 dy = _mm256_sub_ps(vy, vry);
    __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    if (finite_tau) {
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vtau, _CMP_LE_OQ));
      if (mask == 0) continue;
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      while (mask != 0) {
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));
        mask &= mask - 1;
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          if (k <= tau_u32) {
            cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
          }
        }
      }
    } else {
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      for (int bit = 0; bit < 8; ++bit) {
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    float dx = px[i] - rx, dy = py[i] - ry;
    float d2 = dx * dx + dy * dy;
    if (std::isfinite(d2) && (!finite_tau || d2 <= tau_f)) {
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]));
      }
    }
  }
}
#else
#define WM_CPU_HAVE_X86_SIMD 0
static inline float xla_fmaf(float a, float b, float c) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return std::fmaf(a, b, c);
#else
  return a * b + c;
#endif
}
#endif

#ifdef WAYMAX_HAVE_XLA_FFI
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr double kPiD = 3.14159265358979323846;
constexpr double kTwoPiD = 6.28318530717958647692;
constexpr float kSpeedLimit = 0.6f;
constexpr float kKimEpsilon = 1e-3f;
constexpr float kEps = 1e-10f;
constexpr double kEpsD = 1e-10;

constexpr int32_t kGridG = 32;
constexpr int32_t kGridCellsReg = kGridG * kGridG;  // 1024
constexpr int32_t kCellOverflow = 1024;
constexpr int32_t kCellNan = 1025;
constexpr int32_t kNumGridCells = 1026;
constexpr int32_t kCellOffStride = 1027;
constexpr float kGridCellSize = 16.0f;
constexpr float kGridInvCellSize = 0.0625f;
constexpr float kGridHalfSpan = 256.0f;
constexpr float kGridFullSpan = 512.0f;

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline int32_t safe_floor_clamp(double v, int32_t lo, int32_t hi) {
  if (!(v > static_cast<double>(lo))) return lo;
  if (v >= static_cast<double>(hi)) return hi;
  return static_cast<int32_t>(std::floor(v));
}

static inline bool is_road_edge_type(int32_t t) {
  return (t == 15) | (t == 16);
}

static inline float clamp_nan_f32(float x, float lo, float hi) {
  if (std::isnan(x)) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline float cos_exact_f32(float x) {
  return static_cast<float>(std::cos(static_cast<double>(x)));
}

static inline float sin_exact_f32(float x) {
  return static_cast<float>(std::sin(static_cast<double>(x)));
}

static inline float atan2_exact_f32(float y, float x) {
  return std::atan2(y, x);
}

static inline float wrap_yaw_f32(float a) {
  if (std::isnan(a) || std::isinf(a)) return std::numeric_limits<float>::quiet_NaN();
  float x = a + kPi;
  float r = std::fmod(x, kTwoPi);
  if (r < 0.0f) r += kTwoPi;
  if (r == kTwoPi) r = 0.0f;
  r += 0.0f;
  return r - kPi;
}

static inline double wrap_yaw_f64(double a) {
  if (std::isnan(a) || std::isinf(a)) return std::numeric_limits<double>::quiet_NaN();
  double x = a + kPiD;
  double r = std::fmod(x, kTwoPiD);
  if (r < 0.0) r += kTwoPiD;
  if (r == kTwoPiD) r = 0.0;
  return r - kPiD;
}

static inline float canonicalize_sq_f32(float sq) {
  return std::isnan(sq) ? -INFINITY : sq;
}

static inline bool argmin_better_f32(float d_new, int32_t i_new, float d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

static inline bool argmin_better_f64(double d_new, int32_t i_new, double d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

static inline float sign_f32(float x) {
  if (std::isnan(x)) return x;
  return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

static inline uint32_t float_to_u32(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
}

static inline uint32_t rg_dist_key_u32(float rx, float ry, float px, float py, uint8_t valid) {
  if (!valid) return 0x7F800000u;  // +inf
  const float dx = rx - px;
  const float dy = ry - py;
  const float d2 = xla_fmaf(dx, dx, dy * dy);
  if (std::isnan(d2)) return 0x7FC00000u;  // canonical +NaN (strictly after +inf)
  return float_to_u32(d2 + 0.0f);
}

static inline int32_t classify_rg_cell(float px, float py, float pz, float ox, float oy) {
  const double fx = (static_cast<double>(px) - static_cast<double>(ox)) * static_cast<double>(kGridInvCellSize);
  const double fy = (static_cast<double>(py) - static_cast<double>(oy)) * static_cast<double>(kGridInvCellSize);
  if (__builtin_expect((fx >= 0.0) & (fx < 32.0) & (fy >= 0.0) & (fy < 32.0) & (pz == pz), 1)) {
    return (static_cast<int32_t>(fy) << 5) | static_cast<int32_t>(fx);
  }
  if (std::isnan(px) || std::isnan(py) || std::isnan(pz)) return kCellNan;
  return kCellOverflow;
}

static inline uint32_t range_mask_u32(int32_t lo, int32_t hi) {
  const uint32_t w = static_cast<uint32_t>(hi - lo + 1);
  const uint32_t ones = (w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
  return ones << static_cast<uint32_t>(lo);
}

static inline double box_cell_min_sq_2d(
    double qx_min, double qx_max, double qy_min, double qy_max,
    double ox, double oy, int32_t gx, int32_t gy) {
  const double rx_lo = qx_min - ox;
  const double rx_hi = qx_max - ox;
  const double ry_lo = qy_min - oy;
  const double ry_hi = qy_max - oy;
  if (!std::isfinite(rx_lo) || !std::isfinite(rx_hi) ||
      !std::isfinite(ry_lo) || !std::isfinite(ry_hi)) {
    return 0.0;
  }
  const double c_x_lo = static_cast<double>(gx) * static_cast<double>(kGridCellSize);
  const double c_x_hi = c_x_lo + static_cast<double>(kGridCellSize);
  const double c_y_lo = static_cast<double>(gy) * static_cast<double>(kGridCellSize);
  const double c_y_hi = c_y_lo + static_cast<double>(kGridCellSize);
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_lo), std::fabs(rx_hi));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_lo), std::fabs(ry_hi));
  const double dx_raw = (rx_hi < c_x_lo) ? (c_x_lo - rx_hi) : ((rx_lo > c_x_hi) ? (rx_lo - c_x_hi) : 0.0);
  const double dy_raw = (ry_hi < c_y_lo) ? (c_y_lo - ry_hi) : ((ry_lo > c_y_hi) ? (ry_lo - c_y_hi) : 0.0);
  const double dx = (dx_raw > mx) ? (dx_raw - mx) : 0.0;
  const double dy = (dy_raw > my) ? (dy_raw - my) : 0.0;
  return dx * dx + dy * dy;
}

static inline double box_ring_lb_sq_2d(
    double qx_min, double qx_max, double qy_min, double qy_max,
    double ox, double oy, int32_t gcx, int32_t gcy, int32_t r_next) {
  const double rx_lo = qx_min - ox;
  const double rx_hi = qx_max - ox;
  const double ry_lo = qy_min - oy;
  const double ry_hi = qy_max - oy;
  if (!std::isfinite(rx_lo) || !std::isfinite(rx_hi) ||
      !std::isfinite(ry_lo) || !std::isfinite(ry_hi)) {
    return 0.0;
  }
  const int32_t lo_x = std::max(0, gcx - (r_next - 1));
  const int32_t hi_x = std::min(kGridG, gcx + r_next);
  const int32_t lo_y = std::max(0, gcy - (r_next - 1));
  const int32_t hi_y = std::min(kGridG, gcy + r_next);
  const double bx_lo = static_cast<double>(lo_x) * static_cast<double>(kGridCellSize);
  const double bx_hi = static_cast<double>(hi_x) * static_cast<double>(kGridCellSize);
  const double by_lo = static_cast<double>(lo_y) * static_cast<double>(kGridCellSize);
  const double by_hi = static_cast<double>(hi_y) * static_cast<double>(kGridCellSize);
  const double d_raw = std::min(std::min(rx_lo - bx_lo, bx_hi - rx_hi),
                                std::min(ry_lo - by_lo, by_hi - ry_hi));
  const double m = 1e-4 + 1e-6 * std::max(std::max(std::fabs(rx_lo), std::fabs(rx_hi)),
                                            std::max(std::fabs(ry_lo), std::fabs(ry_hi)));
  const double d = d_raw - m;
  if (!(d > 0.0)) return 0.0;
  return d * d * 0.9995;
}

static inline double box_overflow_lb_sq_2d(
    double qx_min, double qx_max, double qy_min, double qy_max, double ox, double oy) {
  const double rx_lo = qx_min - ox;
  const double rx_hi = qx_max - ox;
  const double ry_lo = qy_min - oy;
  const double ry_hi = qy_max - oy;
  if (!std::isfinite(rx_lo) || !std::isfinite(rx_hi) ||
      !std::isfinite(ry_lo) || !std::isfinite(ry_hi)) {
    return 0.0;
  }
  const double span = static_cast<double>(kGridFullSpan);
  const double d_raw = std::min(
      std::min(rx_lo, span - rx_hi),
      std::min(ry_lo, span - ry_hi));
  const double m = 1e-4 + 1e-6 * std::max(std::max(std::fabs(rx_lo), std::fabs(rx_hi)),
                                            std::max(std::fabs(ry_lo), std::fabs(ry_hi)));
  const double d = d_raw - m;
  if (!(d > 0.0)) return 0.0;
  return d * d * 0.9995;
}

/* ---------------- Persistent Adaptive POSIX Thread Pool ---------------- */

struct ParallelTask {
  void (*fn)(void* ctx, int start, int end);
  void* ctx;
  int total;
  int chunk;
  std::atomic<int> next_idx{0};
};

class CpuThreadPool {
 public:
  std::atomic<int> desired_threads{1};
#if WM_CPU_HAVE_POSIX
  pthread_mutex_t call_mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t cv_start = PTHREAD_COND_INITIALIZER;
  pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
  std::vector<pthread_t> workers;
  std::atomic<ParallelTask*> cur_task{nullptr};
  std::atomic<int> gen{0};
  std::atomic<int> active{0};
  std::atomic<int> sleeping{0};
  std::atomic<bool> stopping{false};

  void atfork_prepare() {
    pthread_mutex_lock(&call_mu);
    pthread_mutex_lock(&mu);
  }

  void atfork_parent() {
    pthread_mutex_unlock(&mu);
    pthread_mutex_unlock(&call_mu);
  }

  void atfork_child() {
    pthread_mutex_init(&call_mu, nullptr);
    pthread_mutex_init(&mu, nullptr);
    pthread_cond_init(&cv_start, nullptr);
    pthread_cond_init(&cv_done, nullptr);
    workers.clear();
    cur_task.store(nullptr, std::memory_order_relaxed);
    gen.store(0, std::memory_order_relaxed);
    active.store(0, std::memory_order_relaxed);
    sleeping.store(0, std::memory_order_relaxed);
    stopping.store(false, std::memory_order_relaxed);
  }

  static inline void cpu_relax() {
#if WM_CPU_HAVE_X86_SIMD
    _mm_pause();
#endif
  }

  static void* worker_main(void* arg) {
    auto* self = static_cast<CpuThreadPool*>(arg);
    int my_gen = 0;
    for (;;) {
      // Brief hybrid spin (~15 us) so tight loops wake quickly without
      // causing OS scheduler spin convoys on busy multi-tenant servers!
      int cur_g = self->gen.load(std::memory_order_acquire);
      if (cur_g == my_gen && !self->stopping.load(std::memory_order_relaxed)) {
        for (int sp = 0; sp < 2000; ++sp) {
          cpu_relax();
          cur_g = self->gen.load(std::memory_order_acquire);
          if (cur_g != my_gen || self->stopping.load(std::memory_order_relaxed)) break;
        }
      }
      if (cur_g == my_gen && !self->stopping.load(std::memory_order_relaxed)) {
        pthread_mutex_lock(&self->mu);
        self->sleeping.fetch_add(1, std::memory_order_seq_cst);
        while (self->gen.load(std::memory_order_seq_cst) == my_gen &&
               !self->stopping.load(std::memory_order_acquire)) {
          pthread_cond_wait(&self->cv_start, &self->mu);
        }
        self->sleeping.fetch_sub(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&self->mu);
      }
      if (self->stopping.load(std::memory_order_acquire)) break;
      my_gen = self->gen.load(std::memory_order_acquire);
      ParallelTask* task = self->cur_task.load(std::memory_order_acquire);

      if (task != nullptr) {
        run_task_slice(task);
      }

      if (self->active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        pthread_mutex_lock(&self->mu);
        pthread_cond_signal(&self->cv_done);
        pthread_mutex_unlock(&self->mu);
      }
    }
    return nullptr;
  }

  void ensure_started(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    int need_workers = n_threads - 1;
    if (static_cast<int>(workers.size()) == need_workers) return;
    stop_workers_locked();
    stopping.store(false, std::memory_order_release);
    workers.reserve(need_workers);
    for (int i = 0; i < need_workers; ++i) {
      pthread_t th;
      if (pthread_create(&th, nullptr, worker_main, this) == 0) {
        workers.push_back(th);
      }
    }
  }

  void stop_workers_locked() {
    if (workers.empty()) return;
    pthread_mutex_lock(&mu);
    stopping.store(true, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_seq_cst);
    pthread_cond_broadcast(&cv_start);
    pthread_mutex_unlock(&mu);
    for (pthread_t th : workers) {
      pthread_join(th, nullptr);
    }
    workers.clear();
    gen.store(0, std::memory_order_release);
    active.store(0, std::memory_order_release);
    sleeping.store(0, std::memory_order_release);
    stopping.store(false, std::memory_order_release);
  }
#endif

  static void run_task_slice(ParallelTask* task) {
    const int tot = task->total;
    const int ch = task->chunk;
    for (;;) {
      int i0 = task->next_idx.fetch_add(ch, std::memory_order_relaxed);
      if (i0 >= tot) break;
      int i1 = (i0 + ch < tot) ? (i0 + ch) : tot;
      task->fn(task->ctx, i0, i1);
    }
  }

  void parallel_for(int total, int chunk, void (*fn)(void*, int, int), void* ctx) {
    if (total <= 0) return;
    int n_th = desired_threads.load(std::memory_order_relaxed);
    if (n_th <= 1 || total <= chunk) {
      fn(ctx, 0, total);
      return;
    }
#if WM_CPU_HAVE_POSIX
    pthread_mutex_lock(&call_mu);
    ensure_started(n_th);
    if (workers.empty()) {
      pthread_mutex_unlock(&call_mu);
      fn(ctx, 0, total);
      return;
    }
    ParallelTask task;
    task.fn = fn;
    task.ctx = ctx;
    task.total = total;
    task.chunk = std::max(1, chunk);
    task.next_idx.store(0, std::memory_order_relaxed);

    cur_task.store(&task, std::memory_order_release);
    active.store(static_cast<int>(workers.size()), std::memory_order_release);
    gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0) {
      pthread_mutex_lock(&mu);
      pthread_cond_broadcast(&cv_start);
      pthread_mutex_unlock(&mu);
    }

    run_task_slice(&task);

    // Brief spin waiting for workers to finish before sleeping on cv_done.
    for (int sp = 0; sp < 1000 && active.load(std::memory_order_acquire) > 0; ++sp) {
      cpu_relax();
    }
    if (active.load(std::memory_order_acquire) > 0) {
      pthread_mutex_lock(&mu);
      while (active.load(std::memory_order_acquire) > 0) {
        pthread_cond_wait(&cv_done, &mu);
      }
      pthread_mutex_unlock(&mu);
    }
    cur_task.store(nullptr, std::memory_order_release);
    pthread_mutex_unlock(&call_mu);
#else
    fn(ctx, 0, total);
#endif
  }

  void shutdown() {
#if WM_CPU_HAVE_POSIX
    pthread_mutex_lock(&call_mu);
    stop_workers_locked();
    pthread_mutex_unlock(&call_mu);
#endif
  }
};

static CpuThreadPool g_pool;

/* ---------------- Exact Upstream 4-Corner SAT Overlap ---------------- */

static inline bool upstream_axis_overlap_f32(
    float nx, float ny,
    float ax0, float ay0, float ax1, float ay1,
    float ax2, float ay2, float ax3, float ay3,
    float bx0, float by0, float bx1, float by1,
    float bx2, float by2, float bx3, float by3) {
  float a0 = ax0 * nx + ay0 * ny;
  float a1 = ax1 * nx + ay1 * ny;
  float a2 = ax2 * nx + ay2 * ny;
  float a3 = ax3 * nx + ay3 * ny;
  float b0 = bx0 * nx + by0 * ny;
  float b1 = bx1 * nx + by1 * ny;
  float b2 = bx2 * nx + by2 * ny;
  float b3 = bx3 * nx + by3 * ny;
  float min_a = std::min(std::min(a0, a1), std::min(a2, a3));
  float max_a = std::max(std::max(a0, a1), std::max(a2, a3));
  float min_b = std::min(std::min(b0, b1), std::min(b2, b3));
  float max_b = std::max(std::max(b0, b1), std::max(b2, b3));
  return (std::min(max_a, max_b) - std::max(min_a, min_b)) > 0.0f;
}

static inline bool upstream_overlap_boxes_f32(
    float xa, float ya, float la, float wa, float ca, float sa,
    float xb, float yb, float lb, float wb, float cb, float sb) {
  if (!(xa == xa && ya == ya && la == la && wa == wa && ca == ca && sa == sa &&
        xb == xb && yb == yb && lb == lb && wb == wb && cb == cb && sb == sb)) {
    return false;
  }
  if (la == 0.0f || wa == 0.0f || lb == 0.0f || wb == 0.0f) return false;
  const float hla = la * 0.5f, hwa = wa * 0.5f;
  const float lca = hla * ca, lsa = hla * sa;
  const float wca = hwa * ca, wsa = hwa * sa;
  const float ax0 = (lca + wsa) + xa, ay0 = (lsa - wca) + ya;
  const float ax1 = (lca - wsa) + xa, ay1 = (lsa + wca) + ya;
  const float ax2 = (-lca - wsa) + xa, ay2 = (-lsa + wca) + ya;
  const float ax3 = (-lca + wsa) + xa, ay3 = (-lsa - wca) + ya;

  const float hlb = lb * 0.5f, hwb = wb * 0.5f;
  const float lcb = hlb * cb, lsb = hlb * sb;
  const float wcb = hwb * cb, wsb = hwb * sb;
  const float bx0 = (lcb + wsb) + xb, by0 = (lsb - wcb) + yb;
  const float bx1 = (lcb - wsb) + xb, by1 = (lsb + wcb) + yb;
  const float bx2 = (-lcb - wsb) + xb, by2 = (-lsb + wcb) + yb;
  const float bx3 = (-lcb + wsb) + xb, by3 = (-lsb - wcb) + yb;

  return upstream_axis_overlap_f32(ca, sa, ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3,
                                   bx0, by0, bx1, by1, bx2, by2, bx3, by3) &&
         upstream_axis_overlap_f32(-sa, ca, ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3,
                                   bx0, by0, bx1, by1, bx2, by2, bx3, by3) &&
         upstream_axis_overlap_f32(cb, sb, bx0, by0, bx1, by1, bx2, by2, bx3, by3,
                                   ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3) &&
         upstream_axis_overlap_f32(-sb, cb, bx0, by0, bx1, by1, bx2, by2, bx3, by3,
                                   ax0, ay0, ax1, ay1, ax2, ay2, ax3, ay3);
}

static inline bool overlap_boxes_math_f64(
    float xa, float ya, float la, float wa, float yawa,
    float xb, float yb, float lb, float wb, float yawb) {
  if (!(xa == xa && ya == ya && la == la && wa == wa && yawa == yawa &&
        xb == xb && yb == yb && lb == lb && wb == wb && yawb == yawb)) {
    return false;
  }
  const double hla = 0.5 * std::fabs(static_cast<double>(la));
  const double hwa = 0.5 * std::fabs(static_cast<double>(wa));
  const double hlb = 0.5 * std::fabs(static_cast<double>(lb));
  const double hwb = 0.5 * std::fabs(static_cast<double>(wb));
  if (hla == 0.0 || hwa == 0.0 || hlb == 0.0 || hwb == 0.0) return false;
  const double ca = std::cos(static_cast<double>(yawa));
  const double sa = std::sin(static_cast<double>(yawa));
  const double cb = std::cos(static_cast<double>(yawb));
  const double sb = std::sin(static_cast<double>(yawb));
  const double dx = static_cast<double>(xb) - static_cast<double>(xa);
  const double dy = static_cast<double>(yb) - static_cast<double>(ya);
  const double c_ab = std::fabs(ca * cb + sa * sb);
  const double s_ab = std::fabs(ca * sb - sa * cb);
  const double p1 = std::fabs(dx * ca + dy * sa);
  if (p1 >= hla + hlb * c_ab + hwb * s_ab) return false;
  const double p2 = std::fabs(-dx * sa + dy * ca);
  if (p2 >= hwa + hlb * s_ab + hwb * c_ab) return false;
  const double p3 = std::fabs(dx * cb + dy * sb);
  if (p3 >= hlb + hla * c_ab + hwa * s_ab) return false;
  const double p4 = std::fabs(-dx * sb + dy * cb);
  if (p4 >= hwb + hla * s_ab + hwa * c_ab) return false;
  return true;
}

/* ---------------- Exact Bicycle Dynamics (algo_exact & math_exact FP64) ---------------- */

static inline void bicycle_forward_math_f64(
    double x, double y, double vx, double vy, double yaw,
    double raw_acc, double raw_steer,
    double dt, double max_accel, double max_steering,
    int32_t normalize_actions,
    double& nx, double& ny, double& nvx, double& nvy, double& nyaw) {
  const double min_a = normalize_actions ? -1.0 : -max_accel;
  const double max_a = normalize_actions ? 1.0 : max_accel;
  const double min_s = normalize_actions ? -1.0 : -max_steering;
  const double max_s = normalize_actions ? 1.0 : max_steering;
  double accel = std::isnan(raw_acc) ? raw_acc : (raw_acc < min_a ? min_a : (raw_acc > max_a ? max_a : raw_acc));
  double steer = std::isnan(raw_steer) ? raw_steer : (raw_steer < min_s ? min_s : (raw_steer > max_s ? max_s : raw_steer));
  if (normalize_actions) {
    accel *= max_accel;
    steer *= max_steering;
  }
  const double speed = std::sqrt(vx * vx + vy * vy);
  const double arc_len = speed * dt + 0.5 * accel * dt * dt;
  const double delta_yaw = steer * arc_len;
  nyaw = wrap_yaw_f64(yaw + delta_yaw);
  const double new_vel = speed + accel * dt;
  const double u = 0.5 * delta_yaw;
  double sinc_u;
  if (std::fabs(u) < 1e-2) {
    const double u2 = u * u;
    sinc_u = 1.0 - u2 * (1.0 / 6.0 - u2 * (1.0 / 120.0));
  } else {
    sinc_u = std::sin(u) / u;
  }
  const double chord = arc_len * sinc_u;
  const double mid_yaw = yaw + u;
  nx = x + chord * std::cos(mid_yaw);
  ny = y + chord * std::sin(mid_yaw);
  nvx = new_vel * std::cos(nyaw);
  nvy = new_vel * std::sin(nyaw);
}

static inline void bicycle_forward(
    float x, float y, float vx, float vy, float yaw,
    float raw_acc, float raw_steer,
    float dt, float dt2, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t math_exact,
    float& nx, float& ny, float& nvx, float& nvy, float& nyaw) {
  if (math_exact) {
    double nxd, nyd, nvxd, nvyd, nyawd;
    bicycle_forward_math_f64(
        x, y, vx, vy, yaw, raw_acc, raw_steer,
        static_cast<double>(dt), static_cast<double>(max_accel), static_cast<double>(max_steering),
        normalize_actions, nxd, nyd, nvxd, nvyd, nyawd);
    nx = static_cast<float>(nxd);
    ny = static_cast<float>(nyd);
    nvx = static_cast<float>(nvxd);
    nvy = static_cast<float>(nvyd);
    nyaw = static_cast<float>(nyawd);
    return;
  }
  const float min_a = normalize_actions ? -1.0f : -max_accel;
  const float max_a = normalize_actions ? 1.0f : max_accel;
  const float min_s = normalize_actions ? -1.0f : -max_steering;
  const float max_s = normalize_actions ? 1.0f : max_steering;
  float accel = clamp_nan_f32(raw_acc, min_a, max_a);
  float steer = clamp_nan_f32(raw_steer, min_s, max_s);
  if (normalize_actions) {
    accel = accel * max_accel;
    steer = steer * max_steering;
  }
  const float speed = std::sqrt(xla_fmaf(vx, vx, vy * vy));
  const float half_acc = accel * 0.5f;
  const float arc_len = xla_fmaf(speed, dt, half_acc * dt2);
  nyaw = wrap_yaw_f32(xla_fmaf(steer, arc_len, yaw));
  const float new_vel = speed + accel * dt;
  nvx = new_vel * cos_exact_f32(nyaw);
  nvy = new_vel * sin_exact_f32(nyaw);
  nx = xla_fmaf(half_acc * cos_exact_f32(yaw), dt2, xla_fmaf(vx, dt, x));
  ny = xla_fmaf(half_acc * sin_exact_f32(yaw), dt2, xla_fmaf(vy, dt, y));
}

/* ---------------- Certified Exact 2D Spatial Roadgraph Grid ---------------- */

struct alignas(32) RgPacked8 {
  float x, y, z, dx, dy, dz;
  int32_t id, type;
};

struct ScenarioGrid {
  static constexpr int32_t kTkG = 64;
  static constexpr int32_t kTkCellsReg = kTkG * kTkG;  // 4096
  static constexpr int32_t kTkOverflow = 4096;
  static constexpr int32_t kTkNan = 4097;
  static constexpr int32_t kTkNumCells = 4098;
  static constexpr int32_t kTkOffStride = 4099;
  static constexpr float kTkCellSize = 8.0f;
  static constexpr float kTkInvCellSize = 0.125f;

  static inline uint64_t range_mask_u64(int32_t lo, int32_t hi) {
    const uint32_t w = static_cast<uint32_t>(hi - lo + 1);
    const uint64_t ones = (w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL);
    return ones << static_cast<uint32_t>(lo);
  }

  static inline int32_t classify_tk_cell(float px, float py, float ox, float oy) {
    const double fx = (static_cast<double>(px) - static_cast<double>(ox)) * static_cast<double>(kTkInvCellSize);
    const double fy = (static_cast<double>(py) - static_cast<double>(oy)) * static_cast<double>(kTkInvCellSize);
    if (__builtin_expect((fx >= 0.0) & (fx < 64.0) & (fy >= 0.0) & (fy < 64.0), 1)) {
      return (static_cast<int32_t>(fy) << 6) | static_cast<int32_t>(fx);
    }
    if (std::isnan(px) || std::isnan(py)) return kTkNan;
    return kTkOverflow;
  }

  static inline double tk_cell_min_sq_2d(
      double qx, double qy, double ox, double oy, int32_t gx, int32_t gy) {
    const double rx = qx - ox;
    const double ry = qy - oy;
    if (!std::isfinite(rx) || !std::isfinite(ry)) return 0.0;
    const double x_lo = static_cast<double>(gx) * static_cast<double>(kTkCellSize);
    const double x_hi = x_lo + static_cast<double>(kTkCellSize);
    const double y_lo = static_cast<double>(gy) * static_cast<double>(kTkCellSize);
    const double y_hi = y_lo + static_cast<double>(kTkCellSize);
    const double mx = 1e-4 + 1e-6 * std::fabs(rx);
    const double my = 1e-4 + 1e-6 * std::fabs(ry);
    const double dx_raw = (rx < x_lo) ? (x_lo - rx) : ((rx > x_hi) ? (rx - x_hi) : 0.0);
    const double dy_raw = (ry < y_lo) ? (y_lo - ry) : ((ry > y_hi) ? (ry - y_hi) : 0.0);
    const double dx = (dx_raw > mx) ? (dx_raw - mx) : 0.0;
    const double dy = (dy_raw > my) ? (dy_raw - my) : 0.0;
    return dx * dx + dy * dy;
  }

  static inline double tk_ring_lb_sq_2d(
      double qx, double qy, double ox, double oy, int32_t gcx, int32_t gcy, int32_t r_next) {
    const double rx = qx - ox;
    const double ry = qy - oy;
    if (!std::isfinite(rx) || !std::isfinite(ry)) return 0.0;
    const int32_t lo_x = std::max(0, gcx - (r_next - 1));
    const int32_t hi_x = std::min(kTkG, gcx + r_next);
    const int32_t lo_y = std::max(0, gcy - (r_next - 1));
    const int32_t hi_y = std::min(kTkG, gcy + r_next);
    const double bx_lo = static_cast<double>(lo_x) * static_cast<double>(kTkCellSize);
    const double bx_hi = static_cast<double>(hi_x) * static_cast<double>(kTkCellSize);
    const double by_lo = static_cast<double>(lo_y) * static_cast<double>(kTkCellSize);
    const double by_hi = static_cast<double>(hi_y) * static_cast<double>(kTkCellSize);
    const double d_raw = std::min(std::min(rx - bx_lo, bx_hi - rx),
                                  std::min(ry - by_lo, by_hi - ry));
    const double m = 1e-4 + 1e-6 * std::max(std::fabs(rx), std::fabs(ry));
    const double d = d_raw - m;
    if (!(d > 0.0)) return 0.0;
    return d * d * 0.9995;
  }

  float ox = 0.0f, oy = 0.0f;
  bool has_all = false;
  bool has_ed = false;
  bool has_nonfinite_ed_seg = false;
  float max_ed_seg_len = 0.0f;
  std::vector<int32_t> long_ed_segs;
  // Road-edge 32x32 (16m) SoA arrays for offroad metric
  std::vector<float> gx_v, gy_v, gz_v;
  std::vector<int32_t> gidx_v;
  int32_t cell_offs[2][kCellOffStride];
  uint32_t occ_bits[2][32];
  uint32_t all_occ_bits[32];
  // Fine 64x64 (8m) single-category SoA arrays for exact roadgraph_topk
  std::vector<float> tk_x, tk_y;
  std::vector<int32_t> tk_idx;
  std::vector<int32_t> tk_offs;
  uint64_t tk_occ[kTkG];
  int32_t total_valid_pts = 0;

  // Per-scenario certified exact temporal-coherence cache for sequential query_topk!
  mutable int32_t prev_k = -1;
  mutable float prev_qx = NAN, prev_qy = NAN, prev_r = NAN, prev_tau_f = NAN;
  mutable uint32_t prev_qx_u32 = 0u, prev_qy_u32 = 0u;
  mutable bool prev_all_finite = false;
  mutable bool prev_cache_valid = false;
  mutable std::vector<float> prev_x, prev_y;
  mutable std::vector<int32_t> prev_idx;
  mutable std::vector<RgPacked8> prev_pack;
  mutable std::vector<uint16_t> prev_order;
  mutable std::vector<uint16_t> evicted_slots;
  mutable std::vector<uint8_t> prev_valid;
  mutable std::vector<uint64_t> prev_bitset;
  mutable std::vector<uint64_t> topk_scratch;
  mutable std::vector<uint64_t> topk_radix_tmp;
  mutable std::vector<uint8_t> topk_bkt;
  mutable std::vector<uint16_t> topk_bkt16;
  struct BuildItem {
    int32_t p;
    uint16_t tk_cell;
    int16_t ed_cell;  // >= 0 iff road-edge
  };
  std::vector<BuildItem> build_tmp;

  // Certified 0-ULP exact 1-pass linear bucket sort + L1 insertion sort for
  // finite non-negative float32 squared distances in [0, tau_f]:
  // Since 2D disk area is proportional to d2 = r^2, d2 is uniform on [0, tau_f],
  // yielding ~8 items per bucket and 1 single scatter pass (4x fewer passes than radix!).
  static const uint64_t* linear_bucket_sort_u64_pairs(
      std::vector<uint64_t>& a, std::vector<uint64_t>& tmp,
      std::vector<uint8_t>& bkt, float tau_f) {
    const size_t n = a.size();
    if (n <= 64 || !(tau_f > 0.0f && std::isfinite(tau_f))) {
      std::sort(a.begin(), a.end());
      return a.data();
    }
    const float scale = 255.0f / tau_f;
    if (!(std::isfinite(scale) && scale > 0.0f)) {
      std::sort(a.begin(), a.end());
      return a.data();
    }
    uint32_t cnt[256];
    std::memset(cnt, 0, sizeof(cnt));
    bkt.resize(n);
    const uint64_t* src = a.data();
    uint8_t* bp = bkt.data();
    for (size_t i = 0; i < n; ++i) {
      const uint32_t ku = static_cast<uint32_t>(src[i] >> 32);
      float d2;
      std::memcpy(&d2, &ku, 4);
      int b = static_cast<int>(d2 * scale);
      if (b < 0) b = 0;
      else if (b > 255) b = 255;
      bp[i] = static_cast<uint8_t>(b);
      cnt[b]++;
    }
    uint32_t start[256];
    uint32_t pos[256];
    uint32_t sum = 0;
    for (int b = 0; b < 256; ++b) {
      start[b] = sum;
      pos[b] = sum;
      sum += cnt[b];
    }
    tmp.resize(n);
    uint64_t* dst = tmp.data();
    for (size_t i = 0; i < n; ++i) {
      dst[pos[bp[i]]++] = src[i];
    }
    for (int b = 0; b < 256; ++b) {
      const uint32_t s = start[b];
      const uint32_t e = pos[b];
      const uint32_t len = e - s;
      if (len <= 1) continue;
      if (len <= 32) {
        for (uint32_t i = s + 1; i < e; ++i) {
          const uint64_t v = dst[i];
          uint32_t j = i;
          while (j > s && dst[j - 1] > v) {
            dst[j] = dst[j - 1];
            --j;
          }
          dst[j] = v;
        }
      } else {
        std::sort(dst + s, dst + e);
      }
    }
    return dst;
  }

  void build(
      const float* rx, const float* ry, const float* rz,
      const int32_t* rtypes, const int32_t* rids, const uint8_t* rvalid,
      int32_t P, float center_x, float center_y, bool build_all, bool track_seg_len) {
    ox = std::isfinite(center_x) ? (center_x - kGridHalfSpan) : -kGridHalfSpan;
    oy = std::isfinite(center_y) ? (center_y - kGridHalfSpan) : -kGridHalfSpan;
    has_all = build_all;
    has_nonfinite_ed_seg = false;
    max_ed_seg_len = 0.0f;
    long_ed_segs.clear();
    total_valid_pts = 0;
    prev_k = -1;
    prev_qx = NAN; prev_qy = NAN; prev_r = NAN; prev_tau_f = NAN;
    prev_all_finite = false;
    prev_cache_valid = false;

    int32_t ed_cnt[kNumGridCells];
    std::memset(ed_cnt, 0, sizeof(ed_cnt));
    std::memset(occ_bits, 0, sizeof(occ_bits));
    std::memset(all_occ_bits, 0, sizeof(all_occ_bits));
    int32_t tk_cnt[kTkNumCells];
    if (build_all) {
      std::memset(tk_cnt, 0, sizeof(tk_cnt));
      std::memset(tk_occ, 0, sizeof(tk_occ));
    }
    if (static_cast<int32_t>(build_tmp.size()) < P) build_tmp.resize(static_cast<size_t>(P));
    BuildItem* bt = build_tmp.data();
    int32_t bt_n = 0;

    auto record_ed_seg = [&](int32_t p) {
      if (track_seg_len && p + 1 < P && rvalid[p + 1] &&
          is_road_edge_type(rtypes[p + 1]) && rids[p] == rids[p + 1]) {
        const double dx = static_cast<double>(rx[p + 1]) - static_cast<double>(rx[p]);
        const double dy = static_cast<double>(ry[p + 1]) - static_cast<double>(ry[p]);
        const double dz = static_cast<double>(rz[p + 1]) - static_cast<double>(rz[p]);
        const double sl = std::sqrt(dx * dx + dy * dy);
        if (!std::isfinite(sl) || !std::isfinite(dz)) {
          has_nonfinite_ed_seg = true;
        } else if (sl > 4.0) {
          long_ed_segs.push_back(p);
        } else if (static_cast<float>(sl) > max_ed_seg_len) {
          max_ed_seg_len = static_cast<float>(sl);
        }
      }
    };

    auto count_one = [&](int32_t p) {
      const bool is_ed = is_road_edge_type(rtypes[p]);
      if (!is_ed && !build_all) return;
      uint16_t tk_c = 0u;
      int16_t ed_c = -1;
      if (build_all) {
        const int32_t tc = classify_tk_cell(rx[p], ry[p], ox, oy);
        tk_cnt[tc]++;
        tk_c = static_cast<uint16_t>(tc);
        if (is_ed) {
          const int32_t c = (tc < kTkCellsReg && rz[p] == rz[p])
                                ? (((tc >> 7) << 5) | ((tc & 63) >> 1))
                                : classify_rg_cell(rx[p], ry[p], rz[p], ox, oy);
          ed_cnt[c]++;
          ed_c = static_cast<int16_t>(c);
          record_ed_seg(p);
        }
      } else {
        const int32_t c = classify_rg_cell(rx[p], ry[p], rz[p], ox, oy);
        ed_cnt[c]++;
        ed_c = static_cast<int16_t>(c);
        record_ed_seg(p);
      }
      total_valid_pts++;
      bt[bt_n++] = {p, tk_c, ed_c};
    };

    int32_t p = 0;
#if WM_CPU_HAVE_X86_SIMD
    if (g_has_avx2) {
      if (!build_all) {
        for (; p + 8 <= P; p += 8) {
          uint32_t mask = avx2_road_edge_mask8(rvalid + p, rtypes + p);
          while (mask != 0u) {
            int bit = __builtin_ctz(mask);
            mask &= mask - 1u;
            count_one(p + bit);
          }
        }
      } else {
        for (; p + 32 <= P; p += 32) {
          uint32_t mask32 = avx2_nonzero_mask32(rvalid + p);
          if (mask32 == 0u) continue;
          for (int g = 0; g < 4; ++g) {
            uint32_t m8 = (mask32 >> (g * 8)) & 0xFFu;
            if (m8 == 0u) continue;
            const int32_t base = p + g * 8;
            uint16_t c8[8];
            uint32_t ok8 = avx2_classify_tk8(rx + base, ry + base, ox, oy, c8);
            while (m8 != 0u) {
              const int bit = __builtin_ctz(m8);
              m8 &= m8 - 1u;
              const int32_t idx = base + bit;
              const int32_t tc = ((ok8 >> bit) & 1u)
                                     ? static_cast<int32_t>(c8[bit])
                                     : ((std::isnan(rx[idx]) || std::isnan(ry[idx])) ? kTkNan : kTkOverflow);
              tk_cnt[tc]++;
              int16_t ed_c = -1;
              if (is_road_edge_type(rtypes[idx])) {
                const int32_t c = (tc < kTkCellsReg && rz[idx] == rz[idx])
                                      ? (((tc >> 7) << 5) | ((tc & 63) >> 1))
                                      : classify_rg_cell(rx[idx], ry[idx], rz[idx], ox, oy);
                ed_cnt[c]++;
                ed_c = static_cast<int16_t>(c);
                record_ed_seg(idx);
              }
              total_valid_pts++;
              bt[bt_n++] = {idx, static_cast<uint16_t>(tc), ed_c};
            }
          }
        }
      }
    }
#endif
    for (; p < P; ++p) {
      if (rvalid[p]) count_one(p);
    }

    int32_t ed_running = 0;
    for (int32_t c = 0; c < kNumGridCells; ++c) {
      cell_offs[0][c] = ed_running;
      const int32_t n = ed_cnt[c];
      if (n > 0 && c < kGridCellsReg) {
        occ_bits[0][c >> 5] |= (1u << (c & 31));
      }
      ed_running += n;
    }
    cell_offs[0][kNumGridCells] = ed_running;
    for (int32_t c = 0; c <= kNumGridCells; ++c) cell_offs[1][c] = ed_running;
    for (int32_t gy = 0; gy < kGridG; ++gy) all_occ_bits[gy] = occ_bits[0][gy];
    has_ed = (ed_running > 0);
    gx_v.resize(static_cast<size_t>(ed_running));
    gy_v.resize(static_cast<size_t>(ed_running));
    gz_v.resize(static_cast<size_t>(ed_running));
    gidx_v.resize(static_cast<size_t>(ed_running));

    int32_t ed_cur[kNumGridCells];
    std::memcpy(ed_cur, cell_offs[0], sizeof(int32_t) * kNumGridCells);

    if (build_all) {
      tk_offs.resize(static_cast<size_t>(kTkOffStride));
      int32_t tk_running = 0;
      for (int32_t c = 0; c < kTkNumCells; ++c) {
        tk_offs[static_cast<size_t>(c)] = tk_running;
        const int32_t n = tk_cnt[c];
        if (n > 0 && c < kTkCellsReg) {
          tk_occ[c >> 6] |= (1ULL << (c & 63));
        }
        tk_running += n;
      }
      tk_offs[static_cast<size_t>(kTkNumCells)] = tk_running;
      tk_x.resize(static_cast<size_t>(tk_running));
      tk_y.resize(static_cast<size_t>(tk_running));
      tk_idx.resize(static_cast<size_t>(tk_running));
      float* tkx = tk_x.data();
      float* tky = tk_y.data();
      int32_t* tki = tk_idx.data();
      float* gxv = gx_v.data();
      float* gyv = gy_v.data();
      float* gzv = gz_v.data();
      int32_t* gix = gidx_v.data();
      if (tk_running <= 65535) {
        uint16_t tk_cur16[kTkNumCells];
        for (int32_t c = 0; c < kTkNumCells; ++c) tk_cur16[c] = static_cast<uint16_t>(tk_offs[static_cast<size_t>(c)]);
        for (int32_t bi = 0; bi < bt_n; ++bi) {
          const BuildItem& it = bt[bi];
          const int32_t idx = it.p;
          const float px = rx[idx], py = ry[idx];
          const int32_t td = static_cast<int32_t>(tk_cur16[it.tk_cell]++);
          tkx[td] = px; tky[td] = py; tki[td] = idx;
          if (it.ed_cell >= 0) {
            const int32_t ed = ed_cur[it.ed_cell]++;
            gxv[ed] = px; gyv[ed] = py; gzv[ed] = rz[idx]; gix[ed] = idx;
          }
        }
      } else {
        int32_t tk_cur[kTkNumCells];
        std::memcpy(tk_cur, tk_offs.data(), sizeof(int32_t) * kTkNumCells);
        for (int32_t bi = 0; bi < bt_n; ++bi) {
          const BuildItem& it = bt[bi];
          const int32_t idx = it.p;
          const float px = rx[idx], py = ry[idx];
          const int32_t td = tk_cur[it.tk_cell]++;
          tkx[td] = px; tky[td] = py; tki[td] = idx;
          if (it.ed_cell >= 0) {
            const int32_t ed = ed_cur[it.ed_cell]++;
            gxv[ed] = px; gyv[ed] = py; gzv[ed] = rz[idx]; gix[ed] = idx;
          }
        }
      }
    } else if (ed_running > 0) {
      float* gxv = gx_v.data();
      float* gyv = gy_v.data();
      float* gzv = gz_v.data();
      int32_t* gix = gidx_v.data();
      for (int32_t bi = 0; bi < bt_n; ++bi) {
        const BuildItem& it = bt[bi];
        const int32_t idx = it.p;
        const int32_t ed = ed_cur[it.ed_cell]++;
        gxv[ed] = rx[idx]; gyv[ed] = ry[idx]; gzv[ed] = rz[idx]; gix[ed] = idx;
      }
    }
  }

  void query_ed_4corners_algo(
      float qz, const float qx[4], const float qy[4], int32_t out_idx[4]) const {
    if (!has_ed) {
      out_idx[0] = out_idx[1] = out_idx[2] = out_idx[3] = 0;
      return;
    }
    float bd[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int32_t bi[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    const bool q_fin = std::isfinite(qz) &&
        std::isfinite(qx[0]) && std::isfinite(qy[0]) &&
        std::isfinite(qx[1]) && std::isfinite(qy[1]) &&
        std::isfinite(qx[2]) && std::isfinite(qy[2]) &&
        std::isfinite(qx[3]) && std::isfinite(qy[3]);

    const float qx_min = std::min(std::min(qx[0], qx[1]), std::min(qx[2], qx[3]));
    const float qx_max = std::max(std::max(qx[0], qx[1]), std::max(qx[2], qx[3]));
    const float qy_min = std::min(std::min(qy[0], qy[1]), std::min(qy[2], qy[3]));
    const float qy_max = std::max(std::max(qy[0], qy[1]), std::max(qy[2], qy[3]));
    const float ex = 0.5f * (qx_min + qx_max);
    const float ey = 0.5f * (qy_min + qy_max);

    const float* px_p = gx_v.data();
    const float* py_p = gy_v.data();
    const float* pz_p = gz_v.data();
    const int32_t* pi_p = gidx_v.data();
    auto scan_cell = [&](int32_t cell) {
      const int32_t s0 = cell_offs[0][cell];
      const int32_t s1 = cell_offs[0][cell + 1];
      if (s0 >= s1) return;
#if WM_CPU_HAVE_X86_SIMD
      if (g_has_avx2 && (s1 - s0) >= 8) {
        avx2_scan_ed_cell_4corners(px_p, py_p, pz_p, pi_p, s0, s1, qz, qx, qy, bd, bi);
        return;
      }
#endif
      for (int32_t i = s0; i < s1; ++i) {
        const float px = px_p[i], py = py_p[i];
        const float dz = (pz_p[i] - qz) * 2.0f;
        const float dz2 = dz * dz;
        const int32_t pi = pi_p[i];
        for (int c = 0; c < 4; ++c) {
          const float dx = px - qx[c], dy = py - qy[c];
          const float sq = canonicalize_sq_f32(dx * dx + dy * dy + dz2);
          if (argmin_better_f32(sq, pi, bd[c], bi[c])) { bd[c] = sq; bi[c] = pi; }
        }
      }
    };

    if (cell_offs[0][kCellNan + 1] > cell_offs[0][kCellNan]) {
      scan_cell(kCellNan);
    }

    if (!q_fin) {
      for (int32_t gy = 0; gy < kGridG; ++gy) {
        uint32_t rm = occ_bits[0][gy];
        while (rm != 0u) {
          int32_t gx = __builtin_ctz(rm);
          rm &= rm - 1u;
          scan_cell(gy * kGridG + gx);
        }
      }
      if (cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) {
        scan_cell(kCellOverflow);
      }
    } else {
      float d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
      bool need = (d_max != -INFINITY);
      const int32_t gcx = safe_floor_clamp((static_cast<double>(ex) - static_cast<double>(ox)) * static_cast<double>(kGridInvCellSize), 0, kGridG - 1);
      const int32_t gcy = safe_floor_clamp((static_cast<double>(ey) - static_cast<double>(oy)) * static_cast<double>(kGridInvCellSize), 0, kGridG - 1);
      const int32_t max_r = std::max(std::max(gcx, kGridG - 1 - gcx), std::max(gcy, kGridG - 1 - gcy));
      for (int32_t r = 0; r <= max_r && need; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kGridG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) |
            ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = occ_bits[0][gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __builtin_ctz(rm);
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (std::isfinite(d_max)) {
              const double clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy) * 0.9995;
              if (clb > static_cast<double>(d_max)) continue;
            }
            scan_cell(cell);
          }
        }
        d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
        const double next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
        if (static_cast<double>(d_max) < next_lb) need = false;
      }
      if (need && cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) {
        const double ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
        if (!(static_cast<double>(d_max) < ov_lb)) scan_cell(kCellOverflow);
      }
    }
    for (int c = 0; c < 4; ++c) {
      out_idx[c] = (bi[c] == INT32_MAX || bd[c] == INFINITY) ? 0 : bi[c];
    }
  }

  // Exact math_exact continuous point-to-segment offroad in FP64 intermediates!
  bool eval_offroad_4corners_math(
      float qz_raw, const float qx[4], const float qy[4],
      const float* rx, const float* ry, const float* rz,
      const float* rdx, const float* rdy,
      const int32_t* rids, const int32_t* rtypes, const uint8_t* rvalid,
      int32_t P) const {
    if (!has_ed || P <= 0) return false;
    if (P == 1) {
      int32_t idx4[4];
      query_ed_4corners_algo(qz_raw, qx, qy, idx4);
      for (int c = 0; c < 4; ++c) {
        int32_t bi = idx4[c];
        double tex = static_cast<double>(qx[c]) - static_cast<double>(rx[bi]);
        double tey = static_cast<double>(qy[c]) - static_cast<double>(ry[bi]);
        double cp = tex * rdy[bi] - tey * rdx[bi];
        double d = std::sqrt(tex * tex + tey * tey) * (cp > 0.0 ? 1.0 : (cp < 0.0 ? -1.0 : 0.0));
        if (d > 0.0) return true;
      }
      return false;
    }

    auto is_ed_v = [&](int32_t i) -> bool {
      return (i >= 0 && i < P) && (rvalid[i] != 0) && is_road_edge_type(rtypes[i]);
    };
    auto is_seg_valid = [&](int32_t i) -> bool {
      if (i < 0 || i >= P - 1) return false;
      if (!is_ed_v(i) || !is_ed_v(i + 1) || rids[i] != rids[i + 1]) return false;
      double sx = static_cast<double>(rx[i + 1]) - static_cast<double>(rx[i]);
      double sy = static_cast<double>(ry[i + 1]) - static_cast<double>(ry[i]);
      return (sx * sx + sy * sy) > kEpsD;
    };

    double bd[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int32_t bi[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
    const double qzd = static_cast<double>(qz_raw) * 2.0;

    const bool q_fin = std::isfinite(qz_raw) &&
        std::isfinite(qx[0]) && std::isfinite(qy[0]) &&
        std::isfinite(qx[1]) && std::isfinite(qy[1]) &&
        std::isfinite(qx[2]) && std::isfinite(qy[2]) &&
        std::isfinite(qx[3]) && std::isfinite(qy[3]);

    // Expand query AABB by max_ed_seg_len in double so large coordinates never lose precision.
    const double pad = static_cast<double>(max_ed_seg_len) + 1e-3;
    const double qx_min = static_cast<double>(std::min(std::min(qx[0], qx[1]), std::min(qx[2], qx[3]))) - pad;
    const double qx_max = static_cast<double>(std::max(std::max(qx[0], qx[1]), std::max(qx[2], qx[3]))) + pad;
    const double qy_min = static_cast<double>(std::min(std::min(qy[0], qy[1]), std::min(qy[2], qy[3]))) - pad;
    const double qy_max = static_cast<double>(std::max(std::max(qy[0], qy[1]), std::max(qy[2], qy[3]))) + pad;
    const double ex = 0.5 * (qx_min + qx_max);
    const double ey = 0.5 * (qy_min + qy_max);

    const int32_t* pi_p = gidx_v.data();
    auto eval_cand_seg = [&](int32_t k) {
      if (k < 0 || k >= P - 1 || !is_ed_v(k)) return;
      const double p0x = static_cast<double>(rx[k]);
      const double p0y = static_cast<double>(ry[k]);
      const double p0z = static_cast<double>(rz[k]) * 2.0;
      const bool pair_ok = is_ed_v(k + 1) && (rids[k] == rids[k + 1]);
      double sx = 0.0, sy = 0.0, sz = 0.0, xy_sq = 0.0;
      bool sv = false;
      if (pair_ok) {
        sx = static_cast<double>(rx[k + 1]) - p0x;
        sy = static_cast<double>(ry[k + 1]) - p0y;
        xy_sq = sx * sx + sy * sy;
        sv = (xy_sq > kEpsD);
        if (sv) {
          sz = static_cast<double>(rz[k + 1]) * 2.0 - p0z;
        } else {
          sx = 0.0; sy = 0.0;
        }
      }
      const bool prev_sv = (k > 0) && is_seg_valid(k - 1);
      if (!sv && prev_sv) return;
      if (sv) {
        const double inv_s = 1.0 / (xy_sq + sz * sz);
        for (int c = 0; c < 4; ++c) {
          const double rxc = static_cast<double>(qx[c]) - p0x;
          const double ryc = static_cast<double>(qy[c]) - p0y;
          const double rzc = qzd - p0z;
          double t = (rxc * sx + ryc * sy + rzc * sz) * inv_s;
          if (t < 0.0) t = 0.0;
          else if (t > 1.0) t = 1.0;
          const double dx = rxc - t * sx;
          const double dy = ryc - t * sy;
          const double dz = rzc - t * sz;
          double sq = dx * dx + dy * dy + dz * dz;
          if (std::isnan(sq)) sq = -INFINITY;
          if (argmin_better_f64(sq, k, bd[c], bi[c])) { bd[c] = sq; bi[c] = k; }
        }
      } else {
        for (int c = 0; c < 4; ++c) {
          const double dx = static_cast<double>(qx[c]) - p0x;
          const double dy = static_cast<double>(qy[c]) - p0y;
          const double dz = qzd - p0z;
          double sq = dx * dx + dy * dy + dz * dz;
          if (std::isnan(sq)) sq = -INFINITY;
          if (argmin_better_f64(sq, k, bd[c], bi[c])) { bd[c] = sq; bi[c] = k; }
        }
      }
    };

    auto scan_cell = [&](int32_t cell) {
      const int32_t s0 = cell_offs[0][cell];
      const int32_t s1 = cell_offs[0][cell + 1];
      for (int32_t i = s0; i < s1; ++i) {
        eval_cand_seg(pi_p[i]);
      }
    };

    if (cell_offs[0][kCellNan + 1] > cell_offs[0][kCellNan]) scan_cell(kCellNan);
    for (int32_t lk : long_ed_segs) eval_cand_seg(lk);
    if (!q_fin || has_nonfinite_ed_seg) {
      for (int32_t gy = 0; gy < kGridG; ++gy) {
        uint32_t rm = occ_bits[0][gy];
        while (rm != 0u) {
          int32_t gx = __builtin_ctz(rm);
          rm &= rm - 1u;
          scan_cell(gy * kGridG + gx);
        }
      }
      if (cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) scan_cell(kCellOverflow);
    } else {
      double d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
      bool need = (d_max != -INFINITY);
      const int32_t gcx = safe_floor_clamp((ex - static_cast<double>(ox)) * static_cast<double>(kGridInvCellSize), 0, kGridG - 1);
      const int32_t gcy = safe_floor_clamp((ey - static_cast<double>(oy)) * static_cast<double>(kGridInvCellSize), 0, kGridG - 1);
      const int32_t max_r = std::max(std::max(gcx, kGridG - 1 - gcx), std::max(gcy, kGridG - 1 - gcy));
      for (int32_t r = 0; r <= max_r && need; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kGridG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) |
            ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = occ_bits[0][gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __builtin_ctz(rm);
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (std::isfinite(d_max)) {
              const double clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy) * 0.9995;
              if (clb > d_max) continue;
            }
            scan_cell(cell);
          }
        }
        d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
        const double next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
        if (d_max < next_lb) need = false;
      }
      if (need && cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) {
        const double ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
        if (!(d_max < ov_lb)) scan_cell(kCellOverflow);
      }
    }

    auto unit_normal = [&](int32_t idx, double& nx, double& ny) -> bool {
      if (!is_seg_valid(idx)) { nx = 0.0; ny = 0.0; return false; }
      double tx = static_cast<double>(rx[idx + 1]) - static_cast<double>(rx[idx]);
      double ty = static_cast<double>(ry[idx + 1]) - static_cast<double>(ry[idx]);
      double inv_l = 1.0 / std::sqrt(std::max(tx * tx + ty * ty, kEpsD));
      nx = ty * inv_l;
      ny = -tx * inv_l;
      return true;
    };

    const bool last_iso = is_ed_v(P - 1) && !is_seg_valid(P - 2);

    for (int c = 0; c < 4; ++c) {
      int32_t bidx = (bi[c] == INT32_MAX || bd[c] == INFINITY) ? 0 : bi[c];
      bool is_seg_win = is_seg_valid(bidx);
      const double qxc = static_cast<double>(qx[c]);
      const double qyc = static_cast<double>(qy[c]);
      double vx = 0.0, vy = 0.0, best_t = 0.0;
      double cur_sq = INFINITY;
      if (is_seg_win) {
        double p0x = rx[bidx], p0y = ry[bidx], p0z = static_cast<double>(rz[bidx]) * 2.0;
        double sx = static_cast<double>(rx[bidx + 1]) - p0x;
        double sy = static_cast<double>(ry[bidx + 1]) - p0y;
        double sz = static_cast<double>(rz[bidx + 1]) * 2.0 - p0z;
        double rxc = qxc - p0x, ryc = qyc - p0y, rzc = qzd - p0z;
        best_t = (rxc * sx + ryc * sy + rzc * sz) / (sx * sx + sy * sy + sz * sz);
        if (best_t < 0.0) best_t = 0.0;
        else if (best_t > 1.0) best_t = 1.0;
        vx = rxc - best_t * sx;
        vy = ryc - best_t * sy;
        double vz = rzc - best_t * sz;
        cur_sq = vx * vx + vy * vy + vz * vz;
      } else if (is_ed_v(bidx)) {
        vx = qxc - static_cast<double>(rx[bidx]);
        vy = qyc - static_cast<double>(ry[bidx]);
        double vz = qzd - static_cast<double>(rz[bidx]) * 2.0;
        cur_sq = vx * vx + vy * vy + vz * vz;
      }
      if (std::isnan(cur_sq)) cur_sq = -INFINITY;
      if (last_iso) {
        double vlx = qxc - static_cast<double>(rx[P - 1]);
        double vly = qyc - static_cast<double>(ry[P - 1]);
        double vlz = qzd - static_cast<double>(rz[P - 1]) * 2.0;
        double lsq = vlx * vlx + vly * vly + vlz * vlz;
        if (std::isnan(lsq)) lsq = -INFINITY;
        if (lsq < cur_sq) {
          bidx = P - 1;
          is_seg_win = false;
          vx = vlx;
          vy = vly;
        }
      }
      double nx_eff = 0.0, ny_eff = 0.0;
      if (is_seg_win) {
        double nx_cur, ny_cur;
        unit_normal(bidx, nx_cur, ny_cur);
        nx_eff = nx_cur;
        ny_eff = ny_cur;
        if (best_t <= 1e-6) {
          int32_t prev_seg = bidx - 1;
          bool prev_ok = (bidx > 0) && is_seg_valid(prev_seg);
          if (!prev_ok && (bidx == 0 || !is_ed_v(bidx - 1) || rids[bidx - 1] != rids[bidx])) {
            // Check closed ring wrap
            int32_t pe = bidx;
            while (pe + 1 < P && is_ed_v(pe + 1) && rids[pe + 1] == rids[bidx]) pe++;
            if (pe > bidx + 1 && is_seg_valid(pe - 1)) {
              double ddx = static_cast<double>(rx[pe]) - static_cast<double>(rx[bidx]);
              double ddy = static_cast<double>(ry[pe]) - static_cast<double>(ry[bidx]);
              if (ddx * ddx + ddy * ddy < 1e-8) {
                prev_seg = pe - 1;
                prev_ok = true;
              }
            }
          }
          if (prev_ok) {
            double nx_p, ny_p;
            unit_normal(prev_seg, nx_p, ny_p);
            double sxn = nx_cur + nx_p, syn = ny_cur + ny_p;
            if (sxn * sxn + syn * syn > 1e-10) { nx_eff = sxn; ny_eff = syn; }
          }
        } else if (best_t >= 1.0 - 1e-6) {
          int32_t end_v = bidx + 1;
          int32_t next_seg = end_v;
          bool next_ok = is_seg_valid(next_seg);
          if (!next_ok && (end_v + 1 >= P || !is_ed_v(end_v + 1) || rids[end_v + 1] != rids[end_v])) {
            int32_t ps = end_v;
            while (ps > 0 && is_ed_v(ps - 1) && rids[ps - 1] == rids[end_v]) ps--;
            if (end_v > ps + 1 && is_seg_valid(ps)) {
              double ddx = static_cast<double>(rx[end_v]) - static_cast<double>(rx[ps]);
              double ddy = static_cast<double>(ry[end_v]) - static_cast<double>(ry[ps]);
              if (ddx * ddx + ddy * ddy < 1e-8) {
                next_seg = ps;
                next_ok = true;
              }
            }
          }
          if (next_ok) {
            double nx_n, ny_n;
            unit_normal(next_seg, nx_n, ny_n);
            double sxn = nx_cur + nx_n, syn = ny_cur + ny_n;
            if (sxn * sxn + syn * syn > 1e-10) { nx_eff = sxn; ny_eff = syn; }
          }
        }
      } else {
        nx_eff = static_cast<double>(rdy[bidx]);
        ny_eff = -static_cast<double>(rdx[bidx]);
      }
      double dot = vx * nx_eff + vy * ny_eff;
      double dist = std::sqrt(vx * vx + vy * vy) * (dot > 0.0 ? 1.0 : (dot < 0.0 ? -1.0 : 0.0));
      if (dist > 0.0) return true;
    }
    return false;
  }

  // Certified 0-ULP exact roadgraph top-K query + direct SoA gather with
  // stationary O(1) reuse, temporal-coherence annulus exclusion, 3-pass 11-bit
  // radix sort, and 64 KB L2-hot RgPacked8 double-buffered gather cache!
  void query_topk_gather(
      float ref_x, float ref_y, int32_t K, int32_t P,
      const float* rx, const float* ry, const float* rz,
      const float* rdx, const float* rdy, const float* rdz,
      const int32_t* rids, const int32_t* rtypes, const uint8_t* rvalid,
      float* out_x, float* out_y, float* out_z,
      float* out_dx, float* out_dy, float* out_dz,
      int32_t* out_ids, int32_t* out_types, uint8_t* out_v) const {
    if (K <= 0 || P <= 0) return;
    const int32_t eff_k = std::min(K, P);
    const bool q_fin = std::isfinite(ref_x) && std::isfinite(ref_y);

    // Case 0: Exact stationary query (ref_x, ref_y unchanged -> bit-identical top-K!)
    if (q_fin && prev_cache_valid && prev_k == eff_k) {
      const uint32_t qx_u = float_to_u32(ref_x + 0.0f);
      const uint32_t qy_u = float_to_u32(ref_y + 0.0f);
      if (qx_u == prev_qx_u32 && qy_u == prev_qy_u32) {
        const RgPacked8* pk = prev_pack.data();
        const uint16_t* ord = prev_order.data();
        for (int32_t i = 0; i < eff_k; ++i) {
#if WM_CPU_HAVE_X86_SIMD
          if (i + 8 < eff_k) {
            _mm_prefetch(reinterpret_cast<const char*>(&pk[ord[i + 8]]), _MM_HINT_T0);
          }
#endif
          const RgPacked8& e = pk[ord[i]];
          out_x[i] = e.x; out_y[i] = e.y; out_z[i] = e.z; out_dx[i] = e.dx;
          out_dy[i] = e.dy; out_dz[i] = e.dz; out_ids[i] = e.id; out_types[i] = e.type;
        }
        std::memcpy(out_v, prev_valid.data(), static_cast<size_t>(eff_k));
        return;
      }
    }

    std::vector<uint64_t>& cand = topk_scratch;
    const float* px_p = tk_x.data();
    const float* py_p = tk_y.data();
    const int32_t* pi_p = tk_idx.data();
    const int32_t* tko = tk_offs.data();

    // Case 1: Certified exact temporal-coherence 8m annulus scan + fused NB=2048
    // zero-nth_element linear bucket-cut + global insertion sort + O(churn) in-place cache!
    if (q_fin && has_all && prev_cache_valid && prev_all_finite &&
        prev_k == eff_k && eff_k > 0 && eff_k <= 65534 && P <= 65535 &&
        std::isfinite(prev_tau_f) && prev_tau_f > 0.0f) {
      const double ddx = static_cast<double>(ref_x) - static_cast<double>(prev_qx);
      const double ddy = static_cast<double>(ref_y) - static_cast<double>(prev_qy);
      const double step_d2 = ddx * ddx + ddy * ddy;
      const double r_ub_pre = static_cast<double>(prev_r) + std::sqrt(step_d2);
      const float tau_ub_f = static_cast<float>(r_ub_pre * r_ub_pre * 1.001 + 1e-3);
      constexpr int32_t kNB = 1024;
      const float bkt_scale = (tau_ub_f > 0.0f && std::isfinite(tau_ub_f))
                                  ? (static_cast<float>(kNB - 1) / tau_ub_f)
                                  : 0.0f;
      if (step_d2 < 0.1225 * static_cast<double>(prev_tau_f) &&
          std::isfinite(bkt_scale) && bkt_scale > 0.0f) {
        cand.resize(static_cast<size_t>(eff_k));
        topk_bkt16.resize(static_cast<size_t>(eff_k));
        uint16_t cnt[kNB];
        std::memset(cnt, 0, sizeof(cnt));
        uint32_t max_u32 = 0u;
        bool rescore_ok = false;
#if WM_CPU_HAVE_X86_SIMD
        if (g_has_avx2) {
          if (g_has_fma) {
            rescore_ok = avx2_fma_rescore_prev_hist(
                prev_x.data(), prev_y.data(), prev_idx.data(), eff_k,
                ref_x, ref_y, bkt_scale, kNB,
                cand.data(), topk_bkt16.data(), cnt, max_u32);
          } else {
            rescore_ok = avx2_rescore_prev_hist(
                prev_x.data(), prev_y.data(), prev_idx.data(), eff_k,
                ref_x, ref_y, bkt_scale, kNB,
                cand.data(), topk_bkt16.data(), cnt, max_u32);
          }
        } else
#endif
        {
          rescore_ok = true;
          float mf = 0.0f;
          uint16_t* bp = topk_bkt16.data();
          for (int32_t i = 0; i < eff_k; ++i) {
            const float dx = ref_x - prev_x[static_cast<size_t>(i)];
            const float dy = ref_y - prev_y[static_cast<size_t>(i)];
            const float d2 = xla_fmaf(dx, dx, dy * dy) + 0.0f;
            if (!std::isfinite(d2)) { rescore_ok = false; break; }
            if (d2 > mf) mf = d2;
            const uint32_t k = float_to_u32(d2);
            cand[static_cast<size_t>(i)] =
                (static_cast<uint64_t>(k) << 32) |
                (static_cast<uint64_t>(static_cast<uint32_t>(prev_idx[static_cast<size_t>(i)])) << 16) |
                static_cast<uint64_t>(static_cast<uint32_t>(i));
            int bk = static_cast<int>(d2 * bkt_scale);
            if (bk < 0) bk = 0;
            else if (bk >= kNB) bk = kNB - 1;
            bp[i] = static_cast<uint16_t>(bk);
            cnt[bk]++;
          }
          if (rescore_ok) {
            if (!std::isfinite(mf)) rescore_ok = false;
            else max_u32 = float_to_u32(mf + 0.0f);
          }
        }

        if (rescore_ok && max_u32 < 0x7F800000u) {
          float tau_f = 0.0f;
          std::memcpy(&tau_f, &max_u32, 4);
          const uint32_t tau_u32 = max_u32;
          const uint64_t* bits_p = prev_bitset.data();
          const float pqx_f = prev_qx, pqy_f = prev_qy, ptau_f = prev_tau_f;

          auto scan_annulus_cell = [&](int32_t cell) {
            const int32_t s0 = tko[cell];
            const int32_t s1 = tko[cell + 1];
            if (s0 >= s1) return;
#if WM_CPU_HAVE_X86_SIMD
            if (g_has_avx2) {
              if (g_has_fma) {
                avx2_fma_scan_topk_cell_bitset(
                    px_p, py_p, pi_p, s0, s1, ref_x, ref_y, tau_f, tau_u32,
                    pqx_f, pqy_f, ptau_f, bits_p, cand);
              } else {
                avx2_scan_topk_cell_bitset(
                    px_p, py_p, pi_p, s0, s1, ref_x, ref_y, tau_f, tau_u32,
                    pqx_f, pqy_f, ptau_f, bits_p, cand);
              }
            } else
#endif
            {
              for (int32_t i = s0; i < s1; ++i) {
                const float vx = px_p[i], vy = py_p[i];
                const float dx = ref_x - vx, dy = ref_y - vy;
                const float d2 = xla_fmaf(dx, dx, dy * dy);
                if (d2 <= tau_f && std::isfinite(d2)) {
                  const float dxp = pqx_f - vx, dyp = pqy_f - vy;
                  if (xla_fmaf(dxp, dxp, dyp * dyp) < ptau_f) continue;
                  const int32_t idx = pi_p[i];
                  if ((bits_p[idx >> 6] >> (idx & 63)) & 1ULL) continue;
                  const uint32_t k = float_to_u32(d2 + 0.0f);
                  if (k <= tau_u32) {
                    cand.push_back((static_cast<uint64_t>(k) << 32) |
                                   (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 16) | 0xFFFFULL);
                  }
                }
              }
            }
          };

          const double r_ub_d = std::sqrt(static_cast<double>(tau_f)) * 1.001 + 1e-3;
          const int32_t gx_lo = safe_floor_clamp((static_cast<double>(ref_x) - r_ub_d - static_cast<double>(ox)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
          const int32_t gx_hi = safe_floor_clamp((static_cast<double>(ref_x) + r_ub_d - static_cast<double>(ox)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
          const int32_t gy_lo = safe_floor_clamp((static_cast<double>(ref_y) - r_ub_d - static_cast<double>(oy)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
          const int32_t gy_hi = safe_floor_clamp((static_cast<double>(ref_y) + r_ub_d - static_cast<double>(oy)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
          const uint64_t xmask = range_mask_u64(gx_lo, gx_hi);
          const double pqx_d = static_cast<double>(pqx_f);
          const double pqy_d = static_cast<double>(pqy_f);
          const double ox_d = static_cast<double>(ox);
          const double oy_d = static_cast<double>(oy);
          const double ptau_d = static_cast<double>(ptau_f);

          for (int32_t gy = gy_lo; gy <= gy_hi; ++gy) {
            uint64_t rm = tk_occ[gy] & xmask;
            if (rm == 0ULL) continue;
            const double cy_lo = oy_d + static_cast<double>(gy) * kTkCellSize;
            const double cy_hi = cy_lo + kTkCellSize;
            const double dyf = std::max(std::fabs(pqy_d - cy_lo), std::fabs(pqy_d - cy_hi));
            const double dyf2 = dyf * dyf;
            while (rm != 0ULL) {
              const int32_t gx = __builtin_ctzll(rm);
              rm &= rm - 1ULL;
              const double clb = tk_cell_min_sq_2d(ref_x, ref_y, ox, oy, gx, gy) * 0.9995;
              if (clb > static_cast<double>(tau_f)) continue;
              const double cx_lo = ox_d + static_cast<double>(gx) * kTkCellSize;
              const double cx_hi = cx_lo + kTkCellSize;
              const double dxf = std::max(std::fabs(pqx_d - cx_lo), std::fabs(pqx_d - cx_hi));
              if ((dxf * dxf + dyf2) * 1.0002 + 1e-4 < ptau_d) continue;
              scan_annulus_cell(gy * kTkG + gx);
            }
          }

          if (tko[kTkOverflow + 1] > tko[kTkOverflow]) {
            const double ov_lb = box_overflow_lb_sq_2d(ref_x, ref_x, ref_y, ref_y, ox, oy);
            if (!(static_cast<double>(tau_f) < ov_lb)) scan_annulus_cell(kTkOverflow);
          }

          // Histogram any newly discovered annulus candidates (~50 items)
          const size_t n_tot = cand.size();
          if (n_tot > static_cast<size_t>(eff_k)) {
            topk_bkt16.resize(n_tot);
            uint16_t* bp = topk_bkt16.data();
            const uint64_t* cp = cand.data();
            for (size_t i = static_cast<size_t>(eff_k); i < n_tot; ++i) {
              const uint32_t ku = static_cast<uint32_t>(cp[i] >> 32);
              float d2;
              std::memcpy(&d2, &ku, 4);
              int bk = static_cast<int>(d2 * bkt_scale);
              if (bk < 0) bk = 0;
              else if (bk >= kNB) bk = kNB - 1;
              bp[i] = static_cast<uint16_t>(bk);
              cnt[bk]++;
            }
          }

          // Zero-nth_element prefix sum & exact bucket cutoff b_cut!
          uint16_t start[kNB];
          uint16_t pos[kNB];
          uint32_t sum = 0;
          uint32_t max_blen = 0;
          int32_t b_cut = kNB - 1;
          for (int32_t j = 0; j < kNB; ++j) {
            const uint32_t c = cnt[j];
            start[j] = static_cast<uint16_t>(sum);
            pos[j] = static_cast<uint16_t>(sum);
            sum += c;
            if (c > max_blen) max_blen = c;
            if (sum >= static_cast<uint32_t>(eff_k)) {
              b_cut = j;
              break;
            }
          }
          const uint32_t n_out = sum;
          topk_radix_tmp.resize(static_cast<size_t>(n_out));
          uint64_t* tp = topk_radix_tmp.data();
          const uint64_t* cp = cand.data();
          const uint16_t* bp = topk_bkt16.data();
          evicted_slots.clear();
          uint64_t* bits_mut = prev_bitset.data();
          const uint16_t b_cut_u16 = static_cast<uint16_t>(b_cut);
          for (size_t i = 0; i < n_tot; ++i) {
            const uint16_t bk = bp[i];
            const uint64_t e = cp[i];
            if (bk <= b_cut_u16) {
              tp[pos[bk]++] = e;
            } else {
              const uint32_t sl = static_cast<uint32_t>(e & 0xFFFFu);
              if (sl != 0xFFFFu) {
                evicted_slots.push_back(static_cast<uint16_t>(sl));
                const uint32_t oidx = static_cast<uint32_t>((e >> 16) & 0xFFFFu);
                bits_mut[oidx >> 6] &= ~(1ULL << (oidx & 63));
              }
            }
          }

          // Single-pass global insertion sort when buckets are tiny (avg ~1 item),
          // else exact per-bucket std::sort (O(K log K) worst-case guarantee!).
          if (max_blen <= 16) {
            for (uint32_t i = 1; i < n_out; ++i) {
              const uint64_t v = tp[i];
              if (tp[i - 1] > v) {
                uint32_t j = i;
                do {
                  tp[j] = tp[j - 1];
                  --j;
                } while (j > 0 && tp[j - 1] > v);
                tp[j] = v;
              }
            }
          } else {
            for (int32_t j = 0; j <= b_cut; ++j) {
              const uint32_t c = cnt[j];
              if (c <= 1) continue;
              const uint32_t s = start[j];
              const uint32_t e_end = s + c;
              if (c <= 32) {
                for (uint32_t i = s + 1; i < e_end; ++i) {
                  const uint64_t v = tp[i];
                  uint32_t k = i;
                  while (k > s && tp[k - 1] > v) {
                    tp[k] = tp[k - 1];
                    --k;
                  }
                  tp[k] = v;
                }
              } else {
                std::sort(tp + s, tp + e_end);
              }
            }
          }

          // Collect any remaining evicted old slots from the tail of boundary bucket b_cut
          for (uint32_t i = static_cast<uint32_t>(eff_k); i < n_out; ++i) {
            const uint64_t e = tp[i];
            const uint32_t sl = static_cast<uint32_t>(e & 0xFFFFu);
            if (sl != 0xFFFFu) {
              evicted_slots.push_back(static_cast<uint16_t>(sl));
              const uint32_t oidx = static_cast<uint32_t>((e >> 16) & 0xFFFFu);
              bits_mut[oidx >> 6] &= ~(1ULL << (oidx & 63));
            }
          }

          // Fused O(churn) in-place slot update + single-pass prefetched 8-stream unpack!
          RgPacked8* pk_mut = prev_pack.data();
          float* px_mut = prev_x.data();
          float* py_mut = prev_y.data();
          int32_t* pi_mut = prev_idx.data();
          uint16_t* ord = prev_order.data();
          size_t ev_i = 0;
          for (int32_t i = 0; i < eff_k; ++i) {
            const uint64_t e = tp[i];
            uint16_t sl = static_cast<uint16_t>(e & 0xFFFFu);
            if (__builtin_expect(sl == 0xFFFFu, 0)) {
              sl = evicted_slots[ev_i++];
              const int32_t oidx = static_cast<int32_t>((e >> 16) & 0xFFFFu);
              const RgPacked8 pe = {rx[oidx], ry[oidx], rz[oidx], rdx[oidx], rdy[oidx], rdz[oidx], rids[oidx], rtypes[oidx]};
              pk_mut[sl] = pe;
              px_mut[sl] = pe.x;
              py_mut[sl] = pe.y;
              pi_mut[sl] = oidx;
              bits_mut[oidx >> 6] |= (1ULL << (oidx & 63));
            }
            ord[i] = sl;
#if WM_CPU_HAVE_X86_SIMD
            if (i + 8 < eff_k) {
              const uint16_t psl = static_cast<uint16_t>(tp[i + 8] & 0xFFFFu);
              if (psl != 0xFFFFu) {
                _mm_prefetch(reinterpret_cast<const char*>(&pk_mut[psl]), _MM_HINT_T0);
              }
            }
#endif
            const RgPacked8& p = pk_mut[sl];
            out_x[i] = p.x; out_y[i] = p.y; out_z[i] = p.z; out_dx[i] = p.dx;
            out_dy[i] = p.dy; out_dz[i] = p.dz; out_ids[i] = p.id; out_types[i] = p.type;
          }
          std::memset(out_v, 1, static_cast<size_t>(eff_k));
          const uint32_t new_tk = static_cast<uint32_t>(tp[eff_k - 1] >> 32);
          float new_tf = INFINITY;
          if (new_tk < 0x7F800000u) std::memcpy(&new_tf, &new_tk, 4);
          prev_qx = ref_x;
          prev_qy = ref_y;
          prev_qx_u32 = float_to_u32(ref_x + 0.0f);
          prev_qy_u32 = float_to_u32(ref_y + 0.0f);
          prev_tau_f = new_tf;
          prev_r = std::isfinite(new_tf) ? std::sqrt(new_tf) : NAN;
          prev_all_finite = std::isfinite(new_tf);
          prev_cache_valid = true;
          return;
        }
      }
    }

    // Case 2: General exact 8m grid scan (step 0, large jump, <K finite pts, P > 65535, non-finite ref)
    cand.clear();
    if (static_cast<int32_t>(cand.capacity()) < eff_k * 3) {
      cand.reserve(static_cast<size_t>(eff_k) * 3);
    }

    auto run_grid_scan = [&](float init_tau_f) -> bool {
      cand.clear();
      float tau_f = init_tau_f;
      uint32_t tau_u32 = std::isfinite(tau_f) ? float_to_u32(tau_f + 0.0f) : 0x7F7FFFFFu;
      const size_t compact_thresh = static_cast<size_t>(eff_k) * 2 + 256;

      auto compact_cand = [&]() {
        if (static_cast<int32_t>(cand.size()) >= eff_k) {
          std::nth_element(cand.begin(), cand.begin() + (eff_k - 1), cand.end());
          cand.resize(static_cast<size_t>(eff_k));
          uint32_t tk = static_cast<uint32_t>(cand[static_cast<size_t>(eff_k - 1)] >> 32);
          if (tk < tau_u32) {
            tau_u32 = tk;
            std::memcpy(&tau_f, &tk, 4);
          }
        }
      };

      auto scan_cell = [&](int32_t cell) {
        const int32_t s0 = tko[cell];
        const int32_t s1 = tko[cell + 1];
        if (s0 >= s1) return;
#if WM_CPU_HAVE_X86_SIMD
        if (g_has_avx2) {
          if (g_has_fma) {
            avx2_fma_scan_topk_cell(px_p, py_p, pi_p, s0, s1, ref_x, ref_y, tau_f, tau_u32, cand);
          } else {
            avx2_scan_topk_cell(px_p, py_p, pi_p, s0, s1, ref_x, ref_y, tau_f, tau_u32, cand);
          }
        } else
#endif
        {
          const bool fin_t = std::isfinite(tau_f);
          for (int32_t i = s0; i < s1; ++i) {
            const float dx = ref_x - px_p[i], dy = ref_y - py_p[i];
            const float d2 = xla_fmaf(dx, dx, dy * dy);
            if (std::isfinite(d2) && (!fin_t || d2 <= tau_f)) {
              const uint32_t k = float_to_u32(d2 + 0.0f);
              if (k <= tau_u32) {
                cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pi_p[i]));
              }
            }
          }
        }
        if (cand.size() >= compact_thresh) compact_cand();
      };

      const int32_t gcx = safe_floor_clamp((static_cast<double>(ref_x) - static_cast<double>(ox)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
      const int32_t gcy = safe_floor_clamp((static_cast<double>(ref_y) - static_cast<double>(oy)) * static_cast<double>(kTkInvCellSize), 0, kTkG - 1);
      const int32_t max_r = std::max(std::max(gcx, kTkG - 1 - gcx), std::max(gcy, kTkG - 1 - gcy));
      bool need_more = true;

      for (int32_t r = 0; r <= max_r && need_more; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kTkG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kTkG - 1, gcx + r);
        const uint64_t edge_xmask = range_mask_u64(x_lo, x_hi);
        const uint64_t side_xmask =
            ((gcx - r >= 0) ? (1ULL << (gcx - r)) : 0ULL) |
            ((gcx + r < kTkG) ? (1ULL << (gcx + r)) : 0ULL);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint64_t rm = tk_occ[gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0ULL) {
            const int32_t gx = __builtin_ctzll(rm);
            rm &= rm - 1ULL;
            if (std::isfinite(tau_f)) {
              const double clb = tk_cell_min_sq_2d(ref_x, ref_y, ox, oy, gx, gy) * 0.9995;
              if (clb > static_cast<double>(tau_f)) continue;
            }
            scan_cell(gy * kTkG + gx);
          }
        }
        if (static_cast<int32_t>(cand.size()) >= eff_k) {
          compact_cand();
          const double next_lb = tk_ring_lb_sq_2d(ref_x, ref_y, ox, oy, gcx, gcy, r + 1);
          if (static_cast<double>(tau_f) < next_lb) need_more = false;
        }
      }
      if (need_more && tko[kTkOverflow + 1] > tko[kTkOverflow]) {
        const double ov_lb = box_overflow_lb_sq_2d(ref_x, ref_x, ref_y, ref_y, ox, oy);
        if (!(static_cast<double>(tau_f) < ov_lb)) scan_cell(kTkOverflow);
      }
      if (static_cast<int32_t>(cand.size()) >= eff_k) {
        compact_cand();
        return true;
      }
      return !std::isfinite(init_tau_f);
    };

    if (q_fin && has_all && total_valid_pts > 0) {
      float init_tau = INFINITY;
      if (prev_k == eff_k && std::isfinite(prev_r) && std::isfinite(prev_qx) && std::isfinite(prev_qy)) {
        const double ddx = static_cast<double>(ref_x) - static_cast<double>(prev_qx);
        const double ddy = static_cast<double>(ref_y) - static_cast<double>(prev_qy);
        const double r_ub = (static_cast<double>(prev_r) + std::sqrt(ddx * ddx + ddy * ddy)) * 1.0005 + 1e-4;
        const double r2_ub = r_ub * r_ub;
        if (std::isfinite(r2_ub) && r2_ub < 1e30) init_tau = static_cast<float>(r2_ub);
      }
      if (!run_grid_scan(init_tau)) run_grid_scan(INFINITY);
    }

    if (static_cast<int32_t>(cand.size()) < eff_k) {
      if (!q_fin || !has_all) {
        cand.clear();
        cand.reserve(static_cast<size_t>(P));
        for (int32_t p = 0; p < P; ++p) {
          uint32_t k = rg_dist_key_u32(ref_x, ref_y, rx[p], ry[p], rvalid[p]);
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(p));
        }
        if (static_cast<int32_t>(cand.size()) > eff_k) {
          std::nth_element(cand.begin(), cand.begin() + eff_k, cand.end());
          cand.resize(static_cast<size_t>(eff_k));
        }
      } else {
        for (int32_t p = 0; p < P && static_cast<int32_t>(cand.size()) < eff_k; ++p) {
          if (!rvalid[p]) {
            cand.push_back((static_cast<uint64_t>(0x7F800000u) << 32) | static_cast<uint32_t>(p));
          } else {
            const float dx = rx[p] - ref_x, dy = ry[p] - ref_y;
            if (std::isinf(xla_fmaf(dx, dx, dy * dy))) {
              cand.push_back((static_cast<uint64_t>(0x7F800000u) << 32) | static_cast<uint32_t>(p));
            }
          }
        }
        for (int32_t p = 0; p < P && static_cast<int32_t>(cand.size()) < eff_k; ++p) {
          if (rvalid[p]) {
            const float dx = rx[p] - ref_x, dy = ry[p] - ref_y;
            if (std::isnan(xla_fmaf(dx, dx, dy * dy))) {
              cand.push_back((static_cast<uint64_t>(0x7FC00000u) << 32) | static_cast<uint32_t>(p));
            }
          }
        }
      }
    }

    uint32_t max_k_c2 = 0u;
    for (int32_t i = 0; i < eff_k; ++i) {
      const uint32_t k = static_cast<uint32_t>(cand[static_cast<size_t>(i)] >> 32);
      if (k > max_k_c2) max_k_c2 = k;
    }
    const uint64_t* sorted_c2 = nullptr;
    if (max_k_c2 < 0x7F800000u) {
      float max_f_c2 = 0.0f;
      std::memcpy(&max_f_c2, &max_k_c2, 4);
      sorted_c2 = linear_bucket_sort_u64_pairs(cand, topk_radix_tmp, topk_bkt, max_f_c2);
    } else {
      std::sort(cand.begin(), cand.end());
      sorted_c2 = cand.data();
    }

    const uint32_t last_tk = static_cast<uint32_t>(sorted_c2[eff_k - 1] >> 32);
    float last_tf = INFINITY;
    if (last_tk < 0x7F800000u) std::memcpy(&last_tf, &last_tk, 4);
    const bool all_fin = q_fin && has_all && std::isfinite(last_tf) && (eff_k <= 65534) && (P <= 65535);
    const bool save_cache = q_fin && (eff_k <= 65534);

    if (save_cache) {
      prev_pack.resize(static_cast<size_t>(eff_k));
      prev_order.resize(static_cast<size_t>(eff_k));
      prev_valid.resize(static_cast<size_t>(eff_k));
      if (all_fin) {
        prev_x.resize(static_cast<size_t>(eff_k));
        prev_y.resize(static_cast<size_t>(eff_k));
        prev_idx.resize(static_cast<size_t>(eff_k));
        prev_bitset.assign(static_cast<size_t>((P + 63) >> 6), 0ULL);
      }
      RgPacked8* pk_out = prev_pack.data();
      uint16_t* ord_out = prev_order.data();
      uint8_t* pv_out = prev_valid.data();
      float* px_out = all_fin ? prev_x.data() : nullptr;
      float* py_out = all_fin ? prev_y.data() : nullptr;
      int32_t* pi_out = all_fin ? prev_idx.data() : nullptr;
      uint64_t* bits_mut = all_fin ? prev_bitset.data() : nullptr;
      for (int32_t i = 0; i < eff_k; ++i) {
        const int32_t oidx = static_cast<int32_t>(sorted_c2[i] & 0xFFFFFFFFULL);
        const RgPacked8 e = {rx[oidx], ry[oidx], rz[oidx], rdx[oidx], rdy[oidx], rdz[oidx], rids[oidx], rtypes[oidx]};
        const uint8_t v = rvalid[oidx];
        pk_out[i] = e;
        ord_out[i] = static_cast<uint16_t>(i);
        pv_out[i] = v;
        if (all_fin) {
          px_out[i] = e.x; py_out[i] = e.y; pi_out[i] = oidx;
          bits_mut[oidx >> 6] |= (1ULL << (oidx & 63));
        }
        out_x[i] = e.x; out_y[i] = e.y; out_z[i] = e.z; out_dx[i] = e.dx;
      }
      for (int32_t i = 0; i < eff_k; ++i) {
        const RgPacked8& e = pk_out[i];
        out_dy[i] = e.dy; out_dz[i] = e.dz; out_ids[i] = e.id; out_types[i] = e.type;
      }
      std::memcpy(out_v, pv_out, static_cast<size_t>(eff_k));
      prev_k = eff_k;
      prev_qx = ref_x;
      prev_qy = ref_y;
      prev_qx_u32 = float_to_u32(ref_x + 0.0f);
      prev_qy_u32 = float_to_u32(ref_y + 0.0f);
      prev_tau_f = last_tf;
      prev_r = std::isfinite(last_tf) ? std::sqrt(last_tf) : NAN;
      prev_all_finite = all_fin;
      prev_cache_valid = true;
    } else {
      prev_cache_valid = false;
      prev_all_finite = false;
      for (int32_t i = 0; i < eff_k; ++i) {
        const int32_t oidx = static_cast<int32_t>(sorted_c2[i] & 0xFFFFFFFFULL);
        out_x[i] = rx[oidx]; out_y[i] = ry[oidx]; out_z[i] = rz[oidx];
        out_dx[i] = rdx[oidx]; out_dy[i] = rdy[oidx]; out_dz[i] = rdz[oidx];
        out_ids[i] = rids[oidx]; out_types[i] = rtypes[oidx]; out_v[i] = rvalid[oidx];
      }
    }
  }
};

/* ---------------- Exact 32-pt Chunk-AABB sdc_paths Cache ---------------- */

struct PathChunkBBox {
  float min_x, max_x, min_y, max_y;
};

struct ScenarioPathsCache {
  int32_t M_paths = 0;
  int32_t L_pts = 0;
  int32_t C_ch = 0;
  bool math_mode = false;
  bool has_nan_path = false;
  std::vector<int32_t> last_valid;
  std::vector<float> start_d;
  std::vector<float> end_d;
  std::vector<double> start_d_f64;
  std::vector<double> end_d_f64;
  std::vector<float> max_seg_len;
  std::vector<uint8_t> has_nonfin_seg;
  std::vector<PathChunkBBox> path_bb;   // [M_paths] whole-path AABB
  std::vector<PathChunkBBox> chunk_bb;  // [M_paths * C_ch]
  std::vector<int32_t> on_route_paths;
  std::vector<int32_t> off_route_paths;

  static void project_polyline_math_f64(
      double qx, double qy, int32_t lv, int32_t L,
      const float* px, const float* py, const uint8_t* pv, const int32_t* pids,
      const PathChunkBBox* bb_row, int32_t c_lim, float pad, bool nonfin_seg,
      double& out_msq, int32_t& out_idx, double& out_t, bool& out_is_seg) {
    if (lv <= 0 || L <= 0) {
      out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false;
      return;
    }
    if (L == 1) {
      if (!pv[0]) { out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false; return; }
      double dx = qx - static_cast<double>(px[0]);
      double dy = qy - static_cast<double>(py[0]);
      out_msq = dx * dx + dy * dy; out_idx = 0; out_t = 0.0; out_is_seg = false;
      return;
    }
    auto is_sv = [&](int32_t k) -> bool {
      if (k < 0 || k >= L - 1) return false;
      if (!pv[k] || !pv[k + 1]) return false;
      if (pids != nullptr && pids[k] != pids[k + 1]) return false;
      return true;
    };

    double msq = INFINITY;
    int32_t best_k = INT32_MAX;
    double best_t = 0.0;
    bool best_seg = false;

    auto eval_k = [&](int32_t k) {
      if (k >= L - 1 || !pv[k]) return;
      const bool sv = is_sv(k);
      const bool psv = (k > 0) && is_sv(k - 1);
      if (!sv && psv) return;
      const double p0x = static_cast<double>(px[k]);
      const double p0y = static_cast<double>(py[k]);
      const double rx = qx - p0x, ry = qy - p0y;
      double t = 0.0;
      double dx = rx, dy = ry;
      if (sv) {
        const double sx = static_cast<double>(px[k + 1]) - p0x;
        const double sy = static_cast<double>(py[k + 1]) - p0y;
        const double sl2 = sx * sx + sy * sy;
        if (sl2 > kEpsD) {
          t = (rx * sx + ry * sy) / sl2;
          if (t < 0.0) t = 0.0;
          else if (t > 1.0) t = 1.0;
          dx = rx - t * sx;
          dy = ry - t * sy;
        }
      }
      double sq = dx * dx + dy * dy;
      if (std::isnan(sq)) sq = -INFINITY;
      if (argmin_better_f64(sq, k, msq, best_k)) {
        msq = sq; best_k = k; best_t = sv ? t : 0.0; best_seg = sv;
      }
    };

    const bool q_fin = std::isfinite(qx) && std::isfinite(qy);
    const int32_t k_lim = std::min(lv, L - 1);
    if (q_fin && !nonfin_seg && bb_row != nullptr && c_lim <= 64) {
      double clb[64];
      int32_t best_c = -1;
      double best_lb = INFINITY;
      const double padd = static_cast<double>(pad) + 1e-3;
      for (int32_t c = 0; c < c_lim; ++c) {
        const PathChunkBBox& bb = bb_row[c];
        double lb;
        if (bb.min_x == INFINITY) {
          lb = INFINITY;
        } else if (!std::isfinite(bb.min_x)) {
          lb = -INFINITY;
        } else {
          double mnx = static_cast<double>(bb.min_x) - padd;
          double mxx = static_cast<double>(bb.max_x) + padd;
          double mny = static_cast<double>(bb.min_y) - padd;
          double mxy = static_cast<double>(bb.max_y) + padd;
          double dx = (qx < mnx) ? (mnx - qx) : ((qx > mxx) ? (qx - mxx) : 0.0);
          double dy = (qy < mny) ? (mny - qy) : ((qy > mxy) ? (qy - mxy) : 0.0);
          lb = (dx * dx + dy * dy) * 0.9995;
        }
        clb[c] = lb;
        if (lb < best_lb) { best_lb = lb; best_c = c; }
      }
      if (best_c >= 0 && best_lb != INFINITY) {
        auto scan_c = [&](int32_t c) {
          int32_t l0 = c << 5;
          int32_t l1 = std::min(k_lim, l0 + 32);
          for (int32_t l = l0; l < l1; ++l) eval_k(l);
        };
        scan_c(best_c);
        for (int32_t c = 0; c < c_lim; ++c) {
          if (c == best_c || clb[c] == INFINITY) continue;
          if (clb[c] > msq) continue;
          scan_c(c);
        }
      }
    } else {
      for (int32_t l = 0; l < k_lim; ++l) eval_k(l);
    }

    // O(1) check of final vertex L-1 if isolated valid vertex
    const bool last_iso = pv[L - 1] && !is_sv(L - 2);
    if (last_iso) {
      double dlx = qx - static_cast<double>(px[L - 1]);
      double dly = qy - static_cast<double>(py[L - 1]);
      double lsq = dlx * dlx + dly * dly;
      if (std::isnan(lsq)) lsq = -INFINITY;
      if (lsq < msq) {
        msq = lsq; best_k = L - 1; best_t = 0.0; best_seg = false;
      }
    }
    if (best_k == INT32_MAX || msq == INFINITY) {
      out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false;
    } else {
      out_msq = msq; out_idx = best_k; out_t = best_t; out_is_seg = best_seg;
    }
  }

  void build(
      const float* sp_x, const float* sp_y, const float* sp_arc,
      const uint8_t* sp_valid, const uint8_t* sp_on_route, const int32_t* sp_ids,
      int32_t M, int32_t L,
      float sx0, float sy0, float sx1, float sy1, bool is_math) {
    M_paths = M;
    L_pts = L;
    C_ch = (L + 31) >> 5;
    math_mode = is_math;
    has_nan_path = false;
    last_valid.assign(static_cast<size_t>(M), 0);
    start_d.assign(static_cast<size_t>(M), 0.0f);
    end_d.assign(static_cast<size_t>(M), 0.0f);
    start_d_f64.assign(static_cast<size_t>(M), 0.0);
    end_d_f64.assign(static_cast<size_t>(M), 0.0);
    max_seg_len.assign(static_cast<size_t>(M), 0.0f);
    has_nonfin_seg.assign(static_cast<size_t>(M), 0);
    path_bb.resize(static_cast<size_t>(M));
    chunk_bb.resize(static_cast<size_t>(M) * static_cast<size_t>(C_ch));
    on_route_paths.clear();
    off_route_paths.clear();

    for (int32_t p = 0; p < M; ++p) {
      const int64_t prow = static_cast<int64_t>(p) * L;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      const float* pa = sp_arc + prow;
      const uint8_t* pv = sp_valid + prow;
      const int32_t* pids = (sp_ids != nullptr) ? (sp_ids + prow) : nullptr;
      const bool is_onr = (sp_on_route == nullptr) || (sp_on_route[p] != 0);
      int32_t lv = 0;
      float bsq_s = INFINITY, bsq_e = INFINITY;
      int32_t bi_s = INT32_MAX, bi_e = INT32_MAX;
      float msl = 0.0f;
      uint8_t nfin = 0;
      float p_mnx = INFINITY, p_mxx = -INFINITY, p_mny = INFINITY, p_mxy = -INFINITY;
      bool p_has_nan = false;

      for (int32_t c = 0; c < C_ch; ++c) {
        const int32_t l0 = c << 5;
        const int32_t l1 = std::min(L, l0 + 32);
        uint32_t vmask = 0u;
#if WM_CPU_HAVE_X86_SIMD
        if (g_has_avx2 && l0 + 32 <= L) {
          vmask = avx2_nonzero_mask32(pv + l0);
          if (vmask == 0u) {
            chunk_bb[static_cast<size_t>(p) * C_ch + c] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
            continue;
          }
          if (vmask == 0xFFFFFFFFu && !is_math && !is_onr) {
            float mnx = INFINITY, mxx = -INFINITY, mny = INFINITY, mxy = -INFINITY;
            lv = l0 + 32;
            if (avx2_chunk32_bbox(px + l0, py + l0, mnx, mxx, mny, mxy)) {
              chunk_bb[static_cast<size_t>(p) * C_ch + c] = {mnx, mxx, mny, mxy};
              if (mnx < p_mnx) p_mnx = mnx;
              if (mxx > p_mxx) p_mxx = mxx;
              if (mny < p_mny) p_mny = mny;
              if (mxy > p_mxy) p_mxy = mxy;
            } else {
              p_has_nan = true;
              chunk_bb[static_cast<size_t>(p) * C_ch + c] = {NAN, NAN, NAN, NAN};
            }
            continue;
          }
        }
#endif
        float mnx = INFINITY, mxx = -INFINITY, mny = INFINITY, mxy = -INFINITY;
        bool has_nan = false;
        auto proc_l = [&](int32_t l) {
          lv = l + 1;
          const float x = px[l], y = py[l];
          if (!std::isfinite(x) || !std::isfinite(y)) {
            has_nan = true;
            p_has_nan = true;
          } else {
            if (x < mnx) mnx = x;
            if (x > mxx) mxx = x;
            if (y < mny) mny = y;
            if (y > mxy) mxy = y;
          }
          if (is_math && l + 1 < L && pv[l + 1] && (pids == nullptr || pids[l] == pids[l + 1])) {
            double sdx = static_cast<double>(px[l + 1]) - static_cast<double>(x);
            double sdy = static_cast<double>(py[l + 1]) - static_cast<double>(y);
            double sl = std::sqrt(sdx * sdx + sdy * sdy);
            if (!std::isfinite(sl)) nfin = 1;
            else if (static_cast<float>(sl) > msl) msl = static_cast<float>(sl);
          }
          if (!is_math && is_onr) {
            const float dxs = sx0 - x, dys = sy0 - y;
            const float sqs = canonicalize_sq_f32(xla_fmaf(dxs, dxs, dys * dys));
            if (argmin_better_f32(sqs, l, bsq_s, bi_s)) { bsq_s = sqs; bi_s = l; }
            const float dxe = sx1 - x, dye = sy1 - y;
            const float sqe = canonicalize_sq_f32(xla_fmaf(dxe, dxe, dye * dye));
            if (argmin_better_f32(sqe, l, bsq_e, bi_e)) { bsq_e = sqe; bi_e = l; }
          }
        };
        if (vmask != 0u) {
          uint32_t m = vmask;
          while (m != 0u) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            proc_l(l0 + bit);
          }
        } else {
          for (int32_t l = l0; l < l1; ++l) {
            if (pv[l]) proc_l(l);
          }
        }
        PathChunkBBox bb;
        if (has_nan) {
          bb = {NAN, NAN, NAN, NAN};
        } else {
          bb = {mnx, mxx, mny, mxy};
          if (mnx < p_mnx) p_mnx = mnx;
          if (mxx > p_mxx) p_mxx = mxx;
          if (mny < p_mny) p_mny = mny;
          if (mxy > p_mxy) p_mxy = mxy;
        }
        chunk_bb[static_cast<size_t>(p) * C_ch + c] = bb;
      }
      last_valid[static_cast<size_t>(p)] = lv;
      max_seg_len[static_cast<size_t>(p)] = msl;
      has_nonfin_seg[static_cast<size_t>(p)] = nfin;
      if (p_has_nan) {
        has_nan_path = true;
        path_bb[static_cast<size_t>(p)] = {NAN, NAN, NAN, NAN};
      } else {
        path_bb[static_cast<size_t>(p)] = {p_mnx, p_mxx, p_mny, p_mxy};
      }
      if (lv > 0) {
        if (is_onr) on_route_paths.push_back(p);
        else off_route_paths.push_back(p);
      }
      if (is_onr) {
        if (is_math) {
          const PathChunkBBox* bbr = chunk_bb.data() + static_cast<size_t>(p) * C_ch;
          const int32_t c_lim = (lv + 31) >> 5;
          double msq0, t0, msq1, t1;
          int32_t idx0, idx1;
          bool seg0, seg1;
          project_polyline_math_f64(sx0, sy0, lv, L, px, py, pv, pids, bbr, c_lim, msl, nfin != 0,
                                    msq0, idx0, t0, seg0);
          int32_t i0n = std::min(idx0 + 1, L - 1);
          double a00 = static_cast<double>(pa[idx0]);
          double a01 = static_cast<double>(pa[i0n]);
          start_d_f64[static_cast<size_t>(p)] = seg0 ? (a00 + t0 * (a01 - a00)) : a00;

          project_polyline_math_f64(sx1, sy1, lv, L, px, py, pv, pids, bbr, c_lim, msl, nfin != 0,
                                    msq1, idx1, t1, seg1);
          int32_t i1n = std::min(idx1 + 1, L - 1);
          double a10 = static_cast<double>(pa[idx1]);
          double a11 = static_cast<double>(pa[i1n]);
          end_d_f64[static_cast<size_t>(p)] = seg1 ? (a10 + t1 * (a11 - a10)) : a10;
        } else {
          start_d[static_cast<size_t>(p)] = pa[(bi_s == INT32_MAX || bsq_s == INFINITY) ? 0 : bi_s];
          end_d[static_cast<size_t>(p)] = pa[(bi_e == INT32_MAX || bsq_e == INFINITY) ? 0 : bi_e];
        }
      }
    }
  }

  inline float path_aabb_lb_sq(int32_t p, float qx, float qy, float pad) const {
    const PathChunkBBox& bb = path_bb[static_cast<size_t>(p)];
    if (bb.min_x == INFINITY) return INFINITY;
    if (!std::isfinite(bb.min_x) || !std::isfinite(qx) || !std::isfinite(qy)) return -INFINITY;
    const float mnx = bb.min_x - pad, mxx = bb.max_x + pad;
    const float mny = bb.min_y - pad, mxy = bb.max_y + pad;
    const float dx = (qx < mnx) ? (mnx - qx) : ((qx > mxx) ? (qx - mxx) : 0.0f);
    const float dy = (qy < mny) ? (mny - qy) : ((qy > mxy) ? (qy - mxy) : 0.0f);
    return (dx * dx + dy * dy) * 0.9995f;
  }

  inline double path_aabb_lb_sq_f64(int32_t p, double qx, double qy, double pad) const {
    const PathChunkBBox& bb = path_bb[static_cast<size_t>(p)];
    if (bb.min_x == INFINITY) return INFINITY;
    if (!std::isfinite(bb.min_x) || !std::isfinite(qx) || !std::isfinite(qy)) return -INFINITY;
    const double mnx = static_cast<double>(bb.min_x) - pad;
    const double mxx = static_cast<double>(bb.max_x) + pad;
    const double mny = static_cast<double>(bb.min_y) - pad;
    const double mxy = static_cast<double>(bb.max_y) + pad;
    const double dx = (qx < mnx) ? (mnx - qx) : ((qx > mxx) ? (qx - mxx) : 0.0);
    const double dy = (qy < mny) ? (mny - qy) : ((qy > mxy) ? (qy - mxy) : 0.0);
    return (dx * dx + dy * dy) * 0.9995;
  }

  void search_path_math(
      int32_t p, float qx, float qy,
      const float* sp_x, const float* sp_y, const uint8_t* sp_valid, const int32_t* sp_ids,
      double& out_msq, int32_t& out_idx, double& out_t, bool& out_is_seg) const {
    const int32_t lv = last_valid[static_cast<size_t>(p)];
    const int64_t prow = static_cast<int64_t>(p) * L_pts;
    const PathChunkBBox* bbr = chunk_bb.data() + static_cast<size_t>(p) * C_ch;
    const int32_t c_lim = (lv + 31) >> 5;
    project_polyline_math_f64(
        static_cast<double>(qx), static_cast<double>(qy), lv, L_pts,
        sp_x + prow, sp_y + prow, sp_valid + prow,
        (sp_ids != nullptr) ? (sp_ids + prow) : nullptr,
        bbr, c_lim, max_seg_len[static_cast<size_t>(p)],
        has_nonfin_seg[static_cast<size_t>(p)] != 0,
        out_msq, out_idx, out_t, out_is_seg);
  }

  void search_path(
      int32_t p, float qx, float qy,
      const float* sp_x, const float* sp_y, const uint8_t* sp_valid,
      float& out_msq, int32_t& out_midx) const {
    const int32_t lv = last_valid[static_cast<size_t>(p)];
    if (lv <= 0) {
      out_msq = INFINITY;
      out_midx = INT32_MAX;
      return;
    }
    const int64_t prow = static_cast<int64_t>(p) * L_pts;
    const float* px = sp_x + prow;
    const float* py = sp_y + prow;
    const uint8_t* pv = sp_valid + prow;
    const int32_t c_lim = (lv + 31) >> 5;
    const PathChunkBBox* bb_row = chunk_bb.data() + static_cast<size_t>(p) * C_ch;

    float msq = INFINITY;
    int32_t midx = INT32_MAX;
    const bool q_fin = std::isfinite(qx) && std::isfinite(qy);

    if (q_fin && c_lim <= 64) {
      float clb[64];
      int32_t best_c = -1;
      float best_lb = INFINITY;
      for (int32_t c = 0; c < c_lim; ++c) {
        const PathChunkBBox& bb = bb_row[c];
        float lb;
        if (bb.min_x == INFINITY) {
          lb = INFINITY;
        } else if (!std::isfinite(bb.min_x)) {
          lb = -INFINITY;
        } else {
          const float dx = (qx < bb.min_x) ? (bb.min_x - qx) : ((qx > bb.max_x) ? (qx - bb.max_x) : 0.0f);
          const float dy = (qy < bb.min_y) ? (bb.min_y - qy) : ((qy > bb.max_y) ? (qy - bb.max_y) : 0.0f);
          lb = (dx * dx + dy * dy) * 0.9995f;
        }
        clb[c] = lb;
        if (lb < best_lb) { best_lb = lb; best_c = c; }
      }
      if (best_c < 0 || best_lb == INFINITY) {
        out_msq = INFINITY;
        out_midx = INT32_MAX;
        return;
      }
      auto scan_chunk = [&](int32_t c) {
        const int32_t l0 = c << 5;
        const int32_t l1 = std::min(lv, l0 + 32);
        for (int32_t l = l0; l < l1; ++l) {
          if (!pv[l]) continue;
          const float dx = px[l] - qx, dy = py[l] - qy;
          const float sq = canonicalize_sq_f32(xla_fmaf(dx, dx, dy * dy));
          if (argmin_better_f32(sq, l, msq, midx)) { msq = sq; midx = l; }
        }
      };
      scan_chunk(best_c);
      for (int32_t c = 0; c < c_lim; ++c) {
        if (c == best_c || clb[c] == INFINITY) continue;
        if (clb[c] > msq) continue;
        scan_chunk(c);
      }
    } else {
      for (int32_t l = 0; l < lv; ++l) {
        if (!pv[l]) continue;
        const float dx = px[l] - qx, dy = py[l] - qy;
        const float sq = canonicalize_sq_f32(xla_fmaf(dx, dx, dy * dy));
        if (argmin_better_f32(sq, l, msq, midx)) { msq = sq; midx = l; }
      }
    }
    out_msq = msq;
    out_midx = (msq == INFINITY || midx == INT32_MAX) ? 0 : midx;
  }
};

/* ---------------- Core Single-(b, s) Metric Evaluation Helper ---------------- */

struct MetricOutputs {
  float* offroad_v; uint8_t* offroad_m;
  float* overlap_v; uint8_t* overlap_m;
  float* logdiv_v;  uint8_t* logdiv_m;
  float* kim_v;     uint8_t* kim_m;
  float* ww_v;      uint8_t* ww_m;
  float* prog_v;    uint8_t* prog_m;
  float* offrt_v;   uint8_t* offrt_m;
};

static inline void eval_one_step_metrics(
    int32_t b, int32_t s, int32_t S, int32_t start_step, int32_t init_steps,
    int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts,
    int32_t sdc_idx,
    const int32_t* active_others, int32_t n_active_others,
    bool use_sdc_buf,
    const float* sdc_buf_b, const uint8_t* sdc_val_b,
    const float* sim_x, const float* sim_y, const float* sim_z,
    const float* sim_vx, const float* sim_vy, const float* sim_yaw,
    const float* sim_l, const float* sim_w, const uint8_t* sim_v,
    const float* log_x, const float* log_y, const float* log_z,
    const float* log_vx, const float* log_vy, const float* log_yaw,
    const float* log_l, const float* log_w, const uint8_t* log_v,
    const uint8_t* is_sdc,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const int32_t* rg_types, const uint8_t* rg_valid,
    const float* sp_x, const float* sp_y, const float* sp_arc,
    const uint8_t* sp_valid, const uint8_t* sp_on_route, const int32_t* sp_ids,
    const ScenarioGrid* grid_b, const ScenarioPathsCache* pcache_b,
    float kim_dt, float kim_dt2, float kim_max_acc, float kim_max_steer,
    int32_t metric_mask, int32_t has_sdc_paths, int32_t math_exact,
    int32_t allow_injection,
    const MetricOutputs& out,
    int64_t custom_out_idx = -1) {
  const int32_t t_raw = start_step + s;
  const int32_t t_eval = clamp_i32(t_raw, 0, T - 1);
  const int64_t out_idx = (custom_out_idx >= 0) ? custom_out_idx : (static_cast<int64_t>(b) * S + s);
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int32_t t0_dim = clamp_i32(init_steps - 1, 0, T - 1);
  const int32_t t_dim = (t_eval <= t0_dim) ? t_eval : t0_dim;

  float cx = 0.0f, cy = 0.0f, cz = 0.0f, cl = 0.0f, cw = 0.0f, cyaw = 0.0f;
  uint8_t cv = 0;

  if (sdc_idx >= 0) {
    const int64_t sdc_off = (b_obj + sdc_idx) * T;
    if (use_sdc_buf) {
      cx = sdc_buf_b[0 * T + t_eval];
      cy = sdc_buf_b[1 * T + t_eval];
      cz = log_z[sdc_off + t_dim];
      cl = log_l[sdc_off + t_dim];
      cw = log_w[sdc_off + t_dim];
      cyaw = sdc_buf_b[4 * T + t_eval];
      cv = sdc_val_b[t_eval] ? 1 : 0;
    } else {
      cx = sim_x[sdc_off + t_eval];
      cy = sim_y[sdc_off + t_eval];
      cz = sim_z[sdc_off + t_eval];
      cl = sim_l[sdc_off + t_eval];
      cw = sim_w[sdc_off + t_eval];
      cyaw = sim_yaw[sdc_off + t_eval];
      cv = sim_v[sdc_off + t_eval] ? 1 : 0;
    }

    // 1) log_divergence
    if (metric_mask & 0x04) {
      const float lx_n = log_x[sdc_off + t_eval];
      const float ly_n = log_y[sdc_off + t_eval];
      const uint8_t lv_n = log_v[sdc_off + t_eval] ? 1 : 0;
      if (math_exact) {
        double ldx = static_cast<double>(cx) - static_cast<double>(lx_n);
        double ldy = static_cast<double>(cy) - static_cast<double>(ly_n);
        out.logdiv_v[out_idx] = static_cast<float>(std::sqrt(ldx * ldx + ldy * ldy));
      } else {
        float ldx = cx - lx_n, ldy = cy - ly_n;
        out.logdiv_v[out_idx] = std::sqrt(xla_fmaf(ldx, ldx, ldy * ldy));
      }
      out.logdiv_m[out_idx] = (cv & lv_n) ? 1 : 0;
    }

    // 2) kinematic_infeasibility
    if (metric_mask & 0x08) {
      if (t_raw <= init_steps - 1) {
        out.kim_v[out_idx] = 0.0f;
        out.kim_m[out_idx] = 0;
      } else {
        const int32_t kt0 = (T >= 2) ? clamp_i32(t_raw - 1, 0, T - 2) : 0;
        const int32_t kt1 = (T >= 2) ? (kt0 + 1) : 0;
        float vx0, vy0, vx1, vy1, y0_raw, y1_raw;
        uint8_t kv0, kv1;
        if (use_sdc_buf) {
          vx0 = sdc_buf_b[2 * T + kt0]; vy0 = sdc_buf_b[3 * T + kt0]; y0_raw = sdc_buf_b[4 * T + kt0];
          vx1 = sdc_buf_b[2 * T + kt1]; vy1 = sdc_buf_b[3 * T + kt1]; y1_raw = sdc_buf_b[4 * T + kt1];
          kv0 = sdc_val_b[kt0] ? 1 : 0; kv1 = sdc_val_b[kt1] ? 1 : 0;
        } else {
          vx0 = sim_vx[sdc_off + kt0]; vy0 = sim_vy[sdc_off + kt0]; y0_raw = sim_yaw[sdc_off + kt0];
          vx1 = sim_vx[sdc_off + kt1]; vy1 = sim_vy[sdc_off + kt1]; y1_raw = sim_yaw[sdc_off + kt1];
          kv0 = sim_v[sdc_off + kt0] ? 1 : 0; kv1 = sim_v[sdc_off + kt1] ? 1 : 0;
        }
        const uint8_t kv = (kv0 & kv1) ? 1 : 0;
        const float kspd0 = std::sqrt(xla_fmaf(vx0, vx0, vy0 * vy0));
        const float kspd1 = std::sqrt(xla_fmaf(vx1, vx1, vy1 * vy1));
        const float kacc = (kspd1 - kspd0) / kim_dt;
        const float ky0 = wrap_yaw_f32(y0_raw);
        const float ky1 = wrap_yaw_f32(y1_raw);
        float kreal_y1 = atan2_exact_f32(vy1, vx1);
        if (std::fabs(kspd1) <= kSpeedLimit) kreal_y1 = ky1;
        const float kdyaw = wrap_yaw_f32(kreal_y1 - ky0);
        const float karc = xla_fmaf(kspd0, kim_dt, (kacc * 0.5f) * kim_dt2);
        float ksteer = kdyaw / karc;
        if (std::fabs(kspd0) < kSpeedLimit || std::fabs(kspd1) < kSpeedLimit) ksteer = 0.0f;
        const float ka_eff = kv ? kacc : 0.0f;
        const float ks_eff = kv ? ksteer : 0.0f;
        const bool infeas = (std::fabs(ka_eff) > (kim_max_acc + kKimEpsilon)) ||
                            (std::fabs(ks_eff) > (kim_max_steer + kKimEpsilon));
        out.kim_v[out_idx] = infeas ? 1.0f : 0.0f;
        out.kim_m[out_idx] = kv;
      }
    }
  } else {
    if (metric_mask & 0x04) { out.logdiv_v[out_idx] = 0.0f; out.logdiv_m[out_idx] = 0; }
    if (metric_mask & 0x08) { out.kim_v[out_idx] = 0.0f; out.kim_m[out_idx] = 0; }
  }

  const float ca = cos_exact_f32(cyaw), sa = sin_exact_f32(cyaw);

  // 3) offroad (exact 2D spatial grid!)
  if (metric_mask & 0x01) {
    if (P > 0 && grid_b != nullptr) {
      const float hl = cl * 0.5f, hw = cw * 0.5f;
      const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
      float qx[4] = {(lc + ws) + cx, (lc - ws) + cx, (-lc - ws) + cx, (-lc + ws) + cx};
      float qy[4] = {(ls - wc) + cy, (ls + wc) + cy, (-ls + wc) + cy, (-ls - wc) + cy};
      const int64_t base_p = static_cast<int64_t>(b) * P;
      const float* rx = rg_x + base_p;
      const float* ry = rg_y + base_p;
      const float* rz = rg_z + base_p;
      const float* rdx = rg_dx + base_p;
      const float* rdy = rg_dy + base_p;
      const int32_t* rids = rg_ids + base_p;
      const int32_t* rtypes = rg_types + base_p;
      const uint8_t* rv = rg_valid + base_p;

      bool any_off = false;
      if (math_exact) {
        any_off = grid_b->eval_offroad_4corners_math(
            cz, qx, qy, rx, ry, rz, rdx, rdy, rids, rtypes, rv, P);
      } else {
        int32_t bidx[4];
        grid_b->query_ed_4corners_algo(cz, qx, qy, bidx);
        for (int c = 0; c < 4; ++c) {
          const int32_t bi = bidx[c];
          const int32_t pi = (bi > 0) ? (bi - 1) : 0;
          const float nx = rx[bi], ny = ry[bi];
          const float nvx = rdx[bi], nvy = rdy[bi];
          const float pvx = rdx[pi], pvy = rdy[pi];
          const float tex = qx[c] - nx, tey = qy[c] - ny;
          const float cp = tex * nvy - tey * nvx;
          const float cp_prior = tex * pvy - tey * pvx;
          const bool prior_same = (rids[bi] == rids[pi]);
          const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
          const float sgn = sign_f32(chosen);
          const float ddx = nx - qx[c], ddy = ny - qy[c];
          const float dist = std::sqrt(ddx * ddx + ddy * ddy) * sgn;
          if (dist > 0.0f) { any_off = true; break; }
        }
      }
      out.offroad_v[out_idx] = any_off ? 1.0f : 0.0f;
      out.offroad_m[out_idx] = 1;
    } else {
      out.offroad_v[out_idx] = 0.0f;
      out.offroad_m[out_idx] = 1;
    }
  }

  // 4) overlap (active-agent AABB-pruned exact 4-corner SAT!)
  if (metric_mask & 0x02) {
    bool hit = false;
    if (cl != 0.0f && cw != 0.0f) {
      const float ra_bound = 0.5f * std::fabs(cl) + 0.5f * std::fabs(cw);
      for (int32_t ai = 0; ai < n_active_others; ++ai) {
        const int32_t j = active_others[ai];
        if (j == sdc_idx) continue;
        const int64_t jrow = (b_obj + j) * T;
        uint8_t jv;
        float xb, yb, lb, wb, ybw;
        if (use_sdc_buf) {
          jv = log_v[jrow + t_eval];
          if (!allow_injection && t_eval > t0_dim && jv) {
            // If !allow_injection, non-SDC object dies permanently once invalid after t0_dim.
            // Check previous validity at t0_dim..t_eval (rare branch).
            for (int32_t tk = t0_dim; tk < t_eval; ++tk) {
              if (!log_v[jrow + tk]) { jv = 0; break; }
            }
          }
          if (!jv) continue;
          lb = log_l[jrow + t_dim];
          wb = log_w[jrow + t_dim];
          if (lb == 0.0f || wb == 0.0f) continue;
          xb = log_x[jrow + t_eval];
          yb = log_y[jrow + t_eval];
          const float r_sum = ra_bound + 0.5f * std::fabs(lb) + 0.5f * std::fabs(wb);
          if (std::fabs(xb - cx) > r_sum || std::fabs(yb - cy) > r_sum) continue;
          ybw = log_yaw[jrow + t_eval];
        } else {
          if (!sim_v[jrow + t_eval]) continue;
          lb = sim_l[jrow + t_eval];
          wb = sim_w[jrow + t_eval];
          if (lb == 0.0f || wb == 0.0f) continue;
          xb = sim_x[jrow + t_eval];
          yb = sim_y[jrow + t_eval];
          const float r_sum = ra_bound + 0.5f * std::fabs(lb) + 0.5f * std::fabs(wb);
          if (std::fabs(xb - cx) > r_sum || std::fabs(yb - cy) > r_sum) continue;
          ybw = sim_yaw[jrow + t_eval];
        }
        if (math_exact) {
          if (overlap_boxes_math_f64(cx, cy, cl, cw, cyaw, xb, yb, lb, wb, ybw)) {
            hit = true;
            break;
          }
        } else {
          if (upstream_overlap_boxes_f32(cx, cy, cl, cw, ca, sa,
                                         xb, yb, lb, wb, cos_exact_f32(ybw), sin_exact_f32(ybw))) {
            hit = true;
            break;
          }
        }
      }
    }
    out.overlap_v[out_idx] = hit ? 1.0f : 0.0f;
    out.overlap_m[out_idx] = cv;
  }

  // 5) Route3 metrics (sdc_wrongway, sdc_progression, sdc_off_route)
  if ((metric_mask & 0x70) && has_sdc_paths && M_paths > 0 && L_pts > 0 && pcache_b != nullptr) {
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    const float* sp_xb = sp_x + sp_base;
    const float* sp_yb = sp_y + sp_base;
    const float* sp_ab = sp_arc + sp_base;
    const uint8_t* sp_vb = sp_valid + sp_base;
    const int32_t* sp_ib = (sp_ids != nullptr) ? (sp_ids + sp_base) : nullptr;
    const bool q_fin = std::isfinite(cx) && std::isfinite(cy);
    const bool no_nan_p = !pcache_b->has_nan_path;

    if (math_exact) {
      double min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
      int32_t bp_c = 0, bseg_c = 0;
      double bt_c = 0.0;
      bool b_is_seg = false;
      for (int32_t p : pcache_b->on_route_paths) {
        if (q_fin && no_nan_p && !pcache_b->has_nonfin_seg[static_cast<size_t>(p)] && std::isfinite(min_on)) {
          const double lb = pcache_b->path_aabb_lb_sq_f64(p, cx, cy, static_cast<double>(pcache_b->max_seg_len[static_cast<size_t>(p)]) + 1e-3);
          if (lb > min_on && lb > min_all) continue;
        }
        double msq = INFINITY, pt = 0.0;
        int32_t pidx = 0;
        bool pseg = false;
        pcache_b->search_path_math(p, cx, cy, sp_xb, sp_yb, sp_vb, sp_ib, msq, pidx, pt, pseg);
        if (msq < min_all) min_all = msq;
        const double sq_v = cv ? msq : INFINITY;
        if (sq_v < min_on) {
          min_on = sq_v; bp_c = p; bseg_c = pidx; bt_c = pt; b_is_seg = pseg;
        }
      }
      // Certified 0-ULP skip of all off-route paths when on-route distance < 2.0 m:
      // min_all <= min_on < 4.0 < 12.25 (ww=0, valid=1), d_on < 2.0 <= 5.0 and d_on - d_off <= d_on < 2.0 (offrt=0, valid=1).
      const bool skip_off = q_fin && no_nan_p && (cv != 0) && std::isfinite(min_on) && (min_on < 4.0);
      if (!skip_off && ((metric_mask & 0x50) != 0)) {
        for (int32_t p : pcache_b->off_route_paths) {
          if (q_fin && no_nan_p && !pcache_b->has_nonfin_seg[static_cast<size_t>(p)]) {
            const double need_bound = std::max(min_all, (cv ? min_off : -INFINITY));
            if (std::isfinite(need_bound)) {
              const double lb = pcache_b->path_aabb_lb_sq_f64(p, cx, cy, static_cast<double>(pcache_b->max_seg_len[static_cast<size_t>(p)]) + 1e-3);
              if (lb > need_bound) continue;
            }
          }
          double msq = INFINITY, pt = 0.0;
          int32_t pidx = 0;
          bool pseg = false;
          pcache_b->search_path_math(p, cx, cy, sp_xb, sp_yb, sp_vb, sp_ib, msq, pidx, pt, pseg);
          if (msq < min_all) min_all = msq;
          const double sq_v = cv ? msq : INFINITY;
          if (sq_v < min_off) min_off = sq_v;
        }
      }
      if (metric_mask & 0x10) {
        const double ww_dist = std::sqrt(min_all);
        const bool ww_v = std::isfinite(ww_dist);
        out.ww_v[out_idx] = (!ww_v || ww_dist < 3.5) ? 0.0f : static_cast<float>(ww_dist);
        out.ww_m[out_idx] = ww_v ? 1 : 0;
      }
      if (metric_mask & 0x40) {
        if (skip_off) {
          out.offrt_v[out_idx] = 0.0f;
          out.offrt_m[out_idx] = 1;
        } else {
          const double d_on = std::sqrt(min_on);
          const double d_off = std::sqrt(min_off);
          const bool off_r = (d_on > 5.0) || ((d_on - d_off) > 2.0);
          const double off_val = off_r ? d_on : 0.0;
          const bool off_v = std::isfinite(off_val);
          out.offrt_v[out_idx] = off_v ? static_cast<float>(off_val) : 0.0f;
          out.offrt_m[out_idx] = off_v ? 1 : 0;
        }
      }
      if (metric_mask & 0x20) {
        const double start_d = pcache_b->start_d_f64[static_cast<size_t>(bp_c)];
        const double end_d = pcache_b->end_d_f64[static_cast<size_t>(bp_c)];
        const int64_t prow = static_cast<int64_t>(bp_c) * L_pts;
        const int32_t i1 = std::min(bseg_c + 1, L_pts - 1);
        const double a0 = static_cast<double>(sp_ab[prow + bseg_c]);
        const double a1 = static_cast<double>(sp_ab[prow + i1]);
        const double curr_d = b_is_seg ? (a0 + bt_c * (a1 - a0)) : a0;
        const bool pv = std::isfinite(min_on);
        const double denom = end_d - start_d;
        const double safe_denom = (denom != 0.0) ? denom : 1.0;
        const double prog = ((end_d == start_d) || (curr_d == end_d))
                                ? 1.0
                                : ((curr_d - start_d) / safe_denom);
        out.prog_v[out_idx] = pv ? static_cast<float>(prog) : 0.0f;
        out.prog_m[out_idx] = pv ? 1 : 0;
      }
    } else {
      float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
      int32_t bp_c = 0, barg_c = 0;

      for (int32_t p : pcache_b->on_route_paths) {
        if (q_fin && no_nan_p && std::isfinite(min_on)) {
          const float lb = pcache_b->path_aabb_lb_sq(p, cx, cy, 0.0f);
          if (lb > min_on && lb > min_all) continue;
        }
        float msq = INFINITY;
        int32_t midx = INT32_MAX;
        pcache_b->search_path(p, cx, cy, sp_xb, sp_yb, sp_vb, msq, midx);
        if (msq < min_all) min_all = msq;
        const float sq_v = cv ? msq : INFINITY;
        if (sq_v < min_on) {
          min_on = sq_v;
          bp_c = p;
          barg_c = (midx == INT32_MAX) ? 0 : midx;
        }
      }
      const bool skip_off = q_fin && no_nan_p && (cv != 0) && std::isfinite(min_on) && (min_on < 4.0f);
      if (!skip_off && ((metric_mask & 0x50) != 0)) {
        for (int32_t p : pcache_b->off_route_paths) {
          if (q_fin && no_nan_p) {
            const float need_bound = std::max(min_all, (cv ? min_off : -INFINITY));
            if (std::isfinite(need_bound)) {
              const float lb = pcache_b->path_aabb_lb_sq(p, cx, cy, 0.0f);
              if (lb > need_bound) continue;
            }
          }
          float msq = INFINITY;
          int32_t midx = INT32_MAX;
          pcache_b->search_path(p, cx, cy, sp_xb, sp_yb, sp_vb, msq, midx);
          if (msq < min_all) min_all = msq;
          const float sq_v = cv ? msq : INFINITY;
          if (sq_v < min_off) min_off = sq_v;
        }
      }

      if (metric_mask & 0x10) {
        const float ww_dist = std::sqrt(min_all);
        const bool ww_v = std::isfinite(ww_dist);
        out.ww_v[out_idx] = (!ww_v || ww_dist < 3.5f) ? 0.0f : ww_dist;
        out.ww_m[out_idx] = ww_v ? 1 : 0;
      }
      if (metric_mask & 0x40) {
        if (skip_off) {
          out.offrt_v[out_idx] = 0.0f;
          out.offrt_m[out_idx] = 1;
        } else {
          const float d_on = std::sqrt(min_on);
          const float d_off = std::sqrt(min_off);
          const bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
          const float off_val = off_r ? d_on : 0.0f;
          const bool off_v = std::isfinite(off_val);
          out.offrt_v[out_idx] = off_v ? off_val : 0.0f;
          out.offrt_m[out_idx] = off_v ? 1 : 0;
        }
      }
      if (metric_mask & 0x20) {
        const float start_d = pcache_b->start_d[static_cast<size_t>(bp_c)];
        const float end_d = pcache_b->end_d[static_cast<size_t>(bp_c)];
        const float curr_d = sp_ab[static_cast<int64_t>(bp_c) * L_pts + barg_c];
        const bool pv = std::isfinite(min_on);
        const float denom = end_d - start_d;
        const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
        const float prog = ((end_d == start_d) || (curr_d == end_d))
                               ? 1.0f
                               : ((curr_d - start_d) / safe_denom);
        out.prog_v[out_idx] = pv ? prog : 0.0f;
        out.prog_m[out_idx] = pv ? 1 : 0;
      }
    }
  } else {
    if (metric_mask & 0x10) { out.ww_v[out_idx] = 0.0f; out.ww_m[out_idx] = 0; }
    if (metric_mask & 0x20) { out.prog_v[out_idx] = 0.0f; out.prog_m[out_idx] = 0; }
    if (metric_mask & 0x40) { out.offrt_v[out_idx] = 0.0f; out.offrt_m[out_idx] = 0; }
  }
}

#ifdef WAYMAX_HAVE_XLA_FFI

/* ---------------- Persistent FFI Scratch Pool (Avoids Per-Batch Malloc/Free) ---------------- */

struct FfiScratchPool {
#if WM_CPU_HAVE_POSIX
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
#endif
  std::vector<int32_t> sdc_idx;
  std::vector<std::vector<int32_t>> sdc_lists;
  std::vector<std::vector<int32_t>> active_others;
  std::vector<float> sdc_buf;
  std::vector<uint8_t> sdc_val;
  std::vector<std::vector<float>> multi_sdc_buf;
  std::vector<std::vector<uint8_t>> multi_sdc_val;
  std::vector<ScenarioGrid> grids;
  std::vector<ScenarioPathsCache> pcaches;

  void lock() {
#if WM_CPU_HAVE_POSIX
    pthread_mutex_lock(&mu);
#endif
  }
  void unlock() {
#if WM_CPU_HAVE_POSIX
    pthread_mutex_unlock(&mu);
#endif
  }
  void clear() {
    lock();
    sdc_idx.clear(); sdc_idx.shrink_to_fit();
    sdc_lists.clear(); sdc_lists.shrink_to_fit();
    active_others.clear(); active_others.shrink_to_fit();
    sdc_buf.clear(); sdc_buf.shrink_to_fit();
    sdc_val.clear(); sdc_val.shrink_to_fit();
    multi_sdc_buf.clear(); multi_sdc_buf.shrink_to_fit();
    multi_sdc_val.clear(); multi_sdc_val.shrink_to_fit();
    grids.clear(); grids.shrink_to_fit();
    pcaches.clear(); pcaches.shrink_to_fit();
    unlock();
  }
};

static FfiScratchPool g_ffi_scratch;

/* ---------------- Whole-Episode Expert Rollout (CPU Parallel) ---------------- */

struct ExpertEvalCoreArgs {
  const float* lx; const float* ly; const float* lz;
  const float* lvx; const float* lvy; const float* lyaw;
  const float* ll; const float* lw; const uint8_t* lv;
  const uint8_t* is_sdc;
  const float* rg_x; const float* rg_y; const float* rg_z;
  const float* rg_dx; const float* rg_dy;
  const int32_t* rg_ids; const int32_t* rg_types; const uint8_t* rg_valid;
  const float* sp_x; const float* sp_y; const float* sp_arc;
  const uint8_t* sp_valid; const uint8_t* sp_on_route; const int32_t* sp_ids;
  MetricOutputs out;
  float* end_x; float* end_y; float* end_z;
  float* end_vx; float* end_vy; float* end_yaw; uint8_t* end_v;
  int32_t B, N, T, P, M_paths, L_pts, init_steps, S;
  int32_t allow_injection, dyn_norm, math_exact;
  float dyn_dt, dyn_dt2, dyn_max_acc, dyn_max_steer;
  float kim_dt, kim_dt2, kim_max_acc, kim_max_steer;
};

static void run_expert_eval_core(const ExpertEvalCoreArgs& a) {
  const int32_t B = a.B, T = a.T, S = a.S;
  if (B <= 0 || S <= 0) return;

  // Fused L2-hot single-phase execution when B >= 16 (or single-threaded):
  // eliminates inter-phase barrier, keeps ScenarioGrid & ScenarioPathsCache in
  // thread-local L1/L2 cache, and avoids touching B-wide scratch arrays!
  if (B >= 16 || g_pool.desired_threads.load(std::memory_order_relaxed) <= 1) {
    struct FusedCtx { const ExpertEvalCoreArgs* a; } fctx{&a};
    g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
      const auto& a = *static_cast<FusedCtx*>(raw)->a;
      const int32_t N = a.N, T = a.T, P = a.P, S = a.S;
      const int32_t t0 = clamp_i32(a.init_steps - 1, 0, T - 1);
      const int32_t t0_dim = t0;
      const float min_a = a.dyn_norm ? -1.0f : -a.dyn_max_acc;
      const float max_a = a.dyn_norm ? 1.0f : a.dyn_max_acc;
      const float min_s = a.dyn_norm ? -1.0f : -a.dyn_max_steer;
      const float max_s = a.dyn_norm ? 1.0f : a.dyn_max_steer;

      auto compute_inv_action = [&](float cvx, float cvy, float cyaw, uint8_t cv,
                                    float lvx_n, float lvy_n, float lyaw_n, uint8_t lv_n,
                                    float& out_acc, float& out_steer) {
        const bool act_valid = (cv != 0) && (lv_n != 0);
        const float spd0 = std::sqrt(xla_fmaf(cvx, cvx, cvy * cvy));
        const float spd1_log = std::sqrt(xla_fmaf(lvx_n, lvx_n, lvy_n * lvy_n));
        float inv_acc = (spd1_log - spd0) / a.dyn_dt;
        const float y0_w = wrap_yaw_f32(cyaw);
        const float y1_w = wrap_yaw_f32(lyaw_n);
        float real_y1 = atan2_exact_f32(lvy_n, lvx_n);
        if (std::fabs(spd1_log) <= kSpeedLimit) real_y1 = y1_w;
        const float dyaw_inv = wrap_yaw_f32(real_y1 - y0_w);
        const float arc_inv = xla_fmaf(spd0, a.dyn_dt, (inv_acc * 0.5f) * a.dyn_dt2);
        float inv_steer = dyaw_inv / arc_inv;
        if (std::fabs(spd0) < kSpeedLimit || std::fabs(spd1_log) < kSpeedLimit) inv_steer = 0.0f;
        if (!act_valid) { inv_acc = 0.0f; inv_steer = 0.0f; }
        if (a.dyn_norm) {
          inv_acc /= a.dyn_max_acc;
          inv_steer /= a.dyn_max_steer;
        }
        out_acc = clamp_nan_f32(inv_acc, min_a, max_a);
        out_steer = clamp_nan_f32(inv_steer, min_s, max_s);
      };

      thread_local ScenarioGrid tl_grid;
      thread_local ScenarioPathsCache tl_pcache;
      thread_local std::vector<int32_t> tl_slist;
      thread_local std::vector<int32_t> tl_others;
      thread_local std::vector<float> tl_sb;
      thread_local std::vector<uint8_t> tl_sv;
      thread_local std::vector<float> tl_mbuf;
      thread_local std::vector<uint8_t> tl_mval;

      if (static_cast<int32_t>(tl_sb.size()) < 6 * T) tl_sb.resize(static_cast<size_t>(6) * T);
      if (static_cast<int32_t>(tl_sv.size()) < T) tl_sv.resize(static_cast<size_t>(T));
      float* sb = tl_sb.data();
      uint8_t* sv = tl_sv.data();

      for (int b = b0; b < b1; ++b) {
        const int64_t b_obj = static_cast<int64_t>(b) * N;
        tl_slist.clear();
        tl_others.clear();
        for (int32_t j = 0; j < N; ++j) {
          if (a.is_sdc[b_obj + j]) {
            tl_slist.push_back(j);
          } else {
            const uint8_t* jv = a.lv + (b_obj + j) * T;
            bool any_v = false;
            for (int32_t t = a.init_steps; t < a.init_steps + S && t < T; ++t) {
              if (jv[t]) { any_v = true; break; }
            }
            if (any_v) tl_others.push_back(j);
          }
        }
        const int32_t si = tl_slist.empty() ? -1 : tl_slist[0];
        float cx = 0.0f, cy = 0.0f, cz = 0.0f, cvx = 0.0f, cvy = 0.0f, cyaw = 0.0f;
        uint8_t cv = 0;
        float lx0 = 0.0f, ly0 = 0.0f, lx_end = 0.0f, ly_end = 0.0f;
        float grid_cx = 0.0f, grid_cy = 0.0f;

        if (tl_slist.size() == 1) {
          const int64_t soff = (b_obj + si) * T;
          for (int32_t t = 0; t <= t0; ++t) {
            sb[0 * T + t] = a.lx[soff + t];
            sb[1 * T + t] = a.ly[soff + t];
            sb[2 * T + t] = a.lvx[soff + t];
            sb[3 * T + t] = a.lvy[soff + t];
            sb[4 * T + t] = a.lyaw[soff + t];
            sv[t] = a.lv[soff + t] ? 1 : 0;
          }
          cx = a.lx[soff + t0]; cy = a.ly[soff + t0]; cz = a.lz[soff + t0];
          cvx = a.lvx[soff + t0]; cvy = a.lvy[soff + t0]; cyaw = a.lyaw[soff + t0];
          cv = a.lv[soff + t0] ? 1 : 0;
          grid_cx = cx; grid_cy = cy;
          lx0 = a.lx[soff + 0]; ly0 = a.ly[soff + 0];
          lx_end = a.lx[soff + (T - 1)]; ly_end = a.ly[soff + (T - 1)];
          for (int32_t s = 0; s < S; ++s) {
            const int32_t tn = clamp_i32(a.init_steps + s, 0, T - 1);
            const uint8_t lv_n = a.lv[soff + tn] ? 1 : 0;
            float inv_acc = 0.0f, inv_steer = 0.0f;
            compute_inv_action(cvx, cvy, cyaw, cv, a.lvx[soff + tn], a.lvy[soff + tn],
                               a.lyaw[soff + tn], lv_n, inv_acc, inv_steer);
            float nx, ny, nvx, nvy, nyaw;
            bicycle_forward(cx, cy, cvx, cvy, cyaw, inv_acc, inv_steer,
                            a.dyn_dt, a.dyn_dt2, a.dyn_max_acc, a.dyn_max_steer,
                            a.dyn_norm, a.math_exact, nx, ny, nvx, nvy, nyaw);
            cx = nx; cy = ny; cvx = nvx; cvy = nvy; cyaw = nyaw;
            cv = (cv != 0) ? 1 : (a.allow_injection ? lv_n : 0);
            sb[0 * T + tn] = cx; sb[1 * T + tn] = cy;
            sb[2 * T + tn] = cvx; sb[3 * T + tn] = cvy;
            sb[4 * T + tn] = cyaw; sv[tn] = cv;
          }
          a.end_x[b] = cx; a.end_y[b] = cy; a.end_z[b] = cz;
          a.end_vx[b] = cvx; a.end_vy[b] = cvy; a.end_yaw[b] = cyaw; a.end_v[b] = cv;
        } else if (tl_slist.size() > 1) {
          const size_t ns = tl_slist.size();
          tl_mbuf.resize(ns * 6 * static_cast<size_t>(T));
          tl_mval.resize(ns * static_cast<size_t>(T));
          for (size_t k = 0; k < ns; ++k) {
            const int64_t soff = (b_obj + tl_slist[k]) * T;
            float* kb = tl_mbuf.data() + k * 6 * T;
            uint8_t* kv = tl_mval.data() + k * T;
            for (int32_t t = 0; t <= t0; ++t) {
              kb[0 * T + t] = a.lx[soff + t]; kb[1 * T + t] = a.ly[soff + t];
              kb[2 * T + t] = a.lvx[soff + t]; kb[3 * T + t] = a.lvy[soff + t];
              kb[4 * T + t] = a.lyaw[soff + t]; kv[t] = a.lv[soff + t] ? 1 : 0;
            }
            grid_cx += a.lx[soff + t0]; grid_cy += a.ly[soff + t0];
          }
          const int64_t s0off = (b_obj + si) * T;
          lx0 = a.lx[s0off + 0]; ly0 = a.ly[s0off + 0];
          lx_end = a.lx[s0off + (T - 1)]; ly_end = a.ly[s0off + (T - 1)];
          for (int32_t s = 0; s < S; ++s) {
            const int32_t tc = clamp_i32(a.init_steps + s - 1, 0, T - 1);
            const int32_t tn = clamp_i32(a.init_steps + s, 0, T - 1);
            float sum_acc = 0.0f, sum_steer = 0.0f;
            for (size_t k = 0; k < ns; ++k) {
              const int64_t soff = (b_obj + tl_slist[k]) * T;
              const float* kb = tl_mbuf.data() + k * 6 * T;
              const uint8_t* kv = tl_mval.data() + k * T;
              float ia = 0.0f, is_ = 0.0f;
              compute_inv_action(kb[2 * T + tc], kb[3 * T + tc], kb[4 * T + tc], kv[tc],
                                 a.lvx[soff + tn], a.lvy[soff + tn], a.lyaw[soff + tn],
                                 a.lv[soff + tn] ? 1 : 0, ia, is_);
              sum_acc += ia; sum_steer += is_;
            }
            for (size_t k = 0; k < ns; ++k) {
              const int64_t soff = (b_obj + tl_slist[k]) * T;
              float* kb = tl_mbuf.data() + k * 6 * T;
              uint8_t* kv = tl_mval.data() + k * T;
              const uint8_t lv_n = a.lv[soff + tn] ? 1 : 0;
              float nx, ny, nvx, nvy, nyaw;
              bicycle_forward(kb[0 * T + tc], kb[1 * T + tc], kb[2 * T + tc], kb[3 * T + tc], kb[4 * T + tc],
                              sum_acc, sum_steer, a.dyn_dt, a.dyn_dt2, a.dyn_max_acc, a.dyn_max_steer,
                              a.dyn_norm, a.math_exact, nx, ny, nvx, nvy, nyaw);
              kb[0 * T + tn] = nx; kb[1 * T + tn] = ny;
              kb[2 * T + tn] = nvx; kb[3 * T + tn] = nvy;
              kb[4 * T + tn] = nyaw;
              kv[tn] = (kv[tc] != 0) ? 1 : (a.allow_injection ? lv_n : 0);
            }
          }
          std::memcpy(sb, tl_mbuf.data(), static_cast<size_t>(6 * T) * sizeof(float));
          std::memcpy(sv, tl_mval.data(), static_cast<size_t>(T));
          const int32_t t_end = clamp_i32(a.init_steps + S - 1, 0, T - 1);
          float ex = 0.0f, ey = 0.0f, ez = 0.0f, evx = 0.0f, evy = 0.0f, eyaw = 0.0f;
          uint8_t ev = 0;
          for (size_t k = 0; k < ns; ++k) {
            const int64_t soff = (b_obj + tl_slist[k]) * T;
            const float* kb = tl_mbuf.data() + k * 6 * T;
            const uint8_t* kv = tl_mval.data() + k * T;
            ex += kb[0 * T + t_end]; ey += kb[1 * T + t_end]; ez += a.lz[soff + t0];
            evx += kb[2 * T + t_end]; evy += kb[3 * T + t_end]; eyaw += kb[4 * T + t_end];
            ev |= kv[t_end];
          }
          a.end_x[b] = ex; a.end_y[b] = ey; a.end_z[b] = ez;
          a.end_vx[b] = evx; a.end_vy[b] = evy; a.end_yaw[b] = eyaw; a.end_v[b] = ev;
        } else {
          a.end_x[b] = 0.0f; a.end_y[b] = 0.0f; a.end_z[b] = 0.0f;
          a.end_vx[b] = 0.0f; a.end_vy[b] = 0.0f; a.end_yaw[b] = 0.0f; a.end_v[b] = 0;
        }

        if (P > 0) {
          const int64_t bp = static_cast<int64_t>(b) * P;
          tl_grid.build(a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                        a.rg_types + bp, a.rg_ids + bp, a.rg_valid + bp,
                        P, grid_cx, grid_cy, false, a.math_exact != 0);
        }
        if (a.M_paths > 0 && a.L_pts > 0) {
          const int64_t spb = static_cast<int64_t>(b) * a.M_paths * a.L_pts;
          const uint8_t* onr_b = a.sp_on_route + static_cast<int64_t>(b) * a.M_paths;
          tl_pcache.build(a.sp_x + spb, a.sp_y + spb, a.sp_arc + spb, a.sp_valid + spb,
                          onr_b, a.sp_ids ? (a.sp_ids + spb) : nullptr,
                          a.M_paths, a.L_pts, lx0, ly0, lx_end, ly_end, a.math_exact != 0);
        }

        const int32_t has_sp = (a.M_paths > 0 && a.L_pts > 0) ? 1 : 0;
        const int32_t n_oth = static_cast<int32_t>(tl_others.size());
        if (tl_slist.size() <= 1) {
          for (int32_t s = 0; s < S; ++s) {
            eval_one_step_metrics(
                b, s, S, a.init_steps, a.init_steps,
                N, T, P, a.M_paths, a.L_pts,
                si, tl_others.data(), n_oth, true, sb, sv,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv,
                a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
                a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
                &tl_grid, &tl_pcache,
                a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
                0x7F, has_sp, a.math_exact, a.allow_injection, a.out);
          }
        } else {
          for (int32_t s = 0; s < S; ++s) {
            eval_one_step_metrics(
                b, s, S, a.init_steps, a.init_steps,
                N, T, P, a.M_paths, a.L_pts,
                si, tl_others.data(), n_oth, true, sb, sv,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv,
                a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
                a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
                nullptr, &tl_pcache,
                a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
                0x7C, has_sp, a.math_exact, a.allow_injection, a.out);
            const int64_t out_idx = static_cast<int64_t>(b) * S + s;
            const int32_t t_eval = clamp_i32(a.init_steps + s, 0, T - 1);
            const int32_t t_dim = (t_eval <= t0_dim) ? t_eval : t0_dim;
            float mcx = 0.0f, mcy = 0.0f, mcz = 0.0f, mcl = 0.0f, mcw = 0.0f, mcyaw = 0.0f;
            uint8_t mcv = 0;
            for (size_t idx_s = 0; idx_s < tl_slist.size(); ++idx_s) {
              const int64_t soff = (b_obj + tl_slist[idx_s]) * T;
              const float* kb = tl_mbuf.data() + idx_s * 6 * T;
              const uint8_t* kv = tl_mval.data() + idx_s * T;
              mcx += kb[0 * T + t_eval]; mcy += kb[1 * T + t_eval]; mcz += a.lz[soff + t_dim];
              mcl += a.ll[soff + t_dim]; mcw += a.lw[soff + t_dim]; mcyaw += kb[4 * T + t_eval];
              mcv |= kv[t_eval] ? 1 : 0;
            }
            const float mca = cos_exact_f32(mcyaw), msa = sin_exact_f32(mcyaw);
            if (P > 0) {
              const float hl = mcl * 0.5f, hw = mcw * 0.5f;
              const float lc = hl * mca, ls = hl * msa, wc = hw * mca, ws = hw * msa;
              float qx[4] = {(lc + ws) + mcx, (lc - ws) + mcx, (-lc - ws) + mcx, (-lc + ws) + mcx};
              float qy[4] = {(ls - wc) + mcy, (ls + wc) + mcy, (-ls + wc) + mcy, (-ls - wc) + mcy};
              const int64_t bp = static_cast<int64_t>(b) * P;
              bool any_off = false;
              if (a.math_exact) {
                any_off = tl_grid.eval_offroad_4corners_math(
                    mcz, qx, qy, a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                    a.rg_dx + bp, a.rg_dy + bp, a.rg_ids + bp, a.rg_types + bp, a.rg_valid + bp, P);
              } else {
                int32_t ed_idx[4];
                tl_grid.query_ed_4corners_algo(mcz, qx, qy, ed_idx);
                for (int corner = 0; corner < 4; ++corner) {
                  const int32_t ie = ed_idx[corner];
                  const int32_t ip = (ie > 0) ? (ie - 1) : 0;
                  const float nx = a.rg_x[bp + ie], ny = a.rg_y[bp + ie];
                  const float nvx = a.rg_dx[bp + ie], nvy = a.rg_dy[bp + ie];
                  const float pvx = a.rg_dx[bp + ip], pvy = a.rg_dy[bp + ip];
                  const bool prior_same = (a.rg_ids[bp + ie] == a.rg_ids[bp + ip]);
                  const float tex = qx[corner] - nx, tey = qy[corner] - ny;
                  const float cp = tex * nvy - tey * nvx;
                  const float cp_prior = tex * pvy - tey * pvx;
                  const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
                  const float sgn = sign_f32(chosen);
                  const float ddx = nx - qx[corner], ddy = ny - qy[corner];
                  if (std::sqrt(ddx * ddx + ddy * ddy) * sgn > 0.0f) { any_off = true; break; }
                }
              }
              a.out.offroad_v[out_idx] = any_off ? 1.0f : 0.0f;
              a.out.offroad_m[out_idx] = 1;
            } else {
              a.out.offroad_v[out_idx] = 0.0f;
              a.out.offroad_m[out_idx] = 1;
            }
            bool hit = false;
            if (mcl != 0.0f && mcw != 0.0f) {
              const float ra_bound = 0.5f * std::fabs(mcl) + 0.5f * std::fabs(mcw);
              for (int32_t j : tl_others) {
                const int64_t jrow = (b_obj + j) * T;
                uint8_t jv = a.lv[jrow + t_eval];
                if (!a.allow_injection && t_eval > t0_dim && jv) {
                  for (int32_t tk = t0_dim; tk < t_eval; ++tk) {
                    if (!a.lv[jrow + tk]) { jv = 0; break; }
                  }
                }
                if (!jv) continue;
                const float lb = a.ll[jrow + t_dim], wb = a.lw[jrow + t_dim];
                if (lb == 0.0f || wb == 0.0f) continue;
                const float xb = a.lx[jrow + t_eval], yb = a.ly[jrow + t_eval];
                const float r_sum = ra_bound + 0.5f * std::fabs(lb) + 0.5f * std::fabs(wb);
                if (std::fabs(xb - mcx) > r_sum || std::fabs(yb - mcy) > r_sum) continue;
                const float ybw = a.lyaw[jrow + t_eval];
                if (a.math_exact ? overlap_boxes_math_f64(mcx, mcy, mcl, mcw, mcyaw, xb, yb, lb, wb, ybw)
                                 : upstream_overlap_boxes_f32(mcx, mcy, mcl, mcw, mca, msa, xb, yb, lb, wb,
                                                              cos_exact_f32(ybw), sin_exact_f32(ybw))) {
                  hit = true;
                  break;
                }
              }
            }
            a.out.overlap_v[out_idx] = hit ? 1.0f : 0.0f;
            a.out.overlap_m[out_idx] = mcv;
          }
        }
      }
    }, &fctx);
    return;
  }

  g_ffi_scratch.lock();
  auto& sdc_idx = g_ffi_scratch.sdc_idx;
  auto& sdc_lists = g_ffi_scratch.sdc_lists;
  auto& active_others = g_ffi_scratch.active_others;
  auto& sdc_buf = g_ffi_scratch.sdc_buf;
  auto& sdc_val = g_ffi_scratch.sdc_val;
  auto& multi_sdc_buf = g_ffi_scratch.multi_sdc_buf;
  auto& multi_sdc_val = g_ffi_scratch.multi_sdc_val;
  auto& grids = g_ffi_scratch.grids;
  auto& pcaches = g_ffi_scratch.pcaches;

  sdc_idx.assign(static_cast<size_t>(B), -1);
  if (static_cast<int32_t>(sdc_lists.size()) < B) sdc_lists.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(active_others.size()) < B) active_others.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(multi_sdc_buf.size()) < B) multi_sdc_buf.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(multi_sdc_val.size()) < B) multi_sdc_val.resize(static_cast<size_t>(B));
  sdc_buf.resize(static_cast<size_t>(B) * 6 * T);
  sdc_val.resize(static_cast<size_t>(B) * T);
  if (static_cast<int32_t>(grids.size()) < B) grids.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(pcaches.size()) < B) pcaches.resize(static_cast<size_t>(B));

  // Phase 1: Per-scenario expert trajectory rollout + spatial grid & paths cache build
  struct Phase1Ctx {
    const ExpertEvalCoreArgs* a;
    int32_t* sdc_idx;
    std::vector<int32_t>* sdc_lists;
    std::vector<int32_t>* active_others;
    float* sdc_buf;
    uint8_t* sdc_val;
    std::vector<float>* multi_sdc_buf;
    std::vector<uint8_t>* multi_sdc_val;
    ScenarioGrid* grids;
    ScenarioPathsCache* pcaches;
  } p1{&a, sdc_idx.data(), sdc_lists.data(), active_others.data(),
       sdc_buf.data(), sdc_val.data(), multi_sdc_buf.data(), multi_sdc_val.data(),
       grids.data(), pcaches.data()};

  g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
    auto* c = static_cast<Phase1Ctx*>(raw);
    const auto& a = *c->a;
    const int32_t N = a.N, T = a.T, P = a.P, S = a.S;
    const int32_t t0 = clamp_i32(a.init_steps - 1, 0, T - 1);
    const float min_a = a.dyn_norm ? -1.0f : -a.dyn_max_acc;
    const float max_a = a.dyn_norm ? 1.0f : a.dyn_max_acc;
    const float min_s = a.dyn_norm ? -1.0f : -a.dyn_max_steer;
    const float max_s = a.dyn_norm ? 1.0f : a.dyn_max_steer;

    auto compute_inv_action = [&](float cvx, float cvy, float cyaw, uint8_t cv,
                                  float lvx_n, float lvy_n, float lyaw_n, uint8_t lv_n,
                                  float& out_acc, float& out_steer) {
      const bool act_valid = (cv != 0) && (lv_n != 0);
      const float spd0 = std::sqrt(xla_fmaf(cvx, cvx, cvy * cvy));
      const float spd1_log = std::sqrt(xla_fmaf(lvx_n, lvx_n, lvy_n * lvy_n));
      float inv_acc = (spd1_log - spd0) / a.dyn_dt;
      const float y0_w = wrap_yaw_f32(cyaw);
      const float y1_w = wrap_yaw_f32(lyaw_n);
      float real_y1 = atan2_exact_f32(lvy_n, lvx_n);
      if (std::fabs(spd1_log) <= kSpeedLimit) real_y1 = y1_w;
      const float dyaw_inv = wrap_yaw_f32(real_y1 - y0_w);
      const float arc_inv = xla_fmaf(spd0, a.dyn_dt, (inv_acc * 0.5f) * a.dyn_dt2);
      float inv_steer = dyaw_inv / arc_inv;
      if (std::fabs(spd0) < kSpeedLimit || std::fabs(spd1_log) < kSpeedLimit) inv_steer = 0.0f;
      if (!act_valid) { inv_acc = 0.0f; inv_steer = 0.0f; }
      if (a.dyn_norm) {
        inv_acc /= a.dyn_max_acc;
        inv_steer /= a.dyn_max_steer;
      }
      out_acc = clamp_nan_f32(inv_acc, min_a, max_a);
      out_steer = clamp_nan_f32(inv_steer, min_s, max_s);
    };

    for (int b = b0; b < b1; ++b) {
      const int64_t b_obj = static_cast<int64_t>(b) * N;
      auto& slist = c->sdc_lists[b];
      slist.clear();
      auto& others = c->active_others[b];
      others.clear();
      for (int32_t j = 0; j < N; ++j) {
        if (a.is_sdc[b_obj + j]) {
          slist.push_back(j);
        } else {
          const uint8_t* jv = a.lv + (b_obj + j) * T;
          bool any_v = false;
          for (int32_t t = a.init_steps; t < a.init_steps + S && t < T; ++t) {
            if (jv[t]) { any_v = true; break; }
          }
          if (any_v) others.push_back(j);
        }
      }
      const int32_t si = slist.empty() ? -1 : slist[0];
      c->sdc_idx[b] = si;

      float* sb = c->sdc_buf + static_cast<int64_t>(b) * 6 * T;
      uint8_t* sv = c->sdc_val + static_cast<int64_t>(b) * T;
      float cx = 0.0f, cy = 0.0f, cz = 0.0f, cvx = 0.0f, cvy = 0.0f, cyaw = 0.0f;
      uint8_t cv = 0;
      float lx0 = 0.0f, ly0 = 0.0f, lx_end = 0.0f, ly_end = 0.0f;
      float grid_cx = 0.0f, grid_cy = 0.0f;

      if (slist.size() == 1) {
        const int64_t soff = (b_obj + si) * T;
        for (int32_t t = 0; t <= t0; ++t) {
          sb[0 * T + t] = a.lx[soff + t];
          sb[1 * T + t] = a.ly[soff + t];
          sb[2 * T + t] = a.lvx[soff + t];
          sb[3 * T + t] = a.lvy[soff + t];
          sb[4 * T + t] = a.lyaw[soff + t];
          sv[t] = a.lv[soff + t] ? 1 : 0;
        }
        cx = a.lx[soff + t0]; cy = a.ly[soff + t0]; cz = a.lz[soff + t0];
        cvx = a.lvx[soff + t0]; cvy = a.lvy[soff + t0]; cyaw = a.lyaw[soff + t0];
        cv = a.lv[soff + t0] ? 1 : 0;
        grid_cx = cx; grid_cy = cy;
        lx0 = a.lx[soff + 0]; ly0 = a.ly[soff + 0];
        lx_end = a.lx[soff + (T - 1)]; ly_end = a.ly[soff + (T - 1)];

        for (int32_t s = 0; s < S; ++s) {
          const int32_t tn = clamp_i32(a.init_steps + s, 0, T - 1);
          const uint8_t lv_n = a.lv[soff + tn] ? 1 : 0;
          float inv_acc = 0.0f, inv_steer = 0.0f;
          compute_inv_action(cvx, cvy, cyaw, cv, a.lvx[soff + tn], a.lvy[soff + tn],
                             a.lyaw[soff + tn], lv_n, inv_acc, inv_steer);
          float nx, ny, nvx, nvy, nyaw;
          bicycle_forward(cx, cy, cvx, cvy, cyaw, inv_acc, inv_steer,
                          a.dyn_dt, a.dyn_dt2, a.dyn_max_acc, a.dyn_max_steer,
                          a.dyn_norm, a.math_exact, nx, ny, nvx, nvy, nyaw);
          cx = nx; cy = ny; cvx = nvx; cvy = nvy; cyaw = nyaw;
          cv = (cv != 0) ? 1 : (a.allow_injection ? lv_n : 0);
          sb[0 * T + tn] = cx; sb[1 * T + tn] = cy;
          sb[2 * T + tn] = cvx; sb[3 * T + tn] = cvy;
          sb[4 * T + tn] = cyaw; sv[tn] = cv;
        }
        a.end_x[b] = cx; a.end_y[b] = cy; a.end_z[b] = cz;
        a.end_vx[b] = cvx; a.end_vy[b] = cvy; a.end_yaw[b] = cyaw; a.end_v[b] = cv;
      } else if (slist.size() > 1) {
        // Multi-SDC exact parity with PlanningAgentEnvironment:
        // expert computes per-object inverse from log_traj[t..t+1], select_by_onehot sums
        // actions across all SDCs, and PlanningAgentDynamics applies the summed action to every SDC.
        const size_t ns = slist.size();
        auto& mbuf = c->multi_sdc_buf[b];
        auto& mval = c->multi_sdc_val[b];
        mbuf.resize(ns * 6 * static_cast<size_t>(T));
        mval.resize(ns * static_cast<size_t>(T));
        for (size_t k = 0; k < ns; ++k) {
          const int64_t soff = (b_obj + slist[k]) * T;
          float* kb = mbuf.data() + k * 6 * T;
          uint8_t* kv = mval.data() + k * T;
          for (int32_t t = 0; t <= t0; ++t) {
            kb[0 * T + t] = a.lx[soff + t]; kb[1 * T + t] = a.ly[soff + t];
            kb[2 * T + t] = a.lvx[soff + t]; kb[3 * T + t] = a.lvy[soff + t];
            kb[4 * T + t] = a.lyaw[soff + t]; kv[t] = a.lv[soff + t] ? 1 : 0;
          }
          grid_cx += a.lx[soff + t0]; grid_cy += a.ly[soff + t0];
        }
        const int64_t s0off = (b_obj + si) * T;
        lx0 = a.lx[s0off + 0]; ly0 = a.ly[s0off + 0];
        lx_end = a.lx[s0off + (T - 1)]; ly_end = a.ly[s0off + (T - 1)];
        for (int32_t s = 0; s < S; ++s) {
          const int32_t tc = clamp_i32(a.init_steps + s - 1, 0, T - 1);
          const int32_t tn = clamp_i32(a.init_steps + s, 0, T - 1);
          float sum_acc = 0.0f, sum_steer = 0.0f;
          for (size_t k = 0; k < ns; ++k) {
            const int64_t soff = (b_obj + slist[k]) * T;
            const float* kb = mbuf.data() + k * 6 * T;
            const uint8_t* kv = mval.data() + k * T;
            float ia = 0.0f, is_ = 0.0f;
            compute_inv_action(kb[2 * T + tc], kb[3 * T + tc], kb[4 * T + tc], kv[tc],
                               a.lvx[soff + tn], a.lvy[soff + tn], a.lyaw[soff + tn],
                               a.lv[soff + tn] ? 1 : 0, ia, is_);
            sum_acc += ia;
            sum_steer += is_;
          }
          for (size_t k = 0; k < ns; ++k) {
            const int64_t soff = (b_obj + slist[k]) * T;
            float* kb = mbuf.data() + k * 6 * T;
            uint8_t* kv = mval.data() + k * T;
            const uint8_t lv_n = a.lv[soff + tn] ? 1 : 0;
            float nx, ny, nvx, nvy, nyaw;
            bicycle_forward(kb[0 * T + tc], kb[1 * T + tc], kb[2 * T + tc], kb[3 * T + tc], kb[4 * T + tc],
                            sum_acc, sum_steer, a.dyn_dt, a.dyn_dt2, a.dyn_max_acc, a.dyn_max_steer,
                            a.dyn_norm, a.math_exact, nx, ny, nvx, nvy, nyaw);
            kb[0 * T + tn] = nx; kb[1 * T + tn] = ny;
            kb[2 * T + tn] = nvx; kb[3 * T + tn] = nvy;
            kb[4 * T + tn] = nyaw;
            kv[tn] = (kv[tc] != 0) ? 1 : (a.allow_injection ? lv_n : 0);
          }
        }
        // Copy argmax SDC (k=0) into sb/sv for standard argmax metrics
        std::memcpy(sb, mbuf.data(), static_cast<size_t>(6 * T) * sizeof(float));
        std::memcpy(sv, mval.data(), static_cast<size_t>(T));
        const int32_t t_end = clamp_i32(a.init_steps + S - 1, 0, T - 1);
        float ex = 0.0f, ey = 0.0f, ez = 0.0f, evx = 0.0f, evy = 0.0f, eyaw = 0.0f;
        uint8_t ev = 0;
        for (size_t k = 0; k < ns; ++k) {
          const int64_t soff = (b_obj + slist[k]) * T;
          const float* kb = mbuf.data() + k * 6 * T;
          const uint8_t* kv = mval.data() + k * T;
          ex += kb[0 * T + t_end]; ey += kb[1 * T + t_end]; ez += a.lz[soff + t0];
          evx += kb[2 * T + t_end]; evy += kb[3 * T + t_end]; eyaw += kb[4 * T + t_end];
          ev |= kv[t_end];
        }
        a.end_x[b] = ex; a.end_y[b] = ey; a.end_z[b] = ez;
        a.end_vx[b] = evx; a.end_vy[b] = evy; a.end_yaw[b] = eyaw; a.end_v[b] = ev;
      } else {
        a.end_x[b] = 0.0f; a.end_y[b] = 0.0f; a.end_z[b] = 0.0f;
        a.end_vx[b] = 0.0f; a.end_vy[b] = 0.0f; a.end_yaw[b] = 0.0f; a.end_v[b] = 0;
      }

      if (P > 0) {
        const int64_t bp = static_cast<int64_t>(b) * P;
        c->grids[b].build(a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                          a.rg_types + bp, a.rg_ids + bp, a.rg_valid + bp,
                          P, grid_cx, grid_cy, false, a.math_exact != 0);
      }
      if (a.M_paths > 0 && a.L_pts > 0) {
        const int64_t spb = static_cast<int64_t>(b) * a.M_paths * a.L_pts;
        const uint8_t* onr_b = a.sp_on_route + static_cast<int64_t>(b) * a.M_paths;
        c->pcaches[b].build(a.sp_x + spb, a.sp_y + spb, a.sp_arc + spb, a.sp_valid + spb,
                            onr_b, a.sp_ids ? (a.sp_ids + spb) : nullptr,
                            a.M_paths, a.L_pts, lx0, ly0, lx_end, ly_end, a.math_exact != 0);
      }
    }
  }, &p1);

  // Phase 2: Parallelize all (B * S) step metric evaluations directly into (*batch, S) outputs!
  struct Phase2Ctx {
    const ExpertEvalCoreArgs* a;
    const int32_t* sdc_idx;
    const std::vector<int32_t>* sdc_lists;
    const std::vector<int32_t>* active_others;
    const float* sdc_buf;
    const uint8_t* sdc_val;
    const std::vector<float>* multi_sdc_buf;
    const std::vector<uint8_t>* multi_sdc_val;
    const ScenarioGrid* grids;
    const ScenarioPathsCache* pcaches;
  } p2{&a, sdc_idx.data(), sdc_lists.data(), active_others.data(),
       sdc_buf.data(), sdc_val.data(), multi_sdc_buf.data(), multi_sdc_val.data(),
       grids.data(), pcaches.data()};

  const int total_bs = B * S;
  const int chunk_bs = std::max(1, std::min(16, total_bs / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 4)));
  g_pool.parallel_for(total_bs, chunk_bs, [](void* raw, int k0, int k1) {
    auto* c = static_cast<Phase2Ctx*>(raw);
    const auto& a = *c->a;
    const int32_t S = a.S;
    for (int k = k0; k < k1; ++k) {
      const int32_t b = k / S;
      const int32_t s = k - b * S;
      const auto& others = c->active_others[b];
      const auto& slist = c->sdc_lists[b];
      if (slist.size() <= 1) {
        eval_one_step_metrics(
            b, s, S, a.init_steps, a.init_steps,
            a.N, a.T, a.P, a.M_paths, a.L_pts,
            c->sdc_idx[b], others.data(), static_cast<int32_t>(others.size()),
            true, c->sdc_buf + static_cast<int64_t>(b) * 6 * a.T,
            c->sdc_val + static_cast<int64_t>(b) * a.T,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv,
            a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
            a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
            &c->grids[b], &c->pcaches[b],
            a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
            0x7F, (a.M_paths > 0 && a.L_pts > 0) ? 1 : 0, a.math_exact,
            a.allow_injection, a.out);
      } else {
        // Multi-SDC: argmax for 0x7C, summed select_by_onehot for offroad/overlap (0x03)
        eval_one_step_metrics(
            b, s, S, a.init_steps, a.init_steps,
            a.N, a.T, a.P, a.M_paths, a.L_pts,
            slist[0], others.data(), static_cast<int32_t>(others.size()),
            true, c->sdc_buf + static_cast<int64_t>(b) * 6 * a.T,
            c->sdc_val + static_cast<int64_t>(b) * a.T,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv,
            a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
            a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
            nullptr, &c->pcaches[b],
            a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
            0x7C, (a.M_paths > 0 && a.L_pts > 0) ? 1 : 0, a.math_exact,
            a.allow_injection, a.out);
        const int64_t out_idx = static_cast<int64_t>(b) * S + s;
        const int32_t t_eval = clamp_i32(a.init_steps + s, 0, a.T - 1);
        const int32_t t0_dim = clamp_i32(a.init_steps - 1, 0, a.T - 1);
        const int32_t t_dim = (t_eval <= t0_dim) ? t_eval : t0_dim;
        const int64_t b_obj = static_cast<int64_t>(b) * a.N;
        const auto& mbuf = c->multi_sdc_buf[b];
        const auto& mval = c->multi_sdc_val[b];
        float cx = 0.0f, cy = 0.0f, cz = 0.0f, cl = 0.0f, cw = 0.0f, cyaw = 0.0f;
        uint8_t cv = 0;
        for (size_t idx_s = 0; idx_s < slist.size(); ++idx_s) {
          const int64_t soff = (b_obj + slist[idx_s]) * a.T;
          const float* kb = mbuf.data() + idx_s * 6 * a.T;
          const uint8_t* kv = mval.data() + idx_s * a.T;
          cx += kb[0 * a.T + t_eval]; cy += kb[1 * a.T + t_eval]; cz += a.lz[soff + t_dim];
          cl += a.ll[soff + t_dim]; cw += a.lw[soff + t_dim]; cyaw += kb[4 * a.T + t_eval];
          cv |= kv[t_eval] ? 1 : 0;
        }
        const float ca = cos_exact_f32(cyaw), sa = sin_exact_f32(cyaw);
        if (a.P > 0) {
          const float hl = cl * 0.5f, hw = cw * 0.5f;
          const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
          float qx[4] = {(lc + ws) + cx, (lc - ws) + cx, (-lc - ws) + cx, (-lc + ws) + cx};
          float qy[4] = {(ls - wc) + cy, (ls + wc) + cy, (-ls + wc) + cy, (-ls - wc) + cy};
          const int64_t bp = static_cast<int64_t>(b) * a.P;
          bool any_off = false;
          if (a.math_exact) {
            any_off = c->grids[b].eval_offroad_4corners_math(
                cz, qx, qy, a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                a.rg_dx + bp, a.rg_dy + bp, a.rg_ids + bp, a.rg_types + bp, a.rg_valid + bp, a.P);
          } else {
            int32_t ed_idx[4];
            c->grids[b].query_ed_4corners_algo(cz, qx, qy, ed_idx);
            for (int corner = 0; corner < 4; ++corner) {
              const int32_t ie = ed_idx[corner];
              const int32_t ip = (ie > 0) ? (ie - 1) : 0;
              const float nx = a.rg_x[bp + ie], ny = a.rg_y[bp + ie];
              const float nvx = a.rg_dx[bp + ie], nvy = a.rg_dy[bp + ie];
              const float pvx = a.rg_dx[bp + ip], pvy = a.rg_dy[bp + ip];
              const bool prior_same = (a.rg_ids[bp + ie] == a.rg_ids[bp + ip]);
              const float tex = qx[corner] - nx, tey = qy[corner] - ny;
              const float cp = tex * nvy - tey * nvx;
              const float cp_prior = tex * pvy - tey * pvx;
              const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
              const float sgn = sign_f32(chosen);
              const float ddx = nx - qx[corner], ddy = ny - qy[corner];
              if (std::sqrt(ddx * ddx + ddy * ddy) * sgn > 0.0f) { any_off = true; break; }
            }
          }
          a.out.offroad_v[out_idx] = any_off ? 1.0f : 0.0f;
          a.out.offroad_m[out_idx] = 1;
        } else {
          a.out.offroad_v[out_idx] = 0.0f;
          a.out.offroad_m[out_idx] = 1;
        }
        bool hit = false;
        if (cl != 0.0f && cw != 0.0f) {
          const float ra_bound = 0.5f * std::fabs(cl) + 0.5f * std::fabs(cw);
          for (int32_t j : others) {
            const int64_t jrow = (b_obj + j) * a.T;
            uint8_t jv = a.lv[jrow + t_eval];
            if (!a.allow_injection && t_eval > t0_dim && jv) {
              for (int32_t tk = t0_dim; tk < t_eval; ++tk) {
                if (!a.lv[jrow + tk]) { jv = 0; break; }
              }
            }
            if (!jv) continue;
            const float lb = a.ll[jrow + t_dim], wb = a.lw[jrow + t_dim];
            if (lb == 0.0f || wb == 0.0f) continue;
            const float xb = a.lx[jrow + t_eval], yb = a.ly[jrow + t_eval];
            const float r_sum = ra_bound + 0.5f * std::fabs(lb) + 0.5f * std::fabs(wb);
            if (std::fabs(xb - cx) > r_sum || std::fabs(yb - cy) > r_sum) continue;
            const float ybw = a.lyaw[jrow + t_eval];
            if (a.math_exact ? overlap_boxes_math_f64(cx, cy, cl, cw, cyaw, xb, yb, lb, wb, ybw)
                             : upstream_overlap_boxes_f32(cx, cy, cl, cw, ca, sa, xb, yb, lb, wb,
                                                          cos_exact_f32(ybw), sin_exact_f32(ybw))) {
              hit = true;
              break;
            }
          }
        }
        a.out.overlap_v[out_idx] = hit ? 1.0f : 0.0f;
        a.out.overlap_m[out_idx] = cv;
      }
    }
  }, &p2);
  g_ffi_scratch.unlock();
}

/* ---------------- Whole-Episode Arbitrary-Trajectory Metrics (CPU Parallel) ---------------- */

struct RolloutMetricsCoreArgs {
  const float* sx; const float* sy; const float* sz;
  const float* svx; const float* svy; const float* syaw;
  const float* sl; const float* sw; const uint8_t* sv;
  const float* lx; const float* ly; const uint8_t* lv;
  const uint8_t* is_sdc;
  const float* rg_x; const float* rg_y; const float* rg_z;
  const float* rg_dx; const float* rg_dy;
  const int32_t* rg_ids; const int32_t* rg_types; const uint8_t* rg_valid;
  const float* sp_x; const float* sp_y; const float* sp_arc;
  const uint8_t* sp_valid; const uint8_t* sp_on_route; const int32_t* sp_ids;
  MetricOutputs out;  // Each output has shape (B, S)
  int32_t B, N, T, P, M_paths, L_pts, start_step, S, init_steps;
  int32_t metric_mask, has_sdc_paths, math_exact;
  float kim_dt, kim_dt2, kim_max_acc, kim_max_steer;
};

static void run_rollout_metrics_core(const RolloutMetricsCoreArgs& a) {
  const int32_t B = a.B, S = a.S;
  if (B <= 0 || S <= 0) return;

  g_ffi_scratch.lock();
  auto& sdc_idx = g_ffi_scratch.sdc_idx;
  auto& sdc_lists = g_ffi_scratch.sdc_lists;
  auto& active_others = g_ffi_scratch.active_others;
  auto& grids = g_ffi_scratch.grids;
  auto& pcaches = g_ffi_scratch.pcaches;

  sdc_idx.assign(static_cast<size_t>(B), -1);
  if (static_cast<int32_t>(sdc_lists.size()) < B) sdc_lists.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(active_others.size()) < B) active_others.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(grids.size()) < B) grids.resize(static_cast<size_t>(B));
  if (static_cast<int32_t>(pcaches.size()) < B) pcaches.resize(static_cast<size_t>(B));

  struct PrepCtx {
    const RolloutMetricsCoreArgs* a;
    int32_t* sdc_idx;
    std::vector<int32_t>* sdc_lists;
    std::vector<int32_t>* active_others;
    ScenarioGrid* grids;
    ScenarioPathsCache* pcaches;
  } prep{&a, sdc_idx.data(), sdc_lists.data(), active_others.data(), grids.data(), pcaches.data()};

  g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
    auto* c = static_cast<PrepCtx*>(raw);
    const auto& a = *c->a;
    const int32_t N = a.N, T = a.T, P = a.P, S = a.S;
    const int32_t t0 = clamp_i32(a.start_step, 0, T - 1);
    for (int b = b0; b < b1; ++b) {
      const int64_t b_obj = static_cast<int64_t>(b) * N;
      auto& slist = c->sdc_lists[b];
      slist.clear();
      auto& others = c->active_others[b];
      others.clear();
      for (int32_t j = 0; j < N; ++j) {
        if (a.is_sdc[b_obj + j]) {
          slist.push_back(j);
        } else if (a.metric_mask & 0x02) {
          const uint8_t* jv = a.sv + (b_obj + j) * T;
          bool any_v = false;
          for (int32_t s = 0; s < S; ++s) {
            int32_t te = clamp_i32(a.start_step + s, 0, T - 1);
            if (jv[te]) { any_v = true; break; }
          }
          if (any_v) others.push_back(j);
        }
      }
      const int32_t si = slist.empty() ? -1 : slist[0];
      c->sdc_idx[b] = si;
      float cx0 = 0.0f, cy0 = 0.0f, lx0 = 0.0f, ly0 = 0.0f, lx1 = 0.0f, ly1 = 0.0f;
      for (int32_t sj : slist) {
        const int64_t soff = (b_obj + sj) * T;
        cx0 += a.sx[soff + t0]; cy0 += a.sy[soff + t0];
      }
      if (si >= 0) {
        const int64_t soff = (b_obj + si) * T;
        lx0 = a.lx[soff + 0]; ly0 = a.ly[soff + 0];
        lx1 = a.lx[soff + (T - 1)]; ly1 = a.ly[soff + (T - 1)];
      }
      if ((a.metric_mask & 0x01) && P > 0 && a.rg_x != nullptr) {
        const int64_t bp = static_cast<int64_t>(b) * P;
        c->grids[b].build(a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                          a.rg_types + bp, a.rg_ids + bp, a.rg_valid + bp,
                          P, cx0, cy0, false, a.math_exact != 0);
      }
      if ((a.metric_mask & 0x70) && a.has_sdc_paths && a.M_paths > 0 && a.L_pts > 0 && a.sp_x != nullptr) {
        const int64_t spb = static_cast<int64_t>(b) * a.M_paths * a.L_pts;
        const uint8_t* onr_b = a.sp_on_route ? (a.sp_on_route + static_cast<int64_t>(b) * a.M_paths) : nullptr;
        c->pcaches[b].build(a.sp_x + spb, a.sp_y + spb, a.sp_arc + spb, a.sp_valid + spb,
                            onr_b, a.sp_ids ? (a.sp_ids + spb) : nullptr,
                            a.M_paths, a.L_pts, lx0, ly0, lx1, ly1, a.math_exact != 0);
      }
    }
  }, &prep);

  float* dst_v[7] = {a.out.offroad_v, a.out.overlap_v, a.out.logdiv_v, a.out.kim_v,
                     a.out.ww_v, a.out.prog_v, a.out.offrt_v};
  uint8_t* dst_m[7] = {a.out.offroad_m, a.out.overlap_m, a.out.logdiv_m, a.out.kim_m,
                       a.out.ww_m, a.out.prog_m, a.out.offrt_m};
  for (int m = 0; m < 7; ++m) {
    if (!(a.metric_mask & (1 << m))) {
      if (dst_v[m]) std::memset(dst_v[m], 0, static_cast<size_t>(B) * S * sizeof(float));
      if (dst_m[m]) std::memset(dst_m[m], 0, static_cast<size_t>(B) * S);
    }
  }

  struct EvalCtx {
    const RolloutMetricsCoreArgs* a;
    const int32_t* sdc_idx;
    const std::vector<int32_t>* sdc_lists;
    const std::vector<int32_t>* active_others;
    const ScenarioGrid* grids;
    const ScenarioPathsCache* pcaches;
  } ev{&a, sdc_idx.data(), sdc_lists.data(), active_others.data(), grids.data(), pcaches.data()};

  const int total_bs = B * S;
  const int chunk_bs = std::max(1, std::min(16, total_bs / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 4)));
  g_pool.parallel_for(total_bs, chunk_bs, [](void* raw, int k0, int k1) {
    auto* c = static_cast<EvalCtx*>(raw);
    const auto& a = *c->a;
    const int32_t S = a.S;
    for (int k = k0; k < k1; ++k) {
      const int32_t b = k / S;
      const int32_t s = k - b * S;
      const auto& others = c->active_others[b];
      const auto& slist = c->sdc_lists[b];
      if (slist.size() <= 1) {
        eval_one_step_metrics(
            b, s, S, a.start_step, a.init_steps,
            a.N, a.T, a.P, a.M_paths, a.L_pts,
            c->sdc_idx[b], others.data(), static_cast<int32_t>(others.size()),
            false, nullptr, nullptr,
            a.sx, a.sy, a.sz, a.svx, a.svy, a.syaw, a.sl, a.sw, a.sv,
            a.lx, a.ly, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, a.lv,
            a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
            a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
            (a.metric_mask & 0x01) ? &c->grids[b] : nullptr,
            ((a.metric_mask & 0x70) && a.has_sdc_paths) ? &c->pcaches[b] : nullptr,
            a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
            a.metric_mask, a.has_sdc_paths, a.math_exact, 1, a.out);
      } else {
        // Multi-SDC edge case: match PlanningAgentEnvironment._compute_metrics_impl bit-for-bit:
        // - log_divergence, kim, route3 (0x7C) gather argmax(is_sdc) == slist[0].
        // - offroad & overlap (0x03) use select_by_onehot (summed fields, OR'd valid) against ~is_sdc.
        const int32_t argmax_mask = a.metric_mask & 0x7C;
        if (argmax_mask != 0) {
          eval_one_step_metrics(
              b, s, S, a.start_step, a.init_steps,
              a.N, a.T, a.P, a.M_paths, a.L_pts,
              slist[0], others.data(), static_cast<int32_t>(others.size()),
              false, nullptr, nullptr,
              a.sx, a.sy, a.sz, a.svx, a.svy, a.syaw, a.sl, a.sw, a.sv,
              a.lx, a.ly, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, a.lv,
              a.is_sdc, a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
              a.sp_x, a.sp_y, a.sp_arc, a.sp_valid, a.sp_on_route, a.sp_ids,
              nullptr,
              ((argmax_mask & 0x70) && a.has_sdc_paths) ? &c->pcaches[b] : nullptr,
              a.kim_dt, a.kim_dt2, a.kim_max_acc, a.kim_max_steer,
              argmax_mask, a.has_sdc_paths, a.math_exact, 1, a.out);
        }
        if (a.metric_mask & 0x03) {
          const int64_t out_idx = static_cast<int64_t>(b) * S + s;
          const int32_t t_eval = clamp_i32(a.start_step + s, 0, a.T - 1);
          const int64_t b_obj = static_cast<int64_t>(b) * a.N;
          float cx = 0.0f, cy = 0.0f, cz = 0.0f, cl = 0.0f, cw = 0.0f, cyaw = 0.0f;
          uint8_t cv = 0;
          for (int32_t sj : slist) {
            const int64_t off = (b_obj + sj) * a.T + t_eval;
            cx += a.sx[off]; cy += a.sy[off]; cz += a.sz[off];
            cl += a.sl[off]; cw += a.sw[off]; cyaw += a.syaw[off];
            cv |= a.sv[off] ? 1 : 0;
          }
          const float ca = cos_exact_f32(cyaw), sa = sin_exact_f32(cyaw);
          if (a.metric_mask & 0x01) {
            if (a.P > 0) {
              const float hl = cl * 0.5f, hw = cw * 0.5f;
              const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
              float qx[4] = {(lc + ws) + cx, (lc - ws) + cx, (-lc - ws) + cx, (-lc + ws) + cx};
              float qy[4] = {(ls - wc) + cy, (ls + wc) + cy, (-ls + wc) + cy, (-ls - wc) + cy};
              const int64_t bp = static_cast<int64_t>(b) * a.P;
              bool any_off = false;
              if (a.math_exact) {
                any_off = c->grids[b].eval_offroad_4corners_math(
                    cz, qx, qy, a.rg_x + bp, a.rg_y + bp, a.rg_z + bp,
                    a.rg_dx + bp, a.rg_dy + bp, a.rg_ids + bp, a.rg_types + bp, a.rg_valid + bp, a.P);
              } else {
                int32_t ed_idx[4];
                c->grids[b].query_ed_4corners_algo(cz, qx, qy, ed_idx);
                for (int corner = 0; corner < 4; ++corner) {
                  const int32_t ie = ed_idx[corner];
                  const int32_t ip = (ie > 0) ? (ie - 1) : 0;
                  const float nx = a.rg_x[bp + ie], ny = a.rg_y[bp + ie];
                  const float nvx = a.rg_dx[bp + ie], nvy = a.rg_dy[bp + ie];
                  const float pvx = a.rg_dx[bp + ip], pvy = a.rg_dy[bp + ip];
                  const bool prior_same = (a.rg_ids[bp + ie] == a.rg_ids[bp + ip]);
                  const float tex = qx[corner] - nx, tey = qy[corner] - ny;
                  const float cp = tex * nvy - tey * nvx;
                  const float cp_prior = tex * pvy - tey * pvx;
                  const float chosen = (prior_same && (cp_prior < cp)) ? cp_prior : cp;
                  const float sgn = sign_f32(chosen);
                  const float ddx = nx - qx[corner], ddy = ny - qy[corner];
                  if (std::sqrt(ddx * ddx + ddy * ddy) * sgn > 0.0f) { any_off = true; break; }
                }
              }
              a.out.offroad_v[out_idx] = any_off ? 1.0f : 0.0f;
              a.out.offroad_m[out_idx] = 1;
            } else {
              a.out.offroad_v[out_idx] = 0.0f;
              a.out.offroad_m[out_idx] = 1;
            }
          }
          if (a.metric_mask & 0x02) {
            bool hit = false;
            if (cl != 0.0f && cw != 0.0f) {
              const float ra_bound = 0.5f * std::fabs(cl) + 0.5f * std::fabs(cw);
              for (int32_t j : others) {
                const int64_t joff = (b_obj + j) * a.T + t_eval;
                if (!a.sv[joff]) continue;
                const float lb = a.sl[joff], wb = a.sw[joff];
                if (lb == 0.0f || wb == 0.0f) continue;
                const float xb = a.sx[joff], yb = a.sy[joff];
                const float r_sum = ra_bound + 0.5f * std::fabs(lb) + 0.5f * std::fabs(wb);
                if (std::fabs(xb - cx) > r_sum || std::fabs(yb - cy) > r_sum) continue;
                const float ybw = a.syaw[joff];
                if (a.math_exact ? overlap_boxes_math_f64(cx, cy, cl, cw, cyaw, xb, yb, lb, wb, ybw)
                                 : upstream_overlap_boxes_f32(cx, cy, cl, cw, ca, sa, xb, yb, lb, wb,
                                                              cos_exact_f32(ybw), sin_exact_f32(ybw))) {
                  hit = true;
                  break;
                }
              }
            }
            a.out.overlap_v[out_idx] = hit ? 1.0f : 0.0f;
            a.out.overlap_m[out_idx] = cv;
          }
        }
      }
    }
  }, &ev);
  g_ffi_scratch.unlock();
}

#endif  // WAYMAX_HAVE_XLA_FFI

/* ---------------- CpuSession: Stateful Zero-Copy ClosedLoopSession Backend ---------------- */

struct CpuSessionData {
  // Pinned Python buffers (released in close / dealloc)
  Py_buffer log_b[11];  // x,y,z,vx,vy,yaw,v,ts,l,w,h
  Py_buffer is_sdc_b;
  Py_buffer rg_b[9];    // x,y,z,dx,dy,dz,ids,types,valid
  Py_buffer sp_b[6];    // x,y,arc,valid,on_route,ids
  bool has_log = false;
  bool has_rg = false;
  bool has_sp = false;

  int32_t B = 0, N = 0, T = 0, P = 0, M_paths = 0, L_pts = 0;
  int32_t init_steps = 11, t_cur = 10;
  int32_t dyn_kind = 0;  // 0=bicycle, 1=state
  float dt = 0.1f, dt2 = 0.01f, max_acc = 6.0f, max_steer = 0.3f;
  double dt_d = 0.1, max_acc_d = 6.0, max_steer_d = 0.3;
  int32_t norm_act = 0, allow_inj = 1, math_exact = 0;
  bool multi_sdc = false;
  bool rg_grid_built = false;
  bool rg_grid_has_all = false;
  bool sp_cache_built = false;

  std::vector<int32_t> sdc_idx;
  std::vector<std::vector<int32_t>> active_others;
  std::vector<float> sdc_buf;    // [B, 6, T]: x,y,vx,vy,yaw,unused
  std::vector<double> sdc_cur_f64;  // [B, 5]: persistent FP64 state for math_exact
  std::vector<uint8_t> sdc_val;  // [B, T]
  std::vector<ScenarioGrid> grids;
  std::vector<ScenarioPathsCache> pcaches;

  void release_buffers() {
    if (has_log) {
      for (int i = 0; i < 11; ++i) PyBuffer_Release(&log_b[i]);
      PyBuffer_Release(&is_sdc_b);
      has_log = false;
    }
    if (has_rg) {
      for (int i = 0; i < 9; ++i) PyBuffer_Release(&rg_b[i]);
      has_rg = false;
    }
    if (has_sp) {
      for (int i = 0; i < 6; ++i) PyBuffer_Release(&sp_b[i]);
      has_sp = false;
    }
    rg_grid_built = false;
    rg_grid_has_all = false;
    sp_cache_built = false;
  }

  void ensure_rg_grid(bool need_all) {
    if (!has_rg || P <= 0) return;
    if (rg_grid_built && (!need_all || rg_grid_has_all)) return;
    grids.resize(static_cast<size_t>(B));
    struct Ctx {
      CpuSessionData* d;
      bool need_all;
    } ctx{this, need_all};
    g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
      auto* c = static_cast<Ctx*>(raw);
      auto* d = c->d;
      const int32_t P = d->P, T = d->T;
      const int32_t t0 = clamp_i32(d->init_steps - 1, 0, T - 1);
      const float* rx = static_cast<const float*>(d->rg_b[0].buf);
      const float* ry = static_cast<const float*>(d->rg_b[1].buf);
      const float* rz = static_cast<const float*>(d->rg_b[2].buf);
      const int32_t* rids = static_cast<const int32_t*>(d->rg_b[6].buf);
      const int32_t* rtypes = static_cast<const int32_t*>(d->rg_b[7].buf);
      const uint8_t* rv = static_cast<const uint8_t*>(d->rg_b[8].buf);
      for (int b = b0; b < b1; ++b) {
        const int64_t bp = static_cast<int64_t>(b) * P;
        const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
        float cx0 = (d->sdc_idx[static_cast<size_t>(b)] >= 0) ? sb[0 * T + t0] : 0.0f;
        float cy0 = (d->sdc_idx[static_cast<size_t>(b)] >= 0) ? sb[1 * T + t0] : 0.0f;
        auto& g = d->grids[static_cast<size_t>(b)];
        g.build(
            rx + bp, ry + bp, rz + bp, rtypes + bp, rids + bp, rv + bp,
            P, cx0, cy0, c->need_all, d->math_exact != 0);
      }
    }, &ctx);
    rg_grid_built = true;
    if (need_all) rg_grid_has_all = true;
  }

  void ensure_sp_cache() {
    if (!has_sp || M_paths <= 0 || L_pts <= 0 || sp_cache_built) return;
    pcaches.resize(static_cast<size_t>(B));
    g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
      auto* d = static_cast<CpuSessionData*>(raw);
      const int32_t N = d->N, T = d->T, M = d->M_paths, L = d->L_pts;
      const float* lx = static_cast<const float*>(d->log_b[0].buf);
      const float* ly = static_cast<const float*>(d->log_b[1].buf);
      const float* sx = static_cast<const float*>(d->sp_b[0].buf);
      const float* sy = static_cast<const float*>(d->sp_b[1].buf);
      const float* sa = static_cast<const float*>(d->sp_b[2].buf);
      const uint8_t* sv = static_cast<const uint8_t*>(d->sp_b[3].buf);
      const uint8_t* son = static_cast<const uint8_t*>(d->sp_b[4].buf);
      const int32_t* sids = static_cast<const int32_t*>(d->sp_b[5].buf);
      for (int b = b0; b < b1; ++b) {
        int32_t si = d->sdc_idx[static_cast<size_t>(b)];
        float lx0 = 0.0f, ly0 = 0.0f, lx1 = 0.0f, ly1 = 0.0f;
        if (si >= 0) {
          int64_t off = (static_cast<int64_t>(b) * N + si) * T;
          lx0 = lx[off + 0]; ly0 = ly[off + 0];
          lx1 = lx[off + (T - 1)]; ly1 = ly[off + (T - 1)];
        }
        int64_t spb = static_cast<int64_t>(b) * M * L;
        d->pcaches[static_cast<size_t>(b)].build(
            sx + spb, sy + spb, sa + spb, sv + spb,
            son + static_cast<int64_t>(b) * M, sids + spb,
            M, L, lx0, ly0, lx1, ly1, d->math_exact != 0);
      }
    }, this);
    sp_cache_built = true;
  }
};

struct CpuSessionObject {
  PyObject_HEAD
  CpuSessionData* data;
};

static void CpuSession_dealloc(CpuSessionObject* self) {
  if (self->data) {
    self->data->release_buffers();
    delete self->data;
    self->data = nullptr;
  }
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int CpuSession_init(CpuSessionObject* self, PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(kwds)) {
  self->data = new CpuSessionData();
  return 0;
}

static bool get_buf_seq(PyObject* seq_obj, int expected, Py_buffer* out, bool writable) {
  PyObject* seq = PySequence_Fast(seq_obj, "expected buffer sequence");
  if (!seq) return false;
  if (PySequence_Fast_GET_SIZE(seq) != expected) {
    Py_DECREF(seq);
    PyErr_Format(PyExc_ValueError, "Expected %d buffers", expected);
    return false;
  }
  int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
  for (int i = 0; i < expected; ++i) {
    if (PyObject_GetBuffer(PySequence_Fast_GET_ITEM(seq, i), &out[i], flags) != 0) {
      for (int j = 0; j < i; ++j) PyBuffer_Release(&out[j]);
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

static PyObject* CpuSession_reset_v2(CpuSessionObject* self, PyObject* args) {
  PyObject *log_seq = nullptr, *is_sdc_obj = nullptr, *rg_seq = nullptr, *sp_seq = nullptr;
  int B = 0, N = 0, T = 0, P = 0, M_paths = 0, L_pts = 0;
  int init_steps = 11, dyn_kind = 0, norm_act = 0, allow_inj = 1, math_exact = 0;
  double dt_d = 0.1, max_acc_d = 6.0, max_steer_d = 0.3;
  if (!PyArg_ParseTuple(
          args, "OOOOiiiiiiiiiiiddd",
          &log_seq, &is_sdc_obj, &rg_seq, &sp_seq,
          &B, &N, &T, &P, &M_paths, &L_pts,
          &init_steps, &dyn_kind, &norm_act, &allow_inj, &math_exact,
          &dt_d, &max_acc_d, &max_steer_d)) {
    return nullptr;
  }
  CpuSessionData* d = self->data;
  d->release_buffers();

  if (!get_buf_seq(log_seq, 11, d->log_b, false)) return nullptr;
  if (PyObject_GetBuffer(is_sdc_obj, &d->is_sdc_b, PyBUF_C_CONTIGUOUS) != 0) {
    for (int i = 0; i < 11; ++i) PyBuffer_Release(&d->log_b[i]);
    return nullptr;
  }
  d->has_log = true;

  if (rg_seq != Py_None && P > 0) {
    if (!get_buf_seq(rg_seq, 9, d->rg_b, false)) {
      d->release_buffers();
      return nullptr;
    }
    d->has_rg = true;
  }
  if (sp_seq != Py_None && M_paths > 0 && L_pts > 0) {
    if (!get_buf_seq(sp_seq, 6, d->sp_b, false)) {
      d->release_buffers();
      return nullptr;
    }
    d->has_sp = true;
  }

  d->B = B; d->N = N; d->T = T; d->P = P; d->M_paths = M_paths; d->L_pts = L_pts;
  d->init_steps = init_steps;
  d->t_cur = init_steps - 1;
  d->dyn_kind = dyn_kind;
  d->norm_act = norm_act;
  d->allow_inj = allow_inj;
  d->math_exact = math_exact;
  d->dt_d = dt_d;
  d->max_acc_d = max_acc_d;
  d->max_steer_d = max_steer_d;
  d->dt = static_cast<float>(dt_d);
  d->dt2 = static_cast<float>(dt_d * dt_d);
  d->max_acc = static_cast<float>(max_acc_d);
  d->max_steer = static_cast<float>(max_steer_d);
  d->multi_sdc = false;

  d->sdc_idx.assign(static_cast<size_t>(B), -1);
  d->active_others.resize(static_cast<size_t>(B));
  d->sdc_buf.resize(static_cast<size_t>(B) * 6 * T);
  d->sdc_cur_f64.assign(static_cast<size_t>(B) * 5, 0.0);
  d->sdc_val.resize(static_cast<size_t>(B) * T);

  Py_BEGIN_ALLOW_THREADS
  const float* lx = static_cast<const float*>(d->log_b[0].buf);
  const float* ly = static_cast<const float*>(d->log_b[1].buf);
  const float* lvx = static_cast<const float*>(d->log_b[3].buf);
  const float* lvy = static_cast<const float*>(d->log_b[4].buf);
  const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
  const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);
  const uint8_t* is_sdc = static_cast<const uint8_t*>(d->is_sdc_b.buf);
  std::atomic<int> any_multi{0};

  struct RstCtx {
    CpuSessionData* d;
    const float *lx, *ly, *lvx, *lvy, *lyaw;
    const uint8_t *lv, *is_sdc;
    std::atomic<int>* any_multi;
  } rctx{d, lx, ly, lvx, lvy, lyaw, lv, is_sdc, &any_multi};

  const int rst_chunk = (static_cast<int64_t>(B) * N * T < 524288) ? B : 1;
  g_pool.parallel_for(B, rst_chunk, [](void* raw, int b0, int b1) {
    auto* c = static_cast<RstCtx*>(raw);
    auto* d = c->d;
    const int32_t N = d->N, T = d->T, init_s = d->init_steps;
    for (int b = b0; b < b1; ++b) {
      const int64_t b_obj = static_cast<int64_t>(b) * N;
      int32_t si = -1, cnt_sdc = 0;
      auto& others = d->active_others[static_cast<size_t>(b)];
      others.clear();
      for (int32_t j = 0; j < N; ++j) {
        if (c->is_sdc[b_obj + j]) {
          if (si < 0) si = j;
          cnt_sdc++;
        } else {
          const uint8_t* jv = c->lv + (b_obj + j) * T;
          bool any_v = false;
          for (int32_t t = 0; t < T; ++t) {
            if (jv[t]) { any_v = true; break; }
          }
          if (any_v) others.push_back(j);
        }
      }
      if (cnt_sdc > 1) c->any_multi->store(1, std::memory_order_relaxed);
      d->sdc_idx[static_cast<size_t>(b)] = si;

      float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
      uint8_t* sv = d->sdc_val.data() + static_cast<int64_t>(b) * T;
      if (si >= 0) {
        const int64_t soff = (b_obj + si) * T;
        for (int32_t t = 0; t < T; ++t) {
          if (t < init_s) {
            sb[0 * T + t] = c->lx[soff + t];
            sb[1 * T + t] = c->ly[soff + t];
            sb[2 * T + t] = c->lvx[soff + t];
            sb[3 * T + t] = c->lvy[soff + t];
            sb[4 * T + t] = c->lyaw[soff + t];
            sv[t] = c->lv[soff + t] ? 1 : 0;
          } else {
            sb[0 * T + t] = -1.0f; sb[1 * T + t] = -1.0f;
            sb[2 * T + t] = -1.0f; sb[3 * T + t] = -1.0f;
            sb[4 * T + t] = -1.0f; sv[t] = 0;
          }
        }
        const int32_t t0c = clamp_i32(init_s - 1, 0, T - 1);
        double* s64 = d->sdc_cur_f64.data() + static_cast<size_t>(b) * 5;
        s64[0] = static_cast<double>(sb[0 * T + t0c]);
        s64[1] = static_cast<double>(sb[1 * T + t0c]);
        s64[2] = static_cast<double>(sb[2 * T + t0c]);
        s64[3] = static_cast<double>(sb[3 * T + t0c]);
        s64[4] = static_cast<double>(sb[4 * T + t0c]);
      } else {
        for (int32_t t = 0; t < 5 * T; ++t) sb[t] = -1.0f;
        std::memset(sv, 0, static_cast<size_t>(T));
      }
    }
  }, &rctx);

  d->multi_sdc = (any_multi.load(std::memory_order_relaxed) != 0);
  Py_END_ALLOW_THREADS

  if (d->multi_sdc) {
    d->release_buffers();
    Py_RETURN_FALSE;
  }
  Py_RETURN_TRUE;
}

static PyObject* CpuSession_step(CpuSessionObject* self, PyObject* args) {
  Py_buffer act_b;
  if (!PyArg_ParseTuple(args, "y*", &act_b)) return nullptr;
  CpuSessionData* d = self->data;
  if (!d->has_log) {
    PyBuffer_Release(&act_b);
    PyErr_SetString(PyExc_RuntimeError, "CpuSession not reset");
    return nullptr;
  }
  const float* act = static_cast<const float*>(act_b.buf);
  const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);
  const int32_t B = d->B, N = d->N, T = d->T;
  const int32_t t_c = clamp_i32(d->t_cur, 0, T - 1);
  const int32_t t_n = clamp_i32(d->t_cur + 1, 0, T - 1);

  Py_BEGIN_ALLOW_THREADS
  for (int32_t b = 0; b < B; ++b) {
    const int32_t si = d->sdc_idx[static_cast<size_t>(b)];
    if (si < 0) continue;
    float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
    uint8_t* sv = d->sdc_val.data() + static_cast<int64_t>(b) * T;
    const uint8_t cur_v = sv[t_c];
    const uint8_t def_v = lv[(static_cast<int64_t>(b) * N + si) * T + t_n] ? 1 : 0;
    float nx, ny, nvx, nvy, nyaw;
    if (d->dyn_kind == 0) {
      if (d->math_exact) {
        double* s64 = d->sdc_cur_f64.data() + static_cast<size_t>(b) * 5;
        double nxd, nyd, nvxd, nvyd, nyawd;
        bicycle_forward_math_f64(
            s64[0], s64[1], s64[2], s64[3], s64[4],
            static_cast<double>(act[static_cast<int64_t>(b) * 2 + 0]),
            static_cast<double>(act[static_cast<int64_t>(b) * 2 + 1]),
            d->dt_d, d->max_acc_d, d->max_steer_d, d->norm_act,
            nxd, nyd, nvxd, nvyd, nyawd);
        s64[0] = nxd; s64[1] = nyd; s64[2] = nvxd; s64[3] = nvyd; s64[4] = nyawd;
        nx = static_cast<float>(nxd);
        ny = static_cast<float>(nyd);
        nvx = static_cast<float>(nvxd);
        nvy = static_cast<float>(nvyd);
        nyaw = static_cast<float>(nyawd);
      } else {
        bicycle_forward(
            sb[0 * T + t_c], sb[1 * T + t_c], sb[2 * T + t_c], sb[3 * T + t_c], sb[4 * T + t_c],
            act[static_cast<int64_t>(b) * 2 + 0], act[static_cast<int64_t>(b) * 2 + 1],
            d->dt, d->dt2, d->max_acc, d->max_steer, d->norm_act, 0,
            nx, ny, nvx, nvy, nyaw);
      }
    } else {
      const int64_t aoff = static_cast<int64_t>(b) * 5;
      nx = act[aoff + 0]; ny = act[aoff + 1]; nyaw = act[aoff + 2];
      nvx = act[aoff + 3]; nvy = act[aoff + 4];
      double* s64 = d->sdc_cur_f64.data() + static_cast<size_t>(b) * 5;
      s64[0] = nx; s64[1] = ny; s64[2] = nvx; s64[3] = nvy; s64[4] = nyaw;
    }
    const uint8_t next_v = cur_v ? 1 : (d->allow_inj ? def_v : 0);
    sb[0 * T + t_n] = nx; sb[1 * T + t_n] = ny;
    sb[2 * T + t_n] = nvx; sb[3 * T + t_n] = nvy;
    sb[4 * T + t_n] = nyaw; sv[t_n] = next_v;
  }
  d->t_cur++;
  Py_END_ALLOW_THREADS

  PyBuffer_Release(&act_b);
  Py_RETURN_NONE;
}

static PyObject* CpuSession_history_window(CpuSessionObject* self, PyObject* args) {
  int H = 11;
  Py_buffer out_vals_b, out_valid_b;
  if (!PyArg_ParseTuple(args, "iy*y*", &H, &out_vals_b, &out_valid_b)) return nullptr;
  CpuSessionData* d = self->data;
  if (!d->has_log) {
    PyBuffer_Release(&out_vals_b); PyBuffer_Release(&out_valid_b);
    PyErr_SetString(PyExc_RuntimeError, "CpuSession not reset");
    return nullptr;
  }
  struct WinCtx {
    CpuSessionData* d;
    int32_t H, w_start;
    float* out_vals;
    uint8_t* out_valid;
  } ctx{d, H, d->t_cur - H + 1,
        static_cast<float*>(out_vals_b.buf),
        static_cast<uint8_t*>(out_valid_b.buf)};

  Py_BEGIN_ALLOW_THREADS
  const int32_t B = d->B, T = d->T;
  const int32_t ws = ctx.w_start;
  const bool fast_contig = (ws >= 0 && ws + H <= T && (ws + H - 1) <= d->t_cur);
  if (fast_contig) {
    // For B >= 16, partition by whole scenarios (1 atomic fetch/thread, zero
    // cross-channel false sharing, sequential L1-hot writes per scenario); for
    // smaller B, split across (B * 7) channel tasks to keep cores saturated.
    if (B >= 16) {
      const int n_th = std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed));
      const int b_chunk = std::max(1, (B + n_th - 1) / n_th);
      g_pool.parallel_for(B, b_chunk, [](void* raw, int b0, int b1) {
        auto* c = static_cast<WinCtx*>(raw);
        auto* d = c->d;
        const int32_t N = d->N, T = d->T, H = c->H, t_cur = d->t_cur;
        const int32_t t0_dim = clamp_i32(d->init_steps - 1, 0, T - 1);
        const int32_t ws = c->w_start;
        const int64_t nh = static_cast<int64_t>(N) * H;
        const size_t h_fbytes = static_cast<size_t>(H) * sizeof(float);
        const size_t h_bbytes = static_cast<size_t>(H);
        const float* log_chs[5] = {
            static_cast<const float*>(d->log_b[0].buf),
            static_cast<const float*>(d->log_b[1].buf),
            static_cast<const float*>(d->log_b[5].buf),
            static_cast<const float*>(d->log_b[3].buf),
            static_cast<const float*>(d->log_b[4].buf),
        };
        const int sdc_ch_map[5] = {0, 1, 4, 2, 3};
        const float* ll = static_cast<const float*>(d->log_b[8].buf);
        const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);

        for (int b = b0; b < b1; ++b) {
          const int32_t si = d->sdc_idx[static_cast<size_t>(b)];
          const int64_t b_nt = static_cast<int64_t>(b) * N * T;
          const int64_t b_val = static_cast<int64_t>(b) * 6 * nh;
          const float* sb = (si >= 0) ? (d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T) : nullptr;
          for (int ch = 0; ch < 5; ++ch) {
            const float* src_b = log_chs[ch] + b_nt + ws;
            float* dst_b = c->out_vals + b_val + static_cast<int64_t>(ch) * nh;
#if WM_CPU_HAVE_X86_SIMD
            if (H == 11 && g_has_avx2) {
              avx2_copy_rows_h11_f32(dst_b, src_b, N, T);
            } else
#endif
            {
              for (int32_t n = 0; n < N; ++n) {
                std::memcpy(dst_b + static_cast<int64_t>(n) * H, src_b + static_cast<int64_t>(n) * T, h_fbytes);
              }
            }
            if (si >= 0) {
              std::memcpy(dst_b + static_cast<int64_t>(si) * H, sb + sdc_ch_map[ch] * T + ws, h_fbytes);
            }
          }
          {
            const float* ll_b = ll + b_nt;
            float* dst_l = c->out_vals + b_val + 5 * nh;
            if (ws >= t0_dim) {
#if WM_CPU_HAVE_X86_SIMD
              if (H == 11 && g_has_avx2) {
                avx2_fill_rows_h11_f32(dst_l, ll_b, N, T, t0_dim);
              } else
#endif
              {
                for (int32_t n = 0; n < N; ++n) {
                  const float v = ll_b[static_cast<int64_t>(n) * T + t0_dim];
                  float* drow = dst_l + static_cast<int64_t>(n) * H;
                  for (int32_t h = 0; h < H; ++h) drow[h] = v;
                }
              }
            } else {
              const int32_t n_pre = std::min(H, t0_dim - ws + 1);
              const size_t pre_bytes = static_cast<size_t>(n_pre) * sizeof(float);
              for (int32_t n = 0; n < N; ++n) {
                const float* srow = ll_b + static_cast<int64_t>(n) * T;
                float* drow = dst_l + static_cast<int64_t>(n) * H;
                std::memcpy(drow, srow + ws, pre_bytes);
                if (n_pre < H) {
                  const float v = srow[t0_dim];
                  for (int32_t h = n_pre; h < H; ++h) drow[h] = v;
                }
              }
            }
          }
          {
            const uint8_t* lv_b = lv + b_nt;
            uint8_t* dm_b = c->out_valid + static_cast<int64_t>(b) * nh;
            if (d->allow_inj) {
              if (H == 11) {
                for (int32_t n = 0; n < N; ++n) {
                  const uint8_t* s = lv_b + static_cast<int64_t>(n) * T + ws;
                  uint8_t* dr = dm_b + static_cast<int64_t>(n) * 11;
                  uint64_t v8; uint32_t v4;
                  std::memcpy(&v8, s, 8);
                  std::memcpy(&v4, s + 7, 4);
                  std::memcpy(dr, &v8, 8);
                  std::memcpy(dr + 7, &v4, 4);
                }
              } else {
                for (int32_t n = 0; n < N; ++n) {
                  std::memcpy(dm_b + static_cast<int64_t>(n) * H, lv_b + static_cast<int64_t>(n) * T + ws, h_bbytes);
                }
              }
            } else {
              for (int32_t n = 0; n < N; ++n) {
                const uint8_t* srow = lv_b + static_cast<int64_t>(n) * T;
                uint8_t* drow = dm_b + static_cast<int64_t>(n) * H;
                int32_t first_inv = T + 1;
                for (int32_t t = t0_dim; t <= t_cur && t < T; ++t) {
                  if (!srow[t]) { first_inv = t; break; }
                }
                for (int32_t h = 0; h < H; ++h) {
                  drow[h] = (ws + h >= first_inv) ? 0 : (srow[ws + h] ? 1 : 0);
                }
              }
            }
            if (si >= 0) {
              const uint8_t* sv = d->sdc_val.data() + static_cast<int64_t>(b) * T;
              std::memcpy(dm_b + static_cast<int64_t>(si) * H, sv + ws, h_bbytes);
            }
          }
        }
      }, &ctx);
    } else {
      const int total_bch = B * 7;
      const int ch_chunk = std::max(1, total_bch / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 2));
      g_pool.parallel_for(total_bch, ch_chunk, [](void* raw, int k0, int k1) {
      auto* c = static_cast<WinCtx*>(raw);
      auto* d = c->d;
      const int32_t N = d->N, T = d->T, H = c->H, t_cur = d->t_cur;
      const int32_t t0_dim = clamp_i32(d->init_steps - 1, 0, T - 1);
      const int32_t ws = c->w_start;
      const int64_t nh = static_cast<int64_t>(N) * H;
      const size_t h_fbytes = static_cast<size_t>(H) * sizeof(float);
      const size_t h_bbytes = static_cast<size_t>(H);
      const float* log_chs[5] = {
          static_cast<const float*>(d->log_b[0].buf),
          static_cast<const float*>(d->log_b[1].buf),
          static_cast<const float*>(d->log_b[5].buf),
          static_cast<const float*>(d->log_b[3].buf),
          static_cast<const float*>(d->log_b[4].buf),
      };
      const int sdc_ch_map[5] = {0, 1, 4, 2, 3};
      const float* ll = static_cast<const float*>(d->log_b[8].buf);
      const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);

      for (int k = k0; k < k1; ++k) {
        const int32_t b = k / 7;
        const int32_t ch = k - b * 7;
        const int32_t si = d->sdc_idx[static_cast<size_t>(b)];
        const int64_t b_nt = static_cast<int64_t>(b) * N * T;
        const int64_t b_val = static_cast<int64_t>(b) * 6 * nh;
        if (ch < 5) {
          const float* src_b = log_chs[ch] + b_nt + ws;
          float* dst_b = c->out_vals + b_val + static_cast<int64_t>(ch) * nh;
#if WM_CPU_HAVE_X86_SIMD
          if (H == 11 && g_has_avx2) {
            avx2_copy_rows_h11_f32(dst_b, src_b, N, T);
          } else
#endif
          {
            for (int32_t n = 0; n < N; ++n) {
              std::memcpy(dst_b + static_cast<int64_t>(n) * H, src_b + static_cast<int64_t>(n) * T, h_fbytes);
            }
          }
          if (si >= 0) {
            const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
            std::memcpy(dst_b + static_cast<int64_t>(si) * H, sb + sdc_ch_map[ch] * T + ws, h_fbytes);
          }
        } else if (ch == 5) {
          const float* ll_b = ll + b_nt;
          float* dst_l = c->out_vals + b_val + 5 * nh;
          if (ws >= t0_dim) {
#if WM_CPU_HAVE_X86_SIMD
            if (H == 11 && g_has_avx2) {
              avx2_fill_rows_h11_f32(dst_l, ll_b, N, T, t0_dim);
            } else
#endif
            {
              for (int32_t n = 0; n < N; ++n) {
                const float v = ll_b[static_cast<int64_t>(n) * T + t0_dim];
                float* drow = dst_l + static_cast<int64_t>(n) * H;
                for (int32_t h = 0; h < H; ++h) drow[h] = v;
              }
            }
          } else {
            const int32_t n_pre = std::min(H, t0_dim - ws + 1);
            const size_t pre_bytes = static_cast<size_t>(n_pre) * sizeof(float);
            for (int32_t n = 0; n < N; ++n) {
              const float* srow = ll_b + static_cast<int64_t>(n) * T;
              float* drow = dst_l + static_cast<int64_t>(n) * H;
              std::memcpy(drow, srow + ws, pre_bytes);
              if (n_pre < H) {
                const float v = srow[t0_dim];
                for (int32_t h = n_pre; h < H; ++h) drow[h] = v;
              }
            }
          }
        } else {
          const uint8_t* lv_b = lv + b_nt;
          uint8_t* dm_b = c->out_valid + static_cast<int64_t>(b) * nh;
          if (d->allow_inj) {
            if (H == 11) {
              for (int32_t n = 0; n < N; ++n) {
                const uint8_t* s = lv_b + static_cast<int64_t>(n) * T + ws;
                uint8_t* dr = dm_b + static_cast<int64_t>(n) * 11;
                uint64_t v8; uint32_t v4;
                std::memcpy(&v8, s, 8);
                std::memcpy(&v4, s + 7, 4);
                std::memcpy(dr, &v8, 8);
                std::memcpy(dr + 7, &v4, 4);
              }
            } else {
              for (int32_t n = 0; n < N; ++n) {
                std::memcpy(dm_b + static_cast<int64_t>(n) * H, lv_b + static_cast<int64_t>(n) * T + ws, h_bbytes);
              }
            }
          } else {
            for (int32_t n = 0; n < N; ++n) {
              const uint8_t* srow = lv_b + static_cast<int64_t>(n) * T;
              uint8_t* drow = dm_b + static_cast<int64_t>(n) * H;
              int32_t first_inv = T + 1;
              for (int32_t t = t0_dim; t <= t_cur && t < T; ++t) {
                if (!srow[t]) { first_inv = t; break; }
              }
              for (int32_t h = 0; h < H; ++h) {
                drow[h] = (ws + h >= first_inv) ? 0 : (srow[ws + h] ? 1 : 0);
              }
            }
          }
          if (si >= 0) {
            const uint8_t* sv = d->sdc_val.data() + static_cast<int64_t>(b) * T;
            std::memcpy(dm_b + static_cast<int64_t>(si) * H, sv + ws, h_bbytes);
          }
        }
      }
    }, &ctx);
    }
  } else {
    g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
      auto* c = static_cast<WinCtx*>(raw);
      auto* d = c->d;
      const int32_t N = d->N, T = d->T, H = c->H, t_cur = d->t_cur;
      const int32_t t0_dim = clamp_i32(d->init_steps - 1, 0, T - 1);
      const int32_t ws = c->w_start;
      const int64_t nh = static_cast<int64_t>(N) * H;
      const float* lx = static_cast<const float*>(d->log_b[0].buf);
      const float* ly = static_cast<const float*>(d->log_b[1].buf);
      const float* lvx = static_cast<const float*>(d->log_b[3].buf);
      const float* lvy = static_cast<const float*>(d->log_b[4].buf);
      const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
      const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);
      const float* ll = static_cast<const float*>(d->log_b[8].buf);

      int32_t t_src[64];
      const bool small_h = (H <= 64);
      if (small_h) {
        for (int32_t h = 0; h < H; ++h) t_src[h] = clamp_i32(ws + h, 0, T - 1);
      }
      for (int b = b0; b < b1; ++b) {
        const int32_t si = d->sdc_idx[static_cast<size_t>(b)];
        const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
        const uint8_t* sv = d->sdc_val.data() + static_cast<int64_t>(b) * T;
        for (int32_t n = 0; n < N; ++n) {
          const bool is_ctrl = (n == si);
          const int64_t bn = static_cast<int64_t>(b) * N + n;
          const int64_t src_row = bn * T;
          const int64_t dst_v0 = static_cast<int64_t>(b) * 6 * nh + static_cast<int64_t>(n) * H;
          const int64_t dst_m0 = bn * H;
          int32_t first_inv_after_t0 = T + 1;
          if (!is_ctrl && !d->allow_inj) {
            for (int32_t t = t0_dim; t <= t_cur && t < T; ++t) {
              if (!lv[src_row + t]) { first_inv_after_t0 = t; break; }
            }
          }
          for (int32_t h = 0; h < H; ++h) {
            const int32_t ts = small_h ? t_src[h] : clamp_i32(ws + h, 0, T - 1);
            if (ts > t_cur) {
              c->out_vals[dst_v0 + 0 * nh + h] = -1.0f;
              c->out_vals[dst_v0 + 1 * nh + h] = -1.0f;
              c->out_vals[dst_v0 + 2 * nh + h] = -1.0f;
              c->out_vals[dst_v0 + 3 * nh + h] = -1.0f;
              c->out_vals[dst_v0 + 4 * nh + h] = -1.0f;
              c->out_vals[dst_v0 + 5 * nh + h] = -1.0f;
              c->out_valid[dst_m0 + h] = 0;
            } else {
              const int32_t tdim = (ts <= t0_dim) ? ts : t0_dim;
              if (is_ctrl) {
                c->out_vals[dst_v0 + 0 * nh + h] = sb[0 * T + ts];
                c->out_vals[dst_v0 + 1 * nh + h] = sb[1 * T + ts];
                c->out_vals[dst_v0 + 2 * nh + h] = sb[4 * T + ts];
                c->out_vals[dst_v0 + 3 * nh + h] = sb[2 * T + ts];
                c->out_vals[dst_v0 + 4 * nh + h] = sb[3 * T + ts];
                c->out_vals[dst_v0 + 5 * nh + h] = ll[src_row + tdim];
                c->out_valid[dst_m0 + h] = sv[ts];
              } else {
                c->out_vals[dst_v0 + 0 * nh + h] = lx[src_row + ts];
                c->out_vals[dst_v0 + 1 * nh + h] = ly[src_row + ts];
                c->out_vals[dst_v0 + 2 * nh + h] = lyaw[src_row + ts];
                c->out_vals[dst_v0 + 3 * nh + h] = lvx[src_row + ts];
                c->out_vals[dst_v0 + 4 * nh + h] = lvy[src_row + ts];
                c->out_vals[dst_v0 + 5 * nh + h] = ll[src_row + tdim];
                c->out_valid[dst_m0 + h] = (ts >= first_inv_after_t0) ? 0 : (lv[src_row + ts] ? 1 : 0);
              }
            }
          }
        }
      }
    }, &ctx);
  }
  Py_END_ALLOW_THREADS

  PyBuffer_Release(&out_vals_b);
  PyBuffer_Release(&out_valid_b);
  Py_RETURN_NONE;
}

static PyObject* CpuSession_roadgraph_topk(CpuSessionObject* self, PyObject* args) {
  int K = 2000;
  PyObject* ref_xy_obj = nullptr;
  PyObject* out_seq = nullptr;
  if (!PyArg_ParseTuple(args, "iOO", &K, &ref_xy_obj, &out_seq)) return nullptr;
  CpuSessionData* d = self->data;
  if (!d->has_log || !d->has_rg || d->P <= 0 || K <= 0) {
    PyErr_SetString(PyExc_RuntimeError, "CpuSession roadgraph unavailable");
    return nullptr;
  }
  Py_buffer ref_b;
  bool has_ref = false;
  if (ref_xy_obj != Py_None) {
    if (PyObject_GetBuffer(ref_xy_obj, &ref_b, PyBUF_C_CONTIGUOUS) != 0) return nullptr;
    has_ref = true;
  }
  Py_buffer out_b[9];
  if (!get_buf_seq(out_seq, 9, out_b, true)) {
    if (has_ref) PyBuffer_Release(&ref_b);
    return nullptr;
  }

  Py_BEGIN_ALLOW_THREADS
  d->ensure_rg_grid(true);
  struct TopkCtx {
    CpuSessionData* d;
    int32_t K;
    const float* ref_xy;
    Py_buffer* out_b;
  } ctx{d, K, has_ref ? static_cast<const float*>(ref_b.buf) : nullptr, out_b};

  g_pool.parallel_for(d->B, 1, [](void* raw, int b0, int b1) {
    auto* c = static_cast<TopkCtx*>(raw);
    auto* d = c->d;
    const int32_t P = d->P, K = c->K, T = d->T;
    const int32_t eff_k = std::min(K, P);
    const int32_t t_c = clamp_i32(d->t_cur, 0, T - 1);
    const float* rx = static_cast<const float*>(d->rg_b[0].buf);
    const float* ry = static_cast<const float*>(d->rg_b[1].buf);
    const float* rz = static_cast<const float*>(d->rg_b[2].buf);
    const float* rdx = static_cast<const float*>(d->rg_b[3].buf);
    const float* rdy = static_cast<const float*>(d->rg_b[4].buf);
    const float* rdz = static_cast<const float*>(d->rg_b[5].buf);
    const int32_t* rids = static_cast<const int32_t*>(d->rg_b[6].buf);
    const int32_t* rtypes = static_cast<const int32_t*>(d->rg_b[7].buf);
    const uint8_t* rv = static_cast<const uint8_t*>(d->rg_b[8].buf);

    float* ox = static_cast<float*>(c->out_b[0].buf);
    float* oy = static_cast<float*>(c->out_b[1].buf);
    float* oz = static_cast<float*>(c->out_b[2].buf);
    float* odx = static_cast<float*>(c->out_b[3].buf);
    float* ody = static_cast<float*>(c->out_b[4].buf);
    float* odz = static_cast<float*>(c->out_b[5].buf);
    int32_t* oids = static_cast<int32_t*>(c->out_b[6].buf);
    int32_t* otypes = static_cast<int32_t*>(c->out_b[7].buf);
    uint8_t* ov = static_cast<uint8_t*>(c->out_b[8].buf);

    for (int b = b0; b < b1; ++b) {
      float qx = 0.0f, qy = 0.0f;
      if (c->ref_xy != nullptr) {
        qx = c->ref_xy[static_cast<int64_t>(b) * 2 + 0];
        qy = c->ref_xy[static_cast<int64_t>(b) * 2 + 1];
      } else if (d->sdc_idx[static_cast<size_t>(b)] >= 0) {
        const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
        qx = sb[0 * T + t_c];
        qy = sb[1 * T + t_c];
      }
      const int64_t bp = static_cast<int64_t>(b) * P;
      const int64_t ob = static_cast<int64_t>(b) * eff_k;
      const auto& g = d->grids[static_cast<size_t>(b)];
      g.query_topk_gather(
          qx, qy, eff_k, P,
          rx + bp, ry + bp, rz + bp,
          rdx + bp, rdy + bp, rdz + bp,
          rids + bp, rtypes + bp, rv + bp,
          ox + ob, oy + ob, oz + ob,
          odx + ob, ody + ob, odz + ob,
          oids + ob, otypes + ob, ov + ob);
    }
  }, &ctx);
  Py_END_ALLOW_THREADS

  if (has_ref) PyBuffer_Release(&ref_b);
  for (int i = 0; i < 9; ++i) PyBuffer_Release(&out_b[i]);
  Py_RETURN_NONE;
}

static PyObject* CpuSession_evaluate_metrics(CpuSessionObject* self, PyObject* args) {
  int start_step = 11, S = 80, init_steps = 11, metric_mask = 0x7F;
  float kim_dt = 0.1f, kim_max_acc = 10.4f, kim_max_steer = 0.3f;
  PyObject* out_seq = nullptr;
  if (!PyArg_ParseTuple(
          args, "iiiifffO",
          &start_step, &S, &init_steps, &metric_mask,
          &kim_dt, &kim_max_acc, &kim_max_steer, &out_seq)) {
    return nullptr;
  }
  CpuSessionData* d = self->data;
  if (!d->has_log) {
    PyErr_SetString(PyExc_RuntimeError, "CpuSession not reset");
    return nullptr;
  }
  PyObject* seq = PySequence_Fast(out_seq, "expected 14 output buffers");
  if (!seq || PySequence_Fast_GET_SIZE(seq) != 14) {
    Py_XDECREF(seq);
    PyErr_SetString(PyExc_ValueError, "Expected 14 output buffers");
    return nullptr;
  }
  Py_buffer out_b[14];
  bool has_out[14] = {false};
  void* ptrs[14] = {nullptr};
  for (int i = 0; i < 14; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
    if (item == Py_None) continue;
    if (PyObject_GetBuffer(item, &out_b[i], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
      for (int j = 0; j < i; ++j) if (has_out[j]) PyBuffer_Release(&out_b[j]);
      Py_DECREF(seq);
      return nullptr;
    }
    has_out[i] = true;
    ptrs[i] = out_b[i].buf;
  }
  Py_DECREF(seq);

  Py_BEGIN_ALLOW_THREADS
  if (metric_mask & 0x01) d->ensure_rg_grid(false);
  if (metric_mask & 0x70) d->ensure_sp_cache();

  const int32_t B = d->B;
  MetricOutputs sb_out{
      static_cast<float*>(ptrs[0]), static_cast<uint8_t*>(ptrs[1]),
      static_cast<float*>(ptrs[2]), static_cast<uint8_t*>(ptrs[3]),
      static_cast<float*>(ptrs[4]), static_cast<uint8_t*>(ptrs[5]),
      static_cast<float*>(ptrs[6]), static_cast<uint8_t*>(ptrs[7]),
      static_cast<float*>(ptrs[8]), static_cast<uint8_t*>(ptrs[9]),
      static_cast<float*>(ptrs[10]), static_cast<uint8_t*>(ptrs[11]),
      static_cast<float*>(ptrs[12]), static_cast<uint8_t*>(ptrs[13]),
  };

  struct EvCtx {
    CpuSessionData* d;
    int32_t start_step, S, init_steps, metric_mask;
    float kim_dt, kim_dt2, kim_max_acc, kim_max_steer;
    MetricOutputs sb_out;
  } ev{d, start_step, S, init_steps, metric_mask,
       kim_dt, static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt)),
       kim_max_acc, kim_max_steer, sb_out};

  const int total_bs = B * S;
  const int chunk = std::max(1, std::min(16, total_bs / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 4)));
  g_pool.parallel_for(total_bs, chunk, [](void* raw, int k0, int k1) {
    auto* c = static_cast<EvCtx*>(raw);
    auto* d = c->d;
    const int32_t B = d->B, S = c->S;
    const float* lx = static_cast<const float*>(d->log_b[0].buf);
    const float* ly = static_cast<const float*>(d->log_b[1].buf);
    const float* lz = static_cast<const float*>(d->log_b[2].buf);
    const float* lvx = static_cast<const float*>(d->log_b[3].buf);
    const float* lvy = static_cast<const float*>(d->log_b[4].buf);
    const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
    const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);
    const float* ll = static_cast<const float*>(d->log_b[8].buf);
    const float* lw = static_cast<const float*>(d->log_b[9].buf);
    const uint8_t* is_sdc = static_cast<const uint8_t*>(d->is_sdc_b.buf);
    const float* rg_x = d->has_rg ? static_cast<const float*>(d->rg_b[0].buf) : nullptr;
    const float* rg_y = d->has_rg ? static_cast<const float*>(d->rg_b[1].buf) : nullptr;
    const float* rg_z = d->has_rg ? static_cast<const float*>(d->rg_b[2].buf) : nullptr;
    const float* rg_dx = d->has_rg ? static_cast<const float*>(d->rg_b[3].buf) : nullptr;
    const float* rg_dy = d->has_rg ? static_cast<const float*>(d->rg_b[4].buf) : nullptr;
    const int32_t* rg_ids = d->has_rg ? static_cast<const int32_t*>(d->rg_b[6].buf) : nullptr;
    const int32_t* rg_types = d->has_rg ? static_cast<const int32_t*>(d->rg_b[7].buf) : nullptr;
    const uint8_t* rg_valid = d->has_rg ? static_cast<const uint8_t*>(d->rg_b[8].buf) : nullptr;
    const float* sp_x = d->has_sp ? static_cast<const float*>(d->sp_b[0].buf) : nullptr;
    const float* sp_y = d->has_sp ? static_cast<const float*>(d->sp_b[1].buf) : nullptr;
    const float* sp_arc = d->has_sp ? static_cast<const float*>(d->sp_b[2].buf) : nullptr;
    const uint8_t* sp_valid = d->has_sp ? static_cast<const uint8_t*>(d->sp_b[3].buf) : nullptr;
    const uint8_t* sp_onr = d->has_sp ? static_cast<const uint8_t*>(d->sp_b[4].buf) : nullptr;
    const int32_t* sp_ids = d->has_sp ? static_cast<const int32_t*>(d->sp_b[5].buf) : nullptr;

    for (int k = k0; k < k1; ++k) {
      const int32_t b = k / S;
      const int32_t s = k - b * S;
      const int64_t sb_idx = static_cast<int64_t>(s) * B + b;
      const auto& others = d->active_others[static_cast<size_t>(b)];
      eval_one_step_metrics(
          b, s, S, c->start_step, c->init_steps,
          d->N, d->T, d->P, d->M_paths, d->L_pts,
          d->sdc_idx[static_cast<size_t>(b)], others.data(), static_cast<int32_t>(others.size()),
          true, d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * d->T,
          d->sdc_val.data() + static_cast<int64_t>(b) * d->T,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv, is_sdc,
          rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
          sp_x, sp_y, sp_arc, sp_valid, sp_onr, sp_ids,
          d->rg_grid_built ? &d->grids[static_cast<size_t>(b)] : nullptr,
          d->sp_cache_built ? &d->pcaches[static_cast<size_t>(b)] : nullptr,
          c->kim_dt, c->kim_dt2, c->kim_max_acc, c->kim_max_steer,
          c->metric_mask, d->has_sp ? 1 : 0, d->math_exact, d->allow_inj, c->sb_out,
          sb_idx);
    }
  }, &ev);
  Py_END_ALLOW_THREADS

  for (int i = 0; i < 14; ++i) if (has_out[i]) PyBuffer_Release(&out_b[i]);
  Py_RETURN_NONE;
}

static PyObject* CpuSession_materialize_sim(CpuSessionObject* self, PyObject* args) {
  PyObject* out_seq = nullptr;
  if (!PyArg_ParseTuple(args, "O", &out_seq)) return nullptr;
  CpuSessionData* d = self->data;
  if (!d->has_log) {
    PyErr_SetString(PyExc_RuntimeError, "CpuSession not reset");
    return nullptr;
  }
  Py_buffer out_b[11];
  if (!get_buf_seq(out_seq, 11, out_b, true)) return nullptr;

  Py_BEGIN_ALLOW_THREADS
  struct MatCtx {
    CpuSessionData* d;
    Py_buffer* out_b;
  } ctx{d, out_b};
  const int32_t B = d->B, N = d->N;
  const int total_bn = B * N;
  const int chunk = std::max(8, total_bn / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 4));
  g_pool.parallel_for(total_bn, chunk, [](void* raw, int bn0, int bn1) {
    auto* c = static_cast<MatCtx*>(raw);
    auto* d = c->d;
    const int32_t N = d->N, T = d->T, t_cur = d->t_cur;
    const int32_t t0_dim = clamp_i32(d->init_steps - 1, 0, T - 1);
    const float* lx = static_cast<const float*>(d->log_b[0].buf);
    const float* ly = static_cast<const float*>(d->log_b[1].buf);
    const float* lz = static_cast<const float*>(d->log_b[2].buf);
    const float* lvx = static_cast<const float*>(d->log_b[3].buf);
    const float* lvy = static_cast<const float*>(d->log_b[4].buf);
    const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
    const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[6].buf);
    const int32_t* lts = static_cast<const int32_t*>(d->log_b[7].buf);
    const float* ll = static_cast<const float*>(d->log_b[8].buf);
    const float* lw = static_cast<const float*>(d->log_b[9].buf);
    const float* lh = static_cast<const float*>(d->log_b[10].buf);

    float* ox = static_cast<float*>(c->out_b[0].buf);
    float* oy = static_cast<float*>(c->out_b[1].buf);
    float* oz = static_cast<float*>(c->out_b[2].buf);
    float* ovx = static_cast<float*>(c->out_b[3].buf);
    float* ovy = static_cast<float*>(c->out_b[4].buf);
    float* oyaw = static_cast<float*>(c->out_b[5].buf);
    uint8_t* ov = static_cast<uint8_t*>(c->out_b[6].buf);
    int32_t* ots = static_cast<int32_t*>(c->out_b[7].buf);
    float* ol = static_cast<float*>(c->out_b[8].buf);
    float* ow = static_cast<float*>(c->out_b[9].buf);
    float* oh = static_cast<float*>(c->out_b[10].buf);

    for (int bn = bn0; bn < bn1; ++bn) {
      const int32_t b = bn / N;
      const int32_t n = bn - b * N;
      const bool is_ctrl = (n == d->sdc_idx[static_cast<size_t>(b)]);
      const int64_t row = static_cast<int64_t>(bn) * T;
      const float* sb = is_ctrl ? (d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T) : nullptr;
      const uint8_t* sv = is_ctrl ? (d->sdc_val.data() + static_cast<int64_t>(b) * T) : nullptr;
      int32_t first_inv = T + 1;
      if (!is_ctrl && !d->allow_inj) {
        for (int32_t t = t0_dim; t <= t_cur && t < T; ++t) {
          if (!lv[row + t]) { first_inv = t; break; }
        }
      }
      for (int32_t t = 0; t < T; ++t) {
        if (t > t_cur) {
          ox[row + t] = -1.0f; oy[row + t] = -1.0f; oz[row + t] = -1.0f;
          ovx[row + t] = -1.0f; ovy[row + t] = -1.0f; oyaw[row + t] = -1.0f;
          ov[row + t] = 0; ots[row + t] = -1;
          ol[row + t] = -1.0f; ow[row + t] = -1.0f; oh[row + t] = -1.0f;
        } else {
          const int32_t td = (t <= t0_dim) ? t : t0_dim;
          oz[row + t] = lz[row + td];
          ol[row + t] = ll[row + td];
          ow[row + t] = lw[row + td];
          oh[row + t] = lh[row + td];
          ots[row + t] = lts[row + t];
          if (is_ctrl) {
            ox[row + t] = sb[0 * T + t]; oy[row + t] = sb[1 * T + t];
            ovx[row + t] = sb[2 * T + t]; ovy[row + t] = sb[3 * T + t];
            oyaw[row + t] = sb[4 * T + t]; ov[row + t] = sv[t];
          } else {
            ox[row + t] = lx[row + t]; oy[row + t] = ly[row + t];
            ovx[row + t] = lvx[row + t]; ovy[row + t] = lvy[row + t];
            oyaw[row + t] = lyaw[row + t];
            ov[row + t] = (t >= first_inv) ? 0 : (lv[row + t] ? 1 : 0);
          }
        }
      }
    }
  }, &ctx);
  Py_END_ALLOW_THREADS

  for (int i = 0; i < 11; ++i) PyBuffer_Release(&out_b[i]);
  Py_RETURN_NONE;
}

static PyObject* CpuSession_close(CpuSessionObject* self, PyObject* Py_UNUSED(ignored)) {
  if (self->data) self->data->release_buffers();
  Py_RETURN_NONE;
}

static PyMethodDef CpuSession_methods[] = {
    {"reset", reinterpret_cast<PyCFunction>(CpuSession_reset_v2), METH_VARARGS, "Reset session."},
    {"step", reinterpret_cast<PyCFunction>(CpuSession_step), METH_VARARGS, "Advance 1 step."},
    {"history_window", reinterpret_cast<PyCFunction>(CpuSession_history_window), METH_VARARGS, "Extract history window."},
    {"roadgraph_topk", reinterpret_cast<PyCFunction>(CpuSession_roadgraph_topk), METH_VARARGS, "Exact 2D-grid roadgraph top-k."},
    {"evaluate_metrics", reinterpret_cast<PyCFunction>(CpuSession_evaluate_metrics), METH_VARARGS, "Evaluate rollout metrics."},
    {"materialize_sim", reinterpret_cast<PyCFunction>(CpuSession_materialize_sim), METH_VARARGS, "Materialize full sim_trajectory."},
    {"close", reinterpret_cast<PyCFunction>(CpuSession_close), METH_NOARGS, "Release pinned buffers."},
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject CpuSessionType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "waymax._cpu_eval_c.CpuSession",
    sizeof(CpuSessionObject),
    0,
    reinterpret_cast<destructor>(CpuSession_dealloc),
    0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    Py_TPFLAGS_DEFAULT,
    "Zero-copy multi-threaded C++/AVX2 CPU closed-loop session.",
    nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    CpuSession_methods,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
    reinterpret_cast<initproc>(CpuSession_init),
    nullptr,
    PyType_GenericNew,
};

/* ---------------- XLA CPU FFI Targets (optional, platform="cpu") ---------------- */

#ifdef WAYMAX_HAVE_XLA_FFI

ffi::Error WaymaxEvalExpertAll7CpuImpl(
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route, ffi::Buffer<ffi::S32> sp_ids,
    ffi::ResultBuffer<ffi::F32> out_or_v, ffi::ResultBuffer<ffi::PRED> out_or_m,
    ffi::ResultBuffer<ffi::F32> out_ov_v, ffi::ResultBuffer<ffi::PRED> out_ov_m,
    ffi::ResultBuffer<ffi::F32> out_ld_v, ffi::ResultBuffer<ffi::PRED> out_ld_m,
    ffi::ResultBuffer<ffi::F32> out_km_v, ffi::ResultBuffer<ffi::PRED> out_km_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_pg_v, ffi::ResultBuffer<ffi::PRED> out_pg_m,
    ffi::ResultBuffer<ffi::F32> out_of_v, ffi::ResultBuffer<ffi::PRED> out_of_m,
    ffi::ResultBuffer<ffi::F32> out_ex, ffi::ResultBuffer<ffi::F32> out_ey, ffi::ResultBuffer<ffi::F32> out_ez,
    ffi::ResultBuffer<ffi::F32> out_evx, ffi::ResultBuffer<ffi::F32> out_evy, ffi::ResultBuffer<ffi::F32> out_eyaw,
    ffi::ResultBuffer<ffi::PRED> out_ev,
    int32_t init_steps, int32_t rollout_steps, int32_t allow_injection,
    float dyn_dt, float dyn_max_accel, float dyn_max_steering, int32_t dyn_norm,
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t math_exact) {
  auto ld = log_x.dimensions();
  const int32_t T = static_cast<int32_t>(ld[ld.size() - 1]);
  const int32_t N = static_cast<int32_t>(ld[ld.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(log_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  const int32_t P = static_cast<int32_t>(rg_x.dimensions().back());
  auto spd = sp_x.dimensions();
  const int32_t L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
  const int32_t M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  if (B <= 0 || rollout_steps <= 0) return ffi::Error::Success();

  ExpertEvalCoreArgs args{};
  args.lx = log_x.typed_data(); args.ly = log_y.typed_data(); args.lz = log_z.typed_data();
  args.lvx = log_vx.typed_data(); args.lvy = log_vy.typed_data(); args.lyaw = log_yaw.typed_data();
  args.ll = log_l.typed_data(); args.lw = log_w.typed_data();
  args.lv = reinterpret_cast<const uint8_t*>(log_v.typed_data());
  args.is_sdc = reinterpret_cast<const uint8_t*>(is_sdc.typed_data());
  args.rg_x = rg_x.typed_data(); args.rg_y = rg_y.typed_data(); args.rg_z = rg_z.typed_data();
  args.rg_dx = rg_dx.typed_data(); args.rg_dy = rg_dy.typed_data();
  args.rg_ids = rg_ids.typed_data(); args.rg_types = rg_types.typed_data();
  args.rg_valid = reinterpret_cast<const uint8_t*>(rg_valid.typed_data());
  args.sp_x = sp_x.typed_data(); args.sp_y = sp_y.typed_data(); args.sp_arc = sp_arc.typed_data();
  args.sp_valid = reinterpret_cast<const uint8_t*>(sp_valid.typed_data());
  args.sp_on_route = reinterpret_cast<const uint8_t*>(sp_on_route.typed_data());
  args.sp_ids = sp_ids.typed_data();
  args.out = {
      out_or_v->typed_data(), reinterpret_cast<uint8_t*>(out_or_m->typed_data()),
      out_ov_v->typed_data(), reinterpret_cast<uint8_t*>(out_ov_m->typed_data()),
      out_ld_v->typed_data(), reinterpret_cast<uint8_t*>(out_ld_m->typed_data()),
      out_km_v->typed_data(), reinterpret_cast<uint8_t*>(out_km_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_pg_v->typed_data(), reinterpret_cast<uint8_t*>(out_pg_m->typed_data()),
      out_of_v->typed_data(), reinterpret_cast<uint8_t*>(out_of_m->typed_data()),
  };
  args.end_x = out_ex->typed_data(); args.end_y = out_ey->typed_data(); args.end_z = out_ez->typed_data();
  args.end_vx = out_evx->typed_data(); args.end_vy = out_evy->typed_data();
  args.end_yaw = out_eyaw->typed_data(); args.end_v = reinterpret_cast<uint8_t*>(out_ev->typed_data());
  args.B = B; args.N = N; args.T = T; args.P = P; args.M_paths = M_paths; args.L_pts = L_pts;
  args.init_steps = init_steps; args.S = rollout_steps;
  args.allow_injection = allow_injection; args.dyn_norm = dyn_norm; args.math_exact = math_exact;
  args.dyn_dt = dyn_dt;
  args.dyn_dt2 = static_cast<float>(static_cast<double>(dyn_dt) * static_cast<double>(dyn_dt));
  args.dyn_max_acc = dyn_max_accel; args.dyn_max_steer = dyn_max_steering;
  args.kim_dt = kim_dt;
  args.kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  args.kim_max_acc = kim_max_acc; args.kim_max_steer = kim_max_steer;

  run_expert_eval_core(args);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxEvalExpertAll7CpuFfi, WaymaxEvalExpertAll7CpuImpl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::PRED>>()
        .Attr<int32_t>("init_steps").Attr<int32_t>("rollout_steps").Attr<int32_t>("allow_injection")
        .Attr<float>("dyn_dt").Attr<float>("dyn_max_accel").Attr<float>("dyn_max_steering")
        .Attr<int32_t>("dyn_norm")
        .Attr<float>("kim_dt").Attr<float>("kim_max_acc").Attr<float>("kim_max_steer")
        .Attr<int32_t>("math_exact"));

ffi::Error WaymaxEvalRolloutMetricsCpuImpl(
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route, ffi::Buffer<ffi::S32> sp_ids,
    ffi::ResultBuffer<ffi::F32> out_or_v, ffi::ResultBuffer<ffi::PRED> out_or_m,
    ffi::ResultBuffer<ffi::F32> out_ov_v, ffi::ResultBuffer<ffi::PRED> out_ov_m,
    ffi::ResultBuffer<ffi::F32> out_ld_v, ffi::ResultBuffer<ffi::PRED> out_ld_m,
    ffi::ResultBuffer<ffi::F32> out_km_v, ffi::ResultBuffer<ffi::PRED> out_km_m,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_pg_v, ffi::ResultBuffer<ffi::PRED> out_pg_m,
    ffi::ResultBuffer<ffi::F32> out_of_v, ffi::ResultBuffer<ffi::PRED> out_of_m,
    int32_t start_step, int32_t rollout_steps, int32_t init_steps,
    int32_t metric_mask, int32_t has_sdc_paths,
    float kim_dt, float kim_max_acc, float kim_max_steer, int32_t math_exact) {
  auto sd = sim_x.dimensions();
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  const int32_t B = (N > 0 && T > 0) ? static_cast<int32_t>(sim_x.element_count() / (static_cast<int64_t>(N) * T)) : 0;
  const int32_t P = static_cast<int32_t>(rg_x.dimensions().back());
  int32_t M_paths = 0, L_pts = 0;
  if (has_sdc_paths) {
    auto spd = sp_x.dimensions();
    L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
    M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  }
  if (B <= 0 || rollout_steps <= 0) return ffi::Error::Success();

  RolloutMetricsCoreArgs args{};
  args.sx = sim_x.typed_data(); args.sy = sim_y.typed_data(); args.sz = sim_z.typed_data();
  args.svx = sim_vx.typed_data(); args.svy = sim_vy.typed_data(); args.syaw = sim_yaw.typed_data();
  args.sl = sim_l.typed_data(); args.sw = sim_w.typed_data();
  args.sv = reinterpret_cast<const uint8_t*>(sim_v.typed_data());
  args.lx = log_x.typed_data(); args.ly = log_y.typed_data();
  args.lv = reinterpret_cast<const uint8_t*>(log_v.typed_data());
  args.is_sdc = reinterpret_cast<const uint8_t*>(is_sdc.typed_data());
  args.rg_x = rg_x.typed_data(); args.rg_y = rg_y.typed_data(); args.rg_z = rg_z.typed_data();
  args.rg_dx = rg_dx.typed_data(); args.rg_dy = rg_dy.typed_data();
  args.rg_ids = rg_ids.typed_data(); args.rg_types = rg_types.typed_data();
  args.rg_valid = reinterpret_cast<const uint8_t*>(rg_valid.typed_data());
  args.sp_x = has_sdc_paths ? sp_x.typed_data() : nullptr;
  args.sp_y = has_sdc_paths ? sp_y.typed_data() : nullptr;
  args.sp_arc = has_sdc_paths ? sp_arc.typed_data() : nullptr;
  args.sp_valid = has_sdc_paths ? reinterpret_cast<const uint8_t*>(sp_valid.typed_data()) : nullptr;
  args.sp_on_route = has_sdc_paths ? reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()) : nullptr;
  args.sp_ids = has_sdc_paths ? sp_ids.typed_data() : nullptr;
  args.out = {
      out_or_v->typed_data(), reinterpret_cast<uint8_t*>(out_or_m->typed_data()),
      out_ov_v->typed_data(), reinterpret_cast<uint8_t*>(out_ov_m->typed_data()),
      out_ld_v->typed_data(), reinterpret_cast<uint8_t*>(out_ld_m->typed_data()),
      out_km_v->typed_data(), reinterpret_cast<uint8_t*>(out_km_m->typed_data()),
      out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
      out_pg_v->typed_data(), reinterpret_cast<uint8_t*>(out_pg_m->typed_data()),
      out_of_v->typed_data(), reinterpret_cast<uint8_t*>(out_of_m->typed_data()),
  };
  args.B = B; args.N = N; args.T = T; args.P = P; args.M_paths = M_paths; args.L_pts = L_pts;
  args.start_step = start_step; args.S = rollout_steps; args.init_steps = init_steps;
  args.metric_mask = metric_mask; args.has_sdc_paths = has_sdc_paths; args.math_exact = math_exact;
  args.kim_dt = kim_dt;
  args.kim_dt2 = static_cast<float>(static_cast<double>(kim_dt) * static_cast<double>(kim_dt));
  args.kim_max_acc = kim_max_acc; args.kim_max_steer = kim_max_steer;

  run_rollout_metrics_core(args);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    WaymaxEvalRolloutMetricsCpuFfi, WaymaxEvalRolloutMetricsCpuImpl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::PRED>>()
        .Attr<int32_t>("start_step").Attr<int32_t>("rollout_steps").Attr<int32_t>("init_steps")
        .Attr<int32_t>("metric_mask").Attr<int32_t>("has_sdc_paths")
        .Attr<float>("kim_dt").Attr<float>("kim_max_acc").Attr<float>("kim_max_steer")
        .Attr<int32_t>("math_exact"));

#endif  // WAYMAX_HAVE_XLA_FFI

/* ---------------- Module Methods ---------------- */

static PyObject* mod_set_num_threads(PyObject* Py_UNUSED(self), PyObject* args) {
  int n = 1;
  if (!PyArg_ParseTuple(args, "i", &n)) return nullptr;
  if (n < 1) n = 1;
  if (n > 64) n = 64;
  g_pool.desired_threads.store(n, std::memory_order_relaxed);
  Py_RETURN_NONE;
}

static PyObject* mod_get_num_threads(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  return PyLong_FromLong(g_pool.desired_threads.load(std::memory_order_relaxed));
}

static PyObject* mod_shutdown_pool(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  g_pool.shutdown();
#ifdef WAYMAX_HAVE_XLA_FFI
  g_ffi_scratch.clear();
#endif
  Py_RETURN_NONE;
}

static PyObject* mod_ffi_capsules(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  PyObject* d = PyDict_New();
  if (!d) return nullptr;
#ifdef WAYMAX_HAVE_XLA_FFI
  PyObject* c1 = PyCapsule_New(reinterpret_cast<void*>(&WaymaxEvalExpertAll7CpuFfi), "xla._CUSTOM_CALL_TARGET", nullptr);
  PyObject* c2 = PyCapsule_New(reinterpret_cast<void*>(&WaymaxEvalRolloutMetricsCpuFfi), "xla._CUSTOM_CALL_TARGET", nullptr);
  if (!c1 || !c2) {
    Py_XDECREF(c1); Py_XDECREF(c2); Py_DECREF(d);
    return nullptr;
  }
  PyDict_SetItemString(d, "waymax_eval_expert_all7_cpu", c1);
  PyDict_SetItemString(d, "waymax_eval_rollout_metrics_cpu", c2);
  Py_DECREF(c1);
  Py_DECREF(c2);
#endif
  return d;
}

static PyMethodDef cpu_eval_methods[] = {
    {"set_num_threads", mod_set_num_threads, METH_VARARGS, "Set worker thread count."},
    {"get_num_threads", mod_get_num_threads, METH_NOARGS, "Get worker thread count."},
    {"shutdown_pool", mod_shutdown_pool, METH_NOARGS, "Shutdown worker thread pool."},
    {"ffi_capsules", mod_ffi_capsules, METH_NOARGS, "Return XLA CPU FFI PyCapsules."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef cpu_eval_module = {
    PyModuleDef_HEAD_INIT,
    "_cpu_eval_c",
    "High-throughput C++17/AVX2 CPU simulation, observation, and metrics engine for waymaxFX.",
    -1,
    cpu_eval_methods,
    nullptr, nullptr, nullptr, nullptr,
};

#if WM_CPU_HAVE_POSIX
static std::once_flag g_atfork_once;
// Lock in runtime acquisition order (g_ffi_scratch.mu -> g_pool.call_mu -> g_pool.mu)
// to prevent AB-BA deadlocks when another thread runs FFI concurrently with fork().
static void waymax_atfork_prepare() {
  g_ffi_scratch.lock();
  g_pool.atfork_prepare();
}
static void waymax_atfork_parent() {
  g_pool.atfork_parent();
  g_ffi_scratch.unlock();
}
static void waymax_atfork_child() {
  g_pool.atfork_child();
  pthread_mutex_init(&g_ffi_scratch.mu, nullptr);
}
#endif

}  // namespace

PyMODINIT_FUNC PyInit__cpu_eval_c(void) {
#if WM_CPU_HAVE_X86_SIMD
  __builtin_cpu_init();
  g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
  g_has_fma = __builtin_cpu_supports("fma") ? 1 : 0;
#endif
#if WM_CPU_HAVE_POSIX
  std::call_once(g_atfork_once, []() {
    pthread_atfork(waymax_atfork_prepare, waymax_atfork_parent, waymax_atfork_child);
  });
#endif
  if (PyType_Ready(&CpuSessionType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&cpu_eval_module);
  if (!m) return nullptr;
  Py_INCREF(&CpuSessionType);
  if (PyModule_AddObject(m, "CpuSession", reinterpret_cast<PyObject*>(&CpuSessionType)) < 0) {
    Py_DECREF(&CpuSessionType);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}

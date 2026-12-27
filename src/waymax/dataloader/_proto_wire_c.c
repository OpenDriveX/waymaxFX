/*
 * Copyright 2026 waymaxFX Contributors.
 *
 * Licensed under the Waymax License Agreement for Non-commercial Use
 * (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at
 *
 *     https://github.com/waymo-research/waymax/blob/main/LICENSE
 *
 * Optional GIL-releasing C99 accelerator for tf.train.Example parsing directly
 * into preallocated contiguous or 2D-strided NumPy batch buffers.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define WAYMAX_HAVE_X86_AVX2_DISPATCH 1
static int g_has_avx2 = 0;
static int g_has_avx512f = 0;
static int g_has_bmi2 = 0;
#else
#define WAYMAX_HAVE_X86_AVX2_DISPATCH 0
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define WAYMAX_LITTLE_ENDIAN 1
#elif defined(_WIN32) || defined(__x86_64__) || defined(__i386__) || \
      defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define WAYMAX_LITTLE_ENDIAN 1
#else
#define WAYMAX_LITTLE_ENDIAN 0
#endif

#if defined(_MSC_VER)
#define WAYMAX_RESTRICT __restrict
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#define WAYMAX_RESTRICT restrict
#elif defined(__GNUC__) || defined(__clang__)
#define WAYMAX_RESTRICT __restrict__
#else
#define WAYMAX_RESTRICT
#endif

/* Dtype codes matching waymax.dataloader.proto_wire */
#define DT_FLOAT32 0
#define DT_INT64   1
#define DT_INT32   2
#define DT_BOOL    3
#define DT_FLOAT64 4

/* Optional per-slot post-decode transform flags */
#define SLOT_FLAG_NONE           0
#define SLOT_FLAG_WRAP_YAW       1
#define SLOT_FLAG_DEINTERLEAVE_3 2
#define SLOT_FLAG_TRANSPOSE_2D   4
#define SLOT_FLAG_ALL_MASK       (SLOT_FLAG_WRAP_YAW | SLOT_FLAG_DEINTERLEAVE_3 | SLOT_FLAG_TRANSPOSE_2D)

#define ERR_CORRUPT           -1
#define ERR_COUNT_MISMATCH    -3
#define ERR_UNSUPPORTED_BYTES -10

#define SCHEMA_CAPSULE_NAME "waymax._proto_wire_c.Schema"

/* Exact IEEE-754 float32 bit-equivalent of NumPy (y + pi) % (2*pi) - pi. */
static inline float wrap_yaw_f32(float y) {
  const float pi = 3.1415927410125732421875f;     /* 0x40490fdb == np.float32(np.pi) */
  const float two_pi = 6.283185482025146484375f;  /* 0x40c90fdb == np.float32(2*np.pi) */
  float a = y + pi;
  float r;
  if (a >= 0.0f && a < two_pi) {
    r = (a == 0.0f) ? 0.0f : a;
  } else {
    r = fmodf(a, two_pi);
    if (r != 0.0f) {
      if (r < 0.0f) {
        r += two_pi;
        if (r >= two_pi) r = 0.0f;
      }
    } else {
      r = 0.0f;
    }
  }
  return r - pi;
}

#if WAYMAX_HAVE_X86_AVX2_DISPATCH
__attribute__((target("avx2")))
static void wrap_yaw_f32_avx2(
    const uint8_t * WAYMAX_RESTRICT src,
    float * WAYMAX_RESTRICT dst,
    Py_ssize_t n) {
  const __m256 v_pi = _mm256_set1_ps(3.1415927410125732421875f);
  const __m256 v_two_pi = _mm256_set1_ps(6.283185482025146484375f);
  const __m256 v_neg_two_pi = _mm256_set1_ps(-6.283185482025146484375f);
  const __m256 v_four_pi = _mm256_set1_ps(12.56637096405029296875f);
  const __m256 v_zero = _mm256_setzero_ps();
  Py_ssize_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 y = _mm256_loadu_ps((const float *)(src + i * 4));
    __m256 a = _mm256_add_ps(y, v_pi);
    __m256 ge0 = _mm256_cmp_ps(a, v_zero, _CMP_GE_OQ);
    __m256 lt2pi = _mm256_cmp_ps(a, v_two_pi, _CMP_LT_OQ);
    if (_mm256_movemask_ps(_mm256_and_ps(ge0, lt2pi)) == 0xFF) {
      __m256 eq0 = _mm256_cmp_ps(a, v_zero, _CMP_EQ_OQ);
      __m256 r = _mm256_andnot_ps(eq0, a);
      _mm256_storeu_ps(dst + i, _mm256_sub_ps(r, v_pi));
    } else {
      /* Branchless exact fast path for (-2*pi, 4*pi): by Sterbenz's lemma
       * fmodf(a, 2*pi) is exact as a (for -2*pi < a < 0) or a - 2*pi (for 2*pi <= a < 4*pi). */
      __m256 gt_n2pi = _mm256_cmp_ps(a, v_neg_two_pi, _CMP_GT_OQ);
      __m256 lt_4pi = _mm256_cmp_ps(a, v_four_pi, _CMP_LT_OQ);
      if (_mm256_movemask_ps(_mm256_and_ps(gt_n2pi, lt_4pi)) == 0xFF) {
        __m256 lt0 = _mm256_cmp_ps(a, v_zero, _CMP_LT_OQ);
        __m256 ge2pi = _mm256_cmp_ps(a, v_two_pi, _CMP_GE_OQ);
        __m256 r = _mm256_blendv_ps(a, _mm256_add_ps(a, v_two_pi), lt0);
        r = _mm256_blendv_ps(r, _mm256_sub_ps(a, v_two_pi), ge2pi);
        /* If r == 0 or r >= two_pi (from tiny negative a + 2*pi rounding to 2*pi), map to +0.0f. */
        __m256 zmask = _mm256_or_ps(
            _mm256_cmp_ps(r, v_zero, _CMP_EQ_OQ),
            _mm256_cmp_ps(r, v_two_pi, _CMP_GE_OQ));
        r = _mm256_andnot_ps(zmask, r);
        _mm256_storeu_ps(dst + i, _mm256_sub_ps(r, v_pi));
      } else {
        for (Py_ssize_t j = 0; j < 8; j++) {
          float fv;
          memcpy(&fv, src + (i + j) * 4, 4);
          dst[i + j] = wrap_yaw_f32(fv);
        }
      }
    }
  }
  for (; i < n; i++) {
    float fv;
    memcpy(&fv, src + i * 4, 4);
    dst[i] = wrap_yaw_f32(fv);
  }
}

__attribute__((target("bmi2")))
static Py_ssize_t decode_i32_8byte_bmi2(
    const uint8_t * WAYMAX_RESTRICT buf,
    Py_ssize_t *pos_io,
    Py_ssize_t end,
    int32_t * WAYMAX_RESTRICT out,
    Py_ssize_t i,
    Py_ssize_t count) {
  Py_ssize_t p = *pos_io;
  while (i < count && end - p >= 8) {
    uint64_t w;
    memcpy(&w, buf + p, 8);
    if ((w & 0x8080808080808080ULL) != 0x0080808080808080ULL) break;
    uint32_t v = (uint32_t)_pext_u64(w, 0x0000000F7F7F7F7FULL);
    int32_t s;
    memcpy(&s, &v, sizeof(s));
    out[i++] = s;
    p += 8;
  }
  *pos_io = p;
  return i;
}
#endif

static inline void wrap_yaw_f32_array(
    const uint8_t *src, float *dst, Py_ssize_t n) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
  if (g_has_avx2 && n >= 8) {
    wrap_yaw_f32_avx2(src, dst, n);
    return;
  }
#endif
  for (Py_ssize_t i = 0; i < n; i++) {
    float fv;
    memcpy(&fv, src + i * 4, 4);
    dst[i] = wrap_yaw_f32(fv);
  }
}

static inline Py_ssize_t dtype_itemsize(int dt) {
  switch (dt) {
    case DT_FLOAT32: return 4;
    case DT_INT64:   return 8;
    case DT_INT32:   return 4;
    case DT_BOOL:    return 1;
    case DT_FLOAT64: return 8;
    default:         return 0;
  }
}

static inline int64_t u64_to_i64(uint64_t u) {
  int64_t s;
  memcpy(&s, &u, sizeof(s));
  return s;
}

static inline int32_t u64_to_i32(uint64_t u) {
  uint32_t u32 = (uint32_t)u;
  int32_t s;
  memcpy(&s, &u32, sizeof(s));
  return s;
}

static inline int read_varint(const uint8_t *buf, Py_ssize_t end,
                              Py_ssize_t *pos, uint64_t *out) {
  Py_ssize_t p = *pos;
  if (p >= end) return ERR_CORRUPT;
  uint8_t b = buf[p++];
  if (b < 0x80) {
    *out = (uint64_t)b;
    *pos = p;
    return 0;
  }
  uint64_t res = (uint64_t)(b & 0x7F);
  int shift = 7;
  while (p < end && shift < 64) {
    b = buf[p++];
    res |= ((uint64_t)(b & 0x7F)) << shift;
    if (b < 0x80) {
      *out = res;
      *pos = p;
      return 0;
    }
    shift += 7;
  }
  return ERR_CORRUPT;
}

static inline int skip_field(const uint8_t *buf, Py_ssize_t end,
                             Py_ssize_t *pos, uint64_t wire_type) {
  uint64_t v;
  switch (wire_type) {
    case 0:
      return read_varint(buf, end, pos, &v);
    case 1:
      if (end - *pos < 8) return ERR_CORRUPT;
      *pos += 8;
      return 0;
    case 2:
      if (read_varint(buf, end, pos, &v) < 0) return ERR_CORRUPT;
      if (v > (uint64_t)(end - *pos)) return ERR_CORRUPT;
      *pos += (Py_ssize_t)v;
      return 0;
    case 5:
      if (end - *pos < 4) return ERR_CORRUPT;
      *pos += 4;
      return 0;
    default:
      return ERR_CORRUPT;
  }
}

static inline void store_int_at(void *dst, int dtype_code, Py_ssize_t idx, uint64_t raw) {
  switch (dtype_code) {
    case DT_INT32:
      ((int32_t *)dst)[idx] = u64_to_i32(raw);
      break;
    case DT_INT64:
      ((int64_t *)dst)[idx] = u64_to_i64(raw);
      break;
    case DT_BOOL:
      ((uint8_t *)dst)[idx] = (raw != 0) ? 1 : 0;
      break;
    case DT_FLOAT32:
      ((float *)dst)[idx] = (float)u64_to_i64(raw);
      break;
    case DT_FLOAT64:
      ((double *)dst)[idx] = (double)u64_to_i64(raw);
      break;
    default:
      break;
  }
}

static inline void store_float_at(void *dst, int dtype_code, Py_ssize_t idx, float fv) {
  switch (dtype_code) {
    case DT_FLOAT32:
      ((float *)dst)[idx] = fv;
      break;
    case DT_FLOAT64:
      ((double *)dst)[idx] = (double)fv;
      break;
    case DT_INT64:
      ((int64_t *)dst)[idx] = (int64_t)fv;
      break;
    case DT_INT32:
      ((int32_t *)dst)[idx] = (int32_t)fv;
      break;
    case DT_BOOL:
      ((uint8_t *)dst)[idx] = (fv != 0.0f) ? 1 : 0;
      break;
    default:
      break;
  }
}

static inline int ranges_disjoint(
    const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
  uintptr_t a0 = (uintptr_t)a;
  uintptr_t b0 = (uintptr_t)b;
  return (a0 <= b0) ? (b0 - a0 >= a_bytes) : (a0 - b0 >= b_bytes);
}

static inline void deinterleave_3_f32_scalar(
    const uint8_t * WAYMAX_RESTRICT src,
    float * WAYMAX_RESTRICT d0,
    float * WAYMAX_RESTRICT d1,
    float * WAYMAX_RESTRICT d2,
    Py_ssize_t n_triples) {
  Py_ssize_t i = 0;
  for (; i + 4 <= n_triples; i += 4) {
    float buf[12];
    memcpy(buf, src + i * 12, 48);
    d0[i + 0] = buf[0];  d1[i + 0] = buf[1];  d2[i + 0] = buf[2];
    d0[i + 1] = buf[3];  d1[i + 1] = buf[4];  d2[i + 1] = buf[5];
    d0[i + 2] = buf[6];  d1[i + 2] = buf[7];  d2[i + 2] = buf[8];
    d0[i + 3] = buf[9];  d1[i + 3] = buf[10]; d2[i + 3] = buf[11];
  }
  for (; i < n_triples; i++) {
    float v0, v1, v2;
    memcpy(&v0, src + i * 12 + 0, 4);
    memcpy(&v1, src + i * 12 + 4, 4);
    memcpy(&v2, src + i * 12 + 8, 4);
    d0[i] = v0;
    d1[i] = v1;
    d2[i] = v2;
  }
}

#if WAYMAX_HAVE_X86_AVX2_DISPATCH
__attribute__((target("avx2")))
static void deinterleave_3_f32_avx2(
    const uint8_t * WAYMAX_RESTRICT src,
    float * WAYMAX_RESTRICT d0,
    float * WAYMAX_RESTRICT d1,
    float * WAYMAX_RESTRICT d2,
    Py_ssize_t n_triples) {
  Py_ssize_t i = 0;
  for (; i + 8 <= n_triples; i += 8) {
    const float *sp = (const float *)(src + i * 12);
    __m256 v0 = _mm256_loadu_ps(sp + 0);   /* x0 y0 z0 x1 | y1 z1 x2 y2 */
    __m256 v1 = _mm256_loadu_ps(sp + 8);   /* z2 x3 y3 z3 | x4 y4 z4 x5 */
    __m256 v2 = _mm256_loadu_ps(sp + 16);  /* y5 z5 x6 y6 | z6 x7 y7 z7 */

    /* Symmetric 128-bit lane pairs: [0..3 | 4..7] */
    __m256 a = _mm256_permute2f128_ps(v0, v1, 0x30); /* x0 y0 z0 x1 | x4 y4 z4 x5 */
    __m256 b = _mm256_permute2f128_ps(v0, v2, 0x21); /* y1 z1 x2 y2 | y5 z5 x6 y6 */
    __m256 c = _mm256_permute2f128_ps(v1, v2, 0x30); /* z2 x3 y3 z3 | z6 x7 y7 z7 */

    __m256 t_x012 = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 3, 0));
    __m256 c_x3   = _mm256_shuffle_ps(c, c, _MM_SHUFFLE(1, 1, 1, 1));
    __m256 vx     = _mm256_blend_ps(t_x012, c_x3, 0x88);

    __m256 t_y01 = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(0, 0, 1, 1));
    __m256 t_y23 = _mm256_shuffle_ps(b, c, _MM_SHUFFLE(2, 2, 3, 3));
    __m256 vy    = _mm256_shuffle_ps(t_y01, t_y23, _MM_SHUFFLE(2, 0, 2, 0));

    __m256 t_z123 = _mm256_shuffle_ps(b, c, _MM_SHUFFLE(3, 0, 1, 1));
    __m256 a_z0   = _mm256_shuffle_ps(a, a, _MM_SHUFFLE(2, 2, 2, 2));
    __m256 vz     = _mm256_blend_ps(t_z123, a_z0, 0x11);

    _mm256_storeu_ps(d0 + i, vx);
    _mm256_storeu_ps(d1 + i, vy);
    _mm256_storeu_ps(d2 + i, vz);
  }
  if (i < n_triples) {
    deinterleave_3_f32_scalar(src + i * 12, d0 + i, d1 + i, d2 + i, n_triples - i);
  }
}

__attribute__((target("avx512f")))
static void deinterleave_3_f32_avx512(
    const uint8_t * WAYMAX_RESTRICT src,
    float * WAYMAX_RESTRICT d0,
    float * WAYMAX_RESTRICT d1,
    float * WAYMAX_RESTRICT d2,
    Py_ssize_t n_triples) {
  const __m512i ix_01 = _mm512_setr_epi32(
      0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0);
  const __m512i ix_2 = _mm512_setr_epi32(
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29);
  const __m512i iy_01 = _mm512_setr_epi32(
      1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);
  const __m512i iy_2 = _mm512_setr_epi32(
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30);
  const __m512i iz_01 = _mm512_setr_epi32(
      2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0);
  const __m512i iz_2 = _mm512_setr_epi32(
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31);
  Py_ssize_t i = 0;
  for (; i + 16 <= n_triples; i += 16) {
    const float *sp = (const float *)(src + i * 12);
    __m512 v0 = _mm512_loadu_ps(sp + 0);
    __m512 v1 = _mm512_loadu_ps(sp + 16);
    __m512 v2 = _mm512_loadu_ps(sp + 32);

    __m512 tx = _mm512_permutex2var_ps(v0, ix_01, v1);
    __m512 vx = _mm512_permutex2var_ps(tx, ix_2, v2);

    __m512 ty = _mm512_permutex2var_ps(v0, iy_01, v1);
    __m512 vy = _mm512_permutex2var_ps(ty, iy_2, v2);

    __m512 tz = _mm512_permutex2var_ps(v0, iz_01, v1);
    __m512 vz = _mm512_permutex2var_ps(tz, iz_2, v2);

    _mm512_storeu_ps(d0 + i, vx);
    _mm512_storeu_ps(d1 + i, vy);
    _mm512_storeu_ps(d2 + i, vz);
  }
  if (i < n_triples) {
    if (g_has_avx2 && n_triples - i >= 8) {
      deinterleave_3_f32_avx2(src + i * 12, d0 + i, d1 + i, d2 + i, n_triples - i);
    } else {
      deinterleave_3_f32_scalar(src + i * 12, d0 + i, d1 + i, d2 + i, n_triples - i);
    }
  }
}

__attribute__((target("avx2")))
static Py_ssize_t decode_bool_fast_avx2(
    const uint8_t * WAYMAX_RESTRICT buf,
    Py_ssize_t *pos_io,
    Py_ssize_t end,
    uint8_t * WAYMAX_RESTRICT out,
    Py_ssize_t i,
    Py_ssize_t count) {
  const __m256i v_fe = _mm256_set1_epi8((char)0xFE);
  const __m256i v_80 = _mm256_set1_epi8((char)0x80);
  const __m256i v_01 = _mm256_set1_epi8(1);
  Py_ssize_t p = *pos_io;
  while (count - i >= 32 && end - p >= 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(buf + p));
    if (_mm256_testz_si256(v, v_fe)) {
      _mm256_storeu_si256((__m256i *)(out + i), v);
      p += 32;
      i += 32;
      continue;
    }
    if (_mm256_testz_si256(v, v_80)) {
      _mm256_storeu_si256((__m256i *)(out + i), _mm256_min_epu8(v, v_01));
      p += 32;
      i += 32;
      continue;
    }
    break;
  }
  *pos_io = p;
  return i;
}

__attribute__((target("avx2")))
static Py_ssize_t decode_i32_fast_avx2(
    const uint8_t * WAYMAX_RESTRICT buf,
    Py_ssize_t *pos_io,
    Py_ssize_t end,
    int32_t * WAYMAX_RESTRICT out,
    Py_ssize_t i,
    Py_ssize_t count) {
  const __m128i v_007f = _mm_set1_epi16(0x007F);
  const __m128i v_3f80 = _mm_set1_epi16(0x3F80);
  Py_ssize_t p = *pos_io;
  while (count - i >= 8 && end - p >= 16) {
    __m128i v16 = _mm_loadu_si128((const __m128i *)(buf + p));
    int mask = _mm_movemask_epi8(v16);
    if (mask == 0) {
      if (count - i >= 16) {
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_cvtepu8_epi32(v16));
        _mm256_storeu_si256((__m256i *)(out + i + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(v16, 8)));
        p += 16;
        i += 16;
        continue;
      }
      _mm256_storeu_si256((__m256i *)(out + i), _mm256_cvtepu8_epi32(v16));
      p += 8;
      i += 8;
      continue;
    }
    if ((mask & 0xFF) == 0) {
      _mm256_storeu_si256((__m256i *)(out + i), _mm256_cvtepu8_epi32(v16));
      p += 8;
      i += 8;
      continue;
    }
    if (mask == 0x5555) {
      __m128i lo = _mm_and_si128(v16, v_007f);
      __m128i hi = _mm_and_si128(_mm_srli_epi16(v16, 1), v_3f80);
      __m128i vals16 = _mm_or_si128(lo, hi);
      _mm256_storeu_si256((__m256i *)(out + i), _mm256_cvtepu16_epi32(vals16));
      p += 16;
      i += 8;
      continue;
    }
    break;
  }
  *pos_io = p;
  return i;
}
#endif

static inline void deinterleave_3_f32(
    const uint8_t *src, float *d0, float *d1, float *d2, Py_ssize_t n_triples) {
  if (n_triples <= 0) {
    return;
  }
  size_t dst_bytes = (size_t)n_triples * sizeof(float);
  size_t src_bytes = (size_t)n_triples * 3 * sizeof(float);
  if (ranges_disjoint(d0, dst_bytes, d1, dst_bytes) &&
      ranges_disjoint(d1, dst_bytes, d2, dst_bytes) &&
      ranges_disjoint(d0, dst_bytes, d2, dst_bytes) &&
      ranges_disjoint(src, src_bytes, d0, dst_bytes) &&
      ranges_disjoint(src, src_bytes, d1, dst_bytes) &&
      ranges_disjoint(src, src_bytes, d2, dst_bytes)) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
    if (g_has_avx512f && n_triples >= 16) {
      deinterleave_3_f32_avx512(src, d0, d1, d2, n_triples);
      return;
    }
    if (g_has_avx2 && n_triples >= 8) {
      deinterleave_3_f32_avx2(src, d0, d1, d2, n_triples);
      return;
    }
#endif
    deinterleave_3_f32_scalar(src, d0, d1, d2, n_triples);
    return;
  }
  for (Py_ssize_t i = 0; i < n_triples; i++) {
    float v0, v1, v2;
    memcpy(&v0, src + i * 12 + 0, 4);
    memcpy(&v1, src + i * 12 + 4, 4);
    memcpy(&v2, src + i * 12 + 8, 4);
    d0[i] = v0;
    d1[i] = v1;
    d2[i] = v2;
  }
}

/* Decode exactly `count` packed varints from buf[*pos_io..end) into `dst`. */
static inline int decode_n_packed_int64(const uint8_t *buf, Py_ssize_t *pos_io,
                                        Py_ssize_t end, void *dst,
                                        int dtype_code, Py_ssize_t count) {
  Py_ssize_t p = *pos_io;

  if (dtype_code == DT_BOOL) {
    uint8_t *out = (uint8_t *)dst;
    Py_ssize_t i = 0;
    while (i < count) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
      if (g_has_avx2 && count - i >= 32 && end - p >= 32 && buf[p] < 0x80) {
        i = decode_bool_fast_avx2(buf, &p, end, out, i, count);
        if (i >= count) break;
      }
#endif
      while (count - i >= 32 && end - p >= 32) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, buf + p + 0, 8);
        memcpy(&w1, buf + p + 8, 8);
        memcpy(&w2, buf + p + 16, 8);
        memcpy(&w3, buf + p + 24, 8);
        if (((w0 | w1 | w2 | w3) & 0xFEFEFEFEFEFEFEFEULL) != 0) break;
        memcpy(out + i + 0, &w0, 8);
        memcpy(out + i + 8, &w1, 8);
        memcpy(out + i + 16, &w2, 8);
        memcpy(out + i + 24, &w3, 8);
        p += 32;
        i += 32;
      }
      while (count - i >= 8 && end - p >= 8) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if ((w & 0xFEFEFEFEFEFEFEFEULL) == 0) {
          memcpy(out + i, &w, 8);
          p += 8;
          i += 8;
          continue;
        }
        if ((w & 0x8080808080808080ULL) == 0) {
          out[i + 0] = (buf[p + 0] != 0) ? 1 : 0;
          out[i + 1] = (buf[p + 1] != 0) ? 1 : 0;
          out[i + 2] = (buf[p + 2] != 0) ? 1 : 0;
          out[i + 3] = (buf[p + 3] != 0) ? 1 : 0;
          out[i + 4] = (buf[p + 4] != 0) ? 1 : 0;
          out[i + 5] = (buf[p + 5] != 0) ? 1 : 0;
          out[i + 6] = (buf[p + 6] != 0) ? 1 : 0;
          out[i + 7] = (buf[p + 7] != 0) ? 1 : 0;
          p += 8;
          i += 8;
          continue;
        }
        break;
      }
      if (i >= count) break;
      if (p >= end) return ERR_COUNT_MISMATCH;
      uint8_t b = buf[p++];
      if (b < 0x80) {
        out[i++] = (b != 0) ? 1 : 0;
      } else if (b == 0xFF && end - p >= 9) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if (w == 0xFFFFFFFFFFFFFFFFULL && buf[p + 8] == 0x01) {
          out[i++] = 1;
          p += 9;
#if WAYMAX_LITTLE_ENDIAN
          while (count - i >= 4 && end - p >= 40) {
            uint64_t a, b2, c, d, e;
            memcpy(&a,  buf + p + 0,  8);
            memcpy(&b2, buf + p + 8,  8);
            memcpy(&c,  buf + p + 16, 8);
            memcpy(&d,  buf + p + 24, 8);
            memcpy(&e,  buf + p + 32, 8);
            if (((a  ^ 0xFFFFFFFFFFFFFFFFULL) |
                 (b2 ^ 0xFFFFFFFFFFFF01FFULL) |
                 (c  ^ 0xFFFFFFFF01FFFFFFULL) |
                 (d  ^ 0xFFFF01FFFFFFFFFFULL) |
                 (e  ^ 0x01FFFFFFFFFFFFFFULL)) != 0) break;
            out[i + 0] = 1;
            out[i + 1] = 1;
            out[i + 2] = 1;
            out[i + 3] = 1;
            i += 4;
            p += 40;
          }
#endif
          while (i < count && end - p >= 10 && buf[p] == 0xFF) {
            uint64_t w2;
            memcpy(&w2, buf + p + 1, 8);
            if (w2 != 0xFFFFFFFFFFFFFFFFULL || buf[p + 9] != 0x01) break;
            out[i++] = 1;
            p += 10;
          }
          continue;
        }
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = (res != 0) ? 1 : 0;
      } else {
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = (res != 0) ? 1 : 0;
      }
    }
    *pos_io = p;
    return 0;
  }

  if (dtype_code == DT_INT32) {
    int32_t *out = (int32_t *)dst;
    Py_ssize_t i = 0;
    while (i < count) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
      if (g_has_avx2 && count - i >= 8 && end - p >= 16 &&
          (buf[p] < 0x80 || buf[p + 1] < 0x80)) {
        i = decode_i32_fast_avx2(buf, &p, end, out, i, count);
        if (i >= count) break;
      }
#endif
      while (count - i >= 8 && end - p >= 8) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if ((w & 0x8080808080808080ULL) != 0) break;
        out[i + 0] = (int32_t)buf[p + 0];
        out[i + 1] = (int32_t)buf[p + 1];
        out[i + 2] = (int32_t)buf[p + 2];
        out[i + 3] = (int32_t)buf[p + 3];
        out[i + 4] = (int32_t)buf[p + 4];
        out[i + 5] = (int32_t)buf[p + 5];
        out[i + 6] = (int32_t)buf[p + 6];
        out[i + 7] = (int32_t)buf[p + 7];
        p += 8;
        i += 8;
      }
      if (i >= count) break;
      if (p >= end) return ERR_COUNT_MISMATCH;
      uint8_t b = buf[p++];
      if (b < 0x80) {
        out[i++] = (int32_t)b;
      } else if (p < end && buf[p] < 0x80) {
        out[i++] = (int32_t)((uint32_t)(b & 0x7F) | ((uint32_t)buf[p++] << 7));
#if WAYMAX_LITTLE_ENDIAN
        while (count - i >= 4 && end - p >= 8) {
          uint64_t w;
          memcpy(&w, buf + p, 8);
          if ((w & 0x8080808080808080ULL) != 0x0080008000800080ULL) break;
          uint64_t vals = (w & 0x007F007F007F007FULL) |
                          ((w >> 1) & 0x3F803F803F803F80ULL);
          out[i + 0] = (int32_t)(uint16_t)(vals);
          out[i + 1] = (int32_t)(uint16_t)(vals >> 16);
          out[i + 2] = (int32_t)(uint16_t)(vals >> 32);
          out[i + 3] = (int32_t)(uint16_t)(vals >> 48);
          p += 8;
          i += 4;
        }
#endif
        while (i < count && end - p >= 2 &&
               (buf[p] & 0x80) && !(buf[p + 1] & 0x80)) {
          out[i++] = (int32_t)((uint32_t)(buf[p] & 0x7F) |
                               ((uint32_t)buf[p + 1] << 7));
          p += 2;
        }
      } else if (end - p >= 2 && (buf[p] & 0x80) && buf[p + 1] < 0x80) {
        out[i++] = (int32_t)((uint32_t)(b & 0x7F) |
                             ((uint32_t)(buf[p] & 0x7F) << 7) |
                             ((uint32_t)buf[p + 1] << 14));
        p += 2;
        while (i < count && end - p >= 3 &&
               (buf[p] & 0x80) && (buf[p + 1] & 0x80) && !(buf[p + 2] & 0x80)) {
          out[i++] = (int32_t)((uint32_t)(buf[p] & 0x7F) |
                               ((uint32_t)(buf[p + 1] & 0x7F) << 7) |
                               ((uint32_t)buf[p + 2] << 14));
          p += 3;
        }
      } else if (b == 0xFF && end - p >= 9) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if (w == 0xFFFFFFFFFFFFFFFFULL && buf[p + 8] == 0x01) {
          out[i++] = -1;
          p += 9;
#if WAYMAX_LITTLE_ENDIAN
          while (count - i >= 4 && end - p >= 40) {
            uint64_t a, b2, c, d, e;
            memcpy(&a,  buf + p + 0,  8);
            memcpy(&b2, buf + p + 8,  8);
            memcpy(&c,  buf + p + 16, 8);
            memcpy(&d,  buf + p + 24, 8);
            memcpy(&e,  buf + p + 32, 8);
            if (((a  ^ 0xFFFFFFFFFFFFFFFFULL) |
                 (b2 ^ 0xFFFFFFFFFFFF01FFULL) |
                 (c  ^ 0xFFFFFFFF01FFFFFFULL) |
                 (d  ^ 0xFFFF01FFFFFFFFFFULL) |
                 (e  ^ 0x01FFFFFFFFFFFFFFULL)) != 0) break;
            out[i + 0] = -1;
            out[i + 1] = -1;
            out[i + 2] = -1;
            out[i + 3] = -1;
            i += 4;
            p += 40;
          }
#endif
          while (i < count && end - p >= 10 && buf[p] == 0xFF) {
            uint64_t w2;
            memcpy(&w2, buf + p + 1, 8);
            if (w2 != 0xFFFFFFFFFFFFFFFFULL || buf[p + 9] != 0x01) break;
            out[i++] = -1;
            p += 10;
          }
          continue;
        }
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = u64_to_i32(res);
      } else {
#if WAYMAX_LITTLE_ENDIAN
        if (end - p >= 7) {
          uint64_t w;
          memcpy(&w, buf + p - 1, 8);
          if ((w & 0x8080808080808080ULL) == 0x0080808080808080ULL) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
            if (g_has_bmi2) {
              p -= 1;
              i = decode_i32_8byte_bmi2(buf, &p, end, out, i, count);
              continue;
            }
#endif
            uint32_t v = ((uint32_t)w & 0x7FU)
                       | (((uint32_t)(w >> 8) & 0x7FU) << 7)
                       | (((uint32_t)(w >> 16) & 0x7FU) << 14)
                       | (((uint32_t)(w >> 24) & 0x7FU) << 21)
                       | (((uint32_t)(w >> 32) & 0x0FU) << 28);
            out[i++] = u64_to_i32((uint64_t)v);
            p += 7;
            while (i < count && end - p >= 8) {
              memcpy(&w, buf + p, 8);
              if ((w & 0x8080808080808080ULL) != 0x0080808080808080ULL) break;
              v = ((uint32_t)w & 0x7FU)
                | (((uint32_t)(w >> 8) & 0x7FU) << 7)
                | (((uint32_t)(w >> 16) & 0x7FU) << 14)
                | (((uint32_t)(w >> 24) & 0x7FU) << 21)
                | (((uint32_t)(w >> 32) & 0x0FU) << 28);
              out[i++] = u64_to_i32((uint64_t)v);
              p += 8;
            }
            continue;
          }
        }
#endif
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = u64_to_i32(res);
      }
    }
    *pos_io = p;
    return 0;
  }

  if (dtype_code == DT_INT64) {
    int64_t *out = (int64_t *)dst;
    Py_ssize_t i = 0;
    while (i < count) {
      while (count - i >= 8 && end - p >= 8) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if ((w & 0x8080808080808080ULL) != 0) break;
        out[i + 0] = (int64_t)buf[p + 0];
        out[i + 1] = (int64_t)buf[p + 1];
        out[i + 2] = (int64_t)buf[p + 2];
        out[i + 3] = (int64_t)buf[p + 3];
        out[i + 4] = (int64_t)buf[p + 4];
        out[i + 5] = (int64_t)buf[p + 5];
        out[i + 6] = (int64_t)buf[p + 6];
        out[i + 7] = (int64_t)buf[p + 7];
        p += 8;
        i += 8;
      }
      if (i >= count) break;
      if (p >= end) return ERR_COUNT_MISMATCH;
      uint8_t b = buf[p++];
      if (b < 0x80) {
        out[i++] = (int64_t)b;
      } else if (p < end && buf[p] < 0x80) {
        out[i++] = (int64_t)((uint64_t)(b & 0x7F) | ((uint64_t)buf[p++] << 7));
#if WAYMAX_LITTLE_ENDIAN
        while (count - i >= 4 && end - p >= 8) {
          uint64_t w;
          memcpy(&w, buf + p, 8);
          if ((w & 0x8080808080808080ULL) != 0x0080008000800080ULL) break;
          uint64_t vals = (w & 0x007F007F007F007FULL) |
                          ((w >> 1) & 0x3F803F803F803F80ULL);
          out[i + 0] = (int64_t)(uint16_t)(vals);
          out[i + 1] = (int64_t)(uint16_t)(vals >> 16);
          out[i + 2] = (int64_t)(uint16_t)(vals >> 32);
          out[i + 3] = (int64_t)(uint16_t)(vals >> 48);
          p += 8;
          i += 4;
        }
#endif
        while (i < count && end - p >= 2 &&
               (buf[p] & 0x80) && !(buf[p + 1] & 0x80)) {
          out[i++] = (int64_t)((uint64_t)(buf[p] & 0x7F) |
                               ((uint64_t)buf[p + 1] << 7));
          p += 2;
        }
      } else if (end - p >= 2 && (buf[p] & 0x80) && buf[p + 1] < 0x80) {
        out[i++] = (int64_t)((uint64_t)(b & 0x7F) |
                             ((uint64_t)(buf[p] & 0x7F) << 7) |
                             ((uint64_t)buf[p + 1] << 14));
        p += 2;
        while (i < count && end - p >= 3 &&
               (buf[p] & 0x80) && (buf[p + 1] & 0x80) && !(buf[p + 2] & 0x80)) {
          out[i++] = (int64_t)((uint64_t)(buf[p] & 0x7F) |
                               ((uint64_t)(buf[p + 1] & 0x7F) << 7) |
                               ((uint64_t)buf[p + 2] << 14));
          p += 3;
        }
      } else if (b == 0xFF && end - p >= 9) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if (w == 0xFFFFFFFFFFFFFFFFULL && buf[p + 8] == 0x01) {
          out[i++] = -1;
          p += 9;
#if WAYMAX_LITTLE_ENDIAN
          while (count - i >= 4 && end - p >= 40) {
            uint64_t a, b2, c, d, e;
            memcpy(&a,  buf + p + 0,  8);
            memcpy(&b2, buf + p + 8,  8);
            memcpy(&c,  buf + p + 16, 8);
            memcpy(&d,  buf + p + 24, 8);
            memcpy(&e,  buf + p + 32, 8);
            if (((a  ^ 0xFFFFFFFFFFFFFFFFULL) |
                 (b2 ^ 0xFFFFFFFFFFFF01FFULL) |
                 (c  ^ 0xFFFFFFFF01FFFFFFULL) |
                 (d  ^ 0xFFFF01FFFFFFFFFFULL) |
                 (e  ^ 0x01FFFFFFFFFFFFFFULL)) != 0) break;
            out[i + 0] = -1;
            out[i + 1] = -1;
            out[i + 2] = -1;
            out[i + 3] = -1;
            i += 4;
            p += 40;
          }
#endif
          while (i < count && end - p >= 10 && buf[p] == 0xFF) {
            uint64_t w2;
            memcpy(&w2, buf + p + 1, 8);
            if (w2 != 0xFFFFFFFFFFFFFFFFULL || buf[p + 9] != 0x01) break;
            out[i++] = -1;
            p += 10;
          }
          continue;
        }
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = u64_to_i64(res);
      } else {
#if WAYMAX_LITTLE_ENDIAN
        if (end - p >= 7) {
          uint64_t w;
          memcpy(&w, buf + p - 1, 8);
          if ((w & 0x8080808080808080ULL) == 0x0080808080808080ULL) {
            uint64_t v = (w & 0x7FULL)
                       | (((w >> 8) & 0x7FULL) << 7)
                       | (((w >> 16) & 0x7FULL) << 14)
                       | (((w >> 24) & 0x7FULL) << 21)
                       | (((w >> 32) & 0x7FULL) << 28)
                       | (((w >> 40) & 0x7FULL) << 35)
                       | (((w >> 48) & 0x7FULL) << 42)
                       | (((w >> 56) & 0x7FULL) << 49);
            out[i++] = u64_to_i64(v);
            p += 7;
            while (i < count && end - p >= 8) {
              memcpy(&w, buf + p, 8);
              if ((w & 0x8080808080808080ULL) != 0x0080808080808080ULL) break;
              v = (w & 0x7FULL)
                | (((w >> 8) & 0x7FULL) << 7)
                | (((w >> 16) & 0x7FULL) << 14)
                | (((w >> 24) & 0x7FULL) << 21)
                | (((w >> 32) & 0x7FULL) << 28)
                | (((w >> 40) & 0x7FULL) << 35)
                | (((w >> 48) & 0x7FULL) << 42)
                | (((w >> 56) & 0x7FULL) << 49);
              out[i++] = u64_to_i64(v);
              p += 8;
            }
            continue;
          }
        }
#endif
        uint64_t res = (uint64_t)(b & 0x7F);
        int shift = 7;
        while (p < end && shift < 64) {
          b = buf[p++];
          res |= ((uint64_t)(b & 0x7F)) << shift;
          if (b < 0x80) break;
          shift += 7;
        }
        if (b >= 0x80) return ERR_CORRUPT;
        out[i++] = u64_to_i64(res);
      }
    }
    *pos_io = p;
    return 0;
  }

  for (Py_ssize_t i = 0; i < count; i++) {
    uint64_t v = 0;
    if (p >= end) return ERR_COUNT_MISMATCH;
    if (read_varint(buf, end, &p, &v) < 0) return ERR_CORRUPT;
    store_int_at(dst, dtype_code, i, v);
  }
  *pos_io = p;
  return 0;
}

static inline int verify_remaining_varints(const uint8_t *buf, Py_ssize_t p,
                                           Py_ssize_t end,
                                           Py_ssize_t expected_rem) {
  if (expected_rem == 0) {
    return (p == end) ? 0 : ERR_COUNT_MISMATCH;
  }
  if (p >= end) return ERR_COUNT_MISMATCH;
  if (buf[end - 1] >= 0x80) return ERR_CORRUPT;
  Py_ssize_t rem = 0;
  int vlen = 0;
  while (p < end) {
    if (vlen == 0) {
      while (end - p >= 8) {
        uint64_t w;
        memcpy(&w, buf + p, 8);
        if ((w & 0x8080808080808080ULL) != 0) break;
        rem += 8;
        p += 8;
      }
#if WAYMAX_LITTLE_ENDIAN
      while (end - p >= 40) {
        uint64_t a, b2, c, d, e;
        memcpy(&a,  buf + p + 0,  8);
        memcpy(&b2, buf + p + 8,  8);
        memcpy(&c,  buf + p + 16, 8);
        memcpy(&d,  buf + p + 24, 8);
        memcpy(&e,  buf + p + 32, 8);
        if (((a  ^ 0xFFFFFFFFFFFFFFFFULL) |
             (b2 ^ 0xFFFFFFFFFFFF01FFULL) |
             (c  ^ 0xFFFFFFFF01FFFFFFULL) |
             (d  ^ 0xFFFF01FFFFFFFFFFULL) |
             (e  ^ 0x01FFFFFFFFFFFFFFULL)) != 0) break;
        rem += 4;
        p += 40;
      }
#endif
      while (end - p >= 10 && buf[p] == 0xFF) {
        uint64_t w2;
        memcpy(&w2, buf + p + 1, 8);
        if (w2 != 0xFFFFFFFFFFFFFFFFULL || buf[p + 9] != 0x01) break;
        rem += 1;
        p += 10;
      }
      if (p >= end) break;
    }
    vlen++;
    if (buf[p++] < 0x80) {
      rem++;
      vlen = 0;
    } else if (vlen >= 10) {
      return ERR_CORRUPT;
    }
  }
  return (rem == expected_rem) ? 0 : ERR_COUNT_MISMATCH;
}

static inline uint64_t fnv1a(const uint8_t *s, Py_ssize_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (Py_ssize_t i = 0; i < n; i++) {
    h ^= (uint64_t)s[i];
    h *= 1099511628211ULL;
  }
  return h;
}

typedef struct {
  const char *key;
  Py_ssize_t key_len;
  uint64_t hash;
  Py_ssize_t out_idx;
  int dtype_code;
  int flags;
  Py_ssize_t item_sz;
  Py_ssize_t src_rows;
  Py_ssize_t copy_rows;
  Py_ssize_t row_len;
  Py_ssize_t row_stride;
  Py_ssize_t col_offset;
  Py_ssize_t base_elem_offset;
} SchemaSlot;

typedef struct {
  Py_ssize_t n_slots;
  Py_ssize_t n_outputs;
  Py_ssize_t htab_mask;
  SchemaSlot *slots;
  int32_t *htab;
  char *key_pool;
} CompiledSchema;

static void schema_capsule_destructor(PyObject *capsule) {
  CompiledSchema *sc = (CompiledSchema *)PyCapsule_GetPointer(
      capsule, SCHEMA_CAPSULE_NAME);
  if (sc != NULL) {
    free(sc->slots);
    free(sc->htab);
    free(sc->key_pool);
    free(sc);
  }
}

/*
 * compile_schema(slot_specs, n_outputs) -> PyCapsule
 *
 * Each element of slot_specs is a 9-tuple:
 *   (key_bytes, out_idx, dtype_code, src_rows, copy_rows,
 *    row_len, row_stride, col_offset, base_elem_offset)
 */
static PyObject *py_compile_schema(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *specs_obj;
  Py_ssize_t n_outputs;
  if (!PyArg_ParseTuple(args, "On", &specs_obj, &n_outputs)) {
    return NULL;
  }
  PyObject *specs = PySequence_Fast(specs_obj, "slot_specs must be a sequence");
  if (!specs) return NULL;
  Py_ssize_t n_slots = PySequence_Fast_GET_SIZE(specs);
  if (n_slots < 0 || n_outputs <= 0) {
    Py_DECREF(specs);
    PyErr_SetString(PyExc_ValueError, "invalid n_slots or n_outputs");
    return NULL;
  }

  Py_ssize_t total_key_bytes = 0;
  for (Py_ssize_t i = 0; i < n_slots; i++) {
    PyObject *item = PySequence_Fast_GET_ITEM(specs, i);
    Py_ssize_t tsz = PyTuple_Check(item) ? PyTuple_GET_SIZE(item) : -1;
    if (tsz != 9 && tsz != 10) {
      Py_DECREF(specs);
      PyErr_SetString(PyExc_TypeError, "each slot spec must be a 9-tuple or 10-tuple");
      return NULL;
    }
    PyObject *kobj = PyTuple_GET_ITEM(item, 0);
    if (!PyBytes_Check(kobj)) {
      Py_DECREF(specs);
      PyErr_SetString(PyExc_TypeError, "slot key must be bytes");
      return NULL;
    }
    total_key_bytes += PyBytes_GET_SIZE(kobj);
  }

  Py_ssize_t htab_size = 16;
  while (htab_size < n_slots * 2) htab_size <<= 1;

  CompiledSchema *sc = (CompiledSchema *)calloc(1, sizeof(CompiledSchema));
  if (!sc) {
    Py_DECREF(specs);
    return PyErr_NoMemory();
  }
  sc->n_slots = n_slots;
  sc->n_outputs = n_outputs;
  sc->htab_mask = htab_size - 1;
  sc->slots = (SchemaSlot *)calloc((size_t)(n_slots > 0 ? n_slots : 1), sizeof(SchemaSlot));
  sc->htab = (int32_t *)malloc((size_t)htab_size * sizeof(int32_t));
  sc->key_pool = (char *)malloc((size_t)(total_key_bytes > 0 ? total_key_bytes : 1));
  if (!sc->slots || !sc->htab || !sc->key_pool) {
    free(sc->slots);
    free(sc->htab);
    free(sc->key_pool);
    free(sc);
    Py_DECREF(specs);
    return PyErr_NoMemory();
  }
  for (Py_ssize_t i = 0; i < htab_size; i++) sc->htab[i] = -1;

  char *kp = sc->key_pool;
  for (Py_ssize_t i = 0; i < n_slots; i++) {
    PyObject *item = PySequence_Fast_GET_ITEM(specs, i);
    PyObject *kobj = PyTuple_GET_ITEM(item, 0);
    Py_ssize_t klen = PyBytes_GET_SIZE(kobj);
    memcpy(kp, PyBytes_AS_STRING(kobj), (size_t)klen);

    Py_ssize_t out_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 1));
    int dt = (int)PyLong_AsLong(PyTuple_GET_ITEM(item, 2));
    Py_ssize_t src_rows = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 3));
    Py_ssize_t copy_rows = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 4));
    Py_ssize_t row_len = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 5));
    Py_ssize_t row_stride = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 6));
    Py_ssize_t col_offset = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 7));
    Py_ssize_t base_elem_offset = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 8));
    int flags = (PyTuple_GET_SIZE(item) == 10)
        ? (int)PyLong_AsLong(PyTuple_GET_ITEM(item, 9))
        : SLOT_FLAG_NONE;
    if (PyErr_Occurred()) goto fail;

    Py_ssize_t item_sz = dtype_itemsize(dt);
    int bad_flags = ((flags & ~SLOT_FLAG_ALL_MASK) != 0);
    if (!bad_flags && (flags & SLOT_FLAG_DEINTERLEAVE_3)) {
      if ((flags & (SLOT_FLAG_WRAP_YAW | SLOT_FLAG_TRANSPOSE_2D)) != 0 ||
          dt != DT_FLOAT32 || out_idx + 2 >= n_outputs ||
          row_stride != row_len || col_offset != 0 || (row_len % 3) != 0) {
        bad_flags = 1;
      }
    }
    if (!bad_flags && (flags & SLOT_FLAG_TRANSPOSE_2D)) {
      if ((flags & SLOT_FLAG_WRAP_YAW) != 0) {
        bad_flags = 1;
      }
    }
    int bad_geom = (item_sz == 0 || out_idx < 0 || out_idx >= n_outputs ||
                    src_rows < 0 || copy_rows < 0 || copy_rows > src_rows ||
                    row_len < 0 || col_offset < 0 || base_elem_offset < 0);
    if (!bad_geom) {
      if (flags & SLOT_FLAG_TRANSPOSE_2D) {
        if (row_stride < copy_rows || col_offset + copy_rows > row_stride) {
          bad_geom = 1;
        }
      } else {
        if (row_stride < row_len || col_offset + row_len > row_stride) {
          bad_geom = 1;
        }
      }
    }
    if (bad_flags || bad_geom) {
      PyErr_SetString(PyExc_ValueError, "invalid slot geometry, dtype, or flags");
      goto fail;
    }

    uint64_t h = fnv1a((const uint8_t *)kp, klen);
    SchemaSlot *sl = &sc->slots[i];
    sl->key = kp;
    sl->key_len = klen;
    sl->hash = h;
    sl->out_idx = out_idx;
    sl->dtype_code = dt;
    sl->flags = flags;
    sl->item_sz = item_sz;
    sl->src_rows = src_rows;
    sl->copy_rows = copy_rows;
    sl->row_len = row_len;
    sl->row_stride = row_stride;
    sl->col_offset = col_offset;
    sl->base_elem_offset = base_elem_offset;
    kp += klen;

    Py_ssize_t hi = (Py_ssize_t)(h & (uint64_t)sc->htab_mask);
    while (sc->htab[hi] != -1) {
      SchemaSlot *prev = &sc->slots[sc->htab[hi]];
      if (prev->hash == h && prev->key_len == klen &&
          memcmp(prev->key, sl->key, (size_t)klen) == 0) {
        PyErr_SetString(PyExc_ValueError, "duplicate key in schema");
        goto fail;
      }
      hi = (hi + 1) & sc->htab_mask;
    }
    sc->htab[hi] = (int32_t)i;
  }

  Py_DECREF(specs);
  PyObject *cap = PyCapsule_New(sc, SCHEMA_CAPSULE_NAME, schema_capsule_destructor);
  if (!cap) {
    free(sc->slots);
    free(sc->htab);
    free(sc->key_pool);
    free(sc);
    return NULL;
  }
  return cap;

fail:
  free(sc->slots);
  free(sc->htab);
  free(sc->key_pool);
  free(sc);
  Py_DECREF(specs);
  return NULL;
}

static inline int parse_single_record(
    const CompiledSchema *sc,
    const uint8_t *raw,
    Py_ssize_t n_raw,
    uint8_t * const *out_ptrs,
    uint8_t *found_flags) {
  Py_ssize_t pos = 0;

  while (pos < n_raw) {
    uint64_t tag;
    if (read_varint(raw, n_raw, &pos, &tag) < 0) return ERR_CORRUPT;
    uint64_t fnum = tag >> 3;
    uint64_t wtype = tag & 7;
    if (fnum == 1 && wtype == 2) {
      uint64_t flen;
      if (read_varint(raw, n_raw, &pos, &flen) < 0) return ERR_CORRUPT;
      if (flen > (uint64_t)(n_raw - pos)) return ERR_CORRUPT;
      Py_ssize_t f_end = pos + (Py_ssize_t)flen;

      while (pos < f_end) {
        uint64_t etag;
        if (read_varint(raw, f_end, &pos, &etag) < 0) return ERR_CORRUPT;
        uint64_t ewire = etag & 7;
        if ((etag >> 3) != 1 || ewire != 2) {
          if (skip_field(raw, f_end, &pos, ewire) < 0) return ERR_CORRUPT;
          continue;
        }
        uint64_t elen;
        if (read_varint(raw, f_end, &pos, &elen) < 0) return ERR_CORRUPT;
        if (elen > (uint64_t)(f_end - pos)) return ERR_CORRUPT;
        Py_ssize_t e_end = pos + (Py_ssize_t)elen;

        const uint8_t *kptr = NULL;
        Py_ssize_t klen = 0;
        Py_ssize_t val_start = 0, val_end = 0;
        while (pos < e_end) {
          uint64_t mtag;
          if (read_varint(raw, e_end, &pos, &mtag) < 0) return ERR_CORRUPT;
          uint64_t mfield = mtag >> 3;
          uint64_t mwire = mtag & 7;
          if (mwire != 2) {
            if (skip_field(raw, e_end, &pos, mwire) < 0) return ERR_CORRUPT;
            continue;
          }
          uint64_t mlen;
          if (read_varint(raw, e_end, &pos, &mlen) < 0) return ERR_CORRUPT;
          if (mlen > (uint64_t)(e_end - pos)) return ERR_CORRUPT;
          if (mfield == 1) {
            kptr = raw + pos;
            klen = (Py_ssize_t)mlen;
          } else if (mfield == 2) {
            val_start = pos;
            val_end = pos + (Py_ssize_t)mlen;
          }
          pos += (Py_ssize_t)mlen;
        }

        if (kptr == NULL) continue;

        uint64_t h = fnv1a(kptr, klen);
        Py_ssize_t hi = (Py_ssize_t)(h & (uint64_t)sc->htab_mask);
        int32_t slot_i = -1;
        while (sc->htab[hi] != -1) {
          int32_t cand = sc->htab[hi];
          const SchemaSlot *cs = &sc->slots[cand];
          if (cs->hash == h && cs->key_len == klen &&
              memcmp(cs->key, kptr, (size_t)klen) == 0) {
            slot_i = cand;
            break;
          }
          hi = (hi + 1) & sc->htab_mask;
        }
        if (slot_i < 0) continue;

        const SchemaSlot *sl = &sc->slots[slot_i];
        uint8_t *dst_base = out_ptrs[sl->out_idx] + sl->base_elem_offset * sl->item_sz;
        Py_ssize_t total_expected = sl->src_rows * sl->row_len;
        int is_contig = (sl->row_stride == sl->row_len && sl->col_offset == 0);
        int parsed_ok = 0;

        Py_ssize_t vpos = val_start;
        while (vpos < val_end) {
          uint64_t vtag;
          if (read_varint(raw, val_end, &vpos, &vtag) < 0) return ERR_CORRUPT;
          uint64_t vfield = vtag >> 3;
          uint64_t vwire = vtag & 7;
          if (vwire != 2) {
            if (skip_field(raw, val_end, &vpos, vwire) < 0) return ERR_CORRUPT;
            continue;
          }
          uint64_t vlen;
          if (read_varint(raw, val_end, &vpos, &vlen) < 0) return ERR_CORRUPT;
          if (vlen > (uint64_t)(val_end - vpos)) return ERR_CORRUPT;
          Py_ssize_t vend = vpos + (Py_ssize_t)vlen;

          if (vfield == 2) {  /* FloatList */
            Py_ssize_t lpos = vpos;
            if (lpos == vend) {
              if (total_expected != 0) return ERR_COUNT_MISMATCH;
              parsed_ok = 1;
            } else {
              uint64_t ltag;
              if (read_varint(raw, vend, &lpos, &ltag) < 0) return ERR_CORRUPT;
              uint64_t lfield = ltag >> 3;
              uint64_t lwire = ltag & 7;
              if (lfield == 1 && lwire == 2) {  /* packed float32 */
                uint64_t plen;
                if (read_varint(raw, vend, &lpos, &plen) < 0) return ERR_CORRUPT;
                if (plen > (uint64_t)(vend - lpos)) return ERR_CORRUPT;
                if (lpos + (Py_ssize_t)plen == vend) {
                  if (plen != (uint64_t)total_expected * 4ULL) return ERR_COUNT_MISMATCH;
                  if (sl->flags & SLOT_FLAG_DEINTERLEAVE_3) {
                    Py_ssize_t n_triples = (sl->copy_rows * sl->row_len) / 3;
                    float *d0 = (float *)(out_ptrs[sl->out_idx + 0] + sl->base_elem_offset * 4);
                    float *d1 = (float *)(out_ptrs[sl->out_idx + 1] + sl->base_elem_offset * 4);
                    float *d2 = (float *)(out_ptrs[sl->out_idx + 2] + sl->base_elem_offset * 4);
                    deinterleave_3_f32(raw + lpos, d0, d1, d2, n_triples);
                  } else if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
                    Py_ssize_t rlen = sl->row_len;
                    Py_ssize_t rstride = sl->row_stride;
                    Py_ssize_t coff = sl->col_offset;
                    if (sl->dtype_code == DT_FLOAT32) {
                      float *fout = (float *)dst_base;
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        const uint8_t *srow = raw + lpos + r * rlen * 4;
                        for (Py_ssize_t c = 0; c < rlen; c++) {
                          float fv;
                          memcpy(&fv, srow + c * 4, 4);
                          fout[c * rstride + coff + r] = fv;
                        }
                      }
                    } else {
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        const uint8_t *srow = raw + lpos + r * rlen * 4;
                        for (Py_ssize_t c = 0; c < rlen; c++) {
                          float fv;
                          memcpy(&fv, srow + c * 4, 4);
                          store_float_at(dst_base, sl->dtype_code,
                                         c * rstride + coff + r, fv);
                        }
                      }
                    }
                  } else if (is_contig) {
                    Py_ssize_t n_copy = sl->copy_rows * sl->row_len;
                    if (sl->dtype_code == DT_FLOAT32) {
                      if (sl->flags & SLOT_FLAG_WRAP_YAW) {
                        wrap_yaw_f32_array(raw + lpos, (float *)dst_base, n_copy);
                      } else if (n_copy > 0) {
                        memcpy(dst_base, raw + lpos, (size_t)n_copy * 4);
                      }
                    } else {
                      for (Py_ssize_t i = 0; i < n_copy; i++) {
                        float fv;
                        memcpy(&fv, raw + lpos + i * 4, 4);
                        store_float_at(dst_base, sl->dtype_code, i, fv);
                      }
                    }
                  } else {
                    Py_ssize_t rlen = sl->row_len;
                    Py_ssize_t rbytes = rlen * 4;
                    if (sl->dtype_code == DT_FLOAT32 && (sl->flags & SLOT_FLAG_WRAP_YAW)) {
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        const uint8_t *srow = raw + lpos + r * rbytes;
                        float *drow = (float *)(dst_base + (r * sl->row_stride + sl->col_offset) * 4);
                        wrap_yaw_f32_array(srow, drow, rlen);
                      }
                    } else {
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        const uint8_t *srow = raw + lpos + r * rbytes;
                        uint8_t *drow = dst_base + (r * sl->row_stride + sl->col_offset) * sl->item_sz;
                        if (sl->dtype_code == DT_FLOAT32) {
                          if (rbytes > 0) memcpy(drow, srow, (size_t)rbytes);
                        } else {
                          for (Py_ssize_t c = 0; c < rlen; c++) {
                            float fv;
                            memcpy(&fv, srow + c * 4, 4);
                            store_float_at(drow, sl->dtype_code, c, fv);
                          }
                        }
                      }
                    }
                  }
                  parsed_ok = 1;
                }
              }
              if (!parsed_ok) {  /* multi-chunk packed and/or unpacked float32 */
                lpos = vpos;
                Py_ssize_t idx = 0;
                while (lpos < vend) {
                  uint64_t ctag;
                  if (read_varint(raw, vend, &lpos, &ctag) < 0) return ERR_CORRUPT;
                  uint64_t cfield = ctag >> 3;
                  uint64_t cwire = ctag & 7;
                  Py_ssize_t n_in_chunk = 0;
                  if (cfield == 1 && cwire == 2) {
                    uint64_t cplen;
                    if (read_varint(raw, vend, &lpos, &cplen) < 0) return ERR_CORRUPT;
                    if (cplen > (uint64_t)(vend - lpos) || (cplen & 3ULL) != 0) return ERR_CORRUPT;
                    n_in_chunk = (Py_ssize_t)(cplen >> 2);
                  } else if (cfield == 1 && cwire == 5) {
                    if (vend - lpos < 4) return ERR_CORRUPT;
                    n_in_chunk = 1;
                  } else {
                    if (skip_field(raw, vend, &lpos, cwire) < 0) return ERR_CORRUPT;
                    continue;
                  }
                  for (Py_ssize_t k = 0; k < n_in_chunk; k++) {
                    if (idx >= total_expected) return ERR_COUNT_MISMATCH;
                    float fv;
                    memcpy(&fv, raw + lpos, 4);
                    lpos += 4;
                    if (sl->dtype_code == DT_FLOAT32 && (sl->flags & SLOT_FLAG_WRAP_YAW)) {
                      fv = wrap_yaw_f32(fv);
                    }
                    if (sl->flags & SLOT_FLAG_DEINTERLEAVE_3) {
                      if (idx < sl->copy_rows * sl->row_len) {
                        Py_ssize_t ch = idx % 3;
                        Py_ssize_t ti = idx / 3;
                        float *df = (float *)(out_ptrs[sl->out_idx + ch] + sl->base_elem_offset * 4);
                        df[ti] = fv;
                      }
                    } else if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
                      if (sl->row_len > 0) {
                        Py_ssize_t r = idx / sl->row_len;
                        Py_ssize_t c = idx % sl->row_len;
                        if (r < sl->copy_rows) {
                          store_float_at(dst_base, sl->dtype_code,
                                         c * sl->row_stride + sl->col_offset + r, fv);
                        }
                      }
                    } else if (is_contig) {
                      if (idx < sl->copy_rows * sl->row_len) {
                        store_float_at(dst_base, sl->dtype_code, idx, fv);
                      }
                    } else if (sl->row_len > 0) {
                      Py_ssize_t r = idx / sl->row_len;
                      Py_ssize_t c = idx % sl->row_len;
                      if (r < sl->copy_rows) {
                        store_float_at(dst_base, sl->dtype_code,
                                       r * sl->row_stride + sl->col_offset + c, fv);
                      }
                    }
                    idx++;
                  }
                }
                if (idx != total_expected) return ERR_COUNT_MISMATCH;
                parsed_ok = 1;
              }
            }
          } else if (vfield == 3) {  /* Int64List */
            if (sl->flags & SLOT_FLAG_DEINTERLEAVE_3) return ERR_CORRUPT;
            Py_ssize_t lpos = vpos;
            if (lpos == vend) {
              if (total_expected != 0) return ERR_COUNT_MISMATCH;
              parsed_ok = 1;
            } else {
              uint64_t ltag;
              if (read_varint(raw, vend, &lpos, &ltag) < 0) return ERR_CORRUPT;
              uint64_t lfield = ltag >> 3;
              uint64_t lwire = ltag & 7;
              if (lfield == 1 && lwire == 2) {  /* packed varint int64 */
                uint64_t plen;
                if (read_varint(raw, vend, &lpos, &plen) < 0) return ERR_CORRUPT;
                if (plen > (uint64_t)(vend - lpos)) return ERR_CORRUPT;
                Py_ssize_t pend = lpos + (Py_ssize_t)plen;
                if (pend == vend) {
                  if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
                    Py_ssize_t rlen = sl->row_len;
                    Py_ssize_t rstride = sl->row_stride;
                    Py_ssize_t coff = sl->col_offset;
                    if (sl->dtype_code == DT_INT32) {
                      int32_t *iout = (int32_t *)dst_base;
                      int32_t row_buf[64];
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        Py_ssize_t c = 0;
                        while (c < rlen) {
                          Py_ssize_t chunk = (rlen - c > 64) ? 64 : (rlen - c);
                          int rc = decode_n_packed_int64(raw, &lpos, pend, row_buf, DT_INT32, chunk);
                          if (rc < 0) return rc;
                          for (Py_ssize_t j = 0; j < chunk; j++) {
                            iout[(c + j) * rstride + coff + r] = row_buf[j];
                          }
                          c += chunk;
                        }
                      }
                    } else if (sl->dtype_code == DT_BOOL) {
                      uint8_t *bout = (uint8_t *)dst_base;
                      uint8_t row_buf[64];
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        Py_ssize_t c = 0;
                        while (c < rlen) {
                          Py_ssize_t chunk = (rlen - c > 64) ? 64 : (rlen - c);
                          int rc = decode_n_packed_int64(raw, &lpos, pend, row_buf, DT_BOOL, chunk);
                          if (rc < 0) return rc;
                          for (Py_ssize_t j = 0; j < chunk; j++) {
                            bout[(c + j) * rstride + coff + r] = row_buf[j];
                          }
                          c += chunk;
                        }
                      }
                    } else if (sl->dtype_code == DT_INT64) {
                      int64_t *lout = (int64_t *)dst_base;
                      int64_t row_buf[64];
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        Py_ssize_t c = 0;
                        while (c < rlen) {
                          Py_ssize_t chunk = (rlen - c > 64) ? 64 : (rlen - c);
                          int rc = decode_n_packed_int64(raw, &lpos, pend, row_buf, DT_INT64, chunk);
                          if (rc < 0) return rc;
                          for (Py_ssize_t j = 0; j < chunk; j++) {
                            lout[(c + j) * rstride + coff + r] = row_buf[j];
                          }
                          c += chunk;
                        }
                      }
                    } else {
                      for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                        for (Py_ssize_t c = 0; c < rlen; c++) {
                          uint64_t v = 0;
                          if (lpos >= pend) return ERR_COUNT_MISMATCH;
                          if (read_varint(raw, pend, &lpos, &v) < 0) return ERR_CORRUPT;
                          store_int_at(dst_base, sl->dtype_code,
                                       c * rstride + coff + r, v);
                        }
                      }
                    }
                    int rc = verify_remaining_varints(
                        raw, lpos, pend, (sl->src_rows - sl->copy_rows) * rlen);
                    if (rc < 0) return rc;
                  } else if (is_contig) {
                    Py_ssize_t n_copy = sl->copy_rows * sl->row_len;
                    int rc = decode_n_packed_int64(
                        raw, &lpos, pend, dst_base, sl->dtype_code, n_copy);
                    if (rc < 0) return rc;
                    rc = verify_remaining_varints(
                        raw, lpos, pend, total_expected - n_copy);
                    if (rc < 0) return rc;
                  } else {
                    Py_ssize_t rlen = sl->row_len;
                    for (Py_ssize_t r = 0; r < sl->copy_rows; r++) {
                      uint8_t *drow = dst_base + (r * sl->row_stride + sl->col_offset) * sl->item_sz;
                      int rc = decode_n_packed_int64(
                          raw, &lpos, pend, drow, sl->dtype_code, rlen);
                      if (rc < 0) return rc;
                    }
                    int rc = verify_remaining_varints(
                        raw, lpos, pend, (sl->src_rows - sl->copy_rows) * rlen);
                    if (rc < 0) return rc;
                  }
                  parsed_ok = 1;
                }
              }
              if (!parsed_ok) {  /* multi-chunk packed and/or unpacked varint int64 */
                lpos = vpos;
                Py_ssize_t idx = 0;
                while (lpos < vend) {
                  uint64_t ctag;
                  if (read_varint(raw, vend, &lpos, &ctag) < 0) return ERR_CORRUPT;
                  uint64_t cfield = ctag >> 3;
                  uint64_t cwire = ctag & 7;
                  if (cfield == 1 && cwire == 2) {
                    uint64_t cplen;
                    if (read_varint(raw, vend, &lpos, &cplen) < 0) return ERR_CORRUPT;
                    if (cplen > (uint64_t)(vend - lpos)) return ERR_CORRUPT;
                    Py_ssize_t cend = lpos + (Py_ssize_t)cplen;
                    while (lpos < cend) {
                      uint64_t val;
                      if (read_varint(raw, cend, &lpos, &val) < 0) return ERR_CORRUPT;
                      if (idx >= total_expected) return ERR_COUNT_MISMATCH;
                      if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
                        if (sl->row_len > 0) {
                          Py_ssize_t r = idx / sl->row_len;
                          Py_ssize_t c = idx % sl->row_len;
                          if (r < sl->copy_rows) {
                            store_int_at(dst_base, sl->dtype_code,
                                         c * sl->row_stride + sl->col_offset + r, val);
                          }
                        }
                      } else if (is_contig) {
                        if (idx < sl->copy_rows * sl->row_len) {
                          store_int_at(dst_base, sl->dtype_code, idx, val);
                        }
                      } else if (sl->row_len > 0) {
                        Py_ssize_t r = idx / sl->row_len;
                        Py_ssize_t c = idx % sl->row_len;
                        if (r < sl->copy_rows) {
                          store_int_at(dst_base, sl->dtype_code,
                                       r * sl->row_stride + sl->col_offset + c, val);
                        }
                      }
                      idx++;
                    }
                  } else if (cfield == 1 && cwire == 0) {
                    uint64_t val;
                    if (read_varint(raw, vend, &lpos, &val) < 0) return ERR_CORRUPT;
                    if (idx >= total_expected) return ERR_COUNT_MISMATCH;
                    if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
                      if (sl->row_len > 0) {
                        Py_ssize_t r = idx / sl->row_len;
                        Py_ssize_t c = idx % sl->row_len;
                        if (r < sl->copy_rows) {
                          store_int_at(dst_base, sl->dtype_code,
                                       c * sl->row_stride + sl->col_offset + r, val);
                        }
                      }
                    } else if (is_contig) {
                      if (idx < sl->copy_rows * sl->row_len) {
                        store_int_at(dst_base, sl->dtype_code, idx, val);
                      }
                    } else if (sl->row_len > 0) {
                      Py_ssize_t r = idx / sl->row_len;
                      Py_ssize_t c = idx % sl->row_len;
                      if (r < sl->copy_rows) {
                        store_int_at(dst_base, sl->dtype_code,
                                     r * sl->row_stride + sl->col_offset + c, val);
                      }
                    }
                    idx++;
                  } else {
                    if (skip_field(raw, vend, &lpos, cwire) < 0) return ERR_CORRUPT;
                  }
                }
                if (idx != total_expected) return ERR_COUNT_MISMATCH;
                parsed_ok = 1;
              }
            }
          } else if (vfield == 1) {  /* BytesList -> signal fallback */
            return ERR_UNSUPPORTED_BYTES;
          }
          vpos = vend;
        }

        if (parsed_ok) {
          found_flags[slot_i] = 1;
        }
      }
    } else {
      if (skip_field(raw, n_raw, &pos, wtype) < 0) return ERR_CORRUPT;
    }
  }
  return 0;
}

/*
 * parse_records_into(schema_capsule, records_seq, dsts_seq, start_idx, batch_size)
 * -> None if all slots found in all records, else list of (rec_offset, slot_idx)
 *    for missing slots.
 *
 * When batch_size == 0, expects len(records_seq) == 1, start_idx == 0, and
 * writes into unbatched destination buffers.
 */
static PyObject *py_parse_records_into(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *cap_obj, *recs_obj, *dsts_obj;
  Py_ssize_t start_idx, batch_size;
  if (!PyArg_ParseTuple(args, "OOOnn", &cap_obj, &recs_obj, &dsts_obj,
                        &start_idx, &batch_size)) {
    return NULL;
  }

  CompiledSchema *sc = (CompiledSchema *)PyCapsule_GetPointer(
      cap_obj, SCHEMA_CAPSULE_NAME);
  if (!sc) return NULL;

  PyObject *recs = PySequence_Fast(recs_obj, "records must be a sequence");
  if (!recs) return NULL;
  PyObject *dsts = PySequence_Fast(dsts_obj, "dsts must be a sequence");
  if (!dsts) {
    Py_DECREF(recs);
    return NULL;
  }

  Py_ssize_t k_recs = PySequence_Fast_GET_SIZE(recs);
  Py_ssize_t n_dsts = PySequence_Fast_GET_SIZE(dsts);
  if (n_dsts != sc->n_outputs) {
    Py_DECREF(recs);
    Py_DECREF(dsts);
    PyErr_SetString(PyExc_ValueError, "dsts length does not match schema n_outputs");
    return NULL;
  }
  if (batch_size == 0) {
    if (k_recs != 1 || start_idx != 0) {
      Py_DECREF(recs);
      Py_DECREF(dsts);
      PyErr_SetString(PyExc_ValueError, "unbatched mode requires k_recs=1, start_idx=0");
      return NULL;
    }
  } else if (batch_size < 0 || start_idx < 0 || k_recs < 0 || start_idx + k_recs > batch_size) {
    Py_DECREF(recs);
    Py_DECREF(dsts);
    PyErr_SetString(PyExc_ValueError, "invalid start_idx/k_recs/batch_size");
    return NULL;
  }
  if (k_recs == 0) {
    Py_DECREF(recs);
    Py_DECREF(dsts);
    Py_RETURN_NONE;
  }

  /* Stack storage for typical sizes, heap fallback for very large schemas/batches. */
  Py_buffer dst_bufs_stack[128];
  Py_ssize_t dst_strides_stack[128];
  uint8_t *out_ptrs_stack[128];
  Py_buffer rec_bufs_stack[64];
  uint8_t found_stack[4096];

  Py_buffer *dst_bufs = (n_dsts <= 128) ? dst_bufs_stack
      : (Py_buffer *)malloc((size_t)n_dsts * sizeof(Py_buffer));
  Py_ssize_t *dst_strides = (n_dsts <= 128) ? dst_strides_stack
      : (Py_ssize_t *)malloc((size_t)n_dsts * sizeof(Py_ssize_t));
  uint8_t **out_ptrs = (n_dsts <= 128) ? out_ptrs_stack
      : (uint8_t **)malloc((size_t)n_dsts * sizeof(uint8_t *));
  Py_buffer *rec_bufs = (k_recs <= 64) ? rec_bufs_stack
      : (Py_buffer *)malloc((size_t)k_recs * sizeof(Py_buffer));
  Py_ssize_t total_flags = k_recs * sc->n_slots;
  uint8_t *found_all = (total_flags <= 4096) ? found_stack
      : (uint8_t *)malloc((size_t)(total_flags > 0 ? total_flags : 1));

  Py_ssize_t n_dst_acq = 0;
  Py_ssize_t n_rec_acq = 0;
  PyObject *ret = NULL;

  if (!dst_bufs || !dst_strides || !out_ptrs || !rec_bufs || !found_all) {
    PyErr_NoMemory();
    goto cleanup;
  }
  if (total_flags > 0) memset(found_all, 0, (size_t)total_flags);

  for (Py_ssize_t o = 0; o < n_dsts; o++) {
    PyObject *dobj = PySequence_Fast_GET_ITEM(dsts, o);
    if (PyObject_GetBuffer(dobj, &dst_bufs[o], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) {
      goto cleanup;
    }
    n_dst_acq++;
    if (batch_size == 0) {
      dst_strides[o] = 0;
    } else {
      if (dst_bufs[o].len % batch_size != 0) {
        PyErr_SetString(PyExc_ValueError, "destination buffer size not divisible by batch_size");
        goto cleanup;
      }
      dst_strides[o] = dst_bufs[o].len / batch_size;
    }
  }

  /* Verify every slot's max write offset fits inside each record's slice. */
  for (Py_ssize_t s = 0; s < sc->n_slots; s++) {
    const SchemaSlot *sl = &sc->slots[s];
    if (sl->copy_rows > 0 && sl->row_len > 0) {
      if (sl->flags & SLOT_FLAG_DEINTERLEAVE_3) {
        Py_ssize_t n_triples = (sl->copy_rows * sl->row_len) / 3;
        Py_ssize_t end_bytes = (sl->base_elem_offset + n_triples) * 4;
        for (Py_ssize_t ch = 0; ch < 3; ch++) {
          Py_ssize_t cap_bytes = (batch_size == 0) ? dst_bufs[sl->out_idx + ch].len
                                                   : dst_strides[sl->out_idx + ch];
          if (end_bytes > cap_bytes) {
            PyErr_SetString(PyExc_ValueError, "destination buffer too small for deinterleave3 slot");
            goto cleanup;
          }
        }
      } else if (sl->flags & SLOT_FLAG_TRANSPOSE_2D) {
        Py_ssize_t end_elem = sl->base_elem_offset +
            (sl->row_len - 1) * sl->row_stride + sl->col_offset + sl->copy_rows;
        Py_ssize_t cap_bytes = (batch_size == 0) ? dst_bufs[sl->out_idx].len
                                                 : dst_strides[sl->out_idx];
        if (end_elem * sl->item_sz > cap_bytes) {
          PyErr_SetString(PyExc_ValueError, "destination buffer too small for transpose2d slot");
          goto cleanup;
        }
      } else {
        Py_ssize_t end_elem = sl->base_elem_offset +
            (sl->copy_rows - 1) * sl->row_stride + sl->col_offset + sl->row_len;
        Py_ssize_t cap_bytes = (batch_size == 0) ? dst_bufs[sl->out_idx].len
                                                 : dst_strides[sl->out_idx];
        if (end_elem * sl->item_sz > cap_bytes) {
          PyErr_SetString(PyExc_ValueError, "destination buffer too small for schema slot");
          goto cleanup;
        }
      }
    }
  }

  for (Py_ssize_t k = 0; k < k_recs; k++) {
    PyObject *robj = PySequence_Fast_GET_ITEM(recs, k);
    if (PyObject_GetBuffer(robj, &rec_bufs[k], PyBUF_SIMPLE) < 0) {
      goto cleanup;
    }
    n_rec_acq++;
  }

  int err_code = 0;
  Py_BEGIN_ALLOW_THREADS
  for (Py_ssize_t k = 0; k < k_recs; k++) {
    Py_ssize_t b_idx = start_idx + k;
    for (Py_ssize_t o = 0; o < n_dsts; o++) {
      out_ptrs[o] = (uint8_t *)dst_bufs[o].buf + b_idx * dst_strides[o];
    }
    err_code = parse_single_record(
        sc,
        (const uint8_t *)rec_bufs[k].buf,
        rec_bufs[k].len,
        out_ptrs,
        found_all + k * sc->n_slots);
    if (err_code < 0) break;
  }
  Py_END_ALLOW_THREADS

  if (err_code == ERR_UNSUPPORTED_BYTES) {
    PyErr_SetString(PyExc_NotImplementedError, "BytesList requires Python parser");
    goto cleanup;
  }
  if (err_code < 0) {
    PyErr_Format(PyExc_ValueError, "C parse_records_into failed with code %d", err_code);
    goto cleanup;
  }

  Py_ssize_t n_missing = 0;
  for (Py_ssize_t i = 0; i < total_flags; i++) {
    if (!found_all[i]) n_missing++;
  }
  if (n_missing == 0) {
    Py_INCREF(Py_None);
    ret = Py_None;
  } else {
    ret = PyList_New(n_missing);
    if (ret) {
      Py_ssize_t mi = 0;
      for (Py_ssize_t k = 0; k < k_recs; k++) {
        uint8_t *fk = found_all + k * sc->n_slots;
        for (Py_ssize_t s = 0; s < sc->n_slots; s++) {
          if (!fk[s]) {
            PyObject *pair = Py_BuildValue("(nn)", k, s);
            if (!pair) {
              Py_CLEAR(ret);
              goto cleanup;
            }
            PyList_SET_ITEM(ret, mi++, pair);
          }
        }
      }
    }
  }

cleanup:
  for (Py_ssize_t k = 0; k < n_rec_acq; k++) PyBuffer_Release(&rec_bufs[k]);
  for (Py_ssize_t o = 0; o < n_dst_acq; o++) PyBuffer_Release(&dst_bufs[o]);
  if (dst_bufs && dst_bufs != dst_bufs_stack) free(dst_bufs);
  if (dst_strides && dst_strides != dst_strides_stack) free(dst_strides);
  if (out_ptrs && out_ptrs != out_ptrs_stack) free(out_ptrs);
  if (rec_bufs && rec_bufs != rec_bufs_stack) free(rec_bufs);
  if (found_all && found_all != found_stack) free(found_all);
  Py_DECREF(recs);
  Py_DECREF(dsts);
  return ret;
}

static PyMethodDef ProtoWireMethods[] = {
  {"compile_schema", py_compile_schema, METH_VARARGS,
   "Compile a reusable protobuf Example schema for parse_records_into."},
  {"parse_records_into", py_parse_records_into, METH_VARARGS,
   "GIL-free C99 tf.train.Example parser directly into writable NumPy buffers."},
  {NULL, NULL, 0, NULL}
};

static struct PyModuleDef protowiremodule = {
  PyModuleDef_HEAD_INIT,
  "_proto_wire_c",
  "Optional GIL-releasing C99 accelerator for waymax.dataloader.proto_wire.",
  -1,
  ProtoWireMethods,
  NULL,
  NULL,
  NULL,
  NULL
};

PyMODINIT_FUNC PyInit__proto_wire_c(void) {
#if WAYMAX_HAVE_X86_AVX2_DISPATCH
  __builtin_cpu_init();
  g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
  g_has_avx512f = __builtin_cpu_supports("avx512f") ? 1 : 0;
  g_has_bmi2 = __builtin_cpu_supports("bmi2") ? 1 : 0;
#endif
  return PyModule_Create(&protowiremodule);
}

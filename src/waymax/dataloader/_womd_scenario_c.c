/*
 * Copyright 2026 waymaxFX Contributors.
 *
 * Licensed under the Waymax License Agreement for Non-commercial Use
 * (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at
 *
 *     https://github.com/waymo-research/waymax/blob/main/LICENSE
 *
 * High-throughput GIL-releasing C99/SIMD WOMD Scenario protobuf decoder and
 * zero-copy mmap TFRecord batch reader.
 *
 * Design highlights:
 *   - Persistent per-worker thread-local scratch arenas (zero per-scenario
 *     malloc/free or kernel page-fault storms).
 *   - Fast-path fixed-layout decoding for standard WOMD MapPoint (27-byte
 *     3x double) and ObjectState (11-byte invalid / 59-byte valid) wire
 *     patterns, with full general protobuf varint fallback for arbitrary inputs.
 *   - Runtime-dispatched AVX2 vectorization for feature min-distance scans.
 *   - Two output modes:
 *       1) Compact CSR/SoA into 3 contiguous (pinned) host slabs (f32/i32/u8)
 *          for ~3.8x smaller PCIe H2D + 1-kernel GPU unpack.
 *       2) Direct dense SoA into standard 39 host arrays for CPU / no-CUDA.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define WAYMAX_HAVE_POSIX 1
#else
#define WAYMAX_HAVE_POSIX 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define WAYMAX_HAVE_X86_SIMD 1
static int g_scen_has_avx2 = 0;
#else
#define WAYMAX_HAVE_X86_SIMD 0
#endif

#define MAX_T 91
#define INIT_TRACKS_CAP 2048
#define INIT_FEATS_CAP 4096
#define INIT_PTS_CAP 262144
#define INIT_TL_CAP 256
#define INIT_OOI_CAP 256
#define PI_F 3.14159265358979323846f
#define TWO_PI_F 6.28318530717958647692f

typedef struct {
  int32_t track_id;
  int32_t obj_type;
  float x[MAX_T], y[MAX_T], z[MAX_T];
  float vx[MAX_T], vy[MAX_T], yaw[MAX_T];
  float sum_l, sum_w, sum_h;
  int32_t cnt_v;
  uint8_t valid[MAX_T];
  uint8_t any_valid;
} TmpTrack;

typedef struct {
  int32_t id;
  int32_t wm_type;
  int32_t priority;
  int32_t pt_off;
  int32_t pt_cnt;
  float min_dist2;
} TmpFeat;

typedef struct {
  int32_t lane_id;
  float x[MAX_T], y[MAX_T], z[MAX_T];
  int32_t state[MAX_T];
  uint8_t valid[MAX_T];
} TmpTL;

typedef struct {
  int idx;
  float dist2;
} IdxDist;

/* Reusable per-worker decode scratchpad (allocated once per worker thread). */
typedef struct {
  TmpTrack *tracks;
  TmpFeat *feats;
  float *pts_x;
  float *pts_y;
  float *pts_z;
  TmpTL *tls;
  uint8_t *ttp_flag;
  IdxDist *ord;
  int32_t *chosen;
  int32_t *ooi_ids;
  int tracks_cap;
  int feats_cap;
  int pts_cap;
  int tl_cap;
  int ooi_cap;
  /* Reusable pre-faulted per-worker record read buffer (zero mmap page faults) */
  uint8_t *rec_buf;
  size_t rec_cap;
} WorkerScratch;

static int scratch_init(WorkerScratch *s) {
  memset(s, 0, sizeof(*s));
  s->tracks_cap = INIT_TRACKS_CAP;
  s->feats_cap = INIT_FEATS_CAP;
  s->pts_cap = INIT_PTS_CAP;
  s->tl_cap = INIT_TL_CAP;
  s->ooi_cap = INIT_OOI_CAP;
  s->tracks = (TmpTrack *)malloc(sizeof(TmpTrack) * (size_t)s->tracks_cap);
  s->feats = (TmpFeat *)malloc(sizeof(TmpFeat) * (size_t)s->feats_cap);
  s->pts_x = (float *)malloc(sizeof(float) * (size_t)s->pts_cap);
  s->pts_y = (float *)malloc(sizeof(float) * (size_t)s->pts_cap);
  s->pts_z = (float *)malloc(sizeof(float) * (size_t)s->pts_cap);
  s->tls = (TmpTL *)malloc(sizeof(TmpTL) * (size_t)s->tl_cap);
  s->ttp_flag = (uint8_t *)malloc((size_t)s->tracks_cap);
  s->ord = (IdxDist *)malloc(sizeof(IdxDist) * (size_t)s->tracks_cap);
  s->chosen = (int32_t *)malloc(sizeof(int32_t) * (size_t)s->tracks_cap);
  s->ooi_ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)s->ooi_cap);
  s->rec_cap = 4ULL << 20;
  s->rec_buf = (uint8_t *)malloc(s->rec_cap);
  if (!s->tracks || !s->feats || !s->pts_x || !s->pts_y || !s->pts_z ||
      !s->tls || !s->ttp_flag || !s->ord || !s->chosen || !s->ooi_ids || !s->rec_buf) {
    return -1;
  }
  /* Pre-fault worker buffers once so hot decode loops incur zero minor faults. */
  memset(s->rec_buf, 0, s->rec_cap);
  return 0;
}

static void scratch_free(WorkerScratch *s) {
  free(s->tracks);
  free(s->feats);
  free(s->pts_x);
  free(s->pts_y);
  free(s->pts_z);
  free(s->tls);
  free(s->ttp_flag);
  free(s->ord);
  free(s->chosen);
  free(s->ooi_ids);
  free(s->rec_buf);
  memset(s, 0, sizeof(*s));
}

static int scratch_ensure_tracks(WorkerScratch *s, int need, int zero_new_ttp) {
  if (need <= s->tracks_cap) return 0;
  int old_cap = s->tracks_cap;
  int cap = old_cap ? old_cap : INIT_TRACKS_CAP;
  while (cap < need) {
    if (cap > (1 << 28)) return -1;
    cap *= 2;
  }
  TmpTrack *nt = (TmpTrack *)realloc(s->tracks, sizeof(TmpTrack) * (size_t)cap);
  if (!nt) return -1;
  s->tracks = nt;
  uint8_t *nf = (uint8_t *)realloc(s->ttp_flag, (size_t)cap);
  if (!nf) return -1;
  if (zero_new_ttp && cap > old_cap) {
    memset(nf + old_cap, 0, (size_t)(cap - old_cap));
  }
  s->ttp_flag = nf;
  IdxDist *no = (IdxDist *)realloc(s->ord, sizeof(IdxDist) * (size_t)cap);
  if (!no) return -1;
  s->ord = no;
  int32_t *nc = (int32_t *)realloc(s->chosen, sizeof(int32_t) * (size_t)cap);
  if (!nc) return -1;
  s->chosen = nc;
  s->tracks_cap = cap;
  return 0;
}

static int scratch_ensure_feats(WorkerScratch *s, int need) {
  if (need <= s->feats_cap) return 0;
  int cap = s->feats_cap ? s->feats_cap : INIT_FEATS_CAP;
  while (cap < need) {
    if (cap > (1 << 28)) return -1;
    cap *= 2;
  }
  TmpFeat *nf = (TmpFeat *)realloc(s->feats, sizeof(TmpFeat) * (size_t)cap);
  if (!nf) return -1;
  s->feats = nf;
  s->feats_cap = cap;
  return 0;
}

static int scratch_ensure_pts(WorkerScratch *s, int need) {
  if (need <= s->pts_cap) return 0;
  int cap = s->pts_cap ? s->pts_cap : INIT_PTS_CAP;
  while (cap < need) {
    if (cap > (1 << 29)) return -1;
    cap *= 2;
  }
  float *nx = (float *)realloc(s->pts_x, sizeof(float) * (size_t)cap);
  if (!nx) return -1;
  s->pts_x = nx;
  float *ny = (float *)realloc(s->pts_y, sizeof(float) * (size_t)cap);
  if (!ny) return -1;
  s->pts_y = ny;
  float *nz = (float *)realloc(s->pts_z, sizeof(float) * (size_t)cap);
  if (!nz) return -1;
  s->pts_z = nz;
  s->pts_cap = cap;
  return 0;
}

static int scratch_ensure_tl(WorkerScratch *s, int need) {
  if (need <= s->tl_cap) return 0;
  int cap = s->tl_cap ? s->tl_cap : INIT_TL_CAP;
  while (cap < need) {
    if (cap > (1 << 26)) return -1;
    cap *= 2;
  }
  TmpTL *ntl = (TmpTL *)realloc(s->tls, sizeof(TmpTL) * (size_t)cap);
  if (!ntl) return -1;
  s->tls = ntl;
  s->tl_cap = cap;
  return 0;
}

static int scratch_ensure_ooi(WorkerScratch *s, int need) {
  if (need <= s->ooi_cap) return 0;
  int cap = s->ooi_cap ? s->ooi_cap : INIT_OOI_CAP;
  while (cap < need) {
    if (cap > (1 << 26)) return -1;
    cap *= 2;
  }
  int32_t *no = (int32_t *)realloc(s->ooi_ids, sizeof(int32_t) * (size_t)cap);
  if (!no) return -1;
  s->ooi_ids = no;
  s->ooi_cap = cap;
  return 0;
}

static int scratch_reserve_rec(WorkerScratch *s, size_t need_bytes) {
  if (need_bytes <= s->rec_cap) return 0;
  if (need_bytes > (SIZE_MAX >> 1)) return -1;
  size_t cap = s->rec_cap ? s->rec_cap : (4ULL << 20);
  while (cap < need_bytes) cap *= 2;
  uint8_t *nb = (uint8_t *)realloc(s->rec_buf, cap);
  if (!nb) return -1;
  s->rec_buf = nb;
  s->rec_cap = cap;
  return 0;
}

/* ---------------- Protobuf primitives & fast paths ---------------- */

static inline uint64_t read_varint(const uint8_t *buf, size_t end, size_t *pos) {
  size_t p = *pos;
  if (p >= end) return 0;
  uint8_t b = buf[p++];
  if (b < 0x80u) {
    *pos = p;
    return (uint64_t)b;
  }
  uint64_t val = (uint64_t)(b & 0x7Fu);
  unsigned shift = 7;
  while (p < end) {
    b = buf[p++];
    val |= ((uint64_t)(b & 0x7Fu)) << shift;
    if (!(b & 0x80u)) {
      *pos = p;
      return val;
    }
    shift += 7;
    if (shift >= 64) break;
  }
  *pos = p;
  return val;
}

static inline double read_f64(const uint8_t *p) {
  double v;
  memcpy(&v, p, 8);
  return v;
}

static inline float read_f32(const uint8_t *p) {
  float v;
  memcpy(&v, p, 4);
  return v;
}

static inline size_t safe_sub_end(size_t pos, uint64_t ln, size_t end) {
  if (ln > (uint64_t)(end - pos)) return end;
  return pos + (size_t)ln;
}

static inline int32_t ts_sec_to_i32_us(double sec) {
  double us = sec * 1e6;
  if (!isfinite(us) || us < -9.0e18 || us > 9.0e18) return 0;
  int64_t v = llround(us);
  return (int32_t)(uint32_t)v;
}

static inline void skip_field(const uint8_t *buf, size_t end, size_t *pos, uint32_t wt) {
  if (wt == 0) {
    (void)read_varint(buf, end, pos);
  } else if (wt == 1) {
    *pos = (end - *pos >= 8) ? (*pos + 8) : end;
  } else if (wt == 2) {
    uint64_t ln = read_varint(buf, end, pos);
    *pos = safe_sub_end(*pos, ln, end);
  } else if (wt == 5) {
    *pos = (end - *pos >= 4) ? (*pos + 4) : end;
  } else {
    *pos = end;
  }
}

/* 0-ULP bit-identical to fmodf(a + PI_F, TWO_PI_F) - PI_F in womd_scenario_decoder.c */
static inline float wrap_pi_f(float a) {
  float s = a + PI_F;
  if (s >= 0.0f && s < TWO_PI_F) {
    return s - PI_F;
  }
  float r = fmodf(s, TWO_PI_F);
  if (r < 0.0f) r += TWO_PI_F;
  return r - PI_F;
}

static inline void decode_map_point(const uint8_t *buf, size_t len, float *ox, float *oy, float *oz) {
  /* Fast path: 100% of real WOMD v1.3.1 MapPoints are 27B (fn=1,2,3 double). */
  if (len == 27 && buf[0] == 0x09u && buf[9] == 0x11u && buf[18] == 0x19u) {
    *ox = (float)read_f64(buf + 1);
    *oy = (float)read_f64(buf + 10);
    *oz = (float)read_f64(buf + 19);
    return;
  }
  if (len == 18 && buf[0] == 0x09u && buf[9] == 0x11u) {
    *ox = (float)read_f64(buf + 1);
    *oy = (float)read_f64(buf + 10);
    *oz = 0.0f;
    return;
  }
  double x = 0.0, y = 0.0, z = 0.0;
  size_t pos = 0;
  while (pos < len) {
    uint64_t tag = read_varint(buf, len, &pos);
    uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
    if (fn == 1 && wt == 1 && pos + 8 <= len) { x = read_f64(buf + pos); pos += 8; }
    else if (fn == 2 && wt == 1 && pos + 8 <= len) { y = read_f64(buf + pos); pos += 8; }
    else if (fn == 3 && wt == 1 && pos + 8 <= len) { z = read_f64(buf + pos); pos += 8; }
    else skip_field(buf, len, &pos, wt);
  }
  *ox = (float)x; *oy = (float)y; *oz = (float)z;
}

static inline void decode_object_state(const uint8_t *buf, size_t len, TmpTrack *tr, int t) {
  /* Fast path 1: 11-byte invalid ObjectState (fn=4 double z, fn=11 bool=0). */
  if (len == 11 && buf[0] == 0x21u && buf[9] == 0x58u && buf[10] == 0x00u) {
    tr->x[t] = -1.0f; tr->y[t] = -1.0f; tr->z[t] = -1.0f;
    tr->vx[t] = 0.0f; tr->vy[t] = 0.0f; tr->yaw[t] = 0.0f;
    tr->valid[t] = 0;
    return;
  }
  /* Fast path 2: 59-byte valid ObjectState (fn=2..11 standard layout). */
  if (len == 59 && buf[0] == 0x11u && buf[9] == 0x19u && buf[18] == 0x21u &&
      buf[27] == 0x2Du && buf[32] == 0x35u && buf[37] == 0x3Du &&
      buf[42] == 0x45u && buf[47] == 0x4Du && buf[52] == 0x55u &&
      buf[57] == 0x58u) {
    if (buf[58] != 0u) {
      tr->x[t] = (float)read_f64(buf + 1);
      tr->y[t] = (float)read_f64(buf + 10);
      tr->z[t] = (float)read_f64(buf + 19);
      tr->sum_l += read_f32(buf + 28);
      tr->sum_w += read_f32(buf + 33);
      tr->sum_h += read_f32(buf + 38);
      tr->cnt_v++;
      tr->yaw[t] = wrap_pi_f(read_f32(buf + 43));
      tr->vx[t] = read_f32(buf + 48);
      tr->vy[t] = read_f32(buf + 53);
      tr->valid[t] = 1;
      tr->any_valid = 1;
    } else {
      tr->x[t] = -1.0f; tr->y[t] = -1.0f; tr->z[t] = -1.0f;
      tr->vx[t] = 0.0f; tr->vy[t] = 0.0f; tr->yaw[t] = 0.0f;
      tr->valid[t] = 0;
    }
    return;
  }

  /* Generic protobuf fallback. */
  double cx = 0.0, cy = 0.0, cz = 0.0;
  float ln = 0.0f, wd = 0.0f, ht = 0.0f, h = 0.0f, vx = 0.0f, vy = 0.0f;
  uint8_t ok = 0;
  size_t pos = 0;
  while (pos < len) {
    uint64_t tag = read_varint(buf, len, &pos);
    uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
    if (fn == 2 && wt == 1 && pos + 8 <= len) { cx = read_f64(buf + pos); pos += 8; }
    else if (fn == 3 && wt == 1 && pos + 8 <= len) { cy = read_f64(buf + pos); pos += 8; }
    else if (fn == 4 && wt == 1 && pos + 8 <= len) { cz = read_f64(buf + pos); pos += 8; }
    else if (fn == 5 && wt == 5 && pos + 4 <= len) { ln = read_f32(buf + pos); pos += 4; }
    else if (fn == 6 && wt == 5 && pos + 4 <= len) { wd = read_f32(buf + pos); pos += 4; }
    else if (fn == 7 && wt == 5 && pos + 4 <= len) { ht = read_f32(buf + pos); pos += 4; }
    else if (fn == 8 && wt == 5 && pos + 4 <= len) { h = read_f32(buf + pos); pos += 4; }
    else if (fn == 9 && wt == 5 && pos + 4 <= len) { vx = read_f32(buf + pos); pos += 4; }
    else if (fn == 10 && wt == 5 && pos + 4 <= len) { vy = read_f32(buf + pos); pos += 4; }
    else if (fn == 11 && wt == 0) { ok = (uint8_t)(read_varint(buf, len, &pos) != 0); }
    else skip_field(buf, len, &pos, wt);
  }
  if (ok) {
    tr->x[t] = (float)cx; tr->y[t] = (float)cy; tr->z[t] = (float)cz;
    tr->sum_l += ln; tr->sum_w += wd; tr->sum_h += ht; tr->cnt_v++;
    tr->yaw[t] = wrap_pi_f(h);
    tr->vx[t] = vx; tr->vy[t] = vy;
    tr->valid[t] = 1;
    tr->any_valid = 1;
  } else {
    tr->x[t] = -1.0f; tr->y[t] = -1.0f; tr->z[t] = -1.0f;
    tr->vx[t] = 0.0f; tr->vy[t] = 0.0f; tr->yaw[t] = 0.0f;
    tr->valid[t] = 0;
  }
}

static void decode_track(const uint8_t *buf, size_t len, TmpTrack *tr) {
  tr->track_id = 0;
  tr->obj_type = 0;
  tr->sum_l = 0.0f;
  tr->sum_w = 0.0f;
  tr->sum_h = 0.0f;
  tr->cnt_v = 0;
  tr->any_valid = 0;
  int t_idx = 0;
  size_t pos = 0;
  while (pos < len) {
    /* Fast inline stride loop for contiguous standard ObjectStates (tag 0x1A). */
    const uint8_t *p = buf + pos;
    const uint8_t *pend = buf + len;
    while (p < pend && p[0] == 0x1Au && t_idx < MAX_T) {
      if (p + 61 <= pend && p[1] == 59u &&
          p[2] == 0x11u && p[11] == 0x19u && p[20] == 0x21u &&
          p[29] == 0x2Du && p[34] == 0x35u && p[39] == 0x3Du &&
          p[44] == 0x45u && p[49] == 0x4Du && p[54] == 0x55u &&
          p[59] == 0x58u) {
        if (p[60] != 0u) {
          tr->x[t_idx] = (float)read_f64(p + 3);
          tr->y[t_idx] = (float)read_f64(p + 12);
          tr->z[t_idx] = (float)read_f64(p + 21);
          tr->sum_l += read_f32(p + 30);
          tr->sum_w += read_f32(p + 35);
          tr->sum_h += read_f32(p + 40);
          tr->cnt_v++;
          tr->yaw[t_idx] = wrap_pi_f(read_f32(p + 45));
          tr->vx[t_idx] = read_f32(p + 50);
          tr->vy[t_idx] = read_f32(p + 55);
          tr->valid[t_idx] = 1;
          tr->any_valid = 1;
        } else {
          tr->x[t_idx] = -1.0f; tr->y[t_idx] = -1.0f; tr->z[t_idx] = -1.0f;
          tr->vx[t_idx] = 0.0f; tr->vy[t_idx] = 0.0f; tr->yaw[t_idx] = 0.0f;
          tr->valid[t_idx] = 0;
        }
        t_idx++;
        p += 61;
      } else if (p + 13 <= pend && p[1] == 11u &&
                 p[2] == 0x21u && p[11] == 0x58u && p[12] == 0x00u) {
        tr->x[t_idx] = -1.0f; tr->y[t_idx] = -1.0f; tr->z[t_idx] = -1.0f;
        tr->vx[t_idx] = 0.0f; tr->vy[t_idx] = 0.0f; tr->yaw[t_idx] = 0.0f;
        tr->valid[t_idx] = 0;
        t_idx++;
        p += 13;
      } else {
        break;
      }
    }
    pos = (size_t)(p - buf);
    if (pos >= len) break;
    uint64_t tag = read_varint(buf, len, &pos);
    uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
    if (fn == 1 && wt == 0) {
      tr->track_id = (int32_t)(read_varint(buf, len, &pos) & 0x7FFFFFFFu);
    } else if (fn == 2 && wt == 0) {
      tr->obj_type = (int32_t)read_varint(buf, len, &pos);
    } else if (fn == 3 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      if (ln <= (uint64_t)(len - pos) && t_idx < MAX_T) {
        decode_object_state(buf + pos, (size_t)ln, tr, t_idx);
      }
      t_idx++;
      pos = safe_sub_end(pos, ln, len);
    } else {
      skip_field(buf, len, &pos, wt);
    }
  }
  for (int t = t_idx; t < MAX_T; ++t) {
    tr->x[t] = -1.0f; tr->y[t] = -1.0f; tr->z[t] = -1.0f;
    tr->vx[t] = 0.0f; tr->vy[t] = 0.0f; tr->yaw[t] = 0.0f;
    tr->valid[t] = 0;
  }
}

static inline int idx_dist_lt(const IdxDist *a, const IdxDist *b) {
  if (a->dist2 != b->dist2) return a->dist2 < b->dist2;
  return a->idx < b->idx;
}

static void sort_idx_dist(IdxDist *arr, int n) {
  while (n > 16) {
    int mid = n >> 1;
    if (idx_dist_lt(&arr[mid], &arr[0])) { IdxDist t = arr[0]; arr[0] = arr[mid]; arr[mid] = t; }
    if (idx_dist_lt(&arr[n - 1], &arr[0])) { IdxDist t = arr[0]; arr[0] = arr[n - 1]; arr[n - 1] = t; }
    if (idx_dist_lt(&arr[n - 1], &arr[mid])) { IdxDist t = arr[mid]; arr[mid] = arr[n - 1]; arr[n - 1] = t; }
    IdxDist pivot = arr[mid];
    int i = 0, j = n - 1;
    for (;;) {
      while (idx_dist_lt(&arr[i], &pivot)) i++;
      while (idx_dist_lt(&pivot, &arr[j])) j--;
      if (i >= j) break;
      IdxDist t = arr[i]; arr[i] = arr[j]; arr[j] = t;
      i++; j--;
    }
    int left = j + 1, right = n - left;
    if (left < right) {
      sort_idx_dist(arr, left);
      arr += left;
      n = right;
    } else {
      sort_idx_dist(arr + left, right);
      n = left;
    }
  }
  for (int i = 1; i < n; ++i) {
    IdxDist key = arr[i];
    int j = i - 1;
    while (j >= 0 && idx_dist_lt(&key, &arr[j])) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
}

static inline int feat_lt(const TmpFeat *a, const TmpFeat *b) {
  if (a->priority != b->priority) return a->priority < b->priority;
  if (a->min_dist2 != b->min_dist2) return a->min_dist2 < b->min_dist2;
  return a->pt_off < b->pt_off;
}

static void sort_feats(TmpFeat *arr, int n) {
  while (n > 16) {
    int mid = n >> 1;
    if (feat_lt(&arr[mid], &arr[0])) { TmpFeat t = arr[0]; arr[0] = arr[mid]; arr[mid] = t; }
    if (feat_lt(&arr[n - 1], &arr[0])) { TmpFeat t = arr[0]; arr[0] = arr[n - 1]; arr[n - 1] = t; }
    if (feat_lt(&arr[n - 1], &arr[mid])) { TmpFeat t = arr[mid]; arr[mid] = arr[n - 1]; arr[n - 1] = t; }
    TmpFeat pivot = arr[mid];
    int i = 0, j = n - 1;
    for (;;) {
      while (feat_lt(&arr[i], &pivot)) i++;
      while (feat_lt(&pivot, &arr[j])) j--;
      if (i >= j) break;
      TmpFeat t = arr[i]; arr[i] = arr[j]; arr[j] = t;
      i++; j--;
    }
    int left = j + 1, right = n - left;
    if (left < right) {
      sort_feats(arr, left);
      arr += left;
      n = right;
    } else {
      sort_feats(arr + left, right);
      n = left;
    }
  }
  for (int i = 1; i < n; ++i) {
    TmpFeat key = arr[i];
    int j = i - 1;
    while (j >= 0 && feat_lt(&key, &arr[j])) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
}

#if WAYMAX_HAVE_X86_SIMD
__attribute__((target("avx2")))
static float min_dist2_avx2(const float *px, const float *py, int cnt, float sx, float sy) {
  __m256 vsx = _mm256_set1_ps(sx);
  __m256 vsy = _mm256_set1_ps(sy);
  __m256 vmin = _mm256_set1_ps(INFINITY);
  int k = 0;
  for (; k + 8 <= cnt; k += 8) {
    __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(px + k), vsx);
    __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(py + k), vsy);
    __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    /* x86 vminps(a, b) = (a < b) ? a : b -> passing d2 first preserves vmin on NaN! */
    vmin = _mm256_min_ps(d2, vmin);
  }
  float tmp[8];
  _mm256_storeu_ps(tmp, vmin);
  float md2 = INFINITY;
  for (int j = 0; j < 8; ++j) {
    if (tmp[j] < md2) md2 = tmp[j];
  }
  for (; k < cnt; ++k) {
    float dx = px[k] - sx, dy = py[k] - sy;
    float d2 = dx * dx + dy * dy;
    if (d2 < md2) md2 = d2;
  }
  return md2;
}
#endif

static inline float min_dist2_pts(const float *px, const float *py, int cnt, float sx, float sy) {
#if WAYMAX_HAVE_X86_SIMD
  if (g_scen_has_avx2 && cnt >= 16) {
    return min_dist2_avx2(px, py, cnt, sx, sy);
  }
#endif
  float md2 = INFINITY;
  for (int k = 0; k < cnt; ++k) {
    float dx = px[k] - sx, dy = py[k] - sy;
    float d2 = dx * dx + dy * dy;
    if (d2 < md2) md2 = d2;
  }
  return md2;
}

/* Shared core protobuf parser populating WorkerScratch. */
typedef struct {
  int n_tracks;
  int n_feats;
  int n_pts;
  int n_tl;
  int sdc_idx;
  int cur_t;
  int n_ooi;
  int32_t *ooi_ids;
  int32_t ts_us[MAX_T];
  char sid[64];
  int32_t *chosen;
  int n_chosen;
} ParsedMeta;

static void parse_scenario_to_scratch(
    const uint8_t *buf, size_t len,
    int max_obj, int max_tl,
    WorkerScratch *ws, ParsedMeta *pm) {
  int eff_max_tl = (max_tl > 0) ? max_tl : 0;
  if (eff_max_tl > ws->tl_cap) {
    if (scratch_ensure_tl(ws, eff_max_tl) != 0) eff_max_tl = ws->tl_cap;
  }
  TmpTrack *tracks = ws->tracks;
  TmpFeat *feats = ws->feats;
  float *pts_x = ws->pts_x;
  float *pts_y = ws->pts_y;
  float *pts_z = ws->pts_z;
  TmpTL *tls = ws->tls;
  uint8_t *ttp_flag = ws->ttp_flag;

  if (eff_max_tl > 0) {
    memset(tls, 0, sizeof(TmpTL) * (size_t)eff_max_tl);
  }

  int n_tracks = 0, n_feats = 0, n_pts = 0, n_tl = 0, n_ts = 0, tl_t = 0;
  int sdc_idx = 0, cur_t = 10, n_ooi = 0;
  int max_ttp_set = 0;
  int have_pre_sdc = 0;
  int all_feats_used_pre_sdc = 1;
  int pre_sdc_idx = -1;
  float pre_sdc_x0 = 0.0f, pre_sdc_y0 = 0.0f;
  for (int t = 0; t < MAX_T; ++t) pm->ts_us[t] = t * 100000;
  memset(pm->sid, 0, 64);

  size_t pos = 0;
  while (pos < len) {
    uint64_t tag = read_varint(buf, len, &pos);
    uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
    if (fn == 8 && wt == 2) {
      /* Hot path (72.7% of bytes): MapFeature — fuse min_dist2 on the fly! */
      if (!have_pre_sdc && n_tracks > 0) {
        int si = (sdc_idx >= 0 && sdc_idx < n_tracks) ? sdc_idx : 0;
        int ct = (cur_t >= 0 && cur_t < MAX_T) ? cur_t : 10;
        pre_sdc_idx = si;
        if (tracks[si].valid[ct]) {
          pre_sdc_x0 = tracks[si].x[ct];
          pre_sdc_y0 = tracks[si].y[ct];
        } else {
          pre_sdc_x0 = 0.0f; pre_sdc_y0 = 0.0f;
          for (int t = 0; t < MAX_T; ++t) {
            if (tracks[si].valid[t]) {
              pre_sdc_x0 = tracks[si].x[t];
              pre_sdc_y0 = tracks[si].y[t];
              break;
            }
          }
        }
        have_pre_sdc = 1;
      }
      if (!have_pre_sdc) {
        all_feats_used_pre_sdc = 0;
      }
      const float sx_pre = pre_sdc_x0, sy_pre = pre_sdc_y0;
      float f_md2 = INFINITY;

      uint64_t ln = read_varint(buf, len, &pos);
      size_t sub_end = safe_sub_end(pos, ln, len);
      int32_t fid = -1, wm_type = -1;
      int pt_start = n_pts;
      size_t sp = pos;
      while (sp < sub_end) {
        uint64_t stag = read_varint(buf, sub_end, &sp);
        uint32_t sfn = (uint32_t)(stag >> 3), swt = (uint32_t)(stag & 7u);
        if (sfn == 1 && swt == 0) {
          fid = (int32_t)(read_varint(buf, sub_end, &sp) & 0x7FFFFFFFu);
        } else if ((sfn == 3 || sfn == 4 || sfn == 5 || sfn == 7 ||
                    sfn == 8 || sfn == 9 || sfn == 10) && swt == 2) {
          uint64_t mln = read_varint(buf, sub_end, &sp);
          size_t mend = safe_sub_end(sp, mln, sub_end);
          size_t mp = sp;
          int subtype = 0;
          if (sfn == 7) wm_type = 17;
          else if (sfn == 8) wm_type = 18;
          else if (sfn == 9) wm_type = 19;
          else if (sfn == 10) wm_type = 20;
          uint8_t expected_pt_tag = (sfn == 3) ? 0x42u
              : ((sfn == 4 || sfn == 5 || sfn == 7) ? 0x12u : 0x0Au);
          while (mp < mend) {
            /* Ensure room for fast 29-byte stride loop if near pts_cap. */
            if (ws->pts_cap - n_pts < 2) {
              if (scratch_ensure_pts(ws, n_pts + 64) == 0) {
                pts_x = ws->pts_x; pts_y = ws->pts_y; pts_z = ws->pts_z;
              }
            }
            /* Ultra-fast contiguous 29-byte MapPoint stride loop (2x unrolled) + fused min_dist2. */
            const uint8_t *p = buf + mp;
            const uint8_t *pend = buf + mend;
            float *px = pts_x + n_pts;
            float *py = pts_y + n_pts;
            float *pz = pts_z + n_pts;
            int rem_pts = ws->pts_cap - n_pts;
            while (p + 58 <= pend && rem_pts >= 2 &&
                   p[0] == expected_pt_tag && p[1] == 27u &&
                   p[2] == 0x09u && p[11] == 0x11u && p[20] == 0x19u &&
                   p[29] == expected_pt_tag && p[30] == 27u &&
                   p[31] == 0x09u && p[40] == 0x11u && p[49] == 0x19u) {
              float x0 = (float)read_f64(p + 3);
              float y0 = (float)read_f64(p + 12);
              float z0 = (float)read_f64(p + 21);
              float x1 = (float)read_f64(p + 32);
              float y1 = (float)read_f64(p + 41);
              float z1 = (float)read_f64(p + 50);
              px[0] = x0; py[0] = y0; pz[0] = z0;
              px[1] = x1; py[1] = y1; pz[1] = z1;
              float dx0 = x0 - sx_pre, dy0 = y0 - sy_pre;
              float d20 = dx0 * dx0 + dy0 * dy0;
              if (d20 < f_md2) f_md2 = d20;
              float dx1 = x1 - sx_pre, dy1 = y1 - sy_pre;
              float d21 = dx1 * dx1 + dy1 * dy1;
              if (d21 < f_md2) f_md2 = d21;
              px += 2; py += 2; pz += 2;
              p += 58;
              rem_pts -= 2;
            }
            while (p + 29 <= pend && rem_pts >= 1 &&
                   p[0] == expected_pt_tag && p[1] == 27u &&
                   p[2] == 0x09u && p[11] == 0x11u && p[20] == 0x19u) {
              float x0 = (float)read_f64(p + 3);
              float y0 = (float)read_f64(p + 12);
              float z0 = (float)read_f64(p + 21);
              *px++ = x0; *py++ = y0; *pz++ = z0;
              float dx0 = x0 - sx_pre, dy0 = y0 - sy_pre;
              float d20 = dx0 * dx0 + dy0 * dy0;
              if (d20 < f_md2) f_md2 = d20;
              p += 29;
              rem_pts--;
            }
            n_pts = (int)(px - pts_x);
            mp = (size_t)(p - buf);
            if (mp >= mend) break;
            if (rem_pts == 0 && scratch_ensure_pts(ws, n_pts + 64) == 0) {
              pts_x = ws->pts_x; pts_y = ws->pts_y; pts_z = ws->pts_z;
              continue;
            }
            uint64_t mtag = read_varint(buf, mend, &mp);
            uint32_t mfn = (uint32_t)(mtag >> 3), mwt = (uint32_t)(mtag & 7u);
            int is_pt = 0;
            if (sfn == 3 && mfn == 2 && mwt == 0) subtype = (int)read_varint(buf, mend, &mp);
            else if (sfn == 3 && mfn == 8 && mwt == 2) is_pt = 1;
            else if ((sfn == 4 || sfn == 5) && mfn == 1 && mwt == 0) subtype = (int)read_varint(buf, mend, &mp);
            else if ((sfn == 4 || sfn == 5) && mfn == 2 && mwt == 2) is_pt = 1;
            else if (sfn == 7 && mfn == 2 && mwt == 2) is_pt = 1;
            else if ((sfn == 8 || sfn == 9 || sfn == 10) && mfn == 1 && mwt == 2) is_pt = 1;
            else skip_field(buf, mend, &mp, mwt);
            if (is_pt) {
              uint64_t pln = read_varint(buf, mend, &mp);
              if (pln <= (uint64_t)(mend - mp)) {
                if (n_pts >= ws->pts_cap && scratch_ensure_pts(ws, n_pts + 1) == 0) {
                  pts_x = ws->pts_x; pts_y = ws->pts_y; pts_z = ws->pts_z;
                }
                if (n_pts < ws->pts_cap) {
                  float x0, y0, z0;
                  decode_map_point(buf + mp, (size_t)pln, &x0, &y0, &z0);
                  pts_x[n_pts] = x0; pts_y[n_pts] = y0; pts_z[n_pts] = z0;
                  float dx0 = x0 - sx_pre, dy0 = y0 - sy_pre;
                  float d20 = dx0 * dx0 + dy0 * dy0;
                  if (d20 < f_md2) f_md2 = d20;
                  n_pts++;
                }
              }
              mp = safe_sub_end(mp, pln, mend);
            }
          }
          if (sfn == 3) wm_type = (subtype >= 0 && subtype <= 3) ? subtype : 2;
          else if (sfn == 4) wm_type = 5 + ((subtype >= 0 && subtype <= 8) ? subtype : 0);
          else if (sfn == 5) wm_type = 14 + ((subtype >= 0 && subtype <= 2) ? subtype : 1);
          sp = mend;
        } else {
          skip_field(buf, sub_end, &sp, swt);
        }
      }
      if (wm_type >= 0 && n_pts > pt_start) {
        if (n_feats >= ws->feats_cap && scratch_ensure_feats(ws, n_feats + 1) == 0) {
          feats = ws->feats;
        }
        if (n_feats < ws->feats_cap) {
          TmpFeat *f = &feats[n_feats++];
          f->id = fid;
          f->wm_type = wm_type;
          f->pt_off = pt_start;
          f->pt_cnt = n_pts - pt_start;
          f->priority = (wm_type == 15 || wm_type == 16) ? 0
              : ((wm_type >= 1 && wm_type <= 3) ? 1 : 2);
          f->min_dist2 = f_md2;
        }
      }
      pos = sub_end;
    } else if (fn == 2 && wt == 2) {
      /* Hot path (24.9% of bytes): Track */
      uint64_t ln = read_varint(buf, len, &pos);
      if (ln <= (uint64_t)(len - pos)) {
        if (n_tracks >= ws->tracks_cap && scratch_ensure_tracks(ws, n_tracks + 1, max_ttp_set) == 0) {
          tracks = ws->tracks;
          ttp_flag = ws->ttp_flag;
        }
        if (n_tracks < ws->tracks_cap) {
          decode_track(buf + pos, (size_t)ln, &tracks[n_tracks++]);
        }
      }
      pos = safe_sub_end(pos, ln, len);
    } else if (fn == 7 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      size_t sub_end = safe_sub_end(pos, ln, len);
      if (tl_t < MAX_T) {
        size_t sp = pos;
        while (sp < sub_end) {
          uint64_t stag = read_varint(buf, sub_end, &sp);
          uint32_t sfn = (uint32_t)(stag >> 3), swt = (uint32_t)(stag & 7u);
          if (sfn == 1 && swt == 2) {
            uint64_t lln = read_varint(buf, sub_end, &sp);
            size_t lend = safe_sub_end(sp, lln, sub_end);
            int32_t lid = -1, st = 0;
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            size_t lp = sp;
            while (lp < lend) {
              uint64_t ltag = read_varint(buf, lend, &lp);
              uint32_t lfn = (uint32_t)(ltag >> 3), lwt = (uint32_t)(ltag & 7u);
              if (lfn == 1 && lwt == 0) lid = (int32_t)(read_varint(buf, lend, &lp) & 0x7FFFFFFFu);
              else if (lfn == 2 && lwt == 0) st = (int32_t)read_varint(buf, lend, &lp);
              else if (lfn == 3 && lwt == 2) {
                uint64_t pln = read_varint(buf, lend, &lp);
                if (pln <= (uint64_t)(lend - lp)) decode_map_point(buf + lp, (size_t)pln, &sx, &sy, &sz);
                lp = safe_sub_end(lp, pln, lend);
              } else skip_field(buf, lend, &lp, lwt);
            }
            if (lid >= 0) {
              int slot = -1;
              for (int k = 0; k < n_tl; ++k) {
                if (tls[k].lane_id == lid) { slot = k; break; }
              }
              if (slot < 0 && n_tl < eff_max_tl) {
                slot = n_tl++;
                tls[slot].lane_id = lid;
              }
              if (slot >= 0) {
                tls[slot].x[tl_t] = sx; tls[slot].y[tl_t] = sy; tls[slot].z[tl_t] = sz;
                tls[slot].state[tl_t] = st; tls[slot].valid[tl_t] = 1;
              }
            }
            sp = lend;
          } else skip_field(buf, sub_end, &sp, swt);
        }
      }
      tl_t++;
      pos = sub_end;
    } else if (fn == 1 && wt == 1 && len - pos >= 8) {
      if (n_ts < MAX_T) pm->ts_us[n_ts++] = ts_sec_to_i32_us(read_f64(buf + pos));
      pos += 8;
    } else if (fn == 1 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      size_t sub_end = safe_sub_end(pos, ln, len);
      while (sub_end - pos >= 8) {
        if (n_ts < MAX_T) pm->ts_us[n_ts++] = ts_sec_to_i32_us(read_f64(buf + pos));
        pos += 8;
      }
      pos = sub_end;
    } else if (fn == 4 && wt == 0) {
      int32_t oid = (int32_t)(read_varint(buf, len, &pos) & 0x7FFFFFFFu);
      if (n_ooi >= ws->ooi_cap) (void)scratch_ensure_ooi(ws, n_ooi + 1);
      if (n_ooi < ws->ooi_cap) ws->ooi_ids[n_ooi++] = oid;
    } else if (fn == 4 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      size_t end_sub = safe_sub_end(pos, ln, len);
      while (pos < end_sub) {
        int32_t oid = (int32_t)(read_varint(buf, end_sub, &pos) & 0x7FFFFFFFu);
        if (n_ooi >= ws->ooi_cap) (void)scratch_ensure_ooi(ws, n_ooi + 1);
        if (n_ooi < ws->ooi_cap) ws->ooi_ids[n_ooi++] = oid;
      }
    } else if (fn == 5 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      if (ln <= (uint64_t)(len - pos)) {
        size_t cp = (size_t)ln < 63 ? (size_t)ln : 63;
        memcpy(pm->sid, buf + pos, cp);
        pm->sid[cp] = '\0';
      }
      pos = safe_sub_end(pos, ln, len);
    } else if (fn == 6 && wt == 0) {
      sdc_idx = (int)read_varint(buf, len, &pos);
    } else if (fn == 10 && wt == 0) {
      cur_t = (int)read_varint(buf, len, &pos);
    } else if (fn == 11 && wt == 2) {
      uint64_t ln = read_varint(buf, len, &pos);
      size_t sub_end = safe_sub_end(pos, ln, len);
      size_t sp = pos;
      if (max_ttp_set == 0) {
        memset(ttp_flag, 0, (size_t)ws->tracks_cap);
        max_ttp_set = 1;
      }
      while (sp < sub_end) {
        uint64_t stag = read_varint(buf, sub_end, &sp);
        uint32_t sfn = (uint32_t)(stag >> 3), swt = (uint32_t)(stag & 7u);
        if (sfn == 1 && swt == 0) {
          uint64_t ti_u = read_varint(buf, sub_end, &sp);
          if (ti_u < (1ULL << 26)) {
            int ti = (int)ti_u;
            if (ti >= ws->tracks_cap && scratch_ensure_tracks(ws, ti + 1, 1) == 0) {
              tracks = ws->tracks;
              ttp_flag = ws->ttp_flag;
            }
            if (ti >= 0 && ti < ws->tracks_cap) ttp_flag[ti] = 1;
          }
        } else skip_field(buf, sub_end, &sp, swt);
      }
      pos = sub_end;
    } else {
      skip_field(buf, len, &pos, wt);
    }
  }
  if (max_ttp_set == 0 && n_tracks > 0) {
    memset(ttp_flag, 0, (size_t)n_tracks);
  }

  if (sdc_idx < 0 || sdc_idx >= n_tracks) sdc_idx = 0;
  if (cur_t < 0 || cur_t >= MAX_T) cur_t = 10;
  float sdc_x0 = (n_tracks > 0 && tracks[sdc_idx].valid[cur_t]) ? tracks[sdc_idx].x[cur_t] : 0.0f;
  float sdc_y0 = (n_tracks > 0 && tracks[sdc_idx].valid[cur_t]) ? tracks[sdc_idx].y[cur_t] : 0.0f;
  if (n_tracks > 0 && !tracks[sdc_idx].valid[cur_t]) {
    for (int t = 0; t < MAX_T; ++t) {
      if (tracks[sdc_idx].valid[t]) { sdc_x0 = tracks[sdc_idx].x[t]; sdc_y0 = tracks[sdc_idx].y[t]; break; }
    }
  }

  int eff_max_obj = (max_obj > 0) ? max_obj : 0;
  if (eff_max_obj > ws->tracks_cap) eff_max_obj = ws->tracks_cap;
  pm->chosen = ws->chosen;
  pm->ooi_ids = ws->ooi_ids;
  int n_chosen = 0;
  if (eff_max_obj <= 0) {
    n_chosen = 0;
  } else if (n_tracks <= eff_max_obj) {
    for (int i = 0; i < n_tracks; ++i) pm->chosen[n_chosen++] = i;
  } else {
    pm->chosen[n_chosen++] = sdc_idx;
    IdxDist *ord = ws->ord;
    int n_ord = 0;
    for (int i = 0; i < n_tracks; ++i) {
      if (i == sdc_idx) continue;
      float d2 = 1e18f;
      if (tracks[i].valid[cur_t]) {
        float dx = tracks[i].x[cur_t] - sdc_x0, dy = tracks[i].y[cur_t] - sdc_y0;
        d2 = dx * dx + dy * dy;
      } else if (tracks[i].any_valid) {
        for (int t = 0; t < MAX_T; ++t) {
          if (tracks[i].valid[t]) {
            float dx = tracks[i].x[t] - sdc_x0, dy = tracks[i].y[t] - sdc_y0;
            d2 = 1e8f + dx * dx + dy * dy;
            break;
          }
        }
      }
      ord[n_ord].idx = i;
      ord[n_ord].dist2 = d2;
      n_ord++;
    }
    sort_idx_dist(ord, n_ord);
    for (int k = 0; k < n_ord && n_chosen < eff_max_obj; ++k) {
      pm->chosen[n_chosen++] = ord[k].idx;
    }
  }

  /* Recompute min_dist2 if any feature preceded tracks or SDC coords changed. */
  if (!all_feats_used_pre_sdc || !have_pre_sdc || pre_sdc_idx != sdc_idx ||
      pre_sdc_x0 != sdc_x0 || pre_sdc_y0 != sdc_y0) {
    for (int i = 0; i < n_feats; ++i) {
      int off = feats[i].pt_off, cnt = feats[i].pt_cnt;
      feats[i].min_dist2 = min_dist2_pts(pts_x + off, pts_y + off, cnt, sdc_x0, sdc_y0);
    }
  }
  sort_feats(feats, n_feats);

  pm->n_tracks = n_tracks;
  pm->n_feats = n_feats;
  pm->n_pts = n_pts;
  pm->n_tl = n_tl;
  pm->sdc_idx = sdc_idx;
  pm->cur_t = cur_t;
  pm->n_ooi = n_ooi;
  pm->n_chosen = n_chosen;
}

/* Single-phase lock-free direct pack from WorkerScratch straight into pinned GPU slabs! */
static inline int64_t atomic_bump_i64(int64_t *ptr, int64_t delta) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_fetch_add(ptr, delta, __ATOMIC_RELAXED);
#else
  int64_t v = *ptr;
  *ptr += delta;
  return v;
#endif
}

static inline int rg_step_and_written(int cnt, int rem, int *out_step) {
  int step = 1;
  if (cnt > rem) {
    if (rem < 2) { *out_step = 1; return 0; }
    step = (cnt + rem - 1) / rem;
  }
  int w = (cnt + step - 1) / step;
  if (w > rem) w = rem;
  *out_step = step;
  return w;
}

static inline uint8_t track_ooi_flag(const ParsedMeta *pm, int32_t track_id) {
  for (int k = 0; k < pm->n_ooi; ++k) {
    if (pm->ooi_ids[k] == track_id) return 1;
  }
  return 0;
}

static int decode_one_to_slab_direct(
    const uint8_t *buf, size_t len,
    int b, int eff_B,
    int max_obj, int max_rg, int max_tl, int num_paths, int pts_per_path,
    WorkerScratch *ws, char *out_sid,
    float *slab_f32, int32_t *slab_i32, uint8_t *slab_u8,
    int64_t cap_f32, int64_t cap_i32, int64_t cap_u8,
    int64_t *cur_f32, int64_t *cur_i32, int64_t *cur_u8,
    int *overflow_flag) {
  ParsedMeta pm;
  parse_scenario_to_scratch(buf, len, max_obj, max_tl, ws, &pm);
  memcpy(out_sid, pm.sid, 64);

  int n_chosen = pm.n_chosen;
  int n_feats = pm.n_feats;
  int n_tl = pm.n_tl;
  TmpTrack *tracks = ws->tracks;
  TmpFeat *feats = ws->feats;
  float *pts_x = ws->pts_x;
  float *pts_y = ws->pts_y;
  float *pts_z = ws->pts_z;
  TmpTL *tls = ws->tls;

  /* Count exact roadgraph features/points and lane paths/points.
   * Must match the packing loop and decode_one_to_dense stop condition identically
   * so i_rf_hdr/u_rg_type/f_rg_* never retain uninitialized trailing slots. */
  int rg_cur = 0, rg_fc = 0;
  for (int i = 0; i < n_feats && rg_cur < max_rg; ++i) {
    if (feats[i].pt_cnt <= 0) continue;
    int step = 1, written = rg_step_and_written(feats[i].pt_cnt, max_rg - rg_cur, &step);
    if (written == 0) break;
    rg_cur += written;
    rg_fc++;
  }

  int pp_fc = 0, pp_pc = 0;
  if (pm.n_tracks > 0 && num_paths > 1 && pts_per_path > 0) {
    int p_idx = 1;
    for (int i = 0; i < n_feats && p_idx < num_paths; ++i) {
      if (feats[i].wm_type < 1 || feats[i].wm_type > 3 || feats[i].pt_cnt < 2) continue;
      int n_cp = feats[i].pt_cnt < pts_per_path ? feats[i].pt_cnt : pts_per_path;
      pp_pc += n_cp;
      pp_fc++;
      p_idx++;
    }
  }

  /* Atomically reserve contiguous slice inside the 3 pinned slabs. */
  int64_t need_f32 = (int64_t)n_chosen * (6 * MAX_T + 3) +
                     (int64_t)rg_cur * 3 +
                     (int64_t)n_tl * (3 * MAX_T) +
                     (int64_t)pp_pc * 3;
  int64_t need_i32 = (int64_t)n_chosen * 2 +
                     (int64_t)rg_fc * 4 +
                     (int64_t)n_tl * (MAX_T + 1) +
                     (int64_t)pp_fc * 4;
  int64_t need_u8 = (int64_t)n_chosen * (MAX_T + 1) +
                    (int64_t)rg_fc +
                    (int64_t)n_tl * MAX_T;

  int64_t f0 = atomic_bump_i64(cur_f32, need_f32);
  int64_t i0 = atomic_bump_i64(cur_i32, need_i32);
  int64_t u0 = atomic_bump_i64(cur_u8, need_u8);

  if (f0 + need_f32 > cap_f32 || i0 + need_i32 > cap_i32 || u0 + need_u8 > cap_u8 ||
      f0 > INT32_MAX || i0 > INT32_MAX || u0 > INT32_MAX) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(overflow_flag, 1, __ATOMIC_RELAXED);
#else
    *overflow_flag = 1;
#endif
    return 0;
  }

  /* Write per-scenario header & timestamps. */
  int32_t *i_scen_hdr = slab_i32 + 16;
  int32_t *i_ts = i_scen_hdr + (size_t)eff_B * 16;
  memcpy(i_ts + (size_t)b * MAX_T, pm.ts_us, MAX_T * sizeof(int32_t));

  /* 1) Tracks directly into slab_f32/i32/u8 */
  float *f_tr_traj = slab_f32 + f0;
  float *f_tr_lwh = f_tr_traj + (size_t)n_chosen * 6 * MAX_T;
  int32_t *i_tr_id = slab_i32 + i0;
  int32_t *i_tr_type = i_tr_id + n_chosen;
  uint8_t *u_tr_valid = slab_u8 + u0;
  uint8_t *u_tr_flags = u_tr_valid + (size_t)n_chosen * MAX_T;

  int32_t sdc_slot = -1;
  for (int slot = 0; slot < n_chosen; ++slot) {
    int ti = pm.chosen[slot];
    TmpTrack *tr = &tracks[ti];
    int is_sdc = (ti == pm.sdc_idx);
    if (is_sdc) sdc_slot = slot;
    i_tr_id[slot] = tr->track_id;
    i_tr_type[slot] = tr->obj_type;
    u_tr_flags[slot] = (uint8_t)((is_sdc ? 1u : 0u) |
                                 (ws->ttp_flag[ti] ? 2u : 0u) |
                                 (tr->any_valid ? 4u : 0u) |
                                 (track_ooi_flag(&pm, tr->track_id) ? 8u : 0u));
    if (tr->cnt_v > 0) {
      float inv_c = (float)tr->cnt_v;
      f_tr_lwh[slot * 3 + 0] = tr->sum_l / inv_c;
      f_tr_lwh[slot * 3 + 1] = tr->sum_w / inv_c;
      f_tr_lwh[slot * 3 + 2] = tr->sum_h / inv_c;
    } else {
      f_tr_lwh[slot * 3 + 0] = 0.0f;
      f_tr_lwh[slot * 3 + 1] = 0.0f;
      f_tr_lwh[slot * 3 + 2] = 0.0f;
    }
    float *dst6 = f_tr_traj + (size_t)slot * 6 * MAX_T;
    memcpy(dst6 + 0 * MAX_T, tr->x, MAX_T * sizeof(float));
    memcpy(dst6 + 1 * MAX_T, tr->y, MAX_T * sizeof(float));
    memcpy(dst6 + 2 * MAX_T, tr->z, MAX_T * sizeof(float));
    memcpy(dst6 + 3 * MAX_T, tr->vx, MAX_T * sizeof(float));
    memcpy(dst6 + 4 * MAX_T, tr->vy, MAX_T * sizeof(float));
    memcpy(dst6 + 5 * MAX_T, tr->yaw, MAX_T * sizeof(float));
    memcpy(u_tr_valid + (size_t)slot * MAX_T, tr->valid, MAX_T);
  }

  /* 2) Roadgraph features & points directly into slabs */
  float *f_rg_x = f_tr_lwh + (size_t)n_chosen * 3;
  float *f_rg_y = f_rg_x + rg_cur;
  float *f_rg_z = f_rg_y + rg_cur;
  int32_t *i_rf_hdr = i_tr_type + n_chosen;
  uint8_t *u_rg_type = u_tr_flags + n_chosen;

  int out_pt = 0, out_f = 0;
  for (int i = 0; i < n_feats && out_pt < max_rg; ++i) {
    if (feats[i].pt_cnt <= 0) continue;
    int off = feats[i].pt_off, cnt = feats[i].pt_cnt, rem = max_rg - out_pt, step = 1;
    int written = rg_step_and_written(cnt, rem, &step);
    if (written == 0) break;
    int base = out_pt;
    if (step == 1) {
      memcpy(f_rg_x + out_pt, pts_x + off, (size_t)written * sizeof(float));
      memcpy(f_rg_y + out_pt, pts_y + off, (size_t)written * sizeof(float));
      memcpy(f_rg_z + out_pt, pts_z + off, (size_t)written * sizeof(float));
      out_pt += written;
    } else {
      for (int k = 0; k < cnt && out_pt < max_rg; k += step, ++out_pt) {
        f_rg_x[out_pt] = pts_x[off + k];
        f_rg_y[out_pt] = pts_y[off + k];
        f_rg_z[out_pt] = pts_z[off + k];
      }
    }
    if (written > 0) {
      int32_t *fh = i_rf_hdr + (size_t)out_f * 4;
      fh[0] = base;
      fh[1] = base;
      fh[2] = written;
      fh[3] = feats[i].id;
      u_rg_type[out_f] = (uint8_t)feats[i].wm_type;
      out_f++;
    }
  }

  /* 3) Active traffic lights directly into slabs */
  float *f_tl_xyz = f_rg_z + rg_cur;
  int32_t *i_tl_state = i_rf_hdr + (size_t)rg_fc * 4;
  int32_t *i_tl_id = i_tl_state + (size_t)n_tl * MAX_T;
  uint8_t *u_tl_valid = u_rg_type + rg_fc;

  for (int i = 0; i < n_tl; ++i) {
    float *d3 = f_tl_xyz + (size_t)i * 3 * MAX_T;
    memcpy(d3 + 0 * MAX_T, tls[i].x, MAX_T * sizeof(float));
    memcpy(d3 + 1 * MAX_T, tls[i].y, MAX_T * sizeof(float));
    memcpy(d3 + 2 * MAX_T, tls[i].z, MAX_T * sizeof(float));
    memcpy(i_tl_state + (size_t)i * MAX_T, tls[i].state, MAX_T * sizeof(int32_t));
    i_tl_id[i] = tls[i].lane_id;
    memcpy(u_tl_valid + (size_t)i * MAX_T, tls[i].valid, MAX_T);
  }

  /* 4) Non-SDC lane paths directly into slabs */
  if (pp_fc > 0) {
    float *f_pp_x = f_tl_xyz + (size_t)n_tl * 3 * MAX_T;
    float *f_pp_y = f_pp_x + pp_pc;
    float *f_pp_z = f_pp_y + pp_pc;
    int32_t *i_pf_hdr = i_tl_id + n_tl;
    int p_idx = 1, p_f = 0, p_pt = 0;
    for (int i = 0; i < n_feats && p_idx < num_paths; ++i) {
      if (feats[i].wm_type < 1 || feats[i].wm_type > 3 || feats[i].pt_cnt < 2) continue;
      int off = feats[i].pt_off;
      int n_cp = feats[i].pt_cnt < pts_per_path ? feats[i].pt_cnt : pts_per_path;
      int32_t *ph = i_pf_hdr + (size_t)p_f * 4;
      ph[0] = p_idx;
      ph[1] = p_pt;
      ph[2] = n_cp;
      ph[3] = feats[i].id;
      memcpy(f_pp_x + p_pt, pts_x + off, (size_t)n_cp * sizeof(float));
      memcpy(f_pp_y + p_pt, pts_y + off, (size_t)n_cp * sizeof(float));
      memcpy(f_pp_z + p_pt, pts_z + off, (size_t)n_cp * sizeof(float));
      p_pt += n_cp;
      p_f++;
      p_idx++;
    }
  }

  int32_t *sh = i_scen_hdr + (size_t)b * 16;
  sh[0] = (int32_t)f0;
  sh[1] = (int32_t)i0;
  sh[2] = (int32_t)u0;
  sh[3] = n_chosen;
  sh[4] = sdc_slot;
  sh[5] = rg_fc;
  sh[6] = rg_cur;
  sh[7] = n_tl;
  sh[8] = pp_fc;
  sh[9] = pp_pc;
  sh[10] = 0; sh[11] = 0; sh[12] = 0; sh[13] = 0; sh[14] = 0; sh[15] = 0;
  return 0;
}

/* Decode one scenario directly into dense SoA output slot (CPU / fallback path). */
static void decode_one_to_dense(
    const uint8_t *buf, size_t len,
    int max_obj, int max_rg, int max_tl, int num_paths, int pts_per_path,
    WorkerScratch *ws, char *out_sid,
    float *o_x, float *o_y, float *o_z,
    float *o_vx, float *o_vy, float *o_yaw,
    float *o_len, float *o_wid, float *o_hgt,
    uint8_t *o_valid, int32_t *o_ts,
    int32_t *m_ids, int32_t *m_types,
    uint8_t *m_is_sdc, uint8_t *m_is_modeled, uint8_t *m_is_valid, uint8_t *m_ooi,
    float *rg_x, float *rg_y, float *rg_z,
    float *rg_dx, float *rg_dy, float *rg_dz,
    int32_t *rg_type, int32_t *rg_id, uint8_t *rg_valid,
    float *tl_x, float *tl_y, float *tl_z,
    int32_t *tl_state, int32_t *tl_id, uint8_t *tl_valid,
    float *p_x, float *p_y, float *p_z,
    int32_t *p_id, uint8_t *p_valid, float *p_arc, uint8_t *p_on_route) {
  ParsedMeta pm;
  parse_scenario_to_scratch(buf, len, max_obj, max_tl, ws, &pm);
  memcpy(out_sid, pm.sid, 64);

  TmpTrack *tracks = ws->tracks;
  TmpFeat *feats = ws->feats;
  float *pts_x = ws->pts_x, *pts_y = ws->pts_y, *pts_z = ws->pts_z;
  TmpTL *tls = ws->tls;

  for (int slot = 0; slot < pm.n_chosen; ++slot) {
    int ti = pm.chosen[slot];
    TmpTrack *tr = &tracks[ti];
    m_ids[slot] = tr->track_id;
    m_types[slot] = tr->obj_type;
    m_is_sdc[slot] = (uint8_t)(ti == pm.sdc_idx);
    m_is_modeled[slot] = ws->ttp_flag[ti];
    m_is_valid[slot] = tr->any_valid;
    m_ooi[slot] = track_ooi_flag(&pm, tr->track_id);
    float ml = tr->cnt_v > 0 ? tr->sum_l / (float)tr->cnt_v : 0.0f;
    float mw = tr->cnt_v > 0 ? tr->sum_w / (float)tr->cnt_v : 0.0f;
    float mh = tr->cnt_v > 0 ? tr->sum_h / (float)tr->cnt_v : 0.0f;
    size_t row = (size_t)slot * MAX_T;
    memcpy(o_x + row, tr->x, MAX_T * sizeof(float));
    memcpy(o_y + row, tr->y, MAX_T * sizeof(float));
    memcpy(o_z + row, tr->z, MAX_T * sizeof(float));
    memcpy(o_vx + row, tr->vx, MAX_T * sizeof(float));
    memcpy(o_vy + row, tr->vy, MAX_T * sizeof(float));
    memcpy(o_yaw + row, tr->yaw, MAX_T * sizeof(float));
    memcpy(o_valid + row, tr->valid, MAX_T);
    memcpy(o_ts + row, pm.ts_us, MAX_T * sizeof(int32_t));
    for (int t = 0; t < MAX_T; ++t) {
      o_len[row + t] = ml; o_wid[row + t] = mw; o_hgt[row + t] = mh;
    }
  }
  for (int i = pm.n_chosen; i < max_obj; ++i) {
    m_ids[i] = -1; m_types[i] = 0;
    m_is_sdc[i] = 0; m_is_modeled[i] = 0; m_is_valid[i] = 0; m_ooi[i] = 0;
    size_t row = (size_t)i * MAX_T;
    for (int t = 0; t < MAX_T; ++t) {
      o_x[row + t] = -1.0f; o_y[row + t] = -1.0f; o_z[row + t] = -1.0f;
      o_vx[row + t] = 0.0f; o_vy[row + t] = 0.0f; o_yaw[row + t] = 0.0f;
      o_len[row + t] = 0.0f; o_wid[row + t] = 0.0f; o_hgt[row + t] = 0.0f;
      o_valid[row + t] = 0;
    }
    memcpy(o_ts + row, pm.ts_us, MAX_T * sizeof(int32_t));
  }

  int rg_cur = 0;
  for (int i = 0; i < pm.n_feats && rg_cur < max_rg; ++i) {
    if (feats[i].pt_cnt <= 0) continue;
    int off = feats[i].pt_off, cnt = feats[i].pt_cnt, rem = max_rg - rg_cur, step = 1;
    int written = rg_step_and_written(cnt, rem, &step);
    if (written == 0) break;
    int base = rg_cur;
    int32_t ft = feats[i].wm_type, fid = feats[i].id;
    for (int k = 0; k < cnt && rg_cur < max_rg; k += step, ++rg_cur) {
      rg_x[rg_cur] = pts_x[off + k];
      rg_y[rg_cur] = pts_y[off + k];
      rg_z[rg_cur] = pts_z[off + k];
      rg_dx[rg_cur] = 0.0f; rg_dy[rg_cur] = 0.0f; rg_dz[rg_cur] = 0.0f;
      rg_type[rg_cur] = ft;
      rg_id[rg_cur] = fid;
      rg_valid[rg_cur] = 1;
    }
    if (written >= 2) {
      for (int k = 0; k < written - 1; ++k) {
        float dx = rg_x[base + k + 1] - rg_x[base + k];
        float dy = rg_y[base + k + 1] - rg_y[base + k];
        float dz = rg_z[base + k + 1] - rg_z[base + k];
        float nrm = sqrtf(dx * dx + dy * dy + dz * dz);
        if (nrm > 1e-6f) {
          rg_dx[base + k] = dx / nrm;
          rg_dy[base + k] = dy / nrm;
          rg_dz[base + k] = dz / nrm;
        }
      }
      rg_dx[base + written - 1] = rg_dx[base + written - 2];
      rg_dy[base + written - 1] = rg_dy[base + written - 2];
      rg_dz[base + written - 1] = rg_dz[base + written - 2];
    }
  }
  if (rg_cur < max_rg) {
    size_t tail = (size_t)(max_rg - rg_cur);
    memset(rg_x + rg_cur, 0, tail * sizeof(float));
    memset(rg_y + rg_cur, 0, tail * sizeof(float));
    memset(rg_z + rg_cur, 0, tail * sizeof(float));
    memset(rg_dx + rg_cur, 0, tail * sizeof(float));
    memset(rg_dy + rg_cur, 0, tail * sizeof(float));
    memset(rg_dz + rg_cur, 0, tail * sizeof(float));
    memset(rg_valid + rg_cur, 0, tail);
    for (int i = rg_cur; i < max_rg; ++i) {
      rg_type[i] = -1; rg_id[i] = -1;
    }
  }

  for (int i = 0; i < pm.n_tl && i < max_tl; ++i) {
    size_t row = (size_t)i * MAX_T;
    memcpy(tl_x + row, tls[i].x, MAX_T * sizeof(float));
    memcpy(tl_y + row, tls[i].y, MAX_T * sizeof(float));
    memcpy(tl_z + row, tls[i].z, MAX_T * sizeof(float));
    memcpy(tl_state + row, tls[i].state, MAX_T * sizeof(int32_t));
    memcpy(tl_valid + row, tls[i].valid, MAX_T);
    for (int t = 0; t < MAX_T; ++t) {
      tl_id[row + t] = tls[i].valid[t] ? tls[i].lane_id : -1;
    }
  }
  if (pm.n_tl < max_tl) {
    size_t off_tl = (size_t)pm.n_tl * MAX_T;
    size_t cnt_tl = (size_t)(max_tl - pm.n_tl) * MAX_T;
    memset(tl_x + off_tl, 0, cnt_tl * sizeof(float));
    memset(tl_y + off_tl, 0, cnt_tl * sizeof(float));
    memset(tl_z + off_tl, 0, cnt_tl * sizeof(float));
    memset(tl_state + off_tl, 0, cnt_tl * sizeof(int32_t));
    memset(tl_valid + off_tl, 0, cnt_tl);
    for (size_t k = 0; k < cnt_tl; ++k) tl_id[off_tl + k] = -1;
  }

  if (num_paths > 0 && pts_per_path > 0 && p_x != NULL) {
    size_t total_p = (size_t)num_paths * (size_t)pts_per_path;
    for (size_t k = 0; k < total_p; ++k) {
      p_x[k] = -1.0f; p_y[k] = -1.0f; p_z[k] = -1.0f;
      p_id[k] = -1; p_valid[k] = 0; p_arc[k] = -1.0f;
    }
    memset(p_on_route, 0, (size_t)num_paths);
    if (pm.n_tracks > 0) {
      TmpTrack *sdc = &tracks[pm.sdc_idx];
      int p_cur = 0;
      float arc = 0.0f;
      float px_prev = 0.0f, py_prev = 0.0f, pz_prev = 0.0f;
      int has_prev = 0;
      for (int t = 0; t < MAX_T && p_cur < pts_per_path; ++t) {
        if (!sdc->valid[t]) continue;
        float cx = sdc->x[t], cy = sdc->y[t], cz = sdc->z[t];
        if (has_prev) {
          float dx = cx - px_prev, dy = cy - py_prev, dz = cz - pz_prev;
          float seg = sqrtf(dx * dx + dy * dy);
          float raw_sub = ceilf(seg / 0.5f);
          int n_sub = (!(raw_sub >= 1.0f)) ? 1 : ((raw_sub >= 8.0f) ? 8 : (int)raw_sub);
          for (int s = 1; s <= n_sub && p_cur < pts_per_path; ++s) {
            float a = (float)s / (float)n_sub;
            arc += seg / (float)n_sub;
            p_x[p_cur] = px_prev + a * dx;
            p_y[p_cur] = py_prev + a * dy;
            p_z[p_cur] = pz_prev + a * dz;
            p_id[p_cur] = 1; p_valid[p_cur] = 1; p_arc[p_cur] = arc;
            p_cur++;
          }
        } else {
          p_x[p_cur] = cx; p_y[p_cur] = cy; p_z[p_cur] = cz;
          p_id[p_cur] = 1; p_valid[p_cur] = 1; p_arc[p_cur] = 0.0f;
          p_on_route[0] = 1;
          p_cur++;
          has_prev = 1;
        }
        px_prev = cx; py_prev = cy; pz_prev = cz;
      }
      int p_idx = 1;
      for (int i = 0; i < pm.n_feats && p_idx < num_paths; ++i) {
        if (feats[i].wm_type < 1 || feats[i].wm_type > 3 || feats[i].pt_cnt < 2) continue;
        int off = feats[i].pt_off, cnt = feats[i].pt_cnt;
        int n_cp = cnt < pts_per_path ? cnt : pts_per_path;
        float l_arc = 0.0f;
        size_t base_p = (size_t)p_idx * (size_t)pts_per_path;
        for (int k = 0; k < n_cp; ++k) {
          if (k > 0) {
            float dx = pts_x[off + k] - pts_x[off + k - 1];
            float dy = pts_y[off + k] - pts_y[off + k - 1];
            l_arc += sqrtf(dx * dx + dy * dy);
          }
          p_x[base_p + k] = pts_x[off + k];
          p_y[base_p + k] = pts_y[off + k];
          p_z[base_p + k] = pts_z[off + k];
          p_id[base_p + k] = feats[i].id;
          p_valid[base_p + k] = 1;
          p_arc[base_p + k] = l_arc;
        }
        p_idx++;
      }
    }
  }
}

/* ---------------- Persistent C Thread Pool + Zero-Fault pread Shard Reader ---------------- */

typedef struct {
  int fd;              /* POSIX fd (active during batch), -1 on non-POSIX */
  const uint8_t *ptr;  /* Non-POSIX memory buffer pointer */
  size_t file_off;     /* Byte offset of record payload inside shard */
  size_t len;          /* Payload byte length */
} RawSpan;

typedef struct {
  int fd;
  void *base;          /* Non-POSIX fallback buffer */
  size_t size;
} OpenShard;

static void shard_close(OpenShard *ms) {
#if WAYMAX_HAVE_POSIX
  if (ms->fd >= 0) {
    close(ms->fd);
    ms->fd = -1;
  }
#endif
  if (ms->base) {
    free(ms->base);
    ms->base = NULL;
  }
  ms->size = 0;
}

static int shard_open(const char *path, OpenShard *ms) {
  ms->fd = -1;
  ms->base = NULL;
  ms->size = 0;
#if WAYMAX_HAVE_POSIX
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    return -1;
  }
  size_t sz = (size_t)st.st_size;
  if (sz == 0) {
    close(fd);
    return 0;
  }
#ifdef POSIX_FADV_SEQUENTIAL
  (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
  ms->fd = fd;
  ms->size = sz;
  return 0;
#else
  FILE *fp = fopen(path, "rb");
  if (!fp) return -1;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
  long sz = ftell(fp);
  if (sz <= 0) { fclose(fp); return (sz == 0) ? 0 : -1; }
  if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
  void *buf = malloc((size_t)sz);
  if (!buf) { fclose(fp); return -1; }
  size_t rd = fread(buf, 1, (size_t)sz, fp);
  fclose(fp);
  if (rd != (size_t)sz) { free(buf); return -1; }
  ms->base = buf;
  ms->size = (size_t)sz;
  return 0;
#endif
}

#if WAYMAX_HAVE_POSIX
static inline int pread_full(int fd, uint8_t *dst, size_t nbytes, size_t off) {
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(off + done));
    if (r <= 0) return -1;
    done += (size_t)r;
  }
  return 0;
}
#endif

static inline const uint8_t *load_span(const RawSpan *sp, WorkerScratch *ws) {
#if WAYMAX_HAVE_POSIX
  if (sp->fd >= 0) {
    if (scratch_reserve_rec(ws, sp->len) != 0) return NULL;
    if (pread_full(sp->fd, ws->rec_buf, sp->len, sp->file_off) != 0) return NULL;
    return ws->rec_buf;
  }
#endif
  return sp->ptr;
}

typedef struct {
  int phase;  /* 0=idle, 1=decode_direct_slab, 3=decode_dense, -1=exit */
  int err;
  int overflow;
  int next_idx;  /* Atomic dynamic work-stealing cursor */
  int B;         /* Number of unique scenarios to decode in phase */
  int eff_B;     /* Total batch size (including tail padding) */
  int max_obj, max_rg, max_tl, num_paths, pts_per_path;
  const RawSpan *spans;

  /* Direct lock-free compact slab destination & atomic cursors */
  float *slab_f32;
  int32_t *slab_i32;
  uint8_t *slab_u8;
  int64_t cap_f32, cap_i32, cap_u8;
  int64_t cur_f32, cur_i32, cur_u8;
  char *sids_buf;

  /* Destination dense arrays (39 or 50 pointers; 39..49 = optional sim_traj) for phase 3 */
  void *dense_ptrs[50];
  int has_sim_dense;
  char *dense_sids;
} BatchJob;

typedef struct {
  PyObject_HEAD
  char **paths;
  int n_paths;
  int cur_file;
  OpenShard cur_shard;
  size_t cur_pos;
  OpenShard *held_shards;
  int n_held;
  int cap_held;
  int64_t total_emitted;
  int64_t max_scenarios;
  int eof;

  int max_obj, max_rg, max_tl, num_paths, pts_per_path;
  int num_workers;
  WorkerScratch *scratches;

  /* Dynamic per-batch arrays */
  RawSpan *spans;
  char *sids_buf;
  int batch_cap;
  int last_valid_count;
  int last_eff_B;
  BatchJob job;

#if WAYMAX_HAVE_POSIX
  pthread_t *threads;
  pthread_mutex_t mu;
  pthread_cond_t cv_start;
  pthread_cond_t cv_done;
  int pool_sync_init;
  int pool_started;
  int n_threads_started;
  int gen;
  int active_workers;
#endif
} ScenarioReaderObject;

static inline int fetch_chunk(BatchJob *job, int chunk) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_fetch_add(&job->next_idx, chunk, __ATOMIC_RELAXED);
#else
  int v = job->next_idx;
  job->next_idx += chunk;
  return v;
#endif
}

static void execute_worker_slice(ScenarioReaderObject *self, int wid) {
  BatchJob *job = &self->job;
  int B = job->B;
  WorkerScratch *ws = &self->scratches[wid];

  if (job->phase == 1) {
    const int chunk = (self->num_workers > 1) ? 2 : B;
    for (;;) {
      int i0 = fetch_chunk(job, chunk);
      if (i0 >= B) break;
      int i1 = (i0 + chunk < B) ? (i0 + chunk) : B;
      for (int i = i0; i < i1; ++i) {
        const uint8_t *raw = load_span(&job->spans[i], ws);
        if (!raw || decode_one_to_slab_direct(
                raw, job->spans[i].len,
                i, job->eff_B,
                job->max_obj, job->max_rg, job->max_tl,
                job->num_paths, job->pts_per_path,
                ws, job->sids_buf + (size_t)i * 64,
                job->slab_f32, job->slab_i32, job->slab_u8,
                job->cap_f32, job->cap_i32, job->cap_u8,
                &job->cur_f32, &job->cur_i32, &job->cur_u8,
                &job->overflow) != 0) {
#if defined(__GNUC__) || defined(__clang__)
          __atomic_store_n(&job->err, -1, __ATOMIC_RELEASE);
#else
          job->err = -1;
#endif
          return;
        }
      }
    }
  } else if (job->phase == 3) {
    size_t s_obj = (size_t)job->max_obj * MAX_T;
    size_t s_m = (size_t)job->max_obj;
    size_t s_rg = (size_t)job->max_rg;
    size_t s_tl = (size_t)job->max_tl * MAX_T;
    size_t s_p = (size_t)job->num_paths * (size_t)job->pts_per_path;
    size_t s_pr = (size_t)job->num_paths;
    void **d = job->dense_ptrs;
    const int chunk = (self->num_workers > 1) ? 4 : B;
    for (;;) {
      int i0 = fetch_chunk(job, chunk);
      if (i0 >= B) break;
      int i1 = (i0 + chunk < B) ? (i0 + chunk) : B;
      for (int i = i0; i < i1; ++i) {
        const uint8_t *raw = load_span(&job->spans[i], ws);
        if (!raw) {
#if defined(__GNUC__) || defined(__clang__)
          __atomic_store_n(&job->err, -1, __ATOMIC_RELEASE);
#else
          job->err = -1;
#endif
          return;
        }
        decode_one_to_dense(
            raw, job->spans[i].len,
            job->max_obj, job->max_rg, job->max_tl, job->num_paths, job->pts_per_path,
            ws, job->dense_sids + (size_t)i * 64,
            (float *)d[0] + i * s_obj, (float *)d[1] + i * s_obj, (float *)d[2] + i * s_obj,
            (float *)d[3] + i * s_obj, (float *)d[4] + i * s_obj, (float *)d[5] + i * s_obj,
            (float *)d[6] + i * s_obj, (float *)d[7] + i * s_obj, (float *)d[8] + i * s_obj,
            (uint8_t *)d[9] + i * s_obj, (int32_t *)d[10] + i * s_obj,
            (int32_t *)d[11] + i * s_m, (int32_t *)d[12] + i * s_m,
            (uint8_t *)d[13] + i * s_m, (uint8_t *)d[14] + i * s_m,
            (uint8_t *)d[15] + i * s_m, (uint8_t *)d[16] + i * s_m,
            (float *)d[17] + i * s_rg, (float *)d[18] + i * s_rg, (float *)d[19] + i * s_rg,
            (float *)d[20] + i * s_rg, (float *)d[21] + i * s_rg, (float *)d[22] + i * s_rg,
            (int32_t *)d[23] + i * s_rg, (int32_t *)d[24] + i * s_rg, (uint8_t *)d[25] + i * s_rg,
            (float *)d[26] + i * s_tl, (float *)d[27] + i * s_tl, (float *)d[28] + i * s_tl,
            (int32_t *)d[29] + i * s_tl, (int32_t *)d[30] + i * s_tl, (uint8_t *)d[31] + i * s_tl,
            d[32] ? ((float *)d[32] + i * s_p) : NULL,
            d[33] ? ((float *)d[33] + i * s_p) : NULL,
            d[34] ? ((float *)d[34] + i * s_p) : NULL,
            d[35] ? ((int32_t *)d[35] + i * s_p) : NULL,
            d[36] ? ((uint8_t *)d[36] + i * s_p) : NULL,
            d[37] ? ((float *)d[37] + i * s_p) : NULL,
            d[38] ? ((uint8_t *)d[38] + i * s_pr) : NULL);
        if (job->has_sim_dense) {
          /* Fill sim_trajectory directly in L1/L2 while log_traj is hot:
           * t=0 copied from log_traj, t=1..MAX_T-1 zeroed. */
          int max_o = job->max_obj;
          for (int f = 0; f < 9; ++f) {
            float *dst = (float *)d[39 + f] + i * s_obj;
            const float *src = (const float *)d[f] + i * s_obj;
            memset(dst, 0, s_obj * sizeof(float));
            for (int o = 0; o < max_o; ++o) {
              dst[(size_t)o * MAX_T] = src[(size_t)o * MAX_T];
            }
          }
          {
            uint8_t *dst = (uint8_t *)d[48] + i * s_obj;
            const uint8_t *src = (const uint8_t *)d[9] + i * s_obj;
            memset(dst, 0, s_obj);
            for (int o = 0; o < max_o; ++o) {
              dst[(size_t)o * MAX_T] = src[(size_t)o * MAX_T];
            }
          }
          {
            int32_t *dst = (int32_t *)d[49] + i * s_obj;
            const int32_t *src = (const int32_t *)d[10] + i * s_obj;
            memset(dst, 0, s_obj * sizeof(int32_t));
            for (int o = 0; o < max_o; ++o) {
              dst[(size_t)o * MAX_T] = src[(size_t)o * MAX_T];
            }
          }
        }
      }
    }
  }
}

#if WAYMAX_HAVE_POSIX
typedef struct {
  ScenarioReaderObject *self;
  int wid;
} WorkerArg;

static void *worker_thread_main(void *arg) {
  WorkerArg *wa = (WorkerArg *)arg;
  ScenarioReaderObject *self = wa->self;
  int wid = wa->wid;
  free(wa);
  int my_gen = 0;
  for (;;) {
    pthread_mutex_lock(&self->mu);
    while (self->gen == my_gen) {
      pthread_cond_wait(&self->cv_start, &self->mu);
    }
    my_gen = self->gen;
    int phase = self->job.phase;
    pthread_mutex_unlock(&self->mu);
    if (phase < 0) break;
    execute_worker_slice(self, wid);
    pthread_mutex_lock(&self->mu);
    self->active_workers--;
    if (self->active_workers == 0) {
      pthread_cond_signal(&self->cv_done);
    }
    pthread_mutex_unlock(&self->mu);
  }
  return NULL;
}

static void run_parallel_phase(ScenarioReaderObject *self, int phase) {
  self->job.phase = phase;
  self->job.err = 0;
  self->job.next_idx = 0;
  if (self->num_workers <= 1 || !self->pool_started) {
    execute_worker_slice(self, 0);
    return;
  }
  pthread_mutex_lock(&self->mu);
  self->active_workers = self->num_workers - 1;
  self->gen++;
  pthread_cond_broadcast(&self->cv_start);
  pthread_mutex_unlock(&self->mu);

  /* Main thread executes work alongside pool workers to avoid extra wake latency. */
  execute_worker_slice(self, 0);

  pthread_mutex_lock(&self->mu);
  while (self->active_workers > 0) {
    pthread_cond_wait(&self->cv_done, &self->mu);
  }
  pthread_mutex_unlock(&self->mu);
}
#else
static void run_parallel_phase(ScenarioReaderObject *self, int phase) {
  self->job.phase = phase;
  self->job.err = 0;
  self->job.next_idx = 0;
  execute_worker_slice(self, 0);
}
#endif

static void release_held_shards(ScenarioReaderObject *self) {
  for (int i = 0; i < self->n_held; ++i) {
    shard_close(&self->held_shards[i]);
  }
  self->n_held = 0;
}

static int hold_finished_shard(ScenarioReaderObject *self, OpenShard ms) {
  if (self->n_held >= self->cap_held) {
    int nc = self->cap_held ? self->cap_held * 2 : 8;
    OpenShard *nb = (OpenShard *)realloc(self->held_shards, sizeof(OpenShard) * (size_t)nc);
    if (!nb) {
      shard_close(&ms);
      return -1;
    }
    self->held_shards = nb;
    self->cap_held = nc;
  }
  self->held_shards[self->n_held++] = ms;
  return 0;
}

static int ensure_batch_cap(ScenarioReaderObject *self, int B) {
  if (B <= self->batch_cap) return 0;
  free(self->spans);
  free(self->sids_buf);
  self->spans = (RawSpan *)malloc(sizeof(RawSpan) * (size_t)B);
  self->sids_buf = (char *)malloc((size_t)B * 64);
  if (!self->spans || !self->sids_buf) {
    self->batch_cap = 0;
    return -1;
  }
  self->batch_cap = B;
  return 0;
}

/* Scan up to B TFRecord offsets without copying payloads. Returns valid_count (>=0) or <0 on error. */
static int gather_batch_spans(ScenarioReaderObject *self, int B, int pad_last) {
  if (self->eof) return 0;
  int count = 0;
  while (count < B) {
    if (self->max_scenarios >= 0 && self->total_emitted >= self->max_scenarios) {
      self->eof = 1;
      break;
    }
    while ((self->cur_shard.fd < 0 && !self->cur_shard.base) ||
           self->cur_pos >= self->cur_shard.size) {
      if (self->cur_shard.fd >= 0 || self->cur_shard.base) {
        if (count > 0) {
          if (hold_finished_shard(self, self->cur_shard) != 0) return -1;
        } else {
          shard_close(&self->cur_shard);
        }
        self->cur_shard.fd = -1;
        self->cur_shard.base = NULL;
        self->cur_shard.size = 0;
        self->cur_pos = 0;
      }
      if (self->cur_file >= self->n_paths) {
        self->eof = 1;
        break;
      }
      if (shard_open(self->paths[self->cur_file], &self->cur_shard) != 0) {
        return -2;
      }
      self->cur_file++;
      self->cur_pos = 0;
    }
    if (self->eof) break;
    if (self->cur_shard.size < 16 || self->cur_pos > self->cur_shard.size - 16) return -3;
    uint64_t rlen = 0;
#if WAYMAX_HAVE_POSIX
    if (self->cur_shard.fd >= 0) {
      if (pread_full(self->cur_shard.fd, (uint8_t *)&rlen, 8, self->cur_pos) != 0) {
        return -3;
      }
      if (rlen > (uint64_t)(self->cur_shard.size - self->cur_pos - 16)) return -3;
      self->spans[count].fd = self->cur_shard.fd;
      self->spans[count].ptr = NULL;
      self->spans[count].file_off = self->cur_pos + 12;
      self->spans[count].len = (size_t)rlen;
    } else
#endif
    {
      const uint8_t *base = (const uint8_t *)self->cur_shard.base;
      memcpy(&rlen, base + self->cur_pos, 8);
      if (rlen > (uint64_t)(self->cur_shard.size - self->cur_pos - 16)) return -3;
      self->spans[count].fd = -1;
      self->spans[count].ptr = base + self->cur_pos + 12;
      self->spans[count].file_off = 0;
      self->spans[count].len = (size_t)rlen;
    }
    self->cur_pos += 16 + (size_t)rlen;
    count++;
    self->total_emitted++;
  }
  if (count > 0 && count < B && pad_last) {
    RawSpan last = self->spans[count - 1];
    for (int i = count; i < B; ++i) {
      self->spans[i] = last;
    }
  }
  return count;
}

static void ScenarioReader_close_internal(ScenarioReaderObject *self) {
#if WAYMAX_HAVE_POSIX
  if (self->n_threads_started > 0) {
    pthread_mutex_lock(&self->mu);
    self->job.phase = -1;
    self->gen++;
    pthread_cond_broadcast(&self->cv_start);
    pthread_mutex_unlock(&self->mu);
    for (int i = 0; i < self->n_threads_started; ++i) {
      pthread_join(self->threads[i], NULL);
    }
    self->n_threads_started = 0;
  }
  if (self->threads) {
    free(self->threads);
    self->threads = NULL;
  }
  if (self->pool_sync_init) {
    pthread_mutex_destroy(&self->mu);
    pthread_cond_destroy(&self->cv_start);
    pthread_cond_destroy(&self->cv_done);
    self->pool_sync_init = 0;
  }
  self->pool_started = 0;
#endif
  release_held_shards(self);
  free(self->held_shards);
  self->held_shards = NULL;
  self->cap_held = 0;
  shard_close(&self->cur_shard);
  if (self->scratches) {
    for (int i = 0; i < self->num_workers; ++i) {
      scratch_free(&self->scratches[i]);
    }
    free(self->scratches);
    self->scratches = NULL;
  }
  free(self->spans); self->spans = NULL;
  free(self->sids_buf); self->sids_buf = NULL;
  self->batch_cap = 0;
  if (self->paths) {
    for (int i = 0; i < self->n_paths; ++i) free(self->paths[i]);
    free(self->paths);
    self->paths = NULL;
    self->n_paths = 0;
  }
}

static void ScenarioReader_dealloc(ScenarioReaderObject *self) {
  ScenarioReader_close_internal(self);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int ScenarioReader_init(ScenarioReaderObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {
      "paths", "max_num_objects", "max_num_rg_points", "max_num_tls",
      "num_paths", "pts_per_path", "num_workers", "max_scenarios", NULL
  };
  PyObject *paths_obj = NULL;
  int max_obj = 128, max_rg = 30000, max_tl = 16, num_paths = 10, pts_per_path = 300;
  int num_workers = 4;
  long long max_sc = -1;
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "O|iiiiiiL", kwlist,
          &paths_obj, &max_obj, &max_rg, &max_tl, &num_paths, &pts_per_path,
          &num_workers, &max_sc)) {
    return -1;
  }
  PyObject *seq = PySequence_Fast(paths_obj, "paths must be a sequence");
  if (!seq) return -1;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  self->paths = (char **)calloc((size_t)(n > 0 ? n : 1), sizeof(char *));
  if (!self->paths) {
    Py_DECREF(seq);
    PyErr_NoMemory();
    return -1;
  }
  self->n_paths = (int)n;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
    const char *s = PyUnicode_AsUTF8(item);
    if (!s) {
      Py_DECREF(seq);
      return -1;
    }
    self->paths[i] = strdup(s);
    if (!self->paths[i]) {
      Py_DECREF(seq);
      PyErr_NoMemory();
      return -1;
    }
  }
  Py_DECREF(seq);

  self->max_obj = max_obj;
  self->max_rg = max_rg;
  self->max_tl = max_tl;
  self->num_paths = num_paths;
  self->pts_per_path = pts_per_path;
  self->max_scenarios = (int64_t)max_sc;
  self->cur_file = 0;
  self->cur_shard.fd = -1;
  self->cur_shard.base = NULL;
  self->cur_shard.size = 0;
  self->cur_pos = 0;
  self->total_emitted = 0;
  self->eof = 0;

  if (num_workers < 1) num_workers = 1;
  if (num_workers > 64) num_workers = 64;
#if !WAYMAX_HAVE_POSIX
  num_workers = 1;
#endif
  self->num_workers = num_workers;

  self->scratches = (WorkerScratch *)calloc((size_t)num_workers, sizeof(WorkerScratch));
  if (!self->scratches) {
    PyErr_NoMemory();
    return -1;
  }
  for (int i = 0; i < num_workers; ++i) {
    if (scratch_init(&self->scratches[i]) != 0) {
      PyErr_NoMemory();
      return -1;
    }
  }

#if WAYMAX_HAVE_POSIX
  if (num_workers > 1) {
    pthread_mutex_init(&self->mu, NULL);
    pthread_cond_init(&self->cv_start, NULL);
    pthread_cond_init(&self->cv_done, NULL);
    self->pool_sync_init = 1;
    self->n_threads_started = 0;
    self->gen = 0;
    self->active_workers = 0;
    self->threads = (pthread_t *)calloc((size_t)(num_workers - 1), sizeof(pthread_t));
    if (!self->threads) {
      PyErr_NoMemory();
      return -1;
    }
    for (int i = 1; i < num_workers; ++i) {
      WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
      if (!wa) {
        PyErr_NoMemory();
        return -1;
      }
      wa->self = self;
      wa->wid = i;
      if (pthread_create(&self->threads[i - 1], NULL, worker_thread_main, wa) != 0) {
        free(wa);
        PyErr_SetString(PyExc_RuntimeError, "Failed to start C worker thread");
        return -1;
      }
      self->n_threads_started++;
    }
    self->pool_started = 1;
  }
#endif
  return 0;
}

static PyObject *ScenarioReader_close(ScenarioReaderObject *self, PyObject *Py_UNUSED(ignored)) {
  ScenarioReader_close_internal(self);
  Py_RETURN_NONE;
}

static int run_compact_direct_into_slabs(
    ScenarioReaderObject *self,
    int valid_count, int eff_B,
    float *slab_f32, int32_t *slab_i32, uint8_t *slab_u8,
    int64_t cap_f32, int64_t cap_i32, int64_t cap_u8,
    int64_t *out_f32, int64_t *out_i32, int64_t *out_u8) {
  int64_t hdr_i32 = 16 + (int64_t)eff_B * (16 + MAX_T);
  self->job.B = valid_count;
  self->job.eff_B = eff_B;
  self->job.max_obj = self->max_obj;
  self->job.max_rg = self->max_rg;
  self->job.max_tl = self->max_tl;
  self->job.num_paths = self->num_paths;
  self->job.pts_per_path = self->pts_per_path;
  self->job.spans = self->spans;
  self->job.slab_f32 = slab_f32;
  self->job.slab_i32 = slab_i32;
  self->job.slab_u8 = slab_u8;
  self->job.cap_f32 = cap_f32;
  self->job.cap_i32 = cap_i32;
  self->job.cap_u8 = cap_u8;
  self->job.cur_f32 = 0;
  self->job.cur_i32 = hdr_i32;
  self->job.cur_u8 = 0;
  self->job.overflow = (cap_i32 < hdr_i32) ? 1 : 0;
  self->job.sids_buf = self->sids_buf;

  if (!self->job.overflow) {
    memset(slab_i32, 0, 16 * sizeof(int32_t));
    slab_i32[0] = eff_B;
    slab_i32[1] = 2;  /* layout v2: per-scenario direct lock-free blocks */
  }

  /* Single parallel phase: pread + parse + lock-free direct pack into pinned slabs! */
  run_parallel_phase(self, 1);

  *out_f32 = self->job.cur_f32;
  *out_i32 = self->job.cur_i32;
  *out_u8 = self->job.cur_u8;

  if (self->job.err != 0) {
    release_held_shards(self);
    return -4;
  }
  if (self->job.overflow) {
    /* Keep held_shards & spans alive so repack_compact can re-run cleanly. */
    return -5;
  }

  /* Zero-byte tail padding: alias padded slot headers & timestamps to last valid scenario! */
  if (valid_count < eff_B) {
    int32_t *i_scen_hdr = slab_i32 + 16;
    int32_t *i_ts = i_scen_hdr + (size_t)eff_B * 16;
    const int32_t *last_sh = i_scen_hdr + (size_t)(valid_count - 1) * 16;
    const int32_t *last_ts = i_ts + (size_t)(valid_count - 1) * MAX_T;
    for (int b = valid_count; b < eff_B; ++b) {
      memcpy(i_scen_hdr + (size_t)b * 16, last_sh, 16 * sizeof(int32_t));
      memcpy(i_ts + (size_t)b * MAX_T, last_ts, MAX_T * sizeof(int32_t));
    }
  }
  release_held_shards(self);
  return 0;
}

static PyObject *build_sids_pylist(const char *sids_buf, int count) {
  PyObject *lst = PyList_New(count);
  if (!lst) return NULL;
  for (int i = 0; i < count; ++i) {
    const char *p = sids_buf + (size_t)i * 64;
    PyObject *s = PyUnicode_DecodeUTF8(p, strlen(p), "replace");
    if (!s) { Py_DECREF(lst); return NULL; }
    PyList_SET_ITEM(lst, i, s);
  }
  return lst;
}

/*
 * next_batch_compact(batch_size, slab_f32, slab_i32, slab_u8, pad_last=True, return_sids=False)
 * -> (valid_count, used_f32, used_i32, used_u8, sids_or_None)
 * If slab capacity is insufficient, raises BufferError("SLAB_TOO_SMALL:...") with needed sizes.
 */
static PyObject *ScenarioReader_next_batch_compact(ScenarioReaderObject *self, PyObject *args) {
  int B = 0, pad_last = 1, return_sids = 0;
  Py_buffer bf32, bi32, bu8;
  if (!PyArg_ParseTuple(args, "iy*y*y*|pp", &B, &bf32, &bi32, &bu8, &pad_last, &return_sids)) {
    return NULL;
  }
  if (B <= 0) {
    PyBuffer_Release(&bf32); PyBuffer_Release(&bi32); PyBuffer_Release(&bu8);
    PyErr_SetString(PyExc_ValueError, "batch_size must be positive");
    return NULL;
  }
  if (ensure_batch_cap(self, B) != 0) {
    PyBuffer_Release(&bf32); PyBuffer_Release(&bi32); PyBuffer_Release(&bu8);
    return PyErr_NoMemory();
  }

  int valid_count = 0;
  int eff_B = 0;
  int err_code = 0;
  int64_t used_f32 = 0, used_i32 = 0, used_u8 = 0;
  int64_t cap_f32 = (int64_t)(bf32.len / (Py_ssize_t)sizeof(float));
  int64_t cap_i32 = (int64_t)(bi32.len / (Py_ssize_t)sizeof(int32_t));
  int64_t cap_u8 = (int64_t)bu8.len;

  Py_BEGIN_ALLOW_THREADS
  valid_count = gather_batch_spans(self, B, pad_last);
  if (valid_count < 0) {
    err_code = valid_count;
  } else if (valid_count > 0) {
    eff_B = pad_last ? B : valid_count;
    self->last_valid_count = valid_count;
    self->last_eff_B = eff_B;
    err_code = run_compact_direct_into_slabs(
        self, valid_count, eff_B,
        (float *)bf32.buf, (int32_t *)bi32.buf, (uint8_t *)bu8.buf,
        cap_f32, cap_i32, cap_u8,
        &used_f32, &used_i32, &used_u8);
  }
  Py_END_ALLOW_THREADS

  PyBuffer_Release(&bf32);
  PyBuffer_Release(&bi32);
  PyBuffer_Release(&bu8);

  if (err_code == -5) {
    PyErr_Format(PyExc_BufferError, "SLAB_TOO_SMALL:%d,%lld,%lld,%lld",
                 valid_count, (long long)used_f32, (long long)used_i32, (long long)used_u8);
    return NULL;
  }
  if (err_code < 0) {
    PyErr_Format(PyExc_RuntimeError, "ScenarioReader error code=%d", err_code);
    return NULL;
  }
  if (valid_count == 0) {
    return Py_BuildValue("(iLLLO)", 0, 0LL, 0LL, 0LL, Py_None);
  }
  PyObject *sids_obj = return_sids ? build_sids_pylist(self->sids_buf, valid_count) : Py_NewRef(Py_None);
  if (!sids_obj) return NULL;
  PyObject *res = Py_BuildValue("(iLLLN)", valid_count, (long long)used_f32,
                                (long long)used_i32, (long long)used_u8, sids_obj);
  return res;
}

/*
 * next_batch_dense(batch_size, dst_buffers_39_or_50, pad_last=True, return_sids=False)
 * -> (valid_count, sids_or_None)
 */
static PyObject *ScenarioReader_next_batch_dense(ScenarioReaderObject *self, PyObject *args) {
  int B = 0, pad_last = 1, return_sids = 0;
  PyObject *dsts_obj = NULL;
  if (!PyArg_ParseTuple(args, "iO|pp", &B, &dsts_obj, &pad_last, &return_sids)) {
    return NULL;
  }
  PyObject *seq = PySequence_Fast(dsts_obj, "dst_buffers must be a sequence of 39 or 50 buffers");
  if (!seq) return NULL;
  Py_ssize_t n_dst = PySequence_Fast_GET_SIZE(seq);
  if (n_dst != 39 && n_dst != 50) {
    Py_DECREF(seq);
    PyErr_SetString(PyExc_ValueError, "Expected 39 or 50 destination buffers");
    return NULL;
  }
  if (ensure_batch_cap(self, B) != 0) {
    Py_DECREF(seq);
    return PyErr_NoMemory();
  }
  Py_buffer bufs[50];
  int has_buf[50];
  memset(has_buf, 0, sizeof(has_buf));
  memset(self->job.dense_ptrs, 0, sizeof(self->job.dense_ptrs));
  for (int k = 0; k < (int)n_dst; ++k) {
    PyObject *item = PySequence_Fast_GET_ITEM(seq, k);
    if (item == Py_None) {
      self->job.dense_ptrs[k] = NULL;
      continue;
    }
    if (PyObject_GetBuffer(item, &bufs[k], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
      for (int j = 0; j < k; ++j) if (has_buf[j]) PyBuffer_Release(&bufs[j]);
      Py_DECREF(seq);
      return NULL;
    }
    has_buf[k] = 1;
    self->job.dense_ptrs[k] = bufs[k].buf;
  }
  Py_DECREF(seq);
  int has_sim_dense = (n_dst == 50);
  if (has_sim_dense) {
    for (int k = 39; k < 50; ++k) {
      if (self->job.dense_ptrs[k] == NULL) {
        has_sim_dense = 0;
        break;
      }
    }
  }
  self->job.has_sim_dense = has_sim_dense;

  char *sids_buf = (char *)malloc((size_t)B * 64);
  if (!sids_buf) {
    for (int j = 0; j < 50; ++j) if (has_buf[j]) PyBuffer_Release(&bufs[j]);
    return PyErr_NoMemory();
  }

  int valid_count = 0;
  int err_code = 0;
  Py_BEGIN_ALLOW_THREADS
  valid_count = gather_batch_spans(self, B, pad_last);
  if (valid_count < 0) {
    err_code = valid_count;
  } else if (valid_count > 0) {
    int eff_B = pad_last ? B : valid_count;
    self->job.B = eff_B;
    self->job.max_obj = self->max_obj;
    self->job.max_rg = self->max_rg;
    self->job.max_tl = self->max_tl;
    self->job.num_paths = self->num_paths;
    self->job.pts_per_path = self->pts_per_path;
    self->job.spans = self->spans;
    self->job.dense_sids = sids_buf;
    run_parallel_phase(self, 3);
    if (self->job.err != 0) {
      err_code = -4;
    }
    release_held_shards(self);
  }
  Py_END_ALLOW_THREADS

  for (int j = 0; j < 50; ++j) if (has_buf[j]) PyBuffer_Release(&bufs[j]);

  if (err_code < 0) {
    free(sids_buf);
    PyErr_Format(PyExc_RuntimeError, "ScenarioReader dense error code=%d", err_code);
    return NULL;
  }
  PyObject *sids_obj = (return_sids && valid_count > 0) ? build_sids_pylist(sids_buf, valid_count) : Py_NewRef(Py_None);
  free(sids_buf);
  if (!sids_obj) return NULL;
  return Py_BuildValue("(iN)", valid_count, sids_obj);
}

/*
 * repack_compact(slab_f32, slab_i32, slab_u8)
 * Retries single-phase direct packing on held spans after Python reallocates larger slabs.
 */
static PyObject *ScenarioReader_repack_compact(ScenarioReaderObject *self, PyObject *args) {
  Py_buffer bf32, bi32, bu8;
  if (!PyArg_ParseTuple(args, "y*y*y*", &bf32, &bi32, &bu8)) {
    return NULL;
  }
  int64_t used_f32 = 0, used_i32 = 0, used_u8 = 0;
  int64_t cap_f32 = (int64_t)(bf32.len / (Py_ssize_t)sizeof(float));
  int64_t cap_i32 = (int64_t)(bi32.len / (Py_ssize_t)sizeof(int32_t));
  int64_t cap_u8 = (int64_t)bu8.len;
  int err_code = 0;

  Py_BEGIN_ALLOW_THREADS
  err_code = run_compact_direct_into_slabs(
      self, self->last_valid_count, self->last_eff_B,
      (float *)bf32.buf, (int32_t *)bi32.buf, (uint8_t *)bu8.buf,
      cap_f32, cap_i32, cap_u8,
      &used_f32, &used_i32, &used_u8);
  Py_END_ALLOW_THREADS

  PyBuffer_Release(&bf32); PyBuffer_Release(&bi32); PyBuffer_Release(&bu8);

  if (err_code == -5) {
    PyErr_Format(PyExc_BufferError, "SLAB_TOO_SMALL:%lld,%lld,%lld",
                 (long long)used_f32, (long long)used_i32, (long long)used_u8);
    return NULL;
  }
  if (err_code < 0) {
    PyErr_Format(PyExc_RuntimeError, "ScenarioReader repack error code=%d", err_code);
    return NULL;
  }
  return Py_BuildValue("(LLL)", (long long)used_f32, (long long)used_i32, (long long)used_u8);
}

static PyObject *ScenarioReader_last_sids(ScenarioReaderObject *self, PyObject *args) {
  int valid_count = 0;
  if (!PyArg_ParseTuple(args, "i", &valid_count)) return NULL;
  if (valid_count < 0 || valid_count > self->last_valid_count) valid_count = self->last_valid_count;
  return build_sids_pylist(self->sids_buf, valid_count);
}

static PyMethodDef ScenarioReader_methods[] = {
    {"next_batch_compact", (PyCFunction)ScenarioReader_next_batch_compact, METH_VARARGS,
     "Reads and decodes the next batch into compact pinned host slabs."},
    {"repack_compact", (PyCFunction)ScenarioReader_repack_compact, METH_VARARGS,
     "Repacks staged batch into reallocated compact host slabs."},
    {"last_sids", (PyCFunction)ScenarioReader_last_sids, METH_VARARGS,
     "Returns scenario IDs from the most recently staged compact batch."},
    {"next_batch_dense", (PyCFunction)ScenarioReader_next_batch_dense, METH_VARARGS,
     "Reads and decodes the next batch directly into 39 dense SoA host arrays."},
    {"close", (PyCFunction)ScenarioReader_close, METH_NOARGS,
     "Closes active shard mappings and stops C worker threads."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject ScenarioReaderType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "waymax.dataloader._womd_scenario_c.ScenarioReader",
    .tp_basicsize = sizeof(ScenarioReaderObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_dealloc = (destructor)ScenarioReader_dealloc,
    .tp_methods = ScenarioReader_methods,
    .tp_init = (initproc)ScenarioReader_init,
    .tp_new = PyType_GenericNew,
};

/* ---------------- 64-Byte Aligned Recycled Host Slab (Zero-Copy DLPack) ---------------- */

#define ALIGNED_POOL_MAX_SLOTS 16

typedef struct {
  void *ptr;
  size_t nbytes;
} AlignedPoolEntry;

static AlignedPoolEntry g_aligned_pool[ALIGNED_POOL_MAX_SLOTS];
static int g_aligned_pool_cnt = 0;
static size_t g_aligned_pool_bytes = 0;
static size_t g_aligned_pool_max_bytes = (512ULL << 20);
#if WAYMAX_HAVE_POSIX
static pthread_mutex_t g_aligned_pool_mu = PTHREAD_MUTEX_INITIALIZER;
#endif

static void *aligned_alloc_64(size_t nbytes) {
  if (nbytes == 0) nbytes = 64;
  void *ptr = NULL;
#if WAYMAX_HAVE_POSIX
  if (posix_memalign(&ptr, 64, nbytes) != 0) return NULL;
#elif defined(_WIN32)
  ptr = _aligned_malloc(nbytes, 64);
#else
  ptr = malloc(nbytes);
#endif
  return ptr;
}

static void aligned_free_64(void *ptr) {
  if (!ptr) return;
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  free(ptr);
#endif
}

static void *aligned_pool_acquire(size_t nbytes) {
  if (nbytes == 0) nbytes = 64;
  void *found = NULL;
#if WAYMAX_HAVE_POSIX
  pthread_mutex_lock(&g_aligned_pool_mu);
#endif
  /* Search from MRU end (back) so hottest cache-warm slab is reused first. */
  for (int i = g_aligned_pool_cnt - 1; i >= 0; --i) {
    if (g_aligned_pool[i].nbytes == nbytes) {
      found = g_aligned_pool[i].ptr;
      g_aligned_pool_bytes -= nbytes;
      for (int j = i; j + 1 < g_aligned_pool_cnt; ++j) {
        g_aligned_pool[j] = g_aligned_pool[j + 1];
      }
      g_aligned_pool_cnt--;
      break;
    }
  }
#if WAYMAX_HAVE_POSIX
  pthread_mutex_unlock(&g_aligned_pool_mu);
#endif
  if (found) return found;
  return aligned_alloc_64(nbytes);
}

static void aligned_pool_release(void *ptr, size_t nbytes) {
  if (!ptr) return;
  void *evicted[ALIGNED_POOL_MAX_SLOTS];
  int n_evict = 0;
  int stored = 0;
#if WAYMAX_HAVE_POSIX
  pthread_mutex_lock(&g_aligned_pool_mu);
#endif
  if (nbytes > 0 && nbytes <= g_aligned_pool_max_bytes) {
    /* Evict LRU entries (from index 0) until slot and byte budgets fit. */
    while (g_aligned_pool_cnt > 0 &&
           (g_aligned_pool_cnt >= ALIGNED_POOL_MAX_SLOTS ||
            g_aligned_pool_bytes + nbytes > g_aligned_pool_max_bytes)) {
      evicted[n_evict++] = g_aligned_pool[0].ptr;
      g_aligned_pool_bytes -= g_aligned_pool[0].nbytes;
      for (int j = 0; j + 1 < g_aligned_pool_cnt; ++j) {
        g_aligned_pool[j] = g_aligned_pool[j + 1];
      }
      g_aligned_pool_cnt--;
    }
    if (g_aligned_pool_cnt < ALIGNED_POOL_MAX_SLOTS &&
        g_aligned_pool_bytes + nbytes <= g_aligned_pool_max_bytes) {
      g_aligned_pool[g_aligned_pool_cnt].ptr = ptr;
      g_aligned_pool[g_aligned_pool_cnt].nbytes = nbytes;
      g_aligned_pool_cnt++;
      g_aligned_pool_bytes += nbytes;
      stored = 1;
    }
  }
#if WAYMAX_HAVE_POSIX
  pthread_mutex_unlock(&g_aligned_pool_mu);
#endif
  for (int i = 0; i < n_evict; ++i) {
    aligned_free_64(evicted[i]);
  }
  if (!stored) {
    aligned_free_64(ptr);
  }
}

typedef struct {
  PyObject_HEAD
  void *ptr;
  size_t nbytes;
} AlignedSlabObject;

static void AlignedSlab_dealloc(AlignedSlabObject *self) {
  if (self->ptr) {
    aligned_pool_release(self->ptr, self->nbytes);
    self->ptr = NULL;
    self->nbytes = 0;
  }
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int AlignedSlab_getbuffer(AlignedSlabObject *self, Py_buffer *view, int flags) {
  return PyBuffer_FillInfo(view, (PyObject *)self, self->ptr, (Py_ssize_t)self->nbytes, 0, flags);
}

static PyBufferProcs AlignedSlab_as_buffer = {
    .bf_getbuffer = (getbufferproc)AlignedSlab_getbuffer,
    .bf_releasebuffer = NULL,
};

static PyTypeObject AlignedSlabType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "waymax.dataloader._womd_scenario_c.AlignedSlab",
    .tp_basicsize = sizeof(AlignedSlabObject),
    .tp_dealloc = (destructor)AlignedSlab_dealloc,
    .tp_as_buffer = &AlignedSlab_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject *mod_alloc_aligned_slab(PyObject *Py_UNUSED(self), PyObject *args) {
  long long nbytes_ll = 0;
  if (!PyArg_ParseTuple(args, "L", &nbytes_ll)) return NULL;
  if (nbytes_ll <= 0) {
    PyErr_SetString(PyExc_ValueError, "nbytes must be positive");
    return NULL;
  }
  size_t nbytes = (size_t)nbytes_ll;
  void *ptr = aligned_pool_acquire(nbytes);
  if (!ptr) return PyErr_NoMemory();
  AlignedSlabObject *obj = PyObject_New(AlignedSlabObject, &AlignedSlabType);
  if (!obj) {
    aligned_pool_release(ptr, nbytes);
    return NULL;
  }
  obj->ptr = ptr;
  obj->nbytes = nbytes;
  return (PyObject *)obj;
}

static PyObject *mod_clear_aligned_slab_pool(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(ignored)) {
#if WAYMAX_HAVE_POSIX
  pthread_mutex_lock(&g_aligned_pool_mu);
#endif
  for (int i = 0; i < g_aligned_pool_cnt; ++i) {
    aligned_free_64(g_aligned_pool[i].ptr);
  }
  g_aligned_pool_cnt = 0;
  g_aligned_pool_bytes = 0;
#if WAYMAX_HAVE_POSIX
  pthread_mutex_unlock(&g_aligned_pool_mu);
#endif
  Py_RETURN_NONE;
}

static PyObject *mod_set_aligned_slab_pool_limit(PyObject *Py_UNUSED(self), PyObject *args) {
  unsigned long long limit_bytes = 0;
  if (!PyArg_ParseTuple(args, "K", &limit_bytes)) return NULL;
  void *evicted[ALIGNED_POOL_MAX_SLOTS];
  int n_evict = 0;
#if WAYMAX_HAVE_POSIX
  pthread_mutex_lock(&g_aligned_pool_mu);
#endif
  g_aligned_pool_max_bytes = (size_t)limit_bytes;
  while (g_aligned_pool_cnt > 0 && g_aligned_pool_bytes > g_aligned_pool_max_bytes) {
    evicted[n_evict++] = g_aligned_pool[0].ptr;
    g_aligned_pool_bytes -= g_aligned_pool[0].nbytes;
    for (int j = 0; j + 1 < g_aligned_pool_cnt; ++j) {
      g_aligned_pool[j] = g_aligned_pool[j + 1];
    }
    g_aligned_pool_cnt--;
  }
#if WAYMAX_HAVE_POSIX
  pthread_mutex_unlock(&g_aligned_pool_mu);
#endif
  for (int i = 0; i < n_evict; ++i) {
    aligned_free_64(evicted[i]);
  }
  Py_RETURN_NONE;
}

static PyObject *mod_aligned_slab_pool_stats(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(ignored)) {
#if WAYMAX_HAVE_POSIX
  pthread_mutex_lock(&g_aligned_pool_mu);
#endif
  int cnt = g_aligned_pool_cnt;
  unsigned long long bytes = (unsigned long long)g_aligned_pool_bytes;
  unsigned long long max_bytes = (unsigned long long)g_aligned_pool_max_bytes;
#if WAYMAX_HAVE_POSIX
  pthread_mutex_unlock(&g_aligned_pool_mu);
#endif
  return Py_BuildValue("(iKK)", cnt, bytes, max_bytes);
}

static PyMethodDef module_methods[] = {
    {"alloc_aligned_slab", mod_alloc_aligned_slab, METH_VARARGS,
     "Allocates or reuses a 64-byte-aligned host slab supporting the buffer protocol."},
    {"clear_aligned_slab_pool", mod_clear_aligned_slab_pool, METH_NOARGS,
     "Frees all cached 64-byte-aligned host slabs."},
    {"set_aligned_slab_pool_limit", mod_set_aligned_slab_pool_limit, METH_VARARGS,
     "Sets maximum total byte capacity of the recycled host slab pool (with LRU eviction)."},
    {"aligned_slab_pool_stats", mod_aligned_slab_pool_stats, METH_NOARGS,
     "Returns (slot_count, total_bytes, max_bytes) for the aligned host slab pool."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef womd_scenario_c_module = {
    PyModuleDef_HEAD_INIT,
    "_womd_scenario_c",
    "High-throughput C99/SIMD WOMD Scenario protobuf decoder & mmap TFRecord reader.",
    -1,
    module_methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__womd_scenario_c(void) {
#if WAYMAX_HAVE_X86_SIMD
  __builtin_cpu_init();
  g_scen_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
  if (PyType_Ready(&ScenarioReaderType) < 0) return NULL;
  if (PyType_Ready(&AlignedSlabType) < 0) return NULL;
  PyObject *m = PyModule_Create(&womd_scenario_c_module);
  if (!m) return NULL;
  Py_INCREF(&ScenarioReaderType);
  if (PyModule_AddObject(m, "ScenarioReader", (PyObject *)&ScenarioReaderType) < 0) {
    Py_DECREF(&ScenarioReaderType);
    Py_DECREF(m);
    return NULL;
  }
  Py_INCREF(&AlignedSlabType);
  if (PyModule_AddObject(m, "AlignedSlab", (PyObject *)&AlignedSlabType) < 0) {
    Py_DECREF(&AlignedSlabType);
    Py_DECREF(m);
    return NULL;
  }
  return m;
}

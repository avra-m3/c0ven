// Xe-HPG prompt-path matrix products on the 8-lane XMX units: fp16 (gemm_f16) and bf16 (-DBF16, gemm_bf16).
// Stages 8*TM x 16 tiles of X in SLM and transposes 8-row tiles of W via per-sub-group SLM for coalesced loads.
#include "xmx.h"

#ifdef BF16
#define DPAS xmx_dpas_bf16
#define DPAS_FIRST(a, b, c) ((c) + xmx_dpas_bf16((a), (b), (float8)0.0f))
#else
#define DPAS xmx_dpas_f16
#define DPAS_FIRST(a, b, c) xmx_dpas_f16_first((a), (b), (c))
#endif

#ifndef TM
#define PACKED_GEMM
#define TM 8
#endif
#ifndef TN
#define TN 2
#endif
#ifndef GEMM_SG
#define GEMM_SG 4
#endif

#define HPG_SG (2 * GEMM_SG)

static inline float post(float x, uint mode) {
  if (mode == 1) return x / (1.0f + exp(-x));
  if (mode == 2) return 1.0f / (1.0f + exp(-x));
  if (mode == 3) {
    if (x <= 0.0f) return 0.0f;
    float z = 16.0f * tanh(x * 0.0625f);
    return z * z;
  }
  return x;
}

static inline void store_tile(float8 acc, uint t0, uint col0, uint T, uint N, __global float *Y, uint ldy,
                              uint yhalf, uint mode, float scale, __global ushort *Y2, uint y2_r0, uint y2_r1) {
  const uint n = col0 + sg_lane();
  float r[8];
  vstore8(acc, 0, r);
  for (uint m = 0; m < 8; m++) r[m] = post(r[m] * scale, mode);
  ushort h[8];
  if (yhalf)
    for (uint m = 0; m < 8; m++) h[m] = yhalf == 2 ? f32_to_bf16(r[m]) : as_ushort(convert_half(r[m]));
  const bool block16 = yhalf && (ldy % 8 == 0) && (((ulong)Y) % 16 == 0) && col0 + 8 <= N;
  for (uint m = 0; m < 8; m++) {
    const uint t = t0 + m;
    if (t >= T) break;
    if (block16) {
      intel_sub_group_block_write_us((__global ushort *)Y + (ulong)t * ldy + col0, h[m]);
    } else if (n < N) {
      if (yhalf)
        ((__global ushort *)Y)[(ulong)t * ldy + n] = h[m];
      else
        Y[(ulong)t * ldy + n] = r[m];
    }
  }
  if (Y2 && t0 < y2_r1 && t0 + 8 > y2_r0) {
    const bool y2_blk = yhalf && (ldy % 8 == 0) && (((ulong)Y2) % 16 == 0) && col0 + 8 <= N;
    for (uint m = 0; m < 8; m++) {
      const uint t = t0 + m;
      if (t >= T) break;
      if (t < y2_r0 || t >= y2_r1) continue;
      if (yhalf) {
        if (y2_blk)
          intel_sub_group_block_write_us(Y2 + (ulong)t * ldy + col0, h[m]);
        else if (n < N)
          Y2[(ulong)t * ldy + n] = h[m];
      } else if (n < N) {
        ((__global float *)Y2)[(ulong)t * ldy + n] = r[m];
      }
    }
  }
}

// Same 16-argument contract and launch geometry as kernels/gemm.cl; 16 * GEMM_SG work-items form HPG_SG 8-lane sub-groups.
REQD_XMX_SG __kernel void gemm(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *X, uint ldx,
                               __global const uint *ntok, __global float *Y, uint ldy, uint yhalf, uint mode, float scale,
                               __global ushort *Y2, uint band, uint y2_r0, uint y2_r1) {
#if TM <= 4
  __local uint la[8 * TM * 8];
#else
  __local uint la[2][8 * TM * 8];
#endif
  __local uint lb[HPG_SG][8][9];
  const uint lane = sg_lane(), sg = sg_id();
  uint gn = get_group_id(0), gt = get_group_id(1);
  if (band) {
    const uint nb = get_num_groups(0), tb = get_num_groups(1), g = gn + gt * nb;
    const uint b = g / (band * tb), r = g % (band * tb), w = min(band, nb - b * band);
    gn = b * band + r % w;
    gt = r / w;
  }
  const uint T = *ntok, t0 = gt * (8 * TM);
  // Only leave early on conditions uniform across the work-group so every sub-group enters all SLM barriers.
  if (t0 >= T || gn * (16 * TN * GEMM_SG) >= N) return;
  const uint n0 = (gn * HPG_SG + sg) * (8 * TN);
  float8 acc[TM][TN];
  __attribute__((opencl_unroll_hint)) for (uint i = 0; i < TM; i++)
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < TN; j++) acc[i][j] = (float8)0.0f;
#if TM <= 4
  for (uint k = 0; k < K; k += 16) {
    for (uint idx = get_local_id(0); idx < 8 * TM * 8; idx += get_local_size(0)) {
      const uint r = idx >> 3, p = idx & 7u, row = t0 + r;
      uint val = 0u;
      if (row < T) {
        const ushort2 uv = vload2(0, X + (ulong)row * ldx + k + 2 * p);
        val = (uint)uv.x | ((uint)uv.y << 16);
      }
      la[idx] = val;
    }
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < TN; j++) {
      const uint col0 = n0 + 8 * j;
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        const uint col = col0 + m;
        lb[sg][lane][m] = col < N ? ((__global const uint *)(W + (ulong)col * ldw + k))[lane] : 0u;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      int8 b;
      __attribute__((opencl_unroll_hint)) for (uint p = 0; p < 8; p++) b[p] = (int)lb[sg][p][lane];
      __attribute__((opencl_unroll_hint)) for (uint i = 0; i < TM; i++) {
        int8 av;
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) av[m] = (int)la[(8 * i + m) * 8 + lane];
        acc[i][j] = (i == 0 && j == 0) ? DPAS_FIRST(av, b, acc[i][j]) : DPAS(av, b, acc[i][j]);
      }
      if (j + 1 < TN) sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#else
  for (uint k = 0, step = 0; k < K; k += 16, step++) {
    __local uint *la_cur = la[step & 1u];
    for (uint idx = get_local_id(0); idx < 8 * TM * 8; idx += get_local_size(0)) {
      const uint r = idx >> 3, p = idx & 7u, row = t0 + r;
      uint val = 0u;
      if (row < T) {
        const ushort2 uv = vload2(0, X + (ulong)row * ldx + k + 2 * p);
        val = (uint)uv.x | ((uint)uv.y << 16);
      }
      la_cur[idx] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    xmx_a_t a[TM];
    for (uint i = 0; i < TM; i++) {
      int8 av;
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) av[m] = (int)la_cur[(8 * i + m) * 8 + lane];
      a[i] = av;
    }
    for (uint j = 0; j < TN; j++) {
      const uint col0 = n0 + 8 * j;
      for (uint m = 0; m < 8; m++) {
        const uint col = col0 + m;
        lb[sg][lane][m] = col < N ? ((__global const uint *)(W + (ulong)col * ldw + k))[lane] : 0u;
      }
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      int8 b;
      __attribute__((opencl_unroll_hint)) for (uint p = 0; p < 8; p++) b[p] = (int)lb[sg][p][lane];
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      for (uint i = 0; i < TM; i++) acc[i][j] = DPAS(a[i], b, acc[i][j]);
    }
  }
#endif
  for (uint i = 0; i < TM; i++) {
    for (uint j = 0; j < TN; j++) {
      store_tile(acc[i][j], t0 + 8 * i, n0 + 8 * j, T, N, Y, ldy, yhalf, mode, scale, Y2, y2_r0, y2_r1);
    }
  }
}

#ifdef PACKED_GEMM
// A cached list records all bands; only the live count at replay bounds the active rows.
static inline uint live_rows(__global const uint *ntok, uint first, uint rows) {
  return min(sub_sat(*ntok, first), rows);
}

// Layout: [group of 8 rows][K / 16][component][lane]. Each word holds two adjacent values.
// A takes rows as components, B as lanes. Only A uses the token count and band offset.
REQD_XMX_SG __kernel void pack_gemm(__global const ushort *src, uint rows, uint K, uint stride,
                                    __global const uint *ntok, uint first, uint weight, __global uint *dst) {
  const uint step = get_group_id(0) * 8 + sg_id(), group = get_group_id(1);
  const uint count = weight ? rows : live_rows(ntok, first, rows);
  if (step >= K / 16 || group * 8 >= count) return;
  const uint start = group * 8;
  int8 v;
  if (weight)
    v = xmx_load_b(src, K, count, stride, step * 16, start);
  else
    v = xmx_load_a8(src + (ulong)first * stride, stride, count, step * 16, start);
  xmx_pack_tile(dst + ((ulong)group * (K / 16) + step) * 64, v);
}

// Sixteen sub-groups each stage two adjacent K steps of one eight-row group.
static inline void stage(__local uint *dst, __global const uint *src, uint base, uint count, uint K, uint k) {
  const uint row = base + sg_id() * 8;
  const ulong offset = ((ulong)min(row, count - 1) / 8 * (K / 16) + k / 16) * 64;
  for (uint i = 0; i < 2; i++)
    xmx_stage_tile(dst + sg_id() * 128 + i * 64, src + offset + i * 64, row < count);
}

// 128 work-items (16 8-lane sub-groups) compute 128 tokens by 128 columns, 32x32 per sub-group.
// K is a multiple of 32. Double-buffered 32 KiB SLM overlaps staging with DPAS.
REQD_XMX_SG __kernel void gemm_packed(__global const uint *W, __global const uint *X, uint N, uint K,
                                      __global const uint *ntok, uint first, uint rows, __global float *Y,
                                      uint ldy, uint yhalf, __global ushort *Y2, uint band, uint y2_r0, uint y2_r1) {
  const uint T = live_rows(ntok, first, rows);
  uint gn = get_group_id(0), gt = get_group_id(1);
  if (band) {
    const uint nb = get_num_groups(0), tb = get_num_groups(1), g = gn + gt * nb;
    const uint b = g / (band * tb), r = g % (band * tb), w = min(band, nb - b * band);
    gn = b * band + r % w;
    gt = r / w;
  }
  const uint t0 = gt * 128, n0 = gn * 128;
  if (t0 >= T || n0 >= N) return;
  const uint tx = (sg_id() / 4) * 4, nx = (sg_id() % 4) * 4;
  __local uint a[2][2048], b[2][2048];
  float8 acc[4][4] = {0};
  stage(a[0], X, t0, T, K, 0);
  stage(b[0], W, n0, N, K, 0);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint k = 0; k < K; k += 32) {
    const uint cur = (k / 32) & 1;
    if (k + 32 < K) {
      stage(a[cur ^ 1], X, t0, T, K, k + 32);
      stage(b[cur ^ 1], W, n0, N, K, k + 32);
    }
#pragma unroll
    for (uint h = 0; h < 2; h++) {
      int8 w[4];
#pragma unroll
      for (uint j = 0; j < 4; j++) w[j] = xmx_read_tile(b[cur] + (nx + j) * 128 + h * 64);
#pragma unroll
      for (uint i = 0; i < 4; i++) {
        int8 x = xmx_read_tile(a[cur] + (tx + i) * 128 + h * 64);
#pragma unroll
        for (uint j = 0; j < 4; j++) acc[i][j] = DPAS(x, w[j], acc[i][j]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const uint p0 = Y2 ? max(first, y2_r0) : 0u;
  const uint p1 = Y2 ? min(first + T, y2_r1) : 0u;
#pragma unroll
  for (uint i = 0; i < 4; i++)
#pragma unroll
    for (uint j = 0; j < 4; j++)
      store_tile(acc[i][j], first + t0 + (tx + i) * 8, n0 + (nx + j) * 8, first + T, N, Y, ldy,
                 yhalf, 0, 1.0f, Y2, p0, p1);
}
#endif

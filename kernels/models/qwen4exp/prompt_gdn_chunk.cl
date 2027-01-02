// Qwen prompt convolution and WY recurrence. Each run owns a slot and a range of chunks.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "plan.h"

#define GDN_CHUNK 64
#define GDN_K Q_GDN_D
#define GDN_V Q_GDN_D
#include "wy_chunk.h"

static inline float fast_silu(float x) { return x * native_recip(1.0f + exp(-x)); }

// Grid: (2 * nkh + nvh, ceil(T / 64), runs), local: 64 (2 channels/lane = Q_GDN_D channels per head).
// Sliding-window causal conv1d + SiLU + per-head Q/K L2 norm -> fp16 u16.
REQD_SG __kernel void p_gdn_conv_norm_f16(__global const float *m, __global const float *w,
                                          __global const float *state, ulong slot_stride, uint nkh, uint nvh,
                                          __global const PromptPlan *runs, __global half *u16) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint nch = (2 * nkh + nvh) * Q_GDN_D;
  const uint h = get_group_id(0), ch0 = h * Q_GDN_D + get_local_id(0) * 2;
  __global const float *mr = m + (ulong)run->row0 * nch + ch0;
  __global half *ur = u16 + (ulong)(run->row0 + chunk0) * nch + ch0;
  __global const float *st = state + run->slot * slot_stride + ch0;
  const float4 w0 = vload4(0, w + ch0 * Q_GDN_CONV);
  const float4 w1 = vload4(0, w + (ch0 + 1) * Q_GDN_CONV);

  #define LOAD_CONV_ROW(t_row)                                                                           \
    (((int)(t_row) >= 0)                                                                                 \
         ? vload2(0, mr + (ulong)(t_row) * nch)                                                          \
         : vload2(0, st + (ulong)((run->pos0 + (uint)((int)Q_GDN_HIST + (int)(t_row))) % Q_GDN_HIST) * nch))

  float2 m0 = LOAD_CONV_ROW((int)chunk0 - 3);
  float2 m1 = LOAD_CONV_ROW((int)chunk0 - 2);
  float2 m2 = LOAD_CONV_ROW((int)chunk0 - 1);
  #undef LOAD_CONV_ROW

  __local float4 red[2][4];
  const uint sg = sg_id(), lane = sg_lane();
  #define CONV_ACC(a, b, c, d)                                                              \
    ((float2)(w0.x * (a).x + w0.y * (b).x + w0.z * (c).x + w0.w * (d).x,                    \
              w1.x * (a).y + w1.y * (b).y + w1.z * (c).y + w1.w * (d).y))

  for (uint lt = 0; lt < len; lt += 4) {
    const float2 r0 = vload2(0, mr + (ulong)(chunk0 + lt) * nch);
    const float2 r1 = (lt + 1 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 1) * nch) : (float2)(0.0f);
    const float2 r2 = (lt + 2 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 2) * nch) : (float2)(0.0f);
    const float2 r3 = (lt + 3 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 3) * nch) : (float2)(0.0f);
    const float2 acc0 = CONV_ACC(m0, m1, m2, r0);
    const float2 acc1 = CONV_ACC(m1, m2, r0, r1);
    const float2 acc2 = CONV_ACC(m2, r0, r1, r2);
    const float2 acc3 = CONV_ACC(r0, r1, r2, r3);
    float2 v0 = (float2)(fast_silu(acc0.x), fast_silu(acc0.y));
    float2 v1 = (float2)(fast_silu(acc1.x), fast_silu(acc1.y));
    float2 v2 = (float2)(fast_silu(acc2.x), fast_silu(acc2.y));
    float2 v3 = (float2)(fast_silu(acc3.x), fast_silu(acc3.y));
    if (h < 2 * nkh) {
      const float4 s_sg = (float4)(
          sg_sum(v0.x * v0.x + v0.y * v0.y), sg_sum(v1.x * v1.x + v1.y * v1.y),
          sg_sum(v2.x * v2.x + v2.y * v2.y), sg_sum(v3.x * v3.x + v3.y * v3.y));
      const uint buf = (lt >> 2) & 1;
      if (lane == 0) red[buf][sg] = s_sg;
      barrier(CLK_LOCAL_MEM_FENCE);
      const float4 tot = (red[buf][0] + red[buf][1]) + (red[buf][2] + red[buf][3]);
      v0 *= rsqrt(tot.x + Q_EPS);
      v1 *= rsqrt(tot.y + Q_EPS);
      v2 *= rsqrt(tot.z + Q_EPS);
      v3 *= rsqrt(tot.w + Q_EPS);
    }
    vstore_half2(v0, 0, ur + (ulong)(lt + 0) * nch);
    if (lt + 1 < len) vstore_half2(v1, 0, ur + (ulong)(lt + 1) * nch);
    if (lt + 2 < len) vstore_half2(v2, 0, ur + (ulong)(lt + 2) * nch);
    if (lt + 3 < len) vstore_half2(v3, 0, ur + (ulong)(lt + 3) * nch);
    m0 = r1;
    m1 = r2;
    m2 = r3;
  }
  #undef CONV_ACC
}

static inline uint chunk_offset(__global const PromptPlan *runs) {
  uint off = 0;
  for (uint r = 0; r < get_group_id(2); r++) off += (runs[r].n + GDN_CHUNK - 1) / GDN_CHUNK;
  return off;
}

// Grid: (nvh, ceil(T / 64), runs), local: 128 (8 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdn_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nkh, uint nvh,
                                    __global const PromptPlan *runs, __global half *wu16, ulong wu_stride,
                                    __global half *kt16, __global float *gam, uint max_chunks) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  __local WyScratch scratch;
  __global half *u = wu16 + nvh * wu_stride * Q_GDN_D;
  wy_prepare(u16, nch, gb, nkh, nvh, first, len, chunk_offset(runs) + get_group_id(1), wu16, u, wu_stride, kt16,
             gam, max_chunks, &scratch);
}

// Grid: (nvh, Q_GDN_D / 32, runs), local: 64 (4 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdn_state_recur(__global const half *u16, uint nch, __global half *wu16, ulong wu_stride,
                                        __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                        __global const PromptPlan *runs, __global half *raw16,
                                        __global const half *kt16, __global const float *gam, uint max_chunks) {
  __local float red[2][4][32][16];
  __global const PromptPlan *run = runs + get_group_id(2);
  if (!run->n) return;
  __global half *u = wu16 + nvh * wu_stride * Q_GDN_D;
  wy_recur(u16, nch, wu16, u, wu_stride, S + run->slot * slot_stride, nkh, nvh, run->row0, run->n,
           chunk_offset(runs), raw16, kt16, gam, max_chunks, red);
}

// Grid: (nvh, ceil(T / 64), runs), local: 64 (4 sub-groups x 16 lanes; each sg handles symmetric row-pair {sg, 7 - sg}).
// Fuses p_gdn_out (RMSNorm * ssm_norm * sigmoid(z16) -> fp16 o16) into intra-chunk output via dpas_f16 (k=16).
REQD_SG __kernel void p_gdn_intra_out(__global const half *u16, uint nch, __global const float *gb,
                                      __global const half *wu16, ulong wu_stride, uint nkh, uint nvh,
                                      __global const PromptPlan *runs, __global const half *raw16,
                                      __global const half *z16, __global const float *norm, __global half *o16) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float exp_g[GDN_CHUNK];
  exp_g[lid] = (lid < len) ? exp(gb[(ulong)(first + lid) * 2 * nvh + h]) : 1.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint pitch_raw = nvh * Q_GDN_D * 2, w_d = Q_GDN_D * 2;
  __global const half *u = wu16 + nvh * wu_stride * Q_GDN_D;
  __global const half *z_base = z16 + ((ulong)first * nvh + h) * Q_GDN_D;
  __global ushort *o16_base = (__global ushort *)(o16 + ((ulong)first * nvh + h) * Q_GDN_D);

  for (uint pass = 0; pass < 2; pass++) {
    const uint rb_idx = pass ? (7 - sg) : sg;
    const uint r_sg = rb_idx * 8;
    if (r_sg >= len) continue;
    float8 out[Q_GDN_D / 16];
    wy_intra(u16, nch, u, wu_stride, nkh, nvh, first, len, raw16, exp_g, r_sg, out);
    // The second square rounds first. Contracting it instead can move the gated result across an FP16 midpoint.
    float8 sq = fma(out[0], out[0], out[1] * out[1]);
    __attribute__((opencl_unroll_hint)) for (uint i = 2; i < Q_GDN_D / 16; ++i) sq = fma(out[i], out[i], sq);
    float8 inv_rms;
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; ++i)
      inv_rms[i] = rsqrt(sg_sum(sq[i]) / (float)Q_GDN_D + Q_EPS);
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < Q_GDN_D / 16; ++i) {
      const int x = (int)(16 * i);
      const float8 zv = convert_float8(as_half8(sg_load_16b_8x16(z_base, w_d, len, pitch_raw, x, (int)r_sg)));
      const float8 value = out[i] * inv_rms * norm[x + lane] * native_recip(1.0f + exp(-zv));
      ushort dst[8];
      vstore8(as_ushort8(convert_half8(value)), 0, dst);
      sg_store_rows8(o16_base, w_d, len, pitch_raw, x, r_sg, dst);
    }
  }
}

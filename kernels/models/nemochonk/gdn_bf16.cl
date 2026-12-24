// BF16 Gated Delta Product: head-major updates, FP32 recurrence and SiLU before RMSNorm.
#define GDN_K 128
#define GDN_V 64
#define GDN_U 3
#define GDN_PARTS 4
#include "gdn.h"
#include "gdn_prompt.inc"
#include "nano_hc.h"
#include "step.h"

__kernel void gdn_project(__global const float *m, __global ushort *x) {
  ulong i = get_group_id(1) * get_global_size(0) + get_global_id(0);
  x[i] = f32_to_bf16(m[i]);
}

static inline uint gdn_first(__global const StepPlan *step, uint t) {
  while (t && step->rows[t - 1].slot == step->rows[t].slot) --t;
  return t;
}

// The three projection weights are separate checkpoint spans. The convolution and its
// activation each round to BF16; normalize queries and keys only after that rounding.
REQD_SG __kernel void gdn_conv_bf16(__global const ushort *x, __global const ushort *qw,
                                    __global const ushort *kw, __global const ushort *vw,
                                    __global const ushort *history, __global float *u, uint q_width,
                                    __global const StepPlan *step, ulong stride) {
  __local float red[64];
  uint c = get_global_id(0), t = get_group_id(1);
  const uint channels = get_global_size(0), end_k = (1 + GDN_U) * q_width;
  uint first = 0;
  if (step) {
    history += step->rows[t].slot * (stride / sizeof(ushort));
    first = step->window ? gdn_first(step, t) : t;
    x += first * channels;
  }
  __global const ushort *w = c < q_width ? qw + c * 4 :
                             c < end_k ? kw + (c - q_width) * 4 : vw + (c - end_k) * 4;
  float4 taps, values;
  for (uint i = 0; i < 4; i++) {
    uint r = t - first + i;
    taps[i] = bf16_to_f32(w[i]);
    values[i] = bf16_to_f32(r < 3 ? history[r * channels + c] : x[(r - 3) * channels + c]);
  }
  float a = hc_round(gdn_conv4(taps, values));
  float v = hc_round(a / (1.0f + exp(-a)));
  if (c < end_k) v *= rsqrt(wg_sum(v * v, red) + 1e-6f);
  u[t * channels + c] = v;
}

// Chunked prompt conv1d + SiLU + Q/K L2 norm: 1 workgroup processes 64 tokens sequentially in registers.
// Grid: (channels / 128, ceil(rows / 64), 1), local: 128.
REQD_SG __kernel void p_gdn_conv_bf16(__global const ushort *x, __global const ushort *qw,
                                      __global const ushort *kw, __global const ushort *vw,
                                      __global const ushort *history, __global float *u, uint q_width,
                                      uint rows) {
  __local float red[64];
  const uint c = get_group_id(0) * 128 + get_local_id(0);
  const uint t0 = get_group_id(1) * 64;
  if (t0 >= rows) return;
  const uint len = min(64u, rows - t0);
  const uint channels = get_num_groups(0) * 128;
  const uint end_k = (1 + GDN_U) * q_width;
  __global const ushort *w = c < q_width ? qw + c * 4 :
                             c < end_k ? kw + (c - q_width) * 4 : vw + (c - end_k) * 4;
  const float4 taps = (float4)(bf16_to_f32(w[0]), bf16_to_f32(w[1]), bf16_to_f32(w[2]), bf16_to_f32(w[3]));
#define LOAD_X(r) bf16_to_f32((r) < 0 ? history[(uint)((r) + 3) * channels + c] : x[(ulong)(r) * channels + c])
  float v0 = LOAD_X((int)t0 - 3);
  float v1 = LOAD_X((int)t0 - 2);
  float v2 = LOAD_X((int)t0 - 1);
#undef LOAD_X
  for (uint dt = 0; dt < len; dt++) {
    const uint t = t0 + dt;
    float v3 = bf16_to_f32(x[(ulong)t * channels + c]);
    float a = hc_round(gdn_conv4(taps, (float4)(v0, v1, v2, v3)));
    float v = hc_round(a / (1.0f + exp(-a)));
    if (c < end_k) v *= rsqrt(wg_sum(v * v, red) + 1e-6f);
    u[(ulong)t * channels + c] = v;
    v0 = v1; v1 = v2; v2 = v3;
  }
}

__kernel void gdn_save_bf16(__global const ushort *x, uint rows, __global ushort *history,
                            __global const StepPlan *step, ulong stride, __global ushort *snapshots) {
  uint c = get_global_id(0), channels = get_global_size(0);
  if (step) {
    uint t = get_group_id(1);
    history += step->rows[t].slot * (stride / sizeof(ushort));
    uint first = snapshots ? gdn_first(step, t) : t;
    x += first * channels;
    rows = t - first + 1;
  }
  __global ushort *dst = snapshots ? snapshots + get_group_id(1) * (stride / sizeof(ushort)) : history;
  for (uint i = 0; i < 3; i++) {
    uint r = rows + i;
    dst[i * channels + c] = r < 3 ? history[r * channels + c] : x[(r - 3) * channels + c];
  }
}

__kernel void gdn_gates_bf16(__global const float *a, __global const float *b, __global const ushort *log_a,
                             __global const ushort *dt, __global float *gb, uint heads) {
  uint h = get_local_id(0), t = get_group_id(1);
  if (h >= heads) return;
  gb += t * heads * (1 + GDN_U);
  float x = hc_round(a[t * heads + h]) + bf16_to_f32(dt[h]);
  gb[h] = -exp(bf16_to_f32(log_a[h])) * (x > 20.0f ? x : log1p(exp(x)));
  for (uint i = 0; i < GDN_U; i++)
    gb[heads + h * GDN_U + i] = hc_gate(hc_round(b[(t * heads + h) * GDN_U + i]));
}

// One group per run and value head carries the column across all three updates of each row.
REQD_SG __kernel void gdn_decode(__global const float *u, __global const float *gb, __global float *state,
                                 __global float *raw, __global const StepPlan *step, ulong stride,
                                 __global float *snapshots) {
  __local float q[GDN_K], k[GDN_U * GDN_K];
  const uint heads = get_num_groups(0), q_width = heads * GDN_K;
  uint t = get_group_id(1);
  if (snapshots && t && step->rows[t - 1].slot == step->rows[t].slot) return;
  stride /= sizeof(float);
  if (step) state += step->rows[t].slot * stride;
  uint h = get_group_id(0), lid = get_local_id(0), j = lid / GDN_PARTS, p = lid % GDN_PARTS;
  uint col = (h * GDN_V + j) * GDN_K;
  float s[GDN_PER], out = 0;
  gdn_load(state + col, p, s);
  for (;;) {
    __global const float *x = u + t * heads * (GDN_K + GDN_U * (GDN_K + GDN_V));
    __global const float *g = gb + t * heads * (1 + GDN_U);
    if (lid < GDN_K) q[lid] = x[h * GDN_K + lid];
    for (uint i = lid; i < GDN_U * GDN_K; i += get_local_size(0))
      k[i] = x[q_width + h * GDN_U * GDN_K + i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = 0; i < GDN_U; i++) {
      float v = x[(1 + GDN_U) * q_width + (h * GDN_U + i) * GDN_V + j];
      out = gdn_step(s, p, k + i * GDN_K, q, v, i ? 1.0f : exp(g[h]), g[heads + h * GDN_U + i]);
    }
    gdn_store((snapshots ? snapshots + t * stride : state) + col, p, s);
    if (!p) raw[(t * heads + h) * GDN_V + j] = out * rsqrt((float)GDN_K);
    if (!snapshots || t + 1 == step->nrows || step->rows[t + 1].slot != step->rows[t].slot) break;
    ++t;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

REQD_SG __kernel void gdn_gated_bf16(__global const float *raw, __global const float *z,
                                     __global const ushort *norm, __global ushort *y) {
  __local float red[64];
  uint j = get_global_id(0), i = get_group_id(1) * get_global_size(0) + j;
  float gate = hc_round(z[i]);
  float v = hc_round(raw[i]) * (gate / (1.0f + exp(-gate)));
  y[i] = f32_to_bf16(v * hc_rms(v * v, GDN_V, 1e-5f, red) * bf16_to_f32(norm[j]));
}

// Fused gdn_conv_bf16 + gdn_save_bf16 for decode (both window=0 and window=1 with snapshots).
REQD_SG __kernel void gdn_conv_save_bf16(__global const ushort *x, __global const ushort *qw,
                                         __global const ushort *kw, __global const ushort *vw,
                                         __global ushort *history, __global float *u, uint q_width,
                                         __global const StepPlan *step, ulong stride,
                                         __global ushort *snapshots) {
  __local float red[64];
  const uint c = get_global_id(0), t = get_group_id(1);
  if (step && t >= step->nrows) return;
  const uint channels = get_global_size(0), end_k = (1 + GDN_U) * q_width;
  const ulong row_stride = stride / sizeof(ushort);
  if (step) history += step->rows[t].slot * row_stride;
  const uint first = (step && snapshots) ? gdn_first(step, t) : t;
  __global const ushort *xr = x + first * channels;
  __global const ushort *w = c < q_width ? qw + c * 4 :
                             c < end_k ? kw + (c - q_width) * 4 : vw + (c - end_k) * 4;
  ushort raw[4];
  const uint dt = t - first;
  for (uint i = 0; i < 4; i++) {
    uint r = dt + i;
    raw[i] = r < 3u ? history[r * channels + c] : xr[(r - 3u) * channels + c];
  }
  const float4 taps = (float4)(bf16_to_f32(w[0]), bf16_to_f32(w[1]), bf16_to_f32(w[2]), bf16_to_f32(w[3]));
  const float4 values = (float4)(bf16_to_f32(raw[0]), bf16_to_f32(raw[1]), bf16_to_f32(raw[2]), bf16_to_f32(raw[3]));
  float a = hc_round(gdn_conv4(taps, values));
  float v = hc_round(a / (1.0f + exp(-a)));
  if (c < end_k) v *= rsqrt(wg_sum(v * v, red) + 1e-6f);
  u[t * channels + c] = v;
  __global ushort *dst = snapshots ? snapshots + t * row_stride : history;
  dst[c] = raw[1];
  dst[channels + c] = raw[2];
  dst[2u * channels + c] = raw[3];
}

// Fused gdn_gates_bf16 + gdn_decode + gdn_gated_bf16 for decode (both window=0 and window=1 with snapshots).
// Grid: (heads, rows, 1), local: GDN_V * 4 = 256.
REQD_SG __kernel void gdn_decode_fused(__global const float *u, __global const float *a_in, __global const float *b_in,
                                       __global const ushort *log_a, __global const ushort *dt,
                                       __global float *state, __global const float *z_in, __global const ushort *norm,
                                       __global ushort *gated_out, __global const StepPlan *step, ulong stride,
                                       __global float *snapshots) {
  __local float q[GDN_K], k[GDN_U * GDN_K], raw_slm[GDN_V], red[64];
  __local float g_exp_loc, beta_loc[GDN_U];
  const uint heads = get_num_groups(0), q_width = heads * GDN_K;
  const uint h = get_group_id(0), lid = get_local_id(0);
  uint t = get_group_id(1);
  if (step && t >= step->nrows) return;
  if (snapshots && t && step->rows[t - 1].slot == step->rows[t].slot) return;
  const uint j = lid / GDN_PARTS, p = lid % GDN_PARTS;
  stride /= sizeof(float);
  if (step) state += step->rows[t].slot * stride;
  const uint col = (h * GDN_V + j) * GDN_K;
  float s[GDN_PER];
  gdn_load(state + col, p, s);
  for (;;) {
    if (lid == 0u) {
      float x = hc_round(a_in[t * heads + h]) + bf16_to_f32(dt[h]);
      float g = -exp(bf16_to_f32(log_a[h])) * (x > 20.0f ? x : log1p(exp(x)));
      g_exp_loc = exp(g);
      for (uint i = 0; i < GDN_U; i++)
        beta_loc[i] = hc_gate(hc_round(b_in[(t * heads + h) * GDN_U + i]));
    }
    __global const float *x = u + t * heads * (GDN_K + GDN_U * (GDN_K + GDN_V));
    if (lid < GDN_K) q[lid] = x[h * GDN_K + lid];
    for (uint i = lid; i < GDN_U * GDN_K; i += get_local_size(0))
      k[i] = x[q_width + h * GDN_U * GDN_K + i];
    barrier(CLK_LOCAL_MEM_FENCE);
    const float ge = g_exp_loc;
    float out = 0.0f;
    for (uint i = 0; i < GDN_U; i++) {
      float v = x[(1 + GDN_U) * q_width + (h * GDN_U + i) * GDN_V + j];
      out = gdn_step(s, p, k + i * GDN_K, q, v, i ? 1.0f : ge, beta_loc[i]);
    }
    gdn_store((snapshots ? snapshots + t * stride : state) + col, p, s);
    if (!p) raw_slm[j] = out * rsqrt((float)GDN_K);
    barrier(CLK_LOCAL_MEM_FENCE);
    float v_gated = 0.0f;
    if (lid < GDN_V) {
      const uint idx = (t * heads + h) * GDN_V + lid;
      const float gate = hc_round(z_in[idx]);
      v_gated = hc_round(raw_slm[lid]) * (gate / (1.0f + exp(-gate)));
    }
    const float rs = hc_rms(v_gated * v_gated, GDN_V, 1e-5f, red);
    if (lid < GDN_V) {
      const uint idx = (t * heads + h) * GDN_V + lid;
      gated_out[idx] = f32_to_bf16(v_gated * rs * bf16_to_f32(norm[h * GDN_V + lid]));
    }
    if (!snapshots || t + 1 == step->nrows || step->rows[t + 1].slot != step->rows[t].slot) break;
    ++t;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

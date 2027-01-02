// Small kernels every model uses.
#include "a8.h"
#if STEP_ROWS == 8
#include "activation.h"
#endif
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "nano_hc.h"
#include "xmx.h"

__kernel void sum_pair_bf16(__global const float *first, __global const float *second, __global ushort *out) {
  uint i = get_global_id(0);
  out[i] = f32_to_bf16(first[i] + second[i]);
}

__kernel void sum_pair_bf16_v4(__global const float *first, __global const float *second, __global ushort *out) {
  uint i4 = get_global_id(0);
  float4 s = vload4(i4, first) + vload4(i4, second);
  vstore4((ushort4)(f32_to_bf16(s.s0), f32_to_bf16(s.s1), f32_to_bf16(s.s2), f32_to_bf16(s.s3)), i4, out);
}

// BF16 static hyper-connections. Grids cover [streams * width, tokens] for the gather,
// one group per token for the read and RMSNorm, and [width, tokens] for the write.
__kernel void hc_embed_pair(__global const ushort *first, __global const ushort *second, uint width, uint streams,
                            __global ushort *R) {
  uint i = get_global_id(0), t = get_group_id(1), col = i % width;
  uint src = t * (width / 2) + col % (width / 2);
  R[(ulong)t * streams * width + i] = col < width / 2 ? first[src] : second[src];
}

__kernel void hc_embed_bf16(__global const ushort *table, __global const uint *ids, uint width, uint streams,
                            __global ushort *R) {
  uint i = get_global_id(0), t = get_group_id(1);
  R[(ulong)t * streams * width + i] = table[hc_source(ids[t], width, i)];
}

REQD_SG __kernel void hc_read_norm_bf16(__global const ushort *R, uint width, uint streams,
                                       __global const ushort *reader, __global const ushort *gamma, float eps,
                                       __global ushort *read, __global ushort *norm) {
  __local float red[64];
  ulong base = (ulong)get_group_id(0) * width;
  __global const ushort *rowR = R + base * streams;
  if (streams <= 4 && (width & 3u) == 0 && (width / 4) <= get_local_size(0) * 4) {
    float g[4];
    for (uint s = 0; s < streams; s++) g[s] = hc_round(hc_gate(bf16_to_f32(reader[s])));
    float4 vals[4];
    float ss = 0;
    uint k = 0;
    const uint n4 = width >> 2;
    for (uint i4 = get_local_id(0); i4 < n4; i4 += get_local_size(0), ++k) {
      float4 sum = (float4)(0.0f);
      for (uint s = 0; s < streams; s++) {
        ushort4 rv = vload4(i4, rowR + (ulong)s * width);
        float4 xf = (float4)(bf16_to_f32(rv.s0), bf16_to_f32(rv.s1), bf16_to_f32(rv.s2), bf16_to_f32(rv.s3));
        sum += xf * g[s];
      }
      ushort4 xb = (ushort4)(f32_to_bf16(sum.s0), f32_to_bf16(sum.s1), f32_to_bf16(sum.s2), f32_to_bf16(sum.s3));
      float4 xr = (float4)(bf16_to_f32(xb.s0), bf16_to_f32(xb.s1), bf16_to_f32(xb.s2), bf16_to_f32(xb.s3));
      vals[k] = xr;
      if (read) vstore4(xb, i4, read + base);
      ss += xr.s0 * xr.s0 + xr.s1 * xr.s1 + xr.s2 * xr.s2 + xr.s3 * xr.s3;
    }
    float rs = hc_rms(ss, width, eps, red);
    k = 0;
    for (uint i4 = get_local_id(0); i4 < n4; i4 += get_local_size(0), ++k) {
      ushort4 gv = vload4(i4, gamma);
      float4 gf = (float4)(bf16_to_f32(gv.s0), bf16_to_f32(gv.s1), bf16_to_f32(gv.s2), bf16_to_f32(gv.s3));
      float4 o = vals[k] * rs * gf;
      vstore4((ushort4)(f32_to_bf16(o.s0), f32_to_bf16(o.s1), f32_to_bf16(o.s2), f32_to_bf16(o.s3)),
              i4, norm + base);
    }
    return;
  }
  float ss = 0;
  for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
    float sum = 0.0f;
    for (uint s = 0; s < streams; s++)
      sum += bf16_to_f32(rowR[(ulong)s * width + i]) * hc_round(hc_gate(bf16_to_f32(reader[s])));
    float x = hc_round(sum);
    if (read) read[base + i] = f32_to_bf16(x);
    ss += x * x;
  }
  float rs = hc_rms(ss, width, eps, red);
  for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
    float x;
    if (read) {
      x = bf16_to_f32(read[base + i]);
    } else {
      float sum = 0.0f;
      for (uint s = 0; s < streams; s++)
        sum += bf16_to_f32(rowR[(ulong)s * width + i]) * hc_round(hc_gate(bf16_to_f32(reader[s])));
      x = hc_round(sum);
    }
    norm[base + i] = f32_to_bf16(x * rs * bf16_to_f32(gamma[i]));
  }
}

__kernel void hc_write_bf16(__global ushort *R, uint width, uint streams, __global const ushort *writer,
                            __global const ushort *retention, float max_forget, __global const ushort *block) {
  uint i4 = get_global_id(0);
  uint i = i4 * 4;
  ulong base = (ulong)get_group_id(1) * width;
  ushort4 bv = vload4(0, block + base + i);
  float4 y = (float4)(bf16_to_f32(bv.s0), bf16_to_f32(bv.s1), bf16_to_f32(bv.s2), bf16_to_f32(bv.s3));
  __global ushort *rowR = R + base * streams;
  for (uint s = 0; s < streams; s++) {
    float gain = hc_gain(bf16_to_f32(writer[s]));
    float keep = 1.0f;
    if (retention) {
      keep = hc_round(1.0f - max_forget * hc_gate(-bf16_to_f32(retention[s])));
      gain = hc_round(gain);
    }
    ushort4 rv = vload4(0, rowR + (ulong)s * width + i);
    float4 x = (float4)(bf16_to_f32(rv.s0), bf16_to_f32(rv.s1), bf16_to_f32(rv.s2), bf16_to_f32(rv.s3));
    if (retention) {
      x = (float4)(hc_round(x.s0 * keep), hc_round(x.s1 * keep), hc_round(x.s2 * keep), hc_round(x.s3 * keep));
    }
    float4 out = x + gain * y;
    vstore4((ushort4)(f32_to_bf16(out.s0), f32_to_bf16(out.s1), f32_to_bf16(out.s2), f32_to_bf16(out.s3)),
            0, rowR + (ulong)s * width + i);
  }
}

// Match wg_sum's order across subgroups. The fused readers never overwrite these partials.
static inline float hc_finish_rms(__local const float *red, uint width, float eps) {
  float ss = 0.0f;
  for (uint i = 0; i < get_num_sub_groups(); ++i) ss += red[i];
  return rsqrt(ss / (float)width + eps);
}

// Specialized 1-reader fused hc_write + hc_read_norm: subgroup-parallel exp() broadcast, single-barrier RMS.
REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void hc_write_read_norm_1(
    __global ushort *R, uint width, uint streams,
    __global const ushort *writer, __global const ushort *retention, float max_forget, __global const ushort *block,
    __global const ushort *reader1, __global const ushort *gamma1, float eps, __global ushort *norm1) {
  __local float red[16];
  const uint lid = get_local_id(0), lane = sg_lane();
  float g_l = 0.0f, kp_l = 1.0f, r1_l = 0.0f;
  if (lane < streams) {
    g_l = hc_gain(bf16_to_f32(writer[lane]));
    if (retention) {
      kp_l = hc_round(1.0f - max_forget * hc_gate(-bf16_to_f32(retention[lane])));
      g_l = hc_round(g_l);
    }
    r1_l = hc_round(hc_gate(bf16_to_f32(reader1[lane])));
  }
  float gain[4], keep[4], g1[4];
  for (uint s = 0; s < streams; s++) {
    gain[s] = sub_group_broadcast(g_l, s);
    keep[s] = sub_group_broadcast(kp_l, s);
    g1[s] = sub_group_broadcast(r1_l, s);
  }
  const ulong base = (ulong)get_group_id(0) * width;
  __global ushort *rowR = R + base * streams;
  const uint n4 = width >> 2;
  float4 vals1[4];
  float ss1 = 0.0f;
  uint k = 0;
  for (uint i4 = lid; i4 < n4; i4 += get_local_size(0), ++k) {
    ushort4 bv = vload4(i4, block + base);
    float4 y = (float4)(bf16_to_f32(bv.s0), bf16_to_f32(bv.s1), bf16_to_f32(bv.s2), bf16_to_f32(bv.s3));
    float4 sum1 = (float4)(0.0f);
    for (uint s = 0; s < streams; s++) {
      ushort4 rv = vload4(i4, rowR + (ulong)s * width);
      float4 x = (float4)(bf16_to_f32(rv.s0), bf16_to_f32(rv.s1), bf16_to_f32(rv.s2), bf16_to_f32(rv.s3));
      if (retention) {
        const float kp = keep[s];
        x = (float4)(hc_round(x.s0 * kp), hc_round(x.s1 * kp), hc_round(x.s2 * kp), hc_round(x.s3 * kp));
      }
      float4 out = x + gain[s] * y;
      ushort4 out_b = (ushort4)(f32_to_bf16(out.s0), f32_to_bf16(out.s1), f32_to_bf16(out.s2), f32_to_bf16(out.s3));
      vstore4(out_b, i4, rowR + (ulong)s * width);
      float4 out_f = (float4)(bf16_to_f32(out_b.s0), bf16_to_f32(out_b.s1), bf16_to_f32(out_b.s2), bf16_to_f32(out_b.s3));
      sum1 += out_f * g1[s];
    }
    ushort4 xb1 = (ushort4)(f32_to_bf16(sum1.s0), f32_to_bf16(sum1.s1), f32_to_bf16(sum1.s2), f32_to_bf16(sum1.s3));
    float4 xr1 = (float4)(bf16_to_f32(xb1.s0), bf16_to_f32(xb1.s1), bf16_to_f32(xb1.s2), bf16_to_f32(xb1.s3));
    vals1[k] = xr1;
    ss1 += xr1.s0 * xr1.s0 + xr1.s1 * xr1.s1 + xr1.s2 * xr1.s2 + xr1.s3 * xr1.s3;
  }
  ss1 = sub_group_reduce_add(ss1);
  if (lane == 0u) red[sg_id()] = ss1;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rs1 = hc_finish_rms(red, width, eps);
  k = 0;
  for (uint i4 = lid; i4 < n4; i4 += get_local_size(0), ++k) {
    ushort4 gv = vload4(i4, gamma1);
    float4 gf = (float4)(bf16_to_f32(gv.s0), bf16_to_f32(gv.s1), bf16_to_f32(gv.s2), bf16_to_f32(gv.s3));
    float4 o = vals1[k] * rs1 * gf;
    vstore4((ushort4)(f32_to_bf16(o.s0), f32_to_bf16(o.s1), f32_to_bf16(o.s2), f32_to_bf16(o.s3)), i4, norm1 + base);
  }
}

// Fused hc_write_bf16 + hc_read_norm_bf16 (+ optional second reader/norm). Rounds updated residual streams to BF16
// before reading them back; eliminates re-reading R across consecutive layers.
REQD_SG __kernel void hc_write_read_norm_bf16(
    __global ushort *R, uint width, uint streams,
    __global const ushort *writer, __global const ushort *retention, float max_forget, __global const ushort *block,
    __global const ushort *reader1, __global const ushort *gamma1, float eps, __global ushort *norm1,
    __global const ushort *reader2, __global const ushort *gamma2, __global ushort *norm2) {
  __local float red[64];
  const ulong base = (ulong)get_group_id(0) * width;
  __global ushort *rowR = R + base * streams;
  if (streams <= 4 && (width & 3u) == 0 && (width / 4) <= get_local_size(0) * 4) {
    float gain[4], keep[4], g1[4], g2[4];
    for (uint s = 0; s < streams; s++) {
      float g = hc_gain(bf16_to_f32(writer[s]));
      float kp = 1.0f;
      if (retention) {
        kp = hc_round(1.0f - max_forget * hc_gate(-bf16_to_f32(retention[s])));
        g = hc_round(g);
      }
      gain[s] = g;
      keep[s] = kp;
      g1[s] = hc_round(hc_gate(bf16_to_f32(reader1[s])));
      if (reader2) g2[s] = hc_round(hc_gate(bf16_to_f32(reader2[s])));
    }
    const uint n4 = width >> 2;
    float4 vals1[4], vals2[4];
    float ss1 = 0.0f, ss2 = 0.0f;
    uint k = 0;
    for (uint i4 = get_local_id(0); i4 < n4; i4 += get_local_size(0), ++k) {
      ushort4 bv = vload4(i4, block + base);
      float4 y = (float4)(bf16_to_f32(bv.s0), bf16_to_f32(bv.s1), bf16_to_f32(bv.s2), bf16_to_f32(bv.s3));
      float4 sum1 = (float4)(0.0f), sum2 = (float4)(0.0f);
      for (uint s = 0; s < streams; s++) {
        ushort4 rv = vload4(i4, rowR + (ulong)s * width);
        float4 x = (float4)(bf16_to_f32(rv.s0), bf16_to_f32(rv.s1), bf16_to_f32(rv.s2), bf16_to_f32(rv.s3));
        if (retention) {
          x = (float4)(hc_round(x.s0 * keep[s]), hc_round(x.s1 * keep[s]), hc_round(x.s2 * keep[s]), hc_round(x.s3 * keep[s]));
        }
        float4 out = x + gain[s] * y;
        ushort4 out_b = (ushort4)(f32_to_bf16(out.s0), f32_to_bf16(out.s1), f32_to_bf16(out.s2), f32_to_bf16(out.s3));
        vstore4(out_b, i4, rowR + (ulong)s * width);
        float4 out_f = (float4)(bf16_to_f32(out_b.s0), bf16_to_f32(out_b.s1), bf16_to_f32(out_b.s2), bf16_to_f32(out_b.s3));
        sum1 += out_f * g1[s];
        if (reader2) sum2 += out_f * g2[s];
      }
      ushort4 xb1 = (ushort4)(f32_to_bf16(sum1.s0), f32_to_bf16(sum1.s1), f32_to_bf16(sum1.s2), f32_to_bf16(sum1.s3));
      float4 xr1 = (float4)(bf16_to_f32(xb1.s0), bf16_to_f32(xb1.s1), bf16_to_f32(xb1.s2), bf16_to_f32(xb1.s3));
      vals1[k] = xr1;
      ss1 += xr1.s0 * xr1.s0 + xr1.s1 * xr1.s1 + xr1.s2 * xr1.s2 + xr1.s3 * xr1.s3;
      if (reader2) {
        ushort4 xb2 = (ushort4)(f32_to_bf16(sum2.s0), f32_to_bf16(sum2.s1), f32_to_bf16(sum2.s2), f32_to_bf16(sum2.s3));
        float4 xr2 = (float4)(bf16_to_f32(xb2.s0), bf16_to_f32(xb2.s1), bf16_to_f32(xb2.s2), bf16_to_f32(xb2.s3));
        vals2[k] = xr2;
        ss2 += xr2.s0 * xr2.s0 + xr2.s1 * xr2.s1 + xr2.s2 * xr2.s2 + xr2.s3 * xr2.s3;
      }
    }
    float rs1 = hc_rms(ss1, width, eps, red);
    k = 0;
    for (uint i4 = get_local_id(0); i4 < n4; i4 += get_local_size(0), ++k) {
      ushort4 gv = vload4(i4, gamma1);
      float4 gf = (float4)(bf16_to_f32(gv.s0), bf16_to_f32(gv.s1), bf16_to_f32(gv.s2), bf16_to_f32(gv.s3));
      float4 o = vals1[k] * rs1 * gf;
      vstore4((ushort4)(f32_to_bf16(o.s0), f32_to_bf16(o.s1), f32_to_bf16(o.s2), f32_to_bf16(o.s3)), i4, norm1 + base);
    }
    if (reader2) {
      barrier(CLK_LOCAL_MEM_FENCE);
      float rs2 = hc_rms(ss2, width, eps, red);
      k = 0;
      for (uint i4 = get_local_id(0); i4 < n4; i4 += get_local_size(0), ++k) {
        ushort4 gv = vload4(i4, gamma2);
        float4 gf = (float4)(bf16_to_f32(gv.s0), bf16_to_f32(gv.s1), bf16_to_f32(gv.s2), bf16_to_f32(gv.s3));
        float4 o = vals2[k] * rs2 * gf;
        vstore4((ushort4)(f32_to_bf16(o.s0), f32_to_bf16(o.s1), f32_to_bf16(o.s2), f32_to_bf16(o.s3)), i4, norm2 + base);
      }
    }
    return;
  }
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
    float y = bf16_to_f32(block[base + i]);
    float sum1 = 0.0f, sum2 = 0.0f;
    for (uint s = 0; s < streams; s++) {
      float x = bf16_to_f32(rowR[(ulong)s * width + i]);
      float out = hc_update_bf16(x, y, hc_gain(bf16_to_f32(writer[s])), retention, max_forget, s);
      ushort out_b = f32_to_bf16(out);
      rowR[(ulong)s * width + i] = out_b;
      float out_f = bf16_to_f32(out_b);
      sum1 += out_f * hc_round(hc_gate(bf16_to_f32(reader1[s])));
      if (reader2) sum2 += out_f * hc_round(hc_gate(bf16_to_f32(reader2[s])));
    }
    float x1 = hc_round(sum1);
    ss1 += x1 * x1;
    if (reader2) {
      float x2 = hc_round(sum2);
      ss2 += x2 * x2;
    }
  }
  float rs1 = hc_rms(ss1, width, eps, red);
  for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
    float sum1 = 0.0f;
    for (uint s = 0; s < streams; s++)
      sum1 += bf16_to_f32(rowR[(ulong)s * width + i]) * hc_round(hc_gate(bf16_to_f32(reader1[s])));
    norm1[base + i] = f32_to_bf16(hc_round(sum1) * rs1 * bf16_to_f32(gamma1[i]));
  }
  if (reader2) {
    barrier(CLK_LOCAL_MEM_FENCE);
    float rs2 = hc_rms(ss2, width, eps, red);
    for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
      float sum2 = 0.0f;
      for (uint s = 0; s < streams; s++)
        sum2 += bf16_to_f32(rowR[(ulong)s * width + i]) * hc_round(hc_gate(bf16_to_f32(reader2[s])));
      norm2[base + i] = f32_to_bf16(hc_round(sum2) * rs2 * bf16_to_f32(gamma2[i]));
    }
  }
}

// a8 activations (a8.h): x[t * x_stride + i] for i < K, t < ntok, into rows at out + t * (K + K / 8). One sub-group
// per 32 values, two per lane: groups ceil(K / 32 ntok / 4), 64.
REQD_SG __kernel void quantize_a8(__global const float *x, uint K, uint x_stride, uint ntok, __global uchar *out) {
  uint units = K / 32;
  uint g = get_group_id(0) * 4 + sg_id();
  if (g >= units * ntok) return;
  uint t = g / units, u = g % units;
  a8_store(vload2(sg_lane(), x + (ulong)t * x_stride + 32 * u), out + (ulong)t * (K + K / 8), K, u);
}

// quantize_a8 of the last *nhead of *nrows rows of x (x_stride apart), into rows 0 .. *nhead - 1 of out: the rows a
// head reads. Groups ceil(K / 32 width / 4), 64.
REQD_SG __kernel void quantize_a8_last(__global const float *x, uint K, uint x_stride, __global const uint *nrows,
                                       __global const uint *nhead, __global uchar *out) {
  uint units = K / 32;
  uint g = get_group_id(0) * 4 + sg_id();
  const uint nh = *nhead;
  if (g >= units * nh) return;
  uint t = g / units, u = g % units;
  a8_store(vload2(sg_lane(), x + (ulong)(*nrows - nh + t) * x_stride + 32 * u), out + (ulong)t * (K + K / 8), K, u);
}

#include "topk.h"

// y[t * y_stride + r] = post(scale * W[r] . x_t) for a BF16 matrix of rows x K (K a multiple of 8 lpr) and f32
// activations, t < ntok <= BF_MAXT. post is the identity (mode 0), SiLU (1) or the sigmoid (2). lpr lanes share a row
// (16, 8, 4 or 2), so a sub-group takes 16 / lpr rows; work-groups hold 1 or 4 sub-groups (get_num_sub_groups()).
// Each lane reads 8 weights (16 bytes) at a time, and every token reuses them.
#define BF_MAXT STEP_ROWS
REQD_SG __kernel void matvec_bf16(__global const ushort *W, uint rows, uint K, __global const float *x, uint x_stride,
                                  uint ntok, __global float *y, uint y_stride, uint mode, float scale, uint lpr) {
  const uint lane = sg_lane(), sub = lane % lpr;
  uint r = (get_group_id(0) * get_num_sub_groups() + sg_id()) * (SG_SIZE / lpr) + lane / lpr;
  const bool valid = r < rows;
  if (!valid) r = rows - 1;
  __global const ushort *w = W + (ulong)r * K;
  float acc[BF_MAXT];
  for (uint t = 0; t < BF_MAXT; t++) acc[t] = 0.0f;
  for (uint k = 8 * sub; k < K; k += 8 * lpr) {
    ushort8 wv = vload8(0, w + k);
    float8 wf = (float8)(bf16_to_f32(wv.s0), bf16_to_f32(wv.s1), bf16_to_f32(wv.s2), bf16_to_f32(wv.s3),
                         bf16_to_f32(wv.s4), bf16_to_f32(wv.s5), bf16_to_f32(wv.s6), bf16_to_f32(wv.s7));
    for (uint t = 0; t < BF_MAXT; t++) {
      if (t >= ntok) break;
      float8 xv = vload8(0, x + (ulong)t * x_stride + k);
      acc[t] += dot(wf.lo, xv.lo) + dot(wf.hi, xv.hi);
    }
  }
  for (uint t = 0; t < BF_MAXT; t++) {
    if (t >= ntok) break;
    float a = acc[t];
    for (uint m = 1; m < lpr; m <<= 1) a += sub_group_shuffle_xor(a, m);
    a *= scale;
    if (mode == 1) a = silu(a);
    if (mode == 2) a = sigmoid(a);
    if (valid && sub == 0) y[(ulong)t * y_stride + r] = a;
  }
}

// The same for few, long rows: one work-group of 256 per row splits K (a multiple of 8) and sums through local
// memory; ntok <= BF_MAXT tokens share each weight read (x and y rows x_stride and y_stride apart). post and scale
// apply to rows below post_rows only (the hyper-connections' down product carries their 4 inject rows after its
// 320). Groups rows, 256.
REQD_SG __kernel void matvec_bf16_ks(__global const ushort *W, uint rows, uint K, __global const float *x, uint x_stride,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode, float scale,
                                     uint post_rows) {
  __local float red[BF_MAXT][16];
  const uint r = get_group_id(0), lid = get_local_id(0), ntok = *ntok_p;
  __global const ushort *w = W + (ulong)r * K;
  float acc[BF_MAXT];
  for (uint t = 0; t < BF_MAXT; t++) acc[t] = 0.0f;
  for (uint k = 8 * lid; k < K; k += 8 * 256) {
    ushort8 wv = vload8(0, w + k);
    float8 wf = (float8)(bf16_to_f32(wv.s0), bf16_to_f32(wv.s1), bf16_to_f32(wv.s2), bf16_to_f32(wv.s3),
                         bf16_to_f32(wv.s4), bf16_to_f32(wv.s5), bf16_to_f32(wv.s6), bf16_to_f32(wv.s7));
    for (uint t = 0; t < BF_MAXT; t++) {
      if (t >= ntok) break;
      float8 xv = vload8(0, x + (ulong)t * x_stride + k);
      acc[t] += dot(wf.lo, xv.lo) + dot(wf.hi, xv.hi);
    }
  }
  for (uint t = 0; t < BF_MAXT; t++) {
    if (t >= ntok) break;
    float a = sg_sum(acc[t]);
    if (sg_lane() == 0) red[t][sg_id()] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < ntok) {
    float a = 0.0f;
    for (uint i = 0; i < get_num_sub_groups(); i++) a += red[lid][i];
    if (r < post_rows) {
      a *= scale;
      if (mode == 1) a = silu(a);
      if (mode == 2) a = sigmoid(a);
    }
    y[(ulong)lid * y_stride + r] = a;
  }
}

// x's rows as bf16, for mv_xmx_bf16: xb[t][i] = bf16(x[t * x_stride + i]), i < K, t < *ntok (rows K apart).
// Groups (K / 64, width), 64.
__kernel void to_bf16_rows(__global const float *x, uint x_stride, uint K, __global const uint *ntok,
                           __global ushort *xb) {
  uint i = get_global_id(0), t = get_group_id(1);
  if (t >= *ntok || i >= K) return;
  xb[(ulong)t * K + i] = f32_to_bf16(x[(ulong)t * x_stride + i]);
}

// Each K slice owns every ksplit-th output row. The order of the dot products for one row stays fixed.
static inline float mv_sum(__local float red[][8][16], uint m, uint col, uint ksplit) {
  float v = 0.0f;
  __attribute__((opencl_unroll_hint(4))) for (uint q = 0; q < ksplit; q++) v += red[q][m][col];
  return v;
}

// y[t * y_stride + n] = post(scale * W[n] . xb[t]) on the XMX units, t < *ntok <= STEP_ROWS; post (mode as
// matvec_bf16_ks) applies to n < post_rows, whose values also go to yb as bf16 (rows post_rows apart) when yb is set.
// xb: bf16 rows of K (to_bf16_rows), read in tiles of 8 rows up to the tile that holds row *ntok - 1; the block reads'
// height is *ntok, so the last tile's rows past it come as zeros without a read of memory
// (docs/measurements/MEASUREMENTS.md#2026-11-11-products-read-the-steps-rows). W: N rows ldw apart. W, xb 64-byte
// aligned; K, ldw multiples of 32. Groups ceil(N / 16), 16 ksplit (ksplit <= 16, K / ksplit a multiple of 16);
// ksplit sub-groups (or pairs on 8-lane XMX) reduce in order. A tile's sums do not depend on the tiles after it.
// Group Y selects a STEP_ROWS input/output tile with its own live count. A decode step uses one tile.
#define MV_TILES (STEP_ROWS / 8)
#define MV_HALVES (16 / XMX_LANES)
REQD_XMX_SG __kernel void mv_xmx_bf16(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                      __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                      float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  const ulong row0 = (ulong)get_group_id(1) * STEP_ROWS;
  xb += row0 * K;
  if (y) y += row0 * y_stride;
  if (yb) yb += row0 * post_rows;
  __local float red[16][8][16];
  const uint lane = sg_lane(), s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const uint n0 = get_group_id(0) * 16 + ch * XMX_LANES, ntok = min(ntok_p[get_group_id(1)], (uint)STEP_ROWS), tiles = (ntok + 7) / 8;
  const uint kc = K / ksplit, k0 = kq * kc, kend = k0 + kc;
  float8 acc[MV_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) acc[t] = (float8)0.0f;
  uint k = k0;
#if MV_TILES == 1
  for (; k + 64u <= kend; k += 64u) {
    const int8 b0 = xmx_load_b(W, K, N, ldw, k +  0u, n0);
    const int8 b1 = xmx_load_b(W, K, N, ldw, k + 16u, n0);
    const int8 b2 = xmx_load_b(W, K, N, ldw, k + 32u, n0);
    const int8 b3 = xmx_load_b(W, K, N, ldw, k + 48u, n0);
    const xmx_a_t a0 = xmx_load_a8(xb, K, ntok, k +  0u, 0u);
    const xmx_a_t a1 = xmx_load_a8(xb, K, ntok, k + 16u, 0u);
    const xmx_a_t a2 = xmx_load_a8(xb, K, ntok, k + 32u, 0u);
    const xmx_a_t a3 = xmx_load_a8(xb, K, ntok, k + 48u, 0u);
    acc[0] = xmx_dpas_bf16(a0, b0, acc[0]);
    acc[0] = xmx_dpas_bf16(a1, b1, acc[0]);
    acc[0] = xmx_dpas_bf16(a2, b2, acc[0]);
    acc[0] = xmx_dpas_bf16(a3, b3, acc[0]);
  }
#endif
  for (; k + 32u <= kend; k += 32u) {
    const int8 b0 = xmx_load_b(W, K, N, ldw, k +  0u, n0);
    const int8 b1 = xmx_load_b(W, K, N, ldw, k + 16u, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a0 = xmx_load_a8(xb, K, ntok, k +  0u, 8 * t);
        const xmx_a_t a1 = xmx_load_a8(xb, K, ntok, k + 16u, 8 * t);
        acc[t] = xmx_dpas_bf16(a0, b0, acc[t]);
        acc[t] = xmx_dpas_bf16(a1, b1, acc[t]);
      }
    }
  }
  for (; k < kend; k += 16u) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane, col = ch * XMX_LANES + lane;
  // Each tile must finish reading red before the next tile overwrites it.
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint m = 0; m < 8; m++) red[kq][m][col] = r[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint m = kq; m < 8 && 8 * t + m < ntok; m += ksplit) {
      const uint row = 8 * t + m;
      float v = mv_sum(red, m, col, ksplit);
      if (n < post_rows) {
        v *= scale;
        if (mode == 1) v = silu(v);
        if (mode == 2) v = sigmoid(v);
      }
      if (n < N) y[(ulong)row * y_stride + n] = v;
      if (yb && n < post_rows) yb[(ulong)row * post_rows + n] = f32_to_bf16(v);
    }
    if (t + 1 < tiles) barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// The k largest of each row: row r of v (v_stride apart) into idx and val at r * k (indices increasing, offset added
// to each), its count at count[r], for r < *nrows. Groups (rows), TOPK_WG.
REQD_SG __kernel void topk_rows(__global const float *v, uint v_stride, uint n, uint k, uint offset,
                                __global const uint *nrows, __global uint *idx, __global float *val,
                                __global uint *count) {
  __local uint hist[TOPK_HIST];
  __local uint scan[TOPK_WG];
  __local ulong cand[TOPK_CAND];
  uint r = get_group_id(0);
  if (r >= *nrows) return;
  uint got = topk_select_few(v + (ulong)r * v_stride, n, k, offset, idx + (ulong)r * k, val + (ulong)r * k, hist, scan,
                             cand);
  if (get_local_id(0) == 0) count[r] = got;
}

#ifdef ENGINE_TEST_KERNELS
#include "swiglu.h"
// out[i] = silu(g[i]) * u[i], with the SwiGLU limit when built with one (swiglu.h).
__kernel void swiglu(__global const float *g, __global const float *u, __global float *out, uint n) {
  uint i = get_global_id(0);
  if (i < n) out[i] = SWIGLU(g[i], u[i]);
}
#endif

#if STEP_ROWS == 8
static inline float mv_dec_post(float v, uint mode, float scale) {
  v *= scale;
  if (mode == 1u) return silu(v);
  if (mode == 2u) return sigmoid(v);
  if (mode == 3u) return softcapped_relu2(v);
  return v;
}

// Split-K BF16 matvec. Two 8-lane XMX groups share a K slice on Xe-HPG.
// ksplit <= 8 (K / ksplit a multiple of 16), groups ceil(N / 16), local 16 * ksplit.
static inline void mv_xmx_bf16_ks_body(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                       uint ntok, __global float *y, uint y_stride, uint mode, float scale,
                                       uint ksplit, __global ushort *yb, uint yb_stride,
                                       __global float *y2, uint n0,
                                       __local float red[8][8][16]) {
  const uint lane = get_local_id(0) % 16u, kq = get_local_id(0) / 16u;
  const uint col = n0 + (lane - sg_lane());
  const uint kc = K / ksplit, k0 = kq * kc, kend = k0 + kc;
  float8 acc = (float8)0.0f;
  uint k = k0;
  for (; k + 32u <= kend; k += 32u) {
    const int8 b0 = xmx_load_b(W, K, N, ldw, k, col);
    const xmx_a_t a0 = xmx_load_a8(xb, K, ntok, k, 0u);
    const int8 b1 = xmx_load_b(W, K, N, ldw, k + 16u, col);
    const xmx_a_t a1 = xmx_load_a8(xb, K, ntok, k + 16u, 0u);
    acc = xmx_dpas_bf16_first(a0, b0, acc);
    acc = xmx_dpas_bf16(a1, b1, acc);
  }
  if (k < kend) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, col);
    const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 0u);
    acc = xmx_dpas_bf16_first(a, b, acc);
  }
  float r[8];
  vstore8(acc, 0, r);
  for (uint m = 0; m < 8; m++) red[kq][m][lane] = r[m];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint n = n0 + lane;
  if (n < N) {
    for (uint m = kq; m < ntok; m += ksplit) {
      float v = mv_sum(red, m, lane, ksplit);
      v = mv_dec_post(v, mode, scale);
      if (y) y[(ulong)m * y_stride + n] = v;
      if (y2) y2[(ulong)m * y_stride + n] = v;
      if (yb) yb[(ulong)m * yb_stride + n] = f32_to_bf16(v);
    }
  }
}

REQD_XMX_SG __kernel void mv_xmx_bf16_ks(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                         __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                         float scale, uint ksplit, __global ushort *yb, uint yb_stride,
                                         __global float *y2) {
  __local float red[8][8][16];
  mv_xmx_bf16_ks_body(W, N, K, ldw, xb, *ntok_p, y, y_stride, mode, scale, ksplit, yb, yb_stride, y2,
                      get_group_id(0) * 16u, red);
}

// Fused 6-projection GDP input matvec: wq, wk, wv (BF16 into projected), wo_gate (FP32 z), w_decay (FP32 a),
// w_beta (FP32 b), all sharing xb [rows, K]. Eliminates 5 launches and tail stalls per GDP layer.
REQD_XMX_SG __kernel void mv_xmx_bf16_ks_gdp6(
    __global const ushort *wq, uint nq, __global const ushort *wk, uint nk, __global const ushort *wv, uint nv,
    __global const ushort *wz, uint nz, __global const ushort *wa, uint na, __global const ushort *wb, uint nb,
    uint K, __global const ushort *xb, __global const uint *ntok_p, uint ksplit,
    __global ushort *proj, uint proj_stride, __global float *z_out, __global float *a_out, __global float *b_out) {
  __local float red[8][8][16];
  const uint gq = (nq + 15u) / 16u, gk = (nk + 15u) / 16u, gv = (nv + 15u) / 16u;
  const uint gz = (nz + 15u) / 16u, ga = (na + 15u) / 16u;
  uint gid = get_group_id(0);
  const uint ntok = *ntok_p;
  if (gid < gq) {
    mv_xmx_bf16_ks_body(wq, nq, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, proj, proj_stride, 0, gid * 16u, red);
  } else if ((gid -= gq) < gk) {
    mv_xmx_bf16_ks_body(wk, nk, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, proj + nq, proj_stride, 0, gid * 16u, red);
  } else if ((gid -= gk) < gv) {
    mv_xmx_bf16_ks_body(wv, nv, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, proj + nq + nk, proj_stride, 0, gid * 16u, red);
  } else if ((gid -= gv) < gz) {
    mv_xmx_bf16_ks_body(wz, nz, K, K, xb, ntok, z_out, nz, 0u, 1.f, ksplit, 0, 0, 0, gid * 16u, red);
  } else if ((gid -= gz) < ga) {
    mv_xmx_bf16_ks_body(wa, na, K, K, xb, ntok, a_out, na, 0u, 1.f, ksplit, 0, 0, 0, gid * 16u, red);
  } else {
    gid -= ga;
    mv_xmx_bf16_ks_body(wb, nb, K, K, xb, ntok, b_out, nb, 0u, 1.f, ksplit, 0, 0, 0, gid * 16u, red);
  }
}

// Fused 3-projection MQA QKV matvec: wq, wk, wv (all BF16), sharing xb [rows, K].
REQD_XMX_SG __kernel void mv_xmx_bf16_ks_qkv(
    __global const ushort *wq, uint nq, __global const ushort *wk, uint nk, __global const ushort *wv, uint nv,
    uint K, __global const ushort *xb, __global const uint *ntok_p, uint ksplit,
    __global ushort *q_out, __global ushort *k_out, __global ushort *v_out) {
  __local float red[8][8][16];
  const uint gq = (nq + 15u) / 16u, gk = (nk + 15u) / 16u;
  uint gid = get_group_id(0);
  const uint ntok = *ntok_p;
  if (gid < gq) {
    mv_xmx_bf16_ks_body(wq, nq, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, q_out, nq, 0, gid * 16u, red);
  } else if ((gid -= gq) < gk) {
    mv_xmx_bf16_ks_body(wk, nk, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, k_out, nk, 0, gid * 16u, red);
  } else {
    gid -= gk;
    mv_xmx_bf16_ks_body(wv, nv, K, K, xb, ntok, 0, 0, 0u, 1.f, ksplit, v_out, nv, 0, gid * 16u, red);
  }
}
#endif

#ifdef ENGINE_HPG
#include "activation.h"

#if STEP_ROWS > 16
#error "mv_bf16_ks_hpg and mv_bf16_hpg hold STEP_ROWS accumulators in registers"
#endif

static inline float bf16_hpg_post(float v, uint r, uint post_rows, float scale, uint mode) {
  if (r < post_rows) {
    v *= scale;
    if (mode == 1u) v = silu(v);
    if (mode == 2u) v = sigmoid(v);
    if (mode == 3u) v = softcapped_relu2(v);
  }
  return v;
}

static inline void bf16_row_accum(__global const ushort *wrow, __global const ushort *xb, uint K, uint ntok, uint k0,
                                  uint kend, float acc[STEP_ROWS]) {
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) acc[m] = 0.0f;
  uint k = k0;
  for (; k + 128u <= kend; k += 128u) {
    const uint4 wv = intel_sub_group_block_read4((__global const uint *)(wrow + k));
    const float w0 = as_float(wv.s0 << 16), w1 = as_float(wv.s0 & 0xffff0000u);
    const float w2 = as_float(wv.s1 << 16), w3 = as_float(wv.s1 & 0xffff0000u);
    const float w4 = as_float(wv.s2 << 16), w5 = as_float(wv.s2 & 0xffff0000u);
    const float w6 = as_float(wv.s3 << 16), w7 = as_float(wv.s3 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)m * K + k));
      float a0 = acc[m], a1 = 0.0f;
      a0 = fma(w0, as_float(xv.s0 << 16), a0);
      a1 = fma(w1, as_float(xv.s0 & 0xffff0000u), a1);
      a0 = fma(w2, as_float(xv.s1 << 16), a0);
      a1 = fma(w3, as_float(xv.s1 & 0xffff0000u), a1);
      a0 = fma(w4, as_float(xv.s2 << 16), a0);
      a1 = fma(w5, as_float(xv.s2 & 0xffff0000u), a1);
      a0 = fma(w6, as_float(xv.s3 << 16), a0);
      a1 = fma(w7, as_float(xv.s3 & 0xffff0000u), a1);
      acc[m] = a0 + a1;
    }
  }
  if (k + 64u <= kend) {
    const uint2 wv = intel_sub_group_block_read2((__global const uint *)(wrow + k));
    const float w0 = as_float(wv.s0 << 16), w1 = as_float(wv.s0 & 0xffff0000u);
    const float w2 = as_float(wv.s1 << 16), w3 = as_float(wv.s1 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)m * K + k));
      float a = acc[m];
      a = fma(w0, as_float(xv.s0 << 16), a);
      a = fma(w1, as_float(xv.s0 & 0xffff0000u), a);
      a = fma(w2, as_float(xv.s1 << 16), a);
      a = fma(w3, as_float(xv.s1 & 0xffff0000u), a);
      acc[m] = a;
    }
    k += 64u;
  }
  if (k + 32u <= kend) {
    const uint wv = intel_sub_group_block_read((__global const uint *)(wrow + k));
    const float w0 = as_float(wv << 16), w1 = as_float(wv & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)m * K + k));
      float a = acc[m];
      a = fma(w0, as_float(xv << 16), a);
      a = fma(w1, as_float(xv & 0xffff0000u), a);
      acc[m] = a;
    }
    k += 32u;
  }
  if (k + 16u <= kend) {
    const float w0 = bf16_to_f32(intel_sub_group_block_read_us(wrow + k));
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)m * K + k));
      acc[m] = fma(w0, x0, acc[m]);
    }
  }
}

// Same 13-argument contract as mv_xmx_bf16. One row per work-group, K split across ksplit <= 16 SIMD16 sub-groups.
// Groups N, 16 * ksplit (K / ksplit a multiple of 16).
REQD_SG __kernel void mv_bf16_ks_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                     float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  const ulong row0 = (ulong)get_group_id(1) * STEP_ROWS;
  xb += row0 * K;
  if (y) y += row0 * y_stride;
  if (yb) yb += row0 * post_rows;
  __local float red[STEP_ROWS][16];
  const uint r = get_group_id(0);
  if (r >= N) return;
  const uint lane = sg_lane(), s = sg_id(), ntok = min(ntok_p[get_group_id(1)], (uint)STEP_ROWS);
  const uint kc = K / ksplit, k0 = s * kc, kend = k0 + kc;
  __global const ushort *wrow = W + (ulong)r * ldw;
  float acc[STEP_ROWS];
  bf16_row_accum(wrow, xb, K, ntok, k0, kend, acc);
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
    if (m >= ntok) break;
    const float v = sg_sum(acc[m]);
    if (lane == 0) red[m][s] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s == 0 && lane < ntok) {
    float v = 0.0f;
    for (uint q = 0; q < ksplit; q++) v += red[lane][q];
    v = bf16_hpg_post(v, r, post_rows, scale, mode);
    if (y) y[(ulong)lane * y_stride + r] = v;
    if (yb && r < post_rows) yb[(ulong)lane * post_rows + r] = f32_to_bf16(v);
  }
}

// Same 13-argument contract as mv_xmx_bf16. Two rows per SIMD16 sub-group sweeping full K; 4 sub-groups per work-group.
// Groups ceil(N / 8), 64.
REQD_SG __kernel void mv_bf16_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                  __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                  float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  const ulong row0 = (ulong)get_group_id(1) * STEP_ROWS;
  xb += row0 * K;
  if (y) y += row0 * y_stride;
  if (yb) yb += row0 * post_rows;
  (void)ksplit;
  const uint r0 = (get_group_id(0) * get_num_sub_groups() + sg_id()) * 2u;
  if (r0 >= N) return;
  const uint r1 = r0 + 1u;
  const bool has1 = r1 < N;
  const uint lane = sg_lane(), ntok = min(ntok_p[get_group_id(1)], (uint)STEP_ROWS);
  __global const ushort *wrow0 = W + (ulong)r0 * ldw;
  __global const ushort *wrow1 = has1 ? W + (ulong)r1 * ldw : wrow0;
  float acc0[STEP_ROWS], acc1[STEP_ROWS];
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) acc0[m] = acc1[m] = 0.0f;
  uint k = 0;
  for (; k + 128u <= K; k += 128u) {
    const uint4 wv0 = intel_sub_group_block_read4((__global const uint *)(wrow0 + k));
    const uint4 wv1 = intel_sub_group_block_read4((__global const uint *)(wrow1 + k));
    const float f0 = as_float(wv0.s0 << 16), f1 = as_float(wv0.s0 & 0xffff0000u);
    const float f2 = as_float(wv0.s1 << 16), f3 = as_float(wv0.s1 & 0xffff0000u);
    const float f4 = as_float(wv0.s2 << 16), f5 = as_float(wv0.s2 & 0xffff0000u);
    const float f6 = as_float(wv0.s3 << 16), f7 = as_float(wv0.s3 & 0xffff0000u);
    const float g0 = as_float(wv1.s0 << 16), g1 = as_float(wv1.s0 & 0xffff0000u);
    const float g2 = as_float(wv1.s1 << 16), g3 = as_float(wv1.s1 & 0xffff0000u);
    const float g4 = as_float(wv1.s2 << 16), g5 = as_float(wv1.s2 & 0xffff0000u);
    const float g6 = as_float(wv1.s3 << 16), g7 = as_float(wv1.s3 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)m * K + k));
      float a0 = acc0[m], a1 = acc1[m];
      float x0 = as_float(xv.s0 << 16), x1 = as_float(xv.s0 & 0xffff0000u);
      a0 = fma(f0, x0, a0); a1 = fma(g0, x0, a1);
      a0 = fma(f1, x1, a0); a1 = fma(g1, x1, a1);
      x0 = as_float(xv.s1 << 16); x1 = as_float(xv.s1 & 0xffff0000u);
      a0 = fma(f2, x0, a0); a1 = fma(g2, x0, a1);
      a0 = fma(f3, x1, a0); a1 = fma(g3, x1, a1);
      x0 = as_float(xv.s2 << 16); x1 = as_float(xv.s2 & 0xffff0000u);
      a0 = fma(f4, x0, a0); a1 = fma(g4, x0, a1);
      a0 = fma(f5, x1, a0); a1 = fma(g5, x1, a1);
      x0 = as_float(xv.s3 << 16); x1 = as_float(xv.s3 & 0xffff0000u);
      a0 = fma(f6, x0, a0); a1 = fma(g6, x0, a1);
      a0 = fma(f7, x1, a0); a1 = fma(g7, x1, a1);
      acc0[m] = a0; acc1[m] = a1;
    }
  }
  if (k + 64u <= K) {
    const uint2 wv0 = intel_sub_group_block_read2((__global const uint *)(wrow0 + k));
    const uint2 wv1 = intel_sub_group_block_read2((__global const uint *)(wrow1 + k));
    const float f0 = as_float(wv0.s0 << 16), f1 = as_float(wv0.s0 & 0xffff0000u);
    const float f2 = as_float(wv0.s1 << 16), f3 = as_float(wv0.s1 & 0xffff0000u);
    const float g0 = as_float(wv1.s0 << 16), g1 = as_float(wv1.s0 & 0xffff0000u);
    const float g2 = as_float(wv1.s1 << 16), g3 = as_float(wv1.s1 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)m * K + k));
      float a0 = acc0[m], a1 = acc1[m];
      float x0 = as_float(xv.s0 << 16), x1 = as_float(xv.s0 & 0xffff0000u);
      a0 = fma(f0, x0, a0); a1 = fma(g0, x0, a1);
      a0 = fma(f1, x1, a0); a1 = fma(g1, x1, a1);
      x0 = as_float(xv.s1 << 16); x1 = as_float(xv.s1 & 0xffff0000u);
      a0 = fma(f2, x0, a0); a1 = fma(g2, x0, a1);
      a0 = fma(f3, x1, a0); a1 = fma(g3, x1, a1);
      acc0[m] = a0; acc1[m] = a1;
    }
    k += 64u;
  }
  if (k + 32u <= K) {
    const uint wv0 = intel_sub_group_block_read((__global const uint *)(wrow0 + k));
    const uint wv1 = intel_sub_group_block_read((__global const uint *)(wrow1 + k));
    const float f0 = as_float(wv0 << 16), f1 = as_float(wv0 & 0xffff0000u);
    const float g0 = as_float(wv1 << 16), g1 = as_float(wv1 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)m * K + k));
      const float x0 = as_float(xv << 16), x1 = as_float(xv & 0xffff0000u);
      acc0[m] = fma(f1, x1, fma(f0, x0, acc0[m]));
      acc1[m] = fma(g1, x1, fma(g0, x0, acc1[m]));
    }
    k += 32u;
  }
  if (k + 16u <= K) {
    const float f0 = bf16_to_f32(intel_sub_group_block_read_us(wrow0 + k));
    const float g0 = bf16_to_f32(intel_sub_group_block_read_us(wrow1 + k));
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)m * K + k));
      acc0[m] = fma(f0, x0, acc0[m]);
      acc1[m] = fma(g0, x0, acc1[m]);
    }
  }
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
    if (m >= ntok) break;
    const float v0 = sg_sum(acc0[m]);
    const float v1 = sg_sum(acc1[m]);
    if (lane == 0) {
      const float o0 = bf16_hpg_post(v0, r0, post_rows, scale, mode);
      if (y) y[(ulong)m * y_stride + r0] = o0;
      if (yb && r0 < post_rows) yb[(ulong)m * post_rows + r0] = f32_to_bf16(o0);
      if (has1) {
        const float o1 = bf16_hpg_post(v1, r1, post_rows, scale, mode);
        if (y) y[(ulong)m * y_stride + r1] = o1;
        if (yb && r1 < post_rows) yb[(ulong)m * post_rows + r1] = f32_to_bf16(o1);
      }
    }
  }
}
#endif

// Small kernels every model uses.
#include "a8.h"
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "nano_hc.h"
#include "swiglu.h"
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
// (16, 8, 4 or 2), so a sub-group takes 16 / lpr rows; 4 sub-groups per work-group: groups ceil(rows / (64 / lpr)), 64.
// Each lane reads 8 weights (16 bytes) at a time, and every token reuses them.
#define BF_MAXT STEP_ROWS
REQD_SG __kernel void matvec_bf16(__global const ushort *W, uint rows, uint K, __global const float *x, uint x_stride,
                                  uint ntok, __global float *y, uint y_stride, uint mode, float scale, uint lpr) {
  const uint lane = sg_lane(), sub = lane % lpr;
  uint r = (get_group_id(0) * 4 + sg_id()) * (SG_SIZE / lpr) + lane / lpr;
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

// y[t * y_stride + n] = post(scale * W[n] . xb[t]) on the XMX units, t < *ntok <= STEP_ROWS; post (mode as
// matvec_bf16_ks) applies to n < post_rows, whose values also go to yb as bf16 (rows post_rows apart) when yb is set.
// xb: bf16 rows of K (to_bf16_rows), read in tiles of 8 rows up to the tile that holds row *ntok - 1; the block reads'
// height is *ntok, so the last tile's rows past it come as zeros without a read of memory
// (docs/measurements/MEASUREMENTS.md#2026-11-11-products-read-the-steps-rows). W: N rows ldw apart. W, xb 64-byte
// aligned; K, ldw multiples of 32. Groups ceil(N / 16), 16 ksplit (ksplit <= 64, K / ksplit a multiple of 16);
// ksplit sub-groups (or pairs on 8-lane XMX) reduce in order. A tile's sums do not depend on the tiles after it.
#define MV_TILES (STEP_ROWS / 8)
#define MV_HALVES (16 / XMX_LANES)
REQD_XMX_SG __kernel void mv_xmx_bf16(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                      __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                      float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[64][8][16];
  const uint lane = sg_lane(), s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const uint n0 = get_group_id(0) * 16 + ch * XMX_LANES, ntok = *ntok_p, tiles = (ntok + 7) / 8;
  const uint kc = K / ksplit, k0 = kq * kc;
  float8 acc[MV_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane, col = ch * XMX_LANES + lane;
  // After the last tile's sums are in red, only kq == 0 has work left: the others leave so their threads can run
  // other work-groups. Between tiles, red is read in full before the next tile's sums overwrite it.
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint m = 0; m < 8; m++) red[kq][m][col] = r[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kq != 0 && t + 1 == tiles) return;
    if (kq == 0)
      for (uint m = 0; m < 8 && 8 * t + m < ntok; m++) {
        const uint row = 8 * t + m;
        float v = 0.0f;
        for (uint q = 0; q < ksplit; q++) v += red[q][m][col];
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

// out[i] = silu(g[i]) * u[i], with the SwiGLU limit when built with one (swiglu.h).
__kernel void swiglu(__global const float *g, __global const float *u, __global float *out, uint n) {
  uint i = get_global_id(0);
  if (i < n) out[i] = SWIGLU(g[i], u[i]);
}

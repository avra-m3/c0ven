// DFlash 2 with FP16 or FP32 KV rings. The model entrypoints own work-group scratch.
#pragma once

#include "builtins.h"
#include "step.h"
#include "math.h"
#include "attn_merge.h"

#ifdef DF_RING_FP32
typedef float DfRing;
static inline float df_read(ulong i, __global const DfRing *p) { return p[i]; }
static inline float16 df_read16(__global const DfRing *p) { return vload16(0, p); }
static inline void df_write(float x, ulong i, __global DfRing *p) { p[i] = x; }
#else
typedef half DfRing;
static inline float df_read(ulong i, __global const DfRing *p) { return vload_half(i, p); }
static inline float16 df_read16(__global const DfRing *p) { return vload_half16(0, p); }
static inline void df_write(float x, ulong i, __global DfRing *p) { vstore_half_rte(x, i, p); }
#endif

// Norms, convolution and rotary preparation for a block drafter.
// RMS norm of row r with weight w (no +1): into out and as bf16 into outb, each when not null. Groups (width), 256.
static inline void df_norm_impl(
    __global const float *x, __global const float *w, __global const uint *nrows,
    __global float *out, __global ushort *outb,
    uint embd, float eps, __local float red[64]) {
  uint r = get_group_id(0);
  if (r >= *nrows) return;
  __global const float *xr = x + (ulong)r * embd;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < embd; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = wg_sum(ss, red);
  float rs = rsqrt(ss / (float)embd + eps);
  for (uint i = get_local_id(0); i < embd; i += get_local_size(0)) {
    float v = xr[i] * rs * w[i];
    if (out) out[(ulong)r * embd + i] = v;
    if (outb) outb[(ulong)r * embd + i] = f32_to_bf16(v);
  }
}

// The final norm of the rows the head reads, each into its place there (DraftRow.head). Groups (width), 256.
static inline void df_norm_head_impl(
    __global const float *x, __global const float *w, __global const DraftPlan *plan,
    __global float *out,
    uint embd, float eps, __local float red[64]) {
  uint r = get_group_id(0);
  if (r >= plan->nrows || plan->rows[r].head == DRAFT_NO_HEAD) return;
  __global const float *xr = x + (ulong)r * embd;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < embd; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = wg_sum(ss, red);
  float rs = rsqrt(ss / (float)embd + eps);
  __global float *o = out + (ulong)plan->rows[r].head * embd;
  for (uint i = get_local_id(0); i < embd; i += get_local_size(0)) o[i] = xr[i] * rs * w[i];
}

// One set of a convolution's taps over the block's rows: y_t = sum_o (base[set][o] + dyn_t[set][o][group]) x_{t-o},
// where x_{t-1} is zero at a block's first row. dyn rows hold kp weights, set-major, then tap, then group; base is
// [set][tap][embd]. A tap's rows of x are read whole, so out may not be x. Groups (embd / 64, width), 64.
static inline float df_tap(__global const float *x, __global const float *dyn, uint set, __global const float *base,
                           __global const DraftPlan *plan, uint t, uint ch, uint group) {
  const uint embd = get_global_size(0), kp = 4 * (embd / group);
  __global const float *d = dyn + (ulong)t * kp + set * (kp / 2);
  const uint g = ch / group;
  float y = (base[(2 * set) * embd + ch] + d[g]) * x[(ulong)t * embd + ch];
  if (t > plan->rows[t].row0)
    y += (base[(2 * set + 1) * embd + ch] + d[kp / 4 + g]) * x[(ulong)(t - 1) * embd + ch];
  return y;
}

// The convolution before a sublayer (set 0): into out and as bf16 into outb. Groups (embd / 64, width), 64.
static inline void df_conv_impl(
    __global const float *x, __global const float *dyn, __global const float *base,
    __global const DraftPlan *plan, __global float *out, __global ushort *outb, uint group) {
  const uint embd = get_global_size(0);
  uint ch = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows) return;
  float y = df_tap(x, dyn, 0, base, plan, t, ch, group);
  out[(ulong)t * embd + ch] = y;
  outb[(ulong)t * embd + ch] = f32_to_bf16(y);
}

// After an exchange: the sublayer's output is the cards' partial sums added in card order (P: ncards blocks of
// STEP_MAX_ROWS rows); the convolution after it (set 1), then the residual h += it. Groups (embd / 64, width), 64.
static inline void df_finish_impl(
    __global const float *P, uint ncards, __global const float *dyn, __global const float *base,
    __global const DraftPlan *plan, __global float *h, uint group) {
  const uint embd = get_global_size(0), kp = 4 * (embd / group);
  uint ch = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows) return;
  __global const float *d = dyn + (ulong)t * kp + kp / 2;
  const uint g = ch / group;
  float a = 0.0f;
  for (uint c = 0; c < ncards; c++) a += P[((ulong)c * STEP_MAX_ROWS + t) * embd + ch];
  float y = (base[2 * embd + ch] + d[g]) * a;
  if (t > plan->rows[t].row0) {
    float b = 0.0f;
    for (uint c = 0; c < ncards; c++) b += P[((ulong)c * STEP_MAX_ROWS + t - 1) * embd + ch];
    y += (base[3 * embd + ch] + d[kp / 4 + g]) * b;
  }
  h[(ulong)t * embd + ch] += y;
}

// Rotary embedding over a whole head, pairs (i, i + dim/2), angle pos * base^(-2i / dim), as Qwen3's rotate_half.
static inline float df_rope(__local const float *x, uint d, uint pos, float base) {
  const uint dim = get_local_size(0);
  uint i = d % (dim / 2);
  float theta = (float)pos * pow(base, -2.0f * (float)i / (float)dim);
  float c = cos(theta), s = sin(theta);
  return d < dim / 2 ? x[i] * c - x[i + dim / 2] * s : x[i] * s + x[i + dim / 2] * c;
}

// Q rows hold nq heads, K and V rows nkv heads, of dim, each row ld floats after the one before. Work-groups
// [0, nq) norm and rotate the queries into Qout (rows of nq heads); [nq, nq + nkv) norm and rotate the keys and store
// keys and values in the slot's ring at the row's position. Groups (nq + nkv, width), dim.
static inline void df_prep_impl(
    __global const float *Q, __global const float *K, __global const float *V, uint ld,
    __global float *Qout, __global const float *qn, __global const float *kn, uint nq, uint nkv,
    __global DfRing *rk, __global DfRing *rv, __global const DraftPlan *plan,
    __global const PromptPlan *packed,
    uint ring, float base, float eps, __local float x[DRAFT_MAX_HEAD_DIM],
    __local float red[64]) {
  const uint dim = get_local_size(0);
  uint g = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint pos, slot;
  if (packed) {
    if (r >= packed->n) return;
    ++packed;
    while (r >= packed->row0 + packed->n) ++packed;
    pos = packed->pos0 + r - packed->row0;
    slot = packed->slot;
  } else {
    if (r >= plan->nrows || plan->rows[r].slot == DRAFT_NO_SLOT) return;
    pos = plan->rows[r].pos;
    slot = plan->rows[r].slot;
  }
  const bool is_q = g < nq;
  float v = is_q ? Q[(ulong)r * ld + g * dim + d] : K[(ulong)r * ld + (g - nq) * dim + d];
  float ss = wg_sum(v * v, red);
  x[d] = v * rsqrt(ss / (float)dim + eps) * (is_q ? qn[d] : kn[d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float y = df_rope(x, d, pos, base);
  if (is_q) {
    Qout[((ulong)r * nq + g) * dim + d] = y;
    return;
  }
  const uint c = g - nq;
  const ulong cell = ((ulong)slot * ring + pos % ring) * nkv + c;
  df_write(y, cell * dim + d, rk);
  df_write(V[(ulong)r * ld + c * dim + d], cell * dim + d, rv);
}

// One work-group scores dim / 2 ring cells for a tile of query heads sharing one KV head.
// Groups (nq / tile_heads, width, splits), dim. The register arrays bound a tile, not the model.
#define DF_PAIRS (STEP_MAX_RUN * DRAFT_TILE_HEADS)
static inline void df_attn_impl(
    __global const float *Q, __global const DfRing *rk, __global const DfRing *rv, uint nq,
    uint nkv, __global const DraftPlan *plan, __global float *part,
    __local float q[DF_PAIRS][DRAFT_MAX_HEAD_DIM],
    __local float p[DF_PAIRS][DRAFT_MAX_HEAD_DIM / 2]) {
  const uint dim = get_local_size(0), cells = dim / 2, splits = get_num_groups(2);
  const uint ring = cells * splits, stride = dim + 2, tile_heads = nq / get_num_groups(0);
  const uint h0 = get_group_id(0) * tile_heads, c = h0 / (nq / nkv);
  const uint b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * tile_heads;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * cells;
  if (i0 >= n) return;
  const uint m = min((uint)cells, n - i0);
  // Pairs past the block's are zero, so every loop below runs a fixed count and its arrays stay in registers.
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / tile_heads) * nq + h0 + j % tile_heads) * dim + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * ring;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = rsqrt((float)dim);
  {
    // Work-item d scores cell d % cells against half the pairs on its own: no reduction across work-items.
    const uint i = d % cells, j0 = d / cells * (DF_PAIRS / 2), at = lo + i0 + i;
    float sc[DF_PAIRS / 2];
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) sc[k] = 0.0f;
    if (i < m) {
      __global const DfRing *kr = rk + ((base + at % ring) * nkv + c) * dim;
      for (uint e = 0; e < dim; e += 16) {
        const float16 kv = df_read16(kr + e);
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) {
          const float16 qv = vload16(0, &q[j0 + k][e]);
          sc[k] += dot(kv.s0123, qv.s0123) + dot(kv.s4567, qv.s4567) + dot(kv.s89ab, qv.s89ab) +
                   dot(kv.scdef, qv.scdef);
        }
      }
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++)
        if (j0 + k < np) {
          const DraftRow row = plan->rows[b0 + (j0 + k) / tile_heads];
          const bool ok = at >= row.lo && (!plan->causal || at <= row.pos);
          p[j0 + k][i] = ok ? sc[k] * scale : -INFINITY;
        }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = sg; j < np; j += nsg) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[j][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);  // a split wholly before the row's window weighs 0
      p[j][i] = e;
      sum += e;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) {
      __global float *po = part + (((ulong)(b0 + j / tile_heads) * nq + h0 + j % tile_heads) * splits + s) * stride;
      po[dim] = mx;
      po[dim + 1] = sum;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // p of pairs past the block's is never written: zero it here, as their sums are never read.
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < cells; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
  // Four cells at a time: one local read of each pair's weights for four values of V.
  uint i = 0;
  for (; i + 4 <= m; i += 4) {
    float4 v;
    v.x = df_read(((base + (lo + i0 + i) % ring) * nkv + c) * dim + d, rv);
    v.y = df_read(((base + (lo + i0 + i + 1) % ring) * nkv + c) * dim + d, rv);
    v.z = df_read(((base + (lo + i0 + i + 2) % ring) * nkv + c) * dim + d, rv);
    v.w = df_read(((base + (lo + i0 + i + 3) % ring) * nkv + c) * dim + d, rv);
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += dot(vload4(0, &p[j][i]), v);
  }
  for (; i < m; i++) {
    const float v = df_read(((base + (lo + i0 + i) % ring) * nkv + c) * dim + d, rv);
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += p[j][i] * v;
  }
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++)
    if (j < np) part[(((ulong)(b0 + j / tile_heads) * nq + h0 + j % tile_heads) * splits + s) * stride + d] = acc[j];
}

// df_attn's splits combined in order: into out and as bf16 into outb (rows nq dim apart). The splits are the
// block's, from its first row's lo. Groups (nq, width), dim.
static inline void df_merge_impl(
    uint nq, __global const DraftPlan *plan, __global const float *part, __global float *out,
    __global ushort *outb, uint splits) {
  const uint dim = get_local_size(0), cells = dim / 2, stride = dim + 2;
  const uint lh = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  const uint b0 = plan->rows[r].row0;
  const uint n = plan->rows[b0].pos + plan->rows[b0].n - plan->rows[b0].lo, ns = (n + cells - 1) / cells;
  __global const float *pt = part + ((ulong)r * nq + lh) * splits * stride;
  const float y = attn_merge_splits(pt, ns, stride, dim, d, 0.0f, false, true);
  out[((ulong)r * nq + lh) * dim + d] = y;
  outb[((ulong)r * nq + lh) * dim + d] = f32_to_bf16(y);
}

// silu(g) u as bf16, rows of n; gu's rows hold g, then u. Groups (ceil(n / 64), width), 64.
static inline void df_swiglu_impl(
    __global const float *gu, uint n, __global const DraftPlan *plan, __global ushort *outb) {
  uint i = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows || i >= n) return;
  outb[(ulong)t * n + i] = f32_to_bf16(silu(gu[(ulong)t * 2 * n + i]) * gu[(ulong)t * 2 * n + n + i]);
}

// Qwen4 target attention over a resident, rotated four-bit cache.
#include "a8.h"
#include "layout.h"
#include "math.h"
#include "qwen-family/rotary.h"

// slot, logical position, first row, run length. A zero length denotes padding.
static inline uint4 kv4_row(__global const StepPlan *step, __global const PromptPlan *runs, uint r) {
  if (step) return r < step->nrows ? (uint4)(step->rows[r].slot, step->rows[r].pos, r, 1) : (uint4)0;
  for (uint i = 0; i < PROMPT_MAX_RUNS; ++i)
    if (r >= runs[i].row0 && r - runs[i].row0 < runs[i].n)
      return (uint4)(runs[i].slot, runs[i].pos0 + r - runs[i].row0, runs[i].row0, runs[i].n);
  return (uint4)0;
}

// Each 128-channel half of a head transforms independently. H is symmetric and H H = I.
static inline float fwht128(float v, uint d, __local float *x) {
  for (uint bit = 1; bit < 128; bit <<= 1) {
    barrier(CLK_LOCAL_MEM_FENCE);
    x[d] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float other = x[d ^ bit];
    v = (d & bit) ? other - v : v + other;
  }
  return v * 0x1.6a09e6p-4f;
}

static inline void pack4(__global uchar *dst, __local float *x, __local uint *hashes, uint d, float v) {
  barrier(CLK_LOCAL_MEM_FENCE);
  x[d] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d < Q_ATT_D / 32) {
    uint hash = 2166136261u;
    for (uint j = 0; j < 32; ++j) hash = (hash ^ as_ushort(convert_half_rte(x[d * 32 + j]))) * 16777619u;
    hashes[d] = hash;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!d) {
    uint hash = 2166136261u;
    for (uint b = 0; b < Q_ATT_D / 32; ++b) hash = (hash ^ hashes[b]) * 16777619u;
    *(__global uint *)dst = hash;
  }
  if (d >= Q_ATT_D / 32) return;
  __global uchar *b = dst + 4 + d * KV4_BLOCK;
  float m = 0;
  for (uint j = 0; j < 32; ++j) m = fmax(m, fabs(x[d * 32 + j]));
  float s = m / 7.0f;
  vstore_half_rte(s, 0, (__global half *)b);
  for (uint j = 0; j < 16; ++j) {
    int a = s != 0.0f ? convert_int_rte(x[d * 32 + 2 * j] / s) : 0;
    int z = s != 0.0f ? convert_int_rte(x[d * 32 + 2 * j + 1] / s) : 0;
    b[2 + j] = (uchar)((a + 8) | ((z + 8) << 4));
  }
}

static inline float unpack4(__global const uchar *row, uint d) {
  __global const uchar *b = row + 4 + (d / 32) * KV4_BLOCK;
  uint q = b[2 + (d % 32) / 2];
  return vload_half(0, (__global const half *)b) * ((int)((q >> (4 * (d % 2))) & 15) - 8);
}

// K and V are also the FP16-rounded current batch, retained until every query has read its causal window.
REQD_SG __kernel void kv4_prep(__global float *Q, __global float *K, __global float *V, __global const float *qn,
                               __global const float *kn, uint nq, uint nkv, __global uchar *kc, __global uchar *vc,
                               __global const uint *pt, uint npp, __global const StepPlan *step,
                               __global const PromptPlan *runs, __global const SlotRope *rope_slot,
                               __global const uint *ppos, uint stride, float fs, uint yl, uint yh) {
  uint g = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint4 row = kv4_row(step, runs, r);
  if (!row.w) return;
  __local float x[Q_ATT_D], red[64];
  __local uint hashes[Q_ATT_D / 32];
  bool is_q = g < nq;
  __global float *q = Q + ((ulong)r * nq + (is_q ? g : 0)) * 2 * Q_ATT_D;
  ulong at = ((ulong)r * nkv + (is_q ? 0 : g - nq)) * Q_ATT_D;
  float v = is_q ? q[d] : K[at + d];
  float ss = wg_sum(v * v, red);
  x[d] = v * rsqrt(ss / (float)Q_ATT_D + Q_EPS) * (is_q ? qn[d] : kn[d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (step)
    v = rope(x, d, row.y - rope_slot[row.x].delta, fs, yl, yh);
  else {
    uint i = 0;
    while (runs[i].row0 != row.z || !runs[i].n) ++i;
    v = rope_at(x, d, ppos + (ulong)i * stride, runs[i].pos0 % Q_IDX_BLOCK + r - row.z, fs, yl, yh);
  }
  v = fwht128(v, d, x);
  if (is_q) {
    q[d] = v;
    return;
  }
  ulong cell = kv_cell(kv_page(pt, npp, row.x, row.y), row.y);
  ulong off = (cell * nkv + g - nq) * KV4_HEAD;
  pack4(kc + off, x, hashes, d, v);
  K[at + d] = convert_float(convert_half_rte(v));
  v = fwht128(V[at + d], d, x);
  pack4(vc + off, x, hashes, d, v);
  V[at + d] = convert_float(convert_half_rte(v));
}

static inline __global uchar *overlay(__global uchar *ring, uint slot, uint pos, uint nkv, uint c) {
  return ring + (kv4_ring_cell(slot, pos) * nkv + c) * KV4_ENTRY;
}

// One group per query head and row. Each sub-group reduces a disjoint set of cells in the rotated basis.
REQD_SG __kernel void kv4_attend(__global const float *Q, __global const float *K, __global const float *V,
                                 __global const uchar *kc, __global const uchar *vc, __global uchar *ring,
                                 __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells,
                                 __global const uint *counts, __global const StepPlan *step,
                                 __global const PromptPlan *runs, __global float *out, __global uchar *oa,
                                 __global half *o16) {
  uint h = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint4 row = kv4_row(step, runs, r);
  if (!row.w) return;
  uint c = h / (nq / nkv), sg = sg_id(), lane = sg_lane();
  Q += ((ulong)r * nq + h) * 2 * Q_ATT_D;
  cells += (ulong)r * Q_IDX_CELLS;
  __local float partial[16][Q_ATT_D], maxes[16], sums[16], x[Q_ATT_D];
  float query[16], acc[16] = {0}, mx = -INFINITY, sum = 0;
  for (uint j = 0; j < 16; ++j) query[j] = Q[16 * j + lane];
  for (uint i = sg; i < counts[r]; i += 16) {
    uint pos = cells[i];
    ulong cell = kv_cell(kv_page(pt, npp, row.x, pos), pos);
    ulong off = (cell * nkv + c) * KV4_HEAD;
    __global const uchar *pk = kc + off, *pv = vc + off;
    __global const uchar *e = overlay(ring, row.x, pos, nkv, c);
    __global const uint *tag = (__global const uint *)e;
    bool hot = kv4_precise(row.y, pos);
    int batch = -1;
    if (hot && step) {
      for (uint b = 0; b <= r; ++b)
        if (step->rows[b].slot == row.x && step->rows[b].pos == pos) batch = (int)b;
    } else if (hot && pos >= row.y - (r - row.z))
      batch = (int)(r - (row.y - pos));
    bool saved = hot && batch < 0 && tag[0] == pos + 1 && tag[1] == *(__global const uint *)pk &&
                 tag[2] == *(__global const uint *)pv;
    __global const half *f = (__global const half *)(e + 12);
    ulong b0 = ((ulong)max(batch, 0) * nkv + c) * Q_ATT_D;
    float dot = 0, vv[16];
    for (uint j = 0; j < 16; ++j) {
      uint k = 16 * j + lane;
      float key = batch >= 0 ? K[b0 + k] : saved ? vload_half(k, f) : unpack4(pk, k);
      vv[j] = batch >= 0 ? V[b0 + k] : saved ? vload_half(Q_ATT_D + k, f) : unpack4(pv, k);
      dot += key * query[j];
    }
    float score = sub_group_reduce_add(dot) * Q_ATT_SCALE;
    float next = fmax(mx, score), a = exp(mx - next), b = exp(score - next);
    sum = a * sum + b;
    for (uint j = 0; j < 16; ++j) acc[j] = a * acc[j] + b * vv[j];
    mx = next;
  }
  for (uint j = 0; j < 16; ++j) partial[sg][16 * j + lane] = acc[j];
  if (!lane) {
    maxes[sg] = mx;
    sums[sg] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  mx = sub_group_reduce_max(maxes[lane]);
  float weight = exp(maxes[lane] - mx);
  sum = sub_group_reduce_add(weight * sums[lane]);
  float v = 0;
  for (uint s = 0; s < 16; ++s) v += sub_group_broadcast(weight, s) * partial[s][d];
  v = fwht128(v / sum, d, x) * sigmoid(Q[Q_ATT_D + d]);
  ulong off = ((ulong)r * nq + h) * Q_ATT_D;
  if (o16) {
    vstore_half_rte(v, off + d, o16);
    return;
  }
  out[off + d] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  x[d] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint width = nq * Q_ATT_D;
  if (sg < Q_ATT_D / 32)
    a8_store(vload2(lane, x + 32 * sg), oa + (ulong)r * A8_BYTES(width), width, h * (Q_ATT_D / 32) + sg);
}

// Publish only the last writer per ring cell, after every query has read the preceding run's overlay.
__kernel void kv4_publish(__global const float *K, __global const float *V, __global uchar *ring, uint nkv,
                          __global const StepPlan *step, __global const PromptPlan *runs, __global const uint *pt,
                          uint npp, __global const uchar *kc, __global const uchar *vc) {
  uint c = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint4 row = kv4_row(step, runs, r);
  if (!row.w) return;
  if (row.y >= KV4_SINK && !step && row.z + row.w - r > KV4_SPAN) return;
  if (step)
    for (uint j = r + 1; j < step->nrows; ++j)
      if (kv4_ring_cell(step->rows[j].slot, step->rows[j].pos) == kv4_ring_cell(row.x, row.y)) return;
  __global uchar *e = overlay(ring, row.x, row.y, nkv, c);
  __global half *f = (__global half *)(e + 12);
  if (!d) {
    ulong cell = kv_cell(kv_page(pt, npp, row.x, row.y), row.y);
    ulong off = (cell * nkv + c) * KV4_HEAD;
    vstore3((uint3)(row.y + 1, *(__global const uint *)(kc + off), *(__global const uint *)(vc + off)), 0,
            (__global uint *)e);
  }
  ulong off = ((ulong)r * nkv + c) * Q_ATT_D;
  vstore_half_rte(K[off + d], d, f);
  vstore_half_rte(V[off + d], Q_ATT_D + d, f);
}

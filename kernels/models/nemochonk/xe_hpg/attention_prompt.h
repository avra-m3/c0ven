// Paged MQA on Xe-HPG. A group scores one row of four heads. SLM holds one score per selected
// cell and head, then the packed probabilities in the same space.
#include "xmx.h"

REQD_XMX_SG __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void p_attn_xmx(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                         __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells_all,
                         __global const uint *ncells, __global const PromptPlan *pp, __global ushort *o16,
                         uint npp, uint height, __global const ushort *host_k, __global const ushort *host_v,
                         uint resident) {
  __local uint scores[4][ATT_CELLS];
  const uint tile = get_group_id(1), t = tile / (hp / 4), h = tile % (hp / 4) * 4;
  if (t >= pp->n) return;
  const ulong r = pp->row0 + t;
  const uint n = ncells[r], lane = sg_lane(), sg = sg_id();
  __global const ushort *q = qt + r * ATT_D * hp + h;
  __global const uint *cells = cells_all + r * ATT_CELLS;

  // A lane supplies two columns per DPAS. Keep the query tile across the sub-group's cells.
  int4 query[ATT_D / 16];
  __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16; ++k) {
    const uint d = 16 * k + 2 * lane;
    const uint4 a = convert_uint4(vload4(0, q + d * hp));
    const uint4 b = convert_uint4(vload4(0, q + (d + 1) * hp));
    query[k] = as_int4(a | (b << 16));
  }
  for (uint base = sg * 8; base < n; base += 128) {
    const uint i = base + lane;
    const uint pos = cells[i < n ? i : base];
    __global const ushort *key = nano_kv(kh, host_k, resident, kv_cell(kv_page(pt, npp, pp->slot, pos), pos));
    float4 s = 0;
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < ATT_D / 16; ++k)
      s = xmx_dpas_bf16_4(query[k], as_int8(vload16(k, key)), s);
    if (i < n)
      for (uint j = 0; j < 4; ++j) scores[j][i] = as_uint(s[j] * (1.f / 16.f));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // One sub-group per head. Round to BF16 only after normalization over the full selection.
  if (sg < 4) {
    float mx = -INFINITY, sum = 0;
    for (uint base = 0; base < n; base += 16) {
      const uint i = base + 2 * lane;
      const float a = i < n ? as_float(scores[sg][i]) : -INFINITY;
      const float b = i + 1 < n ? as_float(scores[sg][i + 1]) : -INFINITY;
      const float next = fmax(mx, sub_group_reduce_max(fmax(a, b)));
      sum = sum * exp(mx - next) + exp(a - next) + exp(b - next);
      mx = next;
    }
    sum = sub_group_reduce_add(sum);
    for (uint i = 2 * lane; i < n; i += 16) {
      const float a = exp(as_float(scores[sg][i]) - mx) / sum;
      const float b = i + 1 < n ? exp(as_float(scores[sg][i + 1]) - mx) / sum : 0;
      scores[sg][i] = (uint)f32_to_bf16(a) | ((uint)f32_to_bf16(b) << 16);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Each sub-group covers sixteen channels. The first DPAS after the page lookup has a live sum.
  float4 acc[2] = {0, 0};
  for (uint base = 0; base < n; base += 16) {
    const uint i = base + 2 * lane;
    uint4 probs;
    for (uint j = 0; j < 4; ++j) probs[j] = i < n ? scores[j][i] : 0;
    uint cell[2];
    for (uint u = 0; u < 2; ++u) {
      const uint pos = cells[i + u < n ? i + u : base];
      cell[u] = kv_cell(kv_page(pt, npp, pp->slot, pos), pos);
    }
    uint8 lo, hi;
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 8; ++j) {
      const uint d = 16 * sg + lane;
      __global const ushort *a = nano_kv(vh, host_v, resident, sub_group_broadcast(cell[0], j)) + d;
      __global const ushort *b = nano_kv(vh, host_v, resident, sub_group_broadcast(cell[1], j)) + d;
      lo[j] = (uint)a[0] | ((uint)b[0] << 16);
      hi[j] = (uint)a[8] | ((uint)b[8] << 16);
    }
    acc[0] = xmx_dpas_bf16_4_first(as_int4(probs), as_int8(lo), acc[0]);
    acc[1] = xmx_dpas_bf16_4(as_int4(probs), as_int8(hi), acc[1]);
  }
  for (uint j = 0; j < 4; ++j) {
    const ulong at = (r * nq + h + j) * ATT_D + 16 * sg + lane;
    o16[at] = f32_to_bf16(acc[0][j]);
    o16[at + 8] = f32_to_bf16(acc[1][j]);
  }
}

// Paged MQA on Xe-HPG. Each 8-lane sub-group owns eight heads and a slice of the 256 output channels.
#include "xmx.h"

static inline float8 nano_scores(__global const ushort *q, uint hp, __global const ushort *key) {
  float8 s = 0;
  for (uint d = 2 * sg_lane(), k = 0; k < ATT_D; k += 16) {
    const uint8 a = convert_uint8(vload8(0, q + (k + d) * hp));
    const uint8 b = convert_uint8(vload8(0, q + (k + d + 1) * hp));
    s = xmx_dpas_bf16_first(as_int8(a | (b << 16)), as_int8(vload16(0, key + k)), s);
  }
  return s * (1.f / 16.f);
}

static inline void nano_prompt(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                               __global const ushort *vh, uint nq, uint hp, __global const uint *cells_all,
                               __global const uint *ncells, __global const PromptPlan *pp, uint npp,
                               __global const ushort *host_k, __global const ushort *host_v, uint resident,
                               __global ushort *out16, __global float *out32, uint slices) {
  const uint tile = (32 / slices) * get_group_id(1) + sg_id() / slices;
  const uint t = tile / (hp / 8), h = tile % (hp / 8) * 8;
  if (t >= pp->n) return;
  const ulong r = pp->row0 + t;
  const uint n = ncells[r], lane = sg_lane(), channels = ATT_D / slices;
  const uint d0 = sg_id() % slices * channels + lane;
  __global const ushort *q = qt + r * ATT_D * hp + h;
  __global const uint *cells = cells_all + r * ATT_CELLS;
  float8 mx = -INFINITY, sum = 0;
  float8 acc[16];
  for (uint j = 0; j < channels / 8; ++j) acc[j] = 0;
  // The BF16 path rounds probabilities only after normalization over the full selection.
  for (uint pass = 0; pass < 2; ++pass) {
    for (uint base = 0; base < n; base += 16) {
      uint cell[2];
      float8 s[2];
      for (uint u = 0; u < 2; ++u) {
        const uint i = base + 2 * lane + u;
        const uint pos = cells[i < n ? i : base];
        cell[u] = kv_cell(kv_page(pt, npp, pp->slot, pos), pos);
        const float8 x = nano_scores(q, hp, nano_kv(kh, host_k, resident, cell[u]));
        s[u] = i < n ? x : (float8)(-INFINITY);
      }
      if (!pass) {
        float8 next = fmax(s[0], s[1]);
        for (uint i = 0; i < 8; ++i) next[i] = fmax(mx[i], sub_group_reduce_max(next[i]));
        sum = sum * exp(mx - next) + exp(s[0] - next) + exp(s[1] - next);
        mx = next;
        continue;
      }
      float8 p0 = exp(s[0] - mx) / sum, p1 = exp(s[1] - mx) / sum;
      uint8 probs;
      for (uint i = 0; i < 8; ++i)
        probs[i] = (uint)f32_to_bf16(p0[i]) | ((uint)f32_to_bf16(p1[i]) << 16);
      for (uint j = 0; j < channels / 8; ++j) {
        const uint d = d0 + j * 8;
        uint8 values;
        for (uint i = 0; i < 8; ++i) {
          const ushort a = nano_kv(vh, host_v, resident, sub_group_broadcast(cell[0], i))[d];
          const ushort b = nano_kv(vh, host_v, resident, sub_group_broadcast(cell[1], i))[d];
          if (out16) values[i] = (uint)a | ((uint)b << 16);
          else {
            acc[j] += intel_sub_group_shuffle(p0, i) * bf16_to_f32(a);
            acc[j] += intel_sub_group_shuffle(p1, i) * bf16_to_f32(b);
          }
        }
        if (out16) acc[j] = xmx_dpas_bf16_first(as_int8(probs), as_int8(values), acc[j]);
      }
    }
    if (!pass)
      for (uint i = 0; i < 8; ++i) sum[i] = sub_group_reduce_add(sum[i]);
  }
  for (uint j = 0; j < channels / 8; ++j)
    for (uint i = 0; i < 8; ++i) {
      const ulong at = (r * nq + h + i) * ATT_D + d0 + 8 * j;
      if (out16) out16[at] = f32_to_bf16(acc[j][i]);
      else out32[at] = acc[j][i];
    }
}

REQD_XMX_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void p_attn_xmx(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                         __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells_all,
                         __global const uint *ncells, __global const PromptPlan *pp, __global ushort *o16,
                         uint npp, uint height, __global const ushort *host_k, __global const ushort *host_v,
                         uint resident) {
  nano_prompt(qt, pt, kh, vh, nq, hp, cells_all, ncells, pp, npp, host_k, host_v, resident, o16, 0, 4);
}

REQD_XMX_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void p_attn_fp32(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                          __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells_all,
                          __global const uint *ncells, __global const PromptPlan *pp, __global float *out,
                          uint npp, __global const ushort *host_k, __global const ushort *host_v, uint resident) {
  nano_prompt(qt, pt, kh, vh, nq, hp, cells_all, ncells, pp, npp, host_k, host_v, resident, 0, out, 2);
}

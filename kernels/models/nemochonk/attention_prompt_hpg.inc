// Each pair of SIMD8 sub-groups covers eight heads. They share the selection but each writes
// half the dimensions, so both see the full denominator before rounding probabilities to BF16.
#include "xmx.h"

static inline ushort8 att_bf16(float8 x) {
  ushort8 y;
  for (uint h = 0; h < 8; ++h) y[h] = f32_to_bf16(x[h]);
  return y;
}

static inline void prompt_hpg(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                              __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells,
                              __global const uint *counts, __global const PromptPlan *pp, __global ushort *o16,
                              __global float *out, uint npp) {
  const uint pair = sg_id() / 2, groups = hp / 8, lane = sg_lane();
  const uint t = get_group_id(1) * (get_num_sub_groups() / 2 / groups) + pair / groups;
  if (t >= pp->n) return;
  const ulong row = pp->row0 + t;
  const uint h0 = 8 * (pair % groups), d0 = (sg_id() % 2) * (ATT_D / 2);
  const uint n = counts[row];
  cells += row * ATT_CELLS;
  qt += row * ATT_D * hp + h0;
  float8 o[ATT_D / 16];
  for (uint j = 0; j < ATT_D / 16; ++j) o[j] = (float8)0;
  float8 mx = (float8)(-INFINITY), sum = (float8)0;
  for (uint pass = 0; pass < 2; ++pass) {
    for (uint i = 0; i < n; i += 16) {
      uint cell[2];
      float8 s[2];
      for (uint u = 0; u < 2; ++u) {
        const uint idx = i + u * 8 + lane;
        const uint pos = cells[idx < n ? idx : i];
        cell[u] = kv_cell(kv_page(pt, npp, pp->slot, pos), pos);
        __global const ushort *key = kh + (ulong)cell[u] * nkv * ATT_D;
        float8 dot = (float8)0;
        for (uint d = 0; d < ATT_D; d += 16) {
          xmx_a_t q = xmx_attention_q(qt + d * hp, hp);
          dot = xmx_dpas_bf16(q, as_int8(vload16(0, key + d)), dot);
        }
        if (o16) dot = as_float8(convert_uint8(att_bf16(dot)) << 16);
        s[u] = idx < n ? dot * (1.f / 16.f) : (float8)(-INFINITY);
      }
      if (!pass) {
        float8 next = fmax(s[0], s[1]);
        for (uint h = 0; h < 8; ++h) next[h] = fmax(mx[h], sg_max(next[h]));
        sum = sum * exp(mx - next) + exp(s[0] - next) + exp(s[1] - next);
        mx = next;
        continue;
      }
      float8 a = exp(s[0] - mx), b = exp(s[1] - mx);
      if (o16) {
        xmx_a_t p = xmx_attention_p(att_bf16(a / sum), att_bf16(b / sum));
        for (uint j = 0; j < ATT_D / 16; ++j) {
          ushort16 v;
          for (uint k = 0; k < 16; ++k) {
            const uint ck = sub_group_broadcast(cell[k / 8], k % 8);
            v[k] = vh[(ulong)ck * nkv * ATT_D + d0 + 8 * j + lane];
          }
          // Keep the live sum out of the first DPAS destination (Wa_18023229625).
          o[j] += xmx_dpas_bf16(p, as_int8(v), (float8)0);
        }
      } else {
        for (uint k = 0; k < 16; ++k) {
          const uint ck = sub_group_broadcast(cell[k / 8], k % 8);
          float8 p = k < 8 ? a : b;
          for (uint h = 0; h < 8; ++h) p[h] = sub_group_broadcast(p[h], k % 8);
          for (uint j = 0; j < ATT_D / 16; ++j)
            o[j] = fma(p, (float8)bf16_to_f32(vh[(ulong)ck * nkv * ATT_D + d0 + 8 * j + lane]), o[j]);
        }
      }
    }
    if (!pass)
      for (uint h = 0; h < 8; ++h) sum[h] = sg_sum(sum[h]);
  }
  for (uint j = 0; j < ATT_D / 16; ++j)
    for (uint h = 0; h < 8; ++h) {
      const ulong idx = (row * nq + h0 + h) * ATT_D + d0 + 8 * j + lane;
      if (o16) o16[idx] = f32_to_bf16(o[j][h]);
      else out[idx] = o[j][h] / sum[h];
    }
}

REQD_XMX_SG __kernel void p_attn_xmx(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                                     __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells,
                                     __global const uint *counts, __global const PromptPlan *pp, __global ushort *o16,
                                     uint npp, uint height) {
  prompt_hpg(qt, pt, kh, vh, nq, hp, nkv, cells, counts, pp, o16, 0, npp);
}

REQD_XMX_SG __kernel void p_attn_fp32(__global const ushort *qt, __global const uint *pt, __global const ushort *kh,
                                      __global const ushort *vh, uint nq, uint hp, uint nkv, __global const uint *cells,
                                      __global const uint *counts, __global const PromptPlan *pp, __global float *out,
                                      uint npp) {
  prompt_hpg(qt, pt, kh, vh, nq, hp, nkv, cells, counts, pp, 0, out, npp);
}

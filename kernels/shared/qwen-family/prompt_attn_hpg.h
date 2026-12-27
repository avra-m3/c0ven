// Xe-HPG sparse prompt attention on the 8-lane XMX units shared by the Qwen family.
// Work-group 256 work-items form 16 pairs of 8-lane sub-groups; each half of a pair owns 128 head dimensions,
// combines partial Q*K scores in SLM, and writes its half of the output directly.
#ifndef KERNELS_QWEN_FAMILY_PROMPT_ATTN_HPG_H
#define KERNELS_QWEN_FAMILY_PROMPT_ATTN_HPG_H

#include "qwen-family/prompt_attn_common.h"

#define ATT_MAX_SLACK 8.0f

#if Q_ATT_SLOTS % 8 || Q_ATT_SLOTS < Q_ATT_H / Q_ATT_KV
#error "Q_ATT_SLOTS holds a KV head's query heads in whole groups of 8"
#endif

static inline void p_attn_xmx_hpg_impl(__global const half *qt, __global const float *Q, __global const half *kh,
                                       __global const half *vh, uint nq, uint hp, uint nkv,
                                       __global const uint *cells_all, __global const uint *ncells,
                                       __global const PromptPlan *pp, __global half *o16,
                                       __local float pair_ml[16][2][2][8], __local float pair_o[16][4][8][8]) {
  (void)pair_ml;
  if (pp->n <= PROMPT_SHORT_RUN) return;

  const uint hg = hp / 8, sg = get_sub_group_id(), pair = sg >> 1, half_id = sg & 1u;
  const uint rows = (get_num_sub_groups() / 2) / hg;
  const uint t = rows * get_group_id(1) + pair / hg, h0 = 8 * (pair % hg), lane = sg_lane();
  const bool active = t < pp->n;

  const ulong r0 = pp->row0;
  qt += r0 * Q_ATT_D * hp;
  Q += r0 * nq * 2 * Q_ATT_D;
  cells_all += r0 * Q_IDX_CELLS;
  ncells += r0;
  o16 += r0 * nq * Q_ATT_D;

  const uint c = h0 / Q_ATT_SLOTS, hk0 = h0 % Q_ATT_SLOTS;
  const uint d_half = half_id * (Q_ATT_D / 2);
  float8 o[16];
  for (uint j = 0; j < 16; j++) o[j] = (float8)0.0f;
  float8 mrow = (float8)(-INFINITY), lrow = (float8)0.0f;

  const uint n = active ? ncells[t] : 0u;
  const uint n_max = work_group_reduce_max(n);
  __global const uint *cells = cells_all + (ulong)t * Q_IDX_CELLS;
  __global const ushort *q = (__global const ushort *)qt + (ulong)t * Q_ATT_D * hp + h0;

  for (uint i0 = 0; i0 < n_max; i0 += 16) {
    bool valid[2] = {false, false};
    float8 sc[2] = {(float8)0.0f, (float8)0.0f};
    if (active && i0 < n) {
      valid[0] = i0 + lane < n;
      valid[1] = i0 + 8 + lane < n;
      const uint cell0 = cells[valid[0] ? i0 + lane : i0];
      const uint cell1 = cells[valid[1] ? i0 + 8 + lane : i0];
      __global const uint *krow0 = (__global const uint *)(kh + ((ulong)cell0 * nkv + c) * Q_ATT_D + d_half);
      __global const uint *krow1 = (__global const uint *)(kh + ((ulong)cell1 * nkv + c) * Q_ATT_D + d_half);
      float8 s0 = (float8)0.0f, s1 = (float8)0.0f;
      for (uint k = 0; k < 8; k++) {
        const ushort8 q0 = vload8(0, q + (ulong)(d_half + 16 * k + 2 * lane) * hp);
        const ushort8 q1 = vload8(0, q + (ulong)(d_half + 16 * k + 2 * lane + 1) * hp);
        const int8 qk = as_int8(convert_uint8(q0) | (convert_uint8(q1) << 16));
        s0 = xmx_dpas_f16(qk, as_int8(vload8(0, krow0 + 8 * k)), s0);
        s1 = xmx_dpas_f16(qk, as_int8(vload8(0, krow1 + 8 * k)), s1);
      }
      sc[0] = s0;
      sc[1] = s1;
    }
    vstore8(sc[0], 0, pair_o[pair][2 * half_id + 0][lane]);
    vstore8(sc[1], 0, pair_o[pair][2 * half_id + 1][lane]);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active && i0 < n) {
      const uint other = 1u - half_id;
      sc[0] = valid[0] ? (sc[0] + vload8(0, pair_o[pair][2 * other + 0][lane])) : (float8)(-INFINITY);
      sc[1] = valid[1] ? (sc[1] + vload8(0, pair_o[pair][2 * other + 1][lane])) : (float8)(-INFINITY);

      const float8 bm = fmax(sc[0], sc[1]);
      if (sub_group_any(any(bm > mrow + ATT_MAX_SLACK))) {
        float b8[8];
        vstore8(bm, 0, b8);
        for (uint m = 0; m < 8; m++) b8[m] = sub_group_reduce_max(b8[m]);
        const float8 mn = fmax(mrow, vload8(0, b8)), al = exp(mrow - mn);
        for (uint j = 0; j < 16; j++) o[j] *= al;
        lrow *= al;
        mrow = mn;
      }

      const float8 ea = exp(sc[0] - mrow), eb = exp(sc[1] - mrow);
      lrow += ea + eb;
      const ushort8 ha = as_ushort8(convert_half8(ea)), hb = as_ushort8(convert_half8(eb));
      const uint l0 = (lane & 3u) * 2u, l1 = l0 + 1u;
      const ushort8 a0 = intel_sub_group_shuffle(ha, l0), a1 = intel_sub_group_shuffle(ha, l1);
      const ushort8 b0 = intel_sub_group_shuffle(hb, l0), b1 = intel_sub_group_shuffle(hb, l1);
      const ushort8 p0 = lane < 4 ? a0 : b0, p1 = lane < 4 ? a1 : b1;
      const int8 P = as_int8(convert_uint8(p0) | (convert_uint8(p1) << 16));

      uint ck[16];
      for (uint k = 0; k < 16; k++) ck[k] = i0 + k < n ? cells[i0 + k] : cells[i0];

      for (uint qd = 0; qd < 4; qd++) {
        int8 vp0, vp1, vp2, vp3;
        __attribute__((opencl_unroll_hint)) for (uint q2 = 0; q2 < 8; q2++) {
          const ushort4 ve = intel_sub_group_block_read_us4(
              (__global const ushort *)(vh + ((ulong)ck[2 * q2] * nkv + c) * Q_ATT_D + d_half) + 32 * qd);
          const ushort4 vo = intel_sub_group_block_read_us4(
              (__global const ushort *)(vh + ((ulong)ck[2 * q2 + 1] * nkv + c) * Q_ATT_D + d_half) + 32 * qd);
          vp0[q2] = (int)((uint)ve.s0 | ((uint)vo.s0 << 16));
          vp1[q2] = (int)((uint)ve.s1 | ((uint)vo.s1 << 16));
          vp2[q2] = (int)((uint)ve.s2 | ((uint)vo.s2 << 16));
          vp3[q2] = (int)((uint)ve.s3 | ((uint)vo.s3 << 16));
        }
        const uint j0 = 4 * qd;
        o[j0 + 0] = (qd == 0) ? xmx_dpas_f16_first(P, vp0, o[j0 + 0]) : xmx_dpas_f16(P, vp0, o[j0 + 0]);
        o[j0 + 1] = xmx_dpas_f16(P, vp1, o[j0 + 1]);
        o[j0 + 2] = xmx_dpas_f16(P, vp2, o[j0 + 2]);
        o[j0 + 3] = xmx_dpas_f16(P, vp3, o[j0 + 3]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (active) {
    for (uint x = 1; x < 8; x *= 2) lrow += intel_sub_group_shuffle_xor(lrow, x);
    const float8 inv_l = (float8)1.0f / fmax(lrow, (float8)1e-30f);
    for (uint j = 0; j < 16; j++) {
      float ov[8];
      vstore8(o[j] * inv_l, 0, ov);
      const uint d = d_half + 8 * j + lane;
      for (uint m = 0; m < 8; m++) {
        if (hk0 + m >= Q_ATT_H / Q_ATT_KV) break;
        const uint h = c * (Q_ATT_H / Q_ATT_KV) + hk0 + m;
        const float gate = Q[((ulong)t * nq + h) * 2 * Q_ATT_D + Q_ATT_D + d];
        o16[((ulong)t * nq + h) * Q_ATT_D + d] = convert_half(ov[m] * sigmoid(gate));
      }
    }
  }
}

#endif

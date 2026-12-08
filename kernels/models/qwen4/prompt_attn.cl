// Sparse prompt attention on Xe2 for Qwen4-35B-A3B.
#include "prompt_attn_common.h"
// Sparse attention over a prompt chunk on the XMX units (docs/spec/MODEL_LAYER.md, 3.5 and 3.6), built with 256
// registers, for every run longer than a short run, at any context. One sub-group takes one row and 8 of its query
// heads (the A operand's 8 rows), and walks the row's cells 32 at a time with an online softmax: S = Q K^T by dpas
// calls over the 256 dimensions, then O += P V, one call per 16 dimensions and 16 cells. The queries (16 A operands)
// and the output, 8 heads x 256, stay in registers.
// The online softmax keeps the maximum it scales by until a score passes it by more than this, so P stays under
// e^8 in fp16 and the sub-group skips the maximum over its lanes and the rescaling of O on most steps.
#define ATT_MAX_SLACK 8.0f

#if Q_ATT_SLOTS % 8 || Q_ATT_SLOTS < Q_ATT_H / Q_ATT_KV
#error "Q_ATT_SLOTS holds a KV head's query heads in whole sub-groups of 8"
#endif

// qt: each row's queries as fp16 scaled by 1/16, dimension-major, qt[t][d][slot], hp = nkv Q_ATT_SLOTS slots a
// dimension: KV head c's heads in slots c Q_ATT_SLOTS on, any padding slots zero. So a sub-group's 8 slots
// never span two KV heads. cells contains logical positions; pt maps them to Q8_0 cache pages.
REQD_SG __kernel void p_attn_xmx(__global const half *qt, __global const float *Q, __global const uchar *kc,
                                 __global const uchar *vc, __global const uint *pt, uint npp, uint nq, uint hp,
                                 uint nkv, __global const uint *cells_all, __global const uint *ncells,
                                 __global const PromptPlan *pp, __global half *o16) {
  __local half vtiles[256 / XMX_LANES][16 * V_TILE_STRIDE];
  __local half *tile = vtiles[get_sub_group_id()];
  const uint hg = hp / 8, sg = get_sub_group_id(), rows = get_num_sub_groups() / hg;
  const uint t = rows * get_group_id(1) + sg / hg, h0 = 8 * (sg % hg), lane = sg_lane();
  if (t >= pp->n || pp->n <= PROMPT_SHORT_RUN) return;
  const ulong r0 = pp->row0;
  qt += r0 * Q_ATT_D * hp;
  Q += r0 * nq * 2 * Q_ATT_D;
  cells_all += r0 * Q_IDX_CELLS;
  ncells += r0;
  o16 += r0 * nq * Q_ATT_D;
  // KV head c; the sub-group's first query slot is hk0.
  const uint c = h0 / Q_ATT_SLOTS, hk0 = h0 % Q_ATT_SLOTS;
  const uint n = ncells[t];
  __global const uint *cells = cells_all + (ulong)t * Q_IDX_CELLS;
  __global const ushort *q = (__global const ushort *)qt + (ulong)t * Q_ATT_D * hp + h0;
  short8 qa[16];
  for (uint k = 0; k < 16; k++) qa[k] = as_short8(vload8(0, q + (ulong)(16 * k + lane) * hp));
  float8 o[16];
  for (uint j = 0; j < 16; j++) o[j] = (float8)0.0f;
  float8 mrow = (float8)(-INFINITY), lrow = (float8)0.0f;  // lrow: each lane's own part of the sums
  for (uint i0 = 0; i0 < n; i0 += 32) {
    __global const uchar *vrow[2];
    bool valid[2];
    float8 s[2];
    for (uint u = 0; u < 2; u++) {
      valid[u] = i0 + 16 * u + lane < n;
      const uint pos = cells[valid[u] ? i0 + 16 * u + lane : i0];
      const ulong off = (kv_cell(kv_page(pt, npp, pp->slot, pos), pos) * nkv + c) * KV_HEAD_BYTES;
      __global const uchar *krow = kc + off;
      vrow[u] = vc + off;
      float8 s0 = (float8)0.0f, s1 = (float8)0.0f;
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < Q_ATT_D / 16; k += 2) {
        __global const uchar *blk = krow + (k / 2) * Q8_BLOCK;
        const float scale = vload_half(0, (__global const half *)blk);
        s0 = dpas_f16(qa[k], as_int8(attn_half16(blk, 0, scale)), s0);
        s1 = dpas_f16(qa[k + 1], as_int8(attn_half16(blk, 1, scale)), s1);
      }
      s[u] = valid[u] ? s0 + s1 : (float8)(-INFINITY);
    }
    // The online softmax, per head (component). Each lane checks its own scores against the maximum in use; only
    // when one passes it by more than ATT_MAX_SLACK is the maximum over the lanes taken and O rescaled.
    float8 bm = fmax(s[0], s[1]);
    if (sub_group_any(any(bm > mrow + ATT_MAX_SLACK))) {
      float b8[8];
      vstore8(bm, 0, b8);
      for (uint m = 0; m < 8; m++) b8[m] = sub_group_reduce_max(b8[m]);
      const float8 mn = fmax(mrow, vload8(0, b8)), al = exp(mrow - mn);
      for (uint j = 0; j < 16; j++) o[j] *= al;
      lrow *= al;
      mrow = mn;
    }
    const float8 ea = exp(s[0] - mrow), eb = exp(s[1] - mrow);
    lrow += ea + eb;
    short8 P[2] = {as_short8(convert_half8(ea)), as_short8(convert_half8(eb))};
    for (uint u = 0; u < 2; u++) {
      for (uint b = 0; b < Q_ATT_D / 32; b++) {
        attn_v_block(tile, lane, vrow[u] + b * Q8_BLOCK);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        for (uint j = 0; j < 2; j++)
          o[2 * b + j] = dpas_f16(P[u], attn_v_column(tile, 16 * j + lane), o[2 * b + j]);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
  // Out: head c (Q_ATT_H / Q_ATT_KV) + hk0 + m, dimension 64 (j / 4) + 16 (j % 4) + lane.
  for (uint x = 1; x < 16; x *= 2) lrow += intel_sub_group_shuffle_xor(lrow, x);
  float lr[8];
  vstore8(lrow, 0, lr);
  for (uint j = 0; j < 16; j++) {
    float ov[8];
    vstore8(o[j], 0, ov);
    uint d = 64 * (j / 4) + 16 * (j % 4) + lane;
    for (uint m = 0; m < 8; m++) {
      if (hk0 + m >= Q_ATT_H / Q_ATT_KV) break;
      uint h = c * (Q_ATT_H / Q_ATT_KV) + hk0 + m;
      float gate = Q[((ulong)t * nq + h) * 2 * Q_ATT_D + Q_ATT_D + d];
      o16[((ulong)t * nq + h) * Q_ATT_D + d] = convert_half(ov[m] / lr[m] * sigmoid(gate));
    }
  }
}

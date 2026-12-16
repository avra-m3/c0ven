// Included once per traversal. IDX_XMX_ROWS and IDX_XMX_TB fix the private accumulator dimensions.
// The prompt indexer's scores on the XMX units: scores[t][lb] = sum_h relu(iq_h . K_b) for this card's blocks complete
// at row t's position, by local index lb (block lb C + c), rows nb_max apart.
REQD_XMX_SG __kernel void IDX_ENTRY(__global const ushort *qh, __global const ushort *ql, __global const half *kh,
                                   __global const half *kl, __global const uint *pt, uint npp, uint nb_max,
                                   __global const PromptPlan *runs, __global float *scores, uint c, uint C) {
  __global const PromptPlan *pp = runs + get_group_id(2);
  uint xg = get_group_id(0), yg = get_group_id(1);
#ifdef IDX_BANDED
  // Adjacent groups share keys across a complete band of query tiles. Permute before any early return.
  const uint gx = get_num_groups(0), gy = get_num_groups(1);
  const uint shift = (yg | 15u) < gy ? 4u : (yg | 7u) < gy ? 3u : (yg | 3u) < gy ? 2u : 0u;
  const uint mask = (1u << shift) - 1u;
  const uint linear = (yg & mask) * gx + xg;
  yg = (yg & ~mask) + (linear & mask);
  xg = linear >> shift;
#endif
  const uint lane = sg_lane(), n = pp->n, t0 = IDX_XMX_ROWS * yg;
  if (t0 >= n) return;
  scores += (ulong)pp->row0 * nb_max;
  const uint rows = min((uint)IDX_XMX_ROWS, n - t0);
  const uint nkv_last = pp->pos0 + t0 + rows;
  if (nkv_last <= Q_IDX_CELLS) return;
  const uint nown = idx_own_x(nkv_last / Q_IDX_BLOCK, c, C);
  const uint b0 = (xg * get_num_sub_groups() + get_sub_group_id()) * XMX_LANES * IDX_XMX_TB;
  if (b0 >= nown) return;
  ulong K[IDX_XMX_TB];
  for (uint j = 0; j < IDX_XMX_TB; j++) {
    const uint lb = min(b0 + XMX_LANES * j + lane, nown - 1);
    K[j] = (ulong)(kv_page(pt, npp, pp->slot, (lb * C + c) * Q_IDX_BLOCK) / C) * Q_IDX_D;
  }
  float8 acc[IDX_XMX_ROWS / 2][IDX_XMX_TB];
  for (uint i = 0; i < IDX_XMX_ROWS / 2; i++)
    for (uint j = 0; j < IDX_XMX_TB; j++) acc[i][j] = (float8)0.0f;
#ifdef IDX_BANDED
  __attribute__((opencl_unroll_hint(1)))
#endif
  for (uint s = 0; s < Q_IDX_D / 16; s++) {
    int8 bh[IDX_XMX_TB], bl[IDX_XMX_TB];
    for (uint j = 0; j < IDX_XMX_TB; j++) {
      bh[j] = as_int8(vload8(0, (__global const uint *)(kh + K[j]) + 8 * s));
      bl[j] = as_int8(vload8(0, (__global const uint *)(kl + K[j]) + 8 * s));
    }
    for (uint i = 0; i < IDX_XMX_ROWS / 2; i++) {
      const uint row_r0 = pp->row0 + t0 + min(2 * i, rows - 1);
      const uint row_r1 = pp->row0 + t0 + min(2 * i + 1, rows - 1);
      const xmx_a_t a = xmx_idx_qa(qh, row_r0, row_r1, s, Q_IDX_D, Q_IDX_H);
      const xmx_a_t b = xmx_idx_qa(ql, row_r0, row_r1, s, Q_IDX_D, Q_IDX_H);
      for (uint j = 0; j < IDX_XMX_TB; j++) {
        acc[i][j] = xmx_dpas_f16(a, bh[j], acc[i][j]);
        acc[i][j] = xmx_dpas_f16(a, bl[j], acc[i][j]);
        acc[i][j] = xmx_dpas_f16(b, bh[j], acc[i][j]);
      }
    }
  }
  uint lim[IDX_XMX_ROWS];  // row r's blocks on this card, those complete at its position (none below the width)
  for (uint r = 0; r < IDX_XMX_ROWS; r++) {
    const uint nkv = pp->pos0 + t0 + r + 1;
    lim[r] = r < rows && nkv > Q_IDX_CELLS ? idx_own_x(nkv / Q_IDX_BLOCK, c, C) : 0;
  }
  for (uint i = 0; i < IDX_XMX_ROWS / 2; i++)
    for (uint j = 0; j < IDX_XMX_TB; j++) {
      const uint lb = b0 + XMX_LANES * j + lane;
      const float8 a = acc[i][j];
      for (uint u = 0; u < 2; u++) {
        const uint r = 2 * i + u, t = t0 + r;
        if (lb >= lim[r]) continue;
        float score = 0.0f;
        score += fmax(u ? a.s4 : a.s0, 0.0f);
        score += fmax(u ? a.s5 : a.s1, 0.0f);
        score += fmax(u ? a.s6 : a.s2, 0.0f);
        score += fmax(u ? a.s7 : a.s3, 0.0f);
        scores[(ulong)t * nb_max + lb] = score;
      }
    }
}

#undef IDX_ENTRY

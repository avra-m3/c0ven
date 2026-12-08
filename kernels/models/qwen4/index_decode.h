// Decode scoring over signed-byte keys. One sub-group shares its key tile across consecutive rows of a slot.
#ifndef QWEN4_INDEX_DECODE_H
#define QWEN4_INDEX_DECODE_H

__kernel void idx_envelope(__global const IndexKey *keys, __global const uint *pt, uint npp,
                           __global const StepPlan *plan, __global IndexEnvelope *env, __global uint *valid,
                           uint c, uint C) {
  uint r = get_group_id(0);
  ROW_OR_RETURN(r)
  StepRow row = plan->rows[r];
  uint end = row.pos + 1, g = row.pos / (IDX_GROUP * Q_IDX_BLOCK);
  if (end % Q_IDX_BLOCK) return;
  // One writer even when a verify window completes two keys in the same group.
  for (uint i = r + 1; i < plan->nrows; i++)
    if (plan->rows[i].slot == row.slot && plan->rows[i].pos / (IDX_GROUP * Q_IDX_BLOCK) == g &&
        (plan->rows[i].pos + 1) % Q_IDX_BLOCK == 0) return;
  index_envelope(keys, pt, npp, row.slot, g, end, env, valid, c, C);
}

// The exact sum fits int32: 128 * 16256 * 127. Each of its two digit products fits exactly in a DPAS float.
static inline float index_upper(__global const IndexEnvelope *e, __global const half *hi, __global const half *lo,
                                __global const float *scale, uint r) {
  int4 sum = 0;
  for (uint d = sg_lane(); d < Q_IDX_D; d += XMX_LANES) {
    ulong at = ((ulong)r * Q_IDX_D + d) * Q_IDX_H;
    int4 q = 128 * convert_int4(vload4(0, hi + at)) + convert_int4(vload4(0, lo + at));
    sum += q * select((int4)e->lo[d], (int4)e->hi[d], q >= 0);
  }
  float score = 0;
  for (uint h = 0; h < Q_IDX_H; h++)
    score = fma(convert_float(max(sub_group_reduce_add(sum[h]), 0)), scale[r * Q_IDX_H + h], score);
  return score * e->scale;
}

REQD_XMX_SG __kernel void idx_score(__global const half *hi, __global const half *lo, __global const float *scale,
                                    __global const IndexKey *keys, __global const uint *pt, uint npp, uint nb_max,
                                    __global const StepPlan *plan, __global float *scores, uint c, uint C,
                                    __global const IndexEnvelope *env, __global const uint *valid,
                                    __global const float *floor, uint first) {
  uint r0 = get_group_id(1), per = IDX_GROUP / C;
  ROW_OR_RETURN(r0)
  uint slot = plan->rows[r0].slot;
  if (r0 % STEP_MAX_RUN && plan->rows[r0 - 1].slot == slot) return;
  uint n = 1;
  while (r0 + n < plan->nrows && (r0 + n) % STEP_MAX_RUN && plan->rows[r0 + n].slot == slot) n++;
  uint b0 = first + (get_group_id(0) * get_num_sub_groups() + get_sub_group_id()) * per;
  uint limit[STEP_MAX_RUN], last = 0;
  for (uint u = 0; u < n; u++) {
    uint nkv = plan->rows[r0 + u].pos + 1;
    limit[u] = nkv <= Q_IDX_CELLS ? 0 : idx_own(nkv / Q_IDX_BLOCK, c, C);
    last = max(last, limit[u]);
  }
  if (b0 >= last || (!first && b0 >= IDX_SEED)) return;
  ulong group = index_group(slot, npp, b0 / per);
  bool bound = first && valid[group];
  uint live = 0;
  for (uint u = 0; u < n; u++) {
    if (b0 >= limit[u]) continue;
    uint r = r0 + u;
    if (bound && index_upper(env + group, hi, lo, scale, r) < floor[r]) {
      if (!sg_lane()) scores[(ulong)r * nb_max + b0] = -1.0f;
    } else {
      live |= 1u << u;
    }
  }
  if (!live) return;
  for (uint j = 0; j < per; j += XMX_LANES) {
    uint lb = b0 + j + sg_lane();
    uint b = min(lb, min(last, b0 + per) - 1) * C + c;
    __global const IndexKey *key = keys + kv_page(pt, npp, slot, b * Q_IDX_BLOCK) / C;
    float8 ah[STEP_MAX_RUN / 2], al[STEP_MAX_RUN / 2];
    for (uint i = 0; 2 * i < n; i++) ah[i] = al[i] = (float8)0;
    for (uint s = 0; s < Q_IDX_D / 16; s++) {
      int8 k = as_int8(convert_half16(vload16(s, key->v)));
      for (uint i = 0; 2 * i < n; i++) {
        if (!(live & (3u << (2 * i)))) continue;
        uint a = r0 + 2 * i, b = min(a + 1, r0 + n - 1);
        ah[i] = xmx_dpas_f16(xmx_idx_qa((__global const ushort *)hi, a, b, s, Q_IDX_D, Q_IDX_H), k, ah[i]);
        al[i] = xmx_dpas_f16(xmx_idx_qa((__global const ushort *)lo, a, b, s, Q_IDX_D, Q_IDX_H), k, al[i]);
      }
    }
    for (uint u = 0; u < n; u++) {
      if (!(live & (1u << u)) || lb >= min(limit[u], b0 + per)) continue;
      uint r = r0 + u;
      float score = 0;
      for (uint h = 0; h < Q_IDX_H; h++) {
        uint m = (u % 2) * Q_IDX_H + h;
        int dot = 128 * (int)ah[u / 2][m] + (int)al[u / 2][m];
        score = fma(convert_float(max(dot, 0)), scale[r * Q_IDX_H + h], score);
      }
      scores[(ulong)r * nb_max + lb] = score * key->scale;
    }
  }
}

// The 513th seed score cannot exceed the 513th score of the whole row. Equality must survive for the tie rule.
REQD_SG __kernel void idx_floor(__global const float *scores, uint nb_max, __global const StepPlan *plan,
                                __global float *floor, __global uint *blocks, __global float *values, uint c, uint C) {
  __local uint hist[TOPK_HIST], scan[TOPK_WG];
  uint r = get_group_id(0), i = get_local_id(0);
  ROW_OR_RETURN(r)
  if (idx_own((plan->rows[r].pos + 1) / Q_IDX_BLOCK, c, C) <= IDX_SEED) return;
  uint want = Q_IDX_BLOCKS + 1;
  values += (ulong)r * want;
  topk_select(scores + (ulong)r * nb_max, IDX_SEED, want, blocks + (ulong)r * want, values, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);
  float v = work_group_reduce_min(i < want ? values[i] : INFINITY);
  if (!i) floor[r] = v;
}
#endif

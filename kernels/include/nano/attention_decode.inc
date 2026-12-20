// Kernel source included by a Nano module (kernels/attention_bf16.cl, gdn_bf16.cl); not a header: it defines kernels.
// Attention over the chosen cells (3.5) and the output gate (3.6), split so every core has work: work-group (KV
// head, row, s) takes cells [s * ATT_SPLIT, +ATT_SPLIT), found through the page table pt, for the ATT_GQA query heads
// of that KV head, loading K and V once for all of them, and writes each head's unnormalised output, max and sum into
// part (ATT_PART floats a head and split); attn_merge combines the splits in order. Groups (nkv, width, ATT_SPLITS),
// 256.
#define ATT_SPLIT 64
#define ATT_SPLITS ((ATT_CELLS + ATT_SPLIT - 1) / ATT_SPLIT)
#define ATT_PART (ATT_D + 2)
#define ATT_GQA (ATT_HEADS / ATT_KV)
#ifdef ATT_BF16
REQD_SG __kernel void attn_split(__global const ushort *Q, __global const ushort *kc, __global const ushort *vc,
                                 __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells_all,
                                 __global const uint *ncells, __global const StepPlan *plan, __global float *part) {
  __global const uint *where = 0;
#else
REQD_SG __kernel void attn_split(__global const float *Q, __global const uchar *kc, __global const uchar *vc,
                                 __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells_all,
                                 __global const uint *ncells, __global const StepPlan *plan, __global float *part,
                                 __global const uint *where) {
#endif
  __local float q[ATT_GQA][ATT_D], p[ATT_GQA][ATT_SPLIT];
  __local uint cl[ATT_SPLIT];
  uint c = get_group_id(0), r = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint n = ncells[r], i0 = s * ATT_SPLIT;
  if (i0 >= n) return;
  uint m = min((uint)ATT_SPLIT, n - i0);
#ifdef ATT_BF16
  for (uint h = 0; h < ATT_GQA; h++) q[h][d] = bf16_to_f32(Q[((ulong)r * nq + c * ATT_GQA + h) * ATT_D + d]);
#else
  for (uint h = 0; h < ATT_GQA; h++) q[h][d] = Q[((ulong)r * nq + c * ATT_GQA + h) * 2 * ATT_D + d];
#endif
  __global const uint *cells = cells_all + (ulong)r * ATT_CELLS + i0;
  if (d < m) {
    const uint pos = cells[d], page = kv_page(pt, npp, plan->rows[r].slot, pos);
    cl[d] = (uint)kv_cell(where ? where[page] : page, pos);  // streamed: the page's resident copy (kvs_claim)
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#ifndef ATT_BF16
  __global const uchar *K = kc + c * KV_HEAD_BYTES;
  __global const uchar *V = vc + c * KV_HEAD_BYTES;
  ulong cell_bytes = (ulong)nkv * KV_HEAD_BYTES;
#endif
  uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  for (uint i = sg; i < m; i += nsg) {
#ifdef ATT_BF16
    __global const ushort *base = kc + ((ulong)cl[i] * nkv + c) * ATT_D + lane * 16;
    float kv[16], db = 1.0f;
    for (uint j = 0; j < 16; j++) kv[j] = bf16_to_f32(base[j]);
#else
    // Lane l holds values 16l .. 16l+15: half of block l/2.
    __global const uchar *blk = K + cl[i] * cell_bytes + (lane / 2) * Q8_BLOCK;
    float db = vload_half(0, (__global const half *)blk);
    char16 v = vload16(0, (__global const char *)(blk + 2 + 16 * (lane % 2)));
    float kv[16] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7, v.s8, v.s9, v.sa, v.sb, v.sc, v.sd, v.se, v.sf};
#endif
    for (uint h = 0; h < ATT_GQA; h++) {
      __local const float *qh = &q[h][16 * lane];
      float part_ = 0.0f;
      for (uint t = 0; t < 16; t++) part_ += qh[t] * kv[t];
      float dot = sub_group_reduce_add(db * part_);
#ifdef ATT_BF16
      dot = bf16_to_f32(f32_to_bf16(dot));
#endif
      if (lane == 0) p[h][i] = dot * (1.0f / 16.0f);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global float *po = part + (((ulong)r * nq + c * ATT_GQA) * ATT_SPLITS + s) * ATT_PART;
  if (sg < ATT_GQA) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[sg][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = exp(p[sg][i] - mx);
      p[sg][i] = e;
      sum += e;
    }
    sum = sub_group_reduce_add(sum);
#ifdef ATT_BF16
    // As in the XMX path, round normalized probabilities and restore the split's weight.
    for (uint i = lane; i < m; i += SG_SIZE) p[sg][i] = bf16_to_f32(f32_to_bf16(p[sg][i] / sum)) * sum;
#endif
    if (lane == 0) {
      po[(ulong)sg * ATT_SPLITS * ATT_PART + ATT_D] = mx;
      po[(ulong)sg * ATT_SPLITS * ATT_PART + ATT_D + 1] = sum;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#ifndef ATT_BF16
  __global const uchar *vb = V + (d / 32) * Q8_BLOCK;
#endif
  float acc[ATT_GQA];
  for (uint h = 0; h < ATT_GQA; h++) acc[h] = 0.0f;
  // Eight cells' loads issued together, then summed in order.
  uint i = 0;
  for (; i + 8 <= m; i += 8) {
    float v[8];
    for (uint j = 0; j < 8; j++) {
#ifdef ATT_BF16
      v[j] = bf16_to_f32(vc[((ulong)cl[i + j] * nkv + c) * ATT_D + d]);
#else
      __global const uchar *b = vb + cl[i + j] * cell_bytes;
      v[j] = vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
#endif
    }
    for (uint j = 0; j < 8; j++)
      for (uint h = 0; h < ATT_GQA; h++) acc[h] += p[h][i + j] * v[j];
  }
  for (; i < m; i++) {
#ifdef ATT_BF16
    float v = bf16_to_f32(vc[((ulong)cl[i] * nkv + c) * ATT_D + d]);
#else
    __global const uchar *b = vb + cl[i] * cell_bytes;
    float v = vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
#endif
    for (uint h = 0; h < ATT_GQA; h++) acc[h] += p[h][i] * v;
  }
  for (uint h = 0; h < ATT_GQA; h++) po[(ulong)h * ATT_SPLITS * ATT_PART + d] = acc[h];
}

// The splits of attn_split combined in order, then the output gate; unless oa is null, the rows also go to oa as a8
// (a8.h; rows nq 256 + nq 32 bytes apart). Groups (nq, width), 256.
#ifdef ATT_BF16
REQD_SG __kernel void attn_merge(uint nq, __global const uint *ncells, __global const StepPlan *plan,
                                 __global const float *part, __global ushort *out) {
#else
REQD_SG __kernel void attn_merge(__global const float *Q, uint nq, __global const uint *ncells,
                                 __global const StepPlan *plan, __global const float *part, __global float *out,
                                 __global uchar *oa) {
  __local float os[ATT_D];
#endif
  uint lh = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  uint ns = (ncells[r] + ATT_SPLIT - 1) / ATT_SPLIT;
  __global const float *pt = part + ((ulong)r * nq + lh) * ATT_SPLITS * ATT_PART;
  float mx = -INFINITY;
  for (uint s = 0; s < ns; s++) mx = fmax(mx, pt[s * ATT_PART + ATT_D]);
  float acc = 0.0f, sum = 0.0f;
  for (uint s = 0; s < ns; s++) {
    float f = exp(pt[s * ATT_PART + ATT_D] - mx);
    acc += f * pt[s * ATT_PART + d];
    sum += f * pt[s * ATT_PART + ATT_D + 1];
  }
#ifdef ATT_BF16
  out[((ulong)r * nq + lh) * ATT_D + d] = f32_to_bf16(acc / sum);
#else
  float gate = Q[((ulong)r * nq + lh) * 2 * ATT_D + ATT_D + d];
  const float y = acc / sum * sigmoid(gate);
  out[((ulong)r * nq + lh) * ATT_D + d] = y;
  if (!oa) return;
  os[d] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint K = nq * ATT_D, i = sg_id();
  if (i < ATT_D / 32) a8_store(vload2(sg_lane(), os + 32 * i), oa + (ulong)r * (K + K / 8), K, lh * 8 + i);
#endif
}

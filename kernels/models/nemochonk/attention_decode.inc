// One work-group owns a query head's entire selection. Grid (1, rows, 32), local size 256.
// Each of the 16 subgroups writes one FP32 vector per head into the existing split scratch.
#define ATT_STRIPES (ATT_D / SG_SIZE)

REQD_SG __kernel void attn_split(__global const ushort *Q, __global const ushort *kc, __global const ushort *vc,
                                 __global const uint *pt, uint npp, uint nq, uint nkv, __global const uint *cells_all,
                                 __global const uint *ncells, __global const StepPlan *plan, __global float *part,
                          __global const ushort *host_k, __global const ushort *host_v, uint resident) {
  const uint r = get_group_id(1), h = get_group_id(2);
  if (r >= plan->nrows || h >= ATT_HEADS) return;
  const uint n = ncells[r], d = get_local_id(0), sg = sg_id(), lane = sg_lane();
  const ulong head = (ulong)r * nq + h;
  __local uint cells[ATT_CELLS];
  __local float scores[ATT_CELLS], red[64];
  for (uint i = d; i < n; i += ATT_D) {
    const uint pos = cells_all[(ulong)r * ATT_CELLS + i];
    cells[i] = (uint)kv_cell(kv_page(pt, npp, plan->rows[r].slot, pos), pos);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float q[16];
  for (uint j = 0; j < 16; ++j) q[j] = bf16_to_f32(Q[head * ATT_D + lane * 16 + j]);
  float mx = -INFINITY;
  for (uint i = sg; i < n; i += ATT_STRIPES) {
    __global const ushort *key = nano_kv(kc, host_k, resident, cells[i]) + lane * 16;
    float dot = 0.f;
    for (uint j = 0; j < 16; ++j) dot += q[j] * bf16_to_f32(key[j]);
    const float score = bf16_to_f32(f32_to_bf16(sg_sum(dot))) * (1.f / 16.f);
    mx = fmax(mx, score);
    if (!lane) scores[i] = score;
  }
  mx = wg_max(mx, red);
  float sum = 0.f;
  for (uint i = d; i < n; i += ATT_D) {
    scores[i] = exp(scores[i] - mx);
    sum += scores[i];
  }
  sum = wg_sum(sum, red);

  // BF16 rounding must follow the full softmax, before any partial value products.
  if (sg >= n) return;
  float8 lo = (float8)0.f, hi = (float8)0.f;
  for (uint i = sg; i < n; i += ATT_STRIPES) {
    const float p = bf16_to_f32(f32_to_bf16(scores[i] / sum));
    __global const ushort *v = nano_kv(vc, host_v, resident, cells[i]);
    lo += p * as_float8(convert_uint8(sg_read_us8(v)) << 16);
    hi += p * as_float8(convert_uint8(sg_read_us8(v + ATT_D / 2)) << 16);
  }
  __global float *dst = part + (head * ATT_STRIPES + sg) * ATT_D + lane;
  for (uint j = 0; j < 8; ++j) {
    dst[j * SG_SIZE] = lo[j];
    dst[(j + 8) * SG_SIZE] = hi[j];
  }
}

// Grid (nq, rows), local size 256. Empty stripes have no partial to read.
REQD_SG __kernel void attn_merge(uint nq, __global const uint *ncells, __global const StepPlan *plan,
                                 __global const float *part, __global ushort *out) {
  const uint r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  const ulong head = (ulong)r * nq + get_group_id(0);
  const uint stripes = min(ncells[r], (uint)ATT_STRIPES);
  float acc = 0.f;
  for (uint s = 0; s < stripes; ++s) acc += part[(head * ATT_STRIPES + s) * ATT_D + d];
  out[head * ATT_D + d] = f32_to_bf16(acc);
}
#undef ATT_STRIPES

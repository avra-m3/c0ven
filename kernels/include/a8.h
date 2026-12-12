// a8 activations (kernels/quant/decode.h): a row of K values as K int8 codes, then K / 32 float scales. Scale
// max|x| / 127, codes round(x / scale): the q8_1 rule (docs/spec/QUANT_FORMATS.md), with the scale kept in f32.
#ifndef KERNELS_A8_H
#define KERNELS_A8_H

#include "builtins.h"

#define A8_BYTES(K) ((K) + (K) / 8u)

// Unit u (values 32 u .. 32 u + 31) of the row at a, by one sub-group of 16: lane l holds values 2 l and 2 l + 1.
static inline char2 a8_codes(float2 v, float *scale) {
  const float amax = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
  *scale = amax / 127.0f;
  const float id = *scale != 0.0f ? 1.0f / *scale : 0.0f;
  return convert_char2(round(v * id));
}

static inline void a8_store(float2 v, __global uchar *a, uint K, uint u) {
  const uint lane = sg_lane();
  float d;
  vstore2(a8_codes(v, &d), lane, (__global char *)(a + 32 * u));
  if (lane == 0) ((__global float *)(a + K))[u] = d;
}

// Unit u of a row at a from block-loaded values: lane l holds values l and 16 + l. a + 32 u must be 16-byte aligned
// (for packed rows of A8_BYTES(K), K a multiple of 128). Avoids SLM staging when values are already block-loaded.
static inline void a8_store_block(float2 v, __global uchar *a, uint K, uint u) {
  float d;
  intel_sub_group_block_write_uc2(a + 32 * u, as_uchar2(a8_codes(v, &d)));
  if (sg_lane() == 0) ((__global float *)(a + K))[u] = d;
}

// Quantises a whole row of K floats (a multiple of 32) from local memory to a8 across the work-group's sub-groups.
static inline void a8_store_slm(__local const float *buf, __global uchar *out, uint K) {
  const uint sg = sg_id(), nsg = get_num_sub_groups(), lane = sg_lane();
  for (uint u = sg; u < K / 32u; u += nsg) a8_store(vload2(lane, buf + 32u * u), out, K, u);
}

#endif

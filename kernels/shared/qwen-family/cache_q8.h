// Q8_0 blocks of keys and values in the Qwen page layout.
#pragma once

// One block of 32 values with d = max|x| / 127 and q = round(x / d).
static inline void q8_0_store(__local const float *x, __global uchar *dst) {
  float amax = 0.0f;
  for (uint i = 0; i < 32; i++) amax = fmax(amax, fabs(x[i]));
  float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
  vstore_half(d, 0, (__global half *)dst);
  for (uint i = 0; i < 32; i++) ((__global char *)dst)[2 + i] = (char)round(x[i] * id);
}

static inline void q8_0_store_local(__local const float *x, __local uchar *dst) {
  float amax = 0.0f;
  for (uint i = 0; i < 32; i++) amax = fmax(amax, fabs(x[i]));
  float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
  vstore_half(d, 0, (__local half *)dst);
  for (uint i = 0; i < 32; i++) ((__local char *)dst)[2 + i] = (char)round(x[i] * id);
}

// Eight lanes quantize a head. Seventeen write 16 bytes each. All lanes meet both barriers.
static inline void q8_0_store_head(__local const float *x, __local uint4 *scratch, __global uchar *dst, uint d) {
  if (d < Q_ATT_D / 32) q8_0_store_local(x + 32 * d, (__local uchar *)scratch + d * Q8_BLOCK);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d < KV_HEAD_BYTES / 16) ((__global uint4 *)dst)[d] = scratch[d];
  barrier(CLK_LOCAL_MEM_FENCE);
}

static inline float q8_0_load(__global const uchar *row, uint d) {
  __global const uchar *b = row + (d / 32) * Q8_BLOCK;
  return vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
}

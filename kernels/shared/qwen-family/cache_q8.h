// Q8_0 blocks of keys and values in the Qwen page layout.
#pragma once

// One value per work-item. A 32-value block covers whole sub-groups (SIMD8, 16 or 32).
static inline char q8_0_quantize(float x, uint d, __local float *red, float *scale) {
  const uint width = get_sub_group_size();
  float amax = sub_group_reduce_max(fmax(0.0f, fabs(x)));
  if (width < 32) {
    if (sg_lane() == 0) red[sg_id()] = amax;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint first = (d & ~31u) / width;
    for (uint i = 0; i < 32 / width; i++) amax = fmax(amax, red[first + i]);
  }
  *scale = amax / 127.0f;
  const float inv = *scale != 0.0f ? 1.0f / *scale : 0.0f;
  return (char)round(x * inv);
}

static inline void q8_0_index(float x, uint d, __local float *red, __global uchar *row) {
  float scale;
  const char q = q8_0_quantize(x, d, red, &scale);
  __global uchar *dst = row + (d / 32) * Q8_BLOCK;
  if (d % 32 == 0) vstore_half(scale, 0, (__global half *)dst);
  ((__global char *)dst)[2 + d % 32] = q;
}

// Pack once for both the staging buffer and the resident copy. Barrier before reusing scratch.
static inline void q8_0_store_head(float x, uint d, __local float *red, __local uint4 *scratch,
                                   __global uchar *row, __global uchar *resident) {
  float scale;
  const char q = q8_0_quantize(x, d, red, &scale);
  __local uchar *dst = (__local uchar *)scratch + (d / 32) * Q8_BLOCK;
  if (d % 32 == 0) vstore_half(scale, 0, (__local half *)dst);
  ((__local char *)dst)[2 + d % 32] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d < KV_HEAD_BYTES / 16) {
    const uint4 word = scratch[d];
    ((__global uint4 *)row)[d] = word;
    if (resident) ((__global uint4 *)resident)[d] = word;
  }
}

static inline float q8_0_load(__global const uchar *row, uint d) {
  __global const uchar *b = row + (d / 32) * Q8_BLOCK;
  return vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
}

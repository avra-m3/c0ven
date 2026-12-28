// One work-group writes a paged Nano key or value. A pair of subgroups shares a block scale.
#pragma once

#include "kernel_sizes.h"
#include "mxfp8.h"

static inline void store_fp8_cell(__global uchar *dst, uint width, float value, __local float *maxima) {
  const uint d = get_local_id(0), block = d / 32;
  const float peak = sg_max(fabs(value));
  if (!sg_lane()) maxima[sg_id()] = peak;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uchar scale = mxfp8_ue8m0_from_amax(fmax(maxima[2 * block], maxima[2 * block + 1]));
  dst[d] = f32_to_e4m3fn(value, scale);
  if (d % 32 == 0) dst[width + block] = scale;
}

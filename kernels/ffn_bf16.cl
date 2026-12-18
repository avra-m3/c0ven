// W1 accumulates in float. Output: 0 FP32 (may alias src), 1 FP16, 2 BF16.
// Groups (values / 128), 128.
#include "activation.h"
#include "builtins.h"

__kernel void ffn_activate(__global const float *src, __global void *dst, uint format) {
  uint i = get_global_id(0);
  float v = softcapped_relu2(src[i]);
  if (format == 1) ((__global half *)dst)[i] = convert_half(v);
  else if (format == 2) ((__global ushort *)dst)[i] = f32_to_bf16(v);
  else ((__global float *)dst)[i] = v;
}

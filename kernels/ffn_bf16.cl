// W1 accumulates in float. Only packed prompt tiles narrow the activation to half.
// FP32 output may alias src. Groups (values / 128), 128.
#include "activation.h"
#include "builtins.h"

__kernel void ffn_activate(__global const float *src, __global void *dst, uint as_half_output) {
  uint i = get_global_id(0);
  float v = softcapped_relu2(src[i]);
  if (as_half_output) ((__global half *)dst)[i] = convert_half(v);
  else ((__global float *)dst)[i] = v;
}

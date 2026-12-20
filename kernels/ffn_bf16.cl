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

// Vectorized 4-element variant: groups (values / 512), 128.
__kernel void ffn_activate4(__global const float *src, __global void *dst, uint format) {
  uint i = get_global_id(0);
  float4 x = vload4(i, src);
  float4 v = (float4)(softcapped_relu2(x.s0), softcapped_relu2(x.s1),
                      softcapped_relu2(x.s2), softcapped_relu2(x.s3));
  if (format == 1)
    vstore4(convert_half4(v), i, (__global half *)dst);
  else if (format == 2)
    vstore4((ushort4)(f32_to_bf16(v.s0), f32_to_bf16(v.s1), f32_to_bf16(v.s2), f32_to_bf16(v.s3)),
            i, (__global ushort *)dst);
  else
    vstore4(v, i, (__global float *)dst);
}

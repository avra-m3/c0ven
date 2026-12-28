// Pixtral: channel-major patch merging, RMSNorm, adjacent-pair 2D RoPE and gated projections.
#include "builtins.h"

// The 14 by 14 RGB kernel has a partial K tile. Pad it once per image, not once per output row.
__kernel void pix_pad(__global const ushort *w, uint width, uint stride, __global ushort *padded) {
  const uint i = get_global_id(0);
  padded[i] = i % stride < width ? w[(i / stride) * width + i % stride] : 0;
}

// One work-group per patch. Only pre-normalization overwrites the FP32 residual.
__kernel void pix_norm(__global float *x, __global const ushort *scale, uint d, uint mode, __global ushort *a) {
  const uint t = get_group_id(0), lane = get_local_id(0);
  __global float *row = x + t * d;
  float sum = 0;
  for (uint i = lane; i < d; i += get_local_size(0)) sum += row[i] * row[i];
  const float inv = rsqrt(work_group_reduce_add(sum) / d + 1.e-5f);
  for (uint i = lane; i < d; i += get_local_size(0)) {
    const float v = row[i] * inv * bf16_to_f32(scale[i]);
    if (!mode) row[i] = v;
    else if (mode == 1) a[t * d + i] = f32_to_bf16(v);
    else a[(t & ~3u) * d + 4 * i + (t & 3u)] = f32_to_bf16(v);
  }
}

// Preserve the FP32 logits through attention. Small differences in early attention probabilities
// can change which patch dominates later layers.
__kernel void pix_rope(__global float *qkv, __global const float *cs, uint d, uint head) {
  const uint i = get_global_id(0) * 2, t = get_global_id(1);
  const float2 r = vload2(0, cs + t * head + i % head);
  for (uint p = 0; p < 2; ++p) {
    __global float *pair = qkv + (3 * t + p) * d + i;
    const float2 x = vload2(0, pair);
    vstore2((float2)(x.x * r.x - x.y * r.y, x.x * r.y + x.y * r.x), 0, pair);
  }
}

// One work-group per row and head. Each of its eight sub-groups handles one eighth of the keys.
REQD_SG __kernel void pix_attention(__global const float *qkv, uint n, uint d, float scale, __global ushort *out) {
  const uint t = get_group_id(0), off = get_group_id(1) * 128, lane = sg_lane(), sg = sg_id();
  __local float scores[4096], partial[8][128];
  qkv += off;
  const float8 q = sg_read_f32_8(qkv + 3 * t * d);
  float peak = -INFINITY;
  for (uint j = sg; j < n; j += 8) {
    const float8 k = sg_read_f32_8(qkv + (3 * j + 1) * d);
    const float score = sg_sum(dot(q.lo, k.lo) + dot(q.hi, k.hi));
    peak = fmax(peak, score);
    if (!lane) scores[j] = score;
  }
  peak = work_group_reduce_max(peak);
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0;
  float8 y = 0;
  for (uint j = sg; j < n; j += 8) {
    const float p = exp((scores[j] - peak) * scale);
    y += p * sg_read_f32_8(qkv + (3 * j + 2) * d);
    total += p;
  }
  for (uint i = 0; i < 8; ++i) partial[sg][i * 16 + lane] = y[i];
  const float inv = 1.f / work_group_reduce_add(lane ? 0.f : total);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint i = get_local_id(0);
  float z = 0;
  for (uint j = 0; j < 8; ++j) z += partial[j][i];
  out[t * d + off + i] = f32_to_bf16(z * inv);
}

__kernel void pix_add(__global float *x, __global const float *y) {
  const uint i = get_global_id(0);
  x[i] += y[i];
}

__kernel void pix_gate(__global const float *src, uint hidden, __global ushort *dst) {
  const uint i = get_global_id(0), t = get_global_id(1);
  const float gate = src[2 * t * hidden + i], up = src[(2 * t + 1) * hidden + i];
  dst[t * hidden + i] = f32_to_bf16(gate * (up / (1.f + exp(-gate))));
}

__kernel void pix_convert(__global const float *src, uint gelu, __global ushort *dst) {
  const uint i = get_global_id(0);
  float z = src[i];
  if (gelu) z *= .5f * (1.f + tanh(.79788456f * z * (1.f + .044715f * z * z)));
  dst[i] = f32_to_bf16(z);
}

// One subgroup per token. Bias affects membership only; the selected sigmoid values
// are normalized without bias and scaled together.
#include "nano_hc.h"
#include "topk.h"
#include "sync.h"
#define RT_SG SG_SIZE
#define RT_EXPERTS 512
#define RT_USED 10
#include "route.h"

REQD_SG __kernel void route_sigmoid(__global const float *logits, __global const float *bias, float scale,
                                   __global int *ids, __global float *weights) {
  __local uint2 cand[RT_SLM];
  uint key[RT_PER];
  const uint lane = sg_lane(), row = get_group_id(0);
  logits += row * RT_EXPERTS;
  for (uint j = 0; j < RT_PER; ++j) {
    uint id = lane + j * RT_SG;
    key[j] = topk_key(hc_gate(logits[id]) + bias[id] + 0.0f);
  }
  uint id = rt_top(key, cand).y;
  float v = lane < RT_USED ? hc_gate(logits[id]) : 0.f;
  float total = sg_sum(v);
  if (lane < RT_USED) {
    ids[row * RT_USED + lane] = id;
    weights[row * RT_USED + lane] = v / (total + 1e-20f) * scale;
  }
}

// One writer per latent channel. The rank order follows the gate; all ten
// contributions accumulate in FP32 before the BF16 boundary at latent RMSNorm.
__kernel void route_sum(__global const float *products, __global const float *products1,
                        __global const float *misses,
                        __global const uchar *on_host, __global const float *weights,
                        __global ushort *sum) {
  bool acquired = false;
  const uint row = get_group_id(1), col = get_global_id(0), i = row * 768 + col;
  float v = 0;
  for (uint k = 0; k < RT_USED; k++) {
    uint job = row * RT_USED + k;
    uint j = job * 768 + col;
    // A decode miss already spans the full intermediate width.
    float x;
    if (on_host[job]) {
      // The doorbell publishes all misses together. Each consuming work-item acquires once.
      if (!acquired) svm_acquire_fence();
      acquired = true;
      x = ((volatile __global const float *)misses)[j];
    } else {
      x = products1 ? products[j] + products1[j] : products[j];
    }
    v = fma(x, weights[job], v);
  }
  sum[i] = f32_to_bf16(v);
}

// Local weighted reduction of one card's [n, 10, 768] expert products into [n, 768] FP32.
__kernel void route_sum_local(__global const float *products, __global const float *weights,
                              __global float *out) {
  const uint row = get_group_id(1), col = get_global_id(0), i = row * 768 + col;
  float v = 0;
  for (uint k = 0; k < RT_USED; k++) {
    uint job = row * RT_USED + k;
    v = fma(products[job * 768 + col], weights[job], v);
  }
  out[i] = v;
}

__kernel void route_add(__global const ushort *shared_out, __global const ushort *up,
                        __global ushort *output) {
  uint i = get_global_id(0);
  output[i] = f32_to_bf16(bf16_to_f32(shared_out[i]) + bf16_to_f32(up[i]));
}

// One work-group per token after the expert reduction.
REQD_SG __kernel void latent_norm(__global const ushort *sum, __global const ushort *gamma, uint width,
                                 float eps, __global ushort *norm) {
  __local float red[64];
  uint base = get_group_id(0) * width;
  float ss = 0;
  for (uint i = get_local_id(0); i < width; i += get_local_size(0)) {
    float x = bf16_to_f32(sum[base + i]);
    ss += x * x;
  }
  float rs = hc_rms(ss, width, eps, red);
  for (uint i = get_local_id(0); i < width; i += get_local_size(0))
    norm[base + i] = f32_to_bf16(bf16_to_f32(sum[base + i]) * rs * bf16_to_f32(gamma[i]));
}

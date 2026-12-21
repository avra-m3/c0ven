// Four subgroups per token. Bias affects membership only; the selected sigmoid values
// are normalized without bias and scaled together.
#include "nano_hc.h"
#include "topk.h"
#define RT_EXPERTS 512
#define RT_USED 10

// 4 sub-groups (64 threads) per token: each sub-group handles 128 experts (8 exp()s/lane instead of 32),
// selects its local top-10, and sub-group 0 merges the 40 candidates with exact lower-ID tie-breaking.
REQD_SG __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void route_sigmoid(__global const float *logits, __global const float *bias, float scale,
                            __global int *ids, __global float *weights) {
  __local uint2 top40[4 * RT_USED];
  const uint lane = sg_lane(), sg = sg_id(), row = get_group_id(0);
  logits += row * RT_EXPERTS;
  uint key[8];
  const uint base = sg * 128u + lane;
  for (uint j = 0; j < 8u; ++j) {
    uint id = base + j * 16u;
    key[j] = topk_key(hc_gate(logits[id]) + bias[id] + 0.0f);
  }
  for (uint k = 0; k < RT_USED; ++k) {
    uint best_k = 0u, best_j = 0u;
    for (uint j = 0; j < 8u; ++j) {
      if (key[j] > best_k) {
        best_k = key[j];
        best_j = j;
      }
    }
    uint sg_max = sub_group_reduce_max(best_k);
    uint cand_id = (best_k == sg_max) ? (base + best_j * 16u) : 0xffffffffu;
    uint win_id = sub_group_reduce_min(cand_id);
    if (lane == 0u) top40[sg * RT_USED + k] = (uint2)(sg_max, win_id);
    if (cand_id == win_id) key[best_j] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0u) return;
  uint2 c[3];
  for (uint j = 0; j < 3u; ++j) {
    uint idx = lane + j * 16u;
    c[j] = idx < 4u * RT_USED ? top40[idx] : (uint2)(0u, 0xffffffffu);
  }
  uint win_out = 0u;
  for (uint k = 0; k < RT_USED; ++k) {
    uint best_k = 0u, best_id = 0xffffffffu, best_j = 0u;
    for (uint j = 0; j < 3u; ++j) {
      if (c[j].x > best_k || (c[j].x == best_k && c[j].y < best_id)) {
        best_k = c[j].x;
        best_id = c[j].y;
        best_j = j;
      }
    }
    uint sg_max = sub_group_reduce_max(best_k);
    uint cand_id = (best_k == sg_max) ? best_id : 0xffffffffu;
    uint win_id = sub_group_reduce_min(cand_id);
    if (lane == k) win_out = win_id;
    if (cand_id == win_id) c[best_j] = (uint2)(0u, 0xffffffffu);
  }
  float v = lane < RT_USED ? hc_gate(logits[win_out]) : 0.f;
  float total = sg_sum(v);
  if (lane < RT_USED) {
    ids[row * RT_USED + lane] = (int)win_out;
    weights[row * RT_USED + lane] = v / (total + 1e-20f) * scale;
  }
}

// One writer per latent channel. The rank order follows the gate; all ten
// contributions accumulate in FP32 before the BF16 boundary at latent RMSNorm.
__kernel void route_sum(__global const float *products, __global const float *products1,
                        __global const float *misses,
                        __global const uchar *on_host, __global const float *weights,
                        __global ushort *sum) {
  uint i = get_global_id(0), row = i / 768, col = i % 768;
  float v = 0;
  for (uint k = 0; k < RT_USED; k++) {
    uint job = row * RT_USED + k;
    uint j = job * 768 + col;
    // A decode miss already spans the full intermediate width.
    float x;
    if (on_host[job]) {
      // The CPU can publish while this list runs. Acquire again on each consuming work-item.
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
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
  uint i = get_global_id(0), row = i / 768, col = i % 768;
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
REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void latent_norm(__global const ushort *sum, __global const ushort *gamma, uint width,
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

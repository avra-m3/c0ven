// One subgroup per token. Bias affects membership only; the selected sigmoid values
// are normalized without bias and scaled together.
#include "nano_hc.h"
#include "topk.h"
#define RT_SG SG_SIZE
#define RT_EXPERTS 512
#define RT_USED 10
#include "route.h"

// 4 sub-groups (64 threads) per token: each sub-group handles 128 experts (8 exp()s/lane instead of 32),
// selects its local top-10, and sub-group 0 merges the 40 candidates with exact lower-ID tie-breaking.
REQD_SG __kernel void route_sigmoid(__global const float *logits, __global const float *bias, float scale,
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

// Local weighted reduction of GPU-resident ranks (!on_host[job]) with direct P2P peer write (Y2).
__kernel void route_sum_local_y2(__global const float *products, __global const uchar *on_host,
                                 __global const float *weights, __global float *local_out,
                                 __global float *peer_out) {
  uint i = get_global_id(0), row = i / 768u, col = i % 768u;
  float v = 0.0f;
  for (uint k = 0; k < RT_USED; ++k) {
    uint job = row * RT_USED + k;
    if (!on_host[job]) v = fma(products[job * 768u + col], weights[job], v);
  }
  local_out[i] = v;
  peer_out[i] = v;
}

// Combine ordered card0+card1 pre-weighted GPU sums with any CPU-computed misses into BF16 sum.
__kernel void route_sum_pair(__global const float *sum0, __global const float *sum1,
                             __global const float *misses, __global const uchar *on_host,
                             __global const float *weights, __global ushort *sum) {
  uint i = get_global_id(0), row = i / 768u, col = i % 768u;
  float v = sum0[i] + sum1[i];
  for (uint k = 0; k < RT_USED; ++k) {
    uint job = row * RT_USED + k;
    if (on_host[job]) {
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
      float x = ((volatile __global const float *)misses)[job * 768u + col];
      v = fma(x, weights[job], v);
    }
  }
  sum[i] = f32_to_bf16(v);
}

__kernel void route_add(__global const ushort *shared_out, __global const ushort *up,
                        __global ushort *output) {
  uint i = get_global_id(0);
  output[i] = f32_to_bf16(bf16_to_f32(shared_out[i]) + bf16_to_f32(up[i]));
}

// One work-group per token after the expert reduction: vectorized vload4 + single-barrier RMSNorm.
REQD_SG __kernel void latent_norm(__global const ushort *sum, __global const ushort *gamma, uint width,
                                 float eps, __global ushort *norm) {
  __local float red[16];
  const ulong base = (ulong)get_group_id(0) * width;
  const uint lid = get_local_id(0), lsz = get_local_size(0), n4 = width >> 2;
  if ((width & 3u) == 0u && n4 <= 4u * lsz) {
    float4 vals[4];
    float ss = 0.0f;
    uint k = 0;
    for (uint i4 = lid; i4 < n4; i4 += lsz, ++k) {
      ushort4 sv = vload4(i4, sum + base);
      float4 x = (float4)(bf16_to_f32(sv.s0), bf16_to_f32(sv.s1), bf16_to_f32(sv.s2), bf16_to_f32(sv.s3));
      vals[k] = x;
      ss += x.s0 * x.s0 + x.s1 * x.s1 + x.s2 * x.s2 + x.s3 * x.s3;
    }
    ss = sub_group_reduce_add(ss);
    if (sg_lane() == 0u) red[sg_id()] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint nsg = get_num_sub_groups();
    float tot = sub_group_reduce_add(sg_lane() < nsg ? red[sg_lane()] : 0.0f);
    float rs = rsqrt(tot / (float)width + eps);
    k = 0;
    for (uint i4 = lid; i4 < n4; i4 += lsz, ++k) {
      ushort4 gv = vload4(i4, gamma);
      float4 gf = (float4)(bf16_to_f32(gv.s0), bf16_to_f32(gv.s1), bf16_to_f32(gv.s2), bf16_to_f32(gv.s3));
      float4 o = vals[k] * rs * gf;
      vstore4((ushort4)(f32_to_bf16(o.s0), f32_to_bf16(o.s1), f32_to_bf16(o.s2), f32_to_bf16(o.s3)), i4, norm + base);
    }
    return;
  }
  float ss = 0.0f;
  for (uint i = lid; i < width; i += lsz) {
    float x = bf16_to_f32(sum[base + i]);
    ss += x * x;
  }
  ss = sub_group_reduce_add(ss);
  if (sg_lane() == 0u) red[sg_id()] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint nsg = get_num_sub_groups();
  float rs = rsqrt(sub_group_reduce_add(sg_lane() < nsg ? red[sg_lane()] : 0.0f) / (float)width + eps);
  for (uint i = lid; i < width; i += lsz)
    norm[base + i] = f32_to_bf16(bf16_to_f32(sum[base + i]) * rs * bf16_to_f32(gamma[i]));
}

// Fused route_sum + latent_norm for decode (width = 768, 1 WG of 256 threads per row).
// Preserves exact BF16 boundary between weighted reduction and RMSNorm.
REQD_SG __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void route_sum_norm(__global const float *products, __global const float *products1,
                             __global const float *misses, __global const uchar *on_host,
                             __global const float *weights, __global const ushort *gamma,
                             float eps, __global ushort *norm) {
  __local float red[64];
  const uint row = get_group_id(0), lid = get_local_id(0);
  float vals[3];
  float ss = 0.0f;
  for (uint c = 0; c < 3u; ++c) {
    const uint col = lid + c * 256u;
    float v = 0.0f;
    for (uint k = 0; k < RT_USED; ++k) {
      const uint job = row * RT_USED + k;
      const uint j = job * 768u + col;
      float x;
      if (on_host[job]) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
        x = ((volatile __global const float *)misses)[j];
      } else {
        x = products1 ? products[j] + products1[j] : products[j];
      }
      v = fma(x, weights[job], v);
    }
    const float xr = hc_round(v);
    vals[c] = xr;
    ss += xr * xr;
  }
  const float rs = hc_rms(ss, 768u, eps, red);
  const uint base = row * 768u;
  for (uint c = 0; c < 3u; ++c) {
    const uint col = lid + c * 256u;
    norm[base + col] = f32_to_bf16(vals[c] * rs * bf16_to_f32(gamma[col]));
  }
}

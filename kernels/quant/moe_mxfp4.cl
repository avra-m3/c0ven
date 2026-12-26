// Nano's B60 (Xe2) kernels: the Alchemist (HPG) build of this module holds no Nano kernel.
#ifdef ENGINE_HPG
__kernel void nano_xe2_only(void) {}
#else
// MXFP4 expert products. Each slot holds matrices of N x K codes followed by one E8M0 byte per 32 values.
// Assignment a reads x[a * K ..] and writes y[a * N ..]. N is a multiple of 64 and K a multiple of 32.
#include "a8.h"
#include "builtins.h"
#include "doorbell.h"
#include "moe_tile.h"
#include "group_slots.h"

// Keep the original row and rank as the activation index in both products.
kernel void moe_decode_groups(global const uint *ids, global const uint *slots, uint experts, uint ranks,
                              global uchar *mask, global uint *request,
                              global uint *count, global uint *asg, global MoeGroup *groups, uint limit) {
  local int sl[128];
  local uint head_of[128], scan[128];
  uint i = get_local_id(0);
  if (!i && request) publish_request(request, 1);
  // The assignment array doubles as the slot map until the group's local copy is complete.
  if (i < ranks) {
    asg[i] = ids[i] < experts ? slots[ids[i]] : ~0u;
    mask[i] = asg[i] == ~0u;
  }
  group_slots((global const int *)asg, ranks, limit, groups, count, sl, head_of, scan);
  if (i < ranks)
    asg[i] = i;
}

// The draft bank is fully resident. Keep each rank in place, including when a replay changes its expert.
kernel void moe_draft_tiles(global const uint *ids, global const uint *slots, uint n, global uchar *mask,
                            global uint *count, global uint *asg, global MoeTile *tiles) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  if (!i) *count = n;
  mask[i] = 0;
  asg[i] = i;
  tiles[i] = (MoeTile){ids[i], slots[ids[i]], i, 1};
}

kernel void moe_decode_join(global const uchar *mask, uint ranks, global const uint *answer, global uint *stuck) {
  for (uint i = 0; i < ranks; i++) {
    if (mask[i]) {
      await_answer(answer, 1, stuck);
      return;
    }
  }
}

// Quantize [rows, K] BF16 matrix into packed MXFP4 (codes run then E8M0 scales run).
// One sub-group (16 lanes) per 32-value block, 4 sub-groups/WG: groups ceil(total_blocks / 4), local 64.
static inline uchar f32_to_e2m1(float x) {
  uchar sign = x < 0.0f ? 8u : 0u;
  float a = fabs(x);
  uchar code = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u
             : a < 2.5f  ? 4u : a < 3.5f  ? 5u : a < 5.0f  ? 6u : 7u;
  return code ? (sign | code) : 0u;
}

REQD_SG __kernel void bf16_to_mxfp4(__global const ushort *src, uint total_blocks,
                                    __global uchar *dst_codes, __global uchar *dst_scales) {
  const uint b = get_group_id(0) * 4u + sg_id();
  if (b >= total_blocks) return;
  const uint lane = sg_lane();
  const ushort2 xv = vload2(lane, src + (ulong)b * 32u);
  const float x0 = bf16_to_f32(xv.s0), x1 = bf16_to_f32(xv.s1);
  const float amax = sub_group_reduce_max(max(fabs(x0), fabs(x1)));
  uint exp_u = 0u;
  float inv_scale = 0.0f;
  if (amax > 0.0f) {
    const float target = amax * (1.0f / 6.0f);
    const uint bits = as_uint(target);
    exp_u = ((bits + 0x007fffffu) >> 23) & 0xffu;
    exp_u = clamp(exp_u, 1u, 254u);
    inv_scale = as_float((254u - exp_u) << 23);
  }
  const uchar c0 = f32_to_e2m1(x0 * inv_scale);
  const uchar c1 = f32_to_e2m1(x1 * inv_scale);
  dst_codes[(ulong)b * 16u + lane] = c0 | (uchar)(c1 << 4);
  if (lane == 0u) dst_scales[b] = (uchar)exp_u;
}

// Directly quantize BF16 input rows [rows, K] into A8 [rows, K + K/8] without duplicating across ranks.
// One sub-group per 32 values, 4 sub-groups/WG: groups ceil(K / 32 * rows / 4), local 64.
REQD_SG __kernel void moe_quantize_bf16_a8(global const ushort *x, uint K, uint rows, global uchar *out) {
  uint units = K / 32u;
  uint g = get_group_id(0) * 4u + sg_id();
  if (g >= units * rows) return;
  uint t = g / units, u = g % units;
  ushort2 xv = vload2(sg_lane(), x + (ulong)t * K + 32u * u);
  a8_store((float2)(bf16_to_f32(xv.s0), bf16_to_f32(xv.s1)), out + (ulong)t * (K + K / 8u), K, u);
}

// Gather in product order. Assignment numbers keep their original row and rank across tiles.
// Groups (width / 256, assignments), 64 (ushort4 vectorized). Decode needs float input for quantize_a8.
kernel void moe_gather_bf16(global const ushort *x, global const uint *asg, uint ranks, uint width,
                            uint decode, global void *dst) {
  uint a = get_group_id(1), i4 = get_global_id(0);
  uint src_row = asg[a] / ranks;
  ushort4 xv = vload4(i4, x + (ulong)src_row * width);
  float4 v = (float4)(bf16_to_f32(xv.s0), bf16_to_f32(xv.s1), bf16_to_f32(xv.s2), bf16_to_f32(xv.s3));
  if (decode) vstore4(v, i4, (global float *)dst + (ulong)a * width);
  else vstore4(convert_half4_rte(v), i4, (global half *)dst + (ulong)a * width);
}

// Only resident assignments have a source row. Leave the other ranks for the miss path.
kernel void moe_scatter_f32(global const float *src, global const uint *asg, uint width, global float *y) {
  uint a = get_group_id(1), i = get_global_id(0);
  y[(ulong)asg[a] * width + i] = src[a * width + i];
}

static inline void init_pairs(local half2 *pairs) {
  const half values[16] = {0, 0.5h, 1, 1.5h, 2, 3, 4, 6, -0.0h, -0.5h, -1, -1.5h, -2, -3, -4, -6};
  for (uint i = get_local_id(0); i < 256; i += get_local_size(0))
    pairs[i] = (half2)(values[i & 15], values[i >> 4]);
  barrier(CLK_LOCAL_MEM_FENCE);
}

// Scale byte 0 is 2^-127; 255 denotes NaN.
static inline float scale_f32(uint e) { return as_float(e == 255 ? 0x7fc00000u : e << 23); }

static inline half8 unpack8_raw(uint q, local const half2 *pairs) {
  return (half8)(pairs[q & 255], pairs[(q >> 8) & 255], pairs[(q >> 16) & 255], pairs[q >> 24]);
}

// Four adjacent lanes share a scale and read one 32-value block. Reuse each lane's weights for up to four rows.
// Multiply by scale_f32 in FP32 so small/large E8M0 scales never underflow or overflow FP16.
REQD_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_g(global const uchar *cache, ulong slot_bytes, ulong matrix_offset, global const MoeGroup *groups,
                        global const uint *ngroups, uint N, uint K, global const half *x, global float *y) {
  if (get_group_id(1) >= *ngroups) return;
  local half2 pairs[256];
  init_pairs(pairs);
  global const MoeGroup *g = groups + get_group_id(1);
  global const uchar *codes = cache + (ulong)g->slot * slot_bytes + matrix_offset;
  global const uchar *scales = codes + N * K / 2;
  const uint r = get_group_id(0) * MOE_WG_ROWS + sg_id() * 4 + sg_lane() / 4;
  const uint lane = sg_lane() & 3, n = g->n;
  uint asg[4];
  float acc[4] = {0};
  for (uint i = 0; i < 4; i++) asg[i] = i < n ? g->asg[i] : 0;
  for (uint u = 0; u < K / 32; u++) {
    uint b = r * (K / 32) + u;
    uint q = ld_u32(codes + 16 * b + 4 * lane);
    half8 w = unpack8_raw(q, pairs);
    float s = scale_f32(scales[b]);
    for (uint i = 0; i < 4; i++) {
      if (i < n) {
        half8 a = vload8(4 * u + lane, x + (ulong)asg[i] * K);
        acc[i] += (dot(convert_float4(a.lo), convert_float4(w.lo)) + dot(convert_float4(a.hi), convert_float4(w.hi))) * s;
      }
    }
  }
  for (uint i = 0; i < 4; i++) {
    if (i < n) {
      float v = acc[i] + sg_xor(acc[i], 1);
      v += sg_xor(v, 2);
      if (lane == 0) y[(ulong)asg[i] * N + r] = v;
    }
  }
}

// Each lane supplies one output column to DPAS. The 2D reads zero-fill past the tile's last assignment.
// Normal scales (e in [113, 140]) apply an exact FP16 power-of-2 exponent shift; extreme scales apply scale_f32 in FP32.
static inline void product_tile(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                global float *y, local const half2 *pairs, const uint chunks) {
  const uint r = get_group_id(0) * 64 + sg_id() * SG_SIZE + sg_lane();
  global const uchar *scales = codes + N * K / 2;
  float8 acc[MOE_TILE / 8];
  for (uint i = 0; i < 4 * chunks; i++) acc[i] = (float8)0;
  for (uint u = 0; u < K / 32; u++) {
    uint b = r * (K / 32) + u;
    uint4 q = vload4(b, (global const uint *)codes);
    const uint e = scales[b];
    const bool fast_e = (e >= 113u && e <= 140u);
    const half hs = fast_e ? as_half((ushort)((e - 112u) << 10)) : (half)1.0h;
    const float fs = fast_e ? 1.0f : scale_f32(e);
    for (uint h = 0; h < 2; h++) {
      half16 wh = (half16)(unpack8_raw(q[2 * h], pairs), unpack8_raw(q[2 * h + 1], pairs));
      if (fast_e) wh *= hs;
      int8 w = as_int8(wh);
      for (uint c = 0; c < chunks; c++) {
        ushort a[32];
        sg_load_rows32((global const ushort *)x, K * 2, t.start + t.count, K * 2, 32 * u + 16 * h, t.start + 32 * c, a);
        for (uint i = 0; i < 4; i++) {
          short8 av = as_short8(vload8(i, a));
          if (fast_e) acc[4 * c + i] = dpas_f16(av, w, acc[4 * c + i]);
          else acc[4 * c + i] += dpas_f16(av, w, (float8)0) * fs;
        }
      }
    }
  }
  for (uint i = 0; i < 4 * chunks; i++)
    for (uint j = 0; j < 8; j++)
      if (8 * i + j < t.count) y[(ulong)(t.start + 8 * i + j) * N + r] = acc[i][j];
}

// TN=1, 8 subgroups/WG (128 output cols/WG, 128 GRF): 2D block-read transpose of MXFP4 codes (2 blocks = 64 weights/row
// per load), shared SLM pairs[256] LUT across 8 subgroups. Exact FP16 exponent scale for e in [113, 140], and exact
// post-DPAS FP32 scaling for small/large scales so no block loses precision to FP16 underflow/overflow.
// Fused W1 + softcapped_relu2 -> FP16 output (mode=1), or W2 + indirect scatter -> FP32 output (mode=2).
// Requires N % 128 == 0 and K % 128 == 0 (codes pitch = K / 2 is a multiple of 64 bytes).
static inline void product_tile_fused(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                      global void *y, global const uint *asg, local const half2 *pairs,
                                      const uint chunks, const uint mode) {
  const uint col0 = get_group_id(0) * 128 + sg_id() * SG_SIZE;
  const uint lane = sg_lane();
  const uint r = col0 + lane;
  const uint kb = K / 32;
  const uint pitch = K / 2;
  global const uchar *scales = codes + (ulong)N * pitch;
  float8 acc[MOE_TILE / 8];
  for (uint i = 0; i < 4 * chunks; i++) acc[i] = (float8)0;
  for (uint u = 0; u < kb; u += 2) {
    uint q8[8];
    sg_load_cols16((global const ushort *)codes, pitch, N, pitch, 4 * u, col0, q8);
    const ushort e2 = ld_u16(scales + (ulong)r * kb + u);
    __attribute__((opencl_unroll_hint)) for (uint bu = 0; bu < 2; bu++) {
      const uint e = bu == 0 ? (e2 & 255u) : (e2 >> 8);
      const bool fast_e = (e >= 113u && e <= 140u);
      const half hs = fast_e ? as_half((ushort)((e - 112u) << 10)) : (half)1.0h;
      const float fs = fast_e ? 1.0f : scale_f32(e);
      __attribute__((opencl_unroll_hint)) for (uint h = 0; h < 2; h++) {
        const uint qlo = q8[4 * bu + 2 * h];
        const uint qhi = q8[4 * bu + 2 * h + 1];
        half16 wh = (half16)(unpack8_raw(qlo, pairs), unpack8_raw(qhi, pairs));
        if (fast_e) wh *= hs;
        const int8 w = as_int8(wh);
        for (uint c = 0; c < chunks; c++) {
          ushort a[32];
          sg_load_rows32((global const ushort *)x, K * 2, t.start + t.count, K * 2, 32 * (u + bu) + 16 * h,
                         t.start + 32 * c, a);
          const uint rem = t.count - 32 * c;
          if (fast_e) {
            acc[4 * c + 0] = dpas_f16(as_short8(vload8(0, a)), w, acc[4 * c + 0]);
            if (rem > 8)  acc[4 * c + 1] = dpas_f16(as_short8(vload8(1, a)), w, acc[4 * c + 1]);
            if (rem > 16) acc[4 * c + 2] = dpas_f16(as_short8(vload8(2, a)), w, acc[4 * c + 2]);
            if (rem > 24) acc[4 * c + 3] = dpas_f16(as_short8(vload8(3, a)), w, acc[4 * c + 3]);
          } else {
            acc[4 * c + 0] += dpas_f16(as_short8(vload8(0, a)), w, (float8)0) * fs;
            if (rem > 8)  acc[4 * c + 1] += dpas_f16(as_short8(vload8(1, a)), w, (float8)0) * fs;
            if (rem > 16) acc[4 * c + 2] += dpas_f16(as_short8(vload8(2, a)), w, (float8)0) * fs;
            if (rem > 24) acc[4 * c + 3] += dpas_f16(as_short8(vload8(3, a)), w, (float8)0) * fs;
          }
        }
      }
    }
  }
  if (mode == 1) {
    global half *yh = (global half *)y;
    const uint ypitch = N * 2;
    for (uint i = 0; i < 4 * chunks; i++) {
      if (8 * i >= t.count) break;
      float v[8];
      vstore8(acc[i], 0, v);
      for (uint j = 0; j < 8; j++) {
        float x = v[j];
        if (x <= 0.0f) {
          v[j] = 0.0f;
        } else {
          float z = 16.0f * tanh(x * 0.0625f);
          v[j] = z * z;
        }
      }
      sg_store_f16_8x16(yh, ypitch, t.start + t.count, ypitch, (int)col0, (int)(t.start + 8 * i), vload8(0, v));
    }
  } else {
    global float *yf = (global float *)y;
    for (uint i = 0; i < 4 * chunks; i++) {
      float v[8];
      vstore8(acc[i], 0, v);
      for (uint j = 0; j < 8; j++) {
        const uint m = 8 * i + j;
        if (m < t.count) yf[(ulong)asg[t.start + m] * N + r] = v[j];
      }
    }
  }
}

REQD_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_w1_act(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                             global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                             global const half *x, global half *y) {
  if (get_group_id(1) >= *ntiles) return;
  local half2 pairs[256];
  init_pairs(pairs);
  MoeTile t = tiles[get_group_id(1)];
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + matrix_offset;
  if (t.count <= 32)
    product_tile_fused(codes, t, N, K, x, y, 0, pairs, 1, 1);
  else
    product_tile_fused(codes, t, N, K, x, y, 0, pairs, 2, 1);
}

REQD_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_w2_scatter(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                                 global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                                 global const half *x, global const uint *asg, global float *y) {
  if (get_group_id(1) >= *ntiles) return;
  local half2 pairs[256];
  init_pairs(pairs);
  MoeTile t = tiles[get_group_id(1)];
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + matrix_offset;
  if (t.count <= 32)
    product_tile_fused(codes, t, N, K, x, y, asg, pairs, 1, 2);
  else
    product_tile_fused(codes, t, N, K, x, y, asg, pairs, 2, 2);
}

REQD_SG __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void moe_mxfp4_t(global const uchar *cache, ulong slot_bytes, ulong matrix_offset, global const MoeTile *tiles,
                        global const uint *ntiles, uint N, uint K, global const half *x, global float *y) {
  if (get_group_id(1) >= *ntiles) return;
  local half2 pairs[256];
  init_pairs(pairs);
  MoeTile t = tiles[get_group_id(1)];
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + matrix_offset;
  if (t.count <= 32)
    product_tile(codes, t, N, K, x, y, pairs, 1);
  else
    product_tile(codes, t, N, K, x, y, pairs, 2);
}
#endif  // ENGINE_HPG

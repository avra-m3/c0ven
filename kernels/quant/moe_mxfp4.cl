// Nano's B60 (Xe2) kernels: the Alchemist (HPG) build of this module holds no Nano kernel.
#ifdef ENGINE_HPG
__kernel void nano_xe2_only(void) {}
#else
// MXFP4 expert products. Each slot holds matrices of N x K codes followed by one E8M0 byte per 32 values.
// Assignment a reads x[a * K ..] and writes y[a * N ..]. N is a multiple of 64 and K a multiple of 32.
#include "activation.h"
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

kernel void moe_decode_join(global const uchar *mask, uint ranks, global const uint *answer, global uint *stuck) {
  for (uint i = 0; i < ranks; i++) {
    if (mask[i]) {
      await_answer(answer, 1, stuck);
      return;
    }
  }
}

// Gather in product order. Assignment numbers keep their original row and rank across tiles.
// Groups (width / 128, assignments), 128. Decode needs float input for quantize_a8.
kernel void moe_gather_bf16(global const ushort *x, global const uint *asg, uint ranks, uint width,
                            uint decode, global void *dst) {
  uint a = get_group_id(1), i = get_global_id(0);
  float v = bf16_to_f32(x[(ulong)(asg[a] / ranks) * width + i]);
  if (decode) ((global float *)dst)[a * width + i] = v;
  else ((global half *)dst)[a * width + i] = convert_half_rte(v);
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

// Scale before rounding to half. Scale byte 0 (2^-127) rounds every code to signed zero; 255 denotes NaN.
static inline float scale_f32(uint e) { return as_float(e == 255 ? 0x7fc00000u : e << 23); }

static inline half8 unpack8(uint q, float scale, local const half2 *pairs) {
  half8 w = (half8)(pairs[q & 255], pairs[(q >> 8) & 255], pairs[(q >> 16) & 255], pairs[q >> 24]);
  return convert_half8_rte(convert_float8(w) * scale);
}

// Four adjacent lanes share a scale and read one 32-value block. Reuse each lane's weights for up to four rows.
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
    half8 w = unpack8(q, scale_f32(scales[b]), pairs);
    for (uint i = 0; i < 4; i++) {
      if (i < n) {
        half8 a = vload8(4 * u + lane, x + (ulong)asg[i] * K);
        acc[i] += dot(convert_float4(a.lo), convert_float4(w.lo)) + dot(convert_float4(a.hi), convert_float4(w.hi));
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
static inline void product_tile(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                global float *y, local const half2 *pairs, const uint chunks) {
  const uint r = get_group_id(0) * 64 + sg_id() * SG_SIZE + sg_lane();
  global const uchar *scales = codes + N * K / 2;
  float8 acc[MOE_TILE / 8];
  for (uint i = 0; i < 4 * chunks; i++) acc[i] = (float8)0;
  for (uint u = 0; u < K / 32; u++) {
    uint b = r * (K / 32) + u;
    uint4 q = vload4(b, (global const uint *)codes);
    float scale = scale_f32(scales[b]);
    for (uint h = 0; h < 2; h++) {
      int8 w = as_int8((half16)(unpack8(q[2 * h], scale, pairs), unpack8(q[2 * h + 1], scale, pairs)));
      for (uint c = 0; c < chunks; c++) {
        ushort a[32];
        sg_load_rows32((global const ushort *)x, K * 2, t.start + t.count, K * 2, 32 * u + 16 * h, t.start + 32 * c, a);
        for (uint i = 0; i < 4; i++)
          acc[4 * c + i] = dpas_f16(as_short8(vload8(i, a)), w, acc[4 * c + i]);
      }
    }
  }
  for (uint i = 0; i < 4 * chunks; i++)
    for (uint j = 0; j < 8; j++)
      if (8 * i + j < t.count) y[(ulong)(t.start + 8 * i + j) * N + r] = acc[i][j];
}

static inline half8 unpack8_fast(uint q, uint e, local const half2 *pairs) {
  half8 w = (half8)(pairs[q & 255], pairs[(q >> 8) & 255], pairs[(q >> 16) & 255], pairs[q >> 24]);
  if (e >= 113u && e <= 140u) {
    half hs = as_half((ushort)((e - 112u) << 10));
    return w * hs;
  }
  return convert_half8_rte(convert_float8(w) * scale_f32(e));
}

// TN=2 (128 output cols/WG, 32 cols/subgroup): 2x activation reuse + fast FP16 power-of-2 scale.
// Fused W1 + softcapped_relu2 -> FP16 output (mode=1), or W2 + indirect scatter -> FP32 output (mode=2).
static inline void product_tile_tn2(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                    global void *y, global const uint *asg, local const half2 *pairs,
                                    const uint chunks, const uint mode) {
  const uint r0 = get_group_id(0) * 128 + sg_id() * 32 + sg_lane();
  const uint r1 = r0 + 16;
  global const uchar *scales = codes + N * K / 2;
  float8 acc0[MOE_TILE / 8], acc1[MOE_TILE / 8];
  for (uint i = 0; i < 4 * chunks; i++) {
    acc0[i] = (float8)0;
    acc1[i] = (float8)0;
  }
  for (uint u = 0; u < K / 32; u++) {
    const uint b0 = r0 * (K / 32) + u, b1 = r1 * (K / 32) + u;
    const uint4 q0 = vload4(b0, (global const uint *)codes);
    const uint4 q1 = vload4(b1, (global const uint *)codes);
    const uint e0 = scales[b0], e1 = scales[b1];
    for (uint h = 0; h < 2; h++) {
      const int8 w0 = as_int8((half16)(unpack8_fast(q0[2 * h], e0, pairs), unpack8_fast(q0[2 * h + 1], e0, pairs)));
      const int8 w1 = as_int8((half16)(unpack8_fast(q1[2 * h], e1, pairs), unpack8_fast(q1[2 * h + 1], e1, pairs)));
      for (uint c = 0; c < chunks; c++) {
        ushort a[32];
        sg_load_rows32((global const ushort *)x, K * 2, t.start + t.count, K * 2, 32 * u + 16 * h, t.start + 32 * c, a);
        for (uint i = 0; i < 4; i++) {
          const short8 av = as_short8(vload8(i, a));
          acc0[4 * c + i] = dpas_f16(av, w0, acc0[4 * c + i]);
          acc1[4 * c + i] = dpas_f16(av, w1, acc1[4 * c + i]);
        }
      }
    }
  }
  if (mode == 1) {
    global half *yh = (global half *)y;
    for (uint i = 0; i < 4 * chunks; i++) {
      float v0[8], v1[8];
      vstore8(acc0[i], 0, v0);
      vstore8(acc1[i], 0, v1);
      for (uint j = 0; j < 8; j++) {
        const uint m = 8 * i + j;
        if (m < t.count) {
          const ulong row = (ulong)(t.start + m) * N;
          yh[row + r0] = convert_half(softcapped_relu2(v0[j]));
          yh[row + r1] = convert_half(softcapped_relu2(v1[j]));
        }
      }
    }
  } else {
    global float *yf = (global float *)y;
    for (uint i = 0; i < 4 * chunks; i++) {
      float v0[8], v1[8];
      vstore8(acc0[i], 0, v0);
      vstore8(acc1[i], 0, v1);
      for (uint j = 0; j < 8; j++) {
        const uint m = 8 * i + j;
        if (m < t.count) {
          const ulong row = (ulong)asg[t.start + m] * N;
          yf[row + r0] = v0[j];
          yf[row + r1] = v1[j];
        }
      }
    }
  }
}

REQD_SG __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void moe_mxfp4_w1_act(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                             global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                             global const half *x, global half *y) {
  if (get_group_id(1) >= *ntiles) return;
  local half2 pairs[256];
  init_pairs(pairs);
  MoeTile t = tiles[get_group_id(1)];
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + matrix_offset;
  if (t.count <= 32)
    product_tile_tn2(codes, t, N, K, x, y, 0, pairs, 1, 1);
  else
    product_tile_tn2(codes, t, N, K, x, y, 0, pairs, 2, 1);
}

REQD_SG __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void moe_mxfp4_w2_scatter(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                                 global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                                 global const half *x, global const uint *asg, global float *y) {
  if (get_group_id(1) >= *ntiles) return;
  local half2 pairs[256];
  init_pairs(pairs);
  MoeTile t = tiles[get_group_id(1)];
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + matrix_offset;
  if (t.count <= 32)
    product_tile_tn2(codes, t, N, K, x, y, asg, pairs, 1, 2);
  else
    product_tile_tn2(codes, t, N, K, x, y, asg, pairs, 2, 2);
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

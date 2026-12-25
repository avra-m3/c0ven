// Xe-HPG MXFP4 products. decode_unit returns twice the signed E2M1 value and half the
// block scale. Apply the scale after the dot so it never passes through FP16.
#include "activation.h"
#define QTYPE QT_MXFP4
#include "decode.h"

static inline float mx_block(global const uchar *codes, uint blocks, uint b, local const uchar *grid, uint w[8]) {
  float scale, hi, mn, mh;
  decode_unit(codes, blocks, b, 0, w, &scale, &hi, &mn, &mh, grid);
  return scale;
}

REQD_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_g(global const uchar *cache, ulong slot_bytes, ulong matrix_offset, global const MoeGroup *groups,
                        global const uint *ngroups, uint N, uint K, global const half *x, global float *y) {
  if (get_group_id(1) >= *ngroups) return;
  LOAD_GRID(0)
  global const MoeGroup *g = groups + get_group_id(1);
  global const uchar *codes = cache + (ulong)g->slot * slot_bytes + matrix_offset;
  const uint r = get_group_id(0) * MOE_WG_ROWS + get_local_id(0) / 4, lane = sg_lane() % 4;
  float acc[MOE_GROUP_MAX] = {0};
  for (uint u = lane; u < K / 32; u += 4) {
    uint w[8];
    const float scale = mx_block(codes, N * (K / 32), r * (K / 32) + u, grid, w);
    for (uint i = 0; i < g->n; ++i) {
      global const half *a = x + (ulong)g->asg[i] * K + 32 * u;
      float sum = 0;
      for (uint j = 0; j < 8; ++j)
        sum += dot(convert_float4(vload4(j, a)), convert_float4(as_char4(w[j])));
      acc[i] += scale * sum;
    }
  }
  for (uint i = 0; i < g->n; ++i) {
    float v = acc[i] + sg_xor(acc[i], 1);
    v += sg_xor(v, 2);
    if (!lane) y[(ulong)g->asg[i] * N + r] = v;
  }
}

// One output column per lane. The activation load pads only to the end of this expert's tile.
static inline void mx_tile(global const uchar *cache, ulong slot_bytes, ulong offset, MoeTile t, uint N, uint K,
                           global const half *x, global const uint *asg, global half *activated, global float *y,
                           local const uchar *grid) {
  global const uchar *codes = cache + (ulong)t.slot * slot_bytes + offset;
  const uint col = get_global_id(0), end = t.start + t.count;
  for (uint row = t.start; row < end; row += 8) {
    float8 acc = (float8)0;
    for (uint u = 0; u < K / 32; ++u) {
      uint w[8];
      const float scale = mx_block(codes, N * (K / 32), col * (K / 32) + u, grid, w);
      float8 block = (float8)0;
      for (uint h = 0; h < 2; ++h) {
        xmx_a_t a = xmx_load_a8((global const ushort *)x, K, end, 32 * u + 16 * h, row);
        int8 b = as_int8(convert_half16(as_char16(vload4(h, w))));
        block = xmx_dpas_f16(a, b, block);
      }
      acc += scale * block;
    }
    for (uint m = 0; m < 8 && row + m < end; ++m) {
      if (activated) activated[(ulong)(row + m) * N + col] = convert_half(softcapped_relu2(acc[m]));
      else y[(ulong)(asg ? asg[row + m] : row + m) * N + col] = acc[m];
    }
  }
}

REQD_XMX_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_w1_act(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                             global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                             global const half *x, global half *y) {
  if (get_group_id(1) >= *ntiles) return;
  LOAD_GRID(0)
  mx_tile(cache, slot_bytes, matrix_offset, tiles[get_group_id(1)], N, K, x, 0, y, 0, grid);
}

REQD_XMX_SG __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_mxfp4_w2_scatter(global const uchar *cache, ulong slot_bytes, ulong matrix_offset,
                                 global const MoeTile *tiles, global const uint *ntiles, uint N, uint K,
                                 global const half *x, global const uint *asg, global float *y) {
  if (get_group_id(1) >= *ntiles) return;
  LOAD_GRID(0)
  mx_tile(cache, slot_bytes, matrix_offset, tiles[get_group_id(1)], N, K, x, asg, 0, y, grid);
}

REQD_XMX_SG __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void moe_mxfp4_t(global const uchar *cache, ulong slot_bytes, ulong matrix_offset, global const MoeTile *tiles,
                        global const uint *ntiles, uint N, uint K, global const half *x, global float *y) {
  if (get_group_id(1) >= *ntiles) return;
  LOAD_GRID(0)
  mx_tile(cache, slot_bytes, matrix_offset, tiles[get_group_id(1)], N, K, x, 0, 0, y, grid);
}

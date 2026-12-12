// Q4 gate and up on Xe2. Each lane keeps 32 weights in four words throughout the product.
#ifndef KERNELS_GATE_UP_A8_H
#define KERNELS_GATE_UP_A8_H

// Pair weight l with weight l+16 in each byte so A can use the same pair order for both file formats.
static inline uint4 q4_operand(__global const uchar *W, ulong n, ulong k, uint s, float2 *sm) {
  __global const uchar *qs = FIELD(0, k);
#if QTYPE == QT_Q4_K
  __global const uint *p = (__global const uint *)(qs + 32 * (s / 2));
  uint shift = 4 * (s & 1);
  uint4 lo = vload4(0, p) >> shift, hi = vload4(1, p) >> shift;
  *sm = k_scale_min(FIELD(1, k), FIELD(2, k), s);
  return (lo & 0x0f0f0f0fu) | ((hi << 4) & 0xf0f0f0f0u);
#else
  *sm = (float2)(ld_half(FIELD(1, k)), 0.0f);
  // Q4_0 file blocks are only 2-byte aligned. Toggling each sign bit maps codes 0..15 to -8..7.
  return as_uint4(vload8(0, (__global const ushort *)qs)) ^ 0x88888888u;
#endif
}

// As moe_gate_up_t, with grouped activation rows ldx_bytes apart: K signed bytes, K/32 float scales and K/32 int sums.
REQD_SG __kernel void moe_gate_up_a8_t(__global const uchar *base, ulong slot_bytes, __global const MoeTile *tiles,
                                       __global const uint *ntiles, uint rows, uint bpr, ulong up_off,
                                       __global const uchar *X, uint K, uint ldx_bytes, __global half *H, uint hsigma,
                                       __global const uchar *grids) {
  if (get_group_id(1) >= *ntiles) return;
  const MoeTile t = tiles[get_group_id(1)];
  const uint r = get_group_id(0) * 64 + sg_id() * SG_SIZE + sg_lane();
  const ulong n = (ulong)rows * bpr, k0 = (ulong)min(r, rows - 1) * bpr;
  __global const uchar *G = tile_base(base, slot_bytes, t);
  // Two DPAS tiles share each weight read. The last group clamps its input reads to the assignment range.
  for (uint i = 0; i < t.count; i += 16) {
    float8 g[2] = {(float8)0, (float8)0}, v[2] = {(float8)0, (float8)0};
    for (uint u = 0; u < K / 32; u++) {
      ulong k = k0 + u / UNITS_PER_BLOCK;
      float2 gm, vm;
      uint4 bg = q4_operand(G, n, k, u % UNITS_PER_BLOCK, &gm);
      uint4 bv = q4_operand(G + up_off, n, k, u % UNITS_PER_BLOCK, &vm);
      #pragma unroll
      for (uint h = 0; h < 2; h++) {
        if (i + 8 * h >= t.count) break;
        short8 a;
        float8 da;
#if QTYPE == QT_Q4_K
        float8 sum;
#endif
        #pragma unroll
        for (uint m = 0; m < 8; m++) {
          uint row = t.start + min(i + 8 * h + m, t.count - 1);
          __global const uchar *x = X + (ulong)row * ldx_bytes;
          a[m] = sg_read_a8_halves(x + 32 * u);
          da[m] = ((__global const float *)(x + K))[u];
#if QTYPE == QT_Q4_K
          sum[m] = (float)((__global const int *)(x + K + K / 8))[u];
#endif
        }
#if QTYPE == QT_Q4_K
        float8 gate = fma(convert_float8(dpas_i8_u4(a, bg)), gm.x, -sum * gm.y);
        float8 up = fma(convert_float8(dpas_i8_u4(a, bv)), vm.x, -sum * vm.y);
#else
        float8 gate = convert_float8(dpas_i8_i4(a, as_int4(bg))) * gm.x;
        float8 up = convert_float8(dpas_i8_i4(a, as_int4(bv))) * vm.x;
#endif
        g[h] = fma(da, gate, g[h]);
        v[h] = fma(da, up, v[h]);
      }
    }
    if (r < rows) {
      for (uint j = 0; j < min(16u, t.count - i); j++)
        H[(ulong)(t.start + i + j) * rows + (hsigma ? sigma4(r) : r)] =
            convert_half(SWIGLU(g[j / 8][j % 8], v[j / 8][j % 8]));
    }
  }
}

#endif

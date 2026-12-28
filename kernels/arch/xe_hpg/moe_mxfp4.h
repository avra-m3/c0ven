// Eight adjacent output columns per XMX sub-group. Mode 0 is a plain projection,
// 1 applies softcapped ReLU² and 2 scatters the projection to the original ranks.
#include "xmx.h"

static inline void product_tile_fused(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                      global void *y, global const uint *asg, local const half2 *pairs,
                                      const uint chunks, const uint mode) {
  const uint col = get_global_id(0), blocks = K / 32;
  global const uchar *scales = codes + (ulong)N * K / 2;
  for (uint i = 0; i < t.count; i += 8) {
    float8 acc = 0;
    for (uint u = 0; u < blocks; u++) {
      const uint b = col * blocks + u;
      const uint4 q = vload4(b, (global const uint *)codes);
      const uint e = scales[b];
      const int8 lo = as_int8((half16)(unpack8_raw(q.s0, pairs), unpack8_raw(q.s1, pairs)));
      const int8 hi = as_int8((half16)(unpack8_raw(q.s2, pairs), unpack8_raw(q.s3, pairs)));
      const xmx_a_t a = xmx_load_a8((global const ushort *)x, K, t.start + t.count, u * 32, t.start + i);
      const xmx_a_t b16 = xmx_load_a8((global const ushort *)x, K, t.start + t.count, u * 32 + 16, t.start + i);
      const float8 dot = xmx_dpas_f16(b16, hi, xmx_dpas_f16(a, lo, (float8)0.0f));
      acc += dot * scale_f32(e);
    }
    for (uint j = 0; j < 8 && i + j < t.count; ++j) {
      const uint row = t.start + i + j;
      if (mode == 1) {
        const float v = 16.f * tanh(fmax(acc[j], 0.f) * .0625f);
        ((global half *)y)[(ulong)row * N + col] = convert_half(v * v);
      } else {
        const uint dst = mode == 2 ? asg[row] : row;
        ((global float *)y)[(ulong)dst * N + col] = acc[j];
      }
    }
  }
}

static inline void product_tile(global const uchar *codes, MoeTile t, uint N, uint K, global const half *x,
                                global float *y, local const half2 *pairs, const uint chunks) {
  product_tile_fused(codes, t, N, K, x, y, 0, pairs, chunks, 0);
}

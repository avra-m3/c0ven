// One work-item per value in a whole matrix. Codes and scales are separate checkpoint planes.
#include "quant.h"

static inline float mxfp4_value(uint code, uint scale) {
  if (scale == 255) return as_float(0x7fc00000u);
  const uint sign = (code & 8u) << 28;
  const uint magnitude = code & 7u;
  if (!magnitude) return as_float(sign);

  // E8M0 and float share bias 127. E2M1's 0.5 normalises to 1.0 with exponent -1.
  const int exponent = (int)scale + (int)(magnitude >> 1) - 1;
  const uint fraction = magnitude == 1 ? 0u : (magnitude & 1u) << 22;
  if (exponent >= 255) return as_float(sign | 0x7f800000u);
  // Shift the implicit bit into the fraction without flushing subnormals to zero.
  if (exponent <= 0) return as_float(sign | ((0x800000u | fraction) >> (1 - exponent)));
  return as_float(sign | ((uint)exponent << 23) | fraction);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void dequant_mxfp4(global const uchar *codes, global const uchar *scales, global float *out, uint values) {
  const uint i = get_global_id(0);
  if (i >= values) return;
  const uint code = (codes[i / 2] >> (4 * (i & 1))) & 15;
  out[i] = mxfp4_value(code, scales[i / quant_block_values(QT_MXFP4)]);
}

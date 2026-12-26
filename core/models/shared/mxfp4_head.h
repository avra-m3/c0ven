// Shared MXFP4 quantized draft LM head helper (reuses moe_mxfp4 and moe_mxfp4_g1 kernels).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "moe_tile.h"
#include "quant.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace engine::shared::mxfp4_head {

inline bool enabled_by_env() {
  const char *v = std::getenv("ENGINE_DFLASH_MXFP4_HEAD");
  return v && std::strcmp(v, "1") == 0;
}

inline bool compatible(uint32_t rows, uint32_t K) {
  return rows > 0 && K > 0 && (K % 32u == 0) && (rows % MOE_WG_ROWS == 0);
}

inline size_t packed_bytes(uint32_t rows, uint32_t K) {
  return size_t(rows) * (K / 32u) * 17u;
}

inline uint8_t f32_to_e2m1(float x) {
  const uint8_t sign = x < 0.0f ? 8u : 0u;
  const float a = std::fabs(x);
  const uint8_t code = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u
                     : a < 2.5f  ? 4u : a < 3.5f  ? 5u : a < 5.0f  ? 6u : 7u;
  return code ? uint8_t(sign | code) : uint8_t(0u);
}

// Quantize row-major FP32 [rows, K] into packed MXFP4 ([blocks * 16] codes followed by [blocks] E8M0 scales),
// matching kernels/quant/moe_mxfp4.cl bf16_to_mxfp4.
inline void quantize_f32(const float *src, uint32_t rows, uint32_t K, uint8_t *dst) {
  if (!compatible(rows, K)) throw std::invalid_argument("incompatible MXFP4 draft head shape");
  const size_t blocks = size_t(rows) * (K / 32u);
  uint8_t *codes = dst;
  uint8_t *scales = dst + blocks * 16u;
  for (size_t b = 0; b < blocks; ++b) {
    const float *x = src + b * 32u;
    float amax = 0.0f;
    for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
    uint32_t exp_u = 0u;
    float inv_scale = 0.0f;
    if (amax > 0.0f) {
      const float target = amax * (1.0f / 6.0f);
      uint32_t bits = 0;
      std::memcpy(&bits, &target, sizeof(bits));
      exp_u = std::clamp<uint32_t>(((bits + 0x007fffffu) >> 23) & 0xffu, 1u, 254u);
      const uint32_t inv_bits = (254u - exp_u) << 23;
      std::memcpy(&inv_scale, &inv_bits, sizeof(inv_scale));
    }
    for (size_t lane = 0; lane < 16u; ++lane) {
      const uint8_t c0 = f32_to_e2m1(x[2u * lane] * inv_scale);
      const uint8_t c1 = f32_to_e2m1(x[2u * lane + 1u] * inv_scale);
      codes[b * 16u + lane] = uint8_t(c0 | (c1 << 4));
    }
    scales[b] = uint8_t(exp_u);
  }
}

inline void build_from_bf16(ze::List &q, ze::Library &lib, uint32_t card, const void *bf16_weights,
                            uint8_t *dst, uint32_t rows, uint32_t K) {
  const uint32_t blocks = rows * (K / 32u);
  q.launch(lib.get(card, "moe_mxfp4", "bf16_to_mxfp4"),
           {bf16_weights, blocks, dst, dst + size_t(blocks) * 16u},
           (blocks + 3u) / 4u, 1, 1, 64);
}

// A multi-slot DFlash pass can have more tokens than the head has accumulators.
template <class Launch>
void head_batches(uint32_t ntok, const uint8_t *a8, uint32_t stride, float *logits, uint32_t rows, Launch launch) {
  for (uint32_t t = 0; t < ntok; t += MXFP4_HEAD_TOKENS)
    launch(a8 + size_t(t) * stride, std::min<uint32_t>(ntok - t, MXFP4_HEAD_TOKENS), logits + size_t(t) * rows);
}

inline void launch_a8(ze::List &q, ze::Library &lib, uint32_t card, const uint8_t *packed, uint32_t rows,
                      uint32_t K, const uint8_t *a8, uint32_t ntok, float *logits) {
  const uint32_t in_blocks = K / 32u, in_stride = K + K / 8u;
  auto kernel = lib.get(card, "moe_mxfp4_g1", "mv_mxfp4_head");
  head_batches(ntok, a8, in_stride, logits, rows, [&](const uint8_t *x, uint32_t n, float *y) {
    q.launch(kernel, {packed, rows, in_blocks, x, K, in_stride, n, y},
             rows / MOE_WG_ROWS, 1, 1, 16u * MOE_WG_ROWS / MOE_DOWN_ROWS(QT_MXFP4, 1));
  });
}

inline void launch_from_bf16(ze::List &q, ze::Library &lib, uint32_t card, const uint8_t *packed, uint32_t rows,
                             uint32_t K, const uint16_t *x_bf16, uint8_t *a8_scratch, uint32_t ntok,
                             float *logits) {
  const uint32_t in_blocks = K / 32u;
  q.launch(lib.get(card, "moe_mxfp4", "moe_quantize_bf16_a8"),
           {x_bf16, K, ntok, a8_scratch}, (ntok * in_blocks + 3u) / 4u, 1, 1, 64);
  launch_a8(q, lib, card, packed, rows, K, a8_scratch, ntok, logits);
}

}  // namespace engine::shared::mxfp4_head

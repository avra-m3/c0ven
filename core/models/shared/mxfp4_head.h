// Shared MXFP4 quantized draft LM head helper (reuses moe_mxfp4 and moe_mxfp4_g1 kernels).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "moe_tile.h"
#include "quant.h"
#include "ze/library.h"
#include "ze/ze.h"

namespace engine::shared::mxfp4_head {

inline bool compatible(uint32_t rows, uint32_t K) {
  return rows > 0 && K > 0 && (K % 32u == 0) && (rows % MOE_WG_ROWS == 0);
}

inline size_t packed_bytes(uint32_t rows, uint32_t K) {
  return size_t(rows) * (K / 32u) * 17u;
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

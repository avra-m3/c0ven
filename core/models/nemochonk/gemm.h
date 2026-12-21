// XMX BF16 GEMM dispatch for Nano prompt projections, keeping 8-row mv_xmx_bf16 for decode.
#pragma once

#include <cstdint>

#include "ze/library.h"

namespace engine::nemochonk {

// For rows > 8 with a device/USM ntok pointer, runs kernels/gemm.cl (yhalf=0 for FP32, yhalf=2 for BF16).
// For decode (rows <= 8) or without ntok, runs zero-SLM mv_xmx_bf16_k1 (large N) or small-SLM mv_xmx_bf16_ks.
inline void project_bf16(ze::List &list, ze::Library &lib, uint32_t card, const void *w, uint32_t n, uint32_t k,
                         uint32_t rows, const uint32_t *counts, const uint32_t *ntok, const uint16_t *x,
                         float *y_f32, uint32_t ldy, uint16_t *y_bf16, float * /*mv_scratch*/ = nullptr,
                         uint32_t mode = 0u, void *y2_peer = nullptr) {
  if (rows <= 8 || !ntok) {
    if ((rows == 1u || rows == 2u) && n >= 768u && (k % 256u == 0u)) {
      auto mv = lib.get(card, "common_r8", rows == 1u ? "mv_bf16_1d_t1" : "mv_bf16_1d_t2");
      list.launch(mv, {w, n, k, k, x, y_f32, ldy, mode, 1.f, y_bf16, ldy, static_cast<float *>(y2_peer)},
                  (n + 3u) / 4u, 1, 1, 64);
      return;
    }
    const bool use_k1 = (n >= 16384u);
    const uint32_t ksplit = (k % 128u == 0u) ? 8u : 4u;
    auto mv = lib.get(card, "common_r8", use_k1 ? "mv_xmx_bf16_k1" : "mv_xmx_bf16_ks");
    for (uint32_t r = 0; r < rows; r += 8) {
      float *yf = y_f32 ? y_f32 + size_t(r) * ldy : nullptr;
      uint16_t *yb = y_bf16 ? y_bf16 + size_t(r) * ldy : nullptr;
      float *y2 = y2_peer ? static_cast<float *>(y2_peer) + size_t(r) * ldy : nullptr;
      if (use_k1) {
        list.launch(mv, {w, n, k, k, x + size_t(r) * k, counts + r / 8, yf, ldy, mode, 1.f, yb, ldy, y2},
                    (n + 63u) / 64u, 1, 1, 64);
      } else {
        list.launch(mv, {w, n, k, k, x + size_t(r) * k, counts + r / 8, yf, ldy, mode, 1.f, ksplit, yb, ldy, y2},
                    (n + 15u) / 16u, 1, 1, 16u * ksplit);
      }
    }
    return;
  }
  const uint32_t yhalf = y_f32 ? 0u : 2u;
  void *y = y_f32 ? static_cast<void *>(y_f32) : static_cast<void *>(y_bf16);
  const void *y2 = y2_peer;
  const uint32_t y2_r1 = y2 ? rows : 0u;
  const bool small_n = n <= 128;
  const bool small_t = rows <= 64;
  const char *mod = small_n ? "gemm_bf16_t4n1" : (small_t ? "gemm_bf16_t4n2" : "gemm_bf16");
  const uint32_t tile_n = small_n ? 64u : 128u;
  const uint32_t tile_t = (small_n || small_t) ? 32u : 64u;
  const uint32_t band = (!small_n && !small_t && n >= 512 && rows >= 128) ? 4u : 0u;
  list.launch(lib.get(card, mod, "gemm"),
              {w, n, k, k, x, k, ntok, y, ldy, yhalf, mode, 1.f, y2, band, 0u, y2_r1},
              (n + tile_n - 1) / tile_n, (rows + tile_t - 1) / tile_t, 1, 64);
}

}  // namespace engine::nemochonk

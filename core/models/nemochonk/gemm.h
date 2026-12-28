// Nano projections use split-K matvec for up to eight rows at a time.
#pragma once

#include <cstdint>

#include "models/nemochonk/residency.h"
#include "models/shared/kernel_layout.h"
#include "ze/library.h"

namespace engine::nemochonk {

// Larger prompts use GEMM when the device can read their total row count.
inline void project_bf16(ze::List &list, ze::Library &lib, uint32_t card, const void *w, uint32_t n, uint32_t k,
                         uint32_t rows, const uint32_t *counts, const uint32_t *ntok, const uint16_t *x,
                         float *y_f32, uint32_t ldy, uint16_t *y_bf16, float * /*mv_scratch*/ = nullptr,
                         uint32_t mode = 0u, void *y2_peer = nullptr, bool ordered = false) {
  if (rows <= 8 || !ntok) {
    const auto mv_l = kernel_layout::select_nano_mv_xmx(lib.arch(card), k, ordered);
    auto mv = lib.get(card, "common_r8", "mv_xmx_bf16_ks");
    for (uint32_t r = 0; r < rows; r += 8) {
      float *yf = y_f32 ? y_f32 + size_t(r) * ldy : nullptr;
      uint16_t *yb = y_bf16 ? y_bf16 + size_t(r) * ldy : nullptr;
      float *y2 = y2_peer ? static_cast<float *>(y2_peer) + size_t(r) * ldy : nullptr;
      list.launch(mv, {w, n, k, k, x + size_t(r) * k, counts + r / 8, yf, ldy, mode, 1.f, mv_l.ksplit, yb, ldy, y2},
                  mv_l.groups_n(n), 1, 1, mv_l.local_x);
    }
    return;
  }
  const uint32_t yhalf = y_f32 ? 0u : 2u;
  void *y = y_f32 ? static_cast<void *>(y_f32) : static_cast<void *>(y_bf16);
  const void *y2 = y2_peer;
  const uint32_t y2_r1 = y2 ? rows : 0u;
  const auto gl = kernel_layout::select_nano_gemm(lib.arch(card), n, k, rows);
  list.launch(lib.get(card, gl.module, gl.kernel),
              {w, n, k, k, x, k, ntok, y, ldy, yhalf, mode, 1.f, y2, gl.band, 0u, y2_r1},
              gl.groups_n(n), gl.groups_t(rows), 1, gl.local_x);
}

inline void project_mxfp8(ze::List &list, ze::Library &lib, uint32_t card, const void *w, uint32_t n, uint32_t k,
                          uint32_t rows, const uint32_t *counts, const uint32_t *ntok, const uint16_t *x,
                          float *y, uint32_t ldy, uint16_t *yb, uint32_t mode, float *peer, uint32_t split) {
  if (rows > 8 && ntok) {
    list.launch(lib.get(card, "mxfp8", "gemm_mxfp8"), {w, n, k, x, ntok, y, ldy, yb, peer, mode},
                (n + 63) / 64, (rows + 63) / 64, 1, 64);
    return;
  }
  auto mv = lib.get(card, "mxfp8", "mv_mxfp8_ks");
  for (uint32_t r = 0; r < rows; r += 8) {
    const auto offset = size_t(r) * ldy;
    list.launch(mv, {w, n, k, x + size_t(r) * k, counts + r / 8, y ? y + offset : nullptr, ldy,
                     yb ? yb + offset : nullptr, peer ? peer + offset : nullptr, mode, split},
                (n + 15) / 16, 1, 1, 16 * split);
  }
}

inline void project_weight(ze::List &list, ze::Library &lib, const Residency &weights, uint32_t card,
                           const std::string &name, uint32_t n, uint32_t k, uint32_t rows, const uint32_t *counts,
                           const uint32_t *ntok, const uint16_t *x, float *y, uint32_t ldy, uint16_t *yb,
                           uint32_t mode = 0, float *peer = nullptr, bool ordered = false) {
  const auto *w = (card ? weights.trunk1 : weights.trunk).at(name);
  if (!weights.is_mxfp8(name))
    return project_bf16(list, lib, card, w, n, k, rows, counts, ntok, x, y, ldy, yb, nullptr, mode, peer, ordered);
  const uint32_t split = ordered ? 1u : k % 256 == 0 ? 8u : k % 128 == 0 ? 4u : 1u;
  project_mxfp8(list, lib, card, w, n, k, rows, counts, ntok, x, y, ldy, yb, mode, peer, split);
}

// FFN and attention can retain the input of their output projection in FP32.
inline void project_f32(ze::List &list, ze::Library &lib, const Residency &weights, uint32_t card,
                        const std::string &name, uint32_t n, uint32_t k, uint32_t rows, const float *x, float *y) {
  const auto *w = (card ? weights.trunk1 : weights.trunk).at(name);
  if (weights.is_mxfp8(name))
    list.launch(lib.get(card, "mxfp8", "matvec_mxfp8"), {w, n, k, x, rows, y}, (n + 3) / 4, 1, 1, 64);
  else
    list.launch(lib.get(card, "common_r8", "matvec_bf16"),
                {w, n, k, x, k, rows, y, n, 0u, 1.f, 16u}, (n + 3) / 4, 1, 1, 64);
}

}  // namespace engine::nemochonk

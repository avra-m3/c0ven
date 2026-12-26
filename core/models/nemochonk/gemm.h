// Nano BF16 projections use split-K matvec for up to eight rows at a time.
#pragma once

#include <cstdint>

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

}  // namespace engine::nemochonk

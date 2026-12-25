// MXFP4 tile inputs and untiled reference. The scales span both limits of the fast FP16 product.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "moe_tile.h"
#include "nemochonk_reference.h"

namespace nano_ref {
struct Products {
  static constexpr unsigned rows = 45, n = 128, k = 128, bytes = n * k / 32 * 17;
  MoeTile tiles[3] = {{0, 0, 0, 1}, {1, 1, 1, 35}, {0, 0, 36, 9}};
  uint32_t asg[rows];
  uint8_t packed[2 * bytes];
  ggml_fp16_t x[rows * k];
  std::vector<double> y;

  Products() : y(rows * n) {
    for (unsigned r = 0; r < rows; ++r) {
      asg[r] = rows - r - 1;
      for (unsigned d = 0; d < k; ++d) x[r * k + d] = ggml_fp32_to_fp16((int((r + 3 * d) % 17) - 8) / 32.f);
    }
    for (unsigned s = 0; s < 2; ++s) {
      auto *w = packed + s * bytes;
      for (unsigned j = 0; j < n * k / 2; ++j) w[j] = uint8_t(13 * j + 5 * s + j / 64);
      for (unsigned j = 0; j < n * k / 32; ++j) {
        constexpr uint8_t scales[] = {111, 125, 127, 141};
        w[n * k / 2 + j] = scales[(j / 4 + s) % 4];
      }
    }
    for (auto t : tiles)
      for (unsigned r = t.start; r < t.start + t.count; ++r)
        for (unsigned c = 0; c < n; ++c)
          for (unsigned d = 0; d < k; ++d) {
            const auto *w = packed + t.slot * bytes;
            const auto i = c * k + d;
            const auto code = (w[i / 2] >> (4 * (i % 2))) & 15;
            const auto value = std::ldexp(e2m1[code & 7], int(w[n * k / 2 + i / 32]) - 127);
            y[r * n + c] += (code & 8 ? -value : value) * ggml_fp16_to_fp32(x[r * k + d]);
          }
  }
};
}  // namespace nano_ref

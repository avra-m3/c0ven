#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "models/shared/mxfp4_head.h"
#include "step.h"

int main() {
  using namespace engine::shared::mxfp4_head;
  constexpr uint32_t rows = MOE_WG_ROWS, K = 64, stride = K + K / 8;
  if (!compatible(rows, 32) || compatible(rows, 16) || packed_bytes(rows, K) != rows * 2 * 17) std::abort();

  std::vector<uint8_t> a8(STEP_MAX_ROWS * stride);
  std::vector<float> logits(STEP_MAX_ROWS * rows);
  for (uint32_t ntok = 1; ntok <= STEP_MAX_ROWS; ntok++) {
    uint32_t seen = 0;
    head_batches(ntok, a8.data(), stride, logits.data(), rows, [&](const uint8_t *x, uint32_t n, float *y) {
      if (x != a8.data() + seen * stride || y != logits.data() + seen * rows ||
          n != std::min<uint32_t>(ntok - seen, MXFP4_HEAD_TOKENS))
        std::abort();
      seen += n;
    });
    if (seen != ntok) std::abort();
  }

  std::vector<float> w(rows * K);
  for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.37f) * 3.0f;
  std::vector<uint8_t> packed(packed_bytes(rows, K));
  quantize_f32(w.data(), rows, K, packed.data());

  const size_t blocks = size_t(rows) * (K / 32u);
  const uint8_t *codes = packed.data();
  const uint8_t *scales = packed.data() + blocks * 16u;
  constexpr float e2m1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  double max_err = 0.0;
  for (size_t b = 0; b < blocks; ++b) {
    const float sc = std::ldexp(1.0f, int(scales[b]) - 127);
    for (size_t lane = 0; lane < 16u; ++lane) {
      const uint8_t byte = codes[b * 16u + lane];
      for (int p = 0; p < 2; ++p) {
        const uint8_t nibble = (byte >> (4 * p)) & 15u;
        const float val = ((nibble & 8u) ? -1.0f : 1.0f) * e2m1[nibble & 7u] * sc;
        const double err = std::fabs(double(val) - double(w[b * 32u + 2 * lane + p]));
        if (err > max_err) max_err = err;
      }
    }
  }
  if (max_err > 1.0) std::abort();
  return 0;
}

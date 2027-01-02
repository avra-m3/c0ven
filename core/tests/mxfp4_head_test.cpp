#include <algorithm>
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
  return 0;
}

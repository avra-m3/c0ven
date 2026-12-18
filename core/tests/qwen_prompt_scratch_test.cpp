// The score and FP16 K/V views within a card's prompt attention region.
#include "models/shared/qwen-family/prompt_scratch.h"

using engine::qwen_family::prompt_scratch;

int main() {
  constexpr uint64_t mib = 1ull << 20;
  const auto pair = prompt_scratch(4352, 262144, 4, 2, 1, 256);
  const auto single = prompt_scratch(4352, 262144, 4, 1, 2, 256);
  if (pair.bytes != 544 * mib || pair.v_offset != 128 * mib) return 1;
  if (single.bytes != 1088 * mib || single.v_offset != 256 * mib) return 1;
  if (prompt_scratch(4352, 4356, 4, 2, 1, 256).bytes != 4352 * 545 * 4) return 1;

  // A small bucket at a larger capacity still needs both full heads.
  const auto small = prompt_scratch(64, 128, 4, 2, 1, 256);
  alignas(256) uint8_t region[128 * 1024];
  struct {
    float *scores;
    uint16_t *kh, *vh;
  } p{reinterpret_cast<float *>(region), nullptr, nullptr};
  small.bind(p);
  if (small.bytes != sizeof(region) || reinterpret_cast<uint8_t *>(p.kh) != region) return 1;
  if (reinterpret_cast<uint8_t *>(p.vh) != region + sizeof(region) / 2) return 1;
}

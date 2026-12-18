#include "models/nemochonk/ffn.h"

#include <algorithm>
#include <stdexcept>

namespace engine::nemochonk {

void FFN::record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                 const uint16_t *input, Scratch s, uint16_t *output) const {
  if (!index || !rows) throw std::invalid_argument("invalid Nano FFN run");
  // The shared expert is named after the preceding mixer in the checkpoint.
  const auto prefix = "layers." + std::to_string(index - is_shared) + (is_shared ? ".shared_experts." : ".ffn.ffn.");
  const auto width = is_shared ? shared : dense;
  auto *w1 = weights.trunk.at(prefix + "w1.weight"), *w2 = weights.trunk.at(prefix + "w2.weight");
  auto mv = lib.get(card, "common", "mv_xmx_bf16");
  auto activate = lib.get(card, "ffn_bf16", "ffn_activate");
  const void *none = nullptr;
  for (uint32_t r = 0; r < rows; r += 8) {
    auto *count = counts + r / 8;
    const auto n = std::min(8u, rows - r);
    list.launch(mv, {w1, width, E, E, input + r * E, count, s.hidden, width, 0u, 1.f, width, 4u, none},
                width / 16, 1, 1, 64);
    // Rounding the squared activation to BF16 before W2 amplifies errors in outlier channels.
    list.launch(activate, {s.hidden, s.hidden, 0u}, n * width / 128, 1, 1, 128);
    list.launch(lib.get(card, "common", "matvec_bf16"),
                {w2, E, width, s.hidden, width, n, s.down, E, 0u, 1.f, 16u}, E / 4, 1, 1, 64);
    list.launch(lib.get(card, "common", "to_bf16_rows"), {s.down, E, E, count, output + r * E}, E / 64, n, 1, 64);
  }
}

}  // namespace engine::nemochonk

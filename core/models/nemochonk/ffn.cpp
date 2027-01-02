#include "models/nemochonk/ffn.h"
#include "models/nemochonk/gemm.h"

#include <algorithm>
#include <stdexcept>

namespace engine::nemochonk {

void FFN::record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                 const uint16_t *input, Scratch s, uint16_t *output) const {
  tiles(list, index, is_shared, rows, counts, input, s, output, nullptr, nullptr);
}

void FFN::record_partial(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                         const uint16_t *input, Scratch s, float *partial, float *peer_partial) const {
  if (!partial) throw std::invalid_argument("missing Nano FFN partial");
  tiles(list, index, is_shared, rows, counts, input, s, nullptr, partial, peer_partial);
}

void FFN::tiles(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                const uint16_t *input, Scratch s, uint16_t *output, float *partial, float *peer_partial) const {
  if (!index || !rows || !s.hidden) throw std::invalid_argument("invalid Nano FFN run");
  // The shared expert is named after the preceding mixer in the checkpoint.
  const auto prefix = layer_prefix(index - is_shared) + (is_shared ? "shared_experts." : "ffn.ffn.");
  const auto width = (is_shared ? shared : weights.dense_width) / (partial ? 2 : 1);
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  auto *w1 = trunk.at(prefix + "w1.weight"), *w2 = trunk.at(prefix + "w2.weight");
  const auto step = rows > 8 && s.ntok ? tile : 8u;
  for (uint32_t r = 0; r < rows; r += step) {
    const auto n = std::min(step, rows - r);
    const auto *count = counts + r / 8;
    const auto *ntok = step == tile ? s.ntok + r / tile : nullptr;
    const size_t offset = size_t(r) * E;
    // Mode 3 fuses softcapped ReLU squared and the BF16 store into W1.
    project_bf16(list, lib, card, w1, width, E, n, count, ntok, input + offset, nullptr, width, s.hidden, 3u);
    project_bf16(list, lib, card, w2, E, width, n, count, ntok, s.hidden, partial ? partial + offset : nullptr,
                 E, output ? output + offset : nullptr, 0u, peer_partial ? peer_partial + offset : nullptr);
  }
}

}  // namespace engine::nemochonk

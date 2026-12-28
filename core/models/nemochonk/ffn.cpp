#include "models/nemochonk/ffn.h"
#include "models/nemochonk/gemm.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace engine::nemochonk {

bool FFN::default_bf16_hidden() {
  const char *mode = std::getenv("NANO_FFN_FP32");
  return !mode || std::string_view(mode) != "1";
}

void FFN::record(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                 const uint16_t *input, Scratch s, uint16_t *output) const {
  tiles(list, index, is_shared, rows, counts, input, s, output, nullptr);
}

void FFN::record_partial(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                         const uint16_t *input, Scratch s, float *partial) const {
  if (!partial) throw std::invalid_argument("missing Nano FFN partial");
  tiles(list, index, is_shared, rows, counts, input, s, nullptr, partial);
}

void FFN::record_partial_y2(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                            const uint16_t *input, Scratch s, float *partial, float *peer_partial) const {
  if (!index || !rows || !partial || !peer_partial || !bf16_hidden)
    throw std::invalid_argument("invalid Nano FFN FP32 Y2 partial run");
  if (rows > 8 && (s.tile <= 8 || !s.ntok)) throw std::invalid_argument("invalid Nano FFN FP32 Y2 prompt tile");
  tiles(list, index, is_shared, rows, counts, input, s, nullptr, partial, peer_partial);
}

void FFN::tiles(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                const uint16_t *input, Scratch s, uint16_t *output, float *partial, float *peer) const {
  if (!index || !rows) throw std::invalid_argument("invalid Nano FFN run");
  if (bf16_hidden && !s.hidden_bf16) throw std::invalid_argument("missing BF16 hidden tile");
  // The shared expert is named after the preceding mixer in the checkpoint.
  const auto prefix = layer_prefix(index - is_shared) + (is_shared ? "shared_experts." : "ffn.ffn.");
  const auto width = (is_shared ? shared : weights.dense_width) / (partial ? 2 : 1);
  const auto w1 = prefix + "w1.weight", w2 = prefix + "w2.weight";
  const uint32_t tile = rows > 8 && bf16_hidden && s.tile > 8 && s.ntok ? s.tile : 8;
  for (uint32_t r = 0; r < rows; r += tile) {
    const auto n = std::min(tile, rows - r);
    const auto *count = counts + r / 8;
    const auto *ntok = tile > 8 ? s.ntok + r / tile : nullptr;
    auto *result = output ? output + size_t(r) * E : nullptr;
    auto *sum = partial ? partial + size_t(r) * E : nullptr;
    if (bf16_hidden) {
      project_weight(list, lib, weights, card, w1, width, E, n, count, ntok, input + size_t(r) * E,
                     nullptr, width, s.hidden_bf16, 3u);
      project_weight(list, lib, weights, card, w2, E, width, n, count, ntok, s.hidden_bf16,
                     sum, E, result, 0u, peer ? peer + size_t(r) * E : nullptr);
    } else {
      // Rounding the squared activation before W2 amplifies errors in outlier channels.
      project_weight(list, lib, weights, card, w1, width, E, n, count, nullptr, input + size_t(r) * E,
                     s.hidden, width, nullptr, 3u);
      project_f32(list, lib, weights, card, w2, E, width, n, s.hidden, sum ? sum : s.down);
      if (result)
        list.launch(lib.get(card, "common_r8", "to_bf16_rows"), {s.down, E, E, count, result}, E / 64, n, 1, 64);
    }
  }
}

}  // namespace engine::nemochonk

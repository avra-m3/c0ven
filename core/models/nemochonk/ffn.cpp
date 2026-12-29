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
  const auto prefix = layer_prefix(index - is_shared) + (is_shared ? "shared_experts." : "ffn.ffn.");
  const auto width = (is_shared ? shared : weights.dense_width) / 2;
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  auto *w1 = trunk.at(prefix + "w1.weight"), *w2 = trunk.at(prefix + "w2.weight");
  if (rows <= 8) {
    project_bf16(list, lib, card, w1, width, E, rows, counts, nullptr, input,
                 nullptr, width, s.hidden_bf16, s.hidden, 3u);
    project_bf16(list, lib, card, w2, E, width, rows, counts, nullptr, s.hidden_bf16,
                 partial, E, nullptr, s.down, 0u, peer_partial);
    return;
  }
  if (s.tile <= 8 || !s.ntok) throw std::invalid_argument("invalid Nano FFN FP32 Y2 prompt tile");
  for (uint32_t r = 0; r < rows; r += s.tile) {
    const auto n = std::min(s.tile, rows - r);
    const auto *tile_ntok = s.ntok + r / s.tile;
    project_bf16(list, lib, card, w1, width, E, n, counts + r / 8, tile_ntok, input + size_t(r) * E,
                 nullptr, width, s.hidden_bf16, s.hidden, 3u);
    project_bf16(list, lib, card, w2, E, width, n, counts + r / 8, tile_ntok, s.hidden_bf16,
                 partial + size_t(r) * E, E, nullptr, s.down, 0u, peer_partial + size_t(r) * E);
  }
}

void FFN::tiles(ze::List &list, uint32_t index, bool is_shared, uint32_t rows, const uint32_t *counts,
                const uint16_t *input, Scratch s, uint16_t *output, float *partial) const {
  if (!index || !rows) throw std::invalid_argument("invalid Nano FFN run");
  if (bf16_hidden && !s.hidden_bf16) throw std::invalid_argument("missing BF16 hidden tile");
  // The shared expert is named after the preceding mixer in the checkpoint.
  const auto prefix = layer_prefix(index - is_shared) + (is_shared ? "shared_experts." : "ffn.ffn.");
  const auto width = (is_shared ? shared : weights.dense_width) / (partial ? 2 : 1);
  const auto &trunk = card ? weights.trunk1 : weights.trunk;
  auto *w1 = trunk.at(prefix + "w1.weight"), *w2 = trunk.at(prefix + "w2.weight");
  auto activate = lib.get(card, "ffn_bf16", "ffn_activate");
  if (rows > 8 && bf16_hidden && s.tile > 8 && s.ntok) {
    for (uint32_t r = 0; r < rows; r += s.tile) {
      const auto n = std::min(s.tile, rows - r);
      const auto *tile_ntok = s.ntok + r / s.tile;
      // Fuse softcapped_relu2 (mode=3) + BF16 store (yhalf=2) into W1 GEMM.
      project_bf16(list, lib, card, w1, width, E, n, counts + r / 8, tile_ntok, input + size_t(r) * E,
                   nullptr, width, s.hidden_bf16, s.hidden, 3u);
      project_bf16(list, lib, card, w2, E, width, n, counts + r / 8, tile_ntok, s.hidden_bf16,
                   partial ? partial + size_t(r) * E : nullptr, E,
                   output ? output + size_t(r) * E : nullptr, s.down);
    }
    return;
  }
  if (bf16_hidden) {
    for (uint32_t r = 0; r < rows; r += 8) {
      auto *count = counts + r / 8;
      const auto n = std::min(8u, rows - r);
      project_bf16(list, lib, card, w1, width, E, n, count, nullptr, input + size_t(r) * E,
                   nullptr, width, s.hidden_bf16, s.hidden, 3u);
      project_bf16(list, lib, card, w2, E, width, n, count, nullptr, s.hidden_bf16,
                   partial ? partial + size_t(r) * E : nullptr, E,
                   output ? output + size_t(r) * E : nullptr, s.down);
    }
    return;
  }
  const auto mv_l = kernel_layout::select_mv_xmx(lib.arch(card), width, E, 4u);
  auto mv = lib.get(card, "common_r8", mv_l.entry);
  const void *none = nullptr;
  for (uint32_t r = 0; r < rows; r += 8) {
    auto *count = counts + r / 8;
    const auto n = std::min(8u, rows - r);
    list.launch(mv, {w1, width, E, E, input + r * E, count, s.hidden, width, 0u, 1.f, width, mv_l.ksplit, none},
                mv_l.groups_n(width), 1, 1, mv_l.local_x);
    list.launch(activate, {s.hidden, s.hidden, 0u}, n * width / 128, 1, 1, 128);
    if (partial) s.down = partial + r * E;
    record_w2(list, w2, width, n, count, s, output ? output + r * E : nullptr);
  }
}

void FFN::record_w2(ze::List &list, const uint8_t *w2, uint32_t width, uint32_t n, const uint32_t *count,
                    Scratch s, uint16_t *output) const {
  if (bf16_hidden) {
    const auto mv = kernel_layout::select_mv_xmx(lib.arch(card), E, width, 4u);
    list.launch(lib.get(card, "common_r8", mv.entry),
                {w2, E, width, width, s.hidden_bf16, count, s.down, E, 0u, 1.f, E, mv.ksplit, output},
                mv.groups_n(E), 1, 1, mv.local_x);
    return;
  }
  // Rounding the squared activation to BF16 before W2 amplifies errors in outlier channels.
  const auto bf = kernel_layout::select_matvec_bf16(lib.arch(card), 16u);
  list.launch(lib.get(card, "common_r8", "matvec_bf16"),
              {w2, E, width, s.hidden, width, n, s.down, E, 0u, 1.f, bf.lpr}, bf.groups_n(E), 1, 1, bf.local_x);
  if (output)
    list.launch(lib.get(card, "common_r8", "to_bf16_rows"), {s.down, E, E, count, output}, E / 64, n, 1, 64);
}

}  // namespace engine::nemochonk

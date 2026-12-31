// Short-lived resident source for the same binding code used on open. Never consulted by a step.
#pragma once

#include "models/shared/qwen-family/card.h"
#include "models/shared/drain.h"

namespace engine::qwen_family {

struct Runtime::Transition {
  Runtime &source;
  Runtime &target;
  Migration &move;
  shared::Transfer &transfer = move.drain.transfer;
  std::vector<std::vector<size_t>> extra{};
  std::vector<size_t> spare{};
  std::vector<uint32_t> counts{};
  shared::Recycle reuse{};
  void arena(std::span<const uint32_t> cached);
  uint8_t *piece(uint64_t bytes);
  void track();
  void scratch();
  void bank(Runtime &from, Runtime &to, uint32_t l, bool reverse);

  double copy_rate(uint32_t dev) const;
  void embedding();
  void layer(Card &card, uint32_t l);
  void output(Card &card);
  void experts();
  void mtp(Card &card);
  void state();
  void pages();
  void fixed(uint32_t slot, const uint8_t *src = nullptr, uint8_t *dst = nullptr);

  template <typename T>
  void replicate(Card &card, T *&out, Card &from, const T *in) {
    if (!in) return;
    const size_t bytes = source.rt_->allocation_size(in);
    out = target.upload<T>(card, nullptr, bytes);
    transfer.copy({card.up.get(), out}, {from.up.get(), in}, bytes);
  }

  template <typename Get>
  Mat matrix(Card &card, uint32_t group, Get get, uint32_t start, uint32_t extent, bool cols = false,
             uint32_t repeat = 1) {
    std::vector<shared::MatrixShard> parts;
    Mat m = get(source.group_card(group, 0));
    for (uint32_t r = 0; r < source.group_width(group); ++r) {
      auto &from = source.group_card(group, r);
      const Mat &p = get(from);
      parts.push_back({{from.up.get(), p.p}, p.rows, p.K, p.layout});
    }
    (cols ? m.K : m.rows) = extent * repeat;
    m.bpr = m.K / quant_block_values(m.type);
    m.p = target.upload<uint8_t>(card, nullptr, packed_weight_bytes(m.layout, m.type, m.rows, m.K));
    transfer.matrix(m.type, {{card.up.get(), m.p}, m.rows, m.K, m.layout}, parts, start, cols, repeat);
    return m;
  }
};

}  // namespace engine::qwen_family

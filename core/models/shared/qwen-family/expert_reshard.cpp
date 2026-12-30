#include "models/shared/qwen-family/expert_reshard.h"

#include <cstring>

#include "quant.h"

namespace engine::qwen_family {
namespace {

using shared::MatrixShard;
using shared::Region;
using shared::Stripe;

MatrixShard matrix(const HostLayer &h, uint32_t r, Region base, uint32_t w) {
  const auto &s = h.slices.at(r);
  const uint32_t E = h.bank.inputs;
  const uint64_t offset = w == 2 ? s.layout.down_off : w == 1 ? s.layout.up_off : 0;
  return {base.at(offset), w == 2 ? E : s.rows, w == 2 ? s.rows : E, WeightLayout::quant_runs};
}

// Canonicalize only the down matrix, not the whole bank. Gate/up rows already concatenate.
void gather_down(shared::Transfer &copy, const HostLayer &h, const uint8_t *src, uint8_t *out) {
  std::vector<Stripe> parts;
  for (uint32_t r = 0; r < h.down_parts; ++r) {
    const auto &s = h.slices[r];
    parts.push_back({{nullptr, src + s.down0}, s.down / h.bank.outputs});
  }
  copy.stripes({nullptr, out}, parts, 0, h.down_bytes / h.bank.outputs, h.bank.outputs);
}

}  // namespace

void reshard_expert(shared::Transfer &copy, const ExpertSource &src, const HostLayer &dst,
                    std::span<const Region> cache, uint8_t *arena) {
  const auto &a = src.layer;
  if (a.gate_bytes != dst.gate_bytes || a.down_bytes != dst.down_bytes ||
      (src.cache.empty() ? !src.host.gate : src.cache.size() != a.down_parts) ||
      (cache.empty() ? !arena : cache.size() != dst.down_parts || arena))
    throw std::invalid_argument("missing expert tensor during migration");
  const auto &spec = a.product.spec();
  const uint32_t E = a.bank.inputs, gt = spec.gate_type, dt = spec.down_type;
  const size_t gu = a.gate_bytes, dn = a.down_bytes;

  const bool same = a.down_parts == dst.down_parts && a.slices[0].rows == dst.slices[0].rows;
  if (!src.cache.empty() && !cache.empty()) {
    if (same) {
      for (uint32_t r = 0; r < a.down_parts; ++r)
        copy.copy(cache[r], src.cache[r], a.slices[r].layout.slot_bytes);
      return;
    }
    auto sizes = [](const HostLayer &layer) -> shared::Transfer::Sizes {
      return {layer.slices[0].layout.slot_bytes, layer.slices[1].layout.slot_bytes};
    };
    copy.repack(src.cache, sizes(a), cache, sizes(dst), [&](auto in, auto out) {
      for (uint32_t w : {0, 1, 2}) {
        std::vector<MatrixShard> parts;
        for (uint32_t r = 0; r < a.down_parts; ++r) parts.push_back(matrix(a, r, in[r], w));
        for (uint32_t r = 0; r < dst.down_parts; ++r)
          copy.matrix(w == 2 ? dt : gt, matrix(dst, r, out[r], w), parts, dst.slices[r].first, w == 2);
      }
    });
    return;
  }

  if (same && arena && src.cache.empty() && !src.host.row_major_down) {
    std::memcpy(arena, src.host.gate, gu);
    std::memcpy(arena + gu, src.host.up, gu);
    std::memcpy(arena + 2 * gu, src.host.down, dn);
    return;
  }
  std::vector<uint8_t> down(dn), slot;
  if (!src.cache.empty()) {
    for (uint32_t r = 0; r < a.down_parts; ++r) {
      const auto &s = a.slices[r];
      slot.resize(s.layout.slot_bytes);
      copy.copy({nullptr, slot.data()}, src.cache[r], slot.size());
      auto *row = arena + s.first * a.gate_row_bytes;
      const size_t blocks = size_t(s.rows) * E / quant_block_values(gt);
      from_runs(gt, slot.data(), blocks, row);
      from_runs(gt, slot.data() + s.layout.up_off, blocks, row + gu);
      from_runs(dt, slot.data() + s.layout.down_off, size_t(s.rows) * E / quant_block_values(dt),
                down.data() + s.down0);
    }
    if (dst.down_parts == 1) {
      gather_down(copy, a, down.data(), arena + 2 * gu);
    } else {
      std::vector<uint8_t> rows(dn);
      gather_down(copy, a, down.data(), rows.data());
      dst.store_down(arena + 2 * gu, rows.data());
    }
    return;
  }
  const uint8_t *rows = src.host.down;
  if (!src.host.row_major_down && a.down_parts != 1) {
    gather_down(copy, a, src.host.down, down.data());
    rows = down.data();
  }
  if (arena) {
    std::memcpy(arena, src.host.gate, gu);
    std::memcpy(arena + gu, src.host.up, gu);
    dst.store_down(arena + 2 * gu, rows);
    return;
  }
  const auto block = quant_block_values(dt);
  for (uint32_t r = 0; r < dst.down_parts; ++r) {
    const auto &s = dst.slices[r];
    slot.resize(s.layout.slot_bytes);
    const size_t n = E / quant_block_values(gt);
    to_runs(gt, {{src.host.gate, a.gate_row_bytes, s.first, s.rows, 0, n}}, slot.data());
    to_runs(gt, {{src.host.up, a.gate_row_bytes, s.first, s.rows, 0, n}}, slot.data() + s.layout.up_off);
    to_runs(dt, {{rows, dn / E, 0, E, s.first / block, s.rows / block}}, slot.data() + s.layout.down_off);
    copy.copy(cache[r], {nullptr, slot.data()}, slot.size());
  }
}

}  // namespace engine::qwen_family

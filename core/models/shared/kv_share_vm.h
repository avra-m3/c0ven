// Cross-family KV-pool / expert-cache VM block controller (ADR-0045, ADR-0107).
// Coordinates shared::VmRegion / VmRemapper with shared::expert_movement planners so any
// single-group model using Level Zero virtual memory can lend unused KV blocks to its expert
// cache and reclaim them on demand.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "models/shared/expert_movement.h"
#include "models/shared/kv_vm.h"

namespace engine::shared {

struct KvRegionSpec {
  uint64_t unit = 0;  // bytes per page (or per local page when div == cards)
  uint32_t div = 1;
  uint32_t cap = 0;   // maximum pages backed by this region
};

template <class BlockHandle>
class KvShareVm {
 public:
  struct CardRegions {
    std::vector<VmRegion<BlockHandle>> kv;
    std::vector<VmRegion<BlockHandle>> cache;
    std::vector<BlockHandle> spare;
  };

  uint64_t blk = 0;
  BankRows banks{0, 0};  // borrows the model's target offsets
  std::vector<KvRegionSpec> kv_specs;
  std::vector<uint64_t> slot_bytes;  // per layer
  uint64_t second_slot = 0;  // nonzero for an unequal uniform second rank
  std::vector<CardRegions> cards;
  VmRemapper<BlockHandle> remapper;

  uint32_t kv_pages_of(size_t x, size_t blocks) const {
    const auto &s = kv_specs.at(x);
    return vm_region_pages(cards.at(0).kv.at(x).fixed, blk, s.unit, s.div, s.cap, blocks);
  }

  size_t kv_blocks_for(size_t x, uint32_t pages) const {
    const auto &s = kv_specs.at(x);
    return vm_region_blocks(cards.at(0).kv.at(x).fixed, blk, s.unit, s.div, std::min(pages, s.cap));
  }

  uint64_t slot_for(size_t c, uint32_t l) const {
    return (second_slot && c == 1) ? second_slot : slot_bytes.at(l);
  }

  CacheBudget cache_budget() const {
    CacheBudget budget(blk, cards.size(), banks.size());
    for (size_t c = 0; c < cards.size(); ++c) {
      budget.spare[c] = cards[c].spare.size();
      for (uint32_t l = 0; l < banks.size(); ++l) {
        const auto &r = cards[c].cache.at(l);
        budget.layers[l].push_back({c, r.fixed, slot_for(c, l), r.blocks.size()});
      }
    }
    return budget;
  }

  uint32_t cache_slots_now(uint32_t l) const {
    if (!slot_bytes.at(l)) throw std::invalid_argument("empty cache slot");
    const auto cap = banks.range(l).count;
    uint32_t n = UINT32_MAX;
    for (size_t c = 0; c < cards.size(); ++c) {
      const auto &cache = cards[c].cache.at(l);
      n = std::min(n, vm_cache_slots(cache.fixed, blk, slot_for(c, l), cap, cache.blocks.size()));
    }
    return n == UINT32_MAX ? 0 : n;
  }

  uint32_t own_pages() const {
    if (kv_specs.empty()) return 0;
    uint32_t own = UINT32_MAX;
    for (size_t x = 0; x < kv_specs.size(); ++x)
      own = std::min(own, kv_pages_of(x, cards[0].kv[x].blocks.size()));
    return own == UINT32_MAX ? 0 : own;
  }

  size_t spare_blocks() const {
    if (cards.empty()) return 0;
    size_t s = cards[0].spare.size();
    for (size_t c = 1; c < cards.size(); ++c) s = std::min(s, cards[c].spare.size());
    return s;
  }

  size_t total_blocks(size_t c) const {
    size_t total = cards.at(c).spare.size();
    for (const auto &r : cards[c].kv) total += r.blocks.size();
    for (const auto &r : cards[c].cache) total += r.blocks.size();
    return total;
  }

  size_t blocks_needed_for_kv(uint32_t target_pages) const {
    size_t need = 0;
    for (size_t x = 0; x < kv_specs.size(); ++x) {
      const size_t want = kv_blocks_for(x, target_pages);
      const size_t have = cards[0].kv[x].blocks.size();
      if (want > have) need += want - have;
    }
    return need;
  }

  bool grow_kv(uint32_t target_pages) {
    if (blocks_needed_for_kv(target_pages) > spare_blocks())
      throw std::logic_error("insufficient spare blocks for KV on every rank");
    bool moved = false;
    for (auto &card : cards) {
      for (size_t x = 0; x < kv_specs.size(); ++x) {
        const size_t want = kv_blocks_for(x, target_pages);
        if (card.kv[x].blocks.size() < want)
          moved |= vm_resize_region(card.kv[x], card.spare, blk, want, remapper, "KvShareVm::grow_kv");
      }
    }
    return moved;
  }

  bool shrink_kv(uint32_t target_pages) {
    bool moved = false;
    for (auto &card : cards) {
      for (size_t x = 0; x < kv_specs.size(); ++x) {
        const size_t want = kv_blocks_for(x, target_pages);
        if (card.kv[x].blocks.size() > want)
          moved |= vm_resize_region(card.kv[x], card.spare, blk, want, remapper, "KvShareVm::shrink_kv");
      }
    }
    return moved;
  }

  std::vector<LayerEvict> plan_evict_for_kv(uint32_t target_pages, std::span<const float> use,
                                            std::span<const std::span<const int32_t>> slot_of) const {
    const size_t need = blocks_needed_for_kv(target_pages);
    const size_t spare = spare_blocks();
    if (need <= spare) return {};
    const uint32_t layers = banks.size();
    if (slot_of.size() != layers || slot_bytes.size() != layers || cards.at(0).cache.size() != layers)
      throw std::invalid_argument("incomplete cache eviction table");
    std::vector<LayerSlots> state(layers);
    for (uint32_t l = 0; l < layers; ++l) state[l] = {0, 0, slot_of[l]};
    return cache_budget().evictions(banks, {&need, 1}, use, state);
  }

  void commit_evict_unmap(const std::vector<LayerEvict> &evicts, uint32_t target_pages) {
    for (const auto &ev : evicts) {
      for (size_t c = 0; c < cards.size(); ++c) {
        auto &r = cards[c].cache[ev.layer];
        const auto target = vm_cache_blocks_for(r.fixed, blk, slot_for(c, ev.layer), ev.keep_slots);
        vm_resize_region(r, cards[c].spare, blk, target, remapper, "KvShareVm::evict");
      }
    }
    grow_kv(target_pages);
  }

  std::vector<RefillChoice> plan_refills(std::span<const float> use,
                                         std::span<const std::span<const int32_t>> slot_of,
                                         std::span<const std::span<const uint32_t>> uncached,
                                         uint32_t max_refills) const {
    const uint32_t layers = banks.size();
    if (slot_of.size() != layers || uncached.size() != layers || slot_bytes.size() != layers ||
        cards.at(0).cache.size() != layers)
      throw std::invalid_argument("incomplete cache refill table");
    std::vector<LayerSlots> state(layers);
    for (uint32_t l = 0; l < layers; ++l) state[l] = {0, 0, slot_of[l], uncached[l]};
    return cache_budget().refills(banks, use, state, max_refills);
  }

  bool map_cache_for_slot(uint32_t l, int32_t slot) {
    if (slot < 0) return false;
    if (uint32_t(slot) >= banks.range(l).count || !blk || !slot_bytes.at(l))
      throw std::invalid_argument("invalid cache slot");
    const auto fixed0 = cards.at(0).cache.at(l).fixed;
    std::vector<size_t> targets(cards.size(), 0);
    for (size_t c = 0; c < cards.size(); ++c) {
      const auto &cache = cards[c].cache.at(l);
      if (!second_slot && cache.fixed != fixed0)
        throw std::logic_error("cache slot does not fit on every rank");
      targets[c] = vm_cache_blocks_for(cache.fixed, blk, slot_for(c, l), uint32_t(slot) + 1);
      if (targets[c] > cache.blocks.size() + cards[c].spare.size())
        throw std::logic_error("cache slot does not fit on every rank");
    }
    bool moved = false;
    for (size_t c = 0; c < cards.size(); ++c) {
      if (cards[c].cache[l].blocks.size() < targets[c])
        moved |= vm_resize_region(cards[c].cache[l], cards[c].spare, blk, targets[c], remapper, "KvShareVm::map_cache");
    }
    return moved;
  }
};

}  // namespace engine::shared

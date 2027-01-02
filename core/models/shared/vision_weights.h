// Stage-indexed encoder weights. The runtime and HostPool own the allocations across sleeps.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "models/shared/checkpoints.h"
#include "util/host_pool.h"

namespace engine::shared {

// Called after the arena and KV. The planner's spare pages may no longer be free at open.
inline uint64_t vision_budget(HostPool &pool, const Options &opt, uint64_t slot_bytes, uint64_t budget) {
  if (!opt.hugetlb_vision || !budget) return 0;
  if (opt.checkpoint_huge_bytes && opt.checkpoints && slot_bytes &&
      !CheckpointSlab::reserve(pool, opt.checkpoint_huge_bytes, opt.checkpoints, slot_bytes))
    return 0;
  return budget;
}

// Host-only encoders read the slab directly. A device pass must stage it through driver memory.
inline uint8_t *vision_slab(HostPool &pool, uint64_t budget, uint64_t size) {
  if (!budget) return nullptr;
  if (auto *slab = pool.alloc_slab(HostPoolTag::vision, size, budget)) return slab->carve(size);
  return nullptr;
}

class VisionWeights {
 public:
  // Each stage includes its padding. A zero budget keeps the whole buffer in driver memory.
  template <class Runtime>
  void allocate(Runtime &rt, HostPool &pool, uint64_t budget, const std::vector<uint64_t> &sizes) {
    if (data_ || sizes.empty()) throw std::logic_error("vision: expected one nonempty set of stages");
    uint64_t total = 0, largest = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(sizes.size() + 1);
    for (uint64_t bytes : sizes) {
      if (!bytes || bytes > std::numeric_limits<uint64_t>::max() / 2 - total)
        throw std::invalid_argument("vision: invalid packed stage size");
      offsets.push_back(total);
      total += bytes;
      largest = std::max(largest, bytes);
    }
    offsets.push_back(total);
    auto *data = vision_slab(pool, budget, total);
    uint8_t *slots = nullptr;
    if (data) {
      try {
        slots = static_cast<uint8_t *>(rt.alloc_host(2 * largest));
      } catch (...) {
        pool.release_slab(HostPoolTag::vision);
        throw;
      }
    } else {
      data = static_cast<uint8_t *>(rt.alloc_host(total));
    }
    offsets_ = std::move(offsets);
    total_ = total;
    largest_ = largest;
    data_ = data;
    slots_ = slots;
  }

  uint64_t largest() const { return largest_; }
  uint64_t size() const { return total_; }
  uint64_t bytes(uint32_t stage) const { return offsets_.at(stage + 1) - offsets_.at(stage); }
  uint8_t *at(uint32_t stage) const { return data_ + offsets_.at(stage); }

  // Card 0 stages first. Before reusing a host slot, wait for every reader of its previous contents.
  // Each card separately fences its device slot against its own kernels.
  template <class Wait, class Copy>
  const uint8_t *source(uint32_t stage, uint32_t card, uint32_t readers, Wait &&wait, Copy &&copy) const {
    if (!slots_) return at(stage);
    auto *slot = slots_ + (stage % 2) * largest_;
    if (!card) {
      if (stage >= 2)
        for (uint32_t peer = 0; peer < readers; ++peer) wait(stage - 2, peer);
      copy(slot, at(stage), bytes(stage));
    }
    return slot;
  }

 private:
  std::vector<uint64_t> offsets_;
  uint64_t largest_ = 0, total_ = 0;
  uint8_t *data_ = nullptr, *slots_ = nullptr;
};

}  // namespace engine::shared

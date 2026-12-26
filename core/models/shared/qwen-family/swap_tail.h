// Whole experts in the unused end of one layer's staging pieces. Index 0 is the last piece, so growing the
// live prefix never renumbers a copy. Even indices follow the coldest slots, odd ones keep recent promotions.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace engine::qwen_family {

// The same order selects this round's outgoing experts and the next round's candidates.
inline std::vector<uint32_t> swap_order(std::span<const int32_t> slots, const float *use, std::vector<uint32_t> &in) {
  std::vector<uint32_t> out;
  for (uint32_t e = 0; e < slots.size(); e++) (slots[e] < 0 ? in : out).push_back(e);
  if (in.empty()) return {};
  std::sort(in.begin(), in.end(), [&](uint32_t a, uint32_t b) { return use[a] != use[b] ? use[a] > use[b] : a < b; });
  std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) { return use[a] != use[b] ? use[a] < use[b] : a < b; });
  return out;
}

class SwapTail {
 public:
  static constexpr uint32_t kCopies = 16;
  static constexpr uint32_t kEmpty = UINT32_MAX;

  SwapTail() {
    for (auto &id : owner_) id = kEmpty;
  }

  // Free pieces only, in staging order. Before the first routing count, ties go to the lowest cached IDs.
  using Free = std::span<uint8_t *>;
  uint8_t *seed(Free free, uint32_t slot, uint32_t e) {
    if (slot >= (capacity(free) + 1) / 2) return nullptr;
    owner_[2 * slot] = e;
    return piece(free, 2 * slot);
  }

  // Take the whole piece, leaving an equal-sized spare. The move thread can read it even if the KV grows.
  bool take(Free free, uint32_t e, uint8_t *&spare) {
    const uint32_t i = find(free, e);
    if (i == kEmpty) return false;
    owner_[i] = kEmpty;
    std::swap(spare, piece(free, i));
    return true;
  }

  // All takes precede any saves. At most one writer per position in a round, even if the layer swaps more.
  uint8_t *save(Free free, uint32_t e, uint32_t ordinal) {
    const uint32_t count = capacity(free) / 2;
    if (ordinal >= count) return nullptr;
    const uint32_t i = 2 * (next_ % count) + 1;
    next_ = (next_ + 1) % count;
    owner_[i] = e;
    return piece(free, i);
  }

  struct Read {
    uint32_t expert;
    uint8_t *to;
    std::atomic<uint32_t> *owner;

    template <class Fill>
    void run(Fill fill) const {
      fill(expert, to);
      *owner = expert;
    }
  };

  // The cached experts left after the chosen swaps, in eviction order. Replace only a copy outside the
  // cold set. The reader publishes the ID after the last byte; a round can miss without waiting for it.
  Read candidate(Free free, std::span<const uint32_t> cold) {
    const uint32_t n = capacity(free);
    cold = cold.first(std::min<size_t>(cold.size(), (n + 1) / 2));
    for (uint32_t e : cold) {
      if (find(free, e) != kEmpty) continue;
      for (uint32_t i = 0; i < n; i += 2) {
        if (std::find(cold.begin(), cold.end(), owner_[i].load()) != cold.end()) continue;
        owner_[i] = kEmpty;
        return {e, piece(free, i), &owner_[i]};
      }
    }
    return {kEmpty, nullptr, nullptr};
  }

  // With the reader stopped, move hits to the new staging positions before filling misses. A miss's
  // destination may still hold a later victim. Only the free suffix changes order.
  std::vector<uint32_t> evict(Free free, std::span<const uint32_t> victims) {
    std::vector<uint32_t> misses;
    for (uint32_t k = 0; k < victims.size(); k++) {
      const uint32_t i = find(free, victims[k]);
      if (i == kEmpty) {
        misses.push_back(k);
        continue;
      }
      const size_t dst = free.size() - 1 - k;
      std::swap(free[k], piece(free, i));
      owner_[i] = dst < kCopies ? owner_[dst].load() : kEmpty;
      if (dst < kCopies) owner_[dst] = kEmpty;
    }
    for (uint32_t k : misses) {
      const size_t dst = free.size() - 1 - k;
      if (dst < kCopies) owner_[dst] = kEmpty;
    }
    return misses;
  }

 private:
  static uint32_t capacity(Free free) { return (uint32_t)std::min<size_t>(kCopies, free.size()); }
  static uint8_t *&piece(Free free, uint32_t i) { return free[free.size() - 1 - i]; }
  uint32_t find(Free free, uint32_t e) const {
    for (uint32_t i = 0; i < capacity(free); i++)
      if (owner_[i] == e) return i;
    return kEmpty;
  }

  std::atomic<uint32_t> owner_[kCopies];
  uint32_t next_ = 0;
};

// The margins in a layer never increase, so the swaps take a prefix of its cold order. Refills have no cold order.
template <class Layers, class Plans>
auto prepare_swap_tails(const Layers &layers, Plans &plans, std::span<const std::vector<uint32_t>> cold = {},
                        bool busy = false) {
  // After all takes, reserve promotions before candidate() counts a copy they will overwrite.
  std::vector<uint32_t> promoted(layers.size());
  for (auto &w : plans) {
    auto &hl = *layers[w.l];
    w.save = hl.tail.save(hl.free_pieces(), w.in, promoted[w.l]++);
  }
  std::vector<std::pair<uint32_t, SwapTail::Read>> reads;
  if (busy) return reads;
  for (uint32_t l = 0; l < cold.size(); l++) {
    auto &hl = *layers[l];
    auto r = hl.tail.candidate(hl.free_pieces(), std::span(cold[l]).subspan(promoted[l]));
    if (r.to) reads.emplace_back(l, r);
  }
  return reads;
}

}  // namespace engine::qwen_family

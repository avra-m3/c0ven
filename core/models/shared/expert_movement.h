// Shared expert movement policies: routing counts, adaptive swap selection, KV-lending eviction and refill
// planning, and cache-slot compaction (ADR-0029, ADR-0045, ADR-0107).
// Models can configure SwapPolicy, call these planners from their own backing/VM layer, or eject completely
// (for example, fixed placement per ADR-0105).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <stdexcept>
#include <span>
#include <utility>
#include <vector>

#include "models/shared/expert_residency.h"

namespace engine::shared {

// Only the engine thread starts or joins jobs. The swap job prepares the next map; the move job
// fills arena addresses the last map left behind. Neither may change a live map.
class ExpertMovement {
 public:
  ~ExpertMovement() { drain(); }
  void start_swap(auto job) { start(swap_, std::move(job)); }
  void start_move(auto job) { start(move_, std::move(job)); }
  void join_swap() { if (swap_.valid()) swap_.get(); }
  void join_move() { if (move_.valid()) move_.get(); }
  bool ready() const;
  bool has_swap() const { return swap_.valid(); }
  void drain() noexcept;  // before releasing any worker input, including on a failed open

 private:
  std::future<void> swap_, move_;
  static void start(std::future<void> &lane, auto job) {
    if (lane.valid()) throw std::logic_error("expert movement job not joined");
    lane = std::async(std::launch::async, std::move(job));
  }
};

struct SwapPolicy {
  float min_use = 2.0f;
  float ratio = 1.5f;
  float margin = 1.0f;
  float decay = 0.8f;
};

struct SwapChoice {
  uint32_t layer;
  uint32_t in;
  uint32_t out;
  ExpertTier from = ExpertTier::host, to = ExpertTier::gpu;
};

struct EvictChoice {
  uint32_t layer;
  uint32_t take_blocks;
  std::vector<uint32_t> victims;
};

struct RefillChoice {
  uint32_t layer;
  uint32_t expert;
  int32_t slot;
};

struct SlotMove {
  uint32_t expert;
  uint32_t from;
  uint32_t to;
};

// Per-layer residency view shared across eviction, refill and swap planners.
// Invariants: `slot_of.size() == experts`; entries are -1 (uncached) or unique slot indices in [0, capacity);
// `group < ngroups`; `uncached` lists expert IDs with `slot_of[e] < 0` (used by plan_cache_refills).
struct LayerSlots {
  uint32_t group = 0;
  size_t blocks = 0;
  std::span<const int32_t> slot_of;
  std::span<const uint32_t> uncached = {};
};

// Accumulate decode routing weights for one layer into [layer * experts + id].
void note_routing_ids(std::span<float> use, uint32_t layer, uint32_t experts, const int32_t *ids, uint32_t n,
                      float weight);

// Decay every [layer][expert] routing count by policy.decay.
void decay_routing(std::span<float> use, SwapPolicy policy = {});

// Pick up to `max_swaps` (in, out) pairs across all layers where the hottest uncached expert beats the coldest
// cached expert under `policy`, ordered by descending score margin (stable tie-break by layer/id).
// With tiers, also match disk to vacant host candidates. An ID participates in at most one exchange per round.
std::vector<SwapChoice> choose_swaps(uint32_t layers, uint32_t experts, std::span<const float> use,
                                     std::span<const LayerSlots> state, uint32_t max_swaps, SwapPolicy policy = {},
                                     std::span<const uint8_t> eligible_in = {},
                                     std::span<const ExpertTier> tiers = {});

// Choose which layers give up `want_blocks[g]` dynamic VM blocks in each group `g` by evicting the coldest
// cached experts first (ties break to the layer keeping more cached experts).
// `slots_for(layer, blocks)` returns how many cache slots `layer` holds at `blocks`.
std::vector<EvictChoice> plan_cache_eviction(uint32_t experts, std::span<const size_t> want_blocks,
                                             std::span<const float> use, std::span<const LayerSlots> state,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for);

// Choose up to `max_refills` hottest uncached experts to move back into empty cache slots or newly mapped
// spare blocks (finding the minimum multi-block jump in `spare_blocks[g]` when one block yields no new slot).
std::vector<RefillChoice> plan_cache_refills(uint32_t experts, std::span<const size_t> spare_blocks,
                                             std::span<const float> use, std::span<const LayerSlots> state,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for,
                                             uint32_t max_refills);

// Compute device-to-device cache slot copies that compact surviving cached experts into [0, new_slots) before
// unmapping the tail blocks of a layer's cache. Returns each moved expert's ID alongside its source and dest slots.
std::vector<SlotMove> compact_evicted_slots(uint32_t old_slots, uint32_t new_slots, std::span<const int32_t> slot_of,
                                            std::span<const uint32_t> victims);


struct SwapTables {
  std::vector<int32_t> slot_of;
  std::vector<uint8_t> eligible_in;
  std::vector<ExpertTier> tiers;
  std::vector<std::span<const int32_t>> spans;
  std::vector<LayerSlots> state;
};

// Build dense slot_of spans, LayerSlots views, and eligible_in mask (host-tier experts only) from a model's residency
// callback `entry(layer, expert) -> std::pair<ExpertTier, int32_t>`.
template <class EntryFn>
SwapTables build_swap_tables(uint32_t layers, uint32_t experts, EntryFn &&entry) {
  SwapTables out;
  out.slot_of.assign(size_t(layers) * experts, -1);
  out.eligible_in.assign(size_t(layers) * experts, 0);
  out.tiers.resize(size_t(layers) * experts);
  out.spans.resize(layers);
  out.state.resize(layers);
  for (uint32_t l = 0; l < layers; ++l) {
    const size_t base = size_t(l) * experts;
    for (uint32_t e = 0; e < experts; ++e) {
      const auto [tier, slot] = entry(l, e);
      out.tiers[base + e] = tier;
      if (tier == ExpertTier::gpu)
        out.slot_of[base + e] = slot;
      else if (tier == ExpertTier::host)
        out.eligible_in[base + e] = 1;
    }
    out.spans[l] = std::span<const int32_t>(out.slot_of.data() + base, experts);
    out.state[l] = LayerSlots{0, 0, out.spans[l], {}};
  }
  return out;
}

}  // namespace engine::shared

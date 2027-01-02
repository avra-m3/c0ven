// Shared expert movement policies: routing counts, adaptive swap selection, KV-lending eviction and refill
// planning, and cache-slot compaction (ADR-0029, ADR-0045, ADR-0107).
// Models can configure SwapPolicy, call these planners from their own backing/VM layer, or eject completely
// (for example, fixed placement per ADR-0105).
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <stdexcept>
#include <span>
#include <utility>
#include <vector>

#include "api/model.h"
#include "models/shared/banks.h"
#include "models/shared/expert_residency.h"

namespace engine::shared {

enum class SwapKind { exchange, refill, eviction };

// Only the engine thread starts or joins jobs. The swap job prepares the next map; the move job
// fills arena addresses the last map left behind. Neither may change a live map.
class ExpertMovement {
 public:
  ExpertMovement() = default;
  ExpertMovement(const ExpertMovement &) = delete;
  ExpertMovement &operator=(const ExpertMovement &) = delete;
  ~ExpertMovement() { drain(); }
  void start_swap(SwapKind kind, auto job) {
    start(swap_, std::move(job));
    kind_ = kind;
  }
  void start_move(auto job) { start(move_, std::move(job)); }
  void join_swap(auto discard) {
    require_valid();
    try {
      if (swap_.valid()) std::exchange(swap_, {}).get();
    } catch (...) {
      discard();
      throw;
    }
  }
  void join_swap() { join_swap([] {}); }
  void join_move() {
    if (move_.valid()) critical([&] { std::exchange(move_, {}).get(); });
  }

  // A submission may fail after an earlier rank started reading its source. Keep that source
  // alive through every wait. The wait hook owns the driver's stuck-queue policy.
  static void transfer(size_t ranks, auto submit, auto wait) {
    std::exception_ptr error;
    try {
      submit();
    } catch (...) {
      error = std::current_exception();
    }
    for (size_t i = 0; i < ranks; ++i) {
      try {
        wait(i);
      } catch (...) {
        if (!error) error = std::current_exception();
      }
    }
    if (error) std::rethrow_exception(error);
  }

  // Only between steps. A failed write can leave a live slot half overwritten: keep the
  // previous map for teardown but never let a new step address it.
  void publish(size_t ranks, auto submit, auto wait, auto commit) {
    critical([&] {
      transfer(ranks, std::move(submit), std::move(wait));
      commit();
    });
  }
  void require_valid() const {
    if (failed_) throw std::runtime_error("expert transfer failed; reopen the model");
  }
  bool ready() const;
  // A failed preparation can leave an empty plan. Idle callers must still join it.
  bool succeeded() const;
  bool exchange() const { return has_swap() && kind_ == SwapKind::exchange; }
  bool has_swap() const { return swap_.valid(); }
  void drain() noexcept;  // before releasing any worker input, including on a failed open

 private:
  bool failed_ = false;
  SwapKind kind_ = SwapKind::exchange;
  std::shared_future<void> swap_, move_;
  // A published host view still points into staging until the move completes.
  // A failed launch or move must never look like an empty, successful lane.
  void critical(auto action) {
    require_valid();
    try {
      action();
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  void start(std::shared_future<void> &lane, auto &&job) {
    if (lane.valid()) throw std::logic_error("expert movement job not joined");
    critical([&] { lane = std::async(std::launch::async, std::move(job)); });
  }
};

// Decide for the whole model before any group publishes a map or decays its counts.
// Only inspect engine-owned state: a worker may still be building its choices.
class SwapGate {
 public:
  void include(const ExpertMovement &work, bool kv_short) {
    work.require_valid();
    required_ |= kv_short || (work.has_swap() && !work.exchange());
    busy_ |= work.exchange() && !work.ready();
  }
  bool defer(SwapMode mode) const { return mode == SwapMode::adaptive && busy_ && !required_; }

 private:
  bool required_ = false, busy_ = false;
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

// Per-bank residency view. The layer in a choice is its index in execution order, never a checkpoint ID.
// Invariants: `slot_of.size() == experts`; entries are -1 (uncached) or unique slot indices in [0, capacity);
// `group < ngroups`; `uncached` lists expert IDs with `slot_of[e] < 0` (used by CacheBudget::refills).
struct LayerSlots {
  uint32_t group = 0;
  size_t blocks = 0;
  std::span<const int32_t> slot_of;
  std::span<const uint32_t> uncached = {};
};

// Counts are indexed by bank then local ID. The uniform adapter also accepts a partial last table.
void note_routing_ids(std::span<float> use, BankRange bank, const int32_t *ids, uint32_t n, float weight);
void note_routing_ids(std::span<float> use, uint32_t layer, uint32_t experts, const int32_t *ids, uint32_t n,
                      float weight);

// Decay every [layer][expert] routing count by policy.decay.
void decay_routing(std::span<float> use, SwapPolicy policy = {});

// Pick up to `max_swaps` (in, out) pairs across all layers where the hottest uncached expert beats the coldest
// cached expert under `policy`, ordered by descending score margin (stable tie-break by layer/id).
// With tiers, also match disk to vacant host candidates. An ID participates in at most one exchange per round.
std::vector<SwapChoice> choose_swaps(BankRows banks, std::span<const float> use,
                                     std::span<const LayerSlots> state, uint32_t max_swaps, SwapPolicy policy = {},
                                     std::span<const uint8_t> eligible_in = {},
                                     std::span<const ExpertTier> tiers = {});

// Choose which layers give up `want_blocks[g]` dynamic VM blocks in each group `g` by evicting the coldest
// cached experts first (ties break to the layer keeping more cached experts).
// `slots_for(layer, blocks)` returns how many cache slots `layer` holds at `blocks`.
std::vector<EvictChoice> plan_cache_eviction(BankRows banks, std::span<const size_t> want_blocks,
                                             std::span<const float> use, std::span<const LayerSlots> state,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for);

struct LayerEvict {
  uint32_t layer, keep_slots;
  std::vector<uint32_t> victims;
  std::vector<SlotMove> moves;
};

// A planning copy of each rank's mapped and spare blocks. Fixed prefixes round independently.
struct CacheBudget {
  struct Rank {
    size_t card;
    uint64_t fixed, slot_bytes;
    size_t blocks;
  };
  uint64_t blk;
  std::vector<size_t> spare;
  std::vector<std::vector<Rank>> layers;

  CacheBudget(uint64_t block_bytes, size_t cards, size_t count) : blk(block_bytes), spare(cards), layers(count) {}
  uint32_t slots(uint32_t layer, uint32_t cap) const;
  bool reserve(uint32_t layer, uint32_t count);

  // need[g] includes the blocks already spare on the cards of group g.
  std::vector<LayerEvict> evictions(BankRows banks, std::span<const size_t> need, std::span<const float> use,
                                    std::span<const LayerSlots> state) const;
  std::vector<RefillChoice> refills(BankRows banks, std::span<const float> use, std::span<const LayerSlots> state,
                                    uint32_t max_refills);
};

// Uniform adapters for callers that have only a layer count and expert width.
inline auto choose_swaps(uint32_t layers, uint32_t experts, std::span<const float> use,
                         std::span<const LayerSlots> state, uint32_t max_swaps, SwapPolicy policy = {},
                         std::span<const uint8_t> eligible_in = {}, std::span<const ExpertTier> tiers = {}) {
  return choose_swaps({layers, experts}, use, state, max_swaps, policy, eligible_in, tiers);
}

inline auto plan_cache_eviction(uint32_t experts, std::span<const size_t> want_blocks,
                                std::span<const float> use, std::span<const LayerSlots> state,
                                const std::function<uint32_t(uint32_t, size_t)> &slots_for) {
  return plan_cache_eviction({state.size(), experts}, want_blocks, use, state, slots_for);
}

// Compute device-to-device cache slot copies that compact surviving cached experts into [0, new_slots) before
// unmapping the tail blocks of a layer's cache. Returns each moved expert's ID alongside its source and dest slots.
std::vector<SlotMove> compact_evicted_slots(uint32_t old_slots, uint32_t new_slots, std::span<const int32_t> slot_of,
                                            std::span<const uint32_t> victims);

struct SwapTables {
  // Spans borrow slot_of. Moving transfers its storage, copying would leave dangling views.
  SwapTables() = default;
  SwapTables(SwapTables &&) = default;
  SwapTables &operator=(SwapTables &&) = default;

  std::vector<int32_t> slot_of;
  std::vector<uint8_t> eligible_in;
  std::vector<ExpertTier> tiers;
  std::vector<std::span<const int32_t>> spans;
  std::vector<LayerSlots> state;
};

// Build dense slot_of spans, LayerSlots views, and eligible_in mask (host-tier experts only) from a model's residency
// callback `entry(layer, expert) -> std::pair<ExpertTier, int32_t>`.
template <class EntryFn>
SwapTables build_swap_tables(BankRows banks, EntryFn &&entry) {
  SwapTables out;
  out.slot_of.assign(banks.experts(), -1);
  out.eligible_in.assign(banks.experts(), 0);
  out.tiers.resize(banks.experts());
  out.spans.resize(banks.size());
  out.state.resize(banks.size());
  for (uint32_t l = 0; l < banks.size(); ++l) {
    const auto [base, experts] = banks.range(l);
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

template <class EntryFn>
SwapTables build_swap_tables(uint32_t layers, uint32_t experts, EntryFn &&entry) {
  return build_swap_tables({layers, experts}, std::forward<EntryFn>(entry));
}

}  // namespace engine::shared

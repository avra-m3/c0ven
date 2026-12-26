// Host tests for shared expert movement policies: routing counts, swap selection, eviction, refill, compaction.
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "models/shared/expert_movement.h"

using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

}  // namespace

int main() {
  // 1. Routing accumulation, decay, and swap selection with hysteresis.
  {
    std::vector<float> use(2 * 4, 0.0f);
    const int32_t ids0[] = {2, 2, 2, 3, -1, 99};  // out-of-range ignored
    note_routing_ids(use, 0, 4, ids0, 6, 1.0f);
    check(use[2] == 3.0f && use[3] == 1.0f, "layer 0 routing counts");
    const int32_t ids1[] = {1, 1, 1, 1};
    note_routing_ids(use, 1, 4, ids1, 4, 1.0f);
    // Layer 0: experts 0,1 cached (use=0,0); 2,3 uncached (use=3,1). Only 2 beats min_use=2.0.
    // Layer 1: experts 0,2 cached (use=0,0); 1,3 uncached (use=4,0). Expert 1 has higher margin (4 vs 3).
    std::vector<int32_t> s0 = {0, 1, -1, -1};
    std::vector<int32_t> s1 = {0, -1, 1, -1};
    std::vector<std::span<const int32_t>> slots = {s0, s1};
    const auto picks = choose_swaps(2, 4, use, slots, 2);
    check(picks.size() == 2, "two swaps chosen");
    check(picks[0].layer == 1 && picks[0].in == 1 && picks[0].out == 0, "highest margin first");
    check(picks[1].layer == 0 && picks[1].in == 2 && picks[1].out == 0, "second margin next");

    // Stricter custom SwapPolicy filters out layer 0's swap.
    const auto strict = choose_swaps(2, 4, use, slots, 2, SwapPolicy{.min_use = 3.5f});
    check(strict.size() == 1 && strict[0].layer == 1 && strict[0].in == 1, "custom policy min_use");

    decay_routing(use, 0.5f);
    check(use[2] == 1.5f && use[5] == 2.0f, "routing decay");
  }

  // 2. KV-lending cache eviction chooses coldest layer/experts per group.
  {
    // Two layers in group 0: 4 experts each, 2 blocks = 4 slots, 1 block = 2 slots.
    std::vector<int32_t> s0 = {0, 1, 2, 3};
    std::vector<int32_t> s1 = {0, 1, 2, 3};
    std::vector<std::span<const int32_t>> slots = {s0, s1};
    std::vector<uint32_t> groups = {0, 0};
    std::vector<size_t> want = {1}, blocks = {2, 2};
    std::vector<float> use = {
        10.0f, 10.0f, 10.0f, 10.0f,  // layer 0: all hot
        5.0f,  0.5f,  6.0f,  0.2f,   // layer 1: experts 3 and 1 coldest
    };
    auto slots_for = [](uint32_t, size_t b) -> uint32_t { return (uint32_t)(b * 2); };
    const auto ev = plan_cache_eviction(2, 4, 1, groups, want, use, slots, blocks, slots_for);
    check(ev.size() == 1 && ev[0].layer == 1 && ev[0].take_blocks == 1, "evict from cheaper layer");
    check(ev[0].victims == std::vector<uint32_t>({3, 1}), "coldest victims first");

    // Compacting surviving experts (0 at slot 0, 2 at slot 2) into [0, 2) moves slot 2 -> slot 1.
    const auto moves = compact_evicted_slots(4, 2, s1, ev[0].victims);
    check(moves.size() == 1 && moves[0].from == 2 && moves[0].to == 1, "compact surviving slot");
  }

  // 3. Cache refill chooses hottest uncached experts into empty slots or spare blocks.
  {
    std::vector<int32_t> s0 = {0, -1, -1, -1};  // 1 cached, 1 empty slot at block=1 (2 slots)
    std::vector<uint32_t> u0 = {1, 2, 3};
    std::vector<std::span<const int32_t>> slots = {s0};
    std::vector<std::span<const uint32_t>> uncached = {u0};
    std::vector<uint32_t> groups = {0};
    std::vector<size_t> spare = {1}, blocks = {1};
    std::vector<float> use = {1.0f, 2.0f, 9.0f, 5.0f};
    auto slots_for = [](uint32_t, size_t b) -> uint32_t { return (uint32_t)(b * 2); };
    const auto refills = plan_cache_refills(1, 4, groups, spare, use, slots, uncached, blocks, slots_for, 3);
    check(refills.size() == 3, "refilled existing empty slot plus two from spare block");
    check(refills[0].expert == 2 && refills[0].slot == 1, "hottest into existing empty slot");
    check(refills[1].expert == 3 && refills[1].slot == 2, "second hottest into new block slot 2");
    check(refills[2].expert == 1 && refills[2].slot == 3, "third hottest into new block slot 3");
  }

  // 4. eligible_in excludes non-RAM (e.g. disk-tier) experts from entering VRAM swaps.
  {
    std::vector<int32_t> s0 = {0, -1, -1};
    std::vector<std::span<const int32_t>> slots = {s0};
    std::vector<float> use = {0.5f, 100.0f, 10.0f};
    std::vector<uint8_t> elig = {0, 0, 1};  // expert 1 is disk-tier, expert 2 is host RAM
    const auto chosen = choose_swaps(1, 3, use, slots, 1, {}, elig);
    check(chosen.size() == 1 && chosen[0].in == 2 && chosen[0].out == 0, "eligible_in skips disk expert");
  }

  // 5. build_swap_tables constructs slot spans and eligible_in mask across 3 tiers.
  {
    const ExpertTier tiers[2][3] = {
        {ExpertTier::gpu, ExpertTier::disk, ExpertTier::host},
        {ExpertTier::host, ExpertTier::gpu, ExpertTier::disk},
    };
    const int32_t slots[2][3] = {{0, -1, -1}, {-1, 0, -1}};
    const auto tables = build_swap_tables(2, 3, [&](uint32_t l, uint32_t e) {
      return std::pair{tiers[l][e], slots[l][e]};
    });
    std::vector<float> use = {0.2f, 50.0f, 8.0f, 12.0f, 0.1f, 99.0f};
    const auto chosen = choose_swaps(2, 3, use, tables.spans, 2, {}, tables.eligible_in);
    check(chosen.size() == 2, "both layers swap host into GPU while skipping disk");
    check(chosen[0].layer == 1 && chosen[0].in == 0 && chosen[0].out == 1, "layer 1 highest margin");
    check(chosen[1].layer == 0 && chosen[1].in == 2 && chosen[1].out == 0, "layer 0 second margin");
  }

  std::printf("expert_movement_test: ok\n");
  return 0;
}

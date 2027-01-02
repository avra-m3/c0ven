// Host tests for shared expert movement policies: routing counts, swap selection, eviction, refill, compaction.
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "models/shared/expert_movement.h"
#include "models/shared/kv_vm.h"

using namespace engine::shared;

namespace {

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

CacheBudget single_rank(std::span<const LayerSlots> state, size_t spare, uint64_t fixed = 0,
                        uint64_t blk = 1, uint64_t slot = 1) {
  CacheBudget budget(blk, 1, state.size());
  budget.spare[0] = spare;
  for (size_t l = 0; l < state.size(); ++l) budget.layers[l].push_back({0, fixed, slot, state[l].blocks});
  return budget;
}

void failed_launch() {
  struct Job {
    Job() = default;
    Job(Job &&) { throw std::domain_error("launch"); }
    void operator()() const {}
  };
  ExpertMovement movement;
  try {
    movement.start_move(Job{});
    check(false, "launch failure ignored");
  } catch (const std::domain_error &) {
  }
  bool stopped = false;
  try {
    movement.require_valid();
  } catch (const std::runtime_error &) {
    stopped = true;
  }
  check(stopped && !movement.has_swap(), "failed launch accepted");
}

void publication() {
  for (size_t first : {0, 1}) {
    ExpertMovement movement;
    unsigned live = 1, pending = 0, commits = 0, ready = 0;
    movement.start_swap(SwapKind::exchange, [&] { pending = 2; });
    movement.join_swap();
    movement.publish(2, [&] { check(live == 1 && pending == 2, "prepared map"); },
                     [&](size_t i) {
                       check(live == 1 && commits == 0, "published before last rank");
                       ready |= 1u << (i ^ first);
                     },
                     [&] {
                       check(ready == 3, "missing rank");
                       live = pending;
                       ++commits;
                     });
    check(live == 2 && commits == 1, "publish exactly once");
  }
  for (int fail : {-1, 0, 1}) {
    ExpertMovement movement;
    unsigned waits[2]{}, commits = 0;
    try {
      movement.publish(2, [&] {
        if (fail < 0) throw std::domain_error("submit");
      }, [&](size_t i) {
        ++waits[i];
        if (int(i) == fail) throw std::domain_error("wait");
      }, [&] { ++commits; });
      check(false, "lost transfer failure");
    } catch (const std::domain_error &) {
    }
    check(waits[0] == 1 && waits[1] == 1 && !commits, "failed transaction did not drain");
    bool stopped = false;
    try {
      movement.require_valid();
    } catch (const std::runtime_error &) {
      stopped = true;
    }
    check(stopped, "used overwritten slots");
  }

  ExpertMovement movement;
  unsigned pending = 0, discarded = 0;
  movement.start_swap(SwapKind::exchange, [&] {
    ++pending;
    throw std::domain_error("late read");
  });
  auto discard = [&] { pending = 0; ++discarded; };
  try {
    movement.join_swap(discard);
    check(false, "ignored prepare failure");
  } catch (const std::domain_error &) {
  }
  movement.join_swap(discard);
  check(!pending && discarded == 1, "preparation not retired exactly once");
  movement.start_swap(SwapKind::exchange, [&] { ++pending; });
  movement.join_swap();
  discard();
  check(!pending && discarded == 2, "cancellation");
  movement.start_swap(SwapKind::exchange, [] { throw std::domain_error("shutdown"); });
  movement.start_move([&] { ++pending; });
  movement.drain();
  movement.drain();
  check(!movement.has_swap() && movement.ready() && pending == 1, "shutdown left a worker");
}

}  // namespace

int main() {
  failed_launch();
  publication();
  {
    ExpertMovement movement;
    std::promise<void> gate;
    int result = 0;
    movement.start_swap(SwapKind::exchange, [wait = gate.get_future(), &result] { wait.wait(); result = 7; });
    movement.start_move([] { throw std::domain_error("host move"); });
    check(!movement.ready(), "swap was not published");
    gate.set_value();
    movement.join_swap();
    check(result == 7, "join publishes worker data");
    bool caught = false;
    try {
      movement.join_move();
    } catch (const std::domain_error &) {
      caught = true;
    }
    check(caught && movement.ready(), "worker failure reaches the engine");
    bool stopped = false;
    try {
      movement.start_move([&result] { result = 8; });
    } catch (const std::runtime_error &) {
      stopped = true;
    }
    movement.drain();
    check(stopped && result == 7, "failed move reused its staging buffer");
  }

  {
    const BankLayout banks({{18, 1, 64, 4, 768, 4096, 768}, {5, 4, 256, 8, 2048, 512, 2048}},
                           {0, 2, 6}, {{9, 0, 16, 4, 128, 256, 128}});
    auto t = build_swap_tables(banks, [](uint32_t i, uint32_t id) {
      if (!id) return std::pair{ExpertTier::gpu, 0};
      return std::pair{i && id == 255 ? ExpertTier::disk : ExpertTier::host, -1};
    });
    check(t.spans[1].size() == 256 && t.spans[1].data() == t.slot_of.data() + 64, "bank slot offsets");
    std::vector<float> use(banks.experts());
    const int32_t ids[] = {63, 64, 255, -1};
    note_routing_ids(use, banks.range(0), ids, 4, 3);
    note_routing_ids(use, banks.range(1), ids + 2, 1, 5);
    check(use[63] == 3 && !use[64] && use.back() == 5, "no cross-bank routing");
    auto swaps = choose_swaps(banks, use, t.state, 2, {}, {}, t.tiers);
    check(swaps.size() == 2 && swaps.front().layer == 1 && swaps.front().in == 255 &&
              swaps.front().from == ExpertTier::disk && swaps.back().in == 63, "bank tier selection");
    swaps = choose_swaps(banks, use, t.state, 2, {}, t.eligible_in);
    check(swaps.size() == 1 && swaps.front().layer == 0, "bank eligibility");
    const uint32_t cold0[] = {1, 63}, cold1[] = {2, 255};
    t.state[0].uncached = cold0;
    t.state[1].uncached = cold1;
    t.state[0].blocks = t.state[1].blocks = 1;
    const std::vector<size_t> blocks{1};
    const auto slots = [](uint32_t, size_t n) { return uint32_t(n); };
    const auto fill = single_rank(t.state, 1).refills(banks, use, t.state, 2);
    check(fill.size() == 1 && fill[0].layer == 1 && fill[0].expert == 255, "one spare across banks");
    use[0] = 1;
    const auto evict = plan_cache_eviction(banks, blocks, use, t.state, slots);
    check(evict.size() == 1 && evict[0].layer == 1 && evict[0].victims == std::vector<uint32_t>{0},
          "eviction uses local scores");
    auto reject = [](auto work) {
      try {
        work();
        throw std::runtime_error("accepted invalid bank state");
      } catch (const std::invalid_argument &) {
      }
    };
    reject([&] { note_routing_ids(use, UINT32_MAX, 64, ids, 4, 1); });
    reject([&] { choose_swaps(banks, use, t.state, 3, {}, std::span(t.eligible_in).first(64)); });
    reject([&] { plan_cache_eviction(banks, {}, use, t.state, slots); });
    t.state[0].uncached = cold1;
    reject([&] { single_rank(t.state, 1).refills(banks, use, t.state, 1); });
    t.state[0].slot_of = t.spans[1];
    reject([&] { choose_swaps(banks, use, t.state, 1); });
  }

  // 1. Routing accumulation, SwapPolicy::decay, and swap selection with hysteresis.
  {
    std::vector<float> use(2 * 4, 0.0f);
    const int32_t ids0[] = {2, 2, 2, 3, -1, 99};  // out-of-range ignored
    note_routing_ids(use, 0, 4, ids0, 6, 1.0f);
    check(use[2] == 3.0f && use[3] == 1.0f, "layer 0 routing counts");
    const int32_t ids1[] = {1, 1, 1, 1};
    note_routing_ids(use, 1, 4, ids1, 4, 1.0f);
    std::vector<int32_t> s0 = {0, 1, -1, -1};
    std::vector<int32_t> s1 = {0, -1, 1, -1};
    std::vector<LayerSlots> state = {{0, 0, s0}, {0, 0, s1}};
    const auto picks = choose_swaps(2, 4, use, state, 2);
    check(picks.size() == 2, "two swaps chosen");
    check(picks[0].layer == 1 && picks[0].in == 1 && picks[0].out == 0, "highest margin first");
    check(picks[1].layer == 0 && picks[1].in == 2 && picks[1].out == 0, "second margin next");

    const SwapPolicy custom{.min_use = 3.5f, .decay = 0.25f};
    const auto strict = choose_swaps(2, 4, use, state, 2, custom);
    check(strict.size() == 1 && strict[0].layer == 1 && strict[0].in == 1, "custom policy min_use");

    decay_routing(use, custom);
    check(use[2] == 0.75f && use[5] == 1.0f, "non-default SwapPolicy::decay");
  }

  // 2. Multi-group KV-lending eviction, zero-victim eviction, ties, SlotMove::expert and compaction with holes.
  {
    std::vector<int32_t> s0 = {0, 1, 2, 3};
    std::vector<int32_t> s1 = {0, 1, 2, 3};
    std::vector<int32_t> s2 = {0, 1, 2, -1};  // group 1, 1 empty slot
    std::vector<LayerSlots> state = {{0, 2, s0}, {0, 2, s1}, {1, 2, s2}};
    std::vector<size_t> want = {1, 1};
    std::vector<float> use = {
        10.0f, 10.0f, 10.0f, 10.0f,  // layer 0 (group 0): hot
        5.0f,  0.5f,  6.0f,  0.2f,   // layer 1 (group 0): experts 3 and 1 coldest
        1.0f,  1.0f,  1.0f,  0.0f,   // layer 2 (group 1)
    };
    auto slots_for = [](uint32_t l, size_t b) -> uint32_t {
      return l == 2 && b == 1 ? 3u : (uint32_t)(b * 2);
    };
    const auto ev = plan_cache_eviction(4, want, use, state, slots_for);
    check(ev.size() == 2, "one eviction per group");
    check(ev[0].layer == 1 && ev[0].take_blocks == 1 && ev[0].victims == std::vector<uint32_t>({3, 1}),
          "coldest victims first in group 0");
    check(ev[1].layer == 2 && ev[1].take_blocks == 1 && ev[1].victims.empty(), "zero-victim eviction in group 1");

    const std::vector<int32_t> ranked = {2, 3, 0, 1};
    const std::vector<LayerSlots> initial = {{0, 2, ranked}};
    auto first = plan_cache_eviction(4, std::vector<size_t>{1}, std::vector<float>(4), initial, slots_for);
    check(first.size() == 1 && first[0].victims == std::vector<uint32_t>({1, 0}),
          "return idle blocks without discarding higher-ranked experts");

    const auto moves = compact_evicted_slots(4, 2, s1, ev[0].victims);
    check(moves.size() == 1 && moves[0].expert == 2 && moves[0].from == 2 && moves[0].to == 1,
          "compact returns moved expert ID");

    // Compaction into a pre-existing hole below new_slots.
    // slot_of[e] = slot: expert 0 is uncached, expert 1 is at slot 2, expert 2 is at slot 0 -> slot 1 is a hole.
    std::vector<int32_t> holed = {-1, 2, 0, -1};
    const auto hmoves = compact_evicted_slots(4, 2, holed, {});
    check(hmoves.size() == 1 && hmoves[0].expert == 1 && hmoves[0].from == 2 && hmoves[0].to == 1,
          "compact fills existing hole");
  }

  // Each rank can free its block on only one layer. A different group has enough spares.
  {
    CacheBudget budget(10, 4, 3);
    budget.spare = {0, 0, 1, 1};
    budget.layers[0] = {{0, 10, 5, 1}, {1, 20, 6, 0}};
    budget.layers[1] = {{0, 20, 6, 0}, {1, 10, 5, 1}};
    budget.layers[2] = {{2, 10, 5, 1}, {3, 10, 5, 1}};
    const std::vector<int32_t> ids = {0, 1, 2, -1};
    const std::vector<LayerSlots> state = {{0, 0, ids}, {0, 0, ids}, {1, 0, ids}};
    const std::vector<float> use = {1, 2, 3, 0, 2, 1, 3, 0, 0, 0, 0, 0};
    const auto plan = budget.evictions({3, 4}, std::vector<size_t>{1, 1}, use, state);
    check(plan.size() == 2, "both deficits and no eviction in the other group");
    for (uint32_t i = 0; i < 2; ++i) {
      const auto &ev = plan[i];
      check(ev.layer == i && ev.keep_slots == 2 && ev.victims == std::vector<uint32_t>{i},
            "evict the coldest expert of each constrained layer");
      check(ev.moves.size() == 1 && ev.moves[0].from == 2 && ev.moves[0].to == i, "compact the shared survivors");
    }
  }

  // 3. Multi-block refill (512 experts, 2,176,000 B slots, 2 MiB blocks) and shared-group spare contention.
  {
    constexpr uint32_t experts = 512;
    constexpr uint64_t blk = 2ull << 20;
    constexpr uint64_t slot_bytes = 2'176'000;
    constexpr uint64_t fixed = 2 * blk;
    std::vector<int32_t> s0(experts, -1);
    std::vector<uint32_t> u0;
    for (uint32_t e = 0; e < 26; e++) s0[e] = (int32_t)e;
    for (uint32_t e = 26; e < experts; e++) u0.push_back(e);
    std::vector<float> use(experts, 0.0f);
    use[26] = 10.0f;
    use[27] = 9.0f;
    std::vector<LayerSlots> state = {{0, 25, s0, u0}};
    auto slots_for = [&](uint32_t, size_t b) { return vm_cache_slots(fixed, blk, slot_bytes, experts, b); };
    check(slots_for(0, 25) == 26 && slots_for(0, 26) == 26 && slots_for(0, 27) == 27 && slots_for(0, 28) == 28,
          "non-integral slots per block setup");
    for (const auto [sp, expected] : std::vector<std::pair<size_t, size_t>>{{0, 0}, {1, 0}, {2, 1}, {3, 1}}) {
      const auto r = single_rank(state, sp, fixed, blk, slot_bytes).refills({1, experts}, use, state, 1);
      check(r.size() == expected, "multi-block refill count");
    }

    // Two competing layers sharing spares:
    // - With 2 spares: layer 0 takes both (25 -> 27, 26 -> 27 slots); layer 1 gets none (0 spares left).
    // - With 3 spares: layer 0 takes 2 for slot 27, then 1 more for slot 28 (27 -> 28 blocks); layer 1 still gets none.
    std::vector<int32_t> s1 = s0;
    std::vector<uint32_t> u1 = u0;
    std::vector<LayerSlots> both = {{0, 25, s0, u0}, {0, 25, s1, u1}};
    std::vector<float> use2(2 * experts, 0.0f);
    use2[26] = 10.0f;
    use2[27] = 9.0f;
    use2[experts + 26] = 8.0f;
    const auto r_two = single_rank(both, 2, fixed, blk, slot_bytes).refills({2, experts}, use2, both, 2);
    check(r_two.size() == 1 && r_two[0].layer == 0 && r_two[0].expert == 26,
          "spares not double-counted across layers");
    const auto r_three = single_rank(both, 3, fixed, blk, slot_bytes).refills({2, experts}, use2, both, 2);
    check(r_three.size() == 2 && r_three[0].layer == 0 && r_three[0].expert == 26 && r_three[1].layer == 0 &&
              r_three[1].expert == 27,
          "third spare gives layer 0 slot 28 without double-counting");
  }

  // 4. Existing empty slot + single spare block refill.
  {
    std::vector<int32_t> s0 = {0, -1, -1, -1};
    std::vector<uint32_t> u0 = {1, 2, 3};
    std::vector<LayerSlots> state = {{0, 1, s0, u0}};
    std::vector<float> use = {1.0f, 2.0f, 9.0f, 5.0f};
    const auto refills = single_rank(state, 1, 0, 2).refills({1, 4}, use, state, 3);
    check(refills.size() == 3, "refilled existing empty slot plus two from spare block");
    check(refills[0].expert == 2 && refills[0].slot == 1, "hottest into existing empty slot");
    check(refills[1].expert == 3 && refills[1].slot == 2, "second hottest into new block slot 2");
    check(refills[2].expert == 1 && refills[2].slot == 3, "third hottest into new block slot 3");
  }

  // 4. eligible_in excludes non-RAM (e.g. disk-tier) experts from entering VRAM swaps.
  {
    std::vector<int32_t> s0 = {0, -1, -1};
    std::vector<LayerSlots> state = {{0, 0, s0}};
    std::vector<float> use = {0.5f, 100.0f, 10.0f};
    std::vector<uint8_t> elig = {0, 0, 1};  // expert 1 is disk-tier, expert 2 is host RAM
    const auto chosen = choose_swaps(1, 3, use, state, 1, {}, elig);
    check(chosen.size() == 1 && chosen[0].in == 2 && chosen[0].out == 0, "eligible_in skips disk expert");
  }

  {
    TierCounts counts{1, 2, 2};
    counts.validate(5);
    const auto state = build_swap_tables(1, 5, [&](uint32_t, uint32_t e) {
      return std::pair{counts.at(e), e ? -1 : 0};
    });
    const std::vector<float> use{0, 1, 12, 20, 8};
    const auto picks = choose_swaps(1, 5, use, state.state, 4, {}, {}, state.tiers);
    check(picks.size() == 2, "one SSD expert to each faster tier");
    check(picks[0].in == 3 && picks[0].out == 0 && picks[0].from == ExpertTier::disk &&
              picks[0].to == ExpertTier::gpu, "hot disk expert enters GPU");
    check(picks[1].in == 4 && picks[1].out == 1 && picks[1].from == ExpertTier::disk &&
              picks[1].to == ExpertTier::host, "remaining disk expert displaces cold host expert");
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
    const auto chosen = choose_swaps(2, 3, use, tables.state, 2, {}, tables.eligible_in);
    check(chosen.size() == 2, "both layers swap host into GPU while skipping disk");
    check(chosen[0].layer == 1 && chosen[0].in == 0 && chosen[0].out == 1, "layer 1 highest margin");
    check(chosen[1].layer == 0 && chosen[1].in == 2 && chosen[1].out == 0, "layer 0 second margin");
  }

  std::printf("expert_movement_test: ok\n");
  return 0;
}

#include "models/shared/expert_movement.h"
#include "models/shared/kv_vm.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace engine::shared {

bool ExpertMovement::ready() const {
  auto done = [](const std::shared_future<void> &job) {
    return !job.valid() || job.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  };
  return done(swap_) && done(move_);
}

bool ExpertMovement::succeeded() const {
  if (!ready()) return false;
  try {
    if (swap_.valid()) swap_.get();
    if (move_.valid()) move_.get();
    return true;
  } catch (...) {
    return false;  // The joining caller handles the exception and any partial plan.
  }
}

void ExpertMovement::drain() noexcept {
  for (auto *job : {&swap_, &move_}) {
    try {
      if (job->valid()) std::exchange(*job, {}).get();
    } catch (...) {
      // Both lanes must retire even if the first one failed.
    }
  }
}

namespace {

void validate_state(BankRows banks, std::span<const float> use, std::span<const LayerSlots> state,
                    size_t ngroups = SIZE_MAX) {
  if (state.size() != banks.size() || use.size() != banks.experts())
    throw std::invalid_argument("expert_movement: bank or routing count size mismatch");
  for (uint32_t l = 0; l < banks.size(); l++) {
    const auto experts = banks.range(l).count;
    if (state[l].slot_of.size() != experts)
      throw std::invalid_argument("expert_movement: layer slot_of size mismatch");
    if (state[l].group >= ngroups)
      throw std::invalid_argument("expert_movement: layer group out of range");
  }
}

}  // namespace

void note_routing_ids(std::span<float> use, BankRange bank, const int32_t *ids, uint32_t n, float weight) {
  const auto row = bank.row(use);
  for (uint32_t k = 0; k < n; k++)
    if (ids[k] >= 0 && uint32_t(ids[k]) < bank.count) row[ids[k]] += weight;
}

void note_routing_ids(std::span<float> use, uint32_t layer, uint32_t experts, const int32_t *ids, uint32_t n,
                      float weight) {
  const uint64_t end = (uint64_t(layer) + 1) * experts;
  if (!experts || end > use.size() || end > UINT32_MAX)
    throw std::invalid_argument("note_routing_ids: layer out of range");
  note_routing_ids(use, {layer * experts, experts}, ids, n, weight);
}

void decay_routing(std::span<float> use, SwapPolicy policy) {
  for (float &x : use) x *= policy.decay;
}

std::vector<SwapChoice> choose_swaps(BankRows banks, std::span<const float> use,
                                     std::span<const LayerSlots> state, uint32_t max_swaps, SwapPolicy policy,
                                     std::span<const uint8_t> eligible_in, std::span<const ExpertTier> tiers) {
  const auto layers = banks.size();
  validate_state(banks, use, state);
  if (!eligible_in.empty() && eligible_in.size() != use.size())
    throw std::invalid_argument("choose_swaps: eligible_in size mismatch");
  if (!tiers.empty() && tiers.size() != use.size()) throw std::invalid_argument("choose_swaps: tier size mismatch");
  if (!max_swaps) return {};
  std::vector<std::pair<float, SwapChoice>> all;
  for (uint32_t l = 0; l < layers; l++) {
    const auto [base, experts] = banks.range(l);
    const float *u = use.data() + base;
    const auto slots = state[l].slot_of;
    std::vector<uint32_t> in, out;
    for (uint32_t e = 0; e < experts; e++) {
      if (slots[e] < 0) {
        if (eligible_in.empty() || eligible_in[base + e]) in.push_back(e);
      } else {
        out.push_back(e);
      }
    }
    auto tier = [&](uint32_t e) { return tiers.empty() ? ExpertTier::host : tiers[base + e]; };
    auto match = [&](ExpertTier target) {
      std::sort(in.begin(), in.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
      std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] < u[b] : a < b; });
      size_t n = 0;
      for (; n < in.size() && n < out.size() && n < max_swaps; ++n) {
        if (u[in[n]] < policy.min_use || u[in[n]] < policy.ratio * u[out[n]] + policy.margin) break;
        all.push_back({u[in[n]] - u[out[n]], {l, in[n], out[n], tier(in[n]), target}});
      }
      return n;
    };
    const size_t gpu = match(ExpertTier::gpu);
    if (tiers.empty() || gpu == max_swaps) continue;
    in.erase(in.begin(), in.begin() + gpu);
    out.clear();
    for (uint32_t e : in)
      if (tier(e) == ExpertTier::host) out.push_back(e);
    std::erase_if(in, [&](uint32_t e) { return tier(e) != ExpertTier::disk; });
    match(ExpertTier::host);
  }
  std::stable_sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
  if (all.size() > max_swaps) all.resize(max_swaps);
  std::vector<SwapChoice> choices;
  choices.reserve(all.size());
  for (const auto &a : all) choices.push_back(a.second);
  return choices;
}

std::vector<EvictChoice> plan_cache_eviction(BankRows banks, std::span<const size_t> want_blocks,
                                             std::span<const float> use, std::span<const LayerSlots> state,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for) {
  const uint32_t layers = banks.size();
  const size_t ngroups = want_blocks.size();
  validate_state(banks, use, state, ngroups);
  struct Side {
    std::vector<uint32_t> cold;  // cached experts, coldest first
    size_t blocks = 0, take = 0;
    size_t cur_out = 0, next_out = 0;
    const float *use = nullptr;
  };
  std::vector<Side> side(layers);
  std::vector<std::vector<uint32_t>> group_layers(ngroups);
  auto out_count = [&](uint32_t l, size_t t) -> size_t {
    const size_t c = side[l].cold.size(), s = slots_for(l, side[l].blocks - t);
    return c > s ? c - s : 0;
  };
  for (uint32_t l = 0; l < layers; l++) {
    const auto slots = state[l].slot_of;
    const auto [base, experts] = banks.range(l);
    const float *u = use.data() + base;
    for (uint32_t e = 0; e < experts; e++)
      if (slots[e] >= 0) side[l].cold.push_back(e);
    // Higher slots were lent last. Dropping them first on ties preserves the initial routing
    // order before the first step and avoids copying a survivor out of the released block.
    std::sort(side[l].cold.begin(), side[l].cold.end(),
              [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] < u[b] : slots[a] > slots[b]; });
    side[l].use = u;
    side[l].blocks = state[l].blocks;
    side[l].cur_out = out_count(l, 0);
    if (side[l].blocks > 0) side[l].next_out = out_count(l, 1);
    group_layers[state[l].group].push_back(l);
  }
  for (size_t g = 0; g < ngroups; g++) {
    for (size_t w = want_blocks[g]; w > 0; w--) {
      int best = -1;
      float best_cost = 0;
      for (uint32_t l : group_layers[g]) {
        Side &sd = side[l];
        if (sd.take == sd.blocks) continue;
        float cost = 0;
        for (size_t i = sd.cur_out; i < sd.next_out; i++)
          cost += sd.use[sd.cold[i]];
        // The cheapest; between equals, the layer with the most experts remaining on the cards.
        if (best < 0 || cost < best_cost ||
            (cost == best_cost && sd.cold.size() - sd.cur_out > side[best].cold.size() - side[best].cur_out))
          best = (int)l, best_cost = cost;
      }
      if (best < 0) throw std::logic_error("plan_evict: the caches have no blocks left");
      Side &sd = side[best];
      sd.take++;
      sd.cur_out = sd.next_out;
      if (sd.take < sd.blocks) sd.next_out = out_count((uint32_t)best, sd.take + 1);
    }
  }
  std::vector<EvictChoice> out;
  for (uint32_t l = 0; l < layers; l++) {
    if (!side[l].take) continue;
    const size_t k = side[l].cur_out;
    out.push_back(
        {l, (uint32_t)side[l].take, std::vector<uint32_t>(side[l].cold.begin(), side[l].cold.begin() + (ptrdiff_t)k)});
  }
  return out;
}

uint32_t CacheBudget::slots(uint32_t layer, uint32_t cap) const {
  for (const auto &r : layers.at(layer))
    cap = vm_cache_slots(r.fixed, blk, r.slot_bytes, cap, r.blocks);
  return cap;
}

bool CacheBudget::reserve(uint32_t layer, uint32_t count) {
  for (const auto &r : layers.at(layer))
    if (vm_cache_blocks_for(r.fixed, blk, r.slot_bytes, count) > r.blocks + spare.at(r.card)) return false;
  for (auto &r : layers[layer]) {
    const size_t want = vm_cache_blocks_for(r.fixed, blk, r.slot_bytes, count);
    if (want <= r.blocks) continue;
    spare[r.card] -= want - r.blocks;
    r.blocks = want;
  }
  return true;
}

std::vector<LayerEvict> CacheBudget::evictions(BankRows banks, std::span<const size_t> need,
                                               std::span<const float> use, std::span<const LayerSlots> state) const {
  validate_state(banks, use, state, need.size());
  std::vector<LayerSlots> rank(state.begin(), state.end());
  std::vector<LayerEvict> plan(banks.size());
  for (uint32_t l = 0; l < banks.size(); ++l) plan[l] = {l, UINT32_MAX};
  // Each rank needs its own deficit back. The victims on a layer are prefixes of the same cold order.
  for (size_t c = 0; c < spare.size(); ++c) {
    std::vector<const Rank *> part(banks.size());
    size_t deficit = 0;
    for (uint32_t l = 0; l < banks.size(); ++l) {
      rank[l].group = 0;
      rank[l].blocks = 0;
      for (const auto &r : layers.at(l)) {
        if (r.card != c) continue;
        part[l] = &r;
        rank[l].blocks = r.blocks;
        const auto wanted = need[state[l].group];
        if (wanted > spare[c]) deficit = wanted - spare[c];
      }
    }
    if (!deficit) continue;
    auto capacity = [&](uint32_t l, size_t blocks) {
      const auto cap = banks.range(l).count;
      const auto *r = part[l];
      return r ? vm_cache_slots(r->fixed, blk, r->slot_bytes, cap, blocks) : cap;
    };
    for (auto &cut : plan_cache_eviction(banks, {&deficit, 1}, use, rank, capacity)) {
      const auto l = cut.layer;
      auto &ev = plan[l];
      ev.keep_slots = std::min(ev.keep_slots, capacity(l, rank[l].blocks - cut.take_blocks));
      if (cut.victims.size() > ev.victims.size()) ev.victims = std::move(cut.victims);
    }
  }
  std::erase_if(plan, [](const auto &ev) { return ev.keep_slots == UINT32_MAX; });
  for (auto &ev : plan) {
    const auto l = ev.layer;
    const auto old = slots(l, banks.range(l).count);
    ev.keep_slots = std::min(ev.keep_slots, old);
    ev.moves = compact_evicted_slots(old, ev.keep_slots, state[l].slot_of, ev.victims);
  }
  return plan;
}

std::vector<RefillChoice> CacheBudget::refills(BankRows banks, std::span<const float> use,
                                               std::span<const LayerSlots> state, uint32_t max_refills) {
  const uint32_t count = banks.size();
  validate_state(banks, use, state);
  struct Side {
    std::vector<uint32_t> hot;   // uncached experts, hottest first
    std::vector<int32_t> empty;  // empty slots, the lowest last
    size_t next = 0;
    uint32_t capacity = 0;
    const float *use = nullptr;
  };
  std::vector<Side> side(count);
  for (uint32_t l = 0; l < count; l++) {
    const auto slots = state[l].slot_of;
    const auto [base, experts] = banks.range(l);
    const float *u = use.data() + base;
    Side &sd = side[l];
    sd.use = u;
    sd.hot.assign(state[l].uncached.begin(), state[l].uncached.end());
    for (uint32_t id : sd.hot)
      if (id >= experts || slots[id] >= 0) throw std::invalid_argument("CacheBudget::refills: invalid uncached ID");
    std::sort(sd.hot.begin(), sd.hot.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    if (std::adjacent_find(sd.hot.begin(), sd.hot.end()) != sd.hot.end())
      throw std::invalid_argument("CacheBudget::refills: duplicate uncached ID");
    sd.capacity = this->slots(l, experts);
    std::vector<bool> used(sd.capacity, false);
    for (uint32_t e = 0; e < experts; e++)
      if (slots[e] >= 0) {
        if ((uint32_t)slots[e] >= sd.capacity)
          throw std::invalid_argument("CacheBudget::refills: slot index exceeds layer capacity");
        if (used[slots[e]]) throw std::invalid_argument("CacheBudget::refills: duplicate slot");
        used[slots[e]] = true;
      }
    for (uint32_t s = sd.capacity; s-- > 0;)
      if (!used[s]) sd.empty.push_back((int32_t)s);
  }
  std::vector<RefillChoice> out;
  while (out.size() < max_refills) {
    int best = -1;
    for (uint32_t l = 0; l < count; l++) {
      const Side &sd = side[l];
      if (sd.next == sd.hot.size()) continue;
      if (best < 0 || sd.use[sd.hot[sd.next]] > side[best].use[side[best].hot[side[best].next]]) best = int(l);
    }
    if (best < 0) break;
    Side &sd = side[best];
    if (sd.empty.empty()) {
      if (sd.capacity == banks.range(best).count || !reserve(best, sd.capacity + 1)) {
        sd.next = sd.hot.size();  // Remaining spare can only decrease.
        continue;
      }
      sd.empty.push_back(int32_t(sd.capacity++));
    }
    out.push_back({uint32_t(best), sd.hot[sd.next++], sd.empty.back()});
    sd.empty.pop_back();
  }
  return out;
}

std::vector<SlotMove> compact_evicted_slots(uint32_t old_slots, uint32_t new_slots, std::span<const int32_t> slot_of,
                                            std::span<const uint32_t> victims) {
  if (new_slots > old_slots) throw std::invalid_argument("compact_evicted_slots: new_slots exceeds old_slots");
  std::vector<int32_t> at(old_slots, -1);
  for (uint32_t e = 0; e < slot_of.size(); e++)
    if (slot_of[e] >= 0) {
      if ((uint32_t)slot_of[e] >= old_slots)
        throw std::invalid_argument("compact_evicted_slots: slot index out of range");
      if (at[slot_of[e]] >= 0) throw std::invalid_argument("compact_evicted_slots: duplicate slot");
      at[slot_of[e]] = (int32_t)e;
    }
  std::vector<bool> victim(slot_of.size(), false);
  for (uint32_t e : victims) {
    if (e >= slot_of.size()) throw std::invalid_argument("compact_evicted_slots: victim out of range");
    victim[e] = true;
  }
  std::vector<uint32_t> holes;
  for (uint32_t s = 0; s < new_slots; s++)
    if (at[s] < 0 || victim[at[s]]) holes.push_back(s);
  std::vector<SlotMove> moves;
  for (uint32_t s = new_slots, h = 0; s < old_slots; s++)
    if (at[s] >= 0 && !victim[at[s]]) moves.push_back({(uint32_t)at[s], s, holes.at(h++)});
  return moves;
}

}  // namespace engine::shared

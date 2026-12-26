#include "models/shared/expert_movement.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::shared {

void note_routing_ids(std::span<float> use, uint32_t layer, uint32_t experts, const int32_t *ids, uint32_t n,
                      float weight) {
  float *u = &use[(size_t)layer * experts];
  for (uint32_t k = 0; k < n; k++)
    if (ids[k] >= 0 && ids[k] < (int32_t)experts) u[ids[k]] += weight;
}

void decay_routing(std::span<float> use, float decay) {
  for (float &x : use) x *= decay;
}

std::vector<SwapChoice> choose_swaps(uint32_t layers, uint32_t experts, std::span<const float> use,
                                     std::span<const std::span<const int32_t>> slot_of, uint32_t max_swaps,
                                     SwapPolicy policy, std::span<const uint8_t> eligible_in) {
  if (!max_swaps) return {};
  std::vector<std::pair<float, SwapChoice>> all;
  for (uint32_t l = 0; l < layers; l++) {
    const float *u = &use[(size_t)l * experts];
    const auto slots = slot_of[l];
    std::vector<uint32_t> in, out;
    for (uint32_t e = 0; e < experts; e++) {
      if (slots[e] < 0) {
        if (eligible_in.empty() || eligible_in[(size_t)l * experts + e]) in.push_back(e);
      } else {
        out.push_back(e);
      }
    }
    std::sort(in.begin(), in.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] < u[b] : a < b; });
    for (uint32_t n = 0; n < in.size() && n < out.size() && n < max_swaps; n++) {
      if (u[in[n]] < policy.min_use || u[in[n]] < policy.ratio * u[out[n]] + policy.margin) break;
      all.push_back({u[in[n]] - u[out[n]], {l, in[n], out[n]}});
    }
  }
  std::stable_sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
  if (all.size() > max_swaps) all.resize(max_swaps);
  std::vector<SwapChoice> choices;
  choices.reserve(all.size());
  for (const auto &a : all) choices.push_back(a.second);
  return choices;
}

std::vector<EvictChoice> plan_cache_eviction(uint32_t layers, uint32_t experts, uint32_t ngroups,
                                             std::span<const uint32_t> layer_group, std::span<const size_t> want_blocks,
                                             std::span<const float> use,
                                             std::span<const std::span<const int32_t>> slot_of,
                                             std::span<const size_t> current_blocks,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for) {
  struct Side {
    std::vector<uint32_t> cold;  // cached experts, coldest first
    size_t blocks = 0, take = 0;
  };
  std::vector<Side> side(layers);
  for (uint32_t l = 0; l < layers; l++) {
    const auto slots = slot_of[l];
    const float *u = &use[(size_t)l * experts];
    for (uint32_t e = 0; e < experts; e++)
      if (slots[e] >= 0) side[l].cold.push_back(e);
    std::sort(side[l].cold.begin(), side[l].cold.end(),
              [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] < u[b] : a > b; });
    side[l].blocks = current_blocks[l];
  }
  auto out_count = [&](uint32_t l, size_t t) -> size_t {
    const size_t c = side[l].cold.size(), s = slots_for(l, side[l].blocks - t);
    return c > s ? c - s : 0;
  };
  for (uint32_t g = 0; g < ngroups; g++) {
    for (size_t w = want_blocks[g]; w > 0; w--) {
      int best = -1;
      float best_cost = 0;
      for (uint32_t l = 0; l < layers; l++) {
        if (layer_group[l] != g) continue;
        Side &sd = side[l];
        if (sd.take == sd.blocks) continue;
        float cost = 0;
        for (size_t i = out_count(l, sd.take); i < out_count(l, sd.take + 1); i++)
          cost += use[(size_t)l * experts + sd.cold[i]];
        // The cheapest; between equals, the layer with the most experts remaining on the cards.
        if (best < 0 || cost < best_cost ||
            (cost == best_cost &&
             sd.cold.size() - out_count(l, sd.take) > side[best].cold.size() - out_count(best, side[best].take)))
          best = (int)l, best_cost = cost;
      }
      if (best < 0) throw std::logic_error("plan_evict: the caches have no blocks left");
      side[best].take++;
    }
  }
  std::vector<EvictChoice> out;
  for (uint32_t l = 0; l < layers; l++) {
    if (!side[l].take) continue;
    const size_t k = out_count(l, side[l].take);
    out.push_back(
        {l, (uint32_t)side[l].take, std::vector<uint32_t>(side[l].cold.begin(), side[l].cold.begin() + (ptrdiff_t)k)});
  }
  return out;
}

std::vector<RefillChoice> plan_cache_refills(uint32_t layers, uint32_t experts, std::span<const uint32_t> layer_group,
                                             std::span<const size_t> spare_blocks, std::span<const float> use,
                                             std::span<const std::span<const int32_t>> slot_of,
                                             std::span<const std::span<const uint32_t>> uncached,
                                             std::span<const size_t> current_blocks,
                                             const std::function<uint32_t(uint32_t, size_t)> &slots_for,
                                             uint32_t max_refills) {
  std::vector<size_t> spare(spare_blocks.begin(), spare_blocks.end());
  struct Side {
    std::vector<uint32_t> hot;   // uncached experts, hottest first
    std::vector<int32_t> empty;  // empty slots, the lowest last
    size_t blocks = 0, next = 0;
  };
  std::vector<Side> side(layers);
  for (uint32_t l = 0; l < layers; l++) {
    const auto slots = slot_of[l];
    const float *u = &use[(size_t)l * experts];
    Side &sd = side[l];
    sd.hot.assign(uncached[l].begin(), uncached[l].end());
    std::sort(sd.hot.begin(), sd.hot.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    sd.blocks = current_blocks[l];
    const uint32_t n = slots_for(l, sd.blocks);
    std::vector<bool> used(n, false);
    for (uint32_t e = 0; e < experts; e++)
      if (slots[e] >= 0) used[slots[e]] = true;
    for (uint32_t s = n; s-- > 0;)
      if (!used[s]) sd.empty.push_back((int32_t)s);
  }
  std::vector<RefillChoice> out;
  for (uint32_t done = 0; done < max_refills; done++) {
    int best = -1;
    for (uint32_t l = 0; l < layers; l++) {
      const Side &sd = side[l];
      if (sd.next == sd.hot.size()) continue;
      const uint32_t g = layer_group[l];
      if (sd.empty.empty() && (spare[g] == 0 || slots_for(l, sd.blocks + spare[g]) == slots_for(l, sd.blocks))) continue;
      if (best < 0 || use[(size_t)l * experts + sd.hot[sd.next]] >
                          use[(size_t)best * experts + side[best].hot[side[best].next]])
        best = (int)l;
    }
    if (best < 0) break;
    Side &sd = side[best];
    if (sd.empty.empty()) {
      // A slot can span several blocks. Charge only up to the first block that completes one.
      const uint32_t s0 = slots_for(best, sd.blocks);
      uint32_t s1;
      do {
        --spare[layer_group[best]];
        s1 = slots_for(best, ++sd.blocks);
      } while (s1 == s0);
      for (uint32_t s = s1; s-- > s0;) sd.empty.push_back((int32_t)s);
    }
    out.push_back({(uint32_t)best, sd.hot[sd.next++], sd.empty.back()});
    sd.empty.pop_back();
  }
  return out;
}

std::vector<SlotMove> compact_evicted_slots(uint32_t old_slots, uint32_t new_slots, std::span<const int32_t> slot_of,
                                            std::span<const uint32_t> victims) {
  std::vector<int32_t> at(old_slots, -1);
  for (uint32_t e = 0; e < slot_of.size(); e++)
    if (slot_of[e] >= 0) at[slot_of[e]] = (int32_t)e;
  std::vector<bool> victim(slot_of.size(), false);
  for (uint32_t e : victims) victim[e] = true;
  std::vector<uint32_t> holes;
  for (uint32_t s = 0; s < new_slots; s++)
    if (at[s] < 0 || victim[at[s]]) holes.push_back(s);
  std::vector<SlotMove> moves;
  for (uint32_t s = new_slots, h = 0; s < old_slots; s++)
    if (at[s] >= 0 && !victim[at[s]]) moves.push_back({s, holes.at(h++)});
  return moves;
}

}  // namespace engine::shared

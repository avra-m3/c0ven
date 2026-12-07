// The live device budget and the READY check, shared by the two Qwen models.
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "api/model.h"
#include "quant.h"
#include "ze/ze.h"

namespace engine::qwen_family {

inline uint64_t staging_bytes(uint64_t slot, uint64_t vision, bool upper_bound) {
  const uint64_t prompt = slot ? 2 * slot + QUANT_FILE_PAD : 0;
  if (slot < vision) return prompt + 2 * vision;
  // A round of cache placement can leave the slot just too small to hold the vision weights.
  return upper_bound && vision ? std::max(prompt, staging_bytes(vision - 1, vision, false)) : prompt;
}

class DeviceMemory {
 public:
  // The least room any of cards 0 .. ncards - 1 has for the expert cache.
  uint64_t expert_budget(const ze::Runtime &rt, uint32_t ncards, const Options &opt, LoadInfo &info, bool first) {
    const auto room = card_budgets(rt, ncards, opt, info, first);
    return *std::min_element(room.begin(), room.begin() + ncards);
  }

  // Each card's room for the expert cache. A cold retry's extra room comes off every card, as the largest any card
  // asked for. After a sleep, no card gets more than at the first load.
  std::array<uint64_t, kMaxCards> card_budgets(const ze::Runtime &rt, uint32_t ncards, const Options &opt,
                                               LoadInfo &info, bool first) {
    std::array<uint64_t, kMaxCards> limit{};
    uint64_t retry = 0;
    for (uint32_t c = 0; c < ncards; ++c) {
      const uint64_t total = rt.cards()[c].memory, used = rt.device_bytes(c);
      const uint64_t tracked = total > used ? total - used : 0;
      const uint64_t free = rt.device_free(c);
      const uint64_t holdback = first ? opt.reserve_bytes : growth_[c];
      std::fprintf(stderr, "engine: card %u before the expert cache: %llu B free, %llu B by capacity less tracked bytes\n",
                   c, (unsigned long long)free, (unsigned long long)tracked);
      if (free < holdback)
        throw std::runtime_error("device memory reserve: card " + std::to_string(c) + " has " + std::to_string(free) +
                                 " B free before the expert cache, needs " + std::to_string(holdback) + " B");
      info.expert_budget[c] = tracked > opt.reserve_bytes ? tracked - opt.reserve_bytes : 0;
      limit[c] = free - holdback;
      retry = std::max(retry, opt.expert_retry_bytes[c]);
    }
    for (uint32_t c = 0; c < ncards; ++c) {
      if (first) cold_budget_[c] = limit[c] > retry ? limit[c] - retry : 0;
      limit[c] = std::min(limit[c], cold_budget_[c]);
    }
    return limit;
  }

  void before_record(const ze::Runtime &rt, uint32_t ncards) {
    growth_.fill(0);
    for (uint32_t c = 0; c < ncards; ++c) before_[c] = rt.device_free(c);
  }

  void sample_growth(const ze::Runtime &rt, uint32_t ncards) {
    for (uint32_t c = 0; c < ncards; ++c) {
      const uint64_t free = rt.device_free(c);
      if (free < before_[c]) growth_[c] = std::max(growth_[c], before_[c] - free);
    }
  }

  void check_ready(ze::Runtime &rt, uint32_t ncards, uint64_t shared_block) const {
    std::array<uint64_t, kMaxCards> extra{};
    std::string shortfall;
    for (uint32_t c = 0; c < ncards; ++c) {
      const uint64_t free = rt.device_free(c), need = growth_[c];
      std::fprintf(stderr, "engine: card %u before READY: %llu B free, %llu B required by sampled startup growth\n", c,
                   (unsigned long long)free, (unsigned long long)need);
      if (free && free >= need) continue;
      const uint64_t block = shared_block ? shared_block : rt.vm_block(c);
      if (!block) throw std::runtime_error("card " + std::to_string(c) + ": no device memory allocation granularity");
      const uint64_t missing = need > free ? need - free : block;
      // Leave one driver allocation unit past the shortfall so rounding cannot give those bytes back to the cache.
      extra[c] = ((missing - 1) / block + 2) * block;
      if (!shortfall.empty()) shortfall += "; ";
      shortfall += "card " + std::to_string(c) + " has " + std::to_string(free) + " B free, needs " +
                   (need ? std::to_string(need) + " B" : "free device memory");
    }
    if (!shortfall.empty()) throw DeviceReserveShortfall("device memory reserve: " + shortfall, extra);
  }

 private:
  std::array<uint64_t, kMaxCards> cold_budget_{};
  std::array<uint64_t, kMaxCards> before_{}, growth_{};
};

}  // namespace engine::qwen_family

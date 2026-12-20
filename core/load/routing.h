// Routing counts and the initial expert cache order.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace engine {

// A prompt token's weight in the swap counts against a written token's 1: there are many, and decode is what the
// cache serves.
inline constexpr float kPromptRouting = 0.05f;

// Both spans cover the same [layer][expert] entries.
inline void add_prompt_routing(std::span<float> use, std::span<const uint32_t> counts) {
  for (std::size_t i = 0; i < counts.size(); i++) use[i] += kPromptRouting * (float)counts[i];
}

// The n experts the profile routes to most (ties to the lower id), or the first n without one.
template <class Count>
std::vector<uint32_t> expert_order(uint32_t experts, uint64_t n, uint32_t layer, std::span<const Count> profile) {
  std::vector<uint32_t> order(experts);
  for (uint32_t e = 0; e < experts; e++) order[e] = e;
  if (!profile.empty())
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return profile[layer * experts + a] > profile[layer * experts + b];
    });
  std::sort(order.begin(), order.begin() + n);  // slots in id order
  return order;
}

}  // namespace engine

// Routing counts and the initial expert cache order.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace engine {

// A prompt token's weight in the swap counts against a written token's 1: there are many, and decode is what the
// cache serves.
inline constexpr float kPromptRouting = 0.05f;

// Both spans cover the same [layer][expert] entries.
inline void add_prompt_routing(std::span<float> use, std::span<const uint32_t> counts) {
  if (use.size() != counts.size()) throw std::invalid_argument("routing table size mismatch");
  for (std::size_t i = 0; i < counts.size(); i++) use[i] += kPromptRouting * (float)counts[i];
}

// Returns all `experts` ordered for tiered placement: the top min(n, experts) experts by profile count
// (ties to the lower id, or the first min(n, experts) without a profile) sorted in id order for GPU cache slots,
// followed by the remaining experts in descending profile order.
template <class Count>
std::vector<uint32_t> expert_order(uint32_t experts, uint64_t n, std::span<const Count> profile) {
  std::vector<uint32_t> order(experts);
  for (uint32_t e = 0; e < experts; e++) order[e] = e;
  if (!profile.empty()) {
    if (profile.size() != experts) throw std::out_of_range("routing counts do not match bank width");
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return profile[a] > profile[b];
    });
  }
  const std::size_t cached = std::min<std::size_t>(n, experts);
  std::sort(order.begin(), order.begin() + cached);  // slots in id order
  return order;
}

template <class Count>
std::vector<uint32_t> expert_order(uint32_t experts, uint64_t n, uint32_t layer, std::span<const Count> profile) {
  if (!profile.empty()) {
    const std::size_t base = std::size_t(layer) * experts;
    if (base > profile.size() || profile.size() - base < experts)
      throw std::out_of_range("routing profile shorter than layer expert table");
    profile = profile.subspan(base, experts);
  }
  return expert_order(experts, n, profile);
}

}  // namespace engine

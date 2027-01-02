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

// Keep priority independent of the cache size. Sorting the resident prefix by ID loses
// the relative priority of experts that may spill on a smaller placement.
template <class Count>
std::vector<uint32_t> expert_priority(uint32_t experts, std::span<const Count> profile) {
  std::vector<uint32_t> order(experts);
  for (uint32_t e = 0; e < experts; e++) order[e] = e;
  if (!profile.empty()) {
    if (profile.size() != experts) throw std::out_of_range("routing counts do not match bank width");
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return profile[a] > profile[b];
    });
  }
  return order;
}

// GPU slots run in ID order. The remaining host and disk entries keep their priority.
inline std::vector<uint32_t> expert_slots(std::vector<uint32_t> order, uint64_t n) {
  const std::size_t cached = std::min<std::size_t>(n, order.size());
  std::sort(order.begin(), order.begin() + cached);  // slots in id order
  return order;
}

template <class Count>
std::vector<uint32_t> expert_order(uint32_t experts, uint64_t n, std::span<const Count> profile) {
  return expert_slots(expert_priority(experts, profile), n);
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

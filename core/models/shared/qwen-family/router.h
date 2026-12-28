// Bounds shared by the target and MTP expert maps.
#pragma once

#include <cstdint>
#include <string>

namespace engine::qwen_family {

// The slot and staging maps together use two 32-bit entries per expert per layer.
inline std::string router_mismatch(uint32_t experts, uint32_t used, uint32_t layers) {
  if (experts < used)
    return "expert_count is " + std::to_string(experts) + ", below expert_used_count " + std::to_string(used);
  if ((uint64_t)layers * experts > UINT32_MAX / (2 * sizeof(uint32_t)))
    return "expert_count is too large for the slot and staging maps";
  return {};
}

}  // namespace engine::qwen_family

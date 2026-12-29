// One SwiGLU expert: device field runs, rank-major host matrices, or a cold row-major disk lease.
#pragma once

#include "models/shared/qwen-family/expert_load.h"
#include "models/shared/reshard.h"

namespace engine::qwen_family {

// cache is empty for a host view. Otherwise it contains one base per rank, already advanced to the slot.
// Never use the file pointers in the descriptor to reconstruct a resident matrix.
struct ExpertSource {
  const HostLayer &layer;
  std::span<const shared::Region> cache;
  ExpertWeights host;
};

void reshard_expert(shared::Transfer &copy, const ExpertSource &src, const HostLayer &dst,
                    std::span<const shared::Region> cache, uint8_t *arena);

}  // namespace engine::qwen_family

#include "models/nemochonk/placement.h"

#include <stdexcept>

#include "load/routing.h"
#include "models/nemochonk/router.h"

namespace engine::nemochonk {

void apply_placement(std::vector<LayerPlan> &plan, std::span<const uint32_t> counts, int32_t limit) {
  constexpr uint32_t layers = 28, experts = Router::experts;
  if (limit > int32_t(experts)) throw std::invalid_argument("Nano has only 512 experts per layer");
  if (plan.size() != layers || counts.size() != layers * experts)
    throw std::invalid_argument("expected 28 Nano placement rows and 512 counts per row");
  std::vector<float> use(counts.size());
  add_prompt_routing(use, counts);
  for (uint32_t i = 0; i < layers; ++i) {
    auto &p = plan[i];
    if (uint64_t(p.gpu) + p.host + p.disk != experts || (i && p.layer <= plan[i - 1].layer))
      throw std::invalid_argument("invalid Nano placement row " + std::to_string(i));
    // A direct ABI caller can lower the plan's cap, but cannot enlarge its host arena.
    if (limit >= 0 && p.gpu > uint32_t(limit)) {
      p.disk += p.gpu - uint32_t(limit);
      p.gpu = uint32_t(limit);
    }
    p.order = expert_order<float>(experts, p.gpu, i, use);
  }
}

}  // namespace engine::nemochonk

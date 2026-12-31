// A resident Nano source uses checkpoint names and bank identities, not physical stage numbers.
#pragma once

#include "models/nemochonk/residency.h"
#include "models/shared/drain.h"

namespace engine::nemochonk {

struct ResidentView {
  Residency &weights;
  std::array<ze::List *, 2> up{};
};

struct Rebind {
  shared::Drain &drain;
  std::span<ResidentView> sources;
  ze::Runtime &rt;
  ResidentView target;
  const shared::Recycle &reuse;
  std::array<std::unique_ptr<ze::List>, 2> uploads{};

  Rebind(shared::Drain &guard, std::span<ResidentView> old, ze::Runtime &runtime, Residency &weights,
         const shared::Recycle &pieces);
  uint8_t *piece();
  void trunk(const std::string &name, const Weight &weight, const std::array<uint8_t *, 2> &dest);
  void bank(uint32_t i);
  void draft();

 private:
  void copy(const ResidentView &from, const ResidentView &to, uint32_t i, bool reverse);
};

std::vector<SplitTensor> split_resident(const Weights &w);

// Packed W1 rows and W2 column runs. Every code keeps the corresponding E8M0 byte.
void move_mxfp4(shared::Transfer &copy, ExpertPartition from, std::span<const shared::Region> input,
                ExpertPartition to, std::span<const shared::Region> output);

}  // namespace engine::nemochonk

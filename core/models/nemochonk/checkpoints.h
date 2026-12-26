// Nano checkpoints use the shared HugeTLB + pinned checkpoint slab (ADR-0093, ADR-0107).
#pragma once

#include "models/shared/checkpoints.h"

namespace engine::nemochonk {

struct Checkpoints {
  HostPool &pool;
  uint64_t budget, fallback;
  uint8_t *bounce = nullptr;

  void report(LoadInfo &info) const { slab().report(info); }

  void allocate(auto &rt, LoadInfo &info, uint32_t count, uint64_t bytes, std::vector<uint8_t *> &out) {
    auto s = slab();
    try {
      s.allocate(rt, info, count, bytes, out);
      bounce = s.bounce;
    } catch (...) {
      bounce = s.bounce;
      throw;
    }
  }

  void release(auto &rt, LoadInfo &info, std::vector<uint8_t *> &ptrs) {
    auto s = slab();
    s.release(rt, info, ptrs);
    bounce = s.bounce;
  }

 private:
  shared::CheckpointSlab slab() const { return {&pool, budget, fallback, bounce, 0}; }
};

}  // namespace engine::nemochonk

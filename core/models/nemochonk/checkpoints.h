// Nano checkpoints use the shared HugeTLB + pinned checkpoint slab (ADR-0093, ADR-0107).
#pragma once

#include "models/shared/checkpoints.h"

namespace engine::nemochonk {

struct Checkpoints {
  HostPool &pool;
  uint64_t budget;
  uint64_t fallback;
  uint8_t *bounce = nullptr;

  Checkpoints(HostPool &pool, uint64_t budget, uint64_t fallback) : pool(pool), budget(budget), fallback(fallback) {}

  template <class Rt>
  void allocate(Rt &rt, LoadInfo &info, uint32_t count, uint64_t bytes, std::vector<uint8_t *> &out) {
    try {
      slab_.allocate(rt, &pool, budget, fallback, info, count, bytes, out);
      bounce = slab_.bounce();
    } catch (...) {
      bounce = slab_.bounce();
      throw;
    }
  }

  template <class Rt>
  void release(Rt &rt, LoadInfo &info, std::vector<uint8_t *> &ptrs) {
    slab_.release(rt, &pool, info, ptrs);
    bounce = slab_.bounce();
  }

 private:
  shared::CheckpointSlab slab_;
};

}  // namespace engine::nemochonk

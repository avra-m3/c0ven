// Nano checkpoints use a single pinned transfer buffer for a HugeTLB slab (ADR-0093).
#pragma once

#include "api/model.h"
#include "models/shared/quant_ops.h"
#include "util/host_pool.h"

namespace engine::nemochonk {

struct Checkpoints {
  HostPool &pool;
  uint64_t budget, fallback;
  uint8_t *bounce = nullptr;

  void allocate(auto &rt, LoadInfo &info, uint32_t count, uint64_t bytes, std::vector<uint8_t *> &out) {
    out.assign(count, nullptr);
    if (!count) return;
    const auto total = count * model_ops::align256(bytes);
    auto *slab = pool.alloc_slab(HostPoolTag::checkpoints, total, budget);
    if (!slab && budget) pool.check_fallback(HostPoolTag::checkpoints, total, fallback);
    try {
      if (slab) bounce = static_cast<uint8_t *>(rt.alloc_host(bytes));
      for (auto &p : out) p = slab ? slab->carve(bytes) : static_cast<uint8_t *>(rt.alloc_host(bytes));
    } catch (...) {
      release(rt, info, out);
      throw;
    }
    info.checkpoint_huge_bytes = pool.payload_bytes(HostPoolTag::checkpoints);
  }

  void release(auto &rt, LoadInfo &info, std::vector<uint8_t *> &ptrs) {
    if (pool.slab(HostPoolTag::checkpoints)) {
      pool.release_slab(HostPoolTag::checkpoints);
      if (bounce) rt.free(bounce);
      bounce = nullptr;
    } else {
      for (auto *p : ptrs)
        if (p) rt.free(p);
    }
    ptrs.clear();
    info.checkpoint_huge_bytes = 0;
  }
};

}  // namespace engine::nemochonk

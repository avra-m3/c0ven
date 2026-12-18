// One shortcut MoE. The two residuals straddle the mixer; the output precedes its FFN writer.
#pragma once

#include <memory>

#include "models/nemochonk/router.h"

namespace engine::nemochonk {

struct Routes {
  const int32_t *ids;
  const float *weights;
};

struct MoeTimes {
  uint32_t gpu = 0, host = 0, disk = 0;
  uint64_t disk_bytes = 0;
  // gpu_ms covers expert products including staged batches. Overlap uses the submitted
  // list's wall interval (including waits), intersected with reads and CPU work or copies.
  double gpu_ms = 0, cpu_ms = 0, read_ms = 0, wait_ms = 0, overlap_ms = 0, join_ms = 0, wall_ms = 0;
  double read_overlap_ms = 0;
  // Prompt transfers count distinct experts, while gpu/host/disk count routed ranks.
  uint32_t staged_host = 0, staged_disk = 0, stage_batches = 0;
  uint64_t copy_bytes = 0;
  // Copy intervals include submission through completion. stage_wait_ms is device time
  // waiting for staged events, distinct from the host's wait_ms for disk leases.
  double copy_ms = 0, read_copy_overlap_ms = 0, stage_wait_ms = 0, staged_gpu_ms = 0;
};

class Moe {
 public:
  Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads);
  ~Moe();

  // Synchronous. Inputs and outputs are device BF16. forced, if supplied, holds host
  // [rows,10] pairs. Otherwise use the shortcut gate. selected stays valid until the next run.
  // Set prompt for a one-row prompt. Multiple rows always use the GPU prompt path.
  MoeTimes run(uint32_t layer, uint32_t rows, const uint16_t *pre, const uint16_t *post,
               uint16_t *routed, uint16_t *output, const Routes *forced, bool prompt = false);
  Router::Selection selected() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk

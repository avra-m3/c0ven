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
  double gpu_ms = 0, cpu_ms = 0, read_ms = 0, wait_ms = 0, overlap_ms = 0, join_ms = 0, wall_ms = 0;
  double read_overlap_ms = 0;
};

class Moe {
 public:
  Moe(ze::Runtime &rt, Router router, Residency &weights, uint32_t capacity, unsigned threads);
  ~Moe();

  // Synchronous. Inputs and outputs are device BF16. forced, if supplied, holds host
  // [rows,10] pairs. Otherwise use the shortcut gate. selected stays valid until the next run.
  MoeTimes run(uint32_t layer, uint32_t rows, const uint16_t *pre, const uint16_t *post,
               uint16_t *routed, uint16_t *output, const Routes *forced);
  Router::Selection selected() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk

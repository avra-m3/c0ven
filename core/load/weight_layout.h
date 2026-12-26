// Host weight layout selection, sizing, packing, and unpacking (ADR-0108).
#pragma once

#include <cstdint>
#include <vector>

#include "../../shared/weight_layout.h"
#include "load/runs.h"
#include "ze/arch.h"

namespace engine {

enum class WeightLayout : uint32_t {
  row_major = WL_ROW_MAJOR,
  quant_runs = WL_QUANT_RUNS,
  quant_file = WL_QUANT_FILE,
  vnni_8x16 = WL_VNNI_8x16,
};

enum class WeightRole {
  dense,
  cached_expert,
  streamed_expert,
  embedding,
};

// Preferred device layout for a weight tensor on the given architecture.
// Phase 3 preserves existing layouts across all architectures pending GPU-measured tuning.
WeightLayout preferred_weight_layout(const ze::ArchProfile &arch, uint32_t type, WeightRole role);

// Bytes required to store a [rows][cols] tensor of `type` in `layout`.
uint64_t packed_weight_bytes(WeightLayout layout, uint32_t type, uint64_t rows, uint64_t cols);

// Packs gathered row/column slices into `dst` (sized via packed_weight_bytes).
void pack_weight(WeightLayout layout, uint32_t type, const std::vector<SliceSpec> &specs, uint64_t rows, uint64_t cols,
                 uint8_t *dst);

// Unpacks a [rows][cols] matrix from `layout` back into row-major file order in `dst`.
void unpack_weight(WeightLayout layout, uint32_t type, const uint8_t *src, uint64_t rows, uint64_t cols,
                   uint8_t *dst);

}  // namespace engine

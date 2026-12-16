// The prompt indexer's recorded launches. A schedule fixes both the kernel and its grid.
#pragma once

#include <cstdint>

namespace engine::qwen4::detail {

enum class IndexTile : uint32_t { stock, small, large };

struct IndexLaunch {
  const char *entry;
  uint32_t blocks, rows, local;
};

constexpr IndexLaunch index_launch(IndexTile tile) {
  if (tile == IndexTile::small) return {"p_idx_score_xmx_small", 32, 8, 32};
  if (tile == IndexTile::large) return {"p_idx_score_xmx_large", 256, 16, 128};
  return {"p_idx_score_xmx", 128, 16, 64};
}

inline constexpr uint32_t kIndexStart = 255000, kIndexStop = 385024;

// The grid spans capacity even when the run ends earlier. Each bucket needs at most one extra list.
constexpr IndexTile full_index_tile(bool b60_pair, uint32_t capacity, uint32_t rows) {
  if (!b60_pair || capacity < kIndexStart || capacity > 1048576 || rows < 64 || rows > 4352) return IndexTile::stock;
  const uint32_t cutoff = 262144 + 8192 * ((640 + rows - 1) / rows);
  return capacity <= cutoff ? IndexTile::small : IndexTile::large;
}

constexpr IndexTile index_tile(bool b60_pair, uint32_t capacity, uint32_t end, uint32_t rows, uint32_t bucket,
                               uint32_t runs) {
  if (runs != 1 || rows != bucket || end < kIndexStart || end >= kIndexStop || end > capacity) return IndexTile::stock;
  return full_index_tile(b60_pair, capacity, rows);
}

constexpr uint32_t prompt_key(uint32_t bucket, uint32_t runs, IndexTile tile) {
  return (static_cast<uint32_t>(tile) << 24) | (runs << 16) | bucket;
}

}  // namespace engine::qwen4::detail

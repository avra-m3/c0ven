// The prompt indexer's recorded launches share a grid but visit it in different orders.
#pragma once

#include <cstdint>

namespace engine::qwen4::detail {

enum class IndexTile : uint32_t { stock, banded };

struct IndexLaunch {
  const char *entry;
  uint32_t blocks, rows, local;
};

constexpr IndexLaunch index_launch(IndexTile tile) {
  return {tile == IndexTile::banded ? "p_idx_score_xmx_banded" : "p_idx_score_xmx", 128, 16, 64};
}

inline constexpr uint32_t kIndexStart = 8192;

constexpr IndexTile full_index_tile(bool b60_pair, uint32_t capacity, uint32_t rows) {
  if (!b60_pair || capacity < kIndexStart || capacity > 1048576 || rows < 64 || rows > 4352) return IndexTile::stock;
  return IndexTile::banded;
}

constexpr IndexTile index_tile(bool b60_pair, uint32_t capacity, uint32_t end, uint32_t rows, uint32_t bucket,
                               uint32_t runs) {
  if (runs != 1 || rows != bucket || end < kIndexStart || end > capacity) return IndexTile::stock;
  return full_index_tile(b60_pair, capacity, rows);
}

constexpr uint32_t prompt_key(uint32_t bucket, uint32_t runs, IndexTile tile) {
  return (static_cast<uint32_t>(tile) << 24) | (runs << 16) | bucket;
}

}  // namespace engine::qwen4::detail

// Ordered row and byte-column gathers from a row-major weight or expert plane.
#pragma once

#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::split {

using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;  // (start, count)

// The ranges may repeat or overlap. Each boundary must be a multiple of unit.
inline uint64_t checked_count(const Ranges &ranges, uint64_t limit, uint64_t unit = 1) {
  uint64_t total = 0;
  for (auto [start, count] : ranges) {
    if (!unit || start > limit || count > limit - start || start % unit || count % unit || count > UINT64_MAX - total)
      throw std::invalid_argument("invalid weight split range");
    total += count;
  }
  return total;
}

// Empty columns select the full row. Columns and alignment are in bytes.
inline uint64_t gather_bytes(uint64_t src_bytes, uint64_t row_bytes, const Ranges &rows,
                             const Ranges &cols = {}, uint64_t alignment = 1) {
  if (!row_bytes || src_bytes % row_bytes || !alignment || row_bytes % alignment)
    throw std::invalid_argument("invalid weight row size");
  const auto n = checked_count(rows, src_bytes / row_bytes);
  const auto width = cols.empty() ? row_bytes : checked_count(cols, row_bytes, alignment);
  if (n && width > UINT64_MAX / n) throw std::overflow_error("weight split too large");
  return n * width;
}

// dst has exactly gather_bytes bytes and does not overlap src.
inline void gather(std::span<uint8_t> dst, std::span<const uint8_t> src, uint64_t row_bytes,
                   const Ranges &rows, const Ranges &cols = {}, uint64_t alignment = 1) {
  if (dst.size() != gather_bytes(src.size(), row_bytes, rows, cols, alignment))
    throw std::invalid_argument("wrong weight split destination size");
  if (dst.empty()) return;
  auto *out = dst.data();
  for (auto [start, count] : rows) {
    if (cols.empty()) {
      std::memcpy(out, src.data() + start * row_bytes, count * row_bytes);
      out += count * row_bytes;
    } else {
      for (uint64_t r = start; r < start + count; ++r)
        for (auto [offset, bytes] : cols) {
          std::memcpy(out, src.data() + r * row_bytes + offset, bytes);
          out += bytes;
        }
    }
  }
}

}  // namespace engine::split

// Lossless split/merge of resident byte planes. The staging allocation lives only for a drain.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <vector>

#include "load/weight_layout.h"

namespace engine::ze {
class List;
}

namespace engine::shared {

struct Region {
  ze::List *list;  // null for CPU memory; otherwise a drained immediate list on the owner
  uint8_t *data;
  Region(ze::List *owner, const void *p) : list(owner), data(static_cast<uint8_t *>(const_cast<void *>(p))) {}
  Region at(size_t offset) const { return {list, data + offset}; }
};

// A rank packs the same contiguous run of each row. Width is in bytes.
struct Stripe {
  Region region;
  size_t width;
};

struct MatrixShard {
  Region region;
  uint32_t rows, cols;
  WeightLayout layout;
};

class Transfer {
 public:
  static constexpr size_t staging = 8u << 20;
  // Borrow an idle whole USM allocation for peer writes. Never export a remappable weight bank.
  void exchange(ze::List &owner, void *scratch);
  // Copy rows into a distinct destination. Pitches and width count bytes; the source
  // must be resident through the final row, including the gaps inside the region.
  void copy(Region dst, Region src, size_t width, size_t rows = 1, size_t dst_pitch = 0, size_t src_pitch = 0);
  // Read [first,first+width) from each row of the concatenated stripes. Supports 1 or 2 sources.
  void stripes(Region dst, std::span<const Stripe> src, size_t first, size_t width, size_t rows);
  // Split each of repeats equal runs of rows or columns. first is local to one run, in elements.
  // Each quantized field moves independently: never decode a value or round a scale.
  void matrix(uint32_t type, MatrixShard dst, std::span<const MatrixShard> src, uint32_t first,
              bool columns = false, uint32_t repeats = 1);
  // A changed slot layout can need many short stripes per rank. Bring each device slot
  // across once and cut it on the host when both sides fit the existing bounce buffer.
  using Slots = std::span<const Region>;
  using Sizes = std::array<size_t, 2>;
  void repack(Slots src, Sizes from, Slots dst, Sizes to, const std::function<void(Slots, Slots)> &cut);
  uint64_t direct_bytes() const { return direct_; }
  uint64_t peer_bytes() const { return peer_; }
  uint64_t bounced_bytes() const { return bounced_; }
  size_t staged() const { return buffer_.size(); }

 private:
  friend class Drain;
  // Populated only when a retiring physical mapping has yielded space to its replacement.
  std::map<uintptr_t, std::span<uint8_t>> parked_;
  std::vector<uint8_t> buffer_;
  struct Exchange {
    ze::List *owner;
    void *data;
    size_t bytes;
  };
  std::vector<Exchange> exchanges_;
  bool peer(Region dst, Region src, size_t bytes);
  uint64_t direct_ = 0, bounced_ = 0, peer_ = 0;
};

// A maximal contiguous run in both orders, for KV and for the single owner of each page's index keys.
struct PageRun {
  uint32_t from, to, count;
};
std::vector<PageRun> page_runs(std::span<const uint32_t> mapping, uint32_t old_width = 1,
                               uint32_t new_width = 1, uint32_t source = 0, uint32_t target = 0);

}  // namespace engine::shared

// The checkpoint is immutable. An expert evicted to disk needs no write, and every tier can reload by span.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "load/backing.h"
#include "load/direct.h"

namespace engine::shared {

enum class ExpertTier : uint8_t { gpu, host, disk };

struct TierCounts {
  uint32_t gpu, host, disk;

  void validate(uint32_t experts) const;
  // rank in the layer's hottest-first order
  ExpertTier at(uint32_t rank) const;
};

// Bounded O_DIRECT staging. Decode, prompt and load share the foreground ring. The movement
// workers have their own slots so a full decode batch cannot deadlock against promotion.
class ExpertResidency {
 public:
  ExpertResidency(const std::vector<std::string> &files, size_t foreground, size_t background,
                  uint64_t slot_bytes, DiskBacking::Unpack unpack = nullptr, unsigned threads = DirectReader::kThreads,
                  DirectReader::Handles handles = {});
  DirectReader &reader() { return reader_; }
  DiskBacking &backing() { return foreground_; }
  const DiskBacking &backing() const { return foreground_; }
  // The previous round may still serve CPU misses from its pieces. At most two rounds coexist.
  uint8_t *scratch(uint64_t need);
  DiskBacking &promotions() { return background_; }
  DiskBacking::Lease promote(std::span<const DiskSpan> reads) { return background_.acquire(reads); }

 private:
  DirectReader reader_;
  DiskBacking foreground_, background_;
  uint64_t stride_;
  std::vector<AlignedBuffer> pieces_;
};

}  // namespace engine::shared

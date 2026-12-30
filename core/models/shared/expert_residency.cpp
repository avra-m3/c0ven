#include "models/shared/expert_residency.h"

#include <stdexcept>

namespace engine::shared {

void TierCounts::validate(uint32_t experts) const {
  if (uint64_t(gpu) + host + disk != experts) throw std::invalid_argument("invalid expert tier counts");
}

ExpertTier TierCounts::at(uint32_t rank) const {
  if (rank < gpu) return ExpertTier::gpu;
  rank -= gpu;
  if (rank < host) return ExpertTier::host;
  if (rank - host >= disk) throw std::out_of_range("expert rank outside tier counts");
  return ExpertTier::disk;
}

ExpertResidency::ExpertResidency(const std::vector<std::string> &files, size_t foreground, size_t background,
                                 uint64_t slot_bytes, DiskBacking::Unpack unpack, unsigned threads, DirectReader::Handles handles)
    : reader_(files, threads, std::move(handles)),
      foreground_(reader_, foreground, slot_bytes, unpack, DiskBacking::Reuse::immutable),
      background_(reader_, background, slot_bytes, unpack), stride_(slot_bytes) {}

uint8_t *ExpertResidency::scratch(uint64_t need) {
  if (need > stride_ || pieces_.size() >= 128) throw std::logic_error("expert swap scratch exhausted");
  return pieces_.emplace_back(aligned_buffer(stride_)).get();
}

}  // namespace engine::shared

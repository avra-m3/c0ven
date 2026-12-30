// Nano's DFlash 2 readout taps and device passes. The target owns the embeddings and output projection.
#pragma once

#include <memory>
#include <string_view>

#include "models/shared/dflash_drafter.h"

namespace engine::shared {
class Drain;
}  // namespace engine::shared

namespace engine::ze {
class Runtime;
class Library;
class List;
}  // namespace engine::ze

namespace engine::nemochonk {

class PeerBuffers;

class Residency;

class Dflash final : public shared::DflashPasses {
 public:
  Dflash(ze::Runtime &rt, ze::Library &lib, const Residency &weights, const Options &options,
         std::string_view pattern, uint32_t embd, uint32_t vocab, Dflash *old = nullptr,
         shared::Drain *drain = nullptr);
  ~Dflash() override;
  void peer_buffers(PeerBuffers &buffers);
  std::span<const uint32_t> taps() const;
  uint32_t window() const;
  std::vector<TraceRow> trace(uint32_t card) const;

  // Record at each normalized mixer input and at the final readout. row0 counts from the start of the target pass.
  void capture(ze::List &q, uint32_t card, uint32_t layer, const uint16_t *normalized, uint32_t rows, uint32_t row0);
  void release_device();
  void reload_device();

  void df_start(uint32_t slot, uint32_t first) override;
  shared::DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                    std::span<const shared::DfBlock> blocks) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::nemochonk

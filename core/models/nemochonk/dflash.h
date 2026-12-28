// Nano's DFlash 2 readout taps and device passes. The target owns the embeddings and output projection.
#pragma once

#include <array>
#include <memory>

#include "models/shared/dflash_drafter.h"

namespace engine::ze {
class Runtime;
class Library;
class List;
}  // namespace engine::ze

namespace engine::nemochonk {

class Residency;

class Dflash final : public shared::DflashPasses {
 public:
  static constexpr std::array<uint32_t, 5> taps{5, 21, 39, 57, 72};
  static constexpr uint32_t window = 2048;

  static uint64_t device_bytes(uint32_t cards, uint32_t slots, uint32_t prompt_chunk);

  Dflash(ze::Runtime &rt, ze::Library &lib, const Residency &weights, const Options &options);
  ~Dflash() override;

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

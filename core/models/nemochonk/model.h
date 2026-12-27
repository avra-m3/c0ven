// Nano text execution through the engine's model interface.
#pragma once

#include "api/model.h"
#include "models/nemochonk/weights.h"

namespace engine::nemochonk {
// Shifted-pair operations shared by the serving drafter and the offline checks.
struct NativeDraft {
  virtual ~NativeDraft() = default;
  virtual bool drafting() const = 0;
  virtual uint32_t draft_end(uint32_t slot) = 0;  // exclusive mapped context limit
  virtual std::vector<std::vector<Candidate>> mtp_catchup(const StepIn *rows, uint32_t n,
                                                          const std::vector<uint32_t> &keep, const uint32_t *from) = 0;
  virtual std::vector<Candidate> mtp_draft(uint32_t slot, uint32_t pos, int32_t token, uint32_t src) = 0;
  virtual std::vector<std::vector<Candidate>> mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *src) = 0;
  virtual std::vector<std::vector<Candidate>> mtp_catchup_prompt(const StepIn *rows, uint32_t n, uint32_t end,
                                                                 const std::vector<uint32_t> &keep) = 0;
  virtual void draft_start(uint32_t slot, uint32_t first) = 0;
};
// The model's native MTP hooks; throws std::bad_cast for a model that is not Nano.
NativeDraft &native_draft(Model &model);

// The loader's target architecture and the parameters read by the forward pass.
bool matches_model(const SafetensorsSource &source);
// Number of cards from card zero to use, or throw for an unsupported limit or draft placement.
uint32_t active_cards(uint32_t limit, uint32_t visible, bool draft);
// Per-card bytes available for target experts. Allocated includes the current cache.
uint64_t expert_budget(uint64_t total, uint64_t allocated, uint64_t cached, uint64_t reserve);
std::unique_ptr<Model> open_gguf(const std::string &path, const Options &opt);
std::unique_ptr<Model> open(const SafetensorsSource &source, const Options &opt);

// Offline target verification on two cards. Requires the draft placement and its
// eight snapshot rows. Map pages after each reset, including a private final
// prefix page. Call step(window=true), commit_runs and then mtp_catchup with
// the actual shifted tokens. Only the last committed row per slot may predict.
std::unique_ptr<Model> open_verifier(const SafetensorsSource &source, const Options &opt);
// Offline readback of committed K/V replicas and striped index keys, without page slack.
std::vector<uint8_t> target_cells(Model &model, uint32_t slot);
// Read the last two-card target or draft decode after its fences, before a later pass reuses its logits.
struct DecodeReadback {
  std::vector<float> logits;
  bool replayed;
};
DecodeReadback decode_readback(Model &model);
// Valid shifted pairs only, excluding provisional feedback and page slack.
std::vector<uint8_t> draft_cells(Model &model, uint32_t slot);

// Offline replay only. Host BF16 target residuals [rows,3,3072] and rows+1 token IDs
// start at position zero. Write products under NANO_TRACE_DIR. Return one list per
// prediction, in order. Reject a context too short for the whole three-step chain.
std::vector<std::vector<Candidate>> replay_draft(const SafetensorsSource &source, const Options &opt,
                                                 const uint16_t *residual, const int32_t *tokens, uint32_t rows);
// Same replay on a verifier's mapped slot zero. Overwrites its draft pages.
// Return both replicas and the index through the first prediction in cells.
std::vector<std::vector<Candidate>> replay_draft(Model &model, const uint16_t *residual, const int32_t *tokens,
                                                 uint32_t rows, std::vector<uint8_t> &cells);
}

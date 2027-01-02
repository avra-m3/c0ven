// Shared MTP catch-up and chained proposal driver (ADR-0085, ADR-0107).
// Models supply device passes via MtpPasses and configure prompt/context bounds via MtpPolicy.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "api/drafter.h"

namespace engine::shared {

inline constexpr uint32_t kDraftMaxLayer = 3, kDraftMaxCap = STEP_MAX_RUN - 1;

using MtpScores = std::vector<std::vector<Candidate>>;

// A split prompt copies only the last STEP_MAX_RUN residuals of each run to its peer.
void check_mtp_prompt_rows(const PromptPlan *prompt, const StepIn *rows, uint32_t n, const uint32_t *from);

struct MtpPolicy {
  uint32_t default_tokens = kDraftMaxLayer;
  uint32_t max_tokens = kDraftMaxCap;
  uint32_t max_rows = STEP_MAX_ROWS;
  uint32_t max_run = STEP_MAX_RUN;
  // Extra positions reserved past a chained draft position (1 preserves Qwen's pos+2 < end rule; 0 for Nano).
  uint32_t chain_reserve = 1;
  // Prompt passes already populated non-terminal pairs; catch-up sends only the terminal row per run, so run.n
  // may exceed max_run while total catch-up rows remain bounded by max_rows.
  bool prompt_terminal_only = false;
  // Clamp the global max_ctx_ bound by MtpPasses::mtp_end(slot) (can only reduce, never extend max_ctx_).
  bool use_slot_end = false;
};

// Target operations an MTP provider holds after binding.
class MtpPasses {
 public:
  virtual ~MtpPasses() = default;
  virtual void mtp_start(uint32_t slot, uint32_t first) = 0;
  virtual MtpScores mtp_target_rows(RowSource source, const StepIn *rows, uint32_t n,
                                    const std::vector<uint32_t> &keep, const uint32_t *from) = 0;
  virtual MtpScores mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *from) = 0;
  virtual uint32_t mtp_end(uint32_t /*slot*/) { return UINT32_MAX; }
};

class MtpDrafter final : public Drafter {
 public:
  MtpDrafter(MtpPasses &passes, uint32_t slots, uint32_t max_ctx, uint32_t vocab, MtpPolicy policy = {})
      : Drafter(slots, max_ctx, vocab), passes_(passes), policy_(policy) {
    if (policy_.max_tokens > kDraftMaxCap || policy_.default_tokens > policy_.max_tokens || policy_.max_rows == 0 ||
        policy_.max_rows > STEP_MAX_ROWS || policy_.max_run == 0 || policy_.max_run > STEP_MAX_RUN)
      throw std::invalid_argument("invalid MTP policy limits");
  }
  DraftInputs inputs() const override { return {true, true, true, {}}; }
  uint32_t default_tokens() const override { return policy_.default_tokens; }
  uint32_t max_tokens() const override { return policy_.max_tokens; }

 private:
  void reset_state(DraftSequence seq, uint32_t first) override { passes_.mtp_start(seq.slot, first); }

  std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler) override;

  MtpPasses &passes_;
  MtpPolicy policy_;
};

}  // namespace engine::shared

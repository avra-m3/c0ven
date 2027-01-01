// Shared DFlash 2 block drafter orchestration (ADR-0050, ADR-0085, ADR-0107).
// Models provide recorded device passes via DflashPasses and may eject by implementing engine::Drafter directly.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "api/drafter.h"
#include "api/model.h"

namespace engine::shared {

// Confirm only rows projected by the latest prompt pass. Both tables start with the total row count.
void check_df_suffixes(TargetRows view, std::span<const ConfirmedRun> runs, const PromptPlan *prompt,
                       const PromptPlan *packed);

// Append one suffix to packed[1..]. The header holds the total row count.
inline void df_pack_prompt(PromptPlan *packed, uint32_t index, PromptPlan run, uint32_t n, uint32_t window) {
  if (n > run.n || n > window) throw std::invalid_argument("DFlash prompt suffix outside run or window");
  packed[index + 1] = {n, run.pos0 + run.n - n, run.slot, packed->n};
  packed->n += n;
}

// Decode verifies in place. Packed prompt features have already reached the ring.
void df_context_plan(DraftPlan &plan, TargetRows view, std::span<const ConfirmedRun> runs,
                     const StepPlan &step, const PromptPlan *prompt, const PromptPlan *packed);

// Each card's block list waits on its context list. Submit every card before the first host wait.
// On failure cancel receives the submitted suffix of each list array, in card order.
template <class ContextList, class BlockList, class Cancel = std::nullptr_t>
void df_execute(uint32_t cards, uint32_t nctx, uint32_t nblockrows, ContextList &&context, BlockList &&block,
                Cancel &&cancel = nullptr) {
  if (cards > kMaxCards) throw std::invalid_argument("DFlash card count exceeds kMaxCards");
  using CtxPtr = std::remove_reference_t<decltype(context(0u))> *;
  using BlkPtr = std::remove_reference_t<decltype(block(0u))> *;
  std::array<CtxPtr, kMaxCards> ctx_lists{};
  std::array<BlkPtr, kMaxCards> blk_lists{};
  for (uint32_t c = 0; c < cards; c++) {
    if (nctx) ctx_lists[c] = &context(c);
    if (nblockrows) blk_lists[c] = &block(c);
  }
  uint32_t ctx_first = cards, blk_first = cards;
  try {
    for (uint32_t c = cards; c-- > 0;) {
      if (ctx_lists[c]) {
        ctx_lists[c]->execute();
        ctx_first = c;
      }
      if (blk_lists[c]) {
        blk_lists[c]->execute();
        blk_first = c;
      }
    }
    for (uint32_t c = 0; c < cards; c++) {
      if (blk_lists[c])
        blk_lists[c]->synchronize();
      else if (ctx_lists[c])
        ctx_lists[c]->synchronize();
    }
  } catch (...) {
    if constexpr (!std::is_same_v<Cancel, std::nullptr_t>)
      cancel(std::span(ctx_lists).subspan(ctx_first, cards - ctx_first),
             std::span(blk_lists).subspan(blk_first, cards - blk_first));
    throw;
  }
}

using DfCandidates = std::vector<std::vector<std::vector<Candidate>>>;

// A block starts at the sampled anchor; n includes the anchor and subsequent mask rows.
struct DfBlock {
  uint32_t slot, pos;
  int32_t token;
  uint32_t n;
};

// The first rank writes one projected row per mask. The runtime owns the pinned row buffer.
struct DflashSelector {
  uint32_t rank = 0, top_k = 0;
  std::vector<uint16_t> predecessor, successor;
  float *projected = nullptr;

  void rerank(uint32_t row, int32_t prev, std::vector<Candidate> &candidates) const;
};

// The bound lists and the lower bound of the slot's context ring.
class DflashPasses {
 public:
  DflashSelector selector;
  bool full_vocabulary = false;  // a mapped head keeps its probability floor (ADR-0091)
  virtual ~DflashPasses() = default;
  virtual void df_start(uint32_t slot, uint32_t first) = 0;
  virtual DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                    std::span<const DfBlock> blocks) = 0;
};

enum class DfFeature { layer_mean, attention_input };

class DflashDrafter final : public Drafter {
 public:
  DflashDrafter(DflashPasses &passes, uint32_t slots, uint32_t max_ctx, uint32_t vocab,
                std::span<const uint32_t> layers, DfFeature feature = DfFeature::layer_mean,
                double default_min_p = 0.5, uint32_t prompt_window = 0)
      : Drafter(slots, max_ctx, vocab),
        passes_(passes),
        layers_(layers),
        feature_(feature),
        default_min_p_(default_min_p),
        prompt_window_(prompt_window) {}
  DraftInputs inputs() const override {
    DraftInputs in{false, true, true};
    (feature_ == DfFeature::layer_mean ? in.layer_mean_bf16 : in.layer_attention_input_bf16) = layers_;
    return in;
  }
  bool proposes_from_history() const override { return true; }
  uint32_t prompt_window() const override { return prompt_window_; }
  uint32_t default_tokens() const override { return STEP_MAX_RUN - 1; }
  uint32_t max_tokens() const override { return STEP_MAX_RUN - 1; }
  bool adaptive_block_depth() const override { return true; }
  bool adaptive_stop() const override { return passes_.full_vocabulary && default_min_p_ == 0.5; }
  double default_min_p() const override { return default_min_p_; }

 private:
  void reset_state(DraftSequence seq, uint32_t first) override { passes_.df_start(seq.slot, first); }

  std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler) override;

  DflashPasses &passes_;
  std::span<const uint32_t> layers_;
  DfFeature feature_;
  double default_min_p_;
  uint32_t prompt_window_;
};

}  // namespace engine::shared

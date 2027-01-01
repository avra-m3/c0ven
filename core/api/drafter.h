// A target lends its bound drafter to the engine thread. Row metadata borrows no device address (ADR-0085).
#pragma once

#include <algorithm>
#include <span>
#include <stdexcept>

#include "api/model.h"

namespace engine {

struct DraftSequence {
  uint32_t slot;
  uint64_t incarnation;  // increases on slot reuse
  bool operator==(const DraftSequence &) const = default;
};

enum class RowSource { decode, prompt };
// Metadata for a contiguous slice of the current target pass. rows[0] came from original row first.
// The corresponding device rows are readable only during advance, before another pass reuses their storage.
struct TargetRows {
  RowSource source = RowSource::decode;
  uint32_t first = 0;
  std::span<const StepIn> rows{};
};

// Original rows [row0, row0+n) of one sequence, at consecutive positions. successor is the confirmed or sampled
// token after the last row (kNoToken if unknown); the earlier successors are the following input rows' tokens.
struct ConfirmedRun {
  DraftSequence sequence;
  uint32_t row0, n;
  int32_t successor;
};

struct DraftRequest {
  DraftSequence sequence;
  uint32_t anchor_pos;
  int32_t anchor;
  uint32_t max_tokens;  // new tokens only; the engine owns the reason for this limit
};

enum class ProposalStop { unavailable, budget, probability };
struct Proposal {
  std::vector<int32_t> tokens;
  ProposalStop stop = ProposalStop::unavailable;
};

// Each request has its own sampler history, initially through its anchor. pick samples at the absolute position,
// includes a successful pick in that history, and returns kNoToken below the engine's probability threshold.
class ProposalSampler {
 public:
  virtual ~ProposalSampler() = default;
  virtual int32_t pick(uint32_t request, uint32_t position, const std::vector<Candidate> &candidates) = 0;
};

// The target products the loaded graph borrows. Layer numbers are in feature order and live as long as the provider.
struct DraftInputs {
  bool final_residual_f32 = false, token_embedding = false, output_projection = false;
  std::span<const uint32_t> layer_mean_bf16{};             // mean of the output residual streams
  std::span<const uint32_t> layer_attention_input_bf16{};  // mixed input consumed by each layer's attention
};

class Drafter {
 public:
  virtual ~Drafter() = default;
  // Only committed sequence metadata crosses a cutover. The provider binds its own new execution lists.
  void inherit(const Drafter &source) {
    if (max_ctx_ != source.max_ctx_ || vocab_ != source.vocab_ || slots_.size() != source.slots_.size())
      throw std::logic_error("incompatible draft sequences");
    slots_ = source.slots_;
  }
  virtual DraftInputs inputs() const = 0;
  // Can ingest a final row before its successor is known and later propose from the sampled anchor alone.
  virtual bool proposes_from_history() const { return false; }
  // Rows before the prompt end to ingest across chunks. Zero keeps only the final step-sized tail.
  virtual uint32_t prompt_window() const { return 0; }
  uint32_t prompt_suffix(uint32_t rows, uint32_t remaining) const {
    const uint32_t window = prompt_window();
    if (!window) return remaining ? 0 : std::min<uint32_t>(rows, STEP_MAX_RUN);
    return remaining >= window ? 0 : std::min(rows, window - remaining);
  }
  virtual uint32_t default_tokens() const = 0;
  virtual uint32_t max_tokens() const = 0;
  // A block pass pays for every position requested, even when the sampler stops early.
  virtual bool adaptive_block_depth() const { return false; }
  // A full-vocabulary block can expose the first pick at its default stop to the solo verifier.
  virtual bool adaptive_stop() const { return false; }
  virtual double default_min_p() const { return 0.5; }
  void reset(DraftSequence sequence, uint32_t first_valid_position);
  void release(DraftSequence sequence);
  // One result per request, in order. Either span may be empty. Invalid references and execution failures throw;
  // a failed execution may have written device state, so reset before retrying.
  std::vector<Proposal> advance(TargetRows target, std::span<const ConfirmedRun> confirmed,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler);

 protected:
  Drafter(uint32_t slots, uint32_t max_ctx, uint32_t vocab) : max_ctx_(max_ctx), slots_(slots), vocab_(vocab) {}
  virtual void reset_state(DraftSequence sequence, uint32_t first_valid_position) = 0;
  virtual void release_state(DraftSequence) {}
  virtual std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> confirmed,
                                        std::span<const DraftRequest> requests, ProposalSampler &sampler) = 0;
  uint32_t vocab() const { return vocab_; }
  const uint32_t max_ctx_;

 private:
  struct Slot {
    std::optional<uint64_t> incarnation;
    bool live = false;
    uint32_t next = 0;
    int32_t successor = kNoToken;
  };
  const Slot &checked(DraftSequence sequence) const;
  std::vector<Slot> slots_;
  uint32_t vocab_;
};

}  // namespace engine

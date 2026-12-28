#include "models/shared/dflash_drafter.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

#include "api/candidates.h"

namespace engine::shared {

void check_df_suffixes(TargetRows view, std::span<const ConfirmedRun> runs, const PromptPlan *prompt,
                       const PromptPlan *packed) {
  for (const auto &run : runs) {
    if (!prompt || !packed) throw std::invalid_argument("no DFlash prompt");
    uint32_t j = 1;
    while (j <= PROMPT_MAX_RUNS && (!packed[j].n || packed[j].slot != run.sequence.slot)) ++j;
    if (j > PROMPT_MAX_RUNS) throw std::invalid_argument("no projected DFlash run");
    const auto &p = prompt[j];
    const uint32_t end = p.row0 + p.n;
    if (run.row0 < end - packed[j].n || run.row0 >= end || run.n > end - run.row0 ||
        view.rows[run.row0 - view.first].pos != p.pos0 + (run.row0 - p.row0))
      throw std::invalid_argument("DFlash context outside projected suffix");
  }
}

uint32_t df_context_plan(DraftPlan &plan, TargetRows view, std::span<const ConfirmedRun> runs,
                         const StepPlan &step, const PromptPlan *prompt,
                         std::array<DfUpload, PROMPT_MAX_RUNS> &uploads) {
  plan.nrows = 0;
  if (runs.empty()) return 0;
  if (view.source == RowSource::decode) {
    if (view.first > step.nrows || view.rows.size() > step.nrows - view.first)
      throw std::invalid_argument("DFlash context outside the last decode step");
    // The context product reads features in original row order. Holes before another run never write ring cells.
    for (auto &r : plan.rows) r.slot = DRAFT_NO_SLOT;
    for (const auto &run : runs) {
      for (uint32_t i = run.row0; i < run.row0 + run.n; i++) {
        const auto &r = view.rows[i - view.first];
        const auto &src = step.rows[i];
        if (r.slot != src.slot || r.pos != src.pos || (uint32_t)r.token != src.token)
          throw std::invalid_argument("DFlash context differs from its decode row");
        plan.rows[i] = {r.slot, r.pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
      }
      plan.nrows = std::max(plan.nrows, run.row0 + run.n);
    }
    // The multi-slot verifier uses the whole window's context list, including a rejected suffix of its last slot.
    if (runs.size() > 1) plan.nrows = view.first + (uint32_t)view.rows.size();
    return 0;
  }
  if (!prompt || runs.size() > PROMPT_MAX_RUNS) throw std::invalid_argument("no such DFlash prompt runs");
  uint32_t count = 0;
  for (const auto &run : runs) {
    if (run.n > STEP_MAX_ROWS - plan.nrows) throw std::invalid_argument("too many DFlash prompt rows");
    uint32_t j = 0;
    for (; j < PROMPT_MAX_RUNS; j++) {
      const auto &p = prompt[1 + j];
      if (!p.n || p.slot != run.sequence.slot) continue;
      const uint32_t end = p.row0 + p.n, first = end - std::min<uint32_t>(p.n, STEP_MAX_RUN);
      if (run.row0 < first || run.row0 >= end || run.n > end - run.row0 ||
          view.rows[run.row0 - view.first].pos != p.pos0 + (run.row0 - p.row0))
        throw std::invalid_argument("DFlash prompt context outside captured tail");
      uploads[count++] = {j * STEP_MAX_RUN + (run.row0 - first), plan.nrows, run.n};
      break;
    }
    if (j == PROMPT_MAX_RUNS) throw std::invalid_argument("DFlash prompt context has no producing run");
    for (uint32_t k = 0; k < run.n; k++) {
      const auto &r = view.rows[run.row0 + k - view.first];
      plan.rows[plan.nrows++] = {r.slot, r.pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
    }
  }
  return count;
}

void DflashSelector::rerank(uint32_t row, int32_t prev, std::vector<Candidate> &candidates) const {
  if (!rank) return;
  if (row >= STEP_MAX_ROWS || !projected || (uint32_t)prev >= predecessor.size() / rank)
    throw std::runtime_error("DFlash 2 invalid selector row or predecessor");
  if (candidates.size() > top_k) candidates.resize(top_k);
  auto widen = [](uint16_t w) { return std::bit_cast<float>(uint32_t(w) << 16); };
  const uint16_t *left = predecessor.data() + size_t(prev) * rank;
  const float *feature = projected + size_t(row) * rank;
  for (auto &c : candidates) {
    if ((uint32_t)c.token >= successor.size() / rank) throw std::runtime_error("DFlash 2 invalid selector token");
    const uint16_t *right = successor.data() + size_t(c.token) * rank;
    float score = 0;
    for (uint32_t i = 0; i < rank; i++) score += feature[i] * widen(left[i]) * widen(right[i]);
    c.logit += score;
  }
  merge_candidates(candidates, top_k);
}

std::vector<Proposal> DflashDrafter::propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                             std::span<const DraftRequest> requests, ProposalSampler &sampler) {
  std::vector<Proposal> result(requests.size());
  std::array<DfBlock, STEP_MAX_ROWS> blocks;
  std::array<uint32_t, STEP_MAX_ROWS> request;
  uint32_t nb = 0, rows = 0;
  for (uint32_t i = 0; i < requests.size(); i++) {
    const auto &r = requests[i];
    if (!r.max_tokens) {
      result[i].stop = ProposalStop::budget;
      continue;
    }
    if (r.anchor_pos + 1 >= max_ctx_) continue;
    const uint32_t n = 1 + r.max_tokens;
    if (n > STEP_MAX_ROWS - rows) throw std::invalid_argument("DFlash blocks exceed the recorded pass");
    rows += n;
    blocks[nb] = {r.sequence.slot, r.anchor_pos, r.anchor, n};
    request[nb++] = i;
  }
  if (!nb && runs.empty()) return result;
  auto candidates = passes_.df_pass_rows(target, runs, std::span(blocks.data(), nb));
  if (candidates.size() != nb) throw std::runtime_error("wrong number of DFlash blocks");
  uint32_t row = 0;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t i = request[b];
    const auto &r = requests[i];
    auto &p = result[i];
    if (candidates[b].size() != r.max_tokens) throw std::runtime_error("wrong number of DFlash candidate rows");
    for (uint32_t k = 0; k < r.max_tokens; k++) {
      const uint64_t pos = (uint64_t)r.anchor_pos + 1 + k;
      // Mask rows attend to one another. Keep the requested block width even at the context limit.
      if ((k && pos + 1 >= max_ctx_) || candidates[b][k].empty()) break;
      passes_.selector.rerank(row + k, k ? p.tokens.back() : r.anchor, candidates[b][k]);
      const int32_t id = sampler.pick(i, (uint32_t)pos, candidates[b][k]);
      if (id == kNoToken) {
        p.stop = ProposalStop::probability;
        break;
      }
      p.tokens.push_back(id);
    }
    row += r.max_tokens;  // The next block follows all requested mask rows, even after an early stop.
    if (r.allow_sibling && requests.size() == 1)
      p.sibling = terminal_fork(std::span(candidates[b]).first(p.tokens.size()), r.anchor_pos,
                                p.stop == ProposalStop::probability);
    if (p.tokens.size() == r.max_tokens) p.stop = ProposalStop::budget;
  }
  return result;
}

}  // namespace engine::shared

#include "models/shared/dflash_runtime.h"

#include <stdexcept>

namespace engine::shared {

void df_fill_context_plan(DraftPlan &cplan, const StepIn *ctx, uint32_t nctx, uint32_t slots) {
  if (nctx > STEP_MAX_ROWS) throw std::runtime_error("a context pass takes at most STEP_MAX_ROWS rows");
  cplan.nrows = nctx;
  for (uint32_t r = 0; r < nctx; r++) {
    if (ctx[r].slot >= slots) throw std::runtime_error("slot out of range");
    cplan.rows[r] = {ctx[r].slot, ctx[r].pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
  }
}

uint32_t df_validate_blocks(std::span<const DfBlock> blocks, uint32_t slots) {
  uint32_t nb = 0;
  for (size_t b = 0; b < blocks.size(); b++) {
    if (blocks[b].n == 0 || blocks[b].slot >= slots)
      throw std::runtime_error("a block is empty or past the slots");
    if (blocks[b].n > STEP_MAX_RUN) throw std::runtime_error("a block takes at most STEP_MAX_RUN rows");
    for (size_t q = 0; q < b; q++)
      if (blocks[q].slot == blocks[b].slot) throw std::runtime_error("a pass takes one block a sequence");
    nb += blocks[b].n;
  }
  if (nb > STEP_MAX_ROWS) throw std::runtime_error("a pass's blocks take at most STEP_MAX_ROWS rows");
  return nb;
}

void df_build_block_plan(DraftPlan &bplan, std::span<const DfBlock> blocks, std::span<const uint32_t> first,
                         uint32_t window, int32_t mask_token, bool causal,
                         const std::function<void(uint32_t row, int32_t token)> &fill_embed) {
  uint32_t r = 0, h = 0;
  for (const DfBlock &bk : blocks) {
    for (uint32_t j = 0; j < bk.n; j++, r++) {
      const uint32_t pos = bk.pos + j;
      uint32_t lo = std::max(first[bk.slot], pos + 1 > window ? pos + 1 - window : 0u);
      lo = std::min(lo, bk.pos);
      bplan.rows[r] = {bk.slot, pos, r - j, bk.n, lo, j == 0 ? DRAFT_NO_HEAD : h++, {0, 0}};
      fill_embed(r, j == 0 ? bk.token : mask_token);
    }
  }
  bplan.nrows = r;
  bplan.nhead = r - (uint32_t)blocks.size();
  bplan.causal = causal ? 1u : 0u;
}

DfCandidates df_merge_candidates(std::span<const DfBlock> blocks, uint32_t cards, uint32_t max_candidates,
                                 const uint32_t *top_idx, const float *top_val, const uint32_t *top_n,
                                 const std::function<int32_t(uint32_t)> &map_token) {
  DfCandidates out(blocks.size());
  uint32_t r = 0;
  for (size_t b = 0; b < blocks.size(); b++) {
    out[b].resize(blocks[b].n - 1);
    for (uint32_t j = 1; j < blocks[b].n; j++, r++) {
      auto &o = out[b][j - 1];
      for (uint32_t c = 0; c < cards; c++) {
        const size_t base = ((size_t)c * STEP_MAX_ROWS + r) * max_candidates;
        for (uint32_t i = 0; i < top_n[c * STEP_MAX_ROWS + r]; i++) {
          const uint32_t raw = top_idx[base + i];
          o.push_back({map_token ? map_token(raw) : (int32_t)raw, top_val[base + i]});
        }
      }
      std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
        return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
      });
      if (o.size() > max_candidates) o.resize(max_candidates);
    }
  }
  return out;
}

}  // namespace engine::shared

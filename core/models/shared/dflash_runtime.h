// Cross-family DFlash 2 block-plan builder, candidate merger and pass submitter (ADR-0050, ADR-0107).
// Any target model supplies only its embedding lookup, recorded context/block lists and optional vocab map.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>

#include "models/shared/dflash_drafter.h"

namespace engine::shared {

inline uint32_t df_pow2_width(uint32_t n) {
  uint32_t w = 1;
  while (w < n) w *= 2;
  return w;
}

inline uint32_t df_block_key(uint32_t width, uint32_t head_width) { return width * 16 + head_width; }

// Validate DFlash blocks (non-empty, unique in-bounds slots, <= STEP_MAX_RUN each, <= STEP_MAX_ROWS total).
// Returns total block rows `nb`.
uint32_t df_validate_blocks(std::span<const DfBlock> blocks, uint32_t slots);

// Populate `bplan` for `blocks` and invoke `fill_embed(row, token)` for every anchor and mask row.
void df_build_block_plan(DraftPlan &bplan, std::span<const DfBlock> blocks, std::span<const uint32_t> first,
                         uint32_t window, int32_t mask_token, bool causal,
                         const std::function<void(uint32_t row, int32_t token)> &fill_embed);

// Merge per-card top-k candidate buffers into `DfCandidates`, sorted by descending logit (tie-break by token).
// `map_token` optionally maps draft-head vocabulary indices back to target token IDs (identity if empty).
DfCandidates df_merge_candidates(std::span<const DfBlock> blocks, uint32_t cards, uint32_t max_candidates,
                                 const uint32_t *top_idx, const float *top_val, const uint32_t *top_n,
                                 const std::function<int32_t(uint32_t)> &map_token = {});

// End-to-end cross-family DFlash pass submission: validate blocks, build plan + embeddings, prepare events,
// execute context/block lists across cards and merge candidates.
template <class PrepareEvents, class ContextList, class BlockList>
DfCandidates df_submit_pass(uint32_t cards, uint32_t slots, uint32_t window, int32_t mask_token, bool causal,
                            std::span<const uint32_t> first, uint32_t nctx, DraftPlan &bplan,
                            std::span<const DfBlock> blocks, uint32_t max_candidates, const uint32_t *top_idx,
                            const float *top_val, const uint32_t *top_n,
                            const std::function<void(uint32_t row, int32_t token)> &fill_embed,
                            PrepareEvents &&prepare_events, ContextList &&ctx_list, BlockList &&block_list,
                            const std::function<int32_t(uint32_t)> &map_token = {}) {
  const uint32_t nb = df_validate_blocks(blocks, slots);
  if (nb) df_build_block_plan(bplan, blocks, first, window, mask_token, causal, fill_embed);
  prepare_events(nctx == 0);
  const uint32_t ctx_w = df_pow2_width(nctx);
  const uint32_t blk_key = nb ? df_block_key(df_pow2_width(nb), df_pow2_width(std::max<uint32_t>(nb - (uint32_t)blocks.size(), 1u))) : 0;
  df_execute(
      cards, nctx, nb, [&](uint32_t c) -> auto & { return ctx_list(c, ctx_w); },
      [&](uint32_t c) -> auto & { return block_list(c, blk_key); });
  return df_merge_candidates(blocks, cards, max_candidates, top_idx, top_val, top_n, map_token);
}

}  // namespace engine::shared

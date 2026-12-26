#include "models/shared/dflash_runtime.h"

#include <stdexcept>

namespace engine::shared {

void df_fill_context_plan(DraftPlan &cplan, const StepIn *ctx, uint32_t nctx, uint32_t slots) {
  if (nctx > STEP_MAX_ROWS) throw std::runtime_error("a context pass takes at most STEP_MAX_ROWS rows");
  if (nctx && !ctx) throw std::invalid_argument("context rows pointer is null");
  cplan.nrows = nctx;
  cplan.nhead = 0;
  cplan.causal = 0;
  for (uint32_t r = 0; r < nctx; r++) {
    if (ctx[r].slot >= slots) throw std::runtime_error("slot out of range");
    cplan.rows[r] = {ctx[r].slot, ctx[r].pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
  }
}

ValidatedDfBlocks df_validate_blocks(std::span<const DfBlock> blocks, uint32_t slots) {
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
  const uint32_t nh = nb > blocks.size() ? nb - static_cast<uint32_t>(blocks.size()) : 0;
  return {blocks, nb, nh};
}

}  // namespace engine::shared

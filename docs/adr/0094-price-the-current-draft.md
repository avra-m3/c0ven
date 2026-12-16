# ADR-0094: choose a prefix of the current Qwen4 DFlash proposal by cost

**Status:** draft. Supersedes [ADR-0050](0050-dflash-2-drafts.md) item 3 for a lone greedy Qwen4 proposal
with the full vocabulary and no explicit probability floor.
**Revisit when:** the drafter gives conditional probabilities along each path.

## Decision

1. The core keeps the default probability floor for the first 32 passes and until it has a window time.
   A positive `draft_min_p` always sets the floor and disables the cost choice.
2. The drafter scores its whole block. For each prefix, including the empty one, the core estimates the
   expected token count as one plus the sum of the cumulative products of the picks' probabilities. These
   products estimate the chance that the target agrees through each place. The picks come from one masked
   block, so this is an approximation.
3. Divide the count by the estimated window time for the anchor and prefix plus the mean time of a draft
   pass. Keep the shortest prefix with the highest rate. Count a verified run shortened this way in
   `layer_stop_choice`. The choice between this prefix and drafts from earlier tokens is unchanged.

# ADR-0087: Qwen4 walks the DFlash 2 candidate selector on the CPU

**Status:** draft, 2026-12-08. Extends [ADR-0086](0086-isolate-the-qwen4-model.md).
Item 3's probability floor is superseded by [ADR-0088](0088-qwen4-dflash-unary-floor.md).
[ADR-0050](0050-dflash-2-drafts.md) still applies to Flash-Next.
**Revisit when:** the selector makes served decode slower or a checkpoint uses different selector dimensions.

## Context

The [Qwen4 drafter](../MODEL_FILES.md#qwen4-35b-a3b) predicts how well a candidate follows the token before it.
Its [reference selector](https://github.com/sgl-project/sglang/blob/c19e9c7d19a873498c4fee1d789596c1a2b6e6f0/python/sglang/srt/models/dflash.py)
uses the verified anchor as the first predecessor and the sampled proposal as the next.

## Decision

1. Merge the cards' unary candidates before selection. Keep the checkpoint's top-k, independent of the target
   sampler's candidate limit. One card copies the packed, final normalized hidden rows to the host.
2. For each proposal, project its hidden row. Multiply the result elementwise by the predecessor's codebook row.
   Add its dot product with each candidate's successor row to that candidate's logit. Only the outgoing edges of
   the chosen predecessor affect this conditional distribution.
3. Pass the sorted scores to the request's sampler. Greedy picks the best outgoing edge; sampling uses the
   position's uniform. Both use the existing penalties, and drafting stops only when both the conditioned row and its
   unary top-16 logits fall below the probability floor. Verification stays with the target.

## Consequences

The selector needs one copy of its weights in host RAM and no device allocation. Flash-Next keeps its unary drafts.

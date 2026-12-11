# ADR-0091: let the Qwen4 DFlash head score a chosen vocabulary

**Status:** draft. Extends [ADR-0050](0050-dflash-2-drafts.md).
**Revisit when:** the drafter supplies a trained, smaller output head.

## Decision

1. A Qwen4 DFlash directory may hold a [draft vocabulary](../MODEL_FILES.md#a-smaller-dflash-output-vocabulary).
   Without it the head scores every token. A supplied but invalid map fails the load.
2. The map indexes rows of the target head already on each card. It adds no copy of the weights. Each card
   selects candidates from its shard. The drafter returns target token IDs to the sampler.
3. Only proposals are restricted. The target's logits and verification do not depend on the map.
   The cost of omitting a likely token is a rejected proposal if the target picks it.
4. Without `draft-vocab.u32`, proposals and acceptance match the full vocabulary bit for bit. With an opt-in map,
   out-of-map tokens cannot be drafted by construction, so strict zero-acceptance-drop under
   [ADR-0016](0016-how-a-change-is-judged.md) item 5 does not apply to the mapped mode. The mapped mode is judged by
   confirmed whole-window decode throughput gain on held-out workloads with exact target token parity and a bounded
   accepted-per-round delta, using a raised default draft probability floor (`0.55`, overridable via `draft_min_p`)
   to offset truncated-softmax confidence inflation.

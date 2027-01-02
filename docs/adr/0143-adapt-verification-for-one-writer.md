# ADR-0143: adapt verification for one writer

**Status:** draft, 2027-01-01. Extends [ADR-0050](0050-dflash-2-drafts.md) item 3 for a lone writer.
Supersedes [ADR-0075](0075-counters-for-the-draft-pass-draft-depth-and-checkpoint-evictions.md)
item 1 in part for lone-writer stop reasons.
**Revisit when:** the target can verify a tail without checking its prefix again, or a shorter
draft request saves enough time to offset changes in matches.

## Context

[DFlash 2](0131-dflash-window.md) computes a block in one pass. Its mask rows can attend to each
other. [Requesting fewer predictions](../measurements/MEASUREMENTS.md#2027-01-01-dflash-request-prefix)
can change even the first pick. Checking fewer predictions after the block is made leaves its
prefix unchanged.

The target verifies one more row than the number of drafts. Only the matches up to the first
mismatch save work. A plain step also yields one token. The relative costs depend on the
placement, the routed experts missing from the cards and the text.

## Decision

1. With default depth and one writer, ask DFlash 2 for seven predictions unless early lookup
   can supply the drafts. Skip the block only when matching passages agree on seven tokens
   and lookup beats every possible length of the DFlash proposal.
2. When the proposal survives lookup, count its cost as spent. Compare the time saved by
   checking a shorter prefix with the time needed to replace the lost output. A plain step
   requires a measured price of its own.
3. At the implicit probability floor, the verifier may also check the pick that stopped a
   full-vocabulary DFlash proposal. Do not request another pass. Keep a caller's explicit floor
   and the [mapped vocabulary](0091-limit-the-qwen4-draft-output-vocabulary.md) floor strict.
4. Learn from an omitted pick only when a token the target emitted reveals its outcome.
   Keep the text history per request and the time estimates per placement.
5. Keep the existing stop counters. Count a window cut by the verifier under `layer_stop_choice`.
   An added below-floor pick counts under `layer_stop_max` if it reaches `draft_max` and under
   `layer_stop_choice` otherwise. A plain step is not a layer run.

## Consequences

The [solo policy](../DESIGN.md#one-writer) needs neither a card table nor calibration traffic
outside the request. A fixed-work check disables it. An explicit depth keeps the requested
limit and the existing [lookup](0041-drafts-from-the-slots-own-tokens.md) rules.

The target still samples every emitted token. Time the whole decode loop and check acceptance
with [ADR-0016](0016-how-a-change-is-judged.md).

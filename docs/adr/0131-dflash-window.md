# ADR-0131: share the DFlash 2 prompt window and vocabulary map

**Status:** draft. Extends [ADR-0091](0091-limit-the-qwen4-draft-output-vocabulary.md) and
[ADR-0102](0102-qwen4-dflash-prompt-window.md) to all three targets. Supersedes the Flash-Next tail
in [ADR-0050](0050-dflash-2-drafts.md) item 4, the separate Flash-Next path in [ADR-0116](0116-nano-dflash.md)
and the Flash-Next ring precision in [ADR-0121](0121-dflash-geometry.md).
**Revisit when:** a drafter needs its own head or a different cache precision.

## Decision

Each target captures the part of a prompt pass inside the drafter's sliding window. A restore starts
a new window. Each position enters it once. Qwen packs the selected suffixes in the target pass;
Nano projects tiles of its captured readouts. Both use the same projection and FP16 key and value
layout. Attention accumulates in FP32.

The drafter selects the mask token and block causality. An optional vocabulary map restricts only the draft
head. Each rank scores its own listed rows. Candidate indices map back to target IDs before
verification.

## Consequences

Flash-Next needs scratch for its layer means while the target uses the PLE buffers.
It [accepts more proposals per window](../measurements/MEASUREMENTS.md#2026-12-28-flash-prompt-window)
on both reference prompts. A window costs more time but fewer windows finish the continuation.

# ADR-0116: Nano drafts from normalized mixer inputs

**Status:** draft, 2026-12-28. Extends [ADR-0102](0102-qwen4-dflash-prompt-window.md)
and [ADR-0107](0107-shared-model-abstractions.md).
Superseded in part by [ADR-0131](0131-dflash-window.md).
Item 3 superseded in part by [ADR-0145](0145-nano-verification.md) for one card.
**Revisit when:** the verifier accepts the full trained block or a Nano drafter needs another readout.

## Context

[Nano's DFlash 2 checkpoint](../MODEL_FILES.md#nemochonk-nano) uses a causal block of 16 rows.
It takes the normalized input to four target attention layers and the normalized input to the output
head. A target layer's output is not interchangeable with its input.

## Decision

1. Capture inputs at layers 5, 21, 39 and 57, then the final readout at 72. Keep the last 2,048
   available prompt positions in the slot's ring. On a prefix hit the ring starts at the restored position.
2. Nano and Qwen4 share list recording and kernel operations for the half-precision ring.
   The target supplies the readouts, embedding and head. Flash-Next keeps its own execution path.
3. Use the first `STEP_MAX_RUN` rows of the causal block. The anchor leaves room for seven proposals.
   The paired GDP kernels save all prefix states during verification. On one card, save the state
   after each serial step. Commit only the last accepted state of each run.

## Consequences

The target checkpoint needs no draft KV or private tail for DFlash. MTP still needs both.
A load without drafting allocates neither a draft ring nor verification snapshots.
The planner charges the selected drafter, including capture space and snapshots.

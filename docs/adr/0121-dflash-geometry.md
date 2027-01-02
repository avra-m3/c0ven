# ADR-0121: read DFlash 2 sizes from the drafter

**Status:** draft. Supersedes [ADR-0050](0050-dflash-2-drafts.md) item 4 and
[ADR-0116](0116-nano-dflash.md) items 1 and 2 in part.
Superseded in part by [ADR-0131](0131-dflash-window.md).
**Revisit when:** a drafter needs another attention layout.

## Context

The target supplies the embedding and the output head. The drafter supplies its attention geometry
and the target layers it reads. Projection shapes alone do not specify the sliding window.

## Decision

Read the [dimensions](../MODEL_FILES.md#the-dflash-2-drafter) from `config.json` in the planner and
the core. The core binds them to allocations, command lists and kernel arguments at load.
The same recorder drives Flash-Next's FP32 ring and the FP16 rings of Qwen4 and Nano.
Each target keeps its feature capture and head.

A ring holds the sliding window and `STEP_MAX_RUN` extra positions so a new block cannot overwrite
its context. Round up to whole attention tiles. A work-group scores half a head's width in positions
for up to four query heads sharing a KV head. Smaller groups use fewer query heads per tile.

## Consequences

A new combination of supported sizes needs no kernel build. Work-group scratch bounds the head
width. Every selected target layer must expose the readout the drafter expects.

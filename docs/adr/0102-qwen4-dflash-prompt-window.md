# ADR-0102: fill Qwen4 DFlash context from the prompt window

**Status:** draft, 2026-12-17. Supersedes [ADR-0050](0050-dflash-2-drafts.md) item 4 for Qwen4 prompt context.
**Revisit when:** a checkpoint includes the drafter's keys and values or a drafter layer needs a longer history.

## Context

[Qwen4 DFlash 2](../MODEL_FILES.md#qwen4-35b-a3b) attends over a sliding window of 2,048 positions.
Keeping only the last decode run after a chunk leaves most of the first block's history empty.
The prompt path already puts each selected layer's mixed input on both cards.
With the same output tokens, the window improves [draft acceptance on short and long prompts](../measurements/MEASUREMENTS.md#2026-12-17-qwen4-dflash-prompt-window).

## Decision

1. For Qwen4 DFlash 2, ingest prompt positions from the later of the restore point and the prompt end minus
   `DF_WINDOW`. Each piece supplies its own rows, whether read in a chunk or as decode steps.
2. Pack the suffixes of the chunk's runs together on each card. Project them into the slots' rings with the
   prompt path's BF16 products. A writer in the chunk contributes its one row.

## Options not chosen

Saving the features until the last chunk requires 40 MiB per slot (2,048 rows of 10,240 BF16 values).
Using the decode lists for the whole window reads the same weights in 128 passes of 16 rows.

## Consequences

The drafter checks continuity across chunks. A restored sequence starts with an empty ring.
Flash-Next keeps [ADR-0050](0050-dflash-2-drafts.md)'s final tail.

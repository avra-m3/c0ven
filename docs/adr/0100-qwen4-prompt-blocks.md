# ADR-0100: keep Qwen4 prompt blocks independent of their neighbours

**Status:** draft. Supersedes [ADR-0053](0053-writers-rows-ride-in-a-prompt-chunk.md) item 1 for Qwen4.
Extends [ADR-0060](0060-the-control-plane-takes-a-models-rules-through-modelsetup.md) item 1.
**Revisit when:** a writer can use decode arithmetic inside a prompt chunk, or the core can carry a partial
recurrence block across chunks.

## Context

The sequential DeltaNet recurrence and the WY transform evaluate the same rule in different orders.
Packing another slot can switch the evaluation order or move a block boundary. A writer that joins a prompt
also switches from decode to prompt arithmetic for one row. Either change can alter the next token.

## Decision

1. Qwen4 uses the same WY kernels for one run and several on Xe2. The key and decay buffers allow each run
   its own last partial block. Xe-HPG keeps its sequential kernel.
2. A model setup gives the scheduler a preferred prompt block size. Qwen4 uses 64 rows. Between checkpoint
   boundaries the scheduler rounds a partial span down to whole blocks and leaves more than the maximum
   decode-window size for the tail. If that cannot fit, a second reader waits. The first can use the original
   span so a small budget cannot stall the queue. Explicit checkpoint boundaries take precedence.
3. The model tells the core whether writers can join a prompt. Qwen4 advances them only on decode steps.
   They can still draft beside a reader as in [ADR-0071](0071-writers-draft-while-a-slot-reads-its-prompt.md).
   Flash-Next keeps unrestricted splits and takes writers in spare runs.

## Consequences

A prompt may need another dispatch. A writer may wait until the next decode step. The time budget and page
limits still apply. This does not promise identical output across different checkpoint histories, expert
placements, or switches between prompt and decode windows.

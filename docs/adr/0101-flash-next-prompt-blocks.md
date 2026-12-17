# ADR-0101: keep Flash-Next prompt splits on the recurrence grid

**Status:** draft. Supersedes [ADR-0053](0053-writers-rows-ride-in-a-prompt-chunk.md) item 1 for Flash-Next.
**Revisit when:** a prompt chunk can advance a writer with decode arithmetic, or the recurrence can carry a
partial block to the next chunk.

## Context

Flash-Next already uses the same FP16 WY kernels for a single prompt and several on Xe2. A span that ends
inside a block changes the reduction order for the next span. A writer in a prompt chunk also switches
from decode arithmetic to the prompt path for one token.

## Decision

Use the scheduling rule in [ADR-0100](0100-qwen4-prompt-blocks.md) for Flash-Next. Prefer 64-row splits
between checkpoints and advance writers on decode steps only. Keep the existing budget limits and kernels.
The scheduler still respects the first reader's progress when a whole block cannot fit.

## Consequences

A writer may wait for a decode step and a prompt can take an extra pass. With experts on the host, the CPU
and the cards can still round differently. This rule does not make adaptive expert placement deterministic.

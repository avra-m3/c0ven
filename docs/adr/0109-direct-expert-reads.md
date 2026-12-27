# ADR-0109: bound direct reads of outgoing Qwen experts

**Status:** draft, 2026-12-26. Supersedes [ADR-0032](0032-sleep-the-front-end-stays-the-engine-keeps-the-arena.md#decision) item 7 in part.
**Revisit when:** the engine starts reading experts before it chooses them.

## Context

The next swap round needs the outgoing experts in host memory. Reading through the GGUF mapping leaves the size
of each read and the amount of read-ahead to the kernel. Decode needs small n-gram rows from the same files
before the cards can use the embeddings.

## Decision

Flash-Next and Qwen4 read each chosen expert's gate, up and down matrices with `O_DIRECT` at their GGUF offsets.
Each reader keeps an aligned buffer. Only the matrix bytes enter the arena.

Of the four workers that prepare a round, at most two read matrices. The others can pack incoming experts.
When a KV claim cannot wait for another round, the engine joins the current round and can use all four workers
for the additional evictions.

A decode batch with n-gram misses on disk keeps new expert reads from starting until its rows arrive.
The n-gram readers never wait for the swap workers. Prompt batches and table hits in memory do not pause swaps.

## Consequences

A read already admitted can still compete with decode. The next round waits if the outgoing pieces are not ready.
A failed read stops the round before it changes the maps.

# ADR-0107: keep eviction candidates in the arena

**Status:** draft, 2026-12-25. Supersedes item 5 of [ADR-0023](0023-two-cards-tensor-split.md) for adaptive swaps.
**Revisit when:** the extra reads slow decode or the copies displace live experts.

## Context

The engine waits for the last swap round before it applies that round's choices. A slow read of an outgoing
expert from the GGUF can hold up decode. Keeping the file pages after a swap puts pressure on
[host memory](../measurements/MEASUREMENTS.md#2026-10-17-decode-stalls-eviction).

When the cache borrows KV blocks, some of the arena positions reserved for
[the smallest cache](0045-the-kv-pool-and-the-expert-cache-share-each-cards-memory.md) are
[free or stale](../measurements/MEASUREMENTS.md#2026-10-25-arena-resident-and-tail-drop).

## Decision

1. Flash-Next and Qwen4 may keep a whole copy of a cached expert in those positions. Each layer uses up to
   `min(16, pieces.size() - uncached.size())` positions. Each already holds space for two gate-sized matrices
   and one down matrix. The [host pool](0093-hugetlb-host-pool.md) and memory plan reserve no extra bytes.
2. Half the positions, rounded up, follow the least used cached experts left after the round's swaps. The
   order is the swap order: decayed routing count, then lower expert ID. At load the counts are zero and the
   loader already has the bytes. The other positions keep the most recent promotions in rotation.
3. One background reader takes at most one missing candidate per layer per batch. It releases the file pages
   after each read. A swap takes a complete copy by layer and expert ID or reads the expert from the GGUF.
   The KV pool has first claim on every free position. Before staging grows, the reader stops after its
   current expert and the new staging positions take any matching copies.

## Consequences

An ordinary swap can use a copy without waiting for the reader. A miss can still stall the next round.
Filling a previously untouched position can make more of the planned arena resident. With swaps off, or
with no space beyond the live staging positions, the engine makes no copies.

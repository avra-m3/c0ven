# ADR-0108: decode skips a swap round while an expert exchange is busy

**Status:** draft, 2026-12-25. Supersedes items 2 and 3 of
[ADR-0074](0074-swap-rounds-beside-a-prompt.md) in part (when a due round runs).
**Revisit when:** the extra CPU misses cost more time than waiting for the exchange.

## Context

The [swap thread](../DESIGN.md#swaps) may need to [read an expert from the model file](../measurements/MEASUREMENTS.md#2026-10-17-decode-stalls-eviction).
If the next round waits for that read, every writer waits too. An exchange prepares a new placement in spare
pieces. Decode can still use the current one.

## Decision

1. At a round boundary, including the end of a prompt, skip the round if an exchange is still in progress.
   Apply the prepared choice at the first boundary after it finishes. A skip starts no work and leaves the
   routing counts undecayed. The next interval uses the last measured round cost.
2. Wait for refills and evictions. Wait even for an exchange when the shared KV pool or resident ring needs
   its [margin of backed pages](0045-the-kv-pool-and-the-expert-cache-share-each-cards-memory.md).
3. The [fixed-work check](../TESTING.md#reading-a-comparison) waits at every scheduled round. A choice based
   on when a read finishes would change the work it compares.

## Consequences

With adaptive swaps, the time a read takes can affect which experts the CPU computes and hence rounding.
The [reproducibility switches](0016-how-a-change-is-judged.md) turn swaps off.

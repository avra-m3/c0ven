# ADR-0100: keep Qwen4 KV in spare card memory

**Status:** draft. Supersedes [ADR-0008](0008-kv-cache.md) item 3 in part for Qwen4.
Decision superseded by [ADR-0132](0132-streamed-kv.md).
**Revisit when:** the cards need the spare space for another working buffer.

## Context

[ADR-0008](0008-kv-cache.md) gives experts priority over KV. Once every expert fits, streaming
still needs a host copy of the whole target pool. Qwen4 already uses device KV alone when the
resident pages cover that pool.

## Decision

1. For Qwen4, round the pool up to a whole stripe across cards. Divide those pages equally
   among slots, rounding each slot up to a whole page.
2. If this fits within each slot's context and every card can still hold all experts after
   its other reserves, budget that many resident cells. Otherwise keep the existing ring.
3. Keep the same Q8 format, context, page mappings and draft window. Flash-Next is unchanged.

## Consequences

A pool that fits no longer needs a host KV slab or transfers of older KV for prompt attention.
The planner charges every slot for the rounded allocation even if the last stripe is partly empty.

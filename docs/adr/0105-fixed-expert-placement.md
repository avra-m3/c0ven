# ADR-0105: a model's setup can fix expert placement

**Status:** superseded by [ADR-0107](0107-shared-model-abstractions.md) (draft, 2026-12-24). Supersedes item 1 of [ADR-0029](0029-the-engine-process-drafts-and-swaps.md)
and item 1 of [ADR-0045](0045-the-kv-pool-and-the-expert-cache-share-each-cards-memory.md) in part.
**Revisit when:** a model needs fixed placement and the CPU to compute a short prompt chunk's rare experts.

## Context

A [model's setup](0060-the-control-plane-takes-a-models-rules-through-modelsetup.md) can supply a routing profile
to choose which experts the cards hold at load. Adaptive swaps change that set as requests run. Lending free KV
pages to the expert cache changes how many experts it holds. A model whose memory plan relies on the initial
placement needs both choices to hold even when the server runs without `--deterministic`.

## Decision

1. A model's setup can set `OpenConfig.fixed_placement`. A routing profile alone does not fix placement.
2. The [native backend](../../engine/api/native.py) requests `ENGINE_CONFIG_SWAPS` and `ENGINE_CONFIG_SHARE_KV`
   unless `OpenConfig.deterministic` or `OpenConfig.fixed_placement` is set.

## Consequences

With fixed placement the cached experts stay as chosen at load and free KV pages stay with the pool.
The [core](../../core/api/engine_api.cpp) also sets `rare_on_cpu` from `ENGINE_CONFIG_SWAPS`. With the flag
clear, the card computes even the [rarest uncached experts](0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md)
in a short prompt chunk on one card. The CPU can still compute decode misses.

Fixed placement leaves drafting and sampling to their own settings. It gives no guarantee of identical tokens.

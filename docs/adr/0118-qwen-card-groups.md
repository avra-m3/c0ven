# ADR-0118: Qwen layers belong to groups of one or two cards

**Status:** draft. Extends [ADR-0023](0023-two-cards-tensor-split.md) item 1 to several groups.
Superseded in part by [ADR-0140](0140-live-card-placement.md).
**Revisit when:** a layer needs more than two cards.

## Context

Both Qwen decoders exchange partial sums between two ranks. More cards can hold more layers and their KV
without changing the exchanges inside a layer.

## Decision

The two decoders share group placement, prompt handoffs and expert packing. The
[group widths](../OPTIONS.md#qwen-card-groups) describe ranks, not device IDs. The core pairs cards with
peer access first and breaks ties by the difference in their memory sizes. Each group owns a contiguous
range of layers. Its share depends on the smallest card's memory times the group width, less an allowance
for the output head and drafter on the last group. The offline plan has memory sizes but no peer information.

The first group encodes images. The group holding layer 1 owns the PLE history. The widest group determines
the KV page classes. A boundary passes residuals directly when all required peer copies are possible,
otherwise through pinned host memory. Earlier groups also send the draft features the last group needs.

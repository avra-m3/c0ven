# ADR-0134: share layer groups with Nano and run NextN on the last group

**Status:** draft. Extends [ADR-0118](0118-qwen-card-groups.md) to Nano.
Supersedes fixed expert placement and the two-card requirement in
[ADR-0104](0104-nemochonk-loads-from-safetensors.md) items 4 and 6.
Superseded in part by [ADR-0140](0140-live-card-placement.md).
**Revisit when:** a layer requires more than two ranks.

## Decision

Every model accepts the same [group widths](../OPTIONS.md#card-groups). The planner assigns whole
routed layers. A Nano boundary falls after a routed layer, never between it and the preceding mixer.
The groups exchange residuals and draft readouts through pinned memory. Pairing uses card sizes
without a preference for peer access. Only the last group holds the output head and runs the drafter.
On a single rank, the NextN layer uses whole weights and omits the peer exchange.

The widest group sets the number of page classes. A checkpoint records the group layout so that a
different split cannot restore rank-local state as though it belonged to the same layers.

Nano builds attention and the delta-rule chunk pass for both [Arc families](0082-intel-arc-alchemist-support.md).
A pair that cannot poll host flags uses events for the routed layer.

## Streamed KV

Nano uses the [same fit test and host storage](0132-streamed-kv.md) as Qwen.
Each page holds BF16 keys, values and index keys. NextN has its own layer in the same pool.
Writes go to the physical host page and its hot slot on the card. A partial write fetches
the preceding cells when reclaiming a page. Remapping or replacing a physical page invalidates
its hot references. A checkpoint reads physical pages independently of which ones are hot.

The card can read pinned host pages directly. For a huge-page slab, the CPU stages cold pages
of one layer in a pinned window in logical order and copies new cells back before reuse. This
path works without host flag polling.

## Expert placement

Nano uses the [shared movement workers](0133-expert-tiers.md).
A one-rank Nano group can apply [ADR-0072](0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md).
For at most 1,024 prompt rows, the CPU computes uncached experts used by at most three rows.
This [reduces transfers](../measurements/MEASUREMENTS.md#2026-12-28-nano-rare) on short prompts.

A Nano group can lend unused KV blocks to experts from either host tier. Give back the
coldest borrowed slots first. For ties, evict the last slot so the initial routing order
still decides which experts survive before the first request.
An explicit expert cap prevents idle KV blocks from increasing the cache.
Deterministic mode disables borrowing, adaptive swaps and CPU prompt misses.

# ADR-0132: keep a whole KV pool in spare blocks or stream it from host memory

**Status:** draft. Supersedes [ADR-0100](0100-qwen4-resident-pool.md),
[ADR-0008](0008-kv-cache.md) item 3 and [ADR-0093](0093-hugetlb-host-pool.md) item 2 in part.
**Revisit when:** another KV format changes the minimum ring.

## Decision

Use the same fit test on every model. Deduct the card reserve, weights and working space.
Charge each local layer for all its expert slots, rounded up separately to a VM block on that
card. If the remaining whole blocks hold the entire striped KV pool on every card, allocate
only that pool. Its pages belong to the slots together. No per-slot copies or host slab are needed.

Otherwise keep a ring per slot. Round to page stripes and prefer the largest ring up to the
model's resident limit that still leaves room for every expert. If even the smallest ring
would displace experts, allow uncached experts and budget their staging buffers. A ring large
enough to cover the pool becomes a device-only pool. An explicit
[resident size](../OPTIONS.md) bypasses the fit test.

Streamed KV has a complete host copy. The expert arena can yield whole huge-page pieces for
that copy if ordinary memory cannot hold it even with all uncached experts on disk.
Each rank and layer binds its planes by index. They keep the same size and address across
device sleep, so wake does not allocate a second copy.

## Qwen pages

Qwen stages selected pages after the indexer publishes its list. With disk-backed
experts or without flag polling, each rank waits for a host event after publishing.
A layer can have two events: first the pages, then the expert results.
A step that reuses its page claims skips just the first event.

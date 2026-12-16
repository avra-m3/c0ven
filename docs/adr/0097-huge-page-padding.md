# ADR-0097: keep CPU lookups in reserved page padding

**Status:** draft. Extends [ADR-0093](0093-hugetlb-host-pool.md).
**Revisit when:** KV and the embedding no longer share a lifetime.

## Decision

At first load, the CPU can use space between a payload and the end of its last reserved page.
The n-gram row cache follows the full table. The token embedding follows streamed KV. Each must
fit in full, including alignment. Neither changes the order or size of the reservations. The
reported payload remains the primary allocation. The mapped byte count includes the padding.

This keeps a CPU lookup from waiting for a file page or a swapped cache row. The embedding is
read directly from the shard in bounded chunks. The two lookups remain valid across sleep.
Neither pointer is passed to a card. If there is no room, the cache uses ordinary memory and
the embedding uses its file mapping, independently.

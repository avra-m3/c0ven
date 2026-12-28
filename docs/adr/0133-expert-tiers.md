# ADR-0133: place routed experts in VRAM, host memory or checkpoint files

**Status:** draft. Supersedes [ADR-0023](0023-two-cards-tensor-split.md) item 5 in part
and the disk exclusion in [ADR-0107](0107-shared-model-abstractions.md).
**Revisit when:** expert weights can change after load.

## Decision

The planner first budgets card slots. It subtracts the host working set and staging buffers
before assigning the remaining experts to the arena. The host limit includes a 5 GiB reserve
against available RAM. An explicit ordinary-memory limit can lower the budget. The arena can
also use reserved huge pages. Experts that fit neither budget stay in their checkpoint files.

Each layer fills its tiers in routing order, breaking ties by expert ID. The C API passes
per-layer host caps and a bound on huge-page pieces for the arena. A cold read leases a slot
in a bounded direct I/O ring. Foreground work and promotions have separate slots, so neither
can hold all the buffers while waiting for the other.

The swap policy ranks promotions from disk or RAM into VRAM and from disk into RAM.
A promoted expert displaces a colder one to its former tier. Demotion to disk writes nothing:
the original checkpoint span remains valid. Workers can fetch promotions and copy victims
while decode still uses the old map. A new map takes effect between steps, after all ranks
finish the transfer. Host readers keep a valid copy until the move into the arena completes.

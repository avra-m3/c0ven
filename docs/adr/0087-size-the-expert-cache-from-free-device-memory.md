# ADR-0087: size the expert cache from free device memory

**Status:** draft, 2026-12-06. Extends [ADR-0027](0027-the-c-abi-as-the-core-was-optimised.md), item 3.
**Revisit when:** the driver can reserve device memory atomically or report the cost of recording the model's work.

## Context

The core counts the bytes it requests for weights and buffers. That count excludes the driver's own allocations and
memory held by other processes. Subtracting it from device capacity can therefore leave less than the requested
reserve, even when the core's allocations fit its budget.

## Decision

1. Flash-Next and Qwen4 use Sysman's free device-local bytes after the fixed allocations and before the expert cache.
   Match the separate Sysman and compute device lists by PCI address. Refuse the load if free memory cannot be read.
2. Subtract the interim reserve (512 MiB by default) and use the least budget across the cards. Allow for staging and,
   with KV sharing, the blocks that back the full KV pool. Keep the capacity-minus-tracked reading in the fit report.
3. Sample after buffers exist, after recording, and after the warm-up prompt. Before open or wake completes, require
   positive free bytes at least as large as that load's largest sampled drop. On a cold shortfall retry once with a
   smaller budget, using the largest per-card deficit rounded up with an extra allocation unit. A wake caps the cache
   at its cold budget and initially holds back its last successful load's measured growth because some driver
   allocations survive sleep. The wake passes its own READY check or returns to sleep with an error.

## Options not chosen

- Size from tracked bytes with a fixed margin for the driver. The driver's use changes with the load and with other
  processes.
- Shrink the loaded cache. KV sharing reassigns blocks within the pool, and the fixed cache has one device allocation
  per layer. Shrinking both paths would also change host staging and the recorded work that refers to the cache.

## Consequences

The number of cached experts can change between starts. A cold retry can take a second model load. The READY check
covers the sampled startup stages. Work that did not run during startup and other processes can still use more memory.

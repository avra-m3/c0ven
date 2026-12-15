# ADR-0093: central huge-page host pool for arena, n-gram, streamed KV, and checkpoints

**Status:** draft. 2026-12-15. Supersedes item 7 of [ADR-0070](0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md).
**Revisit when:** Level Zero can import `MAP_HUGETLB` mappings on two cards without resetting a device, or a new large host-resident pool is added outside `HostPool`.

## Context

- [ADR-0066](0066-the-arena-may-take-reserved-huge-pages.md) placed the expert arena in reserved 1 GiB huge pages (`MAP_HUGETLB`), and [ADR-0070](0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md) gave the remaining reserved huge pages to the n-gram table or row cache. Both allocated `MAP_HUGETLB` directly from separate code paths.
- Models whose experts fit in VRAM (such as Qwen4 on two 24 GiB cards) leave an empty arena, so after the n-gram table takes its share, gigabytes of reserved huge pages remain idle while streamed KV (**computed** 5.31 GiB for 524,288 KV tokens across four slots, `tools/plan.py`) and conversation checkpoints (**computed** 0.50 GiB for eight checkpoints, `tools/plan.py`) still come from ordinary pinned host RAM (`zeMemAllocHost`).
- On a host with a large static huge-page pool (`vm.nr_hugepages`), ordinary `MemAvailable` is tight. Putting **computed** 5.81 GiB of streamed KV and checkpoints in ordinary pinned RAM pushes ordinary `MemAvailable` below the operating floor even when reserved huge pages sit free.
- Importing `MAP_HUGETLB` memory into Level Zero (`zexDriverImportExternalPointer` / `memmap_sysmem`) cannot be used for GPU-accessible KV or checkpoint buffers because external host imports reset cards in two-card configurations ([ADR-0035](0035-the-arena-in-the-engines-own-memory.md)).

## Decision

1. **Central `HostPool`:** One `engine::HostPool` owns every `MAP_HUGETLB` mapping in the core (`arena`, `ngram`, `kv`, `checkpoints`) through named `HostSlab` allocations and accounts for payload bytes and page-rounded mapped bytes. No model or subsystem calls `mmap(..., MAP_HUGETLB, ...)` directly.
2. **Strict priority order (ADR-0070 preserved):** With `--hugepages`, `engine/memory_plan.py` budgets free reserved huge pages in fixed order:
   1. expert arena (at its largest bound),
   2. n-gram table or row cache (`--ngram-ram auto`),
   3. target streamed KV pool (whole-slab: only when remaining reserved huge pages hold the full target KV payload),
   4. conversation checkpoints (whole-slab: only when remaining reserved huge pages hold the full checkpoint payload).
   Draft KV remains in `zeMemAllocHost` so the drafter's direct device paths stay unchanged.
3. **Staged transfers without external imports:** Neither `kv` nor `checkpoints` slabs are imported into Level Zero.
   - **Checkpoints:** `save_slot` and `load_slot` copy between card VRAM and a single persistent `zeMemAllocHost` bounce buffer, then `memcpy` to or from the `HostPool` checkpoint slab on the CPU.
   - **Streamed KV:** Small persistent `zeMemAllocHost` staging buffers bridge each card and the `HostPool` KV slab.
     - Prompt path: short chunks pack newly written cells into a staging buffer and copy into the slab; long chunks write new KV cells to a host-flush staging buffer and read older KV pages in coalesced tiles through per-card worker threads.
     - Decode path: `attn_prep_staged` writes newly computed KV cells to a small per-step output buffer flushed on the CPU after the step; `kvs_claim_staged`, `kvs_wait_staged`, and `kvs_gather_staged` use a single-writer doorbell (`kvs_req_` / `kvs_ans_`) so the host poll thread copies missed pages from the slab into a staging buffer before the card gathers them into its resident ring.
   - When `kv_huge_bytes == 0` or the slab allocation falls back to ordinary memory, the model uses the existing direct `zeMemAllocHost` KV buffers and kernels unchanged.
4. **C ABI version 27:** `engine_config` adds `kv_huge_bytes` and `checkpoint_huge_bytes`; `engine_info` adds `arena_huge_bytes`, `kv_huge_bytes`, `checkpoint_huge_bytes`, and `huge_pages_mapped_bytes`. The memory plan and fit report (`fit_hugetlb`) account for all four pools apart from ordinary `MemAvailable` and `memory.max`.
5. **Sleep and wake:** Sleep releases the checkpoint slab (as it releases ordinary checkpoints) and keeps the arena, n-gram, and KV slabs; wake reloads the cards' weights and then reallocates checkpoints (so the bounce buffer can size itself from the loaded cards).

## Why

- Staging through small `zeMemAllocHost` buffers avoids external pointer imports entirely while keeping 100% of the multi-gigabyte KV and checkpoint backing out of ordinary RAM.
- Keeping the ADR-0070 budget order guarantees that arena-heavy models (such as Flash-Next) keep every reserved huge page they already use for the expert arena and n-gram row cache, while models with spare huge pages reclaim ~5.8 GiB of ordinary `MemAvailable`.
- Requiring whole-slab fits for KV and checkpoints keeps address arithmetic simple and avoids mixed-tier KV page tables.

## Options not chosen

- **Importing `MAP_HUGETLB` KV buffers into Level Zero.** External imports are unsafe across two cards ([ADR-0035](0035-the-arena-in-the-engines-own-memory.md)).
- **Partial KV placement (some pages in huge pages, some in `zeMemAllocHost`).** Adds per-page tier branching to every prompt tile and decode gather for little benefit when 1 GiB pages are already coarse.
- **Letting KV preempt the n-gram row cache.** Would shrink Flash-Next's n-gram row cache and regress SSD-read latency on deployments tuned for ADR-0070.

## Consequences

- Models whose arena and n-gram table leave enough reserved huge pages move streamed KV and checkpoints into `MAP_HUGETLB`, dropping ordinary engine RSS to under 1 GiB while keeping `Swap` at 0.
- The staged KV path adds small persistent `zeMemAllocHost` staging buffers (*estimate*: ~20-40 MiB per card) and CPU `memcpy` traffic on KV cache misses and prompt flushes; steady-state decode hits in the VRAM resident ring bypass staging completely.
- ABI version increments from 26 to 27.

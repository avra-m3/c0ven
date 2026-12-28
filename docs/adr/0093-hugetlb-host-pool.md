# ADR-0093: central huge-page host pool for arena, n-gram, streamed KV, and checkpoints

**Status:** draft. 2026-12-15. Supersedes item 7 of [ADR-0070](0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md).
Item 2 in part superseded by [ADR-0132](0132-streamed-kv.md).
**Revisit when:** Level Zero can import `MAP_HUGETLB` mappings on two cards without resetting a device, or a new large host-resident pool is added outside `HostPool`.

## Context

[ADR-0066](0066-the-arena-may-take-reserved-huge-pages.md) gives the expert arena first claim on reserved huge pages. [ADR-0070](0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md) gives the n-gram table or its row cache the next claim.

When the experts fit in VRAM, the arena can be empty. A host can then have spare huge pages but too little ordinary memory for streamed KV and checkpoints. For Qwen4 on two cards with four slots, 524,288 KV cells and no draft, the *estimate* from `engine.models.qwen4.setup.open_config` is 5.31 GiB for target KV (10,880 B per cell) and 0.50 GiB for eight checkpoints (66,453,504 B each).

Importing `MAP_HUGETLB` memory into Level Zero (`zexDriverImportExternalPointer` / `memmap_sysmem`) cannot be used for GPU-accessible KV or checkpoint buffers because external host imports reset cards in two-card configurations ([ADR-0035](0035-the-arena-in-the-engines-own-memory.md)).

## Decision

1. **Central `HostPool`:** One `engine::HostPool` owns every `MAP_HUGETLB` mapping in the core. It counts payload and mapped bytes for the arena, n-gram table or cache, KV and checkpoints. KV and checkpoints each use a `HostSlab`.
2. **Strict priority order (ADR-0070 preserved):** With `--hugepages`, `engine/memory_plan.py` budgets free reserved huge pages in fixed order:
   1. expert arena (at its largest bound),
   2. n-gram table or row cache (`--ngram-ram auto`),
   3. target streamed KV, when all cards support host flag polling and the full slab fits,
   4. conversation checkpoints (whole-slab: only when remaining reserved huge pages hold the full checkpoint payload).
   Draft KV stays on the cards, outside this pool.
3. **Staged transfers without external imports:** Neither `kv` nor `checkpoints` slabs are imported into Level Zero.
   - **Checkpoints:** `save_slot` and `load_slot` copy between card VRAM and a single persistent `zeMemAllocHost` bounce buffer, then `memcpy` to or from the `HostPool` checkpoint slab on the CPU.
   - **Streamed KV:** Small persistent `zeMemAllocHost` staging buffers bridge each card and the `HostPool` KV slab.
     - Prompt: each card's worker copies new cells into the slab. It fetches selected cells for short runs and contiguous tiles of older pages for long runs.
     - Decode: `attn_prep_staged` writes new cells to a per-step output buffer. `kvs_claim_staged` publishes misses to the CPU. For a miss, the CPU flushes the new cells, copies the requested pages to staging and signals `kvs_wait_staged`. The card then reads them with `kvs_gather_staged`. The CPU flushes any remaining new cells at the end of the step.
   - When `kv_huge_bytes == 0` or the slab allocation falls back to ordinary memory, the model uses the existing direct `zeMemAllocHost` KV buffers and kernels unchanged.
4. **C ABI version 27:** `engine_card.host_flag_polling` reports polling support. `engine_config` adds `kv_huge_bytes`, `checkpoint_huge_bytes` and `huge_fallback_bytes`. With `ENGINE_CONFIG_LIMIT_HUGE_FALLBACK`, the core checks the combined ordinary memory needed for failed KV and checkpoint mappings before pinning it. `engine_info` adds `arena_huge_bytes`, `kv_huge_bytes`, `checkpoint_huge_bytes` and `huge_pages_mapped_bytes`. The fit report (`fit_hugetlb`) counts reserved pages separately from ordinary memory.
5. **Sleep and wake:** Sleep releases the checkpoint slab (as it releases ordinary checkpoints) and keeps the arena, n-gram, and KV slabs; wake reloads the cards' weights and then reallocates checkpoints (so the bounce buffer can size itself from the loaded cards).

## Why

- Staging through `zeMemAllocHost` buffers keeps the slab backing outside ordinary memory without importing it into Level Zero.
- The placement order preserves the arena and n-gram budgets on models such as Flash-Next.
- Requiring whole-slab fits for KV and checkpoints keeps address arithmetic simple and avoids mixed-tier KV page tables.

## Options not chosen

- **Importing `MAP_HUGETLB` KV buffers into Level Zero.** External imports are unsafe across two cards ([ADR-0035](0035-the-arena-in-the-engines-own-memory.md)).
- **Partial KV placement (some pages in huge pages, some in `zeMemAllocHost`).** Adds per-page tier branching to every prompt tile and decode gather for little benefit when 1 GiB pages are already coarse.
- **Letting KV preempt the n-gram row cache.** Would shrink Flash-Next's n-gram row cache and regress SSD-read latency on deployments tuned for ADR-0070.

## Consequences

- Only the payload of a mapped slab leaves the ordinary memory budget. Huge-page rounding affects the reserved pool, not the ordinary memory saved.
- Prompt tiles, short-run cells, decode misses and checkpoint transfers need ordinary pinned buffers. Their size depends on the model, card split and prompt chunk size (`Model::init_kv_host` and `max_fixed_state_region`). A decode hit avoids a page fetch but still writes new cells back to the slab.
- Clients need the version 27 ABI.

# ADR-0107: shared model abstractions with model-level eject hatches

**Status:** draft, 2026-12-26. Extends [ADR-0024](0024-repository-layout.md) item 1 for `core/models/shared/` and
`engine/models/shared/`, extends [ADR-0085](0085-the-target-binds-its-drafter.md), and supersedes
[ADR-0086](0086-isolate-the-qwen4-model.md) item 6 in part as each subsystem migrates off `QWEN_MODEL`
double-compilation.
**Revisit when:** a shared subsystem forces a model to pay a measurable step or prompt regression over a
model-private implementation, or a fourth architecture needs a capability the layered hooks cannot express.

## Context

Three decoder architectures live in `core/models/` and `engine/models/`: `qwen4exp`, `qwen4` and `nemochonk`.
Adding a model currently copies or re-implements subsystems that share the same rules across architectures:

- **MTP drafting:** `core/models/nemochonk/model.cpp` (`NanoDrafter`) duplicates the catch-up and chained
  proposal loop of `core/models/shared/qwen-family/mtp_drafter.cpp` (`MtpDrafter`), differing only in whether
  prompt catch-up submits the terminal row alone, the per-slot context bound and the token budget.
  `qwen4exp/mtp.cpp` and `qwen4/mtp.cpp` duplicate the recorded pass and candidate readback.
- **DFlash drafting:** `dflash_drafter.{h,cpp}` lives under `qwen-family/` although block-draft orchestration is
  model-agnostic. `qwen4exp/dflash.cpp` and `qwen4/dflash.cpp` duplicate the safetensors header reader,
  `config.json` validation, weight sharding, ring updates and recorded pass execution.
- **Expert movements:** adaptive swap selection (`swap.cpp`) and dynamic 2 MiB VM block sharing between KV pools
  and expert caches (`kv_share.cpp`) compile twice via the `QWEN_MODEL` macro and `#include "model_impl.h"`,
  binding them to the Qwen `Model` class layout. `nemochonk` implements its own placement, residency, staging and
  miss path and stubs out `swap_round()`.
- **State and setup:** checkpoint/page-table helpers (`state.cpp`) also rely on `QWEN_MODEL` double-compilation,
  and `engine/models/qwen_family.py` imports directly from `engine.models.qwen4exp.*`.

## Decision

1. Architecture-independent model subsystems live in `core/models/shared/` (namespace `engine::shared`) and
   `engine/models/shared/`. `core/models/shared/qwen-family/` keeps only Qwen-specific semantics (PLE n-gram
   hashing, M-RoPE, Qwen fixed-state layout, and Qwen-specific weight layouts).
2. Each shared subsystem splits into two layers so a model can adopt the default or eject where a faster
   strategy exists:
   - **Policy and orchestration:** pure C++ state machines with no dependency on a model's `Model` or `Card`
     struct: `MtpDrafter` (`MtpPolicy`), `DflashDrafter` (block-draft proposal loop and context-plan builder),
     `SwapPolicy` with `LayerSlots` (`choose_swaps`, `decay_routing`, `plan_cache_eviction`, `plan_cache_refills`,
     `compact_evicted_slots`), and `VmRegion` / `VmRemapper` (block accounting and background remapping).
   - **Execution and backing:** reusable loaders and device-pass drivers parameterized by narrow value structs
     or hook interfaces: `MtpPasses`, `DflashPasses`, `DflashFile`, `DflashShape`, `DflashCardBuffers`,
     `DflashPassConfig`, `DflashCandidateView`, `CheckpointSlab`, and `PageTableLayout`.
3. Models retain three eject hatches at every subsystem:
   - **Configure:** supply policy parameters (for example, `MtpPolicy::prompt_terminal_only`, `use_slot_end`,
     `chain_reserve`, `DflashDrafter`'s feature kind and prompt window, `SwapPolicy`, or fixed expert placement
     per [ADR-0105](0105-fixed-expert-placement.md)).
   - **Override execution:** keep the shared policy/orchestration class and provide a model-specific pass or
     backing implementation (for example, `nemochonk` keeps its MXFP4/MQA `MtpPasses` while sharing
     `MtpDrafter`, or a model supplies custom fused DFlash kernels behind `DflashPasses`).
   - **Full eject:** bypass the shared subsystem completely and implement `engine::Drafter` or `Model::swap_round`
     directly when the model's strategy does not fit the shared contract.
4. New shared C++ sources compile once into `engine_core`. No new file may use `QWEN_MODEL` or include
   `model_impl.h` by bare name. The existing `QWEN_MODEL` object-library sources (`kv_share.cpp`, `mtp_weights.cpp`,
   `state.cpp`, `swap.cpp`) remain permitted under [ADR-0086](0086-isolate-the-qwen4-model.md) item 6 until a
   follow-up migration retires them.
5. `engine/models/shared/` holds shared Python helpers (`dflash.py`, `open_config.py`) without importing from a
   specific model package. `open_config.py` avoids the filename `setup.py` so `engine.models.<arch>.setup`
   discovery never treats `shared` as a model architecture. `engine/models/qwen_family.py` retains Qwen-specific
   imports from `engine.models.qwen4exp.*` for now.

## Options not chosen

- **One monolithic `BaseModel` class:** forces every architecture into one `Card` and layer-loop layout, which
  breaks `nemochonk`'s modular `Residency`/`Mixers`/`Moe` design and prevents per-model fused kernels.
- **Keep `QWEN_MODEL` macro double-compilation for new models:** requires every model to mirror `qwen4exp`'s
  private member names, hides interfaces behind preprocessor macros and multiplies compile time.
- **Unify OpenCL kernel entrypoints alongside host code:** [ADR-0084](0084-shared-kernel-headers.md) already
  shares inline OpenCL building blocks in `kernels/shared/` while preserving model-private kernel signatures and
  fused epilogues.

## Consequences

- `MtpDrafter` replaces both `engine::qwen_family::MtpDrafter` and `nemochonk`'s `NanoDrafter`.
- `DflashDrafter`, `DflashFile`, `DflashCardBuffers` and `df_submit_pass` live in `core/models/shared/`,
  removing duplicate safetensors loading, config validation, weight sharding and submission logic from `qwen4`
  and `qwen4exp`.
- `expert_movement.{h,cpp}`, `kv_vm.h`, `checkpoints.h`, and `engine/models/shared/{dflash,open_config,turns}.py`
  provide tested cross-family building blocks without locking any model out of a faster private path.
- Remaining follow-up work (retiring `QWEN_MODEL` double-compilation, sharing MTP recording/readback, and
  removing `qwen_family.py`'s `qwen4exp` imports) stays tracked separately per [ADR-0014](0014-no-plans-in-docs.md).

## Landed on `v1.0`

- **Drafting:** `MtpDrafter` (shared by `qwen4exp`, `qwen4`, and `nemochonk`), `DflashDrafter`, `DflashFile`,
  `df_load_card` / `df_submit_pass`, `DraftVocab` (`core/models/shared/draft_vocab.h`, enabled for both Qwen models),
  and `mxfp4_head` (`core/models/shared/mxfp4_head.h`, used by Nano and opt-in via `ENGINE_DFLASH_MXFP4_HEAD=1` for
  Qwen DFlash).
- **Expert movement:** `core/models/shared/expert_movement.{h,cpp}` (`LayerSlots`, `SwapTables`, and `eligible_in`
  mask keeping disk-tier experts out of RAM-to-VRAM swaps) and `core/models/shared/kv_vm.h`. `OpenConfig::allow_swaps`
  decouples adaptive swaps from `SHARE_KV` so models with `fixed_placement` enabled (such as `nemochonk`) run live
  adaptive swaps and VM-backed KV sharing via `core/models/shared/kv_share_vm.h` (`KvShareVm`) when not deterministic.
- **Checkpoints and page state:** `CheckpointSlab`, `validate_page_table_write`, and `validate_page_ids` in
  `core/models/shared/checkpoints.h`, used by both `qwen-family/state.cpp` and `nemochonk/mixers.cpp`.
- **Python setup and prefix caching:** `engine/models/shared/{dflash,open_config,turns}.py`, with `nemochonk` using
  Tekken v15 turn and long-system checkpoint boundaries alongside `qwen4exp`.
- **Nano parity and efficiency:** KV disk tier (`kv_page_bytes`/`read_pages`/`write_pages`, `SUPPORTS_KV_DISK = True`),
  `sleep()`/`wake()` preserving host experts and arena, adaptive swaps preserving pre-split two-card arena layout, and
  power-of-2 bucketed sparse decode/draft command-list replay (`4k..128k`).

# ADR-0125: architecture kernel profiles and layout abstraction

**Status:** draft, 2026-12-26. Extends [ADR-0024](0024-repository-layout.md) item 1 for `kernels/arch/` and
`core/ze/arch.h`, extends [ADR-0081](0081-cache-ggml-and-kernels-across-builds.md) item 2 for per-family SPIR-V
and options, extends [ADR-0107](0107-shared-model-abstractions.md) to hardware kernel dispatch, and supersedes
[ADR-0082](0082-intel-arc-alchemist-support.md) items 1 and 2 in part.
**Revisit when:** an architecture family needs a non-Level-Zero runtime, or per-architecture dispatch adds
measurable list-recording or step latency over direct calls.

## Context

The engine targets Intel Battlemage (`xe2`) and Alchemist (`xe_hpg`) across three decoder architectures
(`qwen4exp`, `qwen4`, `nemochonk`). Future Intel Xe generations share the same Level Zero runtime with
different XMX lane counts, block-IO instructions, register budgets and cache sizes.

Today architecture differences are encoded as a binary Alchemist flag across the build, kernels and host code:

- `cmake/kernels.cmake` hardcodes two SPIR-V directories (`ENGINE_KERNEL_SPIRV_DIR`,
  `ENGINE_KERNEL_HPG_SPIRV_DIR`), one `SOURCE_HPG` override and uniform build options per module. Xe2-only
  modules compile dummy stubs on Alchemist, and Battlemage-only variants (`_wide`, `_banded`) build for every
  chip.
- `kernels/` mixes `xmx.h` header selection, sibling `*_hpg.cl` files, inline `#ifdef ENGINE_HPG` branches and
  stub entry points.
- Model code hardcodes Xe2 work-group sizes (`kSgSize = 16`, `Q_ATT_XMX_SG = 16`, `ff / 64`) and checks
  `Card::is_hpg()`, `Card::ip() == "20.1.0"` and `Card::device_id == 0xe211` directly. Alchemist kernels must
  emulate Xe2 launch geometry rather than use native 8-lane tiles.
- Weight loading assumes one device layout per type (row-major 16-bit matrices and SoA `runs`), forcing
  Alchemist GEMM kernels to transpose weight tiles through local memory on every inner-loop step.

## Decision

1. **Architecture profiles (`core/ze/arch.h`).** Each `ze::Card` carries a `ze::ArchProfile` derived from
   `ip_version`, `device_id` and environment overrides:
   - `ArchFamily` (`xe_hpg`, `xe2`, `xe3`, extensible to later generations) and its canonical directory name;
   - hardware geometry and ISA capabilities (`vector_sg`, `xmx_sg`, `dpas_m`, `dpas_k`, `has_block2d`,
     `has_tf32_xmx`, `has_dpas_first_wa`);
   - runtime quirk flags (`host_flag_polling`, `writeback_mapping`, `copy_2d_arena`);
   - SKU and family tuning flags (`prefer_qgemm_wide`, `prefer_qgemm_down_bands`, `prefer_split_hc_combine`,
     `prefer_hpg_short_matvec`, `supports_chunked_wy`).
   `Card::is_hpg()` remains as a thin helper over `arch_family_from_ip(ip_version) == ArchFamily::xe_hpg`, and
   `Card::profile()` returns `arch` or derives a default profile from `ip_version` and `device_id` for tests.

2. **Family-indexed kernel tree and build (`cmake/kernels.cmake`, `kernels/arch/`).**
   - Architecture-specific primitive headers and core kernels live under `kernels/arch/<family>/` (starting with
     `xe2` and `xe_hpg`). `cmake/kernels.cmake` adds `-I kernels/arch/<family>` and `-DENGINE_ARCH_<FAMILY>`
     when compiling each family's SPIR-V.
   - Model-private kernels that differ by architecture live under `kernels/models/<model>/<family>/`; shared
     kernels remain in `kernels/models/<model>/` and shared inline headers remain in `kernels/shared/`.
   - `engine_add_kernel_module` accepts `FAMILIES <list>`, `SOURCE_<FAMILY> <file>` and
     `OPTIONS_<FAMILY> <opts...>`. Modules that require features a family lacks omit that family instead of
     compiling stub entry points.
   - CMake emits per-family SPIR-V and `.options` files (`kernels/spirv/<family>/<name>.{spv,options}`),
     per-chip AOT binaries (`kernels/<ip>/<name>.bin`), and a `kernels/families.txt` manifest. `ze::Library`
     reads the manifest and exposes `arch(card)` and `has_module(card, module)`.

3. **Kernel layout descriptors (`core/models/shared/kernel_layout.h`).** Shared kernel families (`gemm`,
   `mv_xmx_bf16`, `matvec`, `moe`, `qgemm`) and model attention and mixer launchers select their module, entry
   point, tile dimensions, work-group geometry and banding through pure value structs (`GemmLayout`,
   `MvXmxLayout`, `QuantMatvecLayout`, `MoeDecodeLayout`, `QgemmLayout`, `PromptAttnLayout`, `VisionAttnLayout`,
   `GdnPromptMode`, `HcCombineMode`) resolved from `ze::ArchProfile` at command-list recording time. Models keep
   the ADR-0107 eject hatches: configure policy inputs, override a descriptor, or dispatch a model-private
   per-family kernel directly.

4. **Device weight layout contract (`shared/weight_layout.h`, `core/load/weight_layout.h`).** Card-resident
   matrices record a `WeightLayout` (`WL_ROW_MAJOR`, `WL_QUANT_RUNS`, `WL_QUANT_FILE`, and optional
   architecture-specific packed layouts such as `WL_VNNI_8x16`). Weight packing and byte sizing go through
   `pack_weight` and `packed_weight_bytes`, chosen per `(ArchProfile, WeightRole, quant_type)`. Host-resident
   expert arenas remain `WL_QUANT_FILE` so CPU miss workers and staging copies stay unchanged.

5. **Zero-regression migration rule.** Structural refactors (items 1 to 4 with existing `WL_ROW_MAJOR` and
   `WL_QUANT_RUNS` layouts) preserve Battlemage (`20.1.0`) compiled module behavior before any new
   architecture-specific layout (such as pre-packed Alchemist weights or native 8-lane tiles) is enabled.

## Options not chosen

- **Keep `SOURCE_HPG` and add `SOURCE_XE3`, `ENGINE_KERNEL_XE3_SPIRV_DIR`:** duplicates CMake, `Library` and
  preprocessor plumbing linearly with every GPU generation and forces non-Xe2 kernels to emulate Xe2
  work-group geometry.
- **Virtual `Backend` or `KernelRunner` hierarchy:** adds indirection across recorded command lists and conflicts
  with model-specific fused kernels such as `nemochonk`'s `mv_xmx_bf16_ks_gdp6` and Qwen's fused hyper-connection
  epilogues. Value-struct layout descriptors resolved during list recording add zero runtime overhead.
- **Cross-vendor abstraction (CUDA, ROCm, Vulkan):** out of scope for Level Zero
  ([ADR-0001](0001-level-zero-from-scratch.md),
  [ADR-0056](0056-the-aim-is-the-fastest-performance-on-battlemage.md)) and hides Intel XMX, SLM and block-IO
  primitives.

## Consequences

- Adding an Intel Xe generation touches one `ArchFamily` entry, one `kernels/arch/<family>/` directory and one
  CMake family mapping instead of branching across every model file.
- Xe2-only modules stop compiling dummy stubs for Alchemist, reducing build time and `serve` image size.
- Alchemist and future architectures can adopt native work-group or tile sizes and pre-packed VRAM weight
  layouts incrementally in isolated, measured pull requests without disturbing Battlemage.

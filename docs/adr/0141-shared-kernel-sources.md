# ADR-0141: compose model modules from shared OpenCL sources

**Status:** draft. Extends [ADR-0084](0084-shared-kernel-headers.md) and
[ADR-0125](0125-architecture-kernel-layouts.md). Supersedes
[ADR-0086](0086-isolate-the-qwen4-model.md) item 2 in part.
**Revisit when:** a shared entry point needs a different signature or work-group layout for a caller.

## Decision

Each model chooses its module names, build options and host launches. Models with the same launch
contract can compile the same `.cl` source from `kernels/shared/`. A module that shares only some
entry points includes their `.cl` source directly. Headers expose inline operations and layouts only.

The [build rule](../../cmake/kernels.cmake) tracks shared sources and the owning model's layout
even when the module has no private source. The caller can replace the source for one model or
GPU family without changing the others.

## Examples

The [DFlash block passes](../../kernels/shared/dflash_passes.cl) compile beside each model's feature
taps. The Qwen prompt modules share [short rows and index scores](../../kernels/shared/qwen-family/prompt_rows.cl).
Each GPU family supplies its own long-row attention kernel.

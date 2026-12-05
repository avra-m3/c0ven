# ADR-0084: prefer a bundled MTP layer to a separate MTP directory

**Status:** draft, 2026-12-05. Supersedes the directory-only choice in
[ADR-0029](0029-the-engine-process-drafts-and-swaps.md), items 2–3, and
[ADR-0050](0050-dflash-2-drafts.md), items 1–2.
**Revisit when:** an engine needs more than one prediction block, or a model has more than one usable bundled head.

## Context

A GGUF may hold the model and its MTP weights in the same shards. Reading those weights does
not require a separate download. The GGUF's block count then includes prediction blocks
that the decoder must skip even when drafting is disabled.

## Decision

1. The engine and the memory planner use the same choice of draft source. An explicit
   disable or path takes precedence. In automatic selection the model's alternative drafter
   keeps its place; a bundled MTP head takes precedence over an external MTP directory.
2. Each model identifies the layouts it can draft with. The shared selector does not interpret
   model tensors. A model without a bundled MTP reader keeps its existing drafter.
3. The native MTP path accepts the target GGUF as its weight source. Read from its mapped
   shards into the drafter's usual card layout. Keep a null path as the C caller's
   explicit choice to decode without drafting.

See [model files](../MODEL_FILES.md#the-mtp-layer) for the Qwen layout.

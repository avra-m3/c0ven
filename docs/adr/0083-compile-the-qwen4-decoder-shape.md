# ADR-0083: compile the Qwen4-35B-A3B shape from the existing decoder kernels

**Status:** draft, 2026-12-05. Extends [ADR-0063](0063-a-kernel-module-for-each-expert-count.md) and
[ADR-0064](0064-the-kernels-sizes-have-one-header-the-core-reads-the-file.md), item 5.
**Revisit when:** another shape uses the same architecture key, or measurements on the cards favour a different tile.

## Context

Qwen4-35B-A3B uses the same operations as Flash-Next. Its [GGUF](../model/tensors-Qwen4-35B-A3B-UD-Q4_K_XL.json)
declares the same architecture, `qwen4exp`. The 256-expert Flash-Next Coder and Qwen4 files need different kernels:
their embedding widths, query head counts, hyper-connection ranks and numbers of experts used by each token differ.
The published Qwen4 file also packs pairs of projections along their rows
([llama.cpp's graph](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp)).

## Decision

1. Build the Qwen4 shape as a set of modules from the same OpenCL sources. Select it by embedding width and validate
   its other compiled dimensions together before loading the cards. The quantised products, Gated DeltaNet and vision
   kernels that do not depend on these dimensions keep their existing binaries.
2. The loader presents packed projections as rows of the original matrices. A packed hyper-connection down and inject
   already has the layout their shared product reads. The last vision projection writes one text embedding per image
   token and must match the width of the decoder.
3. Only decoder blocks count towards the layer schedule or expert budget. A GGUF that includes prediction blocks
   declares them in `nextn_predict_layers`. Drafting uses a separate set of matching weights
   ([model files](../MODEL_FILES.md#qwen4-35b-a3b)).
4. The bundled expert routing counts apply to Flash-Next. Qwen4 starts with experts in id order unless the caller
   supplies a profile.

## Consequences

There is no new model registry entry or per-token shape switch. Flash-Next keeps its existing module names and sizes.
The engine's memory allowance for working buffers still uses the Flash-Next estimate until there is a measurement
for Qwen4.

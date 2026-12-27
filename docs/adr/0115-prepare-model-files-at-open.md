# ADR-0115: A model may prepare native files at open

**Status:** draft, 2026-12-28. Supersedes [ADR-0104](0104-nemochonk-loads-from-safetensors.md) item 2
for indexed Qwen Transformers checkpoints. Extends [ADR-0107](0107-shared-model-abstractions.md).
**Revisit when:** a target reads BF16 Qwen experts and the n-gram table directly.

## Context

The Qwen cores use split, quantised weights. A Transformers checkpoint stores full BF16 matrices and
combines the gate and up projections. The planner needs the sizes after conversion before it opens a device.

## Decision

1. A model setup can supply a preparation function on its open configuration. It returns the native
   configuration before the core opens. The planner uses the same layout without writing model files.
2. Qwen setups describe each tensor by its name, shape, native type and a source of chunks. A shared
   writer packs each selected component under a lock. Only a complete directory becomes visible to
   other processes. Its key includes the source files' identities and the layout version.
3. Keep the direct path for native formats. Qwen GGUF and Nano do not use the writer.

## Consequences

The Qwen core uses the same kernels and SSD reads for both sources. The first open needs disk space
for the [packed files](../MODEL_FILES.md#qwen-safetensors). Q8_0 rounding can change model output.

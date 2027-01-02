# ADR-0111: Nano binds GGUF and safetensors to one weight layout

**Status:** draft, 2026-12-28. Supersedes [ADR-0104](0104-nemochonk-loads-from-safetensors.md) item 3
for GGUF input.
**Revisit when:** a new expert format needs different kernels.

## Context

The [Nano GGUF](../MODEL_FILES.md#nemochonk-nano) has the same routed expert codes as the original
checkpoint. [GGML](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/conversion/base.py)
pairs opposite halves of each block and puts its scale first. Nano's kernels pair adjacent values and read
a separate scale plane. The [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/conversion/nemochonk.py)
also groups layers, changes GDP row order and stores connection gates instead of logits.

## Decision

1. The planner and core check the GGUF metadata against Nano's layer schedule. Each format binds the same
   logical tensors before card splitting. The sizes in the plan describe those tensors after conversion.
2. GGUF readers opt in to GGML type 39. Nano restores expert planes in the disk slot before its lease
   reaches the caller, including for an SSD miss. The safetensors loader takes its planes directly.
3. Convert trunk weights to BF16 in bounded slices at load and wake, except for F32 router biases.
   Read GDP projections in native update order. Invert the stored connection gates and decay before
   rounding their parameters to BF16.

## Consequences

The same model runs both containers. Neither requires a second copy on disk. Quantised trunk weights and
rounded connection gates can give different logits from the original safetensors.

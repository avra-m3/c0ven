# ADR-0128: Nano checks the dimensions its kernels use

**Status:** draft. Supersedes [ADR-0104](0104-nemochonk-loads-from-safetensors.md) item 2 for Nano.
**Revisit when:** another shape needs different mixer or routed expert kernels.

## Decision

For indexed Nano checkpoints the planner and core read the vocabulary, dense intermediate
width and layer order from the file. Check the corresponding tensor dimensions before loading.
The dense width is a multiple of 256 up to 12,288. The vocabulary holds the 1,000 special
tokens and 256 bytes and is a multiple of 64 up to 262,144 rows. These alignments keep both
halves of the activation and draft head in whole work groups.

Check the layer counts against the fixed recurrent, replay and expert tables. The split and
routing counts use the file's layer numbers. An expert block shares the preceding mixer's number.
A dense block cannot come first or follow another dense block. On two cards the prompt
uses the same pair of events for embedding and each dense reduction. A mixer or expert
block between them forces a new command list, which resets those events before reuse.
DFlash reads fixed layers, so its target keeps the published schedule and vocabulary.

## Consequences

The dense scratch and logit buffers follow the loaded tensors. The planner keeps the full dense
scratch allowance. The model still refuses sizes embedded in the kernels, including another
residual width or router size. GGUF keeps its [published layout](0111-nano-gguf.md).

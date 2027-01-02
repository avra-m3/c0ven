# ADR-0104: NemoChonk Nano loads from Mistral's safetensors checkpoint

**Status:** draft, 2026-12-24. Item 2 superseded in part by [ADR-0115](0115-prepare-model-files-at-open.md).
Item 3 superseded in part by [ADR-0111](0111-nano-gguf.md).
Extends [ADR-0061](0061-the-core-picks-its-model-by-the-files-architecture.md), item 2,
which selects a model by a GGUF's `general.architecture` only.
Item 4 and the two-card requirement in item 6 superseded by [ADR-0134](0134-shared-card-groups.md).
**Revisit when:** a second safetensors model is added, or a GGUF keeps Nano's MXFP4 experts, routing and draft layer
in a form the engine reads.

## Context

- Mistral publishes [NemoChonk-Nano-95B-A7B-Preview](../model/nemochonk_inventory.md) as four safetensors shards with
  an index, `params.json` and `tekken.json`. The routed experts are packed MXFP4 there, 4.25 bits a value.
- Safetensors files have no architecture key. `params.json` gives the sizes, the layer pattern and the options that
  the kernels are built for.
- The draft layer's last cell of a prefix depends on the token after it, so two requests cannot share that cell.

## Decision

1. A path that is a directory, a `.safetensors.index.json` or a `.safetensors` shard is a safetensors checkpoint.
   Any other path is a GGUF, as before.
2. The control plane and the core each compare `params.json` with the values Nano's code is written for, and open Nano
   only when all of them match. Any other checkpoint is refused.
3. The experts stay in MXFP4 on the cards, in RAM and on disk. MXFP4 is not accepted in a GGUF.
4. Expert placement is fixed at load from the shipped routing profile. There are no swaps while it runs.
5. With the draft layer, a request that reuses a prefix gets its own copy of the prefix's last page, also when the
   page is full. `Model::private_prefix_tail` tells the C ABI, which then accepts a copy of 4 cells.
6. The draft layer runs on two cards only. The context limit is 131,072 tokens, and sleep always ends the engine.

## Options not chosen

- Converting the checkpoint to a GGUF first: a second 63 GB file, and a converter to keep in step with it.
- Reading the architecture from the file name: a renamed directory would open the wrong model or none.

## Consequences

- `core/models/nemochonk/`, `kernels/models/nemochonk/` and `engine/models/nemochonk/` hold the model. The Qwen models
  keep their files, kernels and placement.
- A revision of Nano with other sizes is refused at load, and needs its values added to the check.

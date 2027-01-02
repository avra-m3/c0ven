# ADR-0113: Nano image rows and the host encoder

**Status:** draft. Extends [ADR-0031](0031-images-through-the-prompt-path.md) and
[ADR-0110](0110-shared-vision.md).
Encoder placement and selection superseded by [ADR-0135](0135-streamed-pixtral.md).
**Revisit when:** an encoder on the cards can take the same images within the text model's memory budget.

## Decision

The image layout gives the patch size, whether a patch can hold two frames and any tokens that end
rows. A block's prompt length includes its row ends. Only its projected rows count against the
encoder's limit. The C ABI checks both against the model's layout. A prefix key covers the whole block.

Nano uses a separate [Pixtral pass](../spec/MODEL_VISION.md#nano). It runs on the CPU and reads
the shared weight slab directly, so only the projected rows need pinned memory. The indexed
checkpoint supplies the encoder independently of the text files. An explicit `--vision` enables it.
Without it text requests pay no image weight or buffer allocation.

## Why

A flat block of repeated pad tokens would displace Nano's row ends. Its 14-pixel patches and
channel-major merger also differ from Qwen's. Keeping that computation off the cards leaves the
text model's expert placement in VRAM intact. It can add substantial time before the first token;
the server does not select it automatically.

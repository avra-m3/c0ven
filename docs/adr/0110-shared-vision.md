# ADR-0110: share encoder weights and the Qwen vision pass

**Status:** draft. Extends [ADR-0099](0099-vision-in-spare-pages.md) and
[ADR-0107](0107-shared-model-abstractions.md).
**Revisit when:** an encoder needs a different order of transfers between host and device.

## Decision

A model can use `shared::VisionWeights` without using the Qwen encoder. It gives the padded sizes of its
stages, a budget for reserved pages, and the operations that wait for transfers and copy host bytes.
The [memory plan](../DESIGN.md#6-memory) permits a slab only after higher priority claims.
A zero budget or a failed mapping leaves all stages in pinned memory.

Both Qwen models use one encoder. Each binds the devices that run it, their kernel modules and their
prompt buffers. Flash-Next binds the first group only. A model can instead supply its own encoder and
place the output rows itself. The text step makes no calls to the encoder.

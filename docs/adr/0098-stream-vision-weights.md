# ADR-0098: stream Qwen4 image weights through two host slots

**Status:** draft. Extends [ADR-0031](0031-images-through-the-prompt-path.md).
**Revisit when:** the projector can share a reserved slab without reducing the KV budget.

## Decision

The default encoder keeps the packed weights in pinned memory for repeated images.
A Qwen4 build with `ENGINE_STREAM_VISION_WEIGHTS=ON` keeps two pinned stages instead.
This bounds the weight storage on a server that rarely sees images. Each image pays for
a fresh read of the layer and merger matrices.

Load checks the same tensor types and sizes and keeps the projector open for direct reads.
The CPU packs each stage once for all cards. Before it overwrites a host slot it waits for
every active card to finish copying from it. A card can overwrite its own slot only after
its kernels have finished reading it. These are separate waits.

The aligned disk buffer lives for one image. Only the driver allocations are copy sources,
as in [ADR-0093](0093-hugetlb-host-pool.md). The host plan keeps the default budget.

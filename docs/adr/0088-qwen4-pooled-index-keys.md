# ADR-0088: Qwen4 stores pooled index keys in signed bytes

**Status:** draft, 2026-12-08.
**Revisit when:** the quality check rejects the compressed keys or long-context decode spends more time testing
bounds than it saves in scoring and selection.

## Decision

Each completed block has one signed byte per key dimension and one FP32 scale, the largest absolute component
divided by 127. A zero key has scale zero. Prompt and decode read the same key through the page table. Disk
checkpoints keep that representation. Flash-Next's page format does not change.

Decode rounds each query head to signed integers in `[-16256, 16256]` with a scale of its own. Two base-128
digits fit exactly in FP16. Each digit's dot product with the byte key is an integer of magnitude below
(2^{24}), so XMX can accumulate it exactly in FP32. The kernel combines the two dots in signed 32-bit arithmetic.
A tile takes its keys from one slot and applies each row's own causal limit.

## Which groups decode can skip

Each card scores its first 1,024 complete local blocks. The 513th seed score is a lower bound on the card's
513th score. The extra candidate supplies the partial block when the attention tail needs it.

For each group of 16 logical blocks, a card keeps its smallest and largest signed key byte per dimension and
its largest key scale. For a nonnegative query component, use the maximum; for a negative component, use the
minimum. Summing those integer products bounds each head's dot. ReLU, multiplication by the nonnegative head
scale and addition preserve that order. The sum is nonnegative, so multiplying by the largest key scale gives
an upper bound on the whole group's scores.

Decode skips a group only if its bound is strictly below the seed cutoff. The remaining blocks go to radix
selection in logical order, so equal scores still favor the earlier block. Missing bounds and incomplete groups
are scored in full. Bounds belong to slot mappings: a remap invalidates the affected groups, and a disk restore
discards all bounds. Skipping preserves the selection for the stored keys and queries; quantization itself can
change the selection relative to FP32.

# ADR-0119: bind a standalone Qwen MTP GGUF to its target

**Status:** draft. Extends [ADR-0085](0085-the-target-binds-its-drafter.md).
**Revisit when:** a head needs its own embedding or output projection.

## Decision

A [companion GGUF](../MODEL_FILES.md#the-mtp-layer) supplies one NextN block. Check it against
the target's dimensions and split it like an embedded block. The target owns the embedding and
output projection even when the companion includes copies. The planner counts only the draft
tensors the core uploads.

The loader numbers companion shards after the target shards. A descriptor identifies a staged tensor,
since names such as `blk.0.attn_q.weight` can occur in both files. The same
[direct reader](0032-sleep-the-front-end-stays-the-engine-keeps-the-arena.md) loads both sets at open and wake.

## Why

The standalone files use the embedded tensor layout. They can share the validation, expert packing and
device passes. Copying either vocabulary matrix would spend memory on weights those passes never read.

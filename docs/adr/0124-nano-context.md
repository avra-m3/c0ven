# ADR-0124: Nano uses the checkpoint's context length

**Status:** draft. Supersedes the context limit in [ADR-0104](0104-nemochonk-loads-from-safetensors.md), item 6.
**Revisit when:** a Nano checkpoint trains past 1,048,576 positions.

## Decision

Use the context length in the file, up to 1,048,576 positions. Round the default down to a whole KV page.
Check an explicit limit in the planner and again before the core allocates the cache.
Limit each prompt pass to 131,072 rows. The MoE packet uses 32-bit offsets for the expert
products and shared output of all rows in the pass.

Sparse decode records a list for each power of two from 4,096 positions through the limit.
For a prompt, divide the space for 16,777,216 FP32 scores by the length through the end of the chunk.
Round the row count down to a multiple of 16 and take at most 512 rows per tile.
Size the list's events and the host plans for the smallest tile the slot may need.

## Consequences

The score buffer takes at most 64 MiB per card. A short prompt can still use the full tile in a long slot.
A longer slot needs more KV pages unless it shares a pool the user sized explicitly.

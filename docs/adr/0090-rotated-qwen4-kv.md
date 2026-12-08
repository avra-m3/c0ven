# ADR-0090: optional rotated four-bit KV for Qwen4

**Status:** draft. Would supersede [ADR-0008](0008-kv-cache.md) items 1 and 3 for Qwen4 when four-bit KV is selected.
**Revisit when:** one- and two-card runs establish the format's cost in memory, speed and accuracy.

## Decision

Qwen4 accepts `ENGINE_QWEN4_KV=q4` for a resident target KV pool. The default is `q8`. The indexer and the
drafter keep their own formats. A caller asking the core to stream the four-bit pool gets an error.

After RoPE, each 128-channel half of a key takes a normalized Walsh-Hadamard transform. Values take the same
transform. Each group of 32 coefficients has one FP16 scale and 16 bytes of signed four-bit values, offset by
eight. Queries take the transform after RoPE. Attention applies its inverse to the weighted sum before the gate.

The first four positions and the last 128 at each query use FP16 coefficients. They live in the slot's fixed
checkpoint state. The ring has room for a full speculative step beyond the recent positions. During prefill each
query can read its own batch's new FP16 coefficients; only the end of the run is published to the ring. Other
positions read from the page pool. The page also holds the cold copy of each hot cell, so page copies need only
the packed bytes.

Each packed head stores a check word derived from its FP16 coefficients. A ring entry holds both check words and
the logical position. A miss reads the packed cell. The checkpoint layout distinguishes these pages and the fixed
state from Q8.

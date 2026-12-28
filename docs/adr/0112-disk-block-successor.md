# ADR-0112: include the next token in a disk block key when its last cell needs it

**Status:** draft. Supersedes [ADR-0106](0106-private-prefix-tail.md) item 3 and the sleep rule in
[ADR-0104](0104-nemochonk-loads-from-safetensors.md) item 6.
**Revisit when:** a model needs more than one token past a block to compute its last cell.

## Decision

A model that sets `private_prefix_tail` gets a separate disk folder. Its block key covers the prefix through the
first token after the block. A checkpoint with no such token keeps that block in its own tail file. On restore,
a matching checkpoint in RAM supplies only blocks for which it holds the successor. The last page still gets
a private copy on admission.

An ordinary prefix keeps its existing key and folder. Each model can decline disk storage through
`SUPPORTS_KV_DISK`. All three models release the cards on sleep and keep host weights unless the operator
chooses `--sleep-mode exit`.

## Consequences

Two continuations that differ at the first token past a block cannot read each other's last cell.
A tail may hold a whole block. Disabling drafting to use the disk tier is unnecessary.

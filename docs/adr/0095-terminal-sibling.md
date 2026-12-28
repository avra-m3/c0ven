# ADR-0095: verify a terminal sibling in the same page

**Status:** superseded by [ADR-0130](0130-linear-verification.md). Extends the proposal in [ADR-0085](0085-the-target-binds-its-drafter.md).
**Revisit when:** a fork needs descendants or crosses a KV page.

## Decision

A DFlash proposal can name one alternative to a primary token. The score of a path is the product of
its draft probabilities, an estimate because DFlash scores positions in parallel. A runner-up replaces
the last draft only if its path scores higher than the full primary path. The core keeps the linear
proposal for lookup, shared windows and truncated runs.

The sibling takes the last physical row and stores its own KV and raw key. Both candidate positions
must map to the same page. That makes the sibling's logical position part of the unfinished block
in [ADR-0092](0092-qwen4-qsa-block-selection.md). A sibling never pools a block. The query uses
the shared prefix and the sibling's cell, not the primary's cell or its descendants. Its rotation,
convolution history and n-gram inputs follow the logical path. A second work-group computes the common
DeltaNet prefix from the slot state and applies the sibling instead of the primary.

When the target selects the sibling, its logits give the next token. The model moves its cell and
deferred state inputs over the primary's before the ordinary prefix commit. The DFlash context reads
the promoted features. The original physical row count still bounds the target view. No rejected
suffix enters the next draft. The server does not request forks in a default build.

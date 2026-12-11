# ADR-0088: limit the Qwen4 DFlash unary floor to the first two rows

**Status:** draft, 2026-12-11. Supersedes the probability floor in [ADR-0087](0087-qwen4-dflash-selector.md) item 3.
**Revisit when:** the target spends more time on the retained rows than their accepted tokens save.

## Context

The target verifies a whole proposal even when it rejects the first token. The
[Qwen4 trace](https://github.com/avra-m3/c0ven/pull/240#issuecomment-7622613325) shows that letting unary scores
rescue weak conditioned picks throughout the block extends verification on prose without an accepted tail.

## Decision

1. Allow unary scores to rescue a conditioned pick on the first two proposal rows. A second-row rescue retains
   accepted prose tokens that a first-row-only rule would drop.
2. On later rows use the conditioned probability floor alone. A confident suffix can still use the full block.

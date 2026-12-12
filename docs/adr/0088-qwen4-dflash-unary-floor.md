# ADR-0088: limit the Qwen4 DFlash unary floor to the first two rows

**Status:** draft, 2026-12-11. Supersedes the probability floor in [ADR-0087](0087-qwen4-dflash-selector.md) item 3.
**Revisit when:** the target spends more time on the retained rows than their accepted tokens save.

## Context

The target verifies a whole proposal even when it rejects the first token. The
[Qwen4 trace](https://github.com/avra-m3/c0ven/pull/240#issuecomment-7622613325) shows that letting unary scores
rescue weak conditioned picks throughout the block extends verification on prose without an accepted tail.

## Decision

1. Allow unary scores to rescue a conditioned pick on the first two proposal rows when the unary top-16 clears
   `draft_min_p`. If the conditioned pick differs from the unary pick, require its conditioned probability to reach
   `0.5 * draft_min_p` on the first row and `0.75 * draft_min_p` on the second. If the conditioned pick agrees with
   the unary pick, rescue it regardless of conditioned probability.
2. On later rows use the conditioned probability floor alone. A confident suffix can still use the full block.

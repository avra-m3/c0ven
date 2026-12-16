# ADR-0097: price a spare terminal row per writer

**Status:** draft. Replaces the fixed spare-row cutoff in [ADR-0096](0096-spare-terminal-row.md).
**Revisit when:** the cost of drafting or the value of a token after a fork needs a separate estimate.

## Decision

Only an appended sibling changes the window width. Each eligible writer compares the extra verification
time with the estimated chance of a hit times its recent verification time per committed token. A hit
commits one more token than the same primary path without the sibling. This estimate leaves out the
draft pass and changes to later windows.

Each physical width keeps its mean verification time. After 32 samples the next time has weight 1/32.
Until both widths have four samples, or if the wider mean is no higher, require a calibrated probability
of at least 0.25. The slot accumulates verification time and tokens with weight 63/64 on the previous
totals. Only lone greedy, unpenalised target rounds with a fork-capable model contribute. Lookup rounds
are excluded.

Group estimated path probabilities in bands of 0.05 up to 0.5. Give the current estimate the weight of
16 observations and combine it with the band's hits and opportunities. Each opportunity discounts the
previous counts in its band by 1/64. The target pick at the branch tells whether the alternative wins
even when the writer declined it. A rejected prefix counts as a miss. Slot reuse clears the estimates.

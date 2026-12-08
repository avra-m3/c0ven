# ADR-0089: a lone Qwen4 request can verify two DFlash blocks in one step

**Status:** draft. Supersedes [ADR-0078](0078-a-decode-step-holds-16-rows.md) item 2 for a lone Qwen4 request with DFlash 2.
**Revisit when:** a second proposal pass costs more time than its accepted tokens save.

## Decision

Each proposal block has the checkpoint's trained width of at most eight rows: an anchor and seven masks.
When all seven proposals pass the sampler's confidence check, the seventh token can start a second block.
Its K/V history includes the first block's speculative cells. Neither pass can commit target state.

The target verifies the anchor and up to fourteen proposals in one window. It commits the accepted prefix
and replaces speculative DFlash K/V with features from the confirmed target rows. If the streamed cache cannot
fit the wider window, or another request is active, the target verifies at most eight rows. Mapped pages and
the context limit also bound its width. The prompt tail, multi-request blocks and Flash-Next keep their existing sizes.

The ABI's total draft counters count both blocks. Its per-position counters still cover the first seven proposals.

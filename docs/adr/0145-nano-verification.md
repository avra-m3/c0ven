# ADR-0145: verify Nano drafts in one tile on a single card

**Status:** draft, 2027-01-02. Supersedes the serial one-card path in [ADR-0116](0116-nano-dflash.md)
item 3 for directly addressable KV.
**Revisit when:** a tile can span layer groups or a staged KV window.

## Context

The tokens of a [linear draft](0130-linear-verification.md) are known before verification.
Running the model once per token repeats the layer launches. The recurrent layers must still
visit each slot's rows in order. The target can reject the draft at any row.

## Decision

1. Run each target layer once for up to eight decode rows. Use the same `StepPlan` as a pair.
   Each row reads its own slot and absolute position. The longest prefix sets the score buffer
   stride. Only the row's own prefix enters its top-k selection.
2. Save the recurrent state after each row of a verification run. Commit the state at the last
   accepted row. The new length hides later KV cells and index keys. NextN stores only confirmed
   pairs. It can predict for several writers together at the same depth.
3. Keep the [single-row products](0016-how-a-change-is-judged.md) for every writer, even beside a
   prompt. The scheduler marks the writer because the last piece of a prompt can also be one row.

## Consequences

With [direct KV access](0134-shared-card-groups.md#streamed-kv), one tile
[shortens verification](../measurements/MEASUREMENTS.md#2027-01-02-nano-verification)
at the same acceptance. A target split over several layer groups or using the staging window
still runs one row at a time.

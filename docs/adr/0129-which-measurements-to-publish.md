# ADR-0129: which measurements to publish

**Status:** draft, 2026-12-28. Supersedes [ADR-0014](0014-how-work-is-done.md) item 5 in part.
**Revisit when:** a reader cannot check a claim from the published results.

## Context

A reviewer needs the comparison with the code before a change. A reader choosing a model needs the
performance of that file on a given machine. The gains from separate comparisons do not add up to that
performance: each comparison has its own baseline.

## Decision

1. [MEASUREMENTS.md](../measurements/MEASUREMENTS.md) gives baselines for supported configurations.
   For any other result, ask what a reader could no longer check if the row went away. Keep it only if
   the docs, code or an ADR rely on it. This includes evidence against an alternative.
2. Give the result, units and conditions needed to interpret it. For an engine baseline, name the build,
   model file, hardware and workload. Link to the row by its dated anchor. Replace an estimate in the same
   change as the measurement.
3. Update a baseline in place when the same test on a newer build replaces it. Update the links to it in
   the same change. Keep the old result and its anchor if a decision still cites it.

## Consequences

The [measurement method](../measurements/MEASUREMENTS.md#how-the-numbers-were-taken) and
[checks for a change](0016-how-a-change-is-judged.md) still apply. Report the comparison in the pull request
even when it adds no row. Keep individual runs and tuning sweeps in the experiment record.

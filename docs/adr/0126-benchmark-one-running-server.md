# ADR-0126: benchmark one running C0ven server

**Status:** draft, 2026-12-27. Supersedes [ADR-0014](0014-how-work-is-done.md) item 6 and
[ADR-0056](0056-the-aim-is-the-fastest-performance-on-battlemage.md) items 2 and 7 in part.
**Revisit when:** the short workload misses a repeatable slowdown on the same requests in fresh processes.

## Context

Comparing engines requires loading the model and running the workload on each server. A contributor with C0ven
already running can check how long a user waits for a reply without starting another server.

## Decision

1. The README points to an optional [benchmark](../BENCHMARKS.md) of C0ven alone. It makes no speed claims
   about other engines.
2. The benchmark uses one running server. IQ3_S stays the default. Users can run the same requests on other
   supported models.
3. The repository keeps the benchmark client and its tests so contributors can repeat the same requests and
   timing rules. Code for one-off measurements stays out of the repository.

## Consequences

The result is a diagnostic before a pull request. It gives no verdict on a change. Speed comparisons still use
[fresh processes in ABBA order](0016-how-a-change-is-judged.md). The [quality checks](../TESTING.md) still apply.

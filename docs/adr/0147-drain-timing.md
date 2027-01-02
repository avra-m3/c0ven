# ADR-0147: drain timing records through the engine

**Status:** draft, 2027-01-02. Settles [ADR-0027](0027-the-c-abi-as-the-core-was-optimised.md), item 10.
**Revisit when:** a live consumer needs records the drain cannot supply.

## Context

The scheduler needs the time of each plan when it finishes. Live verification counts the rows of
its prompt passes. Both run in the engine process. The core reports each pass with its plan number
through [`engine_read_timing`](../../include/engine_api.h).

## Decision

1. The engine drains the core's records. Sum times while the plan is queued. Keep a bounded history
   for tools. When either buffer fills, the oldest record goes first.
2. Keep kernel traces in the tracing tools. Do not publish a shared timing region or its descriptor.

## Consequences

An outside process can read counters and request times through the server. It cannot attach to the
engine's timing buffer. A second reader of the core's drain would take records away from the scheduler.

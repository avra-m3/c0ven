# ADR-0101: submit one decode list per card with host events

**Status:** draft, 2026-12-17. Supersedes the host polling fallback in
[ADR-0082](0082-intel-arc-alchemist-support.md) item 3.
**Revisit when:** a supported driver delays a router signal until list completion.

## Context

On cards without host flag polling, the CPU needs to know when the router has written its jobs.
Only rank zero of a tensor group writes them. A host-visible event can report that point inside a list
([Level Zero, row 19](../measurements/LEVEL_ZERO.md)). A separate submission for each layer that can miss
requires the host to keep feeding every card's queue, even when all the selected experts are cached.

## Decision

1. With host flag polling off, submit one regular list per card in the group. Keep the shared queue per card.
   For each layer that can miss, rank zero signals an event after routing and waits on another before
   `moe_combine`. The host signals the second event once it has handled the jobs, even if there are none.
2. Reset both events before the step. Wait for every card's fence before moving to the next group.
   The router wait has the same deadline as a list.
3. If host work fails, release all outstanding host waits in the submitted group, including the n-gram wait,
   then drain the lists. Mark the queues stuck on partial group submission, timeout, device loss or failed cleanup.

## Consequences

All widths of the step share one event pair per layer that can miss. A step cannot reuse those events
while a previous submission is in flight. The polling path keeps its existing command sequence.

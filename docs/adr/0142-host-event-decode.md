# ADR-0142: submit one Qwen decode list per card with host events

**Status:** draft, 2027-01-01. Supersedes the Qwen host polling fallback in
[ADR-0082](0082-intel-arc-alchemist-support.md) item 3.
**Revisit when:** a supported driver delays a mid-list host signal until list completion.

## Context

On cards without host flag polling (Alchemist / Xe-HPG) or for disk-backed misses, the CPU needs to know when
the GPU has published staged KV page requests or routed expert misses. Splitting a regular command list at every
stage submits up to `nmiss + 1` lists per card per decode step, even when all selected experts are cached.
A host-visible event can signal those points inside a single list ([Level Zero, row 19](../measurements/LEVEL_ZERO.md)).

## Decision

1. With host flag polling off, submit one regular list per card in each Qwen group. Keep the shared queue per card.
   - For a staged KV claim, each rank signals its own ready event after `kvs_claim_staged` and waits on the stage's
     done event before `kvs_gather_staged`. The host waits on every rank's ready event, stages all ranks, and signals done.
   - For routed expert misses, only rank zero signals the stage's ready event after routing and waits on done before
     `moe_combine`. The host computes misses (if any) and signals done.
2. Reset all stage events before the step and wait for every card's fence before moving to the next group.
   Each ready wait uses the list deadline (`EventPool::synchronize`).
3. If host work fails after full group submission, release all outstanding host waits (including the n-gram wait)
   and drain every card's fence. Mark queues stuck on partial group submission, timeout, device loss or failed cleanup.
4. Nano (`core/models/nemochonk/moe.cpp`) uses the same single-submission `run_event_decode` handoff for its MoE
   layers: rank zero signals `router_ready(i)` after copying IDs and inputs to host memory, both ranks wait on
   `miss_done(i)`, and error cleanup zeroes `packets[i].output` before signaling remaining waits.
5. Keep `ze::List::split()` intact in `ze::List` and isolate the Qwen host-event runner in
   `Runtime::run_decode_events` (`[[gnu::noinline]]`) so the Battlemage polling path is untouched.

## Consequences

All widths of a Qwen decode step share one event pool sized to the schedule. The Battlemage polling path records
identical GPU command lists and executes identical host polling code.

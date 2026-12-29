# ADR-0137: publish complete expert maps between steps

**Status:** draft. Extends [expert tiers](0133-expert-tiers.md) and [expert banks](0136-expert-banks.md).
**Revisit when:** a consumer needs to read a slot during replacement.

## Context

The ranks of a group share a placement. A replacement can reuse the slot of an expert that
the current step still needs. A disk slot can supply several CPU jobs for the same expert.
Neither a submitted copy nor a published routing decision means the source bytes are free.

## Decision

1. The model binds the expert's planes, arithmetic and output layout at open. The shared CPU
   pool runs the bound product. The model owns the order of reduction.
2. A [miss owner](../../core/models/shared/expert_misses.h) holds disk leases through the last
   consumer of a batch. It can prefetch the next batch into spare slots. Cancellation joins
   outstanding reads before returning the slots. Promotions use a separate ring.
3. The model can prepare replacements beside a step. Only the engine thread may publish them.
   [ExpertMovement](../../core/models/shared/expert_movement.h) waits for every rank between
   steps before it commits a new map. The model supplies packing, submission and map updates.
4. A failed read or a cancelled refill into an empty slot leaves the old placement usable.
   A failed write to a live slot can destroy the old bytes. Stop using that model until it is
   reopened, even if the host map still describes the old placement.

## Consequences

A step with no replacements needs no transfer fence. Qwen keeps pending slot indices and
host views for changed banks. Nano keeps the choices and updates the packet slots at commit.
The old weights do not need a second cache.

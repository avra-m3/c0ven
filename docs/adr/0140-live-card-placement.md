# ADR-0140: change the cards and tensor ranges at a step boundary

**Status:** draft. Supersedes in part [ADR-0023](0023-two-cards-tensor-split.md) items 1 and 6
(equal halves and a single context), [ADR-0118](0118-qwen-card-groups.md) and
[ADR-0134](0134-shared-card-groups.md) (pairing and group capacity), and
[ADR-0139](0139-common-card-and-disk-contract.md) (card selection).
**Revisit when:** a model has a layer that cannot be repartitioned from its resident representation,
or the time between tokens during a change prevents sharing cards.

## Context

A card that both ranks must keep until a request ends cannot be given to another model promptly.
A sleep releases every card and drops live state. A fixed split can spill experts to RAM while
one member of a pair has space to hold more of them.

## Decision

One placement describes both a load and a live change. Its device names are PCI addresses.
Each group still owns a run of layers. Size its run from the sum of the card budgets, with
an allowance for the last group's output and draft weights. A rank's share of a tensor is
a range, independent of its share of the layers. A cut in an expert's hidden dimension
also cuts its output projection's input and the corresponding host representation.
Prefer equal work when unequal cuts buy no more residency.

The front end keeps the committed target for the life of the server. A new child applies
that target at startup. It checks the original ceilings again and keeps the group override
tied to the original card count. A failed request cannot change what the next child loads.

The [control plane](../../engine/placement.py) sizes a replacement from the open model's
metadata while the old placement runs. At the scheduler boundary it checks that active
and promised pages fit each target class. If not, it refuses the change without allocating
a replacement pool. During the drain it packs a second page-number map by class, including
the checkpoint references and reservations, without changing the live one. The engine
finishes the queued work under [ADR-0077](0077-one-thread-uses-the-cards.md). It then binds a new
context on the selected cards. No GPU copy starts beside inference: a swap or a draft commit
could invalidate its source, and a background copy would compete with the running requests.

Weights and persistent device state keep their virtual addresses. Peer destinations use
whole device allocations: importing the allocation at the start of a tensor need not
import the next mapping. A transfer between devices writes to an idle exchange buffer
on a verified pair. The context change takes place on a single device. Without that
path, transfers pass through bounded host storage.

Qwen's decode and draft passes use the same working space for index scores, attention
parts, routed products and logits. They run in that order. The frequently updated
expert maps use separate device allocations, not the packed weight mapping.

A fixed cache keeps the profile priority of every expert, independently of its slot.
The highest priorities get the available slots in each new placement. Only then are
those experts sorted by ID for loading. Returning to the same capacity restores the
same CPU and GPU assignments. Adaptive caches instead prefer their current residents.

Fixed expert banks share one reservation per rank. Adjacent banks can share a page at
their boundary. A bank gives up its interior pages first. Its recovery image covers all
its bytes, so a row can cross a page boundary. Once every bank has an image or an inverse,
the drain can also save and release shared pages. On rollback it restores those pages
separately after the target is gone. Banks that borrow pages from the KV pool keep
separate, page-aligned floors.

When an allocation would exceed the overlap budget, the shared card gives up old backing. The [drain](../../core/models/shared/drain.h)
first frees scratch and invalidates every list that refers to it, including lists on
other cards. It preserves displaced state in RAM until a completed replacement bank can
reconstruct it.
Before discarding a recovery image it budgets the inverse move in reverse bank order.
Recovery images at least a page long use private mappings. The drain budgets whole
pages and unmaps them rather than leaving the spill in the process heap.
Whole pieces of the expert arena can pass to the new layout. A write to a borrowed piece
first protects any unread source slot it overlaps. Ownership passes only at commit.

DFlash moves every slot's committed key and value rings with the last group. The
proposed layout needs a fresh projection buffer and a copy of any draft vocabulary
map. It does not run the selector before publication. The old layout can therefore
keep both selector codebooks until commit, then hand over their backing without
copying it. The planner counts them once in the host total, not again in the peak.

The n-gram table or row cache keeps its reserved huge pages. The planner sizes the new
expert arena before assigning space to streamed KV and checkpoints. The new slabs can
use only free pages, not old arena pieces or the slabs still in use. A slab that no
longer fits in the pool counts against the ordinary RAM budget instead.

An image can be queued or still being rendered when a change starts. Qwen keeps the image
limit it advertised at open, even when fewer ranks now encode the same image. Its prompt
buffers must hold those windows. The expert cache leaves room for two staging slots large
enough for either the projector or the uncached experts. The encoder finishes before the prompt
uses the slots.

A failed replacement undoes completed moves while their destinations are still available,
then restores the original mappings and lists. A successful one keeps the engine's slots,
sampler, requests and events. It replaces their model and page bindings, and destroys the
old context before [reporting release](../API.md#change-the-active-cards).
Both paths close temporary transfer lists before assessing cleanup. If a release
cannot be confirmed, no later change can vouch for those handles. The engine
withholds the release and rejects further changes until restart.
The file readers stay open. Only a source expert already on the disk tier requires a file read.

## Consequences

The peak depends on the actual source, target and live pages. A destination that fits in
isolation can fail the transition budget. There is no permanent spare copy of a weight,
no reserved fallback card memory and no migration work in a decode step. The operator
must keep each departing card usable through the acknowledgement. Device loss is not a
recoverable placement change.

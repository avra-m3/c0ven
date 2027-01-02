"""Sequence-state bookkeeping: slots, page tables, reservations and checkpoints (DESIGN.md, section 4).

Python's part of the sequence-state manager. It hands out integers and records which belong to whom; the core
holds the bytes. Every change to a slot's page table becomes a `PageChange` in the next step plan.

A sequence admitted from a checkpoint at position p shares the checkpoint's full pages and gets its own copy of the
partial page p // 4 (its first p % 4 cells), since it will write the cells after them. A shifted draft
also writes cell p - 1, so its final page is private even at a page boundary.

On two cards logical page i must be a page of class i % 2 (`PagePool`), so reservations are counted per class.
Admission reserves the prompt and a first block of cells after it; `grow` reserves the rest a block at a time.

Every evicted checkpoint goes to `spill` first, while it still holds its pages, so the disk tier can keep it
(engine/seqstate/disk.py). `take_pages_for` gives a checkpoint read back from there its id and pages.
"""

from __future__ import annotations

import logging
from collections import abc, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from engine.api.interface import PAGE_CELLS, PageChange, PageOp
from engine.seqstate.checkpoints import Checkpoint, CheckpointPool
from engine.seqstate.pages import PagePool, PoolExhausted

log = logging.getLogger("engine.seqstate")


def pages_for(cells: int) -> int:
    return -(-cells // PAGE_CELLS)


@dataclass(slots=True)
class Sequence:
    slot: int
    prompt: tuple[int, ...]
    max_new: int
    start: int
    """Prompt positions restored from a checkpoint."""
    pages: list[int] = field(default_factory=lambda: [])
    """Logical page i is physical page pages[i]."""
    reserved: list[int] = field(default_factory=lambda: [])
    """Pages per class still promised to this sequence and not yet taken."""
    source: Checkpoint | None = None

    @property
    def cells(self) -> int:
        return len(self.pages) * PAGE_CELLS


@dataclass(frozen=True, slots=True)
class Admission:
    slot: int
    checkpoint: Checkpoint | None
    pages: int
    """Pages to reserve: the prompt and the first block after it, less the full pages shared with the checkpoint."""
    need: tuple[int, ...] = ()
    """The same, per class."""


class SeqState:
    def __init__(
        self,
        slots: int,
        pages: int,
        checkpoints: int,
        max_kept: int = 2,
        classes: int = 1,
        *,
        private_prefix_tail: bool = False,
    ) -> None:
        self.private_prefix_tail = private_prefix_tail
        self.pool = PagePool(pages, classes)
        self.checkpoints = CheckpointPool(checkpoints, self.pool, max_kept)
        self.sequences: dict[int, Sequence] = {}
        self._free_slots = list(range(slots - 1, -1, -1))
        self._changes: deque[PageChange] = deque()
        self.drops: list[int] = []
        """Checkpoint ids evicted here; the scheduler passes each to the core's `drop`."""
        self.evicted_for_pages = 0
        """Checkpoints evicted because the KV pool could not give the pages an admission or a slot's growth wanted."""
        self.evicted_for_room = 0
        """Checkpoints evicted because the checkpoint pool was full when a new one was taken."""
        self.spill: Callable[[Checkpoint], None] | None = None
        """Given each checkpoint about to be evicted, while it holds its pages."""

    @property
    def free_slots(self) -> int:
        return len(self._free_slots)

    def check_remap(self, pages: int, classes: int) -> None:
        """Check live and promised pages before draining, without allocating a replacement pool."""
        old = self.pool
        if classes <= 0 or pages <= 0 or pages % classes:
            raise ValueError(f"invalid page layout: {pages} pages in {classes} classes")
        total = old.size - old.available
        if total > pages:
            raise PoolExhausted(f"{total} pages in use or promised, {pages} available")
        if total <= pages // classes:
            return
        if classes == old.classes:
            # No change of striping: the pool already accounts for every reservation.
            needed = [old.size // classes - free for free in old.spare()]
        else:
            # A prefix can have many owners. Count each source page once per logical class.
            seen: list[set[int]] = [set() for _ in range(classes)]
            needed = [0] * classes
            for ck in self.checkpoints:
                for k in range(classes):
                    seen[k].update(ck.pages[k::classes])
            for seq in self.sequences.values():
                first = len(seq.pages)
                end = first + sum(seq.reserved)
                for k in range(classes):
                    seen[k].update(seq.pages[k::classes])
                    needed[k] += len(range(first + (k - first) % classes, end, classes))
            for k in range(classes):
                needed[k] += len(seen[k])
        if max(needed) > pages // classes:
            raise PoolExhausted(f"{tuple(needed)} pages in use or promised, {pages // classes} per class available")

    def remap(self, pages: int, classes: int) -> tuple[tuple[int, ...], Callable[[], None]]:
        """Prepare a KV pool for a new placement without mutating the current one.

        Return one destination ID per source page (-1 for free) and a no-allocation commit.
        Call the commit only after the core has moved the pages. Raise PoolExhausted if
        live references or promises cannot fit, including an imbalance between classes.
        """
        pool, mapping = self.pool.repack(
            pages, classes, [*(ck.pages for ck in self.checkpoints), *(seq.pages for seq in self.sequences.values())]
        )
        if pool is self.pool:
            return mapping, lambda: None
        checkpoints = [(ck, tuple(mapping[p] for p in ck.pages)) for ck in self.checkpoints]
        slots: list[tuple[Sequence, list[int], list[int]]] = []
        for seq in self.sequences.values():
            ids = [mapping[p] for p in seq.pages]
            reserved = list(pool.split(len(ids), len(ids) + sum(seq.reserved)))
            pool.reserve(reserved)
            slots.append((seq, ids, reserved))
        changes = deque(
            change
            if change.op == PageOp.UNASSIGN
            else replace(
                change,
                physical=mapping[change.physical],
                source=mapping[change.source] if change.op == PageOp.COPY else change.source,
            )
            for change in self._changes
        )

        def commit() -> None:
            self.pool = pool
            self.checkpoints.rebind(pool, checkpoints)
            for seq, ids, reserved in slots:
                seq.pages = ids
                seq.reserved = reserved
            self._changes = changes

        return mapping, commit

    def plan_admission(self, prompt: tuple[int, ...], max_new: int, ahead: int = 0) -> Admission | None:
        """Plan space for the prompt and the first `min(ahead, max_new)` output cells, or return None if they
        do not fit. It may evict checkpoints for room. It protects the matching checkpoint unless copying
        its tail costs a page and evicting it can help the request fit."""
        if not self._free_slots:
            return None
        ck = self.checkpoints.longest_prefix(prompt)
        shared = self._shared(len(ck.tokens)) if ck is not None else 0
        end = pages_for(len(prompt) + min(ahead, max_new))
        need = self.pool.split(shared, end)
        if not self._make_room(need, keep=ck):
            if ck is None or shared == len(ck.pages):
                return None
            # Going cold saves only the tail copy. Pages held elsewhere have to be replaced.
            # Sharing is by prefix: pinning a full stripe already cancels the saving in every class.
            k = self.pool.classes
            pinned = {p for seq in self.sequences.values() for p in seq.pages[:k]}
            pinned.update(p for c in self.checkpoints if c.users or not c.ready for p in c.pages[:k])
            net = list(self.pool.split(len(ck.pages), end))
            for p in ck.pages[:k]:
                if p in pinned:
                    net[p % k] += 1
            if not self._make_room(net, keep=ck):
                return None
            ck = None
            need = self.pool.split(0, end)
            if not self._make_room(need):
                return None
        return Admission(self._free_slots[-1], ck, sum(need), need)

    def _shared(self, cells: int) -> int:
        return max(0, cells - int(self.private_prefix_tail)) // PAGE_CELLS

    def admit(self, admission: Admission, prompt: tuple[int, ...], max_new: int) -> Sequence:
        slot = self._free_slots.pop()
        if slot != admission.slot:
            raise RuntimeError("admission planned for another slot")
        self.pool.reserve(admission.need)
        ck = admission.checkpoint
        start = len(ck.tokens) if ck else 0
        seq = Sequence(slot, prompt, max_new, start=start, reserved=list(admission.need), source=ck)
        if ck is not None:
            self.checkpoints.touch(ck)
            ck.users.add(slot)
            full = self._shared(seq.start)
            partial = seq.start - full * PAGE_CELLS
            for logical in range(full):
                physical = ck.pages[logical]
                self.pool.incref(physical)
                seq.pages.append(physical)
                self._changes.append(PageChange(PageOp.ASSIGN, slot, logical, physical))
            if partial:
                physical = self._take(seq, full)
                seq.pages.append(physical)
                self._changes.append(PageChange(PageOp.COPY, slot, full, physical, ck.pages[full], partial))
        self.sequences[slot] = seq
        return seq

    def _take(self, seq: Sequence, logical: int) -> int:
        k = logical % self.pool.classes
        if seq.reserved[k] <= 0:
            raise RuntimeError(f"slot {seq.slot} grew past its reservation")
        seq.reserved[k] -= 1
        return self.pool.take(logical)

    def grow(self, slot: int, cells: int) -> bool:
        """Give the slot pages covering its first `cells` cells, at most its prompt plus `max_new`. Pages past its
        reservation are reserved here, evicting checkpoints for them if the pool is short. False, and nothing
        changed but the evictions, if the pool cannot give them all."""
        seq = self.sequences[slot]
        cells = min(cells, len(seq.prompt) + seq.max_new)
        need = self.pool.split(len(seq.pages), max(len(seq.pages), pages_for(cells)))
        short = [max(0, n - r) for n, r in zip(need, seq.reserved, strict=True)]
        if any(short):
            if not self._make_room(short):
                return False
            self.pool.reserve(short)
            seq.reserved = [r + k for r, k in zip(seq.reserved, short, strict=True)]
        while seq.cells < cells:
            physical = self._take(seq, len(seq.pages))
            self._changes.append(PageChange(PageOp.ASSIGN, slot, len(seq.pages), physical))
            seq.pages.append(physical)
        return True

    def _lacking(self, counts: abc.Sequence[int]) -> set[int]:
        return {c for c, (n, spare) in enumerate(zip(counts, self.pool.spare(), strict=True)) if n > spare}

    def _make_room(self, counts: abc.Sequence[int], keep: Checkpoint | None = None) -> bool:
        """Evict checkpoints until `counts` pages per class can be reserved. Only a checkpoint whose eviction frees a
        page of a class still short goes (`_victims`), least recently used first and kept ones last, never `keep` or
        one a slot is restoring from. False if that is not enough."""
        while not self.pool.can_reserve(counts):
            candidates = self._victims(self._lacking(counts), keep)
            if not candidates:
                return False
            victim = min(candidates, key=lambda c: (c.kept, c.used))
            self._evict_for_pages(victim)
        return True

    def _evict_for_pages(self, victim: Checkpoint) -> None:
        log.info("checkpoint %d of %d tokens evicted: the KV pool is short of pages", victim.id, len(victim.tokens))
        if self.spill is not None:
            self.spill(victim)
        self.checkpoints.remove(victim.id)
        self.drops.append(victim.id)
        self.evicted_for_pages += 1

    def page_holders(self) -> tuple[int, int, int]:
        """The pool's pages in use, those an admitted slot holds, and those only checkpoints hold."""
        in_use = self.pool.size - self.pool.free
        slots = len({p for seq in self.sequences.values() for p in seq.pages})
        return in_use, slots, in_use - slots

    def _victims(self, lacking: set[int], keep: Checkpoint | None) -> list[Checkpoint]:
        """The checkpoints whose eviction frees a page of a class in `lacking`: those that hold the last reference to
        one. A checkpoint's pages are a prefix, and whatever holds one of them holds those before it, so only its last
        page of each class can be its alone. When none holds a last reference, those whose last page is held by
        other such checkpoints and by no sequence: checkpoints that end on the same page free it only together."""
        k = self.pool.classes
        free = [ck for ck in self.checkpoints if ck is not keep and ck.ready and not ck.users]
        ends = {ck.id: [(len(ck.pages) - 1 - i, p) for i, p in enumerate(ck.pages[: -k - 1 : -1])] for ck in free}
        last = [ck for ck in free if any(self.pool.refs(p) == 1 and p % k in lacking for _, p in ends[ck.id])]
        if last:
            return last

        def holders(index: int, page: int) -> int:
            return sum(len(c.pages) > index and c.pages[index] == page for c in free)

        return [
            ck for ck in free if any(p % k in lacking and self.pool.refs(p) == holders(i, p) for i, p in ends[ck.id])
        ]

    def take_changes(self, limit: int) -> list[PageChange]:
        """Page changes for the next plan, in order, at most `limit`; the rest wait for the plan after."""
        return [self._changes.popleft() for _ in range(min(limit, len(self._changes)))]

    @property
    def pending_changes(self) -> int:
        return len(self._changes)

    def submitted(self) -> None:
        """The plan holding the pending changes was submitted: copies from checkpoints are queued in the core."""
        if self._changes:
            return
        for seq in self.sequences.values():
            if seq.source is not None:
                seq.source.users.discard(seq.slot)
                seq.source = None

    def checkpoint(self, slot: int, position: int, kept: bool) -> Checkpoint | None:
        """Record a checkpoint of the slot's state after `position` prompt tokens. None if an equal one exists, or if
        the pool has no room: a later prompt then reads these tokens again."""
        seq = self.sequences[slot]
        tokens = seq.prompt[:position]
        existing = self.checkpoints.find(tokens)
        if existing is not None:
            existing.kept = existing.kept or kept
            self.checkpoints.touch(existing)
            return None
        if not self.checkpoints.has_room():
            return None
        ck, evicted = self.checkpoints.add(tokens, tuple(seq.pages[: pages_for(position)]), kept, self.spill)
        self.drops.extend(evicted)
        self.evicted_for_room += len(evicted)
        return ck

    def take_pages_for(
        self,
        tokens: tuple[int, ...],
        keep: Checkpoint | None = None,
        total_cells: int = 0,
        shared_pages: int = 0,
    ) -> Checkpoint | None:
        """A checkpoint of `tokens` with fresh pages for its unshared positions, not ready, for the disk tier to read
        into: room is made as for an admission of `total_cells` cells, never by evicting `keep`. Shares `shared_pages`
        of `keep` when given. None if it does not fit. The caller marks it ready once it is read, or `discard`s it."""
        n = pages_for(len(tokens))
        shared = min(shared_pages, len(keep.pages) if keep is not None else 0, n)
        full = self._shared(len(tokens))
        end = pages_for(max(len(tokens), total_cells))
        ck_need = self.pool.split(shared, n)
        seq_need = self.pool.split(full, end)
        room_need = [a + b for a, b in zip(ck_need, seq_need, strict=True)]
        if not self.checkpoints.has_room() or not self._make_room(room_need, keep=keep):
            return None
        self.pool.reserve(ck_need)
        prefix = keep.pages[:shared] if keep is not None else ()
        for page in prefix:  # hold before checkpoints.add, which may evict `keep` itself
            self.pool.incref(page)
        fresh = tuple(self.pool.take(logical) for logical in range(shared, n))
        pages = (*prefix, *fresh)
        # It is filled only after this, and the read can fail: an evicted `keep` it extends still goes to `spill`.
        ck, evicted = self.checkpoints.add(tokens, pages, False, self.spill, incoming_extends=False)
        for page in pages:  # the checkpoint holds its own reference
            self.pool.decref(page)
        self.drops.extend(evicted)
        self.evicted_for_room += len(evicted)
        return ck

    def discard(self, ck: Checkpoint) -> None:
        """Remove a checkpoint `take_pages_for` gave that could not be read."""
        self.checkpoints.remove(ck.id)
        self.drops.append(ck.id)

    def release(self, slot: int) -> None:
        seq = self.sequences.pop(slot)
        for physical in seq.pages:
            self.pool.decref(physical)
        self.pool.unreserve(seq.reserved)
        if seq.source is not None:
            seq.source.users.discard(slot)
        self._changes = deque(c for c in self._changes if c.slot != slot)
        if self.private_prefix_tail:
            self._changes.append(PageChange(PageOp.UNASSIGN, slot, 0))
        self._free_slots.append(slot)

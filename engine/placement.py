"""PCI selection and on-demand placement changes. No polling on a normal scheduler tick."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import protocol
from engine import host
from engine.api.interface import CORE_RESERVE, EngineError, EngineFacts, OpenConfig, Rank
from engine.memory_plan import GIB, MemoryPlan, PlanError, PlanOptions, SplitPlan
from engine.models.shared.groups import best_pairs, configured_group_widths, default_group_widths
from engine.scheduler import Scheduler
from engine.seqstate.pages import PoolExhausted


@runtime_checkable
class Movable(Protocol):
    def reshard(
        self, config: OpenConfig, mapping: tuple[int, ...], gpu: tuple[int, ...], workspace: int
    ) -> EngineFacts:
        """Drain submissions and publish a placement without changing request or event identities.

        config includes the selected ranks and KV policy; mapping[src] is a destination physical page
        or -1 for a free page. gpu holds per-bank cache floors when the planner places them. workspace
        bounds additional ordinary RAM in bytes. On recoverable failure raise EngineError and retain
        the old placement. Only a confirmed retirement releases devices not in config.ranks.
        """
        ...


@dataclass(frozen=True, slots=True)
class Inventory:
    """Visible GPUs and their process-wide caps. Indices are never device identities."""

    cards: dict[str, host.Card]
    caps: dict[str, int]

    @classmethod
    def read(cls, cards: list[host.Card], global_gib: float | None) -> Inventory:
        """Apply the global and ENGINE_GPU_LIMITS ceilings in GiB. Reject unknown or duplicate PCI addresses."""
        by_id = {c.pci: c for c in cards}
        if len(by_id) != len(cards):
            raise ValueError("ambiguous GPU PCI address")
        limits = {c.pci: min(c.memory, round(global_gib * GIB)) if global_gib else c.memory for c in cards}
        seen: set[str] = set()
        if raw := os.environ.get("ENGINE_GPU_LIMITS"):
            for item in raw.split(","):
                pci, sep, value = item.strip().partition("=")
                if not sep or pci not in by_id or pci in seen:
                    raise ValueError(f"invalid or duplicate ENGINE_GPU_LIMITS entry: {item}")
                gib = float(value)
                if not math.isfinite(gib) or not 1 <= gib * GIB < 2**64:
                    raise ValueError(f"invalid GPU size: {value} GiB")
                limits[pci] = min(limits[pci], round(gib * GIB))
                seen.add(pci)
        return cls(by_id, limits)

    def visible(self) -> list[dict[str, object]]:
        """Return all selectable addresses and the startup ceiling for each, in bytes."""
        return [{"pci": pci, "limit": n} for pci, n in self.caps.items()]

    def initial(self) -> protocol.Reshard:
        """Return ENGINE_GPUS in user order or all visible GPUs in driver order."""
        raw = os.environ.get("ENGINE_GPUS")
        return protocol.Reshard(tuple(d.strip() for d in raw.split(",")) if raw is not None else tuple(self.cards))

    def select(self, request: protocol.Reshard) -> tuple[list[host.Card], tuple[int, ...]]:
        """Resolve the ordered PCI addresses, clamping requested byte limits to their startup ceilings."""
        for d in request.devices:
            if d not in self.cards:
                raise ValueError(f"GPU {d} is not visible")
        cards = [self.cards[d] for d in request.devices]
        limits = request.limits or (0,) * len(cards)
        return cards, tuple(min(n or self.caps[c.pci], self.caps[c.pci]) for c, n in zip(cards, limits, strict=True))


def members(
    cards: list[host.Card],
    limits: tuple[int, ...],
    *,
    original: int | None = None,
    keep: tuple[tuple[str, str], ...] = (),
) -> tuple[tuple[int, ...], ...]:
    """Choose layer groups in target index order, or () to use the native equal-card planner.

    For a live change, original is the startup width. ENGINE_GROUPS applies at that width. Prefer a verified
    exchange path's candidate edges, then match memory per compute unit. Avoid breaking ties against a
    surviving pair or pairing a slow host link with a fast one for staged transfers.
    """
    n = len(cards)
    if original is None and (n <= 2 or len(set(limits)) == 1):
        return ()
    widths = default_group_widths(n) if original not in (None, n) else configured_group_widths(n)
    pairs = widths.count(2)
    previous = {frozenset(pair) for pair in keep}
    allow_peer = os.environ.get("ENGINE_NO_P2P", "") in ("", "0")

    def cost(a: int, b: int) -> tuple[int, int, int, int]:
        x, y = cards[a], cards[b]
        direct = allow_peer and y.pci in x.peers and x.pci in y.peers
        u, v = max(1, x.xe_cores), max(1, y.xe_cores)
        skew = abs(limits[a] * v - limits[b] * u) // (u + v)
        link = min(x.pcie_bytes_per_s, y.pcie_bytes_per_s) if not direct else 0
        return int(not direct), skew, int(frozenset((x.pci, y.pci)) not in previous), -max(0, link)

    chosen = best_pairs(n, pairs, cost)
    used = {d for pair in chosen for d in pair}
    singles = ((i,) for i in range(n) if i not in used)
    paired = iter(chosen)
    return tuple(next(paired) if w == 2 else next(singles) for w in widths)


def bind(cards: list[host.Card], plan: MemoryPlan) -> tuple[Rank, ...]:
    """Bind a model's rank widths to the PCI addresses and byte limits used in its plan."""
    widths = plan.ranks or (Rank(),) * len(cards)
    ids = {d: g for g, group in enumerate(plan.options.devices, 1) for d in group}
    return tuple(
        replace(r, pci=c.pci, limit=n, group_id=ids.get(i, 0))
        for i, (r, c, n) in enumerate(zip(widths, cards, plan.options.group_vram, strict=True))
    )


@dataclass(frozen=True, slots=True)
class Prepared:
    """Immutable planner result. Only the scheduler thread can attach live page ownership and commit."""

    source: OpenConfig
    config: OpenConfig
    plan: MemoryPlan
    room: int
    estimated: int
    pinned: int


def overlap(
    prior: MemoryPlan, facts: EngineFacts, source: OpenConfig, plan: MemoryPlan, ranks: tuple[Rank, ...]
) -> tuple[int, int]:
    """Estimate additional ordinary and pinned bytes at the moving frontier, without double-counting shared slabs.

    On a retained card, allow for the original non-cache image and for a wider replacement to displace
    unread banks before its cache starts to fill. Removed cards need no parking. The native ledger checks
    actual bytes before allocating, including extra overlaps and driver rounding.
    """
    targets = {r.pci: (i, r.limit) for i, r in enumerate(ranks)}
    images = 0
    retained: set[tuple[int, int]] = set()
    for i, rank in enumerate(source.ranks):
        if rank.pci in targets and facts.placement:
            j, limit = targets[rank.pci]
            used = facts.vram_used[i]
            resident = facts.placement[i].get("expert_bytes", 0)
            if not isinstance(resident, int) or resident < 0:
                raise PlanError(f"invalid resident weight count for {rank.pci}")
            # card_free excludes the driver's reserve. The two layouts share that reserve during a drain.
            fixed = limit - (plan.card_free[j] if plan.card_free else plan.free_per_card)
            part = facts.placement[i]
            first = part.get("layers_first", 0)
            end = part.get("layers_end", prior.banks.cuts[-1])
            if not isinstance(first, int) or not isinstance(end, int) or not 0 <= first < end:
                raise PlanError(f"invalid resident layer range for {rank.pci}")
            lo, hi = prior.banks.cuts.index(first), prior.banks.cuts.index(end)
            retained.add((lo, hi))
            block = prior.options.vm_blocks[i] if prior.options.vm_blocks else 2 << 20
            if resident and (source.deterministic or source.experts_per_layer is not None or source.kv_resident_cells):
                # Packed banks can yield one more partial page each after their interior pages.
                images += (hi - lo) * block
            if prior.card_free and part.get("cached_experts") == prior.banks.offsets[hi] - prior.banks.offsets[lo]:
                # With every ID present, spare pages cannot become more experts. The old plan
                # already includes the entire KV pool. Empty blocks yield without a RAM image.
                fixed_old = rank.limit - prior.card_free[i] + prior.prompt_staging_per_card
                used = min(used, resident + fixed_old + (hi - lo) * block)
            # With uniform bank density the largest prefix gap is at the old start
            # or the new end. Only free space left after widening can absorb it.
            a, b = plan.bank_span(j)
            unread = max(0, resident * (lo - a) // (b - a), resident * (hi - b) // (hi - lo))
            pressure = used + fixed - max(rank.limit, limit)
            free = max(0, rank.limit - (source.reserve_bytes or CORE_RESERVE) - facts.vram_used[i])
            images += min(used, max(0, used - resident + max(0, unread - free), pressure + unread))
    # A bank moving out of the resident tiers cannot use its disk copy as an undo record.
    if plan.tiers:
        old = prior.tiers.ssd if prior.tiers else (0,) * len(plan.tiers.ssd)
        displaced = tuple(max(0, n - m) for n, m in zip(plan.tiers.ssd, old, strict=True))
        images += plan.tiers.bytes_of(displaced)

    def ordinary(payload: int, huge: int, per_piece: int) -> int:
        return max(0, -(-payload // per_piece) - huge // GIB) * GIB

    kept = ordinary(facts.host_pinned, facts.arena_huge_bytes, prior.arena_piece_payload)
    wanted = ordinary(plan.arena_bytes, plan.arena_hugetlb_claim, plan.arena_piece_payload)
    extra = max(0, wanted - kept)
    lock = plan.options.arena_memlock
    if lock is not None and kept + extra > lock:
        raise PlanError(f"overlapping expert arenas need {kept + extra:,} locked bytes, limit {lock:,}")
    pinned = (
        extra
        + plan.streamed_kv_bytes
        - plan.kv_reserved_bytes
        + plan.checkpoint_bytes
        - plan.checkpoint_reserved_bytes
        + plan.checkpoint_staging_bytes
        + plan.kv_staging_bytes
        + plan.prompt_host_ring_bytes
    )
    if prior.tiers:
        bank = max(
            (
                (g + h) * size
                for g, h, size in zip(prior.tiers.vram, prior.tiers.arena, prior.tiers.layer_expert_bytes, strict=True)
            ),
            default=0,
        )
    else:
        bank = prior.expert_bytes * max(b.experts for b in prior.banks.target)
    # Keep the current bank until its inverse is ready. On rollback each old group
    # can have another complete frame waiting for its last backing block.
    frontier = bank * (1 + len(retained))
    # The same drafter hands its codebooks to the new layout at commit.
    # The projection buffer and any local vocabulary map still need new storage.
    books = plan.draft_codebook_bytes if isinstance(plan, SplitPlan) else 0
    draft = plan.draft_host_bytes - min(prior.draft_host_bytes, books)
    # With a selector, bound pinned projection scratch by the remaining draft
    # allocation. This also covers any vocabulary map held in ordinary memory.
    peak = pinned + images + frontier + (8 << 20) + draft + plan.ssd_staging_bytes
    projection = plan.draft_host_bytes - books if books else 0
    return peak, pinned + projection


def _live_pages(
    replan: Callable[[PlanOptions], MemoryPlan], options: PlanOptions, free: int, borrowed: int
) -> PlanOptions:
    """Size fresh slabs after the target arena, not after the smaller of the two arenas."""
    pool = min(options.hugetlb_pool or 0, free + options.ngram_hugetlb + borrowed)
    target = replace(options, hugetlb_pool=pool, kv_hugetlb=0, checkpoint_hugetlb=0)
    # As at open, size the payload before applying ordinary RAM limits. The planner
    # captures tensor metadata, so this probe does not visit the model files.
    probe = replan(replace(target, host_memory=None, ram_max=None))
    limits = replace(probe.options, host_memory=options.host_memory, ram_max=options.ram_max)
    # Old arena pieces can pass to the new arena but not to either slab. Both new
    # slabs need fresh backing while the original state is still live.
    slab_free = max(0, free - max(0, probe.arena_hugetlb_claim - borrowed))
    kv = max(0, probe.streamed_kv_bytes - probe.draft_kv_bytes)
    budget = replace(probe, options=limits).host_page_budget(kv_staged=limits.slab_bytes(kv) <= slab_free)
    checkpoints = budget.checkpoints if budget.kv + budget.checkpoints <= slab_free else 0
    return replace(target, kv_hugetlb=budget.kv, checkpoint_hugetlb=checkpoints)


@dataclass(slots=True)
class Controller:
    """The last committed placement and the original model sizing function."""

    inventory: Inventory
    options: PlanOptions
    config: OpenConfig
    plan: MemoryPlan
    native: bool
    active: EngineFacts | None = None
    startup_cards: int | None = None

    def current(self, facts: EngineFacts) -> list[dict[str, object]]:
        """Return native placement facts per device, with byte caps. Mock engines report the plan."""
        current: list[dict[str, object]] = [
            {
                "pci": rank.pci,
                "limit": rank.limit,
                "reserve": self.config.reserve_bytes or CORE_RESERVE,
                "expert_budget": facts.expert_budget[i] if facts.expert_budget else 0,
                "allocated": facts.vram_used[i] if facts.vram_used else 0,
                **(facts.placement[i] if facts.placement else {"ff_width": rank.ff}),
            }
            for i, rank in enumerate(self.config.ranks)
        ]
        for i, rank in enumerate(self.config.ranks):
            if rank.ff_alignment:
                current[i].update(ff_alignment=rank.ff_alignment, ff_min=rank.ff_min)
            if rank.stage_peer and facts.placement:
                # Group membership need not follow PCI order.
                for other in facts.placement:
                    if other["group"] == current[i]["group"] and other["rank"] != current[i]["rank"]:
                        current[i].update(staged_ff_first=other["ff_first"], staged_ff_end=other["ff_end"])
                        break
        return current

    def prepare(self, request: protocol.Reshard) -> Prepared | protocol.Placement:
        """Size the replacement off the protocol and scheduler threads while the old placement runs.

        Snapshot immutable configuration only. Never consult the model files or the scheduler's live page tables.
        An invalid or infeasible target returns a failed control reply without starting a drain.
        """
        try:
            source, prior, facts = self.config, self.plan, self.active
            replan = source.replan
            if replan is None or facts is None:
                raise PlanError("backend does not support live placement changes")
            cards, limits = self.inventory.select(request)
            if tuple((r.pci, r.limit) for r in source.ranks) == tuple(zip(request.devices, limits, strict=True)):
                return Prepared(source, source, prior, 0, 0, 0)
            reserve = source.reserve_bytes or CORE_RESERVE
            for pci, limit in zip(request.devices, limits, strict=True):
                if limit <= reserve:
                    raise PlanError(f"GPU {pci}: limit {limit:,} B must exceed the device reserve of {reserve:,} B")
            prior_groups: dict[object, list[str]] = {}
            for i, entry in enumerate(facts.placement):
                prior_groups.setdefault(entry.get("group"), []).append(source.ranks[i].pci)
            keep = tuple((g[0], g[1]) for g in prior_groups.values() if len(g) == 2)
            groups = members(cards, limits, original=self.startup_cards or self.options.cards, keep=keep)
            default_groups = (tuple(range(self.options.cards)),) if self.options.cards <= 2 else ()
            same_shape = (len(cards), limits) == (self.options.cards, self.options.group_vram) and (
                groups == self.options.devices or (not self.options.devices and groups == default_groups)
            )
            options = replace(
                self.options.placed(devices=groups, live=True),
                draft=prior.options.draft,
                cards=len(cards),
                card_vram=limits,
                usable_vram=min(limits),
                context=source.max_context,
                working_per_card=self.options.working_per_card if same_shape else None,
                vm_blocks=tuple(c.vm_block_bytes or 2 << 20 for c in cards),
            )
            now = host.read() if self.native else None
            room = 2**64 - 1
            if now is not None:
                if now.mem_available is not None:
                    room = max(0, now.mem_available - (prior.ssd_headroom or GIB))
                if now.cgroup_memory_max is not None:
                    room = min(room, max(0, now.cgroup_memory_max - prior.host_bytes))
                if options.hugetlb_pool:
                    options = _live_pages(replan, options, now.huge_pages_free or 0, facts.arena_huge_bytes)
            if options.ram_max is not None:
                room = min(room, max(0, options.ram_max - prior.host_bytes))
            plan = replan(options)
            ranks = bind(cards, plan)
            estimate, pinned = overlap(prior, facts, source, plan, ranks)
            # The second encoder is live alongside the first. Keep its model-specific allowance,
            # but don't charge the process-wide working set again.
            encoder = max(0, plan.options.host_working - self.options.host_working)
            estimate += encoder
            pinned += encoder
            need = max(estimate, plan.host_bytes - prior.host_bytes)
            if need > room:
                raise PlanError(f"estimated transition peak needs {need:,} additional host bytes, {room:,} available")
            limit = plan.ordinary_host_limit
            config = replace(
                source,
                max_cards=len(cards),
                ranks=ranks,
                pages=plan.pages,
                page_classes=plan.page_classes,
                kv_resident_cells=plan.kv_resident_cells,
                experts_cached=plan.experts_cached,
                host_experts=plan.tiers.arena if plan.tiers and any(plan.tiers.ssd) else (),
                arena_huge_pieces=plan.arena_hugetlb_claim // GIB,
                hugetlb_arena=plan.arena_hugetlb_claim > 0,
                kv_hugetlb=options.kv_hugetlb,
                checkpoint_hugetlb=options.checkpoint_hugetlb,
                huge_fallback_bytes=None if limit is None else max(0, limit - plan.host_bytes),
            )
            return Prepared(source, config, plan, room, estimate, pinned)
        except (ValueError, OSError, MemoryError, OverflowError, KeyError, IndexError) as exc:
            return protocol.Placement("failed", {"error": str(exc) or type(exc).__name__})
        except Exception:
            # A backend sizing error must not kill the one reader of all requests and cancellations.
            logging.getLogger(__name__).exception("GPU planning failed")
            return protocol.Placement("failed", {"error": "GPU planning failed"})

    def change(self, scheduler: Scheduler, prepared: Prepared, report: Callable[[protocol.Placement], None]) -> None:
        """Recheck the live page graph and move it at a committed boundary, retaining the original on failure."""
        try:
            engine = scheduler.engine
            if (
                not isinstance(engine, Movable)
                or prepared.source is not self.config
                or scheduler.facts is not self.active
            ):
                raise PlanError("stale or unsupported live placement")
            plan, config = prepared.plan, prepared.config
            if config is self.config:
                report(
                    protocol.Placement(
                        "committed",
                        {
                            "current": self.current(scheduler.facts),
                            "experts_cached": scheduler.facts.experts_cached,
                            "experts_planned": plan.experts_per_layer,
                            "pages": scheduler.facts.pages,
                            "drain_ms": 0.0,
                        },
                    )
                )
                return
            scheduler.state.check_remap(config.pages, plan.page_classes)
            gpu = plan.tiers.vram if plan.tiers is not None else ()
            report(
                protocol.Placement(
                    "draining",
                    {
                        "target_limits": {r.pci: r.limit for r in config.ranks},
                        "target_host_bytes": plan.host_bytes,
                        "target_arena_bytes": plan.arena_bytes,
                        "target_pinned_bytes": plan.pinned_bytes,
                        "target_experts": plan.experts_cached,
                        "estimated_extra_host_bytes": prepared.estimated,
                        "estimated_extra_pinned_bytes": prepared.pinned,
                    },
                )
            )
            start = time.monotonic()
            mapping, commit = scheduler.state.remap(config.pages, plan.page_classes)
            mapped = time.monotonic()
            facts = engine.reshard(config, mapping, gpu, prepared.room)
        except (EngineError, ValueError, PoolExhausted, OSError, MemoryError) as exc:
            report(protocol.Placement("failed", {"error": str(exc) or type(exc).__name__}))
            return
        # All allocations for the scheduler's reference graph precede the publication point.
        commit()
        scheduler.placed(facts)
        self.config, self.plan, self.active = config, plan, facts
        report(
            protocol.Placement(
                "committed",
                {
                    "current": self.current(facts),
                    "experts_cached": facts.experts_cached,
                    "experts_planned": plan.experts_per_layer,
                    "pages": facts.pages,
                    "arena_bytes": facts.host_pinned,
                    "arena_huge_bytes": facts.arena_huge_bytes,
                    "drain_ms": round(1000 * (time.monotonic() - start), 2),
                    "page_map_ms": round(1000 * (mapped - start), 2),
                    "release_confirmed": not self.native,
                    **(facts.migration or {}),
                },
            )
        )

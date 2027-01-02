"""The memory plan: what each card and the host hold, computed before `open` (DESIGN.md, section 6).

Python computes the plan from the tensor table and the options, by MEMORY_BUDGET.md's method, and checks it against the
host's memory (engine/host.py). The model supplies its numbers as a `ModelMemory` (models/<arch>/memory.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from engine.api.abi import MAX_CARDS
from engine.api.interface import PAGE_CELLS, Rank
from engine.gguf_files import shard_identity, shard_paths
from engine.safetensors import checkpoint_files, is_safetensors

if TYPE_CHECKING:
    from engine.models.shared.banks import BankLayout

GIB = 2**30
MIB = 2**20
WORKING_TOLERANCE = 256 * MIB
"""Working-memory uncertainty per card for the fit report and optional KV residency."""

SSD_HOST_FLOOR = 5 * GIB
"""Ordinary host bytes kept outside production tier budgets. An explicit --ram-max caps only the engine."""
SSD_TIER_HEADROOM = 24 * GIB
"""Default SSD margin for models without a host floor, including the timed runner's free-memory margin."""
ARENA_PIECE = GIB
"""The core takes its arena in pieces of this many bytes (the core's kArenaPiece)."""
NGRAM_CACHE_ROWS = 2**20
"""The rows of the n-gram table's cache outside reserved huge pages (the core's default, ngram.h)."""
NGRAM_TAG_BYTES = 8
"""Each n-gram cache row's tag, bytes (row_cache.h)."""
EXPERTS_TOLERANCE = 0.05
EXPERTS_TOLERANCE_MIN = 8
"""How far, as a share of the plan's count or in experts a layer if that is more, the core's cached experts may be
from the plan's before the fit report notes it: the plan's card figures are estimates."""


class PlanError(ValueError):
    """The options do not fit."""


@dataclass(frozen=True, slots=True)
class DevicePool:
    """Physical KV pages shared across slots, their bytes per card and each card's working bytes outside the pool."""

    pages: int
    kv_per_card: int
    working_per_card: int
    card_pool: tuple[int, ...] = ()
    card_working: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelMemory:
    """A model's sizes on each of `cards` cards. Every "per card" figure is one card's share."""

    cards: int
    weights_per_card: int
    """Every tensor outside the expert cache: dense weights, embedding, head, PLE."""
    draft_per_card: int
    working_per_card: int
    """*Estimate*: each card's memory outside the weights, the draft layer, the sequences' reserve and the expert
    cache that no option changes. PlanOptions.working_per_card, the core's figure, replaces this and `working_of`."""
    banks: BankLayout
    """Per-layer vectors and group ranges index target banks in this layout."""
    expert_bytes: int
    """The mean size of one expert, whole."""
    kv_cell_per_card: int
    """K and V per token, one card's heads."""
    indexer_cell_per_card: int
    """The indexer's keys per token, one card's half of the blocks."""
    state_per_card: int
    draft_kv_per_card: int
    resident_cells: int
    """K and V cells kept in VRAM per sequence; the rest streams from host memory."""
    kv_cell_host: int
    """K and V per token in host memory, both cards' heads: the whole authoritative copy."""
    draft_kv_host: int
    checkpoint_bytes: int
    """A checkpoint: the running state only; the KV of its positions stays in its pages (ADR-0033)."""
    max_context: int
    """The longest context a slot may have."""
    trained_context: int
    """The context the model was trained on: what `--context` defaults to. Above it the rotation is scaled."""
    ngram_bytes: int
    """The n-gram table, which stays in the file unless the plan holds it in RAM."""
    ngram_row_bytes: int = 0
    """One row of the n-gram table, bytes; 0: not given, and its cache keeps the default size."""
    working_of: Callable[[PlanOptions, int], int] | None = None
    """*Estimate*: what the options add to `working_per_card`, given them and the KV pool in tokens; None: nothing."""
    card_weights: tuple[int, ...] = ()
    """Each card's weights, bytes, where the cards differ, in place of `weights_per_card`; empty: all hold that."""
    layer_expert_bytes: tuple[int, ...] = ()
    """The mean size of one expert, whole, in each layer, bytes; empty: every layer's is `expert_bytes`."""
    ssd_tier: bool = False
    """The experts VRAM and the arena do not hold stay on the SSD. The arena takes what the host can spare and may be
    empty; without this it holds every expert VRAM does not."""
    engram_cache: int = 0
    """The Engram row cache and its tags, host bytes."""
    ssd_staging_ring: int = 0
    """The ring decode's SSD reads fill, host bytes."""
    prompt_staging_per_card: int = 0
    """Each card's prompt staging slots, bytes, taken before the experts."""
    uniform_cache: bool = False
    """All layers in a group share a cache width and two prompt staging buffers."""
    staging_per_uncached: int = 0
    """Each card's prompt staging for one expert a layer it does not cache, bytes. The core takes it from what the
    experts have, so fewer cached experts cost more of it; `free_per_card` stays the memory before it."""
    draft_host: int = 0
    """Shared host bytes for draft weights and scratch, independent of slot count."""
    draft_codebooks: int = 0
    """The part of draft_host held in immutable selector tables."""
    prompt_host_ring: int = 0
    """The ring prompts stage SSD-tier experts through, host bytes, taken before the arena."""
    hit_curve: tuple[tuple[float, float], ...] = ()
    """A routing profile's hit curve: (share of a layer's experts, hottest first; share of routings they serve), both
    rising, from 0 to 1 between the points given; empty: no profile."""
    groups: tuple[tuple[int, ...], ...] = ()
    """For grouped multi-card layouts: each group's physical card indices; empty for one uniform group."""
    group_layers: tuple[tuple[int, int], ...] = ()
    """For grouped multi-card layouts: each group's [l0, l1) layer range."""
    card_draft: tuple[int, ...] = ()
    """Per-card draft weights when groups differ; empty: all hold `draft_per_card`."""
    card_working: tuple[int, ...] = ()
    """Per-card base working memory when groups differ; empty: all hold `working_per_card`."""
    card_working_of: Callable[[PlanOptions, int], tuple[int, ...]] | None = None
    """Per-card option-dependent working memory when groups differ; None: use `working_of`."""
    card_reserve_of: Callable[[PlanOptions], tuple[int, ...]] | None = None
    """Per-card reserve per sequence when groups differ; None: use `reserve_per_sequence`."""
    card_staging_per_uncached: tuple[int, ...] = ()
    """Per-card prompt staging per uncached expert when groups differ; empty: all hold `staging_per_uncached`."""
    page_classes: int = 0
    """KV page pool classes (1 or 2 for grouped layouts); 0: equal to `cards`."""
    min_context: int = 1
    """The shortest supported context, in tokens."""
    context_multiple: int = 1
    """The required context alignment, in tokens."""
    max_slots: int | None = None
    """The maximum supported slot count, if the model limits it."""
    host_kv_only_if_streamed: bool = False
    """Charge main KV host backing only when the pool exceeds the native resident allocation."""
    ssd_headroom: int | None = None
    """Required free host bytes after planning, separate from --ram-max. None keeps the default SSD arena margin."""
    arena_piece_payload: int = ARENA_PIECE
    """Expert bytes usable in one arena piece, excluding any tail a whole expert cannot fit."""
    device_pool_of: Callable[[PlanOptions], DevicePool] | None = None
    """Size shared device KV and scratch for each candidate instead of reserving KV per sequence."""
    draft_working_of: Callable[[int], int] | None = None
    """Per-card drafter scratch and capture bytes for a prompt chunk, given its capacity in rows."""
    without_draft: ModelMemory | None = None
    """Sizes for --no-draft when removing the drafter also changes the target's allocations."""
    cache_slot_bytes: tuple[int, ...] = ()
    """Packed VRAM bytes of one expert on each rank of its group, in layer order, before VM block rounding."""
    card_kv_cell: tuple[int, ...] = ()
    """Streamable bytes per pool token for each physical card, including any streamable index or draft keys."""
    min_stream_pages: int = 1
    """Smallest resident ring across all slots in pages, including the next verifier batch's claims."""
    kv_stage_cell: int = 0
    """Pinned bytes per context token for a one-layer bridge to a host KV slab, across active ranks."""
    card_state: tuple[int, ...] = ()
    """Recurrent bytes per slot by physical card, for nonuniform device pools."""
    rank_slot_bytes: tuple[tuple[int, ...], ...] = ()
    """Bytes per expert by target bank then group rank, for nonuniform splits. Replaces cache_slot_bytes."""
    ranks: tuple[Rank, ...] = ()
    """Local tensor widths in device order; empty for the default split."""
    packed_cache: bool = False
    """Budget the initial placement in packed bytes. The loader accounts for VM padding when it lends KV."""

    def __post_init__(self) -> None:
        if not self.banks:
            raise ValueError("expected an expert bank layout")
        if not 0 <= self.draft_codebooks <= self.draft_host:
            raise ValueError("draft codebooks must fit in the host draft allocation")
        if not 0 < self.arena_piece_payload <= ARENA_PIECE:
            raise ValueError("invalid arena piece payload")
        if self.ssd_headroom is not None and (not self.ssd_tier or self.ssd_headroom < 0):
            raise ValueError("an explicit host floor needs an SSD tier and a nonnegative byte count")
        if self.card_weights and len(self.card_weights) != self.cards:
            raise ValueError(f"{len(self.card_weights)} card weights for {self.cards} cards")
        if self.layer_expert_bytes and len(self.layer_expert_bytes) != self.layers:
            raise ValueError(f"{len(self.layer_expert_bytes)} expert sizes for {self.layers} layers")
        if self.groups and len(self.groups) != len(self.group_layers):
            raise ValueError(f"{len(self.groups)} groups for {len(self.group_layers)} layer ranges")

        if min(self.expert_sizes) <= 0:
            raise ValueError("expected positive expert sizes")
        if self.cache_slot_bytes and (len(self.cache_slot_bytes) != self.layers or min(self.cache_slot_bytes) <= 0):
            raise ValueError("expected one positive slot size per bank")
        if self.rank_slot_bytes and (self.cache_slot_bytes or len(self.rank_slot_bytes) != self.layers):
            raise ValueError("expected one rank-slot vector per bank instead of cache_slot_bytes")
        if self.ranks and len(self.ranks) != self.cards:
            raise ValueError("expected one rank per card")
        if (self.uniform_cache or self.staging_per_uncached) and len(set(self.expert_counts)) != 1:
            raise ValueError("coupled prompt staging requires uniform bank counts")
        if self.groups:
            start = 0
            for lo, hi in self.group_layers:
                self.banks.blocks(lo, hi)
                if start != lo:
                    raise ValueError("non-contiguous bank groups")
                start = hi
            if (
                not all(self.groups)
                or start != self.layers
                or sorted(d for g in self.groups for d in g) != list(range(self.cards))
            ):
                raise ValueError("incomplete bank or rank coverage")

        if self.rank_slot_bytes:
            for devices, (lo, hi) in _groups(self):
                for row in self.rank_slot_bytes[lo:hi]:
                    if len(row) != len(devices) or min(row) <= 0:
                        raise ValueError("expected a positive bank slot size on each rank")

    @property
    def layers(self) -> int:
        """Number of target banks in placement order."""
        return len(self.banks.target)

    @property
    def experts(self) -> int:
        """Total local IDs across all target banks."""
        return self.banks.offsets[-1]

    @property
    def expert_counts(self) -> tuple[int, ...]:
        """Number of local IDs in each target bank."""
        return tuple(b.experts for b in self.banks.target)

    @property
    def expert_sizes(self) -> tuple[int, ...]:
        """Host bytes per whole expert in target bank order."""
        return self.layer_expert_bytes or (self.expert_bytes,) * self.layers

    def slots_for(self, lo: int, hi: int, rank: int, width: int) -> tuple[int, ...]:
        """Packed bytes per local expert for banks [lo, hi), on a zero-based rank of a width-rank group."""
        if self.rank_slot_bytes:
            return tuple(row[rank] for row in self.rank_slot_bytes[lo:hi])
        return self.cache_slot_bytes[lo:hi] or tuple(-(-b // width) for b in self.expert_sizes[lo:hi])

    @property
    def weights(self) -> tuple[int, ...]:
        """Each card's weights."""
        return self.card_weights or (self.weights_per_card,) * self.cards


@dataclass(frozen=True, slots=True)
class PlanOptions:
    slots: int = 1
    context: int = 0
    """Each slot's context, in tokens; 0: the model's trained context (ModelMemory.trained_context), which `plan` puts
    in its MemoryPlan.options."""
    cards: int = 2
    """Physical cards in the layer groups, from one through eight."""
    usable_vram: int | None = None
    """The smallest card's memory, bytes, as Level Zero reports it, or the mock card's (api/mock.py) where no card is
    read. None: not known, which `plan` refuses."""
    card_vram: tuple[int, ...] = ()
    """Per-card usable memory, bytes, when cards differ in size; empty: every card has `usable_vram`."""
    draft: bool = True
    """The draft layer is loaded, and takes its share of each card."""
    working_per_card: int | None = None
    """Each card's working memory, as ModelMemory.working_per_card: the core's figure from an earlier load when
    `ENGINE_CACHE_DIR` keeps one (working_file); None or multiple layer groups: the model's estimate."""
    checkpoints: int = 8
    kv_tokens: int = 0
    """The KV pool the slots share, in tokens; 0: every slot's own context, plus cached_prefix_pages. It is
    independent of the slot count, and at least one context: a request waits until the pool can reserve its pages
    (seqstate/pages.py)."""
    cached_prefix_pages: int = 0
    """Pages beyond the slots' own, for prefixes that checkpoints keep after their requests end. Every page's indexer
    keys stay in VRAM on both cards (ADR-0033), so each costs experts; with none, prefixes share the pages of the
    slots that are not full."""
    host_working: int = 3 * GIB
    """*Estimate*: the engine process's host memory outside the pinned total: staging and step buffers, the n-gram
    cache, the front end."""
    host_memory: int | None = None
    """The most host memory the engine can take, read from the host (engine/host.py); None: no limit known."""
    arena_memlock: int | None = None
    """Ordinary locked expert bytes available to the process; None for unlimited or explicitly unlocked."""
    ram_max: int | None = None
    """`--ram-max`: a limit the user sets on the host memory the plan may take; None: none."""
    ngram_in_ram: bool = False
    """The whole n-gram table in RAM, counted in the host total but for its part in reserved huge pages."""
    hugetlb_pool: int | None = None
    """`--hugepages`: the host's free reserved huge pages, bytes. The arena's pieces take them first, and what they
    hold is not counted against host_memory, which leaves them out. None: the arena is all in host memory."""
    ngram_hugetlb: int = 0
    """The reserved huge pages the n-gram table takes, bytes, a multiple of huge_page, from what the arena leaves
    (MemoryPlan.hugetlb_left): with ngram_in_ram the table's first part, otherwise its row cache. Not counted against
    host_memory."""
    kv_hugetlb: int = 0
    """The reserved huge pages the streamed target KV pool takes, bytes, a multiple of huge_page, from what
    the arena and n-gram placement leave. Cold experts can yield arena pieces if KV cannot fit ordinary RAM.
    0: ordinary pinned memory."""
    checkpoint_hugetlb: int = 0
    """The reserved huge pages the checkpoint buffers take, bytes, a multiple of huge_page, from what the arena, n-gram
    placement, and streamed KV leave. 0: ordinary pinned memory."""
    huge_page: int = 2 * MIB
    """One reserved huge page (`Hugepagesize`), bytes."""
    vision: Path | bool = False
    """Path to the selected image encoder. True uses the model's default allowance. False disables it."""
    experts_per_layer: int | None = None
    """Maximum target experts cached per layer. Zero leaves all on the host or disk. None uses all free memory."""

    kv_resident: int | None = None
    """KV tokens per slot kept on the cards. None plans automatically; zero forces the full pool into VRAM."""
    prompt_chunk: int | None = None
    """Maximum prompt tokens per pass. None uses the model default. Zero uses one step per token."""
    vm_blocks: tuple[int, ...] = ()
    """VM allocation granularity in bytes, by physical card. Without a probe, estimate two MiB per block."""

    @property
    def devices(self) -> tuple[tuple[int, ...], ...]:
        """Selected device indices in layer order. Empty uses automatic grouping."""
        return self.assignment if isinstance(self, _Selected) else ()

    @property
    def equal(self) -> bool:
        """Whether to size an equal-tensor alternative on the same devices."""
        return isinstance(self, _Selected) and self.force_equal

    @property
    def live(self) -> bool:
        """Whether this plan is for the open engine with its existing tables and request settings."""
        return isinstance(self, _Live)

    def placed(
        self, *, devices: tuple[tuple[int, ...], ...] | None = None, equal: bool = False, live: bool = False
    ) -> PlanOptions:
        """Select groups or tensor balance. Live sizing preserves existing tables across alternative cuts."""
        groups = self.devices if devices is None else devices
        bound = self.live or live
        if self.devices == groups and self.equal == equal and bound == self.live:
            return self
        values = {f.name: getattr(self, f.name) for f in fields(PlanOptions)}
        if bound:
            return _Live(**values, assignment=groups, force_equal=equal)
        if not groups and not equal:
            return PlanOptions(**values)
        return _Selected(**values, assignment=groups, force_equal=equal)

    @property
    def group_vram(self) -> tuple[int, ...]:
        """Memory in bytes for each layer-group rank, or empty if no card size was supplied."""
        if not 1 <= self.cards <= MAX_CARDS:
            raise PlanError(f"expected 1..{MAX_CARDS} cards, got {self.cards}")
        if self.card_vram or self.usable_vram is None:
            return self.card_vram
        return (self.usable_vram,) * self.cards

    @property
    def arena_pool(self) -> int:
        """Reserved bytes available to an elastic expert arena after explicit slab assignments."""
        return max(0, (self.hugetlb_pool or 0) - self.ngram_hugetlb - self.kv_hugetlb - self.checkpoint_hugetlb)

    def slab_bytes(self, payload: int) -> int:
        """Mapped bytes for a slab of `payload` bytes, rounded up to a whole number of huge pages."""
        return -(-payload // self.huge_page) * self.huge_page


# Keep ordinary plans wire-compatible with the independent verifier in older releases.
@dataclass(frozen=True, slots=True)
class _Selected(PlanOptions):
    assignment: tuple[tuple[int, ...], ...] = ()
    force_equal: bool = False


@dataclass(frozen=True, slots=True)
class _Live(_Selected):
    """The active engine keeps its table pages and drafter across the change."""


@dataclass(frozen=True, slots=True)
class Tiers:
    """Where a model with an SSD tier holds its experts, as counts per layer. An expert is in one tier only; filling
    goes hottest first into VRAM, the next into the arena, and the SSD holds the rest."""

    layer_expert_bytes: tuple[int, ...]
    """The mean size of one expert, whole, in each layer, bytes."""
    vram: tuple[int, ...]
    """Experts each layer holds in VRAM, across the cards."""
    arena: tuple[int, ...]
    """Experts each layer holds in the host arena."""
    ssd: tuple[int, ...]
    """Experts each layer leaves on the SSD."""
    bank_routes: tuple[int, ...]
    """Selections per token by target bank."""
    hit_curve: tuple[tuple[float, float], ...] = ()
    """As ModelMemory.hit_curve."""

    def bytes_of(self, experts: tuple[int, ...]) -> int:
        """The bytes of one tier's experts, whole."""
        return sum(n * b for n, b in zip(experts, self.layer_expert_bytes, strict=True))

    def _served(self, held: float) -> float:
        """The hit curve at a share of a layer's experts."""
        points = [(0.0, 0.0), *self.hit_curve, (1.0, 1.0)]
        for (x0, y0), (x1, y1) in pairwise(points):
            if held <= x1:
                return y0 if x1 == x0 else y0 + (y1 - y0) * (held - x0) / (x1 - x0)
        return 1.0

    def routing_shares(self) -> tuple[float, float, float] | None:
        """Expected routing share by tier, weighted by selections per bank. None without a profile."""
        if not self.hit_curve:
            return None
        vram = arena = 0.0
        for v, a, s, k in zip(self.vram, self.arena, self.ssd, self.bank_routes, strict=True):
            total = v + a + s
            hot = self._served(v / total)
            vram += k * hot
            arena += k * (self._served((v + a) / total) - hot)
        routes = sum(self.bank_routes)
        return vram / routes, arena / routes, 1.0 - (vram + arena) / routes

    def ssd_per_token(self) -> tuple[float, float]:
        """Expected SSD reads and bytes for one token, using uniform routing without a hit curve."""
        reads = size = 0.0
        for v, a, s, b, k in zip(
            self.vram, self.arena, self.ssd, self.layer_expert_bytes, self.bank_routes, strict=True
        ):
            total = v + a + s
            share = 1.0 - self._served((v + a) / total) if self.hit_curve else s / total
            reads += k * share
            size += k * share * b
        return reads, size


@dataclass(frozen=True, slots=True)
class HostPageBudget:
    """Allocation of the host's reserved huge-page pool (`vm.nr_hugepages`) in ADR-0070 order."""

    arena: int
    ngram: int
    kv: int
    checkpoints: int
    unassigned: int


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    options: PlanOptions
    cards: int
    usable_vram: int
    layers: int
    banks: BankLayout
    """Layout of the target banks and any drafter used for this plan."""
    weights_per_card: int
    draft_per_card: int
    working_per_card: int
    reserve_per_sequence: int
    reserve_per_card: int
    free_per_card: int
    experts_cached: int
    experts_total: int
    arena_bytes: int
    streamed_kv_bytes: int
    checkpoint_bytes: int
    pages: int
    kv_resident_cells: int
    ngram_bytes: int
    draft_kv_bytes: int = 0
    """The plan's draft KV allowance in `streamed_kv_bytes`, excluded from the huge-page budget."""
    card_weights: tuple[int, ...] = ()
    """Each card's weights; `weights_per_card` is the largest."""
    card_free: tuple[int, ...] = ()
    """Each card's memory free for experts; `free_per_card` is the smallest."""
    card_layer_experts: tuple[tuple[int, ...], ...] = ()
    """Each card's independent capacity by target bank. Only counts that fit every rank enter the placement.
    Empty for coupled staging, where the native loader sets one count per group."""
    tiers: Tiers | None = None
    """Per-layer counts, or None when the plan uses the unbounded two-tier loader."""
    engram_cache_bytes: int = 0
    """As ModelMemory.engram_cache, host bytes."""
    ssd_staging_bytes: int = 0
    """Host bytes committed to SSD staging in this plan."""
    ssd_ring_if_spilled: int | None = None
    """Host bytes an SSD-backed plan needs for its ring. None if this model cannot spill."""
    draft_host_bytes: int = 0
    """As ModelMemory.draft_host, when drafting."""
    prompt_host_ring_bytes: int = 0
    """As ModelMemory.prompt_host_ring, host bytes."""
    prompt_staging_per_card: int = 0
    """As ModelMemory.prompt_staging_per_card, bytes on each card."""
    expert_bytes: int = 0
    """As ModelMemory.expert_bytes."""
    ngram_row_bytes: int = 0
    """As ModelMemory.ngram_row_bytes."""
    ssd_headroom: int | None = None
    """Host floor in bytes, or None for the default SSD arena margin."""
    kv_staging_bytes: int = 0
    """Pinned bridge for a host KV slab, bytes across all cards."""
    shared_kv_per_card: int = 0
    """Device KV bytes shared by all slots, included in reserve_per_card but not reserve_per_sequence."""
    arena_piece_payload: int = ARENA_PIECE
    """As ModelMemory.arena_piece_payload."""
    page_classes: int = 1
    """Number of physical KV page classes in the plan."""
    grouped: bool = False
    """Cards own different layer ranges, so one working-memory figure cannot describe the load."""

    @property
    def ranks(self) -> tuple[Rank, ...]:
        """Local tensor widths in device order; empty for the default split."""
        return self.widths if isinstance(self, SplitPlan) else ()

    def bank_span(self, card: int) -> tuple[int, int]:
        """Half-open expert bank range on a card of a selected target, in routing order."""
        if isinstance(self, SplitPlan) and self.spans:
            return self.spans[card]
        return 0, self.layers

    @property
    def ordinary_host_limit(self) -> int | None:
        """Ordinary host bytes available after the model's floor and RAM cap, or None if unbounded."""
        return host_limit(_after_floor(self.ssd_headroom, self.options))

    @property
    def pinned_bytes(self) -> int:
        """Everything `open` pins in host memory, which a wake pins again after a sleep but for the arena."""
        return self.arena_bytes + self.streamed_kv_bytes + self.checkpoint_bytes + self.checkpoint_staging_bytes

    @property
    def checkpoint_staging_bytes(self) -> int:
        """One ordinary pinned slot shared by all checkpoints on reserved pages."""
        return self.checkpoint_reserved_bytes // self.options.checkpoints if self.options.checkpoints else 0

    @property
    def experts_per_layer(self) -> int:
        """Truncated mean over target banks, in the same units as the core."""
        return self.experts_cached // self.layers

    @property
    def arena_reserved_bytes(self) -> int:
        """The part of the arena in reserved huge pages (PlanOptions.hugetlb_pool): the core's whole pieces that fit
        in them."""
        return self.arena_payload(self.arena_hugetlb_claim)

    def arena_payload(self, mapped_bytes: int) -> int:
        """Planned expert bytes backed by the first mapped_bytes of whole arena pieces."""
        return min(self.arena_bytes, mapped_bytes // ARENA_PIECE * self.arena_piece_payload)

    @property
    def arena_bound_bytes(self) -> int:
        """The arena at its largest. It grows after the load as the KV pool takes card memory from the expert cache,
        down to the experts a layer the core keeps room for with the whole pool backed (`experts_floor`). The plan's
        count is that figure, as it reserves the whole pool too, less the fit report's tolerance for an estimate. A
        model with an SSD tier fills its arena once: its bound is its size."""
        if self.tiers is not None or not self.expert_bytes:
            return self.arena_bytes
        cached = self.experts_per_layer
        floor = max(0, cached - max(EXPERTS_TOLERANCE_MIN, round(EXPERTS_TOLERANCE * cached)))
        return max(self.arena_bytes, (self.experts_total // self.layers - floor) * self.layers * self.expert_bytes)

    @property
    def arena_hugetlb_claim(self) -> int:
        """The reserved huge pages kept for the arena: its pieces at its largest, and one more for the experts that do
        not fit a piece's end, within PlanOptions.hugetlb_pool."""
        pool = self.options.hugetlb_pool
        if pool is None:
            return 0
        # Moving the KV slab can free enough ordinary RAM to keep every remaining expert.
        # Retain the reassigned pages even if that final plan no longer needs a disk tier.
        if self.tiers is not None or (
            self.options.kv_hugetlb and self.ssd_ring_if_spilled is not None and self.ordinary_host_limit is not None
        ):
            pool = self.options.arena_pool
        elif self.options.live:
            pool -= self.options.ngram_hugetlb
        bound = self.arena_bound_bytes
        pieces = -(-bound // self.arena_piece_payload) + 1 if bound else 0
        return min(pool // ARENA_PIECE * ARENA_PIECE, pieces * ARENA_PIECE)

    @property
    def hugetlb_left(self) -> int:
        """The reserved huge pages the arena leaves at its largest, in whole huge pages, bytes."""
        pool = self.options.hugetlb_pool
        if pool is None:
            return 0
        page = self.options.huge_page
        return max(0, pool - self.arena_hugetlb_claim) // page * page

    @property
    def ngram_host_bytes(self) -> int:
        """The n-gram table's host memory outside reserved huge pages: its part past them when it is in RAM."""
        if not self.options.ngram_in_ram:
            return 0
        return max(0, self.ngram_bytes - self.options.ngram_hugetlb)

    @property
    def ngram_cache_rows(self) -> int:
        """Rows cached for a file-backed table. A RAM table uses no row cache."""
        o = self.options
        if o.ngram_in_ram:
            return 0
        if not o.ngram_hugetlb or not self.ngram_row_bytes:
            return NGRAM_CACHE_ROWS
        return max(NGRAM_CACHE_ROWS, o.ngram_hugetlb // (self.ngram_row_bytes + NGRAM_TAG_BYTES))

    @property
    def kv_reserved_bytes(self) -> int:
        """Streamed target KV payload bytes placed in reserved huge pages."""
        if not self.options.kv_hugetlb:
            return 0
        return max(0, self.streamed_kv_bytes - self.draft_kv_bytes)

    @property
    def checkpoint_reserved_bytes(self) -> int:
        """Checkpoint payload bytes placed in reserved huge pages."""
        if not self.options.checkpoint_hugetlb:
            return 0
        return self.checkpoint_bytes

    def host_page_budget(self, *, kv_staged: bool = True, checkpoint_copy: bool = True) -> HostPageBudget:
        """Partition `options.hugetlb_pool` across arena -> n-gram -> streamed KV -> checkpoints (ADR-0070).

        `kv_staged` enables placing the target streamed KV pool in remaining reserved huge pages when the whole
        payload fits. An SSD-backed arena may return pieces when ordinary memory cannot hold that payload;
        `checkpoint_copy` enables placing conversation checkpoints in what remains after KV.
        """
        if self.options.hugetlb_pool is None:
            return HostPageBudget(0, 0, 0, 0, 0)
        page = self.options.huge_page
        arena = self.arena_hugetlb_claim
        left = self.hugetlb_left
        ngram = self.options.ngram_hugetlb
        if ngram < 0 or ngram > left or ngram % page != 0:
            raise ValueError(f"ngram_hugetlb {ngram} must be in 0..{left} and a multiple of {page}")
        rem = left - ngram
        kv_need = max(0, self.streamed_kv_bytes - self.draft_kv_bytes)
        kv_round = self.options.slab_bytes(kv_need) if kv_staged else 0
        limit = self.ordinary_host_limit
        fixed = self.host_bytes - (self.arena_bytes - self.arena_reserved_bytes)
        # The provisional plan can have no disk tier until ordinary RAM is capped. Reclaim arena
        # pieces only if even an empty arena plus its disk ring would leave the KV slab short.
        if (
            limit is not None
            and self.host_bytes > limit
            and self.ssd_ring_if_spilled is not None
            and fixed - self.ssd_staging_bytes + self.ssd_ring_if_spilled > limit
            and rem < kv_round <= rem + arena
        ):
            keep = (rem + arena - kv_round) // ARENA_PIECE * ARENA_PIECE
            rem += arena - keep
            arena = keep
        kv = kv_round if 0 < kv_round <= rem else 0
        rem -= kv
        ckpt_round = self.options.slab_bytes(self.checkpoint_bytes) if checkpoint_copy else 0
        checkpoints = ckpt_round if 0 < ckpt_round <= rem else 0
        rem -= checkpoints
        return HostPageBudget(arena, ngram, kv, checkpoints, rem)

    @property
    def host_bytes(self) -> int:
        """The host memory the engine takes: the pinned total but for the parts in reserved huge pages, the working
        estimate, and the n-gram table's part outside them when it is in RAM."""
        return (
            self.pinned_bytes
            - self.arena_reserved_bytes
            - self.kv_reserved_bytes
            - self.checkpoint_reserved_bytes
            + self.options.host_working
            + self.draft_host_bytes
            + self.ngram_host_bytes
            + self.host_caches_bytes
        )

    @property
    def host_caches_bytes(self) -> int:
        """The Engram cache and the staging rings, which a model without them leaves at 0."""
        return self.engram_cache_bytes + self.ssd_staging_bytes + self.prompt_host_ring_bytes + self.kv_staging_bytes

    def working_from(self, expert_budget: int) -> int:
        """The working memory per card that the core's load shows: the plan's figure, and the part of the plan's free
        memory the core did not have for experts. `expert_budget` is the core's, its smallest card's
        (EngineFacts.expert_budget). Only valid for a single group."""
        return self.working_per_card + self.free_per_card - expert_budget

    def rows(self) -> list[tuple[str, str]]:
        def gib(n: int) -> str:
            return f"{n:,} B ({n / GIB:.2f} GiB)"

        def range_of(counts: tuple[int, ...]) -> str:
            return f"{min(counts):,}-{max(counts):,}" if min(counts) != max(counts) else f"{min(counts):,}"

        o = self.options
        rows = [
            ("sequences x context", f"{o.slots} x {o.context:,}"),
            ("cards", str(self.cards)),
            ("usable VRAM per card", gib(self.usable_vram)),
            ("weights per card", gib(self.weights_per_card)),
            ("draft layer per card", gib(self.draft_per_card)),
            *([("draft on the host", gib(self.draft_host_bytes))] if self.draft_host_bytes else []),
            ("working memory per card (estimate)", gib(self.working_per_card)),
            ("reserve per sequence per card", gib(self.reserve_per_sequence)),
            *([("shared KV pool per card", gib(self.shared_kv_per_card))] if self.shared_kv_per_card else []),
            ("free for experts per card", gib(self.free_per_card)),
            ("experts cached", f"{self.experts_cached:,} of {self.experts_total:,}"),
            ("host arena", gib(self.arena_bytes)),
            *(
                [("host arena in reserved huge pages", gib(self.arena_reserved_bytes))]
                if o.hugetlb_pool is not None
                else []
            ),
            ("streamed KV", gib(self.streamed_kv_bytes)),
            ("checkpoints", f"{o.checkpoints} x {self.checkpoint_bytes // o.checkpoints if o.checkpoints else 0:,} B"),
            ("pinned host memory", gib(self.pinned_bytes)),
            ("n-gram table", f"{gib(self.ngram_bytes)}, {'in RAM' if o.ngram_in_ram else 'read from the file'}"),
            *(
                [
                    ("n-gram cache", f"{self.ngram_cache_rows:,} rows"),
                    ("reserved huge pages kept for the arena at its largest", gib(self.arena_hugetlb_claim)),
                    ("n-gram table or cache in reserved huge pages", gib(o.ngram_hugetlb)),
                    ("streamed KV in reserved huge pages", gib(o.kv_hugetlb)),
                    ("checkpoints in reserved huge pages", gib(o.checkpoint_hugetlb)),
                    (
                        "unassigned reserved huge pages",
                        gib(self.hugetlb_left - o.ngram_hugetlb - o.kv_hugetlb - o.checkpoint_hugetlb),
                    ),
                ]
                if o.hugetlb_pool is not None
                else []
            ),
            ("host memory with working set (estimate)", gib(self.host_bytes)),
            ("KV pages", f"{self.pages:,} of {PAGE_CELLS} cells"),
        ]
        if len(set(self.card_weights)) > 1:
            rows += [(f"weights on card {i}", gib(w)) for i, w in enumerate(self.card_weights)]
        rows += [(f"experts a layer on card {i}", range_of(c)) for i, c in enumerate(self.card_layer_experts)]
        if (t := self.tiers) is not None:
            rows += [
                (f"{name} tier, experts a layer", f"{range_of(n)}, {gib(t.bytes_of(n))}")
                for name, n in (("VRAM", t.vram), ("arena", t.arena), ("SSD", t.ssd))
            ]
            rows += [
                ("Engram row cache", gib(self.engram_cache_bytes)),
                ("SSD staging ring", gib(self.ssd_staging_bytes)),
                ("prompt staging per card", gib(self.prompt_staging_per_card)),
                ("prompt host ring", gib(self.prompt_host_ring_bytes)),
                ("host headroom", gib(SSD_TIER_HEADROOM if self.ssd_headroom is None else self.ssd_headroom)),
            ]
        return rows


@dataclass(frozen=True, slots=True)
class SplitPlan(MemoryPlan):
    """A selected placement with rank widths and optional per-device [first, end) routing-bank spans.
    An empty tuple selects the equal widths or the single layer group, respectively.
    """

    widths: tuple[Rank, ...] = ()
    spans: tuple[tuple[int, int], ...] = ()
    draft_codebook_bytes: int = 0
    """Immutable selector tables in draft_host_bytes handed over at a live change."""


def model_files(model: Path) -> tuple[Path, ...]:
    """Files identifying a model for cache keys, starting with its first shard. Accept any GGUF shard or indexed
    safetensors input. Raise ValueError for an invalid index or shard name, OSError on index I/O failure."""
    return checkpoint_files(model) if is_safetensors(model) else shard_paths(model)


def working_file(cache: Path, model: Path, o: PlanOptions, more: str) -> Path:
    """Where the core's working memory per card is kept between starts, in `ENGINE_CACHE_DIR`: a file for
    the model and projector shard identities, engine version and options that affect allocations before the experts.
    `more` names the rest of those options (the draft layer, determinism, ...).
    Raise ValueError for an invalid index or shard name, OSError if a model file or VERSION is inaccessible."""
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    key = "\n".join(
        (
            shard_identity(model_files(model)),
            shard_identity(model_files(o.vision)) if isinstance(o.vision, Path) and o.vision != model else "",
            version,
            f"cards={o.cards} vram={o.usable_vram} card_vram={o.card_vram} groups={os.environ.get('ENGINE_GROUPS', '')}"
            f" devices={o.devices} equal={o.equal or os.environ.get('ENGINE_EQUAL_SPLIT') == '1'}"
            f" slots={o.slots} context={o.context} kv_tokens={o.kv_tokens} prefix_pages={o.cached_prefix_pages}"
            f" experts={o.experts_per_layer} chunk={o.prompt_chunk} resident={o.kv_resident} blocks={o.vm_blocks}",
            more,
        )
    )
    return cache / f"working-{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"


def read_working(file: Path) -> int | None:
    """The working memory per card kept in `file`, or None if there is none to use."""
    try:
        n = json.loads(file.read_text())["working_per_card"]
    except OSError, ValueError, KeyError, TypeError:
        return None
    return n if isinstance(n, int) and n > 0 else None


def write_working(file: Path, n: int) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"working_per_card": n}) + "\n")
    tmp.replace(file)


def reserve_per_sequence(m: ModelMemory, context: int) -> int:
    """One sequence's share of one card: resident K and V, the indexer's keys, the state, the draft ring."""
    return (
        m.kv_cell_per_card * min(context, m.resident_cells)
        + m.indexer_cell_per_card * context
        + m.state_per_card
        + m.draft_kv_per_card
    )


def choose_split(
    memory: ModelMemory,
    options: PlanOptions,
    resize: Callable[[PlanOptions], ModelMemory] | None,
    measure: Callable[[ModelMemory, PlanOptions], MemoryPlan],
    rebalance: Callable[[tuple[int, ...]], ModelMemory] | None = None,
) -> MemoryPlan:
    """Compare equal and capacity-weighted cuts on identical devices and request settings.

    resize sizes another cut from the same tensor metadata. measure includes KV, checkpoint, vision and
    draft policy. rebalance, when provided, builds a candidate with explicit per-group expert cuts so
    over-skewed cuts can step back toward equal work when residency does not drop. Prefer balanced
    compute when skew would not buy residency. Propagate the original placement error if neither
    candidate fits.
    """
    if not memory.ranks or options.equal or resize is None:
        return measure(memory, options)

    def no_worse(a: MemoryPlan, b: MemoryPlan) -> bool:
        return (
            a.experts_cached >= b.experts_cached
            and a.arena_bytes <= b.arena_bytes
            and a.streamed_kv_bytes <= b.streamed_kv_bytes
            and a.options.context >= b.options.context
            and a.pages >= b.pages
        )

    def balanced() -> MemoryPlan:
        base = options.placed(equal=True)
        even = measure(resize(base), base)
        # Equal cuts are a planner choice, not a change to the requested policy.
        return replace(even, options=even.options.placed(equal=options.equal))

    try:
        candidate = measure(memory, options)
    except PlanError as error:
        try:
            return balanced()
        except PlanError:
            raise error from None
    try:
        even = balanced()
    except PlanError:
        even = None
    if even is not None and no_worse(even, candidate):
        return even
    if rebalance is None or not candidate.ranks:
        return candidate

    groups = _groups(memory)
    cuts = [candidate.ranks[devs[0]].ff if len(devs) == 2 else 0 for devs, _ in groups]
    best = candidate
    for g, (devs, _) in enumerate(groups):
        if len(devs) != 2:
            continue
        r0, r1 = best.ranks[devs[0]], best.ranks[devs[1]]
        tile = r0.ff_alignment
        if not tile or not r0.ff or r0.ff == r1.ff:
            continue
        half = (r0.ff + r1.ff) // 2
        step = -tile if r0.ff > half else tile
        cur = r0.ff
        while abs(cur - half) > tile:
            nxt = cur + step
            trial_cuts = tuple(nxt if i == g else c for i, c in enumerate(cuts))
            try:
                trial = measure(rebalance(trial_cuts), options)
            except PlanError:
                break
            if no_worse(trial, best):
                best = trial
                cuts[g] = nxt
                cur = nxt
            else:
                break
    return best


def plan(m: ModelMemory, o: PlanOptions) -> MemoryPlan:
    """The plan for the options. Raises PlanError, with options that fit where there are some, when the cards or the
    host's memory are too small, or when a reserved slab budget cannot hold its payload."""
    if o.context == 0:
        o = replace(o, context=m.trained_context)
    if (len(m.groups) > 1 or m.ranks) and o.working_per_card is not None:
        o = replace(o, working_per_card=None)
    try:
        p = _plan(m, o)
    except PlanError as exc:
        # Live requests keep their slots, context and drafter. Searching for
        # smaller startup configurations would compete with those requests.
        if o.live or not exc.args[0].startswith("the cards are"):
            raise
        raise PlanError(f"{exc} {_what_fits(m, o, _plan_limit(m, o))}") from None
    limit = _plan_limit(m, o)
    if limit is not None and p.host_bytes > limit:
        reason = (
            f"the engine needs {p.host_bytes / GIB:.1f} GiB of host memory ({p.pinned_bytes / GIB:.1f} GiB pinned: "
            f"arena {p.arena_bytes / GIB:.1f}, streamed KV {p.streamed_kv_bytes / GIB:.1f}, checkpoints "
            f"{p.checkpoint_bytes / GIB:.1f}; working set {o.host_working / GIB:.1f}, an estimate"
            f"{f'; Engram cache and staging rings {p.host_caches_bytes / GIB:.1f}' if p.host_caches_bytes else ''}), "
            f"over the {limit / GIB:.1f} GiB {_limit_name(_after_floor(m.ssd_headroom, o))}."
        )
        raise PlanError(reason if o.live else f"{reason} {_what_fits(m, o, limit)}")
    return p


NGRAM_MARGIN_SHARE = 0.5
"""The share of the host's memory, at least 8 GiB, left free after the n-gram table's part outside reserved huge pages
moves into RAM: the unlocked arena takes the host's free 2 MiB blocks, and with too few of them the host moves and
swaps its small pages, which stops the cards (docs/measurements/MEASUREMENTS.md#2026-11-04-ngram-room). Reserved huge
pages are outside the host's other memory, so a part in them takes no margin (ADR-0070)."""


def ngram_fits(p: MemoryPlan, mem_total: int | None, hugetlb: int = 0) -> bool:
    """Whether the host has room for the n-gram table in RAM beside the plan (the plan's own table not counted), with
    its first `hugetlb` bytes in reserved huge pages."""
    ordinary = max(0, p.ngram_bytes - hugetlb)
    if hugetlb and ordinary == 0:
        return True
    limit = host_limit(p.options)
    if limit is None or mem_total is None:
        return False
    total = p.host_bytes - p.ngram_host_bytes
    return limit - total - ordinary >= max(8 * GIB, NGRAM_MARGIN_SHARE * mem_total)


def ngram_auto(p: MemoryPlan, mem_total: int | None) -> tuple[bool, int]:
    """`--ngram-ram auto`: whether the n-gram table goes in RAM, and the reserved huge pages it takes, bytes
    (PlanOptions.ngram_in_ram and ngram_hugetlb). The table takes what the arena leaves of them at its largest
    (MemoryPlan.hugetlb_left). It goes in RAM whole when they and the host's memory, under ngram_fits's margin, hold
    it; otherwise its row cache fills them, when they hold more rows than the default cache. Without reserved huge
    pages this is ngram_fits alone."""
    left, page = p.hugetlb_left, p.options.huge_page
    whole = min(left, -(-p.ngram_bytes // page) * page)
    if ngram_fits(p, mem_total, whole):
        return True, whole
    row = p.ngram_row_bytes + NGRAM_TAG_BYTES
    rows = min(left // row, p.ngram_bytes // p.ngram_row_bytes) if p.ngram_row_bytes else 0
    if rows <= NGRAM_CACHE_ROWS:
        return False, 0
    return False, min(left, -(-rows * row // page) * page)


def host_limit(o: PlanOptions) -> int | None:
    known = [v for v in (o.host_memory, o.ram_max) if v is not None]
    return min(known) if known else None


def _after_floor(floor: int | None, o: PlanOptions) -> PlanOptions:
    if floor is None or o.host_memory is None:
        return o
    return replace(o, host_memory=max(0, o.host_memory - floor))


def _plan_limit(m: ModelMemory, o: PlanOptions) -> int | None:
    return host_limit(_after_floor(m.ssd_headroom, o))


def _limit_name(o: PlanOptions) -> str:
    if o.ram_max is not None and (o.host_memory is None or o.ram_max <= o.host_memory):
        return "--ram-max allows"
    return "the host can give (MemAvailable, or the cgroup's memory.max)"


def _what_fits(m: ModelMemory, o: PlanOptions, limit: int | None) -> str:
    """Options that fit the cards and the host limit: fewer slots first, then a shorter context, no
    checkpoints, no draft layer; or what to change when none does. The arena holds every expert the cards leave out,
    or with an SSD tier takes only what is spare, so a smaller model file is the remaining way."""
    fits: list[str] = []
    for slots in range(o.slots - 1, 0, -1):
        if _fits(m, replace(o, slots=slots), limit):
            fits.append(f"--slots {slots}")
            break
    multiple = m.context_multiple
    minimum = -(-m.min_context // multiple) * multiple
    context = o.context
    while context > minimum:
        context = max(minimum, context // (2 * multiple) * multiple)
        if _fits(m, replace(o, context=context), limit):
            fits.append(f"--context {context} (with --slots {o.slots})")
            break
    if o.checkpoints and _fits(m, replace(o, checkpoints=0), limit):
        fits.append("--checkpoints 0")
    if o.draft and _fits(m.without_draft or m, replace(o, draft=False), limit):
        fits.append("--no-draft")
    if not fits:
        return "No slot count or context fits: free host memory, or use a smaller model file."
    return "Options that fit: " + "; ".join(fits) + "; or a smaller model file."


def _fits(m: ModelMemory, o: PlanOptions, limit: int | None) -> bool:
    try:
        candidate = _plan(m, o)
        return limit is None or candidate.host_bytes <= limit
    except PlanError:
        return False


def _fill(budget: int, sizes: Sequence[int], caps: Sequence[int], block: int = 1) -> tuple[int, ...]:
    """Whole experts per layer for `budget` bytes: each layer the same bytes, and what a layer cannot use, once it
    holds all `caps` of its experts, goes to the others. `sizes`: bytes of one expert in each layer."""
    out = [0] * len(sizes)
    left = budget
    order = sorted(range(len(sizes)), key=lambda i: caps[i] * sizes[i])
    for done, i in enumerate(order):
        share = left // (len(sizes) - done) // block * block
        out[i] = min(caps[i], share // sizes[i])
        left -= -(-(out[i] * sizes[i]) // block) * block
    return tuple(out)


def _arena_budget(m: ModelMemory, o: PlanOptions, pinned_outside_arena: int) -> int:
    """What a model with an SSD tier may give its arena: the reserved huge pages' whole pieces, and what the host can
    spare; the host's part is 0 when it has none to spare, or is not known."""
    payload = m.arena_piece_payload
    if m.uniform_cache:
        # At a piece boundary the next variable-sized expert may not fit. Include 256-byte alignment.
        largest = max(m.layer_expert_bytes, default=m.expert_bytes)
        payload = max(0, payload - (-(-largest // 256) * 256 - 1))
    reserved = o.arena_pool // ARENA_PIECE * payload
    # Qwen locks the alignment slack too. Nano trims it before mlock2.
    piece = ARENA_PIECE + (2 * MIB if m.uniform_cache else 0)
    locked = max(0, o.arena_memlock) // piece * payload if o.arena_memlock is not None else None
    limit = _plan_limit(m, o)
    if limit is None:
        return reserved + (locked or 0)
    ngram = max(0, m.ngram_bytes - o.ngram_hugetlb) if o.ngram_in_ram else 0
    caches = m.engram_cache + m.ssd_staging_ring + m.prompt_host_ring + (m.draft_host if o.draft else 0)
    margin = SSD_TIER_HEADROOM if m.ssd_headroom is None else 0
    ordinary = max(0, limit - pinned_outside_arena - o.host_working - ngram - caches - margin)
    return reserved + (min(ordinary, locked) if locked is not None else ordinary)


def _vm_blocks(m: ModelMemory, o: PlanOptions) -> tuple[int, ...]:
    blocks = o.vm_blocks or (2 * MIB,) * m.cards
    if len(blocks) != m.cards or min(blocks) <= 0:
        raise PlanError("expected a positive VM block size per card")
    return blocks


def _layer_experts(
    m: ModelMemory, o: PlanOptions, card_free: tuple[int, ...], pinned_outside_arena: int
) -> tuple[tuple[tuple[int, ...], ...], Tiers]:
    """Fill each rank independently, then choose a placement that fits every slice of each logical expert."""
    counts = m.expert_counts
    caps = counts if o.experts_per_layer is None else tuple(min(n, o.experts_per_layer) for n in counts)
    blocks = _vm_blocks(m, o) if not m.packed_cache else (1,) * m.cards
    per_card = [[0] * m.layers for _ in range(m.cards)]
    placed = [0] * m.layers
    for devs, (lo, hi) in _groups(m):
        slots = [m.slots_for(lo, hi, rank, len(devs)) for rank in range(len(devs))]
        for d, sizes in zip(devs, slots, strict=True):
            per_card[d][lo:hi] = _fill(card_free[d], sizes, caps[lo:hi], blocks[d])
        # With equal slices and blocks the tightest budget preserves byte carry between banks.
        if all(s == slots[0] and blocks[d] == blocks[devs[0]] for d, s in zip(devs, slots, strict=True)):
            placed[lo:hi] = per_card[min(devs, key=card_free.__getitem__)][lo:hi]
        else:
            placed[lo:hi] = [min(per_card[d][i] for d in devs) for i in range(lo, hi)]
    on_cards = tuple(tuple(row) for row in per_card)
    return on_cards, _residency(m, o, tuple(placed), pinned_outside_arena)


def _residency(m: ModelMemory, o: PlanOptions, vram: tuple[int, ...], pinned: int) -> Tiers:
    """Split each bank's tail by bytes. The loader places the hottest remaining IDs in the arena."""
    sizes = m.expert_sizes
    left = tuple(e - n for e, n in zip(m.expert_counts, vram, strict=True))
    arena = _fill(_arena_budget(m, o, pinned), sizes, left) if m.ssd_tier else left
    ssd = tuple(n - a for n, a in zip(left, arena, strict=True))
    routes = tuple(b.used for b in m.banks.target)
    return Tiers(sizes, vram, arena, ssd, routes, m.hit_curve)


def _groups(m: ModelMemory) -> tuple[tuple[tuple[int, ...], tuple[int, int]], ...]:
    if m.groups:
        return tuple(zip(m.groups, m.group_layers, strict=True))
    return ((tuple(range(m.cards)), (0, m.layers)),)


def _kv_placement(
    m: ModelMemory, o: PlanOptions, pages: int, free: tuple[int, ...], cell: tuple[int, ...]
) -> tuple[int, int]:
    """Return resident tokens per slot (zero for full VRAM) and physical pages in the host copy."""
    blocks = _vm_blocks(m, o)
    classes = m.page_classes or m.cards
    stripe = PAGE_CELLS * classes
    if o.kv_resident is None:
        # A layer's final block cannot hold the next layer's experts. A full pool must fit on every rank.
        counts = m.expert_counts
        full = True
        preferred = -(-m.resident_cells // stripe)
        spare = capacity = preferred
        for devs, (lo, hi) in _groups(m):
            for rank, d in enumerate(devs):
                block = blocks[d]
                slots = m.slots_for(lo, hi, rank, len(devs))
                experts = sum(-(-(size * n) // block) for size, n in zip(slots, counts[lo:hi], strict=True)) * block
                available = free[d] // block * block
                full &= experts + cell[d] * pages * PAGE_CELLS <= available
                if cell[d]:
                    width = cell[d] * stripe * o.slots
                    stage = m.card_staging_per_uncached[d] if m.card_staging_per_uncached else m.staging_per_uncached
                    # Preserve all experts if they leave space for a legal ring. Otherwise leave at least
                    # enough room to stage uncached experts even on a small card.
                    spare = min(spare, (available - experts) // width)
                    capacity = min(capacity, (available - min(experts, stage * max(counts[lo:hi]))) // width)
        if full:
            return 0, 0
        minimum = -(-m.min_stream_pages // (o.slots * classes))
        cells = max(minimum, spare if spare >= minimum else capacity) * stripe
    else:
        cells = -(-o.kv_resident // stripe) * stripe
    if not cells or o.slots * cells >= pages * PAGE_CELLS:
        return 0, 0
    if o.slots * cells < m.min_stream_pages * PAGE_CELLS:
        raise PlanError(f"--kv-resident must leave at least {m.min_stream_pages} resident pages across all slots")
    if pages * PAGE_CELLS + o.slots * cells >= 1 << 32:
        raise PlanError("the resident ring and KV pool must fit a uint32 cell address")
    return cells, pages


def _plan(m: ModelMemory, o: PlanOptions) -> MemoryPlan:
    if o.kv_resident is not None and not 0 <= o.kv_resident < 1 << 32:
        raise PlanError("--kv-resident must be a nonnegative uint32")
    if o.prompt_chunk is not None and (not 0 <= o.prompt_chunk <= 131072 or o.prompt_chunk % 64):
        raise PlanError("--prompt-chunk must be zero or a multiple of 64 up to 131072")
    largest = max(m.expert_counts)
    if o.experts_per_layer is not None and not 0 <= o.experts_per_layer <= largest:
        raise PlanError(f"--experts must be between 0 and {largest}")
    if o.slots < 1:
        raise PlanError("at least one slot")
    if m.max_slots is not None and o.slots > m.max_slots:
        raise PlanError(f"at most {m.max_slots} slots are supported, got {o.slots}")
    if m.min_context > 1 and o.context < m.min_context:
        raise PlanError(f"context must be at least {m.min_context} tokens, got {o.context}")
    if not 0 < o.context <= m.max_context:
        raise PlanError(f"context {o.context} outside 1..{m.max_context}")
    if o.context % m.context_multiple:
        raise PlanError(f"context must be a multiple of {m.context_multiple} tokens, got {o.context}")
    vram = o.usable_vram
    if vram is None:
        raise PlanError("no card was read and --card-memory is not set")
    vrams = o.card_vram if len(o.card_vram) == m.cards else (vram,) * m.cards
    vram = min(vrams)
    drafts = m.card_draft if (o.draft and m.card_draft) else ((m.draft_per_card if o.draft else 0),) * m.cards
    draft = max(drafts)
    pages_per_slot = -(-o.context // PAGE_CELLS)
    pages = -(-o.kv_tokens // PAGE_CELLS) if o.kv_tokens else o.slots * pages_per_slot + o.cached_prefix_pages
    pool = m.device_pool_of(o) if m.device_pool_of else None
    if pool is not None:
        pages = pool.pages
    classes = m.page_classes or m.cards
    pool_pages = -(-pages // classes) * classes
    if pool_pages <= 0 or pool_pages * PAGE_CELLS >= 2**32:
        raise PlanError("the aligned KV pool must fit a positive uint32 cell count")
    if o.live and m.host_kv_only_if_streamed:
        # Working buffers and live remap use the same physical pool as KV placement.
        pages = pool_pages

    def uniform_working() -> int:
        return m.working_per_card + (m.working_of(o, pages * PAGE_CELLS) if m.working_of else 0)

    if pool is not None:
        workings = pool.card_working or (pool.working_per_card,) * m.cards
    elif o.working_per_card is not None:
        workings = (o.working_per_card,) * m.cards
    elif m.card_working_of is not None:
        base_working = m.card_working or (m.working_per_card,) * m.cards
        workings = tuple(b + a for b, a in zip(base_working, m.card_working_of(o, pages * PAGE_CELLS), strict=True))
    else:
        workings = (uniform_working(),) * m.cards
    working = max(workings)
    weights = m.weights
    pools: tuple[int, ...] = ()
    if pool is not None:
        states = m.card_state or (m.state_per_card,) * m.cards
        per_sequence = max(states)
        pools = pool.card_pool or (pool.kv_per_card,) * m.cards
        reserves = tuple(o.slots * state + kv for state, kv in zip(states, pools, strict=True))
    elif m.card_reserve_of is not None:
        per_seqs = m.card_reserve_of(o)
        per_sequence = max(per_seqs)
        reserves = tuple(o.slots * r for r in per_seqs)
    else:
        per_sequence = reserve_per_sequence(m, o.context)
        reserves = (o.slots * per_sequence,) * m.cards
    resident_cells = min(o.context, m.resident_cells)
    host_pages = pages
    shared_kv = pool.kv_per_card if pool else 0
    if m.host_kv_only_if_streamed:
        cell = m.card_kv_cell or (m.kv_cell_per_card,) * m.cards
        # Separate the existing slot or pool estimate from non-KV reserves before choosing either layout.
        included = pool.pages * PAGE_CELLS if pool else o.slots * resident_cells
        fixed = tuple(r - included * k for r, k in zip(reserves, cell, strict=True))
        available = tuple(
            v - w - d - wk - r - m.prompt_staging_per_card
            for v, w, d, wk, r in zip(vrams, weights, drafts, workings, fixed, strict=True)
        )
        resident_cells, host_pages = _kv_placement(m, o, pool_pages, available, cell)
        held = resident_cells * o.slots if host_pages else pool_pages * PAGE_CELLS
        reserves = tuple(r + held * k for r, k in zip(fixed, cell, strict=True))
        if pool:
            shared_kv = max(kv + (held - included) * k for kv, k in zip(pools, cell, strict=True))
        else:
            per_sequence = -(-max(reserves) // o.slots)
    reserve = max(reserves)
    card_free = tuple(
        v - w - d - wk - r - m.prompt_staging_per_card
        for v, w, d, wk, r in zip(vrams, weights, drafts, workings, reserves, strict=True)
    )
    free = min(card_free)
    if free < 0:
        if o.live:
            i = card_free.index(free)
            raise PlanError(
                f"target rank {i} is {-free:,} B short before any expert: "
                f"needs {vrams[i] - free:,} B, limit {vrams[i]:,} B"
            )
        staging = f", prompt staging {m.prompt_staging_per_card / GIB:.2f}" if m.prompt_staging_per_card else ""
        raise PlanError(
            f"the cards are {-free:,} B short before any expert: each has {vram / GIB:.2f} GiB, and the weights take "
            f"{max(weights) / GIB:.2f}, the draft layer {draft / GIB:.2f}, working memory "
            f"{working / GIB:.2f}{staging} and {o.slots} x {o.context:,} positions {reserve / GIB:.2f}."
        )
    if 0 < o.kv_tokens < o.context:
        raise PlanError(f"a KV pool of {o.kv_tokens:,} tokens holds no sequence of {o.context:,}")
    streamed = host_pages * PAGE_CELLS * m.kv_cell_host + (o.slots * m.draft_kv_host if host_pages else 0)
    checkpoints = o.checkpoints * m.checkpoint_bytes
    staging = 0
    if host_pages and o.kv_hugetlb:
        stripe = PAGE_CELLS * classes
        staging = -(-o.context // stripe) * stripe * m.kv_stage_cell
    on_cards: tuple[tuple[int, ...], ...] = ()
    tiers: Tiers | None = None
    staging_per_card = 0
    vram_layers: list[int] = []
    # A prompt staging slot per uncached expert couples every layer in the group to the same cache width.
    uniform = m.uniform_cache or bool(m.staging_per_uncached)
    draft_kv_bytes = o.slots * m.draft_kv_host if host_pages else 0
    pinned = streamed + checkpoints + staging
    if o.kv_hugetlb:
        pinned -= streamed - draft_kv_bytes
    if o.checkpoint_hugetlb and o.checkpoints:
        pinned -= checkpoints - m.checkpoint_bytes
    if not uniform:
        on_cards, tiers = _layer_experts(m, o, card_free, pinned)
        cached = sum(tiers.vram)
        arena = tiers.bytes_of(tiers.arena)
    elif m.rank_slot_bytes:
        # One GPU slot represents an expert on every rank. Charge the larger of that rank's
        # staging layers, then choose the largest common count that fits all rank budgets.
        cached = 0
        blocks = _vm_blocks(m, o) if o.experts_per_layer is None else (1,) * m.cards
        for devs, (lo, hi) in _groups(m):
            n = largest if o.experts_per_layer is None else min(o.experts_per_layer, largest)
            sizes_by_rank = [m.slots_for(lo, hi, rank, len(devs)) for rank in range(len(devs))]
            # A smaller cache can enlarge staging without freeing a block. Check
            # the same count on every rank, even if a larger count fit there.
            while True:
                for d, sizes in zip(devs, sizes_by_rank, strict=True):
                    block = blocks[d]
                    cost = (
                        -(-sum(n * size for size in sizes) // block) * block
                        if m.packed_cache
                        else sum(-(-(n * size) // block) * block for size in sizes)
                    )
                    cost += (largest - n) * m.card_staging_per_uncached[d]
                    if cost > card_free[d]:
                        if not n:
                            raise PlanError(f"card {d}: insufficient memory for aligned experts and prompt staging")
                        n -= 1
                        break
                else:
                    break
            vram_layers.extend([n] * (hi - lo))
            cached += n * (hi - lo)
            staging_per_card = max(staging_per_card, max(m.card_staging_per_uncached[d] for d in devs) * (largest - n))
        arena = sum((largest - n) * size for n, size in zip(vram_layers, m.expert_sizes, strict=True))
    elif m.groups:
        in_layer = largest
        cached = 0
        for devs, (l0, l1) in zip(m.groups, m.group_layers, strict=True):
            nl = l1 - l0
            w_g = len(devs)
            g_free = min(card_free[d] for d in devs)
            share = -(-m.expert_bytes // w_g)
            stage = m.card_staging_per_uncached[devs[0]] if m.card_staging_per_uncached else m.staging_per_uncached
            if g_free >= in_layer * share * nl:
                per_l = in_layer
            elif g_free < in_layer * stage:
                raise PlanError(
                    f"the cards are {in_layer * stage - g_free:,} B short of the prompt path's staging: "
                    f"{in_layer * stage / GIB:.2f} GiB with no expert cached, and {g_free / GIB:.2f} GiB is free."
                )
            elif share * nl <= stage:
                per_l = 0
            else:
                per_l = min(in_layer, (g_free - in_layer * stage) // (share * nl - stage))
            if o.experts_per_layer is not None:
                per_l = min(per_l, o.experts_per_layer)
                if per_l * share * nl + (in_layer - per_l) * stage > g_free:
                    raise PlanError("--experts leaves too little memory for prompt staging")
            vram_layers.extend([per_l] * nl)
            cached += per_l * nl
            staging_per_card = max(staging_per_card, (in_layer - per_l) * stage)
        arena = (m.experts - cached) * m.expert_bytes
    else:
        share = -(-m.expert_bytes // m.cards)
        stage = m.staging_per_uncached
        in_layer = largest
        if free < in_layer * stage:
            raise PlanError(
                f"the cards are {in_layer * stage - free:,} B short of the prompt path's staging: "
                f"{in_layer * stage / GIB:.2f} GiB with no expert cached, and {free / GIB:.2f} GiB is free."
            )
        # n experts a layer take n x layers x share + (in_layer - n) x stage.
        cached = min(m.experts, (free - in_layer * stage) * m.layers // (share * m.layers - stage))
        if o.experts_per_layer is not None:
            cached = min(cached, o.experts_per_layer * m.layers)
        vram_layers = [cached // m.layers] * m.layers
        staging_per_card = (m.experts - cached) * stage // m.layers
        arena = (m.experts - cached) * m.expert_bytes
    ring_bytes = m.ssd_staging_ring
    if m.ssd_tier and uniform:
        # The two-tier path needs neither disk staging nor an arena cap. Only pay for the ring when it spills.
        ring_bytes = 0
        limit = _plan_limit(m, o)
        capacity = _arena_budget(replace(m, ssd_staging_ring=0), o, pinned)
        if (limit is not None or o.arena_memlock is not None) and arena > capacity:
            vram_counts = tuple(vram_layers)
            tiers = _residency(m, o, vram_counts, pinned)
            arena = tiers.bytes_of(tiers.arena)
            cached = sum(vram_counts)
            ring_bytes = m.ssd_staging_ring
    spans: tuple[tuple[int, int], ...] = ()
    if o.devices and len(m.groups) > 1:
        owners = {d: span for group, span in _groups(m) for d in group}
        spans = tuple(owners[d] for d in range(m.cards))
    # Only a live target needs the handoff count. Ordinary plans, including
    # those with selectors, must still unpack in the previous verifier.
    books = m.draft_codebooks if o.live and o.draft else 0
    make = (
        partial(SplitPlan, widths=m.ranks, spans=spans, draft_codebook_bytes=books)
        if m.ranks or spans or books
        else MemoryPlan
    )
    result = make(
        options=o,
        cards=m.cards,
        usable_vram=vram,
        layers=m.layers,
        banks=m.banks,
        weights_per_card=max(weights),
        draft_per_card=draft,
        draft_host_bytes=m.draft_host if o.draft else 0,
        working_per_card=working,
        reserve_per_sequence=per_sequence,
        reserve_per_card=reserve,
        shared_kv_per_card=shared_kv,
        kv_staging_bytes=staging,
        free_per_card=free,
        experts_cached=cached,
        experts_total=m.experts,
        arena_bytes=arena,
        streamed_kv_bytes=streamed,
        checkpoint_bytes=checkpoints,
        pages=pages,
        kv_resident_cells=resident_cells,
        ngram_bytes=m.ngram_bytes,
        draft_kv_bytes=draft_kv_bytes,
        card_weights=weights,
        card_free=card_free,
        card_layer_experts=on_cards,
        tiers=tiers if m.ssd_tier else None,
        engram_cache_bytes=m.engram_cache,
        ssd_staging_bytes=ring_bytes,
        ssd_ring_if_spilled=m.ssd_staging_ring if m.ssd_tier else None,
        prompt_host_ring_bytes=m.prompt_host_ring,
        prompt_staging_per_card=m.prompt_staging_per_card + staging_per_card,
        expert_bytes=m.expert_bytes,
        ngram_row_bytes=m.ngram_row_bytes,
        ssd_headroom=m.ssd_headroom,
        arena_piece_payload=m.arena_piece_payload,
        page_classes=classes,
        grouped=len(m.groups) > 1 or bool(m.ranks),
    )
    if o.kv_hugetlb or o.checkpoint_hugetlb:
        # A caller can reuse the probe's budgets after changing the context, slots or checkpoint count.
        if o.huge_page <= 0:
            raise PlanError("huge_page must be positive")
        left = result.hugetlb_left
        for name, budget, payload in (
            ("ngram_hugetlb", o.ngram_hugetlb, 0),
            ("kv_hugetlb", o.kv_hugetlb, streamed - result.draft_kv_bytes),
            ("checkpoint_hugetlb", o.checkpoint_hugetlb, checkpoints),
        ):
            if budget and (budget % o.huge_page or not payload <= budget <= left):
                raise PlanError(f"{name} must cover {payload} bytes in whole huge pages, with {left} bytes available")
            left -= budget
    return result

"""NemoChonk text memory estimates for the shared planner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from engine.api.abi import MAX_STEP_SLOTS
from engine.api.interface import CORE_RESERVE, PAGE_CELLS
from engine.memory_plan import (
    ARENA_PIECE,
    GIB,
    SSD_HOST_FLOOR,
    DevicePool,
    MemoryPlan,
    ModelMemory,
    PlanError,
    PlanOptions,
    plan,
)
from engine.models.nemochonk.draft import DflashMemory
from engine.models.nemochonk.split import bytes_per_card
from engine.models.nemochonk.tensors import TensorTable, bank_layout
from engine.models.shared.groups import page_classes_of, plan_groups, rank_widths

MAX_CONTEXT = 1_048_576
"""Longest context supported by the text engine, in tokens."""
_MAX_PROMPT_CHUNK = 131_072  # Moe::max_capacity
_ALIGN = 4096  # DirectReader::kAlign
_WORKING = 1_600_663_296  # Estimate: use the existing engine's working set as a proxy.
# Split decode, up to eight writers: seven extra FP32 logit and attention partial rows per card.
_PARTIALS = 8 * 32 * (256 + 2)
# One 256 KiB host packet per MoE covers eight inputs, rank outputs, routes and doorbells.
_PACKET = 256 * 1024


def memory_plan(
    memory: ModelMemory, options: PlanOptions, *, prompt_chunk: int | Callable[[int], int] = 2368
) -> MemoryPlan:
    """Plan Nano's device KV pool and per-slot GDP for options under memory's limits.

    prompt_chunk is the maximum rows per pass (0 for single-token steps, up to 131,072), fixed or computed from each
    candidate's context in tokens. Raise PlanError for invalid sizes or a short budget.
    """
    if not 0 <= options.checkpoints < 2**32:
        raise PlanError("Nano checkpoints must fit an unsigned 32-bit count")
    draft = bool(memory.draft_per_card)
    if draft and not options.draft:
        raise PlanError("use a text-only Nano table without drafting")
    options = replace(options, draft=draft, context=options.context or memory.trained_context)

    def with_pool(sizes: ModelMemory) -> ModelMemory:
        def pool_of(candidate: PlanOptions) -> DevicePool:
            # The working cache key includes the context, slot count, KV size and drafter.
            if candidate != replace(options, checkpoints=candidate.checkpoints):
                candidate = replace(candidate, working_per_card=None)
            chunk = prompt_chunk(candidate.context) if callable(prompt_chunk) else prompt_chunk
            return _device_pool(sizes, candidate, chunk if candidate.prompt_chunk is None else candidate.prompt_chunk)

        return replace(sizes, device_pool_of=pool_of)

    if memory.without_draft is not None:
        memory = replace(memory, without_draft=with_pool(memory.without_draft))
    return plan(with_pool(memory), options)


def _device_pool(memory: ModelMemory, options: PlanOptions, prompt_chunk: int) -> DevicePool:
    if not 0 <= prompt_chunk <= _MAX_PROMPT_CHUNK:
        raise PlanError("invalid Nano prompt capacity")
    classes = memory.page_classes or memory.cards
    group = PAGE_CELLS * classes
    if options.kv_tokens < 0 or options.cached_prefix_pages < 0:
        raise PlanError("negative Nano KV pool size")
    # Every slot starts on class zero. PagePool requires equal capacity in each class.
    if options.kv_tokens:
        if options.kv_tokens < options.context:
            raise PlanError("Nano KV pool is smaller than one context")
        pages = -(-options.kv_tokens // group) * classes
    else:
        per_slot = -(-options.context // group)
        prefix = -(-options.cached_prefix_pages // classes)
        pages = (options.slots * per_slot + prefix) * classes
    cells = memory.card_kv_cell or (memory.kv_cell_per_card + memory.indexer_cell_per_card,) * memory.cards
    states = memory.card_state or (memory.state_per_card,) * memory.cards
    base = memory.card_working or (memory.working_per_card,) * memory.cards
    pools = [pages * PAGE_CELLS * cell for cell in cells]
    work = list(base) if options.working_per_card is None else [options.working_per_card] * memory.cards
    if options.draft:
        # Every stage saves the verifier's GDP rows. Only the final group holds the drafter.
        rows = MAX_STEP_SLOTS
        last = memory.groups[-1] if memory.groups else tuple(range(memory.cards))
        if memory.draft_working_of is not None:
            for d in last:
                pools[d] += options.slots * memory.draft_kv_per_card
            scratch = memory.draft_working_of(prompt_chunk)
        else:
            hidden = (options.slots + 2 * rows + max(1, -(-prompt_chunk // rows)) * rows) * 3072 * 2
            scratch = hidden + rows * (2 * 3072 + options.context) * 4
        for d, state in enumerate(states):
            work[d] = max(work[d], base[d] + rows * state + (scratch if d in last else 0))
    return DevicePool(pages, max(pools), max(work), tuple(pools), tuple(work))


def _expert_sizes(table: TensorTable, layers: set[int]) -> tuple[int, int]:
    """Whole expert bytes and the largest sum of its four independently aligned reads."""
    # read_table checks the four physical shapes and both scale pairs for every expert.
    sizes: dict[str, tuple[int, int]] = {}
    for t in table.tensors:
        if t.role.startswith("text.mxfp4."):
            expert = t.name.rsplit(".", 2)[0]
            payload, padded = sizes.get(expert, (0, 0))
            span = -(-(t.offset % _ALIGN + t.nbytes) // _ALIGN) * _ALIGN
            sizes[expert] = payload + t.nbytes, padded + span
    payloads = {size for size, _ in sizes.values()}
    if len(payloads) != 1 or len(sizes) != len(layers) * table.params["moe"]["num_experts"]:
        raise ValueError("inconsistent routed expert bank")
    return payloads.pop(), max(padded for _, padded in sizes.values())


def compact_sizes(table: TensorTable) -> tuple[TensorTable, tuple[int, int]]:
    """Keep dense dimensions and two byte counts in place of the target expert descriptors."""
    sizes = _expert_sizes(table, set(bank_layout(table).legacy_layers()))
    return replace(table, tensors=tuple(t for t in table.tensors if not t.role.startswith("text.mxfp4."))), sizes


def model_memory(
    table: TensorTable,
    cards: int,
    *,
    dflash: DflashMemory | None = None,
    card_vram: tuple[int, ...] = (),
    expert_sizes: tuple[int, int] | None = None,
    devices: tuple[tuple[int, ...], ...] = (),
    equal: bool = False,
    ff_cuts: tuple[int, ...] = (),
) -> ModelMemory:
    """Return per-rank bytes for a checked Nano table on 1..8 cards.

    card_vram gives visible bytes in device order or is empty for equal cards. Groups split weights,
    GDP and index keys and replicate MQA keys and values. The last group owns the head and either
    embedded MTP or the supplied DFlash drafter. Raise ValueError on bad groups or inconsistent tensors.
    """
    p = table.params
    pattern = p["hybrid_layer_pattern"]
    mtp = any(t.loaded and t.name.startswith("mtp_") for t in table.tensors)
    banks = bank_layout(table, mtp=mtp)
    layers = set(banks.legacy_layers())
    expert_bytes, aligned = expert_sizes or _expert_sizes(table, layers)
    routes = p["moe"]["num_experts_per_tok"]
    context = min(MAX_CONTEXT, p["max_position_embeddings"]) // PAGE_CELLS * PAGE_CELLS
    if not context:
        raise ValueError("max_position_embeddings cannot hold a full KV page")

    g = p["gdp"]
    q = g["n_qk_heads"] * g["qk_head_dim"]
    v = g["n_v_heads"] * g["v_head_dim"]
    channels = q + g["num_householder"] * (q + v)
    recurrent = 4 * v * g["qk_head_dim"] + 2 * channels * (g["conv_kernel_size"] - 1)
    state = pattern.count("M") * recurrent
    if mtp and dflash is not None:
        raise ValueError("cannot load both Nano MTP and DFlash 2")
    step = (MAX_STEP_SLOTS - 1) * 4 * (p["vocab_size"] // 2 + _PARTIALS)
    dense = [t for t in table.tensors if t.loaded and not t.role.startswith("text.mxfp4.")]
    dim = p.get("dim", 3072)

    def sizes(draft: bool) -> ModelMemory:
        head = p["vocab_size"] * dim * 2 + (2 * GIB if draft else 0)
        groups = plan_groups(cards, card_vram, len(layers), head, devices=devices)
        weights, drafter, working = [0] * cards, [0] * cards, [0] * cards
        states, kv, keys = [0] * cards, [0] * cards, [0] * cards
        slots: list[int] = []
        for group in groups:
            w = group.w
            first, last = group == groups[0], group == groups[-1]
            lo, hi = banks.blocks(group.l0, group.l1)
            local = pattern[lo:hi]
            fixed = extra = 0
            for t in dense:
                if t.name.startswith("mtp_"):
                    if last and draft:
                        extra += -(-bytes_per_card(t, w, pattern) // 256) * 256
                    continue
                if t.layer >= 0:
                    if not lo <= t.layer < hi:
                        continue
                elif t.name == "tok_embeddings.weight":
                    if not (first or (last and draft)):
                        continue
                elif not last:
                    continue
                size = bytes_per_card(t, w, pattern)
                fixed += -(-size // 256) * 256 if draft else size
            if last and draft:
                # NextN packs an extra MXFP4 output head, 17 bytes per 32 values.
                extra += dflash.weights if dflash else -(-((p["vocab_size"] // w) * (dim // 32) * 17) // 256) * 256
            attention = local.count("*") + int(last and draft and mtp)
            slots.extend([expert_bytes // w] * (group.l1 - group.l0))
            for d in group.devs:
                weights[d], drafter[d] = fixed, extra
                working[d] = CORE_RESERVE + _WORKING + (step if w == 2 else 0)
                states[d] = local.count("M") * recurrent // w
                kv[d] = attention * 2 * p["head_dim"] * 2
                keys[d] = attention * p["dsa"]["head_dim"] * 2 // w
        cells = tuple(k + i for k, i in zip(kv, keys, strict=True))
        packets = sum(g.l1 - g.l0 for g in groups if g.w == 2)
        ranks = rank_widths(
            groups,
            () if equal else card_vram,
            [weights[g.devs[0]] + drafter[g.devs[0]] + working[g.devs[0]] for g in groups],
            banks.target[0].hidden,
            [128] * len(groups),
            min_hidden=768,
            ff_cuts=ff_cuts,
        )
        if ranks:
            # NextN uses the same local MXFP4 width as the target. Activations in the
            # shared expert scratch have at most 512 prompt rows, one entry per route.
            for group in groups:
                hidden = banks.target[group.l0].hidden
                for d in group.devs:
                    if not ranks[d].ff:
                        continue
                    delta = ranks[d].ff - hidden // 2
                    working[d] += max(0, delta) * 512 * routes * 6
                    if draft and mtp and group == groups[-1]:
                        drafter[d] += delta * (expert_bytes // hidden) * banks.draft[0].experts
        rank_slots = (
            tuple(
                tuple(expert_bytes * (ranks[d].ff or bank.hidden // g.w) // bank.hidden for d in g.devs)
                for g in groups
                for bank in banks.target[g.l0 : g.l1]
            )
            if ranks
            else ()
        )
        return ModelMemory(
            cards=cards,
            max_slots=MAX_STEP_SLOTS,
            trained_context=context,
            min_context=PAGE_CELLS,
            context_multiple=PAGE_CELLS,
            weights_per_card=max(weights),
            draft_per_card=max(drafter),
            working_per_card=max(working),
            banks=banks if draft else replace(banks, draft=()),
            expert_bytes=expert_bytes,
            kv_cell_per_card=max(kv),
            indexer_cell_per_card=max(keys),
            state_per_card=max(states),
            draft_kv_per_card=dflash.ring if draft and dflash else 0,
            draft_host=dflash.host if draft and dflash else 0,
            draft_codebooks=dflash.codebooks if draft and dflash else 0,
            draft_working_of=dflash.working if draft and dflash else None,
            resident_cells=32768,
            kv_cell_host=sum(cells),
            kv_stage_cell=page_classes_of(groups) * (2 * p["head_dim"] + p["dsa"]["head_dim"]) * 2,
            host_kv_only_if_streamed=True,
            draft_kv_host=0,
            checkpoint_bytes=state + 4 + (dim * 2 if draft and mtp else 0),
            max_context=context,
            ngram_bytes=0,
            ssd_tier=True,
            ssd_headroom=SSD_HOST_FLOOR,
            arena_piece_payload=ARENA_PIECE // expert_bytes * expert_bytes,
            ssd_staging_ring=len(groups) * (routes + 1) * aligned + packets * _PACKET,
            prompt_host_ring=len(groups) * routes * aligned,
            prompt_staging_per_card=routes * (max(map(max, rank_slots)) if ranks else max(slots)),
            page_classes=page_classes_of(groups),
            groups=tuple(g.devs for g in groups),
            group_layers=tuple((g.l0, g.l1) for g in groups),
            cache_slot_bytes=() if ranks else tuple(slots),
            ranks=ranks,
            rank_slot_bytes=rank_slots,
            packed_cache=True,
            card_weights=tuple(weights) if len(groups) > 1 else (),
            card_draft=tuple(drafter) if len(groups) > 1 or ranks else (),
            card_working=tuple(working) if len(groups) > 1 or ranks else (),
            card_state=tuple(states),
            card_kv_cell=cells,
        )

    text = sizes(False)
    return replace(sizes(True), without_draft=text) if mtp or dflash else text

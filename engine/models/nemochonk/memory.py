"""NemoChonk text memory estimates for the shared planner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from engine.api.abi import MAX_STEP_SLOTS
from engine.api.interface import CORE_RESERVE, PAGE_CELLS
from engine.memory_plan import ARENA_PIECE, GIB, DevicePool, MemoryPlan, ModelMemory, PlanError, PlanOptions, plan
from engine.models.nemochonk.draft import DflashMemory
from engine.models.nemochonk.split import bytes_per_card
from engine.models.nemochonk.tensors import TensorTable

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

    prompt_chunk is the maximum rows per pass (1 to 131,072), fixed or computed from each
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
            return _device_pool(sizes, candidate, chunk)

        return replace(sizes, device_pool_of=pool_of)

    if memory.without_draft is not None:
        memory = replace(memory, without_draft=with_pool(memory.without_draft))
    return plan(with_pool(memory), options)


def _device_pool(memory: ModelMemory, options: PlanOptions, prompt_chunk: int) -> DevicePool:
    if not 0 < prompt_chunk <= _MAX_PROMPT_CHUNK:
        raise PlanError("invalid Nano prompt capacity")
    group = PAGE_CELLS * memory.cards
    if options.kv_tokens < 0 or options.cached_prefix_pages < 0:
        raise PlanError("negative Nano KV pool size")
    # Every slot starts on class zero. PagePool requires equal capacity in each class.
    if options.kv_tokens:
        if options.kv_tokens < options.context:
            raise PlanError("Nano KV pool is smaller than one context")
        pages = -(-options.kv_tokens // group) * memory.cards
    else:
        per_slot = -(-options.context // group)
        prefix = -(-options.cached_prefix_pages // memory.cards)
        pages = (options.slots * per_slot + prefix) * memory.cards
    pool = pages * PAGE_CELLS * (memory.kv_cell_per_card + memory.indexer_cell_per_card)
    working = memory.working_per_card if options.working_per_card is None else options.working_per_card
    if options.draft:
        # Either verifier needs a GDP commit choice for every row, even for a single writer.
        rows = MAX_STEP_SLOTS
        if memory.draft_working_of is not None:
            # A DFlash ring belongs to the slot, independently of how many target pages it holds.
            pool += options.slots * memory.draft_kv_per_card
            scratch = memory.draft_working_of(prompt_chunk)
        else:
            # MTP shares the target page table. Its cells count in the pool above.
            hidden = (options.slots + 2 * rows + -(-prompt_chunk // rows) * rows) * 3072 * 2
            scratch = hidden + rows * (2 * 3072 + options.context) * 4
        # A cached working set already includes the draft buffers (the cache key includes the drafter).
        working = max(working, memory.working_per_card + rows * memory.state_per_card + scratch)
    return DevicePool(pages, pool, working)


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


def _head_bytes(width: int, fp8: bool) -> int:
    # MXFP8 stores one scale byte per block of 32 codes.
    return width // 32 * 33 if fp8 else width * 2


def model_memory(table: TensorTable, cards: int, *, dflash: DflashMemory | None = None) -> ModelMemory:
    """Estimate bytes for a checked text table on one or two cards. Raises ValueError for invalid
    card counts or inconsistent expert layouts. The planner counts only layers with routed experts.

    Each card holds the shared pool of KV and index keys. There is no host copy. Each slot has its
    own GDP state. A checkpoint saves this state and the position. Pass dflash for an external drafter,
    or supply a table with embedded MTP for two cards, never both. Budget one layer's top-k
    misses per staging batch. Decode and prompt have separate aligned host buffers; prompt also holds
    each card's packed share. The host arena and cache count payload bytes without read padding.
    """
    if cards not in (1, 2):
        raise ValueError(f"expected one or two cards, got {cards}")
    p = table.params
    pattern = p["hybrid_layer_pattern"]
    # In file names the FFN uses the preceding attention layer's index.
    layers = {i - 1 for i, kind in enumerate(pattern) if kind == "E"}
    expert_bytes, aligned = _expert_sizes(table, layers)
    routes = p["moe"]["num_experts_per_tok"]
    context = min(MAX_CONTEXT, p["max_position_embeddings"]) // PAGE_CELLS * PAGE_CELLS
    if not context:
        raise ValueError("max_position_embeddings cannot hold a full KV page")

    dsa = p["dsa"]
    kv = pattern.count("*") * 2 * _head_bytes(p["head_dim"], dsa.get("fp8_kv_cache", False))
    indexer = pattern.count("*") * _head_bytes(dsa["head_dim"], dsa.get("fp8_indexer", False))
    g = p["gdp"]
    # FP32 recurrent matrices and BF16 convolution history for Q and each Householder K/V pair.
    q = g["n_qk_heads"] * g["qk_head_dim"]
    v = g["n_v_heads"] * g["v_head_dim"]
    channels = q + g["num_householder"] * (q + v)
    state = pattern.count("M") * (4 * v * g["qk_head_dim"] + 2 * channels * (g["conv_kernel_size"] - 1))
    draft = any(t.loaded and t.name.startswith("mtp_") for t in table.tensors)
    if draft and dflash is not None:
        raise ValueError("cannot load both Nano MTP and DFlash 2")
    if draft and cards != 2:
        raise ValueError("Nano MTP needs two cards")
    # Preserve text-only capacity, including its conservative full GDP and index reserves.
    weights = padded_weights = draft_bytes = 0
    for t in table.tensors:
        size = bytes_per_card(t, cards, pattern)
        padded = -(-size // 256) * 256  # Residency::padded
        if t.name.startswith("mtp_"):
            draft_bytes += padded
        else:
            weights += size
            padded_weights += padded
    step = (MAX_STEP_SLOTS - 1) * 4 * (p["vocab_size"] // 2 + _PARTIALS)
    text = ModelMemory(
        cards=cards,
        max_slots=MAX_STEP_SLOTS,
        trained_context=context,
        min_context=PAGE_CELLS,
        context_multiple=PAGE_CELLS,
        weights_per_card=weights,
        draft_per_card=0,
        working_per_card=CORE_RESERVE + _WORKING + (step if cards == 2 else 0),
        layers=len(layers),
        experts=len(layers) * p["moe"]["num_experts"],
        expert_bytes=expert_bytes,
        kv_cell_per_card=kv,
        indexer_cell_per_card=indexer,
        state_per_card=state,
        draft_kv_per_card=0,
        resident_cells=context,
        kv_cell_host=0,
        draft_kv_host=0,
        checkpoint_bytes=state + 4,  # GDP and uint32 position.
        max_context=context,
        ngram_bytes=0,
        ssd_tier=True,
        ssd_headroom=5 * GIB,
        arena_piece_payload=ARENA_PIECE // expert_bytes * expert_bytes,
        ssd_staging_ring=routes * aligned + (len(layers) * _PACKET if cards == 2 else 0),
        prompt_host_ring=routes * aligned,
        prompt_staging_per_card=routes * (expert_bytes // cards),
        routes_per_row=routes,
    )
    if dflash is not None:
        return replace(
            text,
            weights_per_card=padded_weights,
            draft_per_card=dflash.weights,
            draft_host=dflash.host,
            draft_kv_per_card=dflash.ring,
            draft_working_of=dflash.working,
            indexer_cell_per_card=indexer // cards,
            state_per_card=state // cards,
            without_draft=text,
        )
    if not draft:
        return text
    # Draft-only packed MXFP4 copy of output.weight (16B codes + 1B scale per 32-value block).
    draft_bytes += -(-((p["vocab_size"] // cards) * (p["dim"] // 32) * 17) // 256) * 256
    # The draft layer may use a different representation. GGUF has no DSA flags.
    mtp = p.get("mtp", {}).get("dsa", {})
    draft_kv = 2 * _head_bytes(p["head_dim"], mtp.get("fp8_kv_cache", False))
    draft_index = _head_bytes(dsa["head_dim"], mtp.get("fp8_indexer", False))
    return replace(
        text,
        weights_per_card=padded_weights,
        draft_per_card=draft_bytes,
        kv_cell_per_card=kv + draft_kv,
        indexer_cell_per_card=(indexer + draft_index) // cards,
        state_per_card=state // cards,
        checkpoint_bytes=text.checkpoint_bytes + 3072 * 2,  # Deferred BF16 row.
        without_draft=text,
    )

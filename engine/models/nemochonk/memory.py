"""NemoChonk text memory estimates for the shared planner."""

from __future__ import annotations

from engine.api.interface import CORE_RESERVE
from engine.memory_plan import GIB, ModelMemory
from engine.models.nemochonk.split import bytes_per_card
from engine.models.nemochonk.tensors import TensorTable

_ALIGN = 4096  # DirectReader::kAlign
_WORKING = 1_600_663_296  # Estimate: use the existing engine's working set as a proxy.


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


def model_memory(table: TensorTable, cards: int) -> ModelMemory:
    """Estimate bytes for a checked text table on one or two cards. Raises ValueError for invalid
    card counts or inconsistent expert layouts. The planner counts only layers with routed experts.

    Each card reserves the full context for the single KV head and the indexer. The host backs KV only.
    Estimate: keep all GDP state per card and one whole copy per checkpoint. Budget one layer's top-k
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
    context = p["max_position_embeddings"]

    # Estimate: one byte per value plus four scale bytes per 128 values.
    kv = pattern.count("*") * 2 * (p["head_dim"] // 128) * 132
    indexer = pattern.count("*") * (p["dsa"]["head_dim"] // 128) * 132
    g = p["gdp"]
    # FP32 recurrent matrices and BF16 convolution history for Q and each Householder K/V pair.
    q = g["n_qk_heads"] * g["qk_head_dim"]
    v = g["n_v_heads"] * g["v_head_dim"]
    channels = q + g["num_householder"] * (q + v)
    state = pattern.count("M") * (4 * v * g["qk_head_dim"] + 2 * channels * (g["conv_kernel_size"] - 1))
    return ModelMemory(
        cards=cards,
        weights_per_card=sum(bytes_per_card(t, cards) for t in table.tensors),
        draft_per_card=0,
        working_per_card=CORE_RESERVE + _WORKING,
        layers=len(layers),
        experts=len(layers) * p["moe"]["num_experts"],
        expert_bytes=expert_bytes,
        kv_cell_per_card=kv,
        indexer_cell_per_card=indexer,
        state_per_card=state,
        draft_kv_per_card=0,
        resident_cells=context,
        kv_cell_host=kv,
        draft_kv_host=0,
        checkpoint_bytes=state,
        max_context=context,
        ngram_bytes=0,
        ssd_tier=True,
        ssd_headroom=5 * GIB,
        ssd_staging_ring=routes * aligned,
        prompt_host_ring=routes * aligned,
        prompt_staging_per_card=routes * (expert_bytes // cards),
        routes_per_row=routes,
    )

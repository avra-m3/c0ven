"""Qwen4-35B-A3B setup for the engine and the memory planner."""

import json
from dataclasses import replace
from pathlib import Path

from engine.api.abi import MAX_STEP_SLOTS
from engine.api.interface import PROMPT_RUNS, OpenConfig
from engine.memory_plan import GIB, MemoryPlan, PlanError, PlanOptions, plan
from engine.models.qwen4.tensors import split_of, table_of
from engine.models.qwen4exp.draft import DFLASH_FILES
from engine.models.qwen4exp.turns import ChatTokens
from engine.models.qwen4exp.turns import checkpoint_rule as rule_of
from engine.models.qwen_family import (
    CPU_WORKERS,
    draft_dir,
    model_memory,
    open_from_plan,
    read_draft_shapes,
    vision_file,
)
from engine.scheduler import CheckpointRule

__all__ = ["checkpoint_rule", "draft_dir", "open_config", "prompt_block", "vision_file"]


# Fixed working bytes past the reserve and native weights.
# See docs/measurements/MEASUREMENTS.md#2026-12-06-qwen-weight-fit.
# Reserve a partial block per extra run for transposed keys and the two decay vectors, split by head.
_PACKED = (PROMPT_RUNS - 1) * 64 * (16 * 128 + 2 * 32) * 4
_WORKING = {1: 1_211_416_576 + _PACKED, 2: 991_420_416 + _PACKED // 2}


def prompt_block() -> int:
    """Keep intermediate spans on the WY recurrence grid."""
    return 64


def checkpoint_rule(model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
    """Read the model's message-boundary tokens from its table, or the committed table if model is None."""
    return rule_of(ChatTokens.of(table_of(model, table_cache)))


def open_config(
    model: Path | None,
    options: PlanOptions,
    deterministic: bool = False,
    draft: Path | None = None,
    table_cache: Path | None = None,
    *,
    cpu_workers: int = CPU_WORKERS,
) -> tuple[OpenConfig, MemoryPlan]:
    """Plan for the Qwen4 GGUF, or the committed 35B table if model is None. A draft directory supplies its shapes;
    without one the plan has no drafter. `table_cache` caches GGUF headers. Raise ValueError for an unsupported MTP
    router or PlanError if the plan does not fit or the DFlash width does not match."""
    table = table_of(model, table_cache)
    options = replace(options, cards=min(2, options.cards), draft=draft is not None)
    width = table.field(f"{table.architecture}.embedding_length")
    weights_file, config_file = DFLASH_FILES
    if draft is not None and draft.is_dir() and (draft / weights_file).is_file():
        hidden: object = json.loads((draft / config_file).read_text()).get("hidden_size")
        if hidden != width:
            raise PlanError(f"DFlash hidden_size {hidden!r} does not match Qwen4 embedding width {width}")
    shapes, mtp_expert_bytes = read_draft_shapes(draft, model, table_cache) if draft is not None else ({}, None)
    if any(name.startswith("mtp.") for name in shapes):
        # Qwen4 builds one MTP router; the head reads embedding rows from this target.
        router = shapes.get("mtp.layers.0.mlp.gate.weight")
        if router != (256, width):
            raise ValueError(f"Qwen4 MTP needs a 256 by {width} router; the manifest gives {router}")
    # The native prompt needs a full 64-token tile; the indexer addresses context in four-token blocks.
    memory = replace(
        model_memory(
            table,
            options.cards,
            shapes,
            split_of,
            _WORKING,
            widths=(options.cards,),
            replicate_ple_history=True,
            dflash_value_bytes=2,
            mtp_expert_bytes=mtp_expert_bytes,
        ),
        min_context=64,
        context_multiple=4,
        max_slots=MAX_STEP_SLOTS,
        draft_kv_host=0,  # MTP and DFlash keep their draft KV on the cards.
    )
    mp = plan(memory, options)
    config, mp = open_from_plan(
        table,
        options,
        mp,
        split_of,
        served=model is not None,
        draft=draft,
        deterministic=deterministic,
        cpu_workers=cpu_workers,
    )
    spare = mp.hugetlb_left - options.ngram_hugetlb - options.kv_hugetlb - options.checkpoint_hugetlb
    return replace(config, hugetlb_vision=spare >= GIB), mp

"""Qwen4-35B-A3B setup for the engine and the memory planner."""

from dataclasses import replace
from pathlib import Path

from engine.api.abi import MAX_STEP_SLOTS
from engine.api.interface import OpenConfig
from engine.memory_plan import MemoryPlan, ModelMemory, PlanError, PlanOptions
from engine.models.qwen4.tensors import split_of, table_of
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
from engine.models.qwen_vision import planner_with_vision
from engine.models.shared.dflash import DraftKind, dflash_hidden_size, require_dflash_or_mtp
from engine.scheduler import CheckpointRule

__all__ = ["checkpoint_rule", "draft_dir", "open_config", "vision_file"]

# Fixed working bytes past the reserve and native weights.
# See docs/measurements/MEASUREMENTS.md#2026-12-06-qwen-weight-fit.
_WORKING = {1: 1_211_416_576, 2: 991_420_416}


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
    """Plan for the Qwen4 GGUF, or the committed 35B table if model is None. A draft file or directory supplies shapes;
    without one the plan has no drafter. `table_cache` caches GGUF headers. Raise ValueError for an unsupported MTP
    router or PlanError if the plan does not fit or the DFlash width does not match."""
    table = table_of(model, table_cache)
    options = replace(options, draft=draft is not None)
    width = table.field(f"{table.architecture}.embedding_length")
    if draft is not None and draft.is_dir() and require_dflash_or_mtp(draft) is DraftKind.DFLASH:
        hidden = dflash_hidden_size(draft)
        if hidden != width:
            raise PlanError(f"DFlash hidden_size {hidden!r} does not match Qwen4 embedding width {width}")
    shapes, mtp_expert_bytes = read_draft_shapes(draft, model, table_cache) if draft is not None else ({}, None)
    # The native prompt needs a full 64-token tile; the indexer addresses context in four-token blocks.

    def size(o: PlanOptions, spread_keys: bool) -> ModelMemory:
        return replace(
            model_memory(
                table,
                o.cards,
                shapes,
                split_of,
                _WORKING,
                card_vram=o.group_vram,
                devices=o.devices,
                equal=o.equal,
                spread_keys=spread_keys,
                working_experts=256,
                kv_tail_claims=1,
                dflash_attention_input=True,
                mtp_expert_bytes=mtp_expert_bytes,
            ),
            min_context=64,
            context_multiple=4,
            max_slots=MAX_STEP_SLOTS,
        )

    replan = planner_with_vision(options, table, size)
    return open_from_plan(
        table,
        options,
        replan(options),
        split_of,
        replan=replan,
        served=model is not None,
        draft=draft,
        deterministic=deterministic,
        cpu_workers=cpu_workers,
    )

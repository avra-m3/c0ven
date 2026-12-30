"""What the engine process needs from qwen4exp (engine.models.ModelSetup): its open config, where its drafter and
image encoder are, and its checkpoint rule.

The engine process finds this module by the GGUF's `general.architecture`, so code outside models/ never names the
model (ADR-0024, item 3).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from engine.api.interface import OpenConfig
from engine.memory_plan import MemoryPlan, ModelMemory, PlanOptions
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import TensorTable, from_tsv
from engine.models.qwen4exp.turns import ChatTokens
from engine.models.qwen4exp.turns import checkpoint_rule as rule_of
from engine.models.qwen_family import (
    CPU_WORKERS,
    decoder_table,
    draft_dir,
    file_table,
    open_from_plan,
    read_draft_shapes,
    vision_file,
)
from engine.models.qwen_vision import planner_with_vision

if TYPE_CHECKING:
    from engine.scheduler import CheckpointRule

__all__ = ["checkpoint_rule", "draft_dir", "memory_plan", "open_config", "vision_file"]


def memory_plan(
    table: TensorTable,
    options: PlanOptions,
    draft: Path | None = None,
    *,
    served: bool = False,
    model: Path | None = None,
    table_cache: Path | None = None,
) -> MemoryPlan:
    """draft: a drafter directory, GGUF or checkpoint index whose tensors size the drafter. Without one, a served
    start (`served`, a model file) plans no drafter; the mock and the reference plan the committed MTP layer."""
    return _planner(table, options, draft, served=served, model=model, table_cache=table_cache)(options)


def _planner(
    table: TensorTable,
    options: PlanOptions,
    draft: Path | None,
    *,
    served: bool,
    model: Path | None,
    table_cache: Path | None,
) -> Callable[[PlanOptions], MemoryPlan]:
    shapes: dict[str, tuple[int, ...]] | None
    mtp_expert_bytes: tuple[int, int] | None
    if draft is not None:
        shapes, mtp_expert_bytes = read_draft_shapes(draft, model, table_cache)
    else:
        shapes, mtp_expert_bytes = ({} if served else None), None

    def size(o: PlanOptions, spread_keys: bool) -> ModelMemory:
        return model_memory(
            table,
            o.cards,
            shapes,
            card_vram=o.group_vram,
            devices=o.devices,
            equal=o.equal,
            spread_keys=spread_keys,
            mtp_expert_bytes=mtp_expert_bytes,
        )

    return planner_with_vision(options, table, size)


@lru_cache(maxsize=4)
def table_of(model: Path | None, table_cache: Path | None) -> TensorTable:
    """The model's tensor table, read once for `open_config` and `checkpoint_rule`; without a model file, the
    committed IQ3_S one."""
    return decoder_table(file_table(model, table_cache)) if model is not None else from_tsv()


def checkpoint_rule(model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
    """Where to checkpoint a prompt, by the model file's chat tokens (turns.py)."""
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
    """The config for `open`. Without a model file the tensor table is the committed IQ3_S one and no tensors are
    passed: enough for the mock and the reference. draft: a drafter file or directory, or None for no
    drafting. table_cache: a directory keeping the model's tensor table between starts, or None. cpu_workers: the CPU's
    expert workers, which `ENGINE_CPU_WORKERS` overrides."""
    table = table_of(model, table_cache)
    if model is not None:
        options = replace(options, draft=draft is not None)
    replan = _planner(table, options, draft, served=model is not None, model=model, table_cache=table_cache)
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

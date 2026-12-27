"""Each `models/<arch>/setup.py` is a `ModelSetup`, selected by GGUF `general.architecture`
or the safetensors checkpoint parameters (ADR-0024, item 3; ADR-0060)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol

from engine.memory_plan import PlanError

if TYPE_CHECKING:
    from pathlib import Path

    from engine.api.interface import OpenConfig
    from engine.memory_plan import MemoryPlan, PlanOptions
    from engine.scheduler import CheckpointRule


def effective_cpu_workers(default: int) -> int:
    """Read ENGINE_CPU_WORKERS or use default. Zero selects the core's default.
    Raise PlanError unless the effective count fits the ABI's unsigned 32-bit field."""
    override = os.environ.get("ENGINE_CPU_WORKERS")
    try:
        workers = default if override is None else int(override)
    except ValueError as exc:
        raise PlanError("CPU workers: ENGINE_CPU_WORKERS must be an integer") from exc
    if not 0 <= workers < 2**32:
        raise PlanError("CPU workers must fit an unsigned 32-bit count")
    return workers


def safetensors_architecture(model: Path) -> str:
    """Identify an indexed checkpoint by its parameters. Reject unknown directories, indexes and shards."""
    from engine.models.nemochonk.tensors import recognize  # noqa: PLC0415
    from engine.models.qwen_checkpoint import recognize as transformers  # noqa: PLC0415
    from engine.safetensors import index_path  # noqa: PLC0415

    if index_path(model).name == "model.safetensors.index.json":
        return transformers(model)
    if recognize(model):
        return "nemochonk"
    raise ValueError(f"unsupported safetensors checkpoint: {model}")


class ModelSetup(Protocol):
    """What the engine process and `tools/plan.py` take from a model's setup module."""

    SUPPORTS_KV_DISK: bool
    """Whether the core can save and restore the model's KV pages and checkpoints."""

    def planning_cards(self, available: int) -> int:
        """How many of the first `available` cards to pass to planning. Zero means no cards were read."""
        ...

    def open_config(
        self,
        model: Path | None,
        options: PlanOptions,
        deterministic: bool = False,
        draft: Path | None = None,
        table_cache: Path | None = None,
        *,
        cpu_workers: int = ...,
    ) -> tuple[OpenConfig, MemoryPlan]:
        """The config for `open` and the memory plan it holds. model: a shard, safetensors directory or index, or
        None for the mock and reference. draft: the drafter's path, or None for no drafting. table_cache: a
        directory keeping the tensor table between starts, or None. cpu_workers: the CPU's expert workers. Raises
        PlanError when the options do not fit."""
        ...

    def draft_dir(self, model: Path, table_cache: Path | None = None, *, cards: int = 2) -> Path | None:
        """The drafter for `model` on this many cards, or None. Embedded drafts use the model's own path."""
        ...

    def vision_file(self, model: Path) -> Path | None:
        """The image encoder's file the model finds beside `model`; None: there is none."""
        ...

    def checkpoint_rule(self, model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
        """Where to checkpoint a prompt of the model's token ids: (position, kept) pairs. model and table_cache: as
        `open_config`'s."""
        ...

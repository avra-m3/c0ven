"""The model architectures. Each `models/<arch>/setup.py` is a `ModelSetup`; the engine process finds it by the GGUF's
`general.architecture` (ADR-0024, item 3; ADR-0060)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    from engine.api.interface import OpenConfig
    from engine.memory_plan import MemoryPlan, PlanOptions
    from engine.scheduler import CheckpointRule


@dataclass(frozen=True, slots=True)
class DraftSources:
    """Drafters this model knows how to run. alternative is its preferred non-MTP drafter, bundled is the
    backbone GGUF's first shard, and sidecar is its external MTP layer. None means that source is absent."""

    alternative: Path | None = None
    bundled: Path | None = None
    sidecar: Path | None = None


@runtime_checkable
class BundledMtpSetup(Protocol):
    """Opt-in for engines that can execute their model's bundled prediction head."""

    def draft_sources(self, model: Path, table_cache: Path | None = None) -> DraftSources:
        """Supported sources in or beside any shard of model; table_cache is the open_config header cache."""
        ...


class ModelSetup(Protocol):
    """What the engine process and `tools/plan.py` take from a model's setup module."""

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
        """The config for `open` and the memory plan it holds. model: any shard of the GGUF, or None for the mock and
        the reference, which need no tensors. draft: the drafter's path, or None for no drafting. table_cache: a
        directory keeping the tensor table between starts, or None. cpu_workers: the CPU's expert workers. Raises
        PlanError when the options do not fit."""
        ...

    def draft_dir(self, model: Path) -> Path | None:
        """The external drafter beside any shard of model, or None when absent."""
        ...

    def vision_file(self, model: Path) -> Path | None:
        """The image encoder's file the model finds beside `model`; None: there is none."""
        ...

    def checkpoint_rule(self, model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
        """Where to checkpoint a prompt of the model's token ids: (position, kept) pairs. model and table_cache: as
        `open_config`'s."""
        ...


def select_draft(
    setup: ModelSetup,
    model: Path,
    override: Path | None = None,
    *,
    disabled: bool = False,
    table_cache: Path | None = None,
) -> Path | None:
    """Choose the draft weights for any shard of model. disabled selects none, override selects that path; neither
    reads the file. Otherwise setup discovers available sources, reusing table_cache as in open_config.
    Returns the selected path or None; propagates the setup's errors for malformed files."""
    if disabled or override is not None:
        return None if disabled else override
    if not isinstance(setup, BundledMtpSetup):
        return setup.draft_dir(model)
    sources = setup.draft_sources(model, table_cache)
    return sources.alternative or sources.bundled or sources.sidecar

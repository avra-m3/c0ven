"""Text-only planning for the original NemoChonk-Nano safetensors checkpoint."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from engine.api.interface import PAGE_CELLS, OpenConfig, Tensor
from engine.memory_plan import MemoryPlan, PlanError, PlanOptions
from engine.models.nemochonk.memory import memory_plan, model_memory
from engine.models.nemochonk.placement import routing_profile
from engine.models.nemochonk.split import split_of
from engine.models.nemochonk.tensors import read_table
from engine.scheduler import every_16k as checkpoint_positions

__all__ = ["MAX_SERVE_CARDS", "checkpoint_positions", "draft_dir", "open_config", "vision_file"]

MAX_SERVE_CARDS = 1

# shared/quant.h: both physical planes belong to a single packed format.
_TYPE = {"BF16": 30, "F32": 0, "U8": 256}


def draft_dir(model: Path) -> None:
    """No separate draft model is loaded for this text checkpoint."""
    return None


def vision_file(model: Path) -> None:
    """The text loader excludes the embedded vision tensors."""
    return None


def open_config(
    model: Path | None,
    options: PlanOptions,
    deterministic: bool = False,
    draft: Path | None = None,
    table_cache: Path | None = None,
    *,
    cpu_workers: int = 16,
) -> tuple[OpenConfig, MemoryPlan]:
    """Plan text tensors from a directory, index or shard under the given card and host limits.

    Read fresh headers regardless of table_cache. Pass deterministic and the CPU worker count
    (overridden by ENGINE_CPU_WORKERS) to open. One card gets a native placement; two cards are
    for offline estimates. Raise PlanError for invalid files, options or drafts.
    """
    if model is None or draft is not None or options.ngram_in_ram:
        raise PlanError("NemoChonk needs a text checkpoint without a draft or n-gram table")
    if options.cards not in (1, 2):
        raise PlanError("NemoChonk needs one or two cards")
    if options.cards == 1 and (options.context % PAGE_CELLS or options.context > 131_072):
        raise PlanError(f"Nano context must be a multiple of {PAGE_CELLS} up to 131072")
    try:
        table = read_table(model)
        memory = model_memory(table, options.cards)
        tensors = tuple(
            Tensor(t.name, _TYPE[t.dtype], t.shard, t.offset, t.nbytes, t.shape, split_of(t.name), t.layer)
            for t in table.tensors
            if t.loaded
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PlanError(f"{model}: {exc}") from exc
    mp = memory_plan(memory, options)
    config = OpenConfig(
        shard_paths=tuple(map(str, table.shard_paths)),
        tensors=tensors,
        slots=options.slots,
        max_context=options.context,
        pages=mp.pages,
        checkpoints=options.checkpoints,
        kv_resident_cells=mp.kv_resident_cells,
        experts_cached=mp.experts_cached,
        cpu_workers=int(os.environ.get("ENGINE_CPU_WORKERS", cpu_workers)),
        eos_ids=(2,),  # </s> in the checkpoint's Tekken v15 special tokens
        vocab_size=table.params["vocab_size"],
        deterministic=deterministic,
    )
    if options.cards == 1:
        config = replace(
            config,
            max_cards=1,
            fixed_placement=True,
            prompt_chunk=min(options.context, 2368),
            routing_profile=routing_profile(mp),
        )
    return config, mp

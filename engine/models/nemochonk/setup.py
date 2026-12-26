"""Text-only planning for the original NemoChonk-Nano safetensors checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from engine.api.interface import PAGE_CELLS, OpenConfig, Tensor
from engine.memory_plan import MemoryPlan, PlanError, PlanOptions
from engine.models import effective_cpu_workers
from engine.models.nemochonk.memory import MAX_CONTEXT, memory_plan, model_memory
from engine.models.nemochonk.placement import routing_profile
from engine.models.nemochonk.split import split_of
from engine.models.nemochonk.tensors import read_table
from engine.scheduler import CheckpointRule, every_16k

__all__ = [
    "MAX_SERVE_CARDS",
    "SUPPORTS_KV_DISK",
    "checkpoint_rule",
    "draft_dir",
    "open_config",
    "planning_cards",
    "vision_file",
]

MAX_SERVE_CARDS = 2
SUPPORTS_KV_DISK: bool = False

# shared/quant.h: both physical planes belong to a single packed format.
_TYPE = {"BF16": 30, "F32": 0, "U8": 256}


def planning_cards(available: int) -> int:
    """Plan on the first two available cards at most. Zero means no cards were read."""
    return min(available, MAX_SERVE_CARDS)


def draft_dir(model: Path, table_cache: Path | None = None, *, cards: int = 2) -> Path | None:
    """Return the model path for embedded MTP on two cards. Read fresh headers regardless of table_cache."""
    if cards != 2:
        return None
    try:
        read_table(model, draft=True)
    except OSError, ValueError, KeyError, TypeError:
        return None
    return model


def checkpoint_rule(model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
    """Checkpoint every 16k prompt tokens: the Tekken template has no message-boundary table here."""
    return every_16k


def vision_file(model: Path) -> None:
    """The text loader excludes the embedded vision tensors."""
    return None


def _prompt_chunk(context: int) -> int:
    # The ABI takes a capacity in multiples of 64, even for prompts shorter than a block.
    return max(64, min(context, 2368) // 64 * 64)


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
    (overridden by ENGINE_CPU_WORKERS) to open. Two cards share one placement and split the
    resident weights. Pass the same checkpoint as draft to load its embedded MTP on two cards.
    Raise PlanError for invalid files, options or drafts.
    """
    if model is None or options.ngram_in_ram:
        raise PlanError("NemoChonk needs a text checkpoint without an n-gram table")
    if draft is not None and draft.resolve() != model.resolve():
        raise PlanError("Nano requires the same checkpoint for target and draft")
    if options.cards not in (1, 2):
        raise PlanError("NemoChonk needs one or two cards")
    if options.context % PAGE_CELLS or options.context > MAX_CONTEXT:
        raise PlanError(f"Nano context must be a multiple of {PAGE_CELLS} up to {MAX_CONTEXT}")
    workers = effective_cpu_workers(cpu_workers)
    try:
        table = read_table(model, draft=draft is not None)
        memory = model_memory(table, options.cards)
        tensors = tuple(
            Tensor(t.name, _TYPE[t.dtype], t.shard, t.offset, t.nbytes, t.shape, split_of(t.name), t.layer)
            for t in table.tensors
            if t.loaded
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PlanError(f"{model}: {exc}") from exc
    if options.context == 0:
        options = replace(options, context=memory.trained_context)
    mp = memory_plan(memory, options, prompt_chunk=_prompt_chunk)
    limit = mp.ordinary_host_limit if options.hugetlb_pool is not None else None
    config = OpenConfig(
        shard_paths=tuple(map(str, table.shard_paths)),
        tensors=tensors,
        slots=options.slots,
        max_context=options.context,
        pages=mp.pages,
        checkpoints=options.checkpoints,
        kv_resident_cells=mp.kv_resident_cells,
        experts_cached=mp.experts_cached,
        cpu_workers=workers,
        eos_ids=(2,),  # </s> in the checkpoint's Tekken v15 special tokens
        vocab_size=table.params["vocab_size"],
        deterministic=deterministic,
        hugetlb_arena=options.hugetlb_pool is not None,
        kv_hugetlb=options.kv_hugetlb,
        checkpoint_hugetlb=options.checkpoint_hugetlb,
        huge_fallback_bytes=None if limit is None else limit - mp.host_bytes,
        max_cards=options.cards,
        fixed_placement=True,
        prompt_chunk=_prompt_chunk(options.context),
        draft_dir=str(Path(table.shard_paths[0]).parent) if draft is not None else "",
        private_prefix_tail=draft is not None,
        routing_profile=routing_profile(mp, table),
    )
    return config, mp

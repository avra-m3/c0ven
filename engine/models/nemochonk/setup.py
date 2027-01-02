"""Plan Nano text weights, a drafter and optional Pixtral weights for safetensors and GGUF."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import protocol
from engine.api.abi import MAX_CARDS
from engine.api.interface import PAGE_CELLS, OpenConfig, Tensor
from engine.gguf_files import first_shard
from engine.memory_plan import GIB, MemoryPlan, ModelMemory, PlanError, PlanOptions, choose_split
from engine.models import effective_cpu_workers
from engine.models.nemochonk.draft import dflash_memory
from engine.models.nemochonk.gguf import gguf_draft
from engine.models.nemochonk.memory import MAX_CONTEXT, compact_sizes, memory_plan, model_memory
from engine.models.nemochonk.placement import routing_profile
from engine.models.nemochonk.split import split_of
from engine.models.nemochonk.tensors import LAYER_PATTERN, read_table, same_checkpoint
from engine.models.shared.dflash import DraftKind, classify_draft_dir, find_dflash_dir, require_dflash_or_mtp
from engine.models.shared.groups import configured_group_widths
from engine.models.shared.open_config import TensorView, build_open_config
from engine.models.shared.turns import LONG_SYSTEM, boundary_checkpoint_rule
from engine.safetensors import index_path, is_safetensors, read_index
from engine.scheduler import CheckpointRule

__all__ = ["checkpoint_rule", "draft_dir", "open_config", "vision_file"]

# shared/quant.h: both physical planes belong to a single packed format.
_TYPE = {"BF16": 30, "F32": 0, "U8": 256}


def draft_dir(model: Path, table_cache: Path | None = None, *, cards: int = 2) -> Path | None:
    """Prefer DFlash 2 beside the checkpoint, then NextN on the final group of cards.
    Ignore table_cache. Raise FileNotFoundError for a retired split DFlash layout."""
    if (dflash := find_dflash_dir(model)) is not None:
        return dflash
    try:
        if not is_safetensors(model):
            return gguf_draft(model, LAYER_PATTERN)
        read_table(model, draft=True)
    except OSError, ValueError, KeyError, TypeError:
        return None
    return model


# Default Tekken v15 special token IDs (frontend/template.py).
_TEKKEN_V15 = {
    "<s>": 1,
    "[/INST]": 4,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[/MODEL_SETTINGS]": 37,
}


def _tekken_ids(model: Path | None) -> dict[str, int]:
    ids = dict(_TEKKEN_V15)
    if model is None:
        return ids
    base = model if model.is_dir() else model.parent
    tk = base / "tekken.json"
    if not tk.is_file():
        return ids
    try:
        data = json.loads(tk.read_text())
        for row in data.get("special_tokens", ()):
            name = row.get("token_str")
            rank = row.get("rank")
            if isinstance(name, str) and name in ids and isinstance(rank, int):
                ids[name] = rank
    except OSError, ValueError, TypeError:
        return dict(_TEKKEN_V15)
    return ids


def checkpoint_rule(model: Path | None, table_cache: Path | None = None) -> CheckpointRule:
    """Return Tekken v15 checkpoint positions for model, ignoring table_cache.

    Mark each `[/INST]` before the delimiter so a generation prompt has a token left to process.
    Keep long system prompts through their model settings and mark every 16k tokens.
    """
    ids = _tekken_ids(model)
    return boundary_checkpoint_rule(
        turn_markers=((ids["[/INST]"],),),
        mark_after=False,
        system_prefixes=((ids["<s>"], ids["[SYSTEM_PROMPT]"]),),
        system_end=(ids["[/SYSTEM_PROMPT]"],),
        system_trailing=(ids["[/MODEL_SETTINGS]"],),
        long_system=LONG_SYSTEM,
    )


def vision_file(model: Path) -> Path | None:
    """Return the index containing Pixtral, or the sole mmproj GGUF beside the text weights."""
    if is_safetensors(model):
        try:
            return index_path(model) if "vision_encoder.patch_conv.weight" in read_index(model).weight_map else None
        except OSError, ValueError:
            return None
    found = [f for f in model.parent.glob("mmproj-*.gguf") if f.is_file()]
    return found[0] if len(found) == 1 else None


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

    Ignore table_cache. GGUF headers use shard identity. Pass deterministic and the CPU worker count
    (overridden by ENGINE_CPU_WORKERS) to open. Each group splits the weights of its layer range.
    Pass a DFlash 2 directory as draft, or the checkpoint or companion GGUF for MTP.
    Raise PlanError for invalid files, options or drafts.
    """
    workers = effective_cpu_workers(cpu_workers)
    if model is None or options.ngram_in_ram:
        raise PlanError("NemoChonk needs a text checkpoint without an n-gram table")
    if not 1 <= options.cards <= MAX_CARDS:
        raise PlanError(f"NemoChonk needs 1..{MAX_CARDS} cards")
    if options.context % PAGE_CELLS or options.context > MAX_CONTEXT:
        raise PlanError(f"Nano context must be a multiple of {PAGE_CELLS} up to {MAX_CONTEXT}")
    try:
        dflash = None
        indexed = is_safetensors(model)
        if draft is not None and not (indexed and same_checkpoint(model, draft)):
            if draft.is_dir() and classify_draft_dir(draft) not in (DraftKind.NONE, DraftKind.MTP):
                require_dflash_or_mtp(draft)
                dflash = dflash_memory(
                    draft, (len(options.devices[-1]) if options.devices else configured_group_widths(options.cards)[-1])
                )
            elif indexed:
                raise PlanError("Nano MTP requires the same checkpoint for target and draft")
            elif draft.is_dir():
                raise PlanError("Nano GGUF drafting requires a GGUF file or a DFlash 2 directory")
        mtp = draft is not None and dflash is None
        head = draft if draft and mtp and not indexed else mtp
        table = read_table(model, draft=head)
        pattern = table.params["hybrid_layer_pattern"]
        if dflash and (table.params["vocab_size"] != 262_144 or pattern != LAYER_PATTERN):
            raise PlanError("Nano DFlash requires its trained layer schedule and vocabulary")
        dense, sizes = compact_sizes(table)

        def resize(o: PlanOptions, ff_cuts: tuple[int, ...] = ()) -> ModelMemory:
            width = len(o.devices[-1]) if o.devices else configured_group_widths(o.cards)[-1]
            df = dflash.resize(width) if dflash and dflash.resize else dflash
            return model_memory(
                dense,
                o.cards,
                dflash=df,
                card_vram=o.group_vram,
                expert_sizes=sizes,
                devices=o.devices,
                equal=o.equal,
                ff_cuts=ff_cuts,
            )

        memory = resize(options)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PlanError(f"{model}: {exc}") from exc
    if options.context == 0:
        options = replace(options, context=memory.trained_context)

    def inspect() -> tuple[Tensor, ...]:
        # Capturing table here would keep every expert's headers alive after compact_sizes.
        return tuple(
            Tensor(t.name, _TYPE[t.dtype], t.shard, t.offset, t.nbytes, t.shape, split_of(t.name, pattern), t.layer)
            for t in read_table(model, draft=head).tensors
            if t.loaded
        )

    def measure(m: ModelMemory, o: PlanOptions) -> MemoryPlan:
        if o.vision:
            # Estimate: BF16 inventory, prompt, image buffers and ordinary page fallback.
            o = replace(o, host_working=o.host_working + 4 * GIB)
        return memory_plan(m, o, prompt_chunk=_prompt_chunk)

    mp = choose_split(memory, options, resize, measure, lambda cuts: resize(options, cuts))
    limit = mp.ordinary_host_limit if options.hugetlb_pool is not None else None
    selected = draft
    if draft and mtp:
        selected = table.shard_paths[0].parent if indexed else first_shard(draft)
    config = build_open_config(
        mp,
        shard_paths=tuple(map(str, table.shard_paths)),
        tensors=TensorView(inspect),
        eos_ids=(2,),  # </s> in the checkpoint's Tekken v15 special tokens
        vocab_size=table.params["vocab_size"],
        deterministic=deterministic,
        cpu_workers=workers,
        ordinary_host_limit=limit,
        draft_dir=str(selected) if selected else "",
        prompt_chunk=_prompt_chunk(mp.options.context),
        private_prefix_tail=mtp,
        routing_profile=routing_profile(mp, table),
        vision_budget=4 * GIB if options.vision else 0,
    )

    def replan(o: PlanOptions) -> MemoryPlan:
        return choose_split(resize(o), o, resize, measure, lambda cuts: resize(o, cuts))

    return replace(config, image_layout=protocol.ROW_IMAGE_LAYOUT, replan=replan), mp

"""Shared OpenConfig assembly from a resolved MemoryPlan (ADR-0060, ADR-0107).

Named `open_config.py` (not `setup.py`) so `engine.models.<arch>.setup` discovery never mistakes the shared
package for a model architecture.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, overload

from engine.api.interface import OpenConfig, Tensor
from engine.memory_plan import ARENA_PIECE
from engine.models import effective_cpu_workers

if TYPE_CHECKING:
    from engine.memory_plan import MemoryPlan


class TensorView(Sequence[Tensor]):
    """Build the inspection table once, on first access. Propagate errors from the loader."""

    def __init__(self, load: Callable[[], tuple[Tensor, ...]]) -> None:
        self._load = load

    @cached_property
    def _items(self) -> tuple[Tensor, ...]:
        return self._load()

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> Tensor: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Tensor, ...]: ...
    def __getitem__(self, index: int | slice) -> Tensor | tuple[Tensor, ...]:
        return self._items[index]


def build_open_config(
    mp: MemoryPlan,
    *,
    shard_paths: tuple[str, ...],
    tensors: Sequence[Tensor],
    eos_ids: tuple[int, ...],
    vocab_size: int,
    deterministic: bool,
    cpu_workers: int,
    ordinary_host_limit: int | None = None,
    draft_dir: str = "",
    prompt_chunk: int = 0,
    private_prefix_tail: bool = False,
    routing_profile: bytes = b"",
    vision_budget: int = 0,
) -> OpenConfig:
    """Assemble OpenConfig directly from `mp` (`mp.options` and `mp.cards`) and model-specific overrides.

    Planned fields (slots, context, pages, checkpoints, KV residency, cached experts, card count and huge-page
    budgets) come exclusively from `mp` so the config cannot disagree with the plan. `ngram_in_ram` and
    `ngram_hugetlb` are forwarded only when `mp.ngram_bytes > 0`.

    `ordinary_host_limit`: total ordinary host bytes allowed when `hugetlb_pool` is set, or None for no fallback
    limit. `prompt_chunk`: 0 selects the core's default chunk size; positive values override it in tokens.
    `ENGINE_CPU_WORKERS` overrides `cpu_workers` (0 selects the core's default). Raises PlanError if the
    effective worker count is invalid. A positive `vision_budget` permits a vision slab of that many bytes
    only after the arena, n-grams, streamed KV and checkpoints have their full claims.
    """
    opts = mp.options
    has_ngram = mp.ngram_bytes > 0
    huge_fallback = None if ordinary_host_limit is None else ordinary_host_limit - mp.host_bytes
    spare = mp.hugetlb_left - opts.ngram_hugetlb - opts.kv_hugetlb - opts.checkpoint_hugetlb
    return OpenConfig(
        shard_paths=shard_paths,
        tensors=tensors,
        slots=opts.slots,
        max_context=opts.context,
        pages=mp.pages,
        checkpoints=opts.checkpoints,
        kv_resident_cells=mp.kv_resident_cells,
        experts_cached=mp.experts_cached,
        experts_per_layer=opts.experts_per_layer,
        cpu_workers=effective_cpu_workers(cpu_workers),
        eos_ids=eos_ids,
        vocab_size=vocab_size,
        deterministic=deterministic,
        draft_dir=draft_dir,
        ngram_in_ram=opts.ngram_in_ram if has_ngram else False,
        hugetlb_arena=mp.arena_hugetlb_claim > 0,
        arena_huge_pieces=mp.arena_hugetlb_claim // ARENA_PIECE,
        hugetlb_vision=0 < vision_budget <= spare,
        huge_fallback_bytes=huge_fallback,
        ngram_hugetlb=opts.ngram_hugetlb if has_ngram else 0,
        kv_hugetlb=opts.kv_hugetlb,
        checkpoint_hugetlb=opts.checkpoint_hugetlb,
        max_cards=mp.cards,
        ranks=mp.ranks,
        prompt_chunk=prompt_chunk if opts.prompt_chunk is None else opts.prompt_chunk,
        serial_prompt=opts.prompt_chunk == 0,
        private_prefix_tail=private_prefix_tail,
        routing_profile=routing_profile,
        host_experts=mp.tiers.arena if mp.tiers and any(mp.tiers.ssd) else (),
    )

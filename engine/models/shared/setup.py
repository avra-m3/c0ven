"""Shared OpenConfig assembly across model families (ADR-0060, ADR-0107)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.api.interface import OpenConfig, Tensor
from engine.models import effective_cpu_workers

if TYPE_CHECKING:
    from engine.memory_plan import MemoryPlan, PlanOptions


def build_open_config(
    *,
    shard_paths: tuple[str, ...],
    tensors: tuple[Tensor, ...],
    options: PlanOptions,
    mp: MemoryPlan,
    eos_ids: tuple[int, ...],
    vocab_size: int,
    deterministic: bool,
    cpu_workers: int,
    max_context: int,
    max_cards: int,
    ordinary_host_limit: int | None = None,
    draft_dir: str = "",
    ngram_in_ram: bool = False,
    fixed_placement: bool = False,
    allow_swaps: bool = False,
    allow_share_kv: bool = False,
    prompt_chunk: int = 4352,
    private_prefix_tail: bool = False,
    routing_profile: bytes = b"",
    hugetlb_vision: bool = False,
) -> OpenConfig:
    """Assemble OpenConfig from a planned MemoryPlan and model-specific overrides."""
    huge_fallback = None if ordinary_host_limit is None else ordinary_host_limit - mp.host_bytes
    return OpenConfig(
        shard_paths=shard_paths,
        tensors=tensors,
        slots=options.slots,
        max_context=max_context,
        pages=mp.pages,
        checkpoints=options.checkpoints,
        kv_resident_cells=mp.kv_resident_cells,
        experts_cached=mp.experts_cached,
        cpu_workers=effective_cpu_workers(cpu_workers),
        eos_ids=eos_ids,
        vocab_size=vocab_size,
        deterministic=deterministic,
        draft_dir=draft_dir,
        ngram_in_ram=ngram_in_ram,
        hugetlb_arena=options.hugetlb_pool is not None,
        hugetlb_vision=hugetlb_vision,
        huge_fallback_bytes=huge_fallback,
        ngram_hugetlb=options.ngram_hugetlb,
        kv_hugetlb=options.kv_hugetlb,
        checkpoint_hugetlb=options.checkpoint_hugetlb,
        max_cards=max_cards,
        fixed_placement=fixed_placement,
        allow_swaps=allow_swaps,
        allow_share_kv=allow_share_kv,
        prompt_chunk=prompt_chunk,
        private_prefix_tail=private_prefix_tail,
        routing_profile=routing_profile,
    )

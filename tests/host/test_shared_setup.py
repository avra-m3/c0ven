"""Tests for shared OpenConfig assembly in engine/models/shared/setup.py."""

from __future__ import annotations

import pytest

from engine.api import abi
from engine.memory_plan import GIB, PlanOptions
from engine.models.nemochonk import setup as nemo_setup
from engine.models.qwen4 import setup as qwen4_setup
from engine.models.qwen4exp import setup as qwen4exp_setup
from engine.models.qwen4exp.setup import memory_plan
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.setup import build_open_config


def test_build_open_config_sets_hugetlb_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_CPU_WORKERS", "12")
    options = PlanOptions(
        slots=2,
        context=4096,
        usable_vram=22 * GIB,
        checkpoints=4,
        hugetlb_pool=8 * GIB,
        host_memory=96 * GIB,
    )
    mp = memory_plan(from_tsv(), options)
    ordinary_limit = mp.host_bytes + 6 * GIB
    cfg = build_open_config(
        shard_paths=("/models/a.safetensors",),
        tensors=(),
        options=options,
        mp=mp,
        eos_ids=(2,),
        vocab_size=262144,
        deterministic=True,
        cpu_workers=16,
        max_context=4096,
        max_cards=2,
        ordinary_host_limit=ordinary_limit,
        fixed_placement=True,
        prompt_chunk=2368,
        private_prefix_tail=True,
    )
    assert cfg.cpu_workers == 12
    assert cfg.hugetlb_arena is True
    assert cfg.huge_fallback_bytes == 6 * GIB
    assert cfg.fixed_placement is True
    assert cfg.prompt_chunk == 2368
    assert cfg.private_prefix_tail is True


def test_all_models_support_kv_disk() -> None:
    assert nemo_setup.SUPPORTS_KV_DISK is True
    assert qwen4_setup.SUPPORTS_KV_DISK is True
    assert qwen4exp_setup.SUPPORTS_KV_DISK is True


def test_allow_swaps_flag_decoupled_from_share_kv() -> None:
    opts = PlanOptions(cards=2, usable_vram=22 * GIB, kv_hugetlb=0)
    mp = memory_plan(from_tsv(), opts)
    cfg = build_open_config(
        shard_paths=(),
        tensors=(),
        options=opts,
        mp=mp,
        eos_ids=(2,),
        vocab_size=262144,
        deterministic=False,
        cpu_workers=8,
        max_context=4096,
        max_cards=2,
        fixed_placement=True,
        allow_swaps=True,
        allow_share_kv=True,
    )
    assert cfg.fixed_placement is True
    assert cfg.allow_swaps is True
    assert cfg.allow_share_kv is True
    flags = 0
    if not cfg.deterministic:
        if not cfg.fixed_placement:
            flags |= abi.ConfigFlag.SWAPS | abi.ConfigFlag.SHARE_KV
        else:
            if cfg.allow_swaps:
                flags |= abi.ConfigFlag.SWAPS
            if cfg.allow_share_kv:
                flags |= abi.ConfigFlag.SHARE_KV
    assert flags == (abi.ConfigFlag.SWAPS | abi.ConfigFlag.SHARE_KV)

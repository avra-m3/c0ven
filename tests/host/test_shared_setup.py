"""Tests for shared OpenConfig assembly in engine/models/shared/open_config.py and public model adapters."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from engine.api import abi
from engine.memory_plan import GIB, PlanError, PlanOptions
from engine.models.nemochonk import setup as nemo_setup
from engine.models.qwen4 import setup as qwen4_setup
from engine.models.qwen4exp import setup as qwen4exp_setup
from engine.models.qwen4exp.setup import memory_plan
from engine.models.qwen4exp.setup import open_config as qwen4exp_open_config
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.open_config import build_open_config

if TYPE_CHECKING:
    from pathlib import Path


def test_build_open_config_derives_plan_and_gates_ngram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_CPU_WORKERS", "12")
    options = PlanOptions(
        slots=2,
        context=4096,
        usable_vram=22 * GIB,
        checkpoints=4,
        hugetlb_pool=8 * GIB,
        host_memory=96 * GIB,
        ngram_hugetlb=2 * GIB,
    )
    mp = memory_plan(from_tsv(), options)
    ordinary_limit = mp.host_bytes + 6 * GIB
    cfg = build_open_config(
        mp,
        shard_paths=("/models/a.safetensors",),
        tensors=(),
        eos_ids=(2,),
        vocab_size=262144,
        deterministic=True,
        cpu_workers=16,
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
    assert cfg.max_context == mp.options.context
    assert cfg.max_cards == mp.cards

    # Models without an n-gram table never receive ngram_in_ram or ngram_hugetlb.
    no_ngram = replace(mp, ngram_bytes=0, options=replace(mp.options, ngram_in_ram=True, ngram_hugetlb=2 * GIB))
    cfg_no_ngram = build_open_config(
        no_ngram,
        shard_paths=("/models/a.safetensors",),
        tensors=(),
        eos_ids=(2,),
        vocab_size=262144,
        deterministic=False,
        cpu_workers=16,
    )
    assert cfg_no_ngram.ngram_in_ram is False
    assert cfg_no_ngram.ngram_hugetlb == 0
    assert cfg_no_ngram.prompt_chunk == 0


def test_public_model_adapters_keep_defaults_and_validate_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ENGINE_CPU_WORKERS", raising=False)
    options = PlanOptions(slots=2, context=4096, usable_vram=22 * GIB, checkpoints=4, host_memory=96 * GIB)
    q_exp_cfg, _ = qwen4exp_open_config(None, options)
    assert q_exp_cfg.prompt_chunk == 0

    q4_cfg, _ = qwen4_setup.open_config(None, replace(options, hugetlb_pool=8 * GIB))
    assert q4_cfg.prompt_chunk == 0
    assert q4_cfg.hugetlb_vision is True

    monkeypatch.setenv("ENGINE_CPU_WORKERS", "bad")
    with pytest.raises(PlanError, match="ENGINE_CPU_WORKERS must be an integer"):
        nemo_setup.open_config(tmp_path / "missing-checkpoint", options)


def test_all_models_support_kv_disk() -> None:
    assert nemo_setup.SUPPORTS_KV_DISK is True
    assert qwen4_setup.SUPPORTS_KV_DISK is True
    assert qwen4exp_setup.SUPPORTS_KV_DISK is True


def test_allow_swaps_flag_decoupled_from_share_kv() -> None:
    opts = PlanOptions(cards=2, usable_vram=22 * GIB, kv_hugetlb=0)
    mp = memory_plan(from_tsv(), opts)
    cfg = build_open_config(
        mp,
        shard_paths=(),
        tensors=(),
        eos_ids=(2,),
        vocab_size=262144,
        deterministic=False,
        cpu_workers=8,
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

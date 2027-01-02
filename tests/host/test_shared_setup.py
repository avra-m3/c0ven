"""Tests for shared OpenConfig assembly in engine/models/shared/open_config.py and public model adapters."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from engine.memory_plan import GIB, PlanError
from engine.models.nemochonk import setup as nemo_setup
from engine.models.qwen4 import setup as qwen4_setup
from engine.models.qwen4exp import setup as qwen4exp_setup
from engine.models.qwen4exp.setup import memory_plan
from engine.models.qwen4exp.setup import open_config as qwen4exp_open_config
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.open_config import build_open_config
from tests.helpers import plan_options

if TYPE_CHECKING:
    from pathlib import Path

    from engine.models import ModelSetup


def test_served_tensor_descriptors_are_built_only_for_inspection(tmp_path: Path):
    model = tmp_path / "m.gguf"
    table = replace(from_tsv(), shard_paths=(model,))
    with (
        patch.object(qwen4exp_setup, "table_of", return_value=table),
        patch.object(qwen4exp_setup, "split_of", wraps=split_of) as inspect,
    ):
        config, plan = qwen4exp_open_config(model, plan_options(slots=1, context=4096))
        assert config.replan
        assert config.replan(plan.options).pages == plan.pages
        inspect.assert_not_called()
        assert config.tensors[0].name == table.tensors[0].name
        assert config.tensors[:1] == (config.tensors[0],)
        assert len(config.tensors) == inspect.call_count == len(table.tensors)


def test_build_open_config_derives_plan_and_gates_ngram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_CPU_WORKERS", "12")
    options = plan_options(
        slots=2,
        context=4096,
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
        prompt_chunk=2368,
        private_prefix_tail=True,
    )
    assert cfg.cpu_workers == 12
    assert cfg.hugetlb_arena is True
    assert cfg.arena_huge_pieces == 8
    assert cfg.huge_fallback_bytes == 6 * GIB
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
    options = plan_options(slots=2, context=4096, checkpoints=4, host_memory=96 * GIB)
    q_exp_cfg, _ = qwen4exp_open_config(None, options)
    assert q_exp_cfg.prompt_chunk == 0

    q4_cfg, _ = qwen4_setup.open_config(None, replace(options, hugetlb_pool=8 * GIB))
    assert q4_cfg.prompt_chunk == 0
    assert q4_cfg.hugetlb_vision is True

    monkeypatch.setenv("ENGINE_CPU_WORKERS", "bad")
    with pytest.raises(PlanError, match="ENGINE_CPU_WORKERS must be an integer"):
        nemo_setup.open_config(tmp_path / "missing-checkpoint", options)


@pytest.mark.parametrize("adapter", [qwen4_setup, qwen4exp_setup])
def test_vision_uses_only_spare_pages(adapter: ModelSetup) -> None:
    options = plan_options(slots=1, context=4096, host_memory=96 * GIB)
    no_pool, _ = adapter.open_config(None, options)
    assert not no_pool.hugetlb_vision
    _, probe = adapter.open_config(None, replace(options, hugetlb_pool=128 * GIB))
    spare = replace(options, hugetlb_pool=probe.arena_hugetlb_claim + GIB)
    permitted, _ = adapter.open_config(None, spare)
    assert permitted.hugetlb_vision
    for other in (
        replace(spare, ngram_hugetlb=spare.huge_page),
        replace(spare, kv_hugetlb=spare.huge_page),
        replace(spare, checkpoint_hugetlb=spare.slab_bytes(probe.checkpoint_bytes)),
    ):
        claimed, _ = adapter.open_config(None, other)
        assert not claimed.hugetlb_vision

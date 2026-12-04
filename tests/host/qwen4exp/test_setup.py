from __future__ import annotations

from pathlib import Path

import pytest

from engine.models import ModelSetup
from engine.models.qwen4exp import setup
from engine.models.qwen4exp.setup import draft_dir, vision_file
from engine.models.qwen4exp.tensors import TSV_QWEN4_35B, from_tsv
from engine.process import model_module
from tests.helpers import plan_options


def test_the_setup_module_is_a_model_setup():
    found: ModelSetup = setup  # basedpyright checks the module against the Protocol
    assert model_module("qwen4exp") is found


@pytest.mark.parametrize("cards", [1, 2])
def test_qwen4_35b_plan_counts_only_the_backbone(cards: int):
    table = from_tsv(TSV_QWEN4_35B)
    plan = setup.memory_plan(table, plan_options(cards=cards, context=4096, slots=1, draft=False), served=True)
    assert table.field("qwen4exp.block_count") == 41
    assert table.field("qwen4exp.nextn_predict_layers") == 1
    assert (plan.cards, plan.layers, plan.experts_total) == (cards, 40, 40 * 256)
    assert plan.draft_per_card == 0


def test_draft_dir_prefers_dflash(tmp_path: Path):
    model = tmp_path / "model.gguf"
    assert draft_dir(model) is None
    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "mtp"
    (tmp_path / "dflash").mkdir()
    (tmp_path / "dflash" / "model.safetensors").write_bytes(b"")
    assert draft_dir(model) == tmp_path / "mtp"  # no config.json yet
    (tmp_path / "dflash" / "config.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "dflash"


def test_draft_dir_refuses_a_dflash_that_holds_only_the_split_layout(tmp_path: Path):
    model = tmp_path / "model.gguf"
    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    (tmp_path / "dflash").mkdir()
    (tmp_path / "dflash" / "dflash-manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"no longer read.*model\.safetensors and config\.json"):
        draft_dir(model)
    (tmp_path / "dflash" / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="no longer read"):
        draft_dir(model)  # one published file is not both
    (tmp_path / "dflash" / "config.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "dflash"  # the published files win


def test_vision_file_is_the_one_mmproj_beside_the_model(tmp_path: Path):
    model = tmp_path / "model-00001-of-00002.gguf"
    assert vision_file(model) is None
    (tmp_path / "mmproj-BF16.gguf").write_bytes(b"")
    assert vision_file(model) == tmp_path / "mmproj-BF16.gguf"
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"")
    assert vision_file(model) is None

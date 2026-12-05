from __future__ import annotations

import math
from pathlib import Path

import pytest

from engine.models import ModelSetup, select_draft
from engine.models.qwen4exp import setup
from engine.models.qwen4exp.draft import COMMITTED
from engine.models.qwen4exp.setup import draft_dir, vision_file
from engine.models.qwen4exp.tensors import FileTensor, TensorTable, from_tsv
from engine.process import model_module
from tests.helpers import plan_options


def test_the_setup_module_is_a_model_setup():
    found: ModelSetup = setup  # basedpyright checks the module against the Protocol
    assert model_module("qwen4exp") is found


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


@pytest.mark.parametrize("merged", [False, True])
def test_the_bundled_head_uses_the_raw_mtps_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, merged: bool):
    """The same head as the committed BF16 manifest, in GGUF order and quantization."""
    table = from_tsv()
    prefix = f"blk.{table.layers}."
    prediction = {t.name.removeprefix("blk.3."): t.shape for t in table.tensors if t.name.startswith("blk.3.")}
    e, h, lr = 2560, 4, 320
    prediction.update(
        {
            "nextn.eh_proj.weight": (2 * e, e),
            "nextn.enorm.weight": (e,),
            "nextn.hnorm.weight": (e * h,),
            "nextn.hc_head_norm.weight": (e * h,),
            "nextn.hc_head_down.weight": (e * h, lr),
            "nextn.hc_head_up.weight": (lr, e * h),
        }
    )
    if merged:
        for f in ("hc_attn", "hc_ffn"):
            prediction.pop(f"{f}_down.weight")
            prediction.pop(f"{f}_inject.weight")
            prediction[f"{f}_down_inject.weight"] = (e * h, lr + h)
        qkv = [prediction.pop(f"attn_{p}.weight")[1] for p in ("q", "k", "v")]
        prediction["attn_qkv.weight"] = (e, sum(qkv))
        _, ff, experts = prediction.pop("ffn_gate_exps.weight")
        prediction.pop("ffn_up_exps.weight")
        prediction["ffn_gate_up_exps.weight"] = (e, 2 * ff, experts)
    model = tmp_path / "model.gguf"
    model.touch()
    fields = {**table.fields, "qwen4exp.block_count": 49, "qwen4exp.nextn_predict_layers": 1}
    head = tuple(FileTensor(prefix + n, "F32", 0, shape, 4 * math.prod(shape), 1, 0) for n, shape in prediction.items())
    bundle = TensorTable(table.tensors, (model,), fields, head)

    def read(model: Path | None, cache: Path | None) -> TensorTable:
        return bundle

    monkeypatch.setattr(setup, "table_of", read)
    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    assert select_draft(setup, model) == model
    for cards in (1, 2):
        options = plan_options(cards=cards, context=4096)
        config, plan = setup.open_config(model, options, draft=model)
        _, raw = setup.open_config(model, options, draft=COMMITTED)
        assert config.draft_dir == str(model)
        assert len(config.tensors) == len(table.tensors)
        assert plan.rows() == raw.rows()
        off, no_head = setup.open_config(model, options)
        assert off.draft_dir == ""
        assert no_head.draft_per_card == 0
    other = tmp_path / "standalone.gguf"
    other.touch()
    with pytest.raises(ValueError, match="not a shard of this model"):
        setup.open_config(model, plan_options(), draft=other)


def test_explicit_selection_skips_discovery(tmp_path: Path):
    model = tmp_path / "absent.gguf"
    override = tmp_path / "elsewhere"
    assert select_draft(setup, model, override) == override
    assert select_draft(setup, model, override, disabled=True) is None


def test_engine_without_a_bundled_loader_keeps_its_own_drafter(tmp_path: Path):
    class ExternalOnly:
        open_config = staticmethod(setup.open_config)
        checkpoint_rule = staticmethod(setup.checkpoint_rule)
        vision_file = staticmethod(setup.vision_file)

        @staticmethod
        def draft_dir(model: Path) -> Path:
            return model.with_name("dspark-sidecar.gguf")

    assert select_draft(ExternalOnly(), tmp_path / "model.gguf") == tmp_path / "dspark-sidecar.gguf"

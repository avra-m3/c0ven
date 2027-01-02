"""Nano GGUF binding, the Tekken-num3 vocabulary and the optional published model files."""

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from gguf import GGUFWriter

from engine.memory_plan import GIB, PlanOptions
from engine.models.nemochonk import gguf
from engine.models.nemochonk.gguf import Header, logical_tensors
from engine.models.nemochonk.setup import draft_dir, open_config, vision_file
from engine.models.nemochonk.tensors import LAYER_PATTERN
from engine.safetensors import Tensor
from frontend.tokenizer import encode
from tests.helpers import tiny_tokenizer


def test_unique_projector_beside_gguf(tmp_path: Path):
    model = tmp_path / "nano-00002-of-00002.gguf"
    assert vision_file(model) is None
    other = tmp_path / "mmproj-other.gguf"
    other.touch()
    assert vision_file(model) == other
    projector = tmp_path / "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    projector.touch()
    assert vision_file(model) is None
    other.unlink()
    assert vision_file(model) == projector
    assert vision_file(tmp_path) is None
    assert vision_file(tmp_path / "consolidated.safetensors.index.json") is None
    assert vision_file(tmp_path / "model.safetensors") is None


def test_gguf_layers_and_planes():
    up = Tensor("blk.3.ffn_up_exps.weight", "MXFP4", (512, 4096, 768), 1, 128, 512 * 1671168)
    header = Header(
        (),
        (
            up,
            Tensor("blk.0.ssm_conv1d.weight", "F32", (16896, 4), 0, 128, 16896 * 16),
            Tensor("blk.0.ffn_norm.weight", "F32", (3072,), 0, 0, 12288),
            Tensor("blk.3.hc_ffn_mix.weight", "BF16", (3, 3), 0, 0, 18),
            Tensor("blk.40.nextn.eh_proj.weight", "Q8_0", (3072, 6144), 0, 0, 20054016),
        ),
        1048576,
        True,
    )
    table = {t.name: t for t in logical_tensors(header, LAYER_PATTERN, draft=False, base=0)}
    assert table["layers.1.ffn_norm.weight"].nbytes == 6144
    assert table["layers.5.ffn_connection.writer.discount.retention_logit"].shape == (3,)
    assert table["layers.0.attention.v_conv1d.weight"].offset == 128 + 12288 * 16
    assert table["layers.5.experts.1.w1.weight"].offset == 128 + 1671168
    assert table["layers.5.experts.511.w1.weight_scale"].shape == (4096, 24)
    assert logical_tensors(header, LAYER_PATTERN, draft=True, base=2) == [
        Tensor("mtp_linear.weight", "BF16", (3072, 6144), 2, 0, 3072 * 6144 * 2)
    ]
    for bad in (replace(up, dtype="Q2_K"), replace(up, shape=(512, 768, 4096))):
        with pytest.raises(ValueError, match="GGML MXFP4"):
            logical_tensors(replace(header, tensors=(bad,)), LAYER_PATTERN, draft=False, base=0)


def test_non_mxfp4_expert_in_gguf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "wrong.gguf"
    writer = GGUFWriter(path, "nemochonk")
    writer.add_tensor("blk.3.ffn_up_exps.weight", np.ones((2, 4, 32), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    def metadata(fields: dict[str, object], pattern: str) -> tuple[int, bool]:
        return 131072, False

    monkeypatch.setattr(gguf, "_check", metadata)
    with pytest.raises(ValueError, match=r"ffn_up_exps\.weight: expected 512 GGML MXFP4"):
        gguf.gguf_planes(path, LAYER_PATTERN, None)


def test_split_draft_discovery_and_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    shards = tuple(tmp_path / f"model-{i:05d}-of-00002.gguf" for i in (1, 2))
    companion = tmp_path / "mtp-model.gguf"
    split = tmp_path / ("mtp-" + shards[0].name)
    for path in (*shards, companion, split):
        path.touch()
    target = Header(shards, (), 131072, False)
    headers = {shards[0]: target, companion: replace(target, paths=(companion,)), split: replace(target, nextn=True)}

    def read(path: Path, pattern: str) -> Header:
        return headers[path]

    monkeypatch.setattr(gguf, "_read", read)
    assert gguf.gguf_draft(shards[1], LAYER_PATTERN) == split
    split.unlink()
    assert gguf.gguf_draft(shards[1], LAYER_PATTERN) is None
    headers[companion] = replace(headers[companion], nextn=True)
    assert gguf.gguf_draft(shards[1], LAYER_PATTERN) == companion
    headers[shards[0]] = replace(target, context=1048576)
    assert gguf.gguf_planes(shards[0], LAYER_PATTERN, None)[2] == 1048576
    assert gguf.gguf_planes(shards[0], LAYER_PATTERN, companion)[2] == 131072
    headers[shards[0]] = replace(target, nextn=True)
    alias = tmp_path / "alias.gguf"
    alias.symlink_to(shards[0])
    assert gguf.gguf_draft(shards[1], LAYER_PATTERN) == shards[0]
    for draft in (alias, shards[1]):
        assert gguf.gguf_planes(shards[0], LAYER_PATTERN, draft)[0] == shards


def test_tekken_num3_uses_right_aligned_groups_and_literal_text():
    tk = tiny_tokenizer("tekken-num3")
    pre = tk.pre_tokenizer
    assert pre is not None
    assert [s for s, _ in pre.pre_tokenize_str("12345")] == ["12", "345"]
    assert tk.token_to_id("<|im_start|>") not in encode(tk, "<|im_start|>")


@pytest.mark.model
def test_nano_gguf_plan():
    if not (file := os.environ.get("FLASH_NANO_GGUF")):
        pytest.skip("set FLASH_NANO_GGUF to the Nano MXFP4 GGUF")
    path = Path(file)
    for cards in (1, 2):
        with patch("engine.models.nemochonk.setup.find_dflash_dir", return_value=None):
            draft = draft_dir(path, cards=cards)
        assert not draft or cards == 2
        cfg, plan = open_config(path, PlanOptions(cards=cards, usable_vram=24 * GIB), draft=draft)
        assert cfg.max_context == 1_048_576
        assert cfg.private_prefix_tail == plan.options.draft == bool(draft)
        assert cfg.routing_profile
        assert any(t.name == "mtp_linear.weight" for t in cfg.tensors) == bool(draft)

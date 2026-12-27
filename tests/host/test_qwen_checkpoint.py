"""Row transforms, file keys and the optional native packing hook, without model weights."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.api.interface import EngineError, OpenConfig
from engine.api.native import NativeEngine
from engine.memory_plan import PlanOptions
from engine.models.qwen4exp.tensors import from_gguf
from engine.models.qwen_checkpoint import _tiled, checkpoint  # pyright: ignore[reportPrivateUsage]
from engine.models.shared.packing import Kind, Weight, bf16_chunks, cached_files, write_gguf
from engine.process import architecture, model_module
from frontend.__main__ import parse_args
from frontend.model import load
from tests.helpers import open_config
from tests.host.test_native import FakeCore


@pytest.mark.parametrize("heads", [32, 48])
def test_value_order_keeps_qk_and_transposes_only_value_groups(heads: int):
    values = np.arange(4 + heads * 2)
    got = _tiled(heads, 2, prefix=4)(values)
    assert np.array_equal(got[:4], values[:4])
    for h in range(heads):
        source = (h % 16) * (heads // 16) + h // 16
        assert got[4 + 2 * h : 6 + 2 * h].tolist() == [4 + 2 * source, 5 + 2 * source]
    assert np.array_equal(_tiled(heads, 2, columns=True)(values[None, 4:]), got[None, 4:])


def test_gguf_writer_keeps_exact_metadata_and_chunk_boundaries(tmp_path: Path):
    path = tmp_path / "tiny.gguf"
    vals = np.arange(128, dtype=np.float32).reshape(4, 32)
    words = (vals.view(np.uint32) >> 16).astype(np.uint16)
    weights = (
        Weight("experts", (2, 32), Kind.Q8_0, lambda: bf16_chunks(words[::2], Kind.Q8_0)),
        Weight("norm", (4, 32), Kind.F32, lambda: bf16_chunks(words, Kind.F32, add_one=True)),
        Weight("raw", (4, 32), Kind.BF16, lambda: (words[:1], words[1:])),
    )
    write_gguf(path, "test", {"large": [2**45, 2**51 + 3]}, weights)
    table = from_gguf(path)
    assert table.fields["large"] == [2**45, 2**51 + 3]
    assert [t.nbytes for t in table.tensors] == [68, 512, 256]
    reader = gguf.GGUFReader(path)
    assert np.array_equal(reader.tensors[0].data.ravel(), gguf.quantize(vals[::2], Kind.Q8_0).ravel())
    assert np.array_equal(reader.tensors[1].data, vals + 1)
    assert reader.tensors[2].data.tobytes() == words.tobytes()
    assert np.allclose(next(bf16_chunks(words[0, :4], Kind.F32, decay=True)), -np.exp(vals[0, :4]))


def test_failed_packing_never_publishes_and_modified_shards_invalidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    shard = tmp_path / "w"
    shard.write_bytes(b"a")
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    calls: list[Path] = []

    def build(folder: Path):
        calls.append(folder)
        (folder / "out").write_bytes(shard.read_bytes())
        if len(calls) == 1:
            raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        cached_files((shard,), "first", 1, build)
    assert not calls[0].exists()
    a = cached_files((shard,), "first", 1, build)
    assert a == cached_files((shard,), "first", 1, build)
    assert len(calls) == 2
    shard.write_bytes(b"new")
    b = cached_files((shard,), "first", 3, build)
    assert b != a
    assert (b / "out").read_bytes() == b"new"
    assert cached_files((shard,), "second", 3, build) != b


def test_prepare_only_at_open_and_not_on_wake():
    calls: list[OpenConfig] = []

    def prepare(config: OpenConfig) -> OpenConfig:
        calls.append(config)
        return replace(config, shard_paths=("ready.gguf",), prepare=None)

    cfg = replace(open_config(), shard_paths=("source.safetensors",), prepare=prepare)
    engine = NativeEngine(core=FakeCore())
    engine.open(cfg)
    engine.sleep()
    engine.wake()
    engine.close()
    assert calls == [cfg]

    def reject(_: OpenConfig) -> OpenConfig:
        raise ValueError("bad shape")

    with pytest.raises(EngineError, match="bad shape"):
        NativeEngine(core=FakeCore()).open(replace(cfg, prepare=reject))


@pytest.mark.parametrize(
    ("source", "family"), [("FLASH_SAFETENSORS_DIR", "qwen4exp"), ("QWEN4_SAFETENSORS_DIR", "qwen4")]
)
@pytest.mark.model
def test_transformers_checkpoint_plan_without_packing(source: str, family: str, monkeypatch: pytest.MonkeyPatch):
    if not (root := os.environ.get(source)):
        pytest.skip(f"set {source} to the published Transformers checkpoint")
    monkeypatch.delenv("ENGINE_CACHE_DIR", raising=False)
    model = Path(root)
    ck = checkpoint(model)
    names = {w.name for w in ck.decoder}
    if family == "qwen4":
        assert {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"} <= names
    else:
        assert {
            "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight",
            "blk.0.ssm_beta.weight",
            "blk.0.ssm_alpha.weight",
        } <= names
    for path in (model, ck.path, ck.index.shard_paths[-1]):
        assert architecture(path) == family
        assert parse_args(["--model", str(path)]).context == 0
    frontend = load(model)
    assert frontend.arch == family
    assert frontend.stop_ids == frozenset(ck.table.eos_ids)
    setup = model_module(family)
    assert setup.vision_file(model) == ck.path
    config, _ = setup.open_config(model, PlanOptions(context=4096, cards=2, usable_vram=24 * 2**30), draft=ck.path)
    assert config.prepare is not None
    assert config.draft_dir == str(ck.path)
    assert config.shard_paths == (str(ck.path),)
    assert len(config.tensors) == len(ck.decoder)
    with pytest.raises(ValueError, match="ENGINE_CACHE_DIR"):
        config.prepare(config)

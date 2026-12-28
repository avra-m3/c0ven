"""Row transforms, file keys and the optional native packing hook, without model weights."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import gguf
import numpy as np
import pytest

from engine.api.interface import EngineError, OpenConfig
from engine.api.native import NativeEngine
from engine.gguf_files import shard_identity
from engine.memory_plan import PlanOptions
from engine.models.qwen4exp.draft import read_shapes
from engine.models.qwen4exp.tensors import TensorTable, from_gguf
from engine.models.qwen_checkpoint import Checkpoint, _require, _tiled, checkpoint  # pyright: ignore[reportPrivateUsage]
from engine.models.shared.packing import Kind, Weight, bf16_chunks, cached_files, write_gguf
from engine.process import architecture, model_module
from engine.safetensors import Index, Tensor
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


@pytest.mark.parametrize("kind", [Kind.BF16, Kind.Q8_0])
def test_reject_transforms_without_f32(kind: Kind):
    words = np.zeros(32, dtype=np.uint16)
    with pytest.raises(ValueError, match="F32"):
        next(bf16_chunks(words, kind, add_one=True))
    with pytest.raises(ValueError, match="F32"):
        next(bf16_chunks(words, kind, decay=True))


def test_config_accepts_integral_float_but_not_bool_or_fraction():
    _require({"rope_theta": 10000000.0}, {"rope_theta": 10000000})
    for bad in (True, 1.1):
        with pytest.raises(ValueError, match="head"):
            _require({"head": bad}, {"head": 1})


def test_frontend_checks_config_and_names_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    Path("model.safetensors.index.json").touch()
    config = Path("config.json")
    config.write_text("[]")
    with pytest.raises(ValueError, match=r"config\.json"):
        load(Path())
    config.write_text('{"model_type": "qwen4_exp"}')
    Path("chat_template.jinja").write_text("{{ messages }}")
    ids = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<|endoftext|>": 248044,
        "<|image_pad|>": 248056,
        "<|video_pad|>": 248057,
    }
    with patch("frontend.model.from_json") as tokenizer:
        tokenizer.return_value.token_to_id.side_effect = ids.get
        assert load(Path()).name == tmp_path.name


def test_failed_sync_and_abandoned_staging_do_not_poison_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    shard = tmp_path / "shard"
    shard.write_bytes(b"x")
    stages: list[Path] = []

    def build(path: Path):
        stages.append(path)
        (path / "weight").write_bytes(b"x")

    with patch("os.fsync", side_effect=OSError("write failed")), pytest.raises(OSError, match="write failed"):
        cached_files((shard,), "layout", 1, build)
    abandoned = stages[0]
    assert not abandoned.exists()
    abandoned.mkdir()
    (abandoned / "weight").write_bytes(b"partial")
    other = abandoned.with_name("other.tmp-live")
    other.mkdir()
    with patch("os.fsync", wraps=os.fsync) as sync:
        ready = cached_files((shard,), "layout", 1, build)
        assert sync.call_count == 3  # data, staging directory, published directory's parent
    assert (ready / "weight").read_bytes() == b"x"
    assert not abandoned.exists()
    assert other.is_dir()


def test_prepare_aliases_and_tensor_only_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    shard = tmp_path / "weights.safetensors"
    shard.write_bytes(b"skipabcdefgh")
    path = tmp_path / "model.safetensors.index.json"
    path.touch()
    Path("alias").symlink_to(path)
    meta = tmp_path / "config.json"
    meta.touch()
    tensor = Tensor("mtp.fc_embedding.weight", "BF16", (2, 2), 0, 4, 8)
    index = Index((shard,), {tensor.name: shard.name}, 8)
    vision = Weight("image", (4,), Kind.BF16, lambda: [np.arange(4, dtype=np.uint16)])
    files = (shard, path, meta)
    source = Checkpoint(files, index, TensorTable(()), {}, (), {}, (vision,), (tensor,), shard_identity(files))
    config = replace(open_config(), draft_dir="alias", vision_path=path.name)

    with pytest.raises(ValueError, match="no embedded image encoder"):
        replace(source, image=()).prepare(config)
    with pytest.raises(ValueError, match="no embedded MTP"):
        replace(source, mtp=()).prepare(config)

    with patch("engine.models.qwen_checkpoint.from_gguf", return_value=source.table):
        native = source.prepare(config)
        packed = Path(native.draft_dir)
        assert read_shapes(packed) == {tensor.name: tensor.shape}
        assert (packed / tensor.name).read_bytes() == b"abcdefgh"
        assert from_gguf(Path(native.vision_path)).tensors[0].name == vision.name
        manifest = (packed / "mtp-manifest.json").read_bytes()
        entry = json.loads(manifest)[tensor.name]
        assert (entry["offset"], entry["bytes"]) == (0, tensor.nbytes)
        shard.write_bytes(b"skip12345678more")
        with pytest.raises(ValueError, match="changed since planning"):
            source.prepare(config)
        refreshed = replace(source, identity=shard_identity(files))
        repacked = Path(refreshed.prepare(config).draft_dir)
        assert (repacked / "mtp-manifest.json").read_bytes() != manifest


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

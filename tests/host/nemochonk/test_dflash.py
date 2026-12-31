"""Nano DFlash 2 discovery and planning from a sparse copy of the published tensor layout."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from engine.api.interface import PAGE_CELLS
from engine.memory_plan import GIB, PlanError, PlanOptions
from engine.models.nemochonk import setup
from engine.models.nemochonk.draft import DflashMemory, dflash_memory
from engine.models.nemochonk.memory import memory_plan, model_memory
from engine.models.nemochonk.placement import routing_profile
from engine.models.nemochonk.tensors import LAYER_PATTERN, FileTensor, TensorTable
from engine.models.shared.dflash import read_dflash_geometry


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    root = tmp_path / "dflash"
    root.mkdir()
    config = {
        "hidden_size": 3072,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 2048,
        "is_causal": True,
        "vocab_size": 262144,
        "num_target_layers": 72,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 999,
            "target_layer_ids": [5, 21, 39, 57, 72],
            "tap_mode": "readout",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    return root


def _weights(directory: Path, *, fault: str = "") -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, shape in read_dflash_geometry(directory).shapes().items():
        dtype = "BF16"
        end = offset + 2 * math.prod(shape)
        if name == "fc.weight":
            if fault == "missing":
                continue
            if fault == "shape":
                shape = shape[::-1]
            if fault == "dtype":
                dtype = "F16"
            if fault == "size":
                end -= 2
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(header).encode()
    with (directory / "model.safetensors").open("wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        f.truncate(8 + len(raw) + offset)


def test_selector(directory: Path) -> None:
    _weights(directory)
    plain = dflash_memory(directory, 2)
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config["dflash_config"].update(selector_rank=256, selector_top_k=32)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="candidate_selector"):
        dflash_memory(directory, 2)
    _weights(directory)
    selected = dflash_memory(directory, 2)
    assert selected.weights == plain.weights + 2 * 256 * 3072
    assert selected.host == 4 * 256 * (262144 + 16)
    assert selected.codebooks == 4 * 256 * 262144
    assert selected.resize is not None
    assert selected.resize(1).codebooks == selected.codebooks
    config["dflash_config"]["selector_rank"] = 128
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="candidate_selector"):
        dflash_memory(directory, 1)
    del config["dflash_config"]["selector_top_k"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="selector_top_k"):
        dflash_memory(directory, 1)


def test_explicit_mtp_paths(tmp_path: Path):
    shard = tmp_path / "shard.safetensors"
    shard.touch()
    index = tmp_path / "consolidated.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": {"a": shard.name}}))
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    opts = PlanOptions(cards=2)
    for model in (tmp_path, index, shard):
        for draft in (tmp_path, index, shard, alias / shard.name):
            with patch.object(setup, "read_table", side_effect=ValueError("reading MTP")) as read:
                with pytest.raises(PlanError, match="reading MTP"):
                    setup.open_config(model, opts, draft=draft)
                read.assert_called_once_with(model, draft=True)
        for other in (tmp_path.parent, tmp_path / "unlisted.safetensors"):
            with pytest.raises(PlanError, match="same checkpoint"):
                setup.open_config(model, opts, draft=other)


def test_gguf_draft_directory_error(tmp_path: Path):
    with pytest.raises(PlanError, match="GGUF file or a DFlash 2 directory"):
        setup.open_config(tmp_path / "nano.gguf", PlanOptions(), draft=tmp_path)


def test_discovery(directory: Path) -> None:
    model = directory.parent
    with patch.object(setup, "read_table") as table:
        assert setup.draft_dir(model, cards=1) == model
        assert setup.draft_dir(model, cards=2) == model
        assert table.call_count == 2
        table.assert_called_with(model, draft=True)
    with pytest.raises(PlanError, match=r"missing model\.safetensors"):
        setup.open_config(model, PlanOptions(), draft=directory)
    _weights(directory)
    with patch.object(setup, "read_table") as table:
        for path in (model, model / "consolidated.safetensors.index.json", model / "shard.safetensors"):
            for cards in (1, 2):
                assert setup.draft_dir(path, cards=cards) == directory
        table.assert_not_called()


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "size"])
def test_bad_tensor(directory: Path, fault: str) -> None:
    _weights(directory, fault=fault)
    with pytest.raises(ValueError, match=r"fc\.weight"):
        dflash_memory(directory, 1)


@pytest.mark.parametrize(
    ("key", "invalid"),
    [("hidden_size", 2048), ("is_causal", 1), ("tap_mode", "input"), ("target_layer_ids", [5, 21, 39, 57, 71])],
)
def test_bad_config(directory: Path, key: str, invalid: object) -> None:
    path = directory / "config.json"
    config = json.loads(path.read_text())
    (config if key in config else config["dflash_config"])[key] = invalid
    _weights(directory)
    path.write_text(json.dumps(config))
    with pytest.raises(PlanError, match=key):
        setup.open_config(directory.parent, PlanOptions(), draft=directory)


@pytest.mark.parametrize(("cards", "weights"), [(1, 849_990_656), (2, 496_096_256)])
def test_plan(directory: Path, cards: int, weights: int) -> None:
    _weights(directory)
    ring = 10_813_440 // cards
    drafter = dflash_memory(directory, cards)
    assert drafter == DflashMemory(weights, ring, 30_720, 32 << 20)
    model = directory.parent
    table = TensorTable(
        shard_paths=(model / "shard.safetensors",),
        tensors=(
            FileTensor("tok_embeddings.weight", "BF16", (262144, 3072), 0, 0, 262144 * 3072 * 2, "text", -1, True),
        ),
        params={
            "vocab_size": 262144,
            "hybrid_layer_pattern": LAYER_PATTERN,
            "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_latent_dim": 768, "expert_hidden_dim": 4096},
            "max_position_embeddings": 1048576,
            "head_dim": 256,
            "dsa": {"head_dim": 128},
            "gdp": {
                "n_qk_heads": 24,
                "qk_head_dim": 128,
                "n_v_heads": 24,
                "v_head_dim": 64,
                "num_householder": 3,
                "conv_kernel_size": 4,
            },
        },
    )
    opts = PlanOptions(cards=cards, usable_vram=24 * GIB, slots=2, context=4096)
    with (
        patch.object(setup, "read_table", return_value=table) as read,
        patch("engine.models.nemochonk.memory._expert_sizes", return_value=(3_342_336, 3_342_336 + 4 * 4096)),
    ):
        cfg, plan = setup.open_config(model, opts, draft=directory)
        read.assert_called_once_with(model, draft=False)
        read.reset_mock()
        gguf = model / "Nano.gguf"
        assert setup.draft_dir(gguf, cards=cards) == directory
        external, _ = setup.open_config(gguf, opts, draft=directory)
        read.assert_called_once_with(gguf, draft=False)
        assert external.draft_dir == str(directory)
        assert not external.private_prefix_tail
        memory = model_memory(table, cards, dflash=drafter)
        assert memory.without_draft == model_memory(table, cards)
        mtp = replace(table.tensors[0], name="mtp_linear.weight")
        with pytest.raises(ValueError, match="both"):
            model_memory(replace(table, tensors=(mtp,)), cards, dflash=drafter)
    assert cfg.draft_dir == str(directory)
    assert not cfg.private_prefix_tail
    assert plan.tiers is not None
    broken = replace(plan.tiers, arena=(513, *plan.tiers.arena[1:]))
    with pytest.raises(ValueError, match="tier capacities"):
        routing_profile(replace(plan, tiers=broken), table)
    with pytest.raises(ValueError, match="tier plan"):
        routing_profile(replace(plan, tiers=None), table)
    if cards == 2:
        with pytest.raises(ValueError, match="split table"):
            routing_profile(plan)
        invalid = replace(table.tensors[0], offset=-1)
        with pytest.raises(ValueError, match="invalid Nano split"):
            routing_profile(plan, replace(table, tensors=(invalid,)))
    assert plan.draft_per_card == weights
    assert plan.checkpoint_bytes == opts.checkpoints * (28_409_856 + 4)
    state = 28_409_856 // cards
    assert plan.reserve_per_card == opts.slots * (state + ring) + plan.pages * PAGE_CELLS * (8192 + 2048 // cards)
    assert plan.working_per_card == memory.working_per_card + 8 * state + 30_720 * cfg.prompt_chunk + (32 << 20)
    warmed = memory_plan(memory, replace(opts, working_per_card=plan.working_per_card))
    assert warmed.working_per_card == plan.working_per_card
    short = memory_plan(memory, opts, prompt_chunk=1)
    assert plan.working_per_card - short.working_per_card == (cfg.prompt_chunk - 16) * 30_720


def test_shorter_drafter_and_wider_attention(directory: Path) -> None:
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config.update(
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=256,
        intermediate_size=5120,
        sliding_window=4097,
    )
    config["dflash_config"].update(target_layer_ids=[21, 72], conv_group_size=32)
    path.write_text(json.dumps(config))
    _weights(directory)
    draft = dflash_memory(directory, cards=2)
    assert draft.capture_row == 2 * 2 * 3072
    assert draft.ring == 2 * 2 * (33 * 128) * 2 * 256 * 2
    assert draft.working(1024) - draft.working(512) == 512 * draft.capture_row


def test_noncausal_readout_and_reduced_vocabulary(directory: Path):
    cfg = directory / "config.json"
    data = json.loads(cfg.read_bytes())
    data["is_causal"] = False
    data["dflash_config"].update(block_size=8, mask_token_id=123)
    cfg.write_text(json.dumps(data))
    _weights(directory)
    baseline = dflash_memory(directory, 2)
    mapping = directory / "draft-vocab.u32"
    mapping.write_bytes(bytes.fromhex("01000000 ffff0300"))
    assert dflash_memory(directory, 2) == replace(baseline, weights=baseline.weights + 8, host=baseline.host + 8)
    for malformed in ("", "01", "01000000 01000000", "00000400"):
        mapping.write_bytes(bytes.fromhex(malformed))
        with pytest.raises(ValueError, match=r"draft-vocab\.u32"):
            dflash_memory(directory, 1)

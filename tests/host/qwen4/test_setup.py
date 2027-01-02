"""Qwen4 has a separate planner despite sharing the Flash-Next GGUF architecture."""

import json
import math
import os
import struct
from dataclasses import replace
from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.memory_plan import PlanError
from engine.models import ModelSetup
from engine.models.qwen4 import setup
from engine.models.qwen4.tensors import table_of
from engine.models.qwen4exp.draft import COMMITTED, draft_per_card, read_gguf_mtp
from engine.models.qwen4exp.tensors import FileTensor, TensorTable
from engine.models.qwen_family import file_table, read_draft_shapes
from engine.models.select import Source, file_family, source
from engine.models.shared.dflash import read_dflash_geometry
from engine.process import architecture, model_module
from tests.helpers import plan_options


def write_width(path: Path, width: int | float):
    writer = gguf.GGUFWriter(path, "qwen4exp")
    if isinstance(width, int):
        writer.add_embedding_length(width)
    else:
        writer.add_float32("qwen4exp.embedding_length", width)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize(
    ("width", "expected"), [(2048, "qwen4"), (2048.0, None), (2560, "qwen4exp"), (1536, "qwen4exp")]
)
def test_shared_architecture_dispatches_by_width(tmp_path: Path, width: int | float, expected: str | None):
    path = tmp_path / "model.gguf"
    write_width(path, width)
    if expected is None:
        with pytest.raises(ValueError, match="not an integer"):
            architecture(path)
        with pytest.raises(ValueError, match="not an integer"):
            file_family(path, "qwen4exp", tmp_path / "cache")
        return
    assert architecture(path) == file_family(path, "qwen4exp", tmp_path / "cache") == expected
    with pytest.raises(SystemExit, match="disagrees with the file"):
        file_family(path, "wrong")
    if expected != "qwen4":
        with pytest.raises(SystemExit, match="disagrees with the file"):
            file_family(path, "qwen4")


def test_shard_identity(tmp_path: Path):
    first = tmp_path / "model-00001-of-00002.gguf"
    write_width(first, 2048)
    assert source(tmp_path / "model-00002-of-00002.gguf") == source(first) == Source("gguf", first, "qwen4")


@pytest.mark.parametrize("replace_file", [True, False])
def test_hinted_restart_rechecks_a_changed_shard_with_the_same_size_and_mtime(tmp_path: Path, replace_file: bool):
    model, other, cache = (tmp_path / name for name in ("model.gguf", "other.gguf", "cache"))
    write_width(model, 2560)
    assert file_family(model, "qwen4exp", cache) == "qwen4exp"
    before = model.stat()
    write_width(other, 2048)
    if replace_file:
        other.replace(model)
    else:
        model.write_bytes(other.read_bytes())
    os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = model.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert (after.st_ino != before.st_ino) is replace_file

    file_table.cache_clear()  # A restarted engine retains only the on-disk table.
    assert file_family(model, "qwen4exp", cache) == "qwen4"


@pytest.mark.parametrize("cards", range(1, 9))
def test_qwen4_plan_counts_only_the_backbone(cards: int):
    found: ModelSetup = setup
    assert model_module("qwen4") is found
    cfg, plan = setup.open_config(None, plan_options(cards=cards, context=4096, slots=1))
    table = table_of(None, None)
    assert table.field("qwen4exp.block_count") == 41
    assert table.field("qwen4exp.nextn_predict_layers") == 1
    assert (plan.cards, plan.layers, plan.experts_total) == (cards, 40, 40 * 256)
    assert cfg.max_cards == cards
    assert len(plan.card_free) == cards
    assert not cfg.draft_dir
    assert not cfg.tensors
    assert plan.draft_per_card == 0


def test_replan_uses_the_open_table_and_preserves_indivisible_blocks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    small = (12 << 30) - (8 << 20)
    opts = plan_options(cards=2, card_vram=(24 << 30, small), usable_vram=small, slots=2, context=8192)
    config, plan = setup.open_config(None, opts)
    a, b = plan.ranks
    assert a.ff == b.ff == 256  # One down-projection block each.
    assert a.keys > b.keys  # The head alone cannot buy a full bank across both VM page boundaries.
    assert a.vocab > b.vocab
    assert config.replan

    def unexpected(*args: object) -> None:
        pytest.fail(f"tried to reopen a model: {args}")

    monkeypatch.setattr(setup, "table_of", unexpected)
    reverse = config.replan(replace(opts, card_vram=opts.card_vram[::-1]))
    assert reverse.ranks == (b, a)
    assert reverse.experts_cached == plan.experts_cached
    assert plan.experts_cached > config.replan(opts.placed(equal=True)).experts_cached
    assert not config.replan(replace(opts, cards=1, card_vram=(24 << 30,), usable_vram=24 << 30)).ranks


def test_output_cut_keeps_recurrent_work_even_if_it_already_buys_experts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    opts = plan_options(cards=2, card_vram=(24 << 30, 12 << 30), usable_vram=12 << 30, slots=1, context=8192)
    config, plan = setup.open_config(None, opts)
    a, b = plan.ranks
    assert a.ff == b.ff == 256
    assert a.keys == b.keys == 8
    assert a.vocab > b.vocab
    assert config.replan
    assert plan.experts_cached > config.replan(opts.placed(equal=True)).experts_cached


def test_native_context_uses_all_four_cards():
    def cached(cards: int) -> int:
        memory = 16 << 30
        options = plan_options(
            cards=cards,
            context=1 << 20,
            slots=2,
            usable_vram=memory,
            card_vram=(memory,) * cards,
            host_memory=256 << 30,
        )
        cfg, plan = setup.open_config(None, options)
        assert cfg.pages == plan.pages == (1 << 19)
        return plan.experts_cached

    assert cached(2) < cached(3) < cached(4)


def test_group_width_controls_ple_and_page_alignment(monkeypatch: pytest.MonkeyPatch):
    options = plan_options(cards=3, context=131072, slots=1, checkpoints=1, kv_tokens=131073)
    monkeypatch.setenv("ENGINE_GROUPS", "1,1,1")
    single, a = setup.open_config(None, options)
    monkeypatch.setenv("ENGINE_GROUPS", "2,1")
    pair, b = setup.open_config(None, options)
    assert single.pages == pair.pages == 32769
    assert a.streamed_kv_bytes * 32770 == b.streamed_kv_bytes * 32769
    assert b.checkpoint_bytes - a.checkpoint_bytes == 294_912
    monkeypatch.setenv("ENGINE_GROUPS", "2")
    with pytest.raises(ValueError, match="ENGINE_GROUPS"):
        setup.open_config(None, options)


@pytest.mark.parametrize("cards", [1, 2])
def test_checkpoint_copies_ple_history_from_each_card(cards: int):
    _, plan = setup.open_config(None, plan_options(cards=cards, context=4096, checkpoints=2))
    assert plan.checkpoint_bytes == 2 * (65_863_680 + cards * 294_912)


def test_resident_qwen4_pool_without_a_drafter_fits_the_host():
    options = plan_options(cards=2, context=4096, checkpoints=0, ram_max=int(3.05 * 2**30))
    _, plan = setup.open_config(None, options)
    assert plan.streamed_kv_bytes == 0


@pytest.mark.parametrize(("slots", "pool", "cells"), [(1, 0, 262_144), (4, 524_288, 131_072), (3, 262_145, 87_384)])
def test_spare_vram_covers_the_aligned_pool(slots: int, pool: int, cells: int):
    options = plan_options(cards=2, slots=slots, context=262_144, kv_tokens=pool, usable_vram=48 * 2**30)
    cfg, mp = setup.open_config(None, options)
    assert cfg.kv_resident_cells == mp.kv_resident_cells == 0
    assert (mp.pages + 1) // 2 * 8 <= slots * cells
    assert mp.streamed_kv_bytes == 0
    assert mp.experts_cached == mp.experts_total


@pytest.mark.parametrize(("slots", "pool"), [(1, 262_144), (4, 524_288), (4, 524_296)])
@pytest.mark.parametrize("cached_delta", [None, -128 * 2**20, 128 * 2**20])
def test_residency_never_displaces_an_expert_on_the_smaller_card(slots: int, pool: int, cached_delta: int | None):
    large = 48 * 2**30
    opts = plan_options(cards=2, slots=slots, context=262_144, kv_tokens=pool, usable_vram=large)
    _, full = setup.open_config(None, opts)
    assert full.kv_resident_cells == 0
    assert full.pages * 4 == pool
    # The Q4 table's 40 layers need 116, 141 or 125 two-MiB blocks per rank, not one packed allocation.
    experts = (16 * 116 + 16 * 141 + 8 * 125) * 2**21
    packed = full.experts_total * (full.expert_bytes // 2)
    assert experts - packed == 24 * 2**20
    other = large - full.free_per_card
    block = 2**21
    kv_padding = -(pool * (10_880 // 2)) % block
    minimum = other + experts + kv_padding + (cached_delta or 0)
    cached = None if cached_delta is None else full.working_per_card + cached_delta
    for cap, resident in [(other + packed + (cached_delta or 0), False), (minimum - 1, False), (minimum, True)]:
        options = replace(opts, card_vram=(large, cap), working_per_card=cached)
        # An equal split has to stream KV below the exact per-bank boundary.
        cfg, mp = setup.open_config(None, options.placed(equal=True))
        assert cfg.kv_resident_cells == (0 if resident else 32_768)
        assert mp.experts_cached == mp.experts_total
        assert mp.streamed_kv_bytes == (0 if resident else pool * 10_880)

        # Moving recurrent and output rows can keep both the experts and KV resident.
        cfg, mp = setup.open_config(None, options)
        assert cfg.kv_resident_cells == 0
        assert mp.experts_cached == mp.experts_total
        assert mp.streamed_kv_bytes == 0
        assert bool(mp.ranks) is not resident


def test_qwen4_streamed_pool_backs_every_card_aligned_page(tmp_path: Path):
    (tmp_path / "mtp-manifest.json").symlink_to(COMMITTED / "mtp-Qwen4-35B-A3B.json")
    options = plan_options(cards=2, context=32_768, kv_tokens=32_769, kv_resident=32_768)
    _, plan = setup.open_config(None, options, draft=tmp_path)
    assert plan.streamed_kv_bytes == 8194 * 4 * 10_880


@pytest.mark.parametrize(
    ("cards", "plain", "mtp", "weight_delta"),
    [(1, 3.56, 4.62, -3_457_024), (2, 2.88, 3.41, 250_093_568)],
)
def test_first_load_matches_the_core_fit(tmp_path: Path, cards: int, plain: float, mtp: float, weight_delta: int):
    (tmp_path / "mtp-manifest.json").symlink_to(COMMITTED / "mtp-Qwen4-35B-A3B.json")
    options = plan_options(cards=cards, slots=4, context=262144, kv_tokens=524288, host_memory=2**38)
    # These loads held FP16 K and V separately from the larger score buffer.
    separate_kv = options.context * 2048 // cards
    for draft, gib in ((None, plain), (tmp_path, mtp)):
        _, plan = setup.open_config(None, options, draft=draft)
        assert (plan.working_per_card + separate_kv + weight_delta) / 2**30 == pytest.approx(gib, abs=0.03)


def test_qwen4_plan_refuses_the_flash_next_mtp_router():
    with pytest.raises(ValueError, match="MTP needs a router of embedding width 2048"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=COMMITTED)


def test_qwen4_plan_refuses_the_flash_next_dflash_width(tmp_path: Path):
    header = json.dumps(
        {"layers.0.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [512, 2560], "data_offsets": [0, 0]}}
    ).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 2560}))
    with pytest.raises(PlanError, match=r"hidden_size 2560 .* Qwen4.*2048"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=tmp_path)


@pytest.mark.parametrize("cards", [1, 2])
@pytest.mark.parametrize("count", [8, 256, 383, 513])
def test_qwen4_plan_sizes_the_raw_mtp_head(tmp_path: Path, cards: int, count: int):
    # The planning manifest needs no weight payloads. Check router rows, packed expert slots and split projections.
    mlp, attn = "mtp.layers.0.mlp.", "mtp.layers.0.self_attn."
    shapes = {
        mlp + "gate.weight": [count, 2048],
        mlp + "experts.gate_up_proj": [count, 1024, 2048],
        mlp + "experts.down_proj": [count, 2048, 512],
        mlp + "shared_expert.gate_proj.weight": [512, 2048],
        attn + "k_proj.weight": [512, 2048],
        attn + "v_proj.weight": [512, 2048],
    }
    mtp = tmp_path / "mtp"
    mtp.mkdir()
    manifest = {k: {"dtype": "BF16", "shape": v} for k, v in shapes.items()}
    (mtp / "mtp-manifest.json").write_text(json.dumps({"source": "checkpoint", **manifest}))
    directory = setup.draft_dir(tmp_path / "model.gguf")
    assert directory == mtp
    cfg, plan = setup.open_config(None, plan_options(cards=cards, context=4096, slots=1), draft=directory)
    assert cfg.draft_dir == str(mtp)
    packed_matrix = 2048 * (512 // cards) // 32 * 18
    assert plan.draft_per_card == count * (2048 * 2 + 3 * packed_matrix + 4) + 3 * 512 * 2048 * 2 // cards


@pytest.mark.parametrize("cards", [1, 2])
def test_dflash_layers_add_split_fp16_rings(tmp_path: Path, cards: int):
    options = plan_options(cards=cards, context=4096, slots=2)

    def working(layers: int, window: int) -> int:
        config = {
            "hidden_size": 2048,
            "num_hidden_layers": layers,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "intermediate_size": 4096,
            "sliding_window": window,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000},
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 1,
                "target_layer_ids": list(range(layers)),
            },
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        shape = read_dflash_geometry(tmp_path)
        sizes: dict[str, object] = {}
        offset = 0
        for name, dims in shape.shapes().items():
            end = offset + 2 * math.prod(dims)
            sizes[name] = {"dtype": "BF16", "shape": dims, "data_offsets": [offset, end]}
            offset = end
        header = json.dumps(sizes).encode()
        with (tmp_path / "model.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(header)) + header)
            f.truncate(8 + len(header) + offset)
        _, mp = setup.open_config(None, options, draft=tmp_path)
        return mp.working_per_card - shape.step_bytes(cards)

    assert working(5, 2048) - working(4, 2048) == 2 * 2080 * 2 * (256 // cards) * 2
    assert working(2, 4096) - working(2, 2048) == 2 * 2 * 2048 * 2 * (256 // cards) * 2


def _write_embedded_mtp_gguf(path: Path, *, with_tensors: bool = True) -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_embedding_length(2048)
    writer.add_block_count(3)
    writer.add_nextn_predict_layers(1)
    writer.add_tensor("output.weight", np.zeros((4, 4), dtype=np.float32))
    writer.add_tensor("blk.0.ssm_a", np.zeros(4, dtype=np.float32))
    writer.add_tensor("blk.1.attn_k.weight", np.zeros((4, 4), dtype=np.float32))
    if with_tensors:
        writer.add_tensor("blk.2.nextn.eh_proj.weight", np.zeros((4, 8), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_draft_dir_prefers_dflash_then_embedded_gguf_mtp_then_mtp_dir(tmp_path: Path):
    model = tmp_path / "model.gguf"
    _write_embedded_mtp_gguf(model, with_tensors=True)
    file_table.cache_clear()
    assert setup.draft_dir(model) == model

    mtp = tmp_path / "mtp"
    mtp.mkdir()
    (mtp / "mtp-manifest.json").write_text("{}")
    assert setup.draft_dir(model) == model

    dflash = tmp_path / "dflash"
    dflash.mkdir()
    (dflash / "model.safetensors").write_bytes(b"")
    (dflash / "config.json").write_text("{}")
    assert setup.draft_dir(model) == dflash


def test_draft_dir_falls_back_to_mtp_when_nextn_tensors_are_absent(tmp_path: Path):
    model = tmp_path / "model.gguf"
    _write_embedded_mtp_gguf(model, with_tensors=False)
    mtp = tmp_path / "mtp"
    mtp.mkdir()
    (mtp / "mtp-manifest.json").write_text("{}")
    file_table.cache_clear()
    assert setup.draft_dir(model) == mtp


@pytest.mark.parametrize("cards", [1, 2])
def test_read_gguf_mtp_sizes_quantised_experts(cards: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    e, hc, lr, heads, kv, d, experts, ff = 2048, 4, 256, 16, 2, 256, 256, 512
    h = hc * e
    gate_bytes = experts * e * ff // 256 * 144  # Q4_K (type 12)
    down_bytes = experts * e * ff // 32 * 24  # Q5_1 (type 7)

    def ft(name: str, shape: tuple[int, ...], ggml_type: int = 0, nbytes: int = 0) -> FileTensor:
        return FileTensor(f"blk.40.{name}", "F32", ggml_type, shape, nbytes, 1, 0)

    table = TensorTable(
        (
            ft("nextn.enorm.weight", (e,)),
            ft("nextn.hnorm.weight", (h,)),
            ft("nextn.eh_proj.weight", (2 * e, e), 8),
            ft("nextn.hc_head_norm.weight", (h,)),
            ft("nextn.hc_head_down.weight", (h, lr), 8),
            ft("nextn.hc_head_up.weight", (lr, h), 8),
            ft("hc_attn_norm.weight", (h,)),
            ft("hc_attn_down_inject.weight", (h, lr + hc), 8),
            ft("hc_attn_up.weight", (lr, h), 8),
            ft("hc_ffn_norm.weight", (h,)),
            ft("hc_ffn_down_inject.weight", (h, lr + hc), 8),
            ft("hc_ffn_up.weight", (lr, h), 8),
            ft("attn_q.weight", (e, 2 * heads * d), 14),
            ft("attn_k.weight", (e, kv * d), 14),
            ft("attn_v.weight", (e, kv * d), 14),
            ft("attn_output.weight", (heads * d, e), 14),
            ft("attn_q_norm.weight", (d,)),
            ft("attn_k_norm.weight", (d,)),
            ft("ffn_gate_inp.weight", (e, experts), 0),
            ft("ffn_gate_inp_shexp.weight", (e,), 0),
            ft("ffn_gate_shexp.weight", (e, ff), 8),
            ft("ffn_up_shexp.weight", (e, ff), 8),
            ft("ffn_down_shexp.weight", (ff, e), 8),
            ft("ffn_gate_exps.weight", (e, ff, experts), 12, gate_bytes),
            ft("ffn_up_exps.weight", (e, ff, experts), 12, gate_bytes),
            ft("ffn_down_exps.weight", (ff, e, experts), 7, down_bytes),
        ),
        fields={
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 41,
            "qwen4exp.nextn_predict_layers": 1,
        },
    )
    shapes, expert_bytes = read_gguf_mtp(table)
    model = tmp_path / "model.gguf"
    model.touch()
    other = tmp_path / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
    other.touch()
    decoder = replace(table_of(None, None), shard_paths=(model,))
    tables = {model: decoder, other: table}

    def read_table(path: Path, cache: Path | None) -> TensorTable:
        return tables[path]

    monkeypatch.setattr("engine.models.qwen_family.file_table", read_table)
    assert setup.draft_dir(model) == other
    assert read_draft_shapes(other, model) == (shapes, expert_bytes)
    local = replace(
        table,
        tensors=tuple(replace(t, name=t.name.replace("blk.40.", "blk.0.")) for t in table.tensors),
        fields={**table.fields, "qwen4exp.block_count": 1},
    )
    assert read_gguf_mtp(local, target=decoder) == (shapes, expert_bytes)
    bad = replace(local, fields={**local.fields, "qwen4exp.embedding_length": 2560})
    with pytest.raises(ValueError, match="embedding_length"):
        read_gguf_mtp(bad, target=decoder)
    with pytest.raises(ValueError, match="another decoder"):
        read_gguf_mtp(replace(table, tensors=table.tensors + local.tensors), target=decoder)
    assert shapes["mtp.layers.0.mlp.gate.weight"] == (experts, e)
    assert expert_bytes == (gate_bytes // experts, down_bytes // experts)
    g_card = (gate_bytes // experts // cards + 255) // 256 * 256
    d_card = (down_bytes // experts // cards + 255) // 256 * 256
    total = draft_per_card(shapes, cards, mtp_expert_bytes=expert_bytes)
    raw_total = draft_per_card(shapes, cards)
    iq4_card = (e * (ff // cards) // 32 * 18 + 255) // 256 * 256
    assert total - raw_total == experts * ((2 * g_card + d_card) - 3 * iq4_card)


def test_open_config_refuses_other_file_as_draft(tmp_path: Path):
    other = tmp_path / "other.gguf"
    other.write_bytes(b"")
    with pytest.raises(ValueError, match="not a drafter directory"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=other)


def test_companion_search_and_ambiguous_heads(tmp_path: Path):
    model = tmp_path / "model.gguf"
    _write_embedded_mtp_gguf(model, with_tensors=False)
    folder = tmp_path / "MTP"
    folder.mkdir()
    first = folder / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
    first.touch()
    assert setup.draft_dir(model) == first
    (folder / "mtp-other.gguf").touch()
    assert setup.draft_dir(model) is None
    (tmp_path / "mtp-other.gguf").touch()
    exact = tmp_path / "mtp-model.gguf"
    exact.touch()
    assert setup.draft_dir(model) == exact
    embedded = tmp_path / "embedded.gguf"
    _write_embedded_mtp_gguf(embedded)
    assert setup.draft_dir(embedded) == embedded

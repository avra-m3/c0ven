"""Check Nano's text plan against the pinned inventory and the checkpoint's physical spans."""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest

import protocol
from engine import process
from engine.api.abi import MAX_CARDS
from engine.api.interface import PAGE_CELLS, OpenConfig, SplitKind
from engine.api.mock import MockEngine
from engine.host import Card, Host
from engine.memory_plan import GIB, MemoryPlan, PlanError, PlanOptions, plan
from engine.models.nemochonk.memory import memory_plan, model_memory
from engine.models.nemochonk.setup import draft_dir, open_config, vision_file
from engine.models.nemochonk.split import card_slice
from engine.models.nemochonk.tensors import LAYER_PATTERN, read_table, recognize
from engine.models.select import Source, source
from engine.process import architecture, model_module
from tools import plan as tools_plan

pytestmark = pytest.mark.model

_INVENTORY = Path(__file__).resolve().parents[3] / "docs/model/nemochonk_inventory.tsv"
_INDEX = "consolidated.safetensors.index.json"


class _Entry(NamedTuple):
    dtype: str
    shape: tuple[int, ...]
    shard: int
    offset: int
    nbytes: int
    role: str
    layer: int
    loaded: bool


@pytest.fixture(scope="module")
def nano() -> Path:
    root = os.environ.get("FLASH_NANO_DIR")
    if not root:
        pytest.skip("set FLASH_NANO_DIR to the Nano checkpoint directory")
    return Path(root).resolve()


@pytest.fixture(scope="module")
def shards(nano: Path) -> tuple[Path, ...]:
    with _INVENTORY.open() as f:
        names = {row["shard"] for row in csv.DictReader(f, delimiter="\t")}
    return tuple(nano / name for name in sorted(names))


@pytest.fixture(scope="module")
def inventory(shards: tuple[Path, ...]) -> dict[str, _Entry]:
    headers: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for shard, path in enumerate(shards):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            headers[path.name] = shard, 8 + length, json.loads(f.read(length))

    expected: dict[str, _Entry] = {}
    with _INVENTORY.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            name, dtype, role = row["name"], row["dtype"], row["role"]
            shape = tuple(json.loads(row["shape"]))
            shard, base, header = headers[row["shard"]]
            record = header.pop(name)
            assert (record["dtype"], tuple(record["shape"])) == (dtype, shape), name
            start, end = record["data_offsets"]
            size = math.prod(shape) * {"U8": 1, "BF16": 2, "F32": 4}[dtype]
            assert end - start == size, name
            layer = int(name.split(".")[1]) if name.startswith("layers.") else -1
            loaded = role.startswith("text.") and role != "text.fp8.qscale_weight"
            assert name not in expected
            expected[name] = _Entry(dtype, shape, shard, base + start, size, role, layer, loaded)
    for _, _, header in headers.values():
        assert header.keys() <= {"__metadata__"}
    return expected


def test_file_table(nano: Path, shards: tuple[Path, ...], inventory: dict[str, _Entry]):
    table = read_table(nano)
    assert table.shard_paths == shards
    assert table.params == json.loads((nano / "params.json").read_bytes())
    assert type(table.tensors) is tuple
    actual = {t.name: t for t in table.tensors}
    assert len(actual) == len(table.tensors) == len(inventory) == 60_861
    print("inventory", len(actual), "loaded", sum(t.loaded for t in table.tensors))
    for name, entry in inventory.items():
        t = actual[name]
        assert (t.dtype, t.shape, t.shard, t.offset, t.nbytes, t.role, t.layer, t.loaded) == entry, name
        if entry.role.endswith(".mxfp4.weight"):
            scale = actual[name + "_scale"]
            rows, packed = t.shape
            assert packed % 16 == 0
            assert scale.shape == (rows, packed // 16), name
        elif entry.role.endswith(".fp8.qscale_weight"):
            weight = actual[name.removesuffix("qscale_weight") + "weight"]
            rows, columns = weight.shape
            assert t.shape == (rows, columns // 32), name


def test_architecture(nano: Path, shards: tuple[Path, ...]):
    for path in (nano, nano / _INDEX, *shards):
        assert source(path) == Source("indexed", nano / _INDEX, "nemochonk")
        assert architecture(path) == "nemochonk", path
        assert architecture(path, "nemochonk") == "nemochonk"
        with pytest.raises(SystemExit, match="--arch 'qwen4' disagrees"):
            architecture(path, "qwen4")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("nope", "rope"),
        ("vocab_size", 131073),
        ("hidden_dim", 8064),
        ("dim", 2048),
        ("hybrid_layer_pattern", "M*EM"),
        ("hybrid_layer_pattern", LAYER_PATTERN.replace("M-M-", "MM--", 1)),
        ("dsa.norm_eps", 2e-6),
        ("dsa.topk", 4096),
        ("dsa.fp8_indexer", 1),
        ("mtp.dsa.fp8_kv_cache", "false"),
        ("dsa.sharing", None),
        ("residual.wide_residual.retention.max_forget", 0.2),
        ("moe.num_expert_groups", 2),
        ("mtp.dsa.norm_eps", 2e-6),
        ("mtp.dsa.topk", 4096),
        ("mtp.nope", "rope"),
        ("mtp.dsa.rope_head_dim", 64),
    ],
)
def test_unsupported_parameter(nano: Path, shards: tuple[Path, ...], tmp_path: Path, key: str, value: object):
    for path in (nano / _INDEX, *shards):
        (tmp_path / path.name).symlink_to(path)
    params = json.loads((nano / "params.json").read_bytes())
    section = params
    *parents, field = key.split(".")
    for parent in parents:
        section = section[parent]
    section[field] = value
    (tmp_path / "params.json").write_text(json.dumps(params))

    draft = key.startswith("mtp.")
    with pytest.raises(ValueError, match="unsupported Nano parameter") as exc:
        read_table(tmp_path, draft=draft)
    assert str(exc.value) == f"unsupported Nano parameter: {key}"
    assert draft_dir(tmp_path, cards=2) is None
    assert recognize(tmp_path) == draft  # An incompatible draft still allows text-only inference.


def test_variant_headers(nano: Path, shards: tuple[Path, ...], tmp_path: Path):
    for path in (nano / _INDEX, *shards):
        (tmp_path / path.name).symlink_to(path)
    params = json.loads((nano / "params.json").read_bytes())
    params.update(hidden_dim=8192, vocab_size=131072)
    pattern = params["hybrid_layer_pattern"].replace("*EME", "ME*E", 1)
    params["hybrid_layer_pattern"] = pattern
    params["dsa"]["sharing"] = ",".join("full" if tag == "*" else "off" for tag in pattern)
    (tmp_path / "params.json").write_text(json.dumps(params))
    assert recognize(tmp_path)
    with pytest.raises(ValueError, match=r"tok_embeddings\.weight"):
        read_table(tmp_path)


def test_plan_tool(nano: Path, capsys: pytest.CaptureFixture[str]):
    assert tools_plan.main(["--model", str(nano)]) == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "host headroom 5,368,709,120 B (5.00 GiB)" in output
    assert "shared KV pool per card 339,738,624 B (0.32 GiB)" in output


def test_draft_load_plan(nano: Path, inventory: dict[str, _Entry]):
    with patch("engine.models.nemochonk.setup.find_dflash_dir", return_value=None):
        assert draft_dir(nano, cards=1) == nano
        assert draft_dir(nano, cards=2) == nano
    table = read_table(nano, draft=True)
    draft = [t for t in table.tensors if t.name.startswith("mtp_")]
    assert len(draft) == 2081
    assert sum(t.nbytes for t in draft) == 1_878_470_656
    for t in draft:
        e = inventory[t.name]
        assert (t.dtype, t.shape, t.shard, t.offset, t.nbytes, t.role) == e[:6]
        assert t.loaded == (not t.name.endswith(".qscale_weight"))
        if t.name == "mtp_linear.weight":
            a, b = (card_slice(t, i, 2) for i in range(2))
            assert (a.rows, a.row_bytes, a.stride, b.offset - a.offset) == (3072, 6144, 12288, 6144)
    solo = model_memory(table, 1)
    assert solo.draft_per_card > 1_878_470_656
    assert solo.card_kv_cell == (9 * (1024 + 256),)
    memory = model_memory(table, 2)
    packed_head = (262_144 // 2) * (3072 // 32) * 17
    assert memory.draft_per_card == 944_582_656 + packed_head
    assert memory.weights_per_card == 5_203_248_384
    assert memory.prompt_staging_per_card == 10 * 3_342_336 // 2
    assert memory.checkpoint_bytes == 28_409_856 + 6144 + 4
    full = PlanOptions(cards=2, usable_vram=24 * GIB)
    implicit = memory_plan(memory, full)
    explicit = memory_plan(memory, replace(full, context=1_048_576))
    assert implicit.experts_cached == explicit.experts_cached
    assert implicit == explicit
    with pytest.raises(PlanError, match="smaller than one context"):
        memory_plan(memory, replace(full, kv_tokens=4096))
    for slots, tokens, pages in ((1, 0, 514), (3, 2053, 514), (3, 0, 1542)):
        opts = PlanOptions(slots=slots, kv_tokens=tokens, cards=2, context=2052, usable_vram=24 * GIB)
        mp = memory_plan(memory, opts)
        assert mp.pages == pages
        assert mp.reserve_per_card == slots * 14_204_928 + pages * PAGE_CELLS * 9 * (1024 + 128)
        assert mp.working_per_card >= memory.working_per_card + 8 * 14_204_928
        warmed = memory_plan(memory, replace(opts, working_per_card=mp.working_per_card))
        assert warmed.tiers == mp.tiers
        assert warmed.working_per_card == mp.working_per_card
        assert memory_plan(memory, opts, prompt_chunk=2369).working_per_card == mp.working_per_card + 8 * 6144
        assert mp.experts_total == 28 * 512
        assert mp.experts_cached == mp.free_per_card // (memory.expert_bytes // 2)
        assert mp.free_per_card == (
            24 * GIB
            - memory.weights_per_card
            - memory.draft_per_card
            - mp.reserve_per_card
            - mp.working_per_card
            - memory.prompt_staging_per_card
        )
    with pytest.raises(PlanError, match="text-only"):
        memory_plan(memory, replace(opts, draft=False))
    config, text = open_config(nano, opts)
    assert not text.options.draft
    assert not text.draft_per_card
    assert not config.draft_dir
    assert text.experts_cached > mp.experts_cached
    assert b"mtp_" not in config.routing_profile
    enabled, planned = open_config(nano, opts, draft=nano)
    assert enabled.prompt_chunk == 2048
    assert planned == memory_plan(memory, opts, prompt_chunk=2048)
    assert enabled.private_prefix_tail
    assert Path(enabled.draft_dir) == nano
    default, plan = open_config(nano, replace(opts, slots=1, context=0, kv_tokens=0), draft=nano)
    assert default.max_context == plan.options.context == memory.trained_context
    assert default.prompt_chunk == 2368
    assert b"mtp_linear.weight " in enabled.routing_profile
    assert {t.name for t in enabled.tensors} == {t.name for t in config.tensors} | {
        t.name for t in draft if not t.name.endswith(".qscale_weight")
    }
    with pytest.raises(PlanError, match="same checkpoint"):
        open_config(nano, opts, draft=nano.parent)
    one, single = open_config(nano, replace(opts, cards=1), draft=nano)
    assert one.private_prefix_tail
    assert single.page_classes == 1
    assert single.checkpoint_bytes == planned.checkpoint_bytes
    assert len(one.routing_profile.splitlines()) == 28


def _check_config(config: OpenConfig, shards: tuple[Path, ...], inventory: dict[str, _Entry]):
    assert config.shard_paths == tuple(map(str, shards))
    tensors = {t.name: t for t in config.tensors}
    assert len(tensors) == len(config.tensors)
    assert tensors.keys() == {name for name, entry in inventory.items() if entry.loaded}
    for name, t in tensors.items():
        e = inventory[name]
        assert (t.shape, t.shard, t.offset, t.nbytes, t.layer) == (e.shape, e.shard, e.offset, e.nbytes, e.layer), name
        assert t.ggml_type == {"BF16": 30, "F32": 0, "U8": 256}[e.dtype], name
        if e.role.startswith("text.mxfp4."):
            assert t.split == (SplitKind.EXPERT_ROWS if ".w1." in name else SplitKind.EXPERT_COLUMNS), name
    assert tensors["layers.12.gate.weight"].split == SplitKind.WHOLE
    assert tensors["layers.12.shared_experts.w1.weight"].split == SplitKind.ROWS
    assert tensors["layers.12.shared_experts.w2.weight"].split == SplitKind.COLUMNS
    assert tensors["layers.0.attention.wk.weight"].split == SplitKind.ROWS
    assert tensors["layers.12.attention.wk.weight"].split == SplitKind.WHOLE
    assert tensors["layers.12.attention.wv.weight"].split == SplitKind.WHOLE
    assert tensors["layers.12.attention.wq.weight"].split == SplitKind.ROWS
    assert tensors["layers.12.attention.wo.weight"].split == SplitKind.COLUMNS
    assert tensors["layers.1.ffn.ffn.w1.weight"].split == SplitKind.ROWS
    assert tensors["layers.1.ffn.ffn.w2.weight"].split == SplitKind.COLUMNS
    assert tensors["norm.weight"].split == SplitKind.WHOLE
    assert tensors["tok_embeddings.weight"].split == SplitKind.COLUMNS
    assert tensors["output.weight"].split == SplitKind.ROWS


def test_mixed_card_expert_banks_and_live_sizing(nano: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    options = PlanOptions(
        cards=2, context=4096, usable_vram=16 * GIB, card_vram=(24 * GIB, 16 * GIB), host_memory=48 * GIB, draft=False
    )
    config, mixed = open_config(nano, options)
    assert config.replan
    a, b = mixed.ranks
    assert a.ff > b.ff >= 768
    assert a.ff + b.ff == 4096
    assert a.ff % 128 == b.ff % 128 == 0
    with patch("engine.models.nemochonk.setup.read_table", side_effect=AssertionError("reopened the checkpoint")):
        even = config.replan(options.placed(equal=True))
        reverse = config.replan(replace(options, card_vram=options.card_vram[::-1]))
        single = config.replan(replace(options, cards=1, card_vram=(16 * GIB,)))
    assert not even.ranks
    assert reverse.ranks == (b, a)
    assert mixed.experts_cached == reverse.experts_cached > even.experts_cached
    assert single.cards == 1
    assert not single.ranks
    assert mixed.tiers
    assert sum(mixed.tiers.vram) == mixed.experts_cached


@pytest.mark.parametrize("cards", [1, 2])
def test_text_plan(nano: Path, shards: tuple[Path, ...], inventory: dict[str, _Entry], cards: int):
    disk: list[int] = []
    expert_bytes = sum(e.nbytes for e in inventory.values() if e.role.startswith("text.mxfp4."))
    for path, host in ((nano / _INDEX, 12 * GIB), (shards[-1], 36 * GIB)):
        options = PlanOptions(cards=cards, context=4096, usable_vram=16 * GIB, host_memory=host, draft=False)
        config, plan = model_module(architecture(path)).open_config(path, options)
        assert type(config) is OpenConfig
        assert type(plan) is MemoryPlan
        _check_config(config, shards, inventory)
        assert plan.cards == cards
        assert plan.weights_per_card == sum(
            t.nbytes if t.split == SplitKind.WHOLE else t.nbytes // cards
            for t in config.tensors
            if not inventory[t.name].role.startswith("text.mxfp4.")
        )
        assert plan.host_bytes <= host - 5 * GIB
        assert plan.experts_total == 28 * 512
        tiers = plan.tiers
        assert tiers is not None
        assert len(tiers.vram) == 28
        assert tiers.layer_expert_bytes == (expert_bytes // plan.experts_total,) * 28
        for vram, arena, ssd in zip(tiers.vram, tiers.arena, tiers.ssd, strict=True):
            assert min(vram, arena, ssd) >= 0
            assert vram + arena + ssd == 512
        assert config.experts_cached == plan.experts_cached == sum(tiers.vram)
        assert config.max_cards == cards <= MAX_CARDS
        assert config.prompt_chunk == 2368
        assert config.reserve_bytes == 0
        layers = sorted(e.layer for e in inventory.values() if e.role == "text.gate")
        rows = config.routing_profile.splitlines()
        for row, layer, gpu, arena, ssd in zip(rows[:28], layers, tiers.vram, tiers.arena, tiers.ssd, strict=True):
            values = list(map(int, row.split()))
            assert len(values) == 516
            assert values[:4] == [layer, gpu, arena, ssd]
        if cards == 1:
            assert len(rows) == 28
        else:
            for row, tensor in zip(rows[28:], config.tensors, strict=True):
                name, count, width, stride = row.decode().split()
                assert name == tensor.name
                assert int(width) <= int(stride)
                assert int(count) * int(width) == tensor.nbytes // (1 if tensor.split == SplitKind.WHOLE else 2)
        assert tiers.bytes_of(tiers.arena) == plan.arena_bytes
        disk.append(tiers.bytes_of(tiers.ssd))
        print(
            f"{cards=} host_GiB={host // GIB} trunk/card={plan.weights_per_card} "
            f"GPU={sum(tiers.vram)} arena={sum(tiers.arena)} disk={sum(tiers.ssd)} disk_bytes={disk[-1]}"
        )
        assert tiers.bytes_of(tiers.vram) + plan.arena_bytes + disk[-1] == expert_bytes
    assert disk[0] > disk[1] >= 0


@pytest.mark.parametrize(("slots", "checkpoints"), [(9, 8), (1, -1), (1, 2**32)])
def test_native_limits(nano: Path, slots: int, checkpoints: int):
    options = PlanOptions(slots=slots, checkpoints=checkpoints, context=2052, usable_vram=24 * GIB)
    with pytest.raises(PlanError, match=r"slots|checkpoints"):
        open_config(nano, options)


@pytest.mark.parametrize("override", ["-1", "invalid", "4294967296", None])
def test_worker_count(nano: Path, monkeypatch: pytest.MonkeyPatch, override: str | None):
    if override is None:
        monkeypatch.delenv("ENGINE_CPU_WORKERS", raising=False)
    else:
        monkeypatch.setenv("ENGINE_CPU_WORKERS", override)
    with pytest.raises(PlanError, match="CPU workers"):
        open_config(nano, PlanOptions(usable_vram=24 * GIB), cpu_workers=-1 if override is None else 16)


def test_aligned_prompt_chunk(nano: Path):
    config, _ = open_config(nano, PlanOptions(context=2052, usable_vram=24 * GIB))
    assert config.prompt_chunk == 2048


def test_shared_pool(nano: Path):
    options = PlanOptions(cards=1, slots=3, context=2048, kv_tokens=2049, usable_vram=24 * GIB)
    config, mp = open_config(nano, options)
    assert config.prompt_chunk == 2048
    assert config.pages == math.ceil(2049 / PAGE_CELLS)
    assert mp.reserve_per_card == 3 * 28_409_856 + config.pages * PAGE_CELLS * 10_240
    assert mp.streamed_kv_bytes == 0
    assert mp.checkpoint_bytes == options.checkpoints * (28_409_856 + 4)


@pytest.mark.parametrize(("kv_tokens", "pages"), [(0, 3 * 514), (2052, 514)])
def test_split_page_classes(nano: Path, kv_tokens: int, pages: int):
    options = PlanOptions(cards=2, slots=3, context=2052, kv_tokens=kv_tokens, usable_vram=24 * GIB)
    config, mp = open_config(nano, options)
    assert config.pages == mp.pages == pages
    assert mp.reserve_per_card == 3 * 14_204_928 + pages * PAGE_CELLS * 9_216


def test_draft_fit_suggestions(nano: Path):
    memory = model_memory(read_table(nano, draft=True), 2)
    opts = PlanOptions(slots=8, context=131_072, cards=2, usable_vram=16 * GIB, host_memory=24 * GIB)
    with pytest.raises(PlanError) as error:
        memory_plan(memory, opts)
    assert "--slots 6" in str(error.value)
    assert "--context 65536 (with --slots 8)" in str(error.value)
    assert memory_plan(memory, replace(opts, host_memory=None)).kv_resident_cells == 32768
    memory_plan(memory, replace(opts, slots=6))
    half = memory_plan(memory, replace(opts, context=65_536))

    # The smaller draft score scratch must count too: the suggested context fits with no bytes to spare.
    tight = replace(opts, usable_vram=16 * GIB - half.free_per_card)
    assert memory_plan(memory, replace(tight, context=65_536)).free_per_card == 0
    with pytest.raises(PlanError, match="--context 65536"):
        memory_plan(memory, tight)


def test_no_draft_advice_uses_text_reserves(nano: Path):
    opts = PlanOptions(slots=8, context=131_072, cards=2, usable_vram=17 * GIB, host_memory=24 * GIB)
    with pytest.raises(PlanError, match=r"streamed KV 18\.0"):
        open_config(nano, replace(opts, draft=False))
    with pytest.raises(PlanError, match="Options that fit") as error:
        open_config(nano, opts, draft=nano)
    assert "--no-draft" not in str(error.value)


def test_short_context_advice(nano: Path):
    opts = PlanOptions(slots=1, context=4096, cards=1, usable_vram=int(11.89 * GIB), host_memory=24 * GIB)
    _, half = open_config(nano, replace(opts, context=2048))
    assert half.free_per_card == 13_300_177
    _, streamed = open_config(nano, opts)
    assert 0 < streamed.kv_resident_cells < opts.context
    assert streamed.streamed_kv_bytes == opts.context * 8 * 1280
    with pytest.raises(PlanError, match=r"7,671,343 B short.*--context 2048"):
        open_config(nano, replace(opts, kv_resident=0))


def test_split_decode_budget(nano: Path):
    table = read_table(nano)
    solo = model_memory(table, 1)
    split = model_memory(table, 2)
    options = PlanOptions(cards=2, slots=8, context=8704, usable_vram=24 * GIB, host_memory=18 * GIB, draft=False)
    current = plan(split, options)
    old = plan(replace(split, working_per_card=solo.working_per_card, ssd_staging_ring=solo.ssd_staging_ring), options)
    # Seven extra rows of logits and split softmax partials. CPU replies must survive all 28 layers.
    assert old.free_per_card - current.free_per_card >= 7 * (131072 + 8 * 32 * 258) * 4
    assert old.arena_bytes - current.arena_bytes >= 28 * 8 * 10 * 768 * 4 - split.expert_bytes
    assert current.experts_cached < old.experts_cached
    assert options.host_memory is not None
    assert current.host_bytes <= options.host_memory - 5 * GIB


def test_arena_fallback(nano: Path):
    card = Card("B60", "0000:01:00.0", 24 * GIB, 0xE211, 0, 20, 4, 8, 16 * 10**9)
    machine = Host(32 * GIB, 12 * GIB, None, None, None, None, 8, None, 8, frozenset(), "", 8 * GIB, GIB)
    mock = MockEngine()
    with (
        patch("engine.host.read", return_value=machine),
        patch("engine.api.native.cards", return_value=[card]),
        patch("engine.host.slot_link", return_value=card),
        patch("engine.process.make_engine", return_value=mock),
        patch("engine.process.cache_dir", return_value=None),
        patch("engine.process.serve", return_value=0) as serve,
    ):
        assert (
            process.main(["--model", str(nano), "--context", "2052", "--hugepages", "--no-vision", "--no-draft"]) == 0
        )
    check = serve.call_args.kwargs["check_loaded"]
    facts = mock.open(serve.call_args.args[1])
    assert check(facts) is not None
    assert check(replace(facts, arena_huge_bytes=7 * GIB)) is not None
    assert check(replace(facts, arena_huge_bytes=8 * GIB)) is None


def test_huge_page_budget(nano: Path):
    opts = PlanOptions(cards=1, context=2052, usable_vram=24 * GIB, host_memory=12 * GIB, hugetlb_pool=8 * GIB)
    config, mp = open_config(nano, opts)
    assert mp.host_bytes <= 7 * GIB
    assert mp.host_bytes + mp.arena_reserved_bytes > 12 * GIB
    # A 1 GiB piece holds 321 whole experts. Its 832 KiB tail cannot cover another expert.
    assert mp.arena_reserved_bytes == 8 * 321 * 3_342_336
    assert config.hugetlb_arena
    assert config.huge_fallback_bytes == 7 * GIB - mp.host_bytes

    # Enough reserved pages for the entire arena and the checkpoints. The RAM cap now binds.
    roomy = replace(opts, hugetlb_pool=48 * GIB, ram_max=6 * GIB)
    _, probe = open_config(nano, roomy)
    budget = probe.host_page_budget()
    assert budget.checkpoints >= probe.checkpoint_bytes > 0
    config, mp = open_config(nano, replace(roomy, checkpoint_hugetlb=budget.checkpoints))
    assert config.checkpoint_hugetlb == budget.checkpoints
    assert config.huge_fallback_bytes == 6 * GIB - mp.host_bytes


def test_host_floor_and_cap(nano: Path):
    memory = model_memory(read_table(nano), 1)
    assert memory.kv_cell_per_card == 8192
    assert memory.indexer_cell_per_card == 2048
    assert memory.state_per_card == 28_409_856
    with pytest.raises(PlanError, match="host memory"):
        plan(memory, PlanOptions(usable_vram=24 * GIB, context=4096, host_memory=7 * GIB))
    limited = plan(memory, PlanOptions(usable_vram=24 * GIB, context=4096, host_memory=20 * GIB, ram_max=8 * GIB))
    assert 8 * GIB - memory.expert_bytes < limited.host_bytes <= 8 * GIB


@pytest.mark.parametrize("context", [2049, 1_048_580, 2_097_152])
def test_direct_context_limit(nano: Path, context: int):
    memory = model_memory(read_table(nano), 1)
    with pytest.raises(PlanError, match="context"):
        memory_plan(memory, PlanOptions(cards=1, context=context, usable_vram=24 * GIB))


@pytest.mark.parametrize("context", [131_076, 1_048_576])
def test_long_context(nano: Path, context: int):
    options = PlanOptions(cards=2, slots=1, context=context, usable_vram=24 * GIB)
    config, plan = open_config(nano, options)
    assert config.max_context == plan.options.context == context
    assert config.prompt_chunk == 2368
    assert plan.pages == -(-context // (2 * PAGE_CELLS)) * 2


def test_prompt_capacity_is_not_context(nano: Path):
    options = PlanOptions(cards=2, slots=1, context=1_048_576, usable_vram=24 * GIB)
    memory = model_memory(read_table(nano), 2)
    assert memory_plan(memory, options, prompt_chunk=131_072).options.context == options.context
    with pytest.raises(PlanError, match="prompt capacity"):
        memory_plan(memory, options, prompt_chunk=131_072 + 64)


def test_short_checkpoint_default(nano: Path):
    table = read_table(nano)
    limited = replace(table, params={**table.params, "max_position_embeddings": 4097})
    memory = model_memory(limited, 1)
    mp = memory_plan(memory, PlanOptions(cards=1, usable_vram=24 * GIB))
    assert mp.options.context == 4096


def test_context_limit(nano: Path, shards: tuple[Path, ...], tmp_path: Path):
    for path in (nano / _INDEX, *shards):
        (tmp_path / path.name).symlink_to(path)
    params = json.loads((nano / "params.json").read_bytes())
    for invalid in ("1048576", True, 1.0, 0, -1, None):
        params["max_position_embeddings"] = invalid
        (tmp_path / "params.json").write_text(json.dumps(params))
        with pytest.raises(PlanError, match="max_position_embeddings"):
            open_config(tmp_path, PlanOptions(usable_vram=24 * GIB))
        with pytest.raises(SystemExit, match="unsupported safetensors"):
            architecture(tmp_path)


def test_physical_splits(nano: Path):
    table = read_table(nano)
    for t in table.tensors:
        if not t.loaded:
            continue
        one = card_slice(t, 0, 1)
        assert (one.offset, one.nbytes) == (t.offset, t.nbytes)
        left, right = (card_slice(t, i, 2) for i in range(2))
        if left == right:
            assert left == one
            continue
        assert left.offset == t.offset
        assert left.nbytes == right.nbytes == t.nbytes // 2
        assert right.offset == left.offset + left.row_bytes
        assert right.offset + (right.rows - 1) * right.stride + right.row_bytes == t.offset + t.nbytes
        if t.role.startswith("text.mxfp4."):
            rows, width = t.shape
            if ".w2." in t.name:
                assert (left.rows, left.row_bytes, left.stride) == (rows, width // 2, width)
            else:
                assert left.rows == 1
                assert left.row_bytes == (rows // 2) * width
            if t.name.endswith(".weight"):
                assert left.row_bytes % 16 == 0


def test_image_host_budget(nano: Path):
    opts = PlanOptions(cards=2, context=4096, usable_vram=16 * GIB, hugetlb_pool=128 * GIB)
    text, baseline = open_config(nano, opts)
    enabled, plan = open_config(nano, replace(opts, vision=True))
    assert enabled.hugetlb_vision
    assert not text.hugetlb_vision
    assert enabled.image_layout == protocol.ROW_IMAGE_LAYOUT
    assert plan.weights_per_card == baseline.weights_per_card
    assert plan.options.host_working == baseline.options.host_working + 4 * GIB


def test_embedded_encoder(nano: Path, shards: tuple[Path, ...]):
    for path in [nano, *shards, nano / _INDEX]:
        assert vision_file(path) == nano / _INDEX


@pytest.mark.parametrize("cards", range(1, 9))
def test_grouped_layout(nano: Path, cards: int):
    table = read_table(nano, draft=True)
    sizes = model_memory(table, cards, card_vram=(24 * GIB,) * cards)
    assert sizes.page_classes == min(cards, 2)
    assert sorted(d for group in sizes.groups for d in group) == list(range(cards))
    assert [i for lo, hi in sizes.group_layers for i in range(lo, hi)] == list(range(28))
    assert sum(sizes.card_state) == 28_409_856
    assert sizes.checkpoint_bytes == 28_409_856 + 6144 + 4
    opts = PlanOptions(
        cards=cards,
        slots=2,
        context=4096,
        usable_vram=24 * GIB,
        experts_per_layer=7,
        kv_tokens=2_097_152,
        kv_resident=4096,
        prompt_chunk=0,
    )
    mp = memory_plan(sizes, opts)
    assert mp.page_classes == sizes.page_classes
    assert mp.tiers
    assert mp.tiers.vram == (7,) * 28
    assert mp.kv_resident_cells == 4096
    assert mp.streamed_kv_bytes == opts.kv_tokens * sum(sizes.card_kv_cell)
    for devs, (lo, hi) in zip(sizes.groups, sizes.group_layers, strict=True):
        for dev in devs:
            assert mp.card_layer_experts[dev] == (0,) * lo + (7,) * (hi - lo) + (0,) * (28 - hi)


def test_pool_can_return_arena_pieces_to_avoid_a_host_shortfall(nano: Path):
    options = PlanOptions(
        cards=1,
        usable_vram=23 * GIB,
        slots=1,
        context=4096,
        kv_tokens=2_097_152,
        hugetlb_pool=34 * GIB,
        huge_page=GIB,
        arena_memlock=0,
        kv_resident=8,
    )
    _, probe = open_config(nano, options, draft=nano)
    assert probe.host_page_budget().kv == 0
    constrained = replace(options, host_memory=18 * GIB)
    budget = replace(probe, options=constrained).host_page_budget()
    assert budget.kv == 23 * GIB
    assert budget.arena == 11 * GIB
    config, loaded = open_config(nano, replace(constrained, kv_hugetlb=budget.kv), draft=nano)
    assert config.arena_huge_pieces == 11
    assert config.kv_hugetlb == budget.kv
    assert loaded.arena_reserved_bytes <= budget.arena
    assert loaded.tiers is not None
    assert probe.tiers is not None
    assert sum(loaded.tiers.ssd) > sum(probe.tiers.ssd)
    assert loaded.host_bytes <= 13 * GIB
    assert loaded.kv_staging_bytes == options.context * 1280


def test_nano_stream_and_automatic_full_pool(nano: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_GROUPS", "1,1")
    opts = PlanOptions(cards=2, usable_vram=48 * GIB, slots=2, context=4096, kv_tokens=65536, prompt_chunk=0)
    cfg, full = open_config(nano, opts, draft=nano)
    assert full.page_classes == 1
    assert len(cfg.routing_profile.splitlines()) == 28
    assert cfg.serial_prompt
    assert cfg.prompt_chunk == 0
    assert full.experts_total == full.experts_cached
    assert full.streamed_kv_bytes == full.kv_resident_cells == 0
    opts = replace(opts, kv_tokens=2_097_152, usable_vram=18 * GIB)
    cfg, stream = open_config(nano, opts, draft=nano)
    _, probed = open_config(nano, replace(opts, card_vram=(18 * GIB,) * 2), draft=nano)
    assert stream.card_weights == probed.card_weights
    assert stream.card_layer_experts == probed.card_layer_experts
    assert cfg.kv_resident_cells == 32768
    assert stream.streamed_kv_bytes == opts.kv_tokens * 9 * (1024 + 256)
    assert stream.shared_kv_per_card < full.shared_kv_per_card * 2
    assert stream.tiers is not None
    assert sum(stream.tiers.ssd) > 0
    staged_opts = replace(opts, hugetlb_pool=100 * GIB, kv_hugetlb=stream.streamed_kv_bytes)
    _, staged = open_config(nano, staged_opts, draft=nano)
    assert staged.kv_staging_bytes == opts.context * (1024 + 256)
    assert staged.kv_reserved_bytes == stream.streamed_kv_bytes
    monkeypatch.setenv("ENGINE_GROUPS", "2,1")
    with pytest.raises(PlanError, match="ENGINE_GROUPS"):
        open_config(nano, opts, draft=nano)

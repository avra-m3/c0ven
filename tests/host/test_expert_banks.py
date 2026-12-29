"""A shared fixture for both descriptions of the routed products."""

from dataclasses import replace
from pathlib import Path

import pytest

from engine.memory_plan import GIB, PlanOptions
from engine.models.nemochonk.tensors import LAYER_PATTERN, TensorTable, bank_layout
from engine.models.qwen4 import setup as qwen4
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.banks import BankLayout, ExpertBank
from engine.models.shared.routing import read_counts


def fixture() -> BankLayout:
    rows = (Path(__file__).resolve().parents[2] / "core/tests/expert_banks.tsv").read_text().splitlines()[1:]
    banks: dict[str, list[ExpertBank]] = {"target": [], "draft": []}
    cuts = [0]
    for row in rows:
        role, *values, cut = row.split()
        i, layer, e, k, x, h, y = map(int, values)
        banks[role].append(ExpertBank(i, layer, e, k, x, h, y))
        if role == "target":
            cuts.append(int(cut))
    return BankLayout(tuple(banks["target"]), tuple(cuts), tuple(banks["draft"]))


def test_target_order_and_cuts():
    layout = fixture()
    assert layout.offsets == (0, 64, 320, 480)
    assert [b.id for b in layout.target] == [17, 21, 33]
    assert layout.draft[0].experts == 96
    assert layout.blocks(0, 2) == (0, 4)
    assert layout.blocks(2, 3) == (4, 8)
    with pytest.raises(ValueError, match="ambiguous"):
        layout.legacy_layers()
    with pytest.raises(ValueError, match="illegal"):
        layout.blocks(1, 2)


def test_bounds():
    layout = fixture()
    b = layout.target[0]
    for k in (0, 65, True):
        with pytest.raises(ValueError, match="must select"):
            replace(b, used=k)
    with pytest.raises(ValueError, match="widths"):
        replace(b, inputs=0)
    with pytest.raises(ValueError, match="duplicate"):
        replace(layout, draft=(b,))
    with pytest.raises(ValueError, match="overflow"):
        replace(layout, target=(replace(b, experts=2**32 - 1), *layout.target[1:]))
    for cuts in ((0, 3, 4, 8), (0, 0, 2, 8), (0, 0, 4), (0, 0, 4, 0)):
        with pytest.raises(ValueError, match=r"boundaries|group cut"):
            replace(layout, cuts=cuts)


def test_qwen_target_and_nextn_products():
    memory = model_memory(from_tsv())
    flash = memory.banks
    assert flash is not None
    assert len(flash.target) == 48
    assert len(flash.draft) == 1
    assert flash.target == tuple(ExpertBank(i, i, 512, 10, 2560, 640, 2560) for i in range(48))
    assert flash.offsets[-1] == memory.experts
    _, plan = qwen4.open_config(None, PlanOptions(usable_vram=24 * GIB, cards=2, context=4096))
    assert plan.banks is not None
    assert not plan.banks.draft
    assert plan.banks.target == tuple(ExpertBank(i, i, 256, 8, 2048, 512, 2048) for i in range(40))


def test_qwen_product_must_match_router():
    table = from_tsv()
    down = table.by_name()["blk.2.ffn_down_exps.weight"]
    for shape in [(640, 2561, 512), (640, 2560, 511), (320, 2560, 512)]:
        changed = tuple(replace(t, shape=shape) if t is down else t for t in table.tensors)
        with pytest.raises(ValueError, match="ffn_down_exps"):
            model_memory(replace(table, tensors=changed))


@pytest.mark.parametrize("pattern", [LAYER_PATTERN, LAYER_PATTERN.replace("M-M*E", "MEM*-", 1)])
def test_nano_cuts_follow_the_mixer_and_its_routed_bank(pattern: str):
    moe = {"num_experts": 512, "num_experts_per_tok": 10, "expert_latent_dim": 768, "expert_hidden_dim": 4096}
    table = TensorTable((), (), {"hybrid_layer_pattern": pattern, "moe": moe})
    layout = bank_layout(table, mtp=True)
    assert len(layout.target) == 28
    assert len(layout.draft) == 1
    assert layout.offsets[-1] == 28 * 512
    assert layout.legacy_layers() == tuple(i - 1 for i, tag in enumerate(pattern) if tag == "E")
    for i, b in enumerate(layout.target):
        assert b == ExpertBank(b.layer, b.layer, 512, 10, 768, 4096, 768)
        lo, hi = layout.blocks(i, i + 1)
        assert lo <= b.layer
        assert b.layer + 1 < hi
        assert pattern[b.layer] in "M*"
        assert pattern[b.layer + 1] == "E"
    assert layout.blocks(0, 28) == (0, len(pattern))


def test_profile_rows_are_keyed_by_layer_not_order():
    widths = {9: 4, 1: 2}
    assert read_counts(["1 0 3", "9 3 5 # sparse"], widths) == {9: [0, 0, 0, 5], 1: [3, 0]}
    for bad in ["9 4 1", "1 2 1", "9 3 -1", "9 3 4294967296", "2 0 1", "1 0 2"]:
        with pytest.raises(ValueError, match=r"invalid|duplicate"):
            read_counts(["1 0 1", bad], widths)
    with pytest.raises(ValueError, match="missing"):
        read_counts(["9 2 1"], widths)

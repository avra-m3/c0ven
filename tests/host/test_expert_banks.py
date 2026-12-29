"""A shared fixture for both descriptions of the routed products."""

from dataclasses import replace
from pathlib import Path

import pytest

from engine.models.shared.banks import BankLayout, ExpertBank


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

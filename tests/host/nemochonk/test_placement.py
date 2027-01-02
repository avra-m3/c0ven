"""Nano's shipped counts and the two fallbacks need no model files."""

from pathlib import Path

import pytest

from engine.api.interface import SplitKind
from engine.models import ModelSetup
from engine.models.nemochonk import placement, setup
from engine.models.nemochonk.split import split_of
from engine.models.nemochonk.tensors import LAYER_PATTERN
from engine.process import model_module


def test_checkpoint_layers_and_experts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    (tmp_path / "nemochonk-routing_profile.tsv").write_text("7 1 12\n")
    assert placement.routing_counts({7: 3}) == {7: [0, 12, 0]}
    with pytest.raises(ValueError, match="width"):
        placement.routing_counts({7: 0})
    assert split_of("layers.5.attention.wk.weight", "M-M-MME*E") == SplitKind.ROWS
    assert split_of("layers.7.attention.wv.weight", "M-M-MME*E") == SplitKind.WHOLE


def test_nano_setup_is_registered():
    found: ModelSetup = setup
    assert model_module("nemochonk") is found


def test_profile_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    widths = {i - 1: 512 for i, kind in enumerate(LAYER_PATTERN) if kind == "E"}
    shipped = placement.routing_counts(widths)
    assert len(shipped) == 28
    # Ten selected experts per row. Decode contributes twenty times the weight of prefill.
    assert all(len(row) == 512 and sum(row) == (12_037 + 20 * 2_560) * 10 for row in shipped.values())

    cache = tmp_path / "nemochonk-routing_profile.tsv"
    triples = "".join(f"{layer} 511 2\n" for layer in shipped)
    cache.write_text(triples)
    assert all(row == [0] * 511 + [2] for row in placement.routing_counts(widths).values())
    for invalid in ["5 0 1\n", triples + "5 511 1\n", triples + "5 0 4294967296\n", triples + "5 -1 4\n"]:
        cache.write_text(invalid)
        assert placement.routing_counts(widths) == shipped

    monkeypatch.setattr(placement, "_SHIPPED", tmp_path / "absent")
    assert placement.routing_counts(widths) == dict.fromkeys(shipped, [0] * 512)

"""Nano's shipped counts and the two fallbacks need no model files."""

from pathlib import Path

import pytest

from engine.models import ModelSetup
from engine.models.nemochonk import placement, setup
from engine.process import model_module


def test_planning_cards():
    found: ModelSetup = setup
    assert model_module("nemochonk") is found
    assert [found.planning_cards(n) for n in (0, 1, 2, 8)] == [0, 1, 2, 2]


def test_profile_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENGINE_CACHE_DIR", str(tmp_path))
    shipped = placement.routing_counts()
    assert len(shipped) == 28
    # Ten selected experts per row. Decode contributes twenty times the weight of prefill.
    assert all(len(row) == 512 and sum(row) == (12_037 + 20 * 2_560) * 10 for row in shipped.values())

    cache = tmp_path / "nemochonk-routing_profile.tsv"
    triples = "".join(f"{layer} 511 2\n" for layer in shipped)
    cache.write_text(triples)
    assert all(row == [0] * 511 + [2] for row in placement.routing_counts().values())
    for invalid in ["5 0 1\n", triples + "5 511 1\n", triples + "5 0 4294967296\n", triples + "5 -1 4\n"]:
        cache.write_text(invalid)
        assert placement.routing_counts() == shipped

    monkeypatch.setattr(placement, "_SHIPPED", tmp_path / "absent")
    assert placement.routing_counts() == dict.fromkeys(shipped, [0] * 512)

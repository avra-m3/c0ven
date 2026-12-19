"""Offline planning uses the checked-in quick prompts and synthetic device descriptions."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check, verify
from tools.verify_files import digest, encode


def test_visible_order_and_mask(monkeypatch: pytest.MonkeyPatch):
    mask = "2,7,9"
    monkeypatch.setenv("ZE_AFFINITY_MASK", mask)
    rows = [{"ordinal": 0, "free_gib": 0}, {"ordinal": 1}, {"ordinal": 2, "capacity_gib": 16}]
    saved = {"devices": rows, "affinity_mask": mask}
    with pytest.raises(ValueError, match="explicit subset"):
        verify.select("auto", mask, saved)
    result = verify.select("2,0", mask, saved)
    assert result.ordinals == (2, 0)
    assert result.devices
    assert result.devices[0].capacity_gib == 16
    assert [device.free_gib for device in result.devices] == [None, 0]
    assert result.mask == os.environ["ZE_AFFINITY_MASK"] == mask
    assert verify.select("1", None, saved).mask == mask
    with pytest.raises(ValueError, match="mask differs"):
        verify.select("1", "0,1,2", saved)


@pytest.mark.parametrize(
    ("request_text", "mask", "description"),
    [
        ("0,1", None, {"devices": [{"ordinal": 0}]}),
        ("auto", None, {"devices": []}),
        ("auto", None, {"devices": [{"ordinal": 0}, {"ordinal": 0}]}),
        ("auto", None, {"devices": [{"ordinal": 0, "family": "Xe2"}, {"ordinal": 1, "family": "Xe-HPG"}]}),
        ("0,1", "7", None),
        ("0,0", None, None),
        ("0,1,2", None, None),
        ("-1", None, None),
        ("auto", "", None),
    ],
)
def test_no_fallback(request_text: str, mask: str | None, description: check.Rec | None):
    with pytest.raises(ValueError, match=r"device|ordinal|mask|MASK|inventory"):
        verify.select(request_text, mask, description)


def test_unknown_inventory():
    assert verify.select("auto", "7,8", None).ordinals is None
    assert verify.select("1", "7,8", None).ordinals == (1,)
    assert verify.select("auto", None, {"devices": [{"ordinal": 0}]}).ordinals == (0,)


def test_offline_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,4")
    model = tmp_path / "m-00001-of-00002.gguf"
    model.write_bytes(b"first")
    (tmp_path / "m-00002-of-00002.gguf").write_bytes(b"second")
    saved = tmp_path / "devices.json"
    saved.write_text('{"affinity_mask":"2,4","devices":[{"ordinal":0},{"ordinal":1}]}')
    out = tmp_path / "run"
    args = ["plan", "--a", str(tmp_path), "--model", str(model), "--out", str(out)]
    args += ["--devices", "1,0", "--description", str(saved), "--cap", "60"]
    with patch("tools.verify._commit", side_effect=["a" * 40, "b" * 40]), patch("subprocess.Popen") as launch:
        verify.main(args)
        launch.assert_not_called()
    path = out / "plan.json"
    data = path.read_bytes()
    output = capsys.readouterr().out
    assert digest(data) in output
    assert "unknown cost under hard cap" in output
    assert path.stat().st_mode & 0o077 == out.stat().st_mode & 0o077 == 0
    saved.write_text("{}")
    plan = verify.load(path, digest(data))
    assert plan.plan_id == digest(data)
    assert plan.selection.ordinals == (1, 0)
    assert plan.inputs["shards"] == [digest(b"first"), digest(b"second")]
    assert plan.inputs["argv"] == args
    assert plan.budget.blocks[0].seconds is None
    assert tuple(case.workload for case in plan.budget.uncovered) == check.QUICK
    assert [len(group) for group in plan.served.requests] == [1, 4, 4]
    messages = {row["id"]: row for row in map(json.loads, Path("reference/messages.jsonl").read_text().splitlines())}
    first = check.reference_body(messages, "gpqa-1", "short", check.SHORT_TOKENS)
    wire = json.dumps(first | {"temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
    assert plan.served.requests[0][0].input_sha256 == hashlib.sha256(wire.encode()).hexdigest()
    changed = json.loads(data)
    assert changed["eligibility"] == "pending"
    changed["eligibility"] = "eligible"
    path.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="changed"):
        verify.load(path, plan.plan_id)
    with pytest.raises(ValueError, match="does not match"):
        verify.load(path, digest(path.read_bytes()))

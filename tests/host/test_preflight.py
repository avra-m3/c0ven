"""Admission uses the paths selected for CTest and for the two servers."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for key in ("FLASH_MODEL", "QWEN4_MTP_DIR", "QWEN4_DFLASH_DIR", "QWEN4_35B_GGUF"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHECK_MODEL", "flash.gguf")
    monkeypatch.setenv("FLASH_REF_DIR", str(tmp_path))
    (tmp_path / "flash.gguf").write_bytes(b"flash")
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/messages.jsonl").write_text('{"id":"example"}')
    (tmp_path / "check").mkdir()
    for scenario, data in (("long", b'{"text":"a"}'), ("long-two", b'[{"text":"b"},{"text":"c"}]')):
        name = check.LONG_FILES[scenario][0]
        (tmp_path / name).write_bytes(data)
        monkeypatch.setitem(check.LONG_FILES, scenario, (name, hashlib.sha256(data).hexdigest()))
    return tmp_path


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check.py", "--a", ".", "--out", "out", *args])
    with pytest.raises(SystemExit) as stop:
        check.main()
    assert isinstance(stop.value.code, int)
    return stop.value.code


def test_preflight_only(assets: Path, monkeypatch: pytest.MonkeyPatch):
    assert _run(monkeypatch, "--preflight-only") == 0


@pytest.mark.parametrize("missing", [True, False])
def test_long_failure_precedes_ctest(
    assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], missing: bool
):
    path = assets / "check/long-255k.json"
    if missing:
        path.rename(assets / "aside")
    else:
        path.write_bytes(b'{"text":"z"}')
    with patch.object(check.Check, "step2") as step:
        assert _run(monkeypatch) == 1
        step.assert_not_called()
    output = capsys.readouterr().out
    assert str(path) in output
    assert ("missing file" if missing else "wrong sha256") in output
    skip = ("--preflight-only", "--skip", "long=excluded")
    assert _run(monkeypatch, *skip) == 0
    assert _run(monkeypatch, *skip, "--claim", "prompt") == 1


def test_extra_embedding(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    (assets / "vision").mkdir()
    (assets / "vision/img64.emb").write_bytes(b"candidate")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"unlisted encoder reference: {assets}/vision/img64.emb" in capsys.readouterr().out
    assert _run(monkeypatch, "--preflight-only", "--no-served", "--engine-arg=--draft-dir=missing") == 0


def test_qwen4_drafters(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("QWEN4_35B_GGUF", "qwen.gguf")
    monkeypatch.setenv("QWEN4_DFLASH_DIR", "df")
    monkeypatch.setenv("QWEN4_MTP_DIR", "mtp")
    (assets / "qwen.gguf").write_bytes(b"qwen")
    (assets / "df").mkdir()
    (assets / "df/config.json").write_text("{}")
    (assets / "df/model.safetensors").write_bytes(b"weights")
    (assets / "mtp").mkdir()
    (assets / "reference/qwen4").mkdir()
    vision = Path(__file__).resolve().parents[2] / "reference/qwen4/vision"
    shutil.copytree(vision, assets / "reference/qwen4/vision")
    args = ("--preflight-only", "--test-profile", "qwen4")
    assert _run(monkeypatch, *args) == 1
    assert f"{assets}/mtp/mtp-manifest.json" in capsys.readouterr().out
    tensor = {"mtp.fc_embedding.weight": {"dtype": "BF16", "shape": [1, 1]}}
    (assets / "mtp/mtp-manifest.json").write_text(json.dumps(tensor))
    (assets / "mtp/mtp.fc_embedding.weight").write_bytes(b"\x00\x00")
    bad = "--engine-arg=--draft-dir=missing"
    assert _run(monkeypatch, *args, bad) == 1
    assert f"--draft-dir: missing or not a directory: {assets}/missing" in capsys.readouterr().out
    assert _run(monkeypatch, *args, "--engine-arg=--draft-dir=df") == 0
    (assets / "reference/qwen4/vision/vid64.emb").write_bytes(b"candidate")
    assert _run(monkeypatch, *args) == 1
    assert "reference/qwen4/vision/vid64.emb" in capsys.readouterr().out
    assert _run(monkeypatch, *args, "--no-served") == 0
    monkeypatch.setenv("FLASH_MODEL", "qwen.gguf")
    assert _run(monkeypatch, *args) == 1
    assert "FLASH_MODEL must be Flash-Next" in capsys.readouterr().out

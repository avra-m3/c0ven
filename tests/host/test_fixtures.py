"""Exercise the offline verifier with a two-position integer model."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

type Record = dict[str, Any]


def _file(root: Path, path: str, data: bytes) -> Record:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(data)
    return {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "dimensions": [len(data)]}


@pytest.fixture
def manifest(tmp_path: Path) -> Record:
    # Multiply each input by the shard's weight: 3 * 2 = 6, 5 * 2 = 10.
    case = {
        "id": "double",
        "model_family": "multiply",
        "quantization": "u8",
        "model_shards": [_file(tmp_path, "model/shard", b"\x02")],
        "projector": [],
        "tokenizer": [],
        "template": [],
        "drafter": [],
        "inputs": [_file(tmp_path, "inputs", bytes([3, 5]))],
        "input_provenance": "handwritten",
        "licence": None,
        "preprocessing": "none",
        "reference_implementation": "hand arithmetic",
        "reference_revision": None,
        "build_flags": None,
        "seed": None,
        "positions": [0, 1],
        "expected_files": [_file(tmp_path, "answers/double", bytes([6, 10]))],
        "tolerance_source": "exact integer arithmetic",
    }
    return {"schema_version": 1, "cases": [case]}


def _run(root: Path, manifest: Record, *args: str) -> subprocess.CompletedProcess[str]:
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return subprocess.run(
        [sys.executable, "-m", "tools.fixtures", "verify", "--manifest", path, "--root", root, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _verify(root: Path, manifest: Record, code: int, *args: str) -> Record:
    result = _run(root, manifest, "--json", *args)
    assert result.returncode == code, result
    report = json.loads(result.stdout)
    assert report["code"] == code
    return report


def test_bundle(tmp_path: Path, manifest: Record):
    assert _verify(tmp_path, manifest, 0)["cases"] == ["double"]


def test_stale_shard(tmp_path: Path, manifest: Record):
    (tmp_path / "model/shard").write_bytes(b"\x03")
    result = _run(tmp_path, manifest)
    assert result.returncode == 9
    assert "double: model/shard: wrong sha256" in result.stdout


@pytest.mark.parametrize(("data", "code"), [(None, 7), (b"x", 8), (bytes([6, 11]), 9)])
def test_bad_answer(tmp_path: Path, manifest: Record, data: bytes | None, code: int):
    path = tmp_path / "answers/double"
    if data is None:
        path.unlink()
    else:
        path.write_bytes(data)
    error = _verify(tmp_path, manifest, code)
    assert (error["case"], error["path"]) == ("double", "answers/double")


@pytest.mark.parametrize("path", ["../input", "x/../inputs", "/inputs", "C:/inputs", r"..\inputs", "link/file"])
def test_escape(tmp_path: Path, manifest: Record, path: str):
    (tmp_path / "link").symlink_to(tmp_path.parent)
    manifest["cases"][0]["inputs"][0]["path"] = path
    error = _verify(tmp_path, manifest, 6)
    assert (error["case"], error["path"]) == ("double", path)


def test_duplicate(tmp_path: Path, manifest: Record):
    manifest["cases"] *= 2
    assert _verify(tmp_path, manifest, 4)["case"] == "double"


def test_schema(tmp_path: Path, manifest: Record):
    manifest["schema_version"] = 2
    assert "unknown schema version" in _verify(tmp_path, manifest, 3)["error"]


def test_missing_metadata(tmp_path: Path, manifest: Record):
    del manifest["cases"][0]["licence"]
    assert "licence" in _verify(tmp_path, manifest, 2)["error"]


def test_empty(tmp_path: Path, manifest: Record):
    manifest["cases"] = []
    assert "empty selection" in _verify(tmp_path, manifest, 5)["error"]


def test_no_answers(tmp_path: Path, manifest: Record):
    manifest["cases"][0]["expected_files"] = []
    assert "expected_files" in _verify(tmp_path, manifest, 2)["error"]


def test_selection(tmp_path: Path, manifest: Record):
    # Second case expects weight 3: 3 * 3 = 9, 5 * 3 = 15. The installed shard still holds 2.
    other: Record = {**manifest["cases"][0], "id": "triple"}
    other["model_shards"] = [{**other["model_shards"][0], "sha256": hashlib.sha256(b"\x03").hexdigest()}]
    other["expected_files"] = [_file(tmp_path, "answers/triple", bytes([9, 15]))]
    manifest["cases"].append(other)
    assert _verify(tmp_path, manifest, 0, "--case", "double")["cases"] == ["double"]
    assert _verify(tmp_path, manifest, 9, "--case", "double", "--case", "triple")["case"] == "triple"
    assert _verify(tmp_path, manifest, 5, "--case", "typo")["case"] == "typo"

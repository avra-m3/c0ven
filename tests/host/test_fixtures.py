"""Exercise the offline verifier with a two-position integer model."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tools import fixtures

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
        "source_model": None,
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


def test_recheck_identities(tmp_path: Path, manifest: Record):
    cache = tmp_path / "identities.json"
    assert _run(tmp_path, manifest, "--write-identities", str(cache)).returncode == 0
    shard = tmp_path / "model/shard"
    digests = fixtures.Digests(cache)
    path = tmp_path / "manifest.json"
    with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as hashed:
        assert fixtures.verify(tmp_path, digests, manifest=path) == {tmp_path / "answers/double"}
        hashed.assert_not_called()
        os.utime(shard, (1, 1))
        fixtures.verify(tmp_path, digests, manifest=path)
        hashed.assert_called_once()
        shard.write_bytes(b"\x03")
        with pytest.raises(ValueError, match="model/shard: wrong sha256"):
            fixtures.verify(tmp_path, digests, manifest=path)
        assert hashed.call_count == 2


def _run(root: Path, manifest: Record | str, *args: str) -> subprocess.CompletedProcess[str]:
    path = root / "manifest.json"
    path.write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    return subprocess.run(
        [sys.executable, "-m", "tools.fixtures", "verify", "--manifest", path, "--root", root, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _verify(root: Path, manifest: Record | str, code: int, *args: str) -> Record:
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


def test_internal_link(tmp_path: Path, manifest: Record):
    (tmp_path / "link").symlink_to("inputs")
    manifest["cases"][0]["inputs"][0]["path"] = "link"
    _verify(tmp_path, manifest, 0)


def test_duplicate(tmp_path: Path, manifest: Record):
    manifest["cases"] *= 2
    assert _verify(tmp_path, manifest, 4)["case"] == "double"


def test_schema(tmp_path: Path, manifest: Record):
    del manifest["schema_version"]
    assert "missing schema_version" in _verify(tmp_path, manifest, 2)["error"]
    manifest["schema_version"] = 2
    assert "unknown schema version" in _verify(tmp_path, manifest, 3)["error"]


def test_unknown_fields(tmp_path: Path, manifest: Record):
    error = _verify(tmp_path, {**manifest, "bundle_revision": 1}, 2)
    assert "bundle_revision" in error["error"]
    case = manifest["cases"][0]
    case["tolerance"] = 0
    error = _verify(tmp_path, manifest, 2)
    assert error["case"] == "double"
    assert "tolerance" in error["error"]
    del case["tolerance"]
    case["inputs"][0]["shape"] = [2]
    error = _verify(tmp_path, manifest, 2)
    assert error["path"] == "inputs"
    assert "shape" in error["error"]


def test_duplicate_key(tmp_path: Path, manifest: Record):
    raw = json.dumps(manifest).replace('"seed": null', '"seed": 1, "seed": null')
    error = _verify(tmp_path, raw, 2)
    assert error["case"] == "double"
    assert "duplicate JSON key: seed at object member" in error["error"]


def test_bad_arguments(tmp_path: Path, manifest: Record):
    assert "--case" in _verify(tmp_path, manifest, 2, "--case")["error"]
    result = _run(tmp_path, manifest, "--case", "")
    assert result.returncode == 5
    assert "''" in result.stdout


def test_bad_case(tmp_path: Path, manifest: Record):
    manifest["cases"].append(None)
    assert "cases[1]" in _verify(tmp_path, manifest, 2)["error"]


@pytest.mark.parametrize("key", ["reference_implementation", "input_provenance", "tolerance_source", "quantization"])
def test_required_text(tmp_path: Path, manifest: Record, key: str):
    manifest["cases"][0][key] = None
    error = _verify(tmp_path, manifest, 2)
    assert error["case"] == "double"
    assert key in error["error"]


@pytest.mark.parametrize(("key", "value"), [("seed", True), ("inputs", "inputs")])
def test_wrong_type(tmp_path: Path, manifest: Record, key: str, value: object):
    manifest["cases"][0][key] = value
    assert key in _verify(tmp_path, manifest, 2)["error"]


def test_float_size(tmp_path: Path, manifest: Record):
    manifest["cases"][0]["inputs"][0]["size"] = 2.0
    error = _verify(tmp_path, manifest, 2)
    assert "inputs[0]" in error["error"]
    assert "size" in error["error"]


@pytest.mark.parametrize("name", [" double", "double "])
def test_padded_id(tmp_path: Path, manifest: Record, name: str):
    manifest["cases"][0]["id"] = name
    assert _verify(tmp_path, manifest, 2)["case"] == name


@pytest.mark.parametrize("shards", [None, []])
def test_missing_model(tmp_path: Path, manifest: Record, shards: list[object] | None):
    manifest["cases"][0]["model_shards"] = shards
    assert "model_shards" in _verify(tmp_path, manifest, 2)["error"]


def test_model_free(tmp_path: Path, manifest: Record):
    manifest["cases"][0].update(model_family=None, model_shards=[], quantization=None)
    _verify(tmp_path, manifest, 0)


def _external(path: str, size: int = 4) -> Record:
    return {"path": path, "size": size, "sha256": hashlib.sha256(b"x" * size).hexdigest(), "dimensions": None}


def test_source_model_identity_is_validated_without_bundling_checkpoint(tmp_path: Path, manifest: Record):
    source = {
        "repository": "Qwen/Qwen3.8-Flash-Next",
        "revision": "a" * 40,
        "quantization": "BF16",
        "model_shards": [_external("model-00001-of-00002.safetensors")],
        "tokenizer": [_external("tokenizer.json")],
        "template": [_external("chat_template.jinja")],
    }
    case = manifest["cases"][0]
    case.update(model_family="flash-next", quantization="BF16", model_shards=[], source_model=source)
    _verify(tmp_path, manifest, 0)
    changes: list[tuple[dict[str, object], str]] = [
        ({"revision": "short"}, "source_model.revision"),
        ({"quantization": "Q4_K_M"}, "differs from case"),
        ({"model_shards": []}, "requires model_shards"),
        ({"model_shards": [_external("same"), _external("same")]}, "duplicate"),
        ({"repository": None}, "source_model.repository"),
    ]
    for change, message in changes:
        broken = json.loads(json.dumps(manifest))
        broken["cases"][0]["source_model"].update(change)
        assert message in _verify(tmp_path, broken, 2)["error"]
    broken = json.loads(json.dumps(manifest))
    broken["cases"][0].update(model_family=None, quantization=None, model_shards=[])
    assert "source_model requires model_family" in _verify(tmp_path, broken, 2)["error"]


@pytest.mark.parametrize("field", ["model_shards", "quantization"])
def test_missing_family(tmp_path: Path, manifest: Record, field: str):
    case = manifest["cases"][0]
    value = case[field]
    case.update(model_family=None, model_shards=[], quantization=None)
    case[field] = value
    error = _verify(tmp_path, manifest, 2)
    assert error["case"] == "double"
    assert field in error["error"]


@pytest.mark.parametrize("key", ["licence", "expected_files", "sha256"])
def test_schema_before_selection_and_hashing(tmp_path: Path, manifest: Record, key: str):
    # Reading the selected shard first would report a hash mismatch instead of the schema error.
    (tmp_path / "model/shard").write_bytes(b"\x03")
    other: Record = {**manifest["cases"][0], "id": "other"}
    if key == "licence":
        del other[key]
    elif key == "expected_files":
        other[key] = []
    else:
        other["inputs"] = [{**other["inputs"][0], "sha256": "invalid"}]
    manifest["cases"].append(other)
    error = _verify(tmp_path, manifest, 2, "--case", "double")
    assert error["case"] == "other"
    assert key in error["error"]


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

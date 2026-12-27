"""Unit tests for indexed safetensors reading and error-path validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from engine.safetensors import checkpoint_files, read_headers, read_index, read_json


def _write_shard(path: Path, header: dict[str, object], payload: bytes) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def _write_index(root: Path, weight_map: dict[str, str], total_size: int) -> Path:
    idx = root / "consolidated.safetensors.index.json"
    idx.write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}))
    return idx


def test_read_index_and_headers_valid(tmp_path: Path) -> None:
    _write_shard(
        tmp_path / "model-00001-of-00001.safetensors",
        {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        b"\x00" * 8,
    )
    _write_index(tmp_path, {"w": "model-00001-of-00001.safetensors"}, 8)
    idx = read_index(tmp_path)
    tensors = read_headers(idx)
    assert len(tensors) == 1
    assert tensors[0].name == "w"
    assert tensors[0].nbytes == 8


def test_read_json_rejects_duplicate_keys_and_nan(tmp_path: Path) -> None:
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate"):
        read_json(dup)

    nan = tmp_path / "nan.json"
    nan.write_text('{"a": NaN}')
    with pytest.raises(ValueError, match="invalid JSON number"):
        read_json(nan)


def test_read_index_error_paths(tmp_path: Path) -> None:
    # Missing shard file
    _write_index(tmp_path, {"w": "missing.safetensors"}, 8)
    with pytest.raises(ValueError, match="missing indexed shard"):
        read_index(tmp_path)

    # Path traversal in shard name
    _write_index(tmp_path, {"w": "../escape.safetensors"}, 8)
    with pytest.raises(ValueError, match="invalid shard entry"):
        read_index(tmp_path)

    # Negative total_size
    _write_index(tmp_path, {"w": "a.safetensors"}, -1)
    with pytest.raises(ValueError, match="invalid total_size"):
        read_index(tmp_path)


def test_read_headers_error_paths(tmp_path: Path) -> None:
    shard = tmp_path / "model-00001-of-00001.safetensors"
    _write_index(tmp_path, {"w": shard.name}, 8)

    # Truncated / oversized header length
    shard.write_bytes(struct.pack("<Q", 9999) + b"{}")
    with pytest.raises(ValueError, match="invalid header length"):
        read_headers(read_index(tmp_path))

    # Unsupported dtype
    _write_shard(shard, {"w": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}}, b"\x00" * 8)
    with pytest.raises(ValueError, match="invalid dtype"):
        read_headers(read_index(tmp_path))

    # Byte-length mismatch vs shape * width
    _write_shard(shard, {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 4]}}, b"\x00" * 8)
    with pytest.raises(ValueError, match="wrong span length"):
        read_headers(read_index(tmp_path))

    # Offset past EOF
    _write_shard(shard, {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}, b"\x00" * 4)
    with pytest.raises(ValueError, match="payload size mismatch"):
        read_headers(read_index(tmp_path))


def test_transformers_index_and_i64_metadata(tmp_path: Path):
    shard = tmp_path / "weights.safetensors"
    _write_shard(shard, {"ids": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}}, bytes(8))
    index = tmp_path / "model.safetensors.index.json"
    record = {"weight_map": {"ids": shard.name}, "metadata": {"total_size": 8.0}}
    index.write_text(json.dumps(record))
    for path in (tmp_path, shard, index):
        assert checkpoint_files(path) == (shard, index, tmp_path / "config.json")
        assert read_headers(read_index(path))[0].dtype == "I64"
    index.write_text(json.dumps({**record, "metadata": {"total_size": 8.1}}))
    with pytest.raises(ValueError, match="total_size"):
        read_index(index)
    _write_index(tmp_path, {"ids": shard.name}, 8)
    with pytest.raises(ValueError, match="expected one"):
        read_index(tmp_path)

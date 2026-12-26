"""Tests for architecture-independent DFlash 2 helpers in engine/models/shared/dflash.py."""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING

import pytest

from engine.models.shared.dflash import (
    DFLASH_FILES,
    dflash_hidden_size,
    find_dflash_dir,
    is_dflash_dir,
    read_dflash_shapes,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_safetensors(path: Path, header: dict[str, object]) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_dflash_discovery_and_header_reading(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"")
    assert find_dflash_dir(model) is None

    df = tmp_path / "dflash"
    df.mkdir()
    assert not is_dflash_dir(df)

    (df / "dflash-manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="one file a tensor"):
        is_dflash_dir(df)
    (df / "dflash-manifest.json").unlink()

    _write_safetensors(
        df / DFLASH_FILES[0],
        {
            "__metadata__": {"format": "pt"},
            "fc.weight": {"dtype": "BF16", "shape": [2048, 10240], "data_offsets": [0, 0]},
            "candidate_selector.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]},
        },
    )
    (df / DFLASH_FILES[1]).write_text(json.dumps({"hidden_size": 2048}))

    assert is_dflash_dir(df)
    assert find_dflash_dir(model) == df
    assert read_dflash_shapes(df) == {"fc.weight": (2048, 10240)}
    assert dflash_hidden_size(df) == 2048

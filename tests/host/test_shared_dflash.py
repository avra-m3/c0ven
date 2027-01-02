"""Tests for architecture-independent DFlash 2 helpers in engine/models/shared/dflash.py."""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING

import pytest

from engine.models.qwen4exp.draft import read_shapes
from engine.models.shared.dflash import (
    DFLASH_FILES,
    DraftKind,
    classify_draft_dir,
    dflash_hidden_size,
    find_dflash_dir,
    is_dflash_dir,
    read_dflash_shapes,
    require_dflash_or_mtp,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_safetensors(path: Path, header: dict[str, object] | str, payload: bytes = b"") -> None:
    raw = header.encode("utf-8") if isinstance(header, str) else json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def test_dflash_discovery_and_header_reading(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"")
    assert find_dflash_dir(model) is None

    df = tmp_path / "dflash"
    df.mkdir()
    assert classify_draft_dir(df) is DraftKind.NONE
    assert not is_dflash_dir(df)
    with pytest.raises(FileNotFoundError, match="no drafter"):
        require_dflash_or_mtp(df)

    # MTP manifest alone is MTP.
    (df / "mtp-manifest.json").write_text("{}")
    assert classify_draft_dir(df) is DraftKind.MTP
    assert not is_dflash_dir(df)
    assert require_dflash_or_mtp(df) is DraftKind.MTP

    # Legacy split manifest takes precedence over MTP manifest.
    (df / "dflash-manifest.json").write_text("{}")
    assert classify_draft_dir(df) is DraftKind.DFLASH_LEGACY
    with pytest.raises(FileNotFoundError, match="one file a tensor"):
        is_dflash_dir(df)
    with pytest.raises(FileNotFoundError, match="one file a tensor"):
        read_shapes(df)
    (df / "dflash-manifest.json").unlink()

    # Partial DFlash (weights without config) is skipped by auto-discovery, refused by explicit selection.
    _write_safetensors(
        df / DFLASH_FILES[0],
        {
            "__metadata__": {"format": "pt"},
            "fc.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "candidate_selector.predecessor_codebook.weight": {
                "dtype": "BF16",
                "shape": [2, 2],
                "data_offsets": [8, 16],
            },
        },
        payload=b"\x00" * 16,
    )
    assert classify_draft_dir(df) is DraftKind.DFLASH_PARTIAL
    assert find_dflash_dir(model) is None
    with pytest.raises(FileNotFoundError, match=r"missing config\.json"):
        read_shapes(df)

    # Complete DFlash wins over MTP manifest.
    (df / DFLASH_FILES[1]).write_text(json.dumps({"hidden_size": 2048}))
    assert classify_draft_dir(df) is DraftKind.DFLASH
    assert is_dflash_dir(df)
    assert find_dflash_dir(model) == df
    assert read_dflash_shapes(df) == {"fc.weight": (2, 2), "candidate_selector.predecessor_codebook": (2, 2)}
    with pytest.raises(ValueError, match="missing dflash_config"):
        read_shapes(df)
    assert dflash_hidden_size(df) == 2048


def test_read_dflash_shapes_rejects_malformed_headers(tmp_path: Path) -> None:
    df = tmp_path / "dflash"
    df.mkdir()
    (df / DFLASH_FILES[1]).write_text(json.dumps({"hidden_size": 2048}))
    weights = df / DFLASH_FILES[0]

    # Duplicate key.
    _write_safetensors(
        weights,
        '{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}',
        payload=b"\x00" * 4,
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_dflash_shapes(df)

    # Out-of-bounds offset.
    _write_safetensors(
        weights,
        {"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 16]}},
        payload=b"\x00" * 4,
    )
    with pytest.raises(ValueError, match="out of bounds"):
        read_dflash_shapes(df)

    # Truncated header.
    weights.write_bytes(struct.pack("<Q", 64) + b"{}")
    with pytest.raises(ValueError, match="invalid safetensors header length"):
        read_dflash_shapes(df)

"""Model-agnostic DFlash 2 directory discovery, config reading and safetensors header parsing (ADR-0067, ADR-0107)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, cast

DFLASH_FILES = ("model.safetensors", "config.json")
"""DFlash 2's published files in its directory (core/models/shared/dflash_loader.h)."""
DFLASH_UNUSED = "candidate_selector."
"""The checkpoint's candidate selector, which the core does not load (ADR-0050 item 5)."""
DFLASH_RING = 2112
"""K and V cells a slot keeps per DFlash 2 layer."""


def split_layout_error(directory: Path) -> FileNotFoundError:
    """Error for the retired one-file-per-tensor DFlash layout."""
    return FileNotFoundError(
        f"{directory} holds DFlash 2 split one file a tensor, which is no longer read: put the drafter's "
        "model.safetensors and config.json there (MODEL_FILES.md)"
    )


def is_dflash_dir(directory: Path) -> bool:
    """True when `directory` holds published model.safetensors and config.json; raises on legacy split manifests."""
    if all((directory / name).is_file() for name in DFLASH_FILES):
        return True
    if (directory / "dflash-manifest.json").is_file():
        raise split_layout_error(directory)
    return False


def find_dflash_dir(model: Path) -> Path | None:
    """Return `model.parent / 'dflash'` if it holds published DFlash 2 files, else None."""
    dflash = model.parent / "dflash"
    return dflash if is_dflash_dir(dflash) else None


def read_dflash_shapes(directory: Path) -> dict[str, tuple[int, ...]]:
    """Read tensor shapes from DFlash 2's `model.safetensors` header, excluding metadata and candidate selector."""
    weights = directory / DFLASH_FILES[0]
    with weights.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = cast("dict[str, dict[str, Any]]", json.loads(f.read(n)))
    return {
        name: tuple(t["shape"])
        for name, t in header.items()
        if name != "__metadata__" and not name.startswith(DFLASH_UNUSED)
    }


def dflash_hidden_size(directory: Path) -> object:
    """Read `hidden_size` from DFlash 2's `config.json`."""
    return cast("dict[str, object]", json.loads((directory / DFLASH_FILES[1]).read_text())).get("hidden_size")

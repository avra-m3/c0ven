"""Model-agnostic DFlash 2 directory discovery, config reading and safetensors header parsing (ADR-0067, ADR-0107)."""

from __future__ import annotations

import json
import math
import struct
from enum import Enum
from pathlib import Path
from typing import Any, cast

DFLASH_FILES = ("model.safetensors", "config.json")
"""DFlash 2's published files in its directory (core/models/shared/dflash_loader.h)."""
DFLASH_UNUSED = "candidate_selector."
"""The checkpoint's candidate selector, which the core does not load (ADR-0050 item 5)."""
DFLASH_RING = 2112
"""K and V cells a slot keeps per DFlash 2 layer."""
_MAX_HEADER_BYTES = 64 * 1024 * 1024
# Row splits on Q/K/V and gate/up; column splits on attention output and down.
_SPLIT = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def draft_weight_bytes(name: str, shape: tuple[int, ...], cards: int) -> int:
    """Per-card bytes for one loaded draft tensor. Widen norms and convolution kernels to F32.
    Supply the checkpoint name, dimensions and a positive card count compatible with the projection split."""
    values = math.prod(shape)
    if "norm" in name or name.endswith("base_kernel"):
        return values * 4
    return values * 2 // cards if name.endswith(_SPLIT) else values * 2


def dflash_ring_bytes(shapes: dict[str, tuple[int, ...]], cards: int, value_bytes: int) -> int:
    """Per-card K and V ring bytes for one slot. Each layer's K projection splits evenly across cards.
    Supply the validated tensor shapes, positive card count and bytes per stored K or V value."""
    rows = (shape[0] for name, shape in shapes.items() if name.endswith("self_attn.k_proj.weight"))
    return sum(2 * DFLASH_RING * (width // cards) * value_bytes for width in rows)


class DraftKind(Enum):
    """Unified drafter directory classification matching core/models/shared/dflash_loader.h."""

    DFLASH = "dflash"
    DFLASH_PARTIAL = "dflash_partial"
    DFLASH_LEGACY = "dflash_legacy"
    MTP = "mtp"
    NONE = "none"


def split_layout_error(directory: Path) -> FileNotFoundError:
    """Error for the retired one-file-per-tensor DFlash layout."""
    return FileNotFoundError(
        f"{directory} holds DFlash 2 split one file a tensor, which is no longer read: put the drafter's "
        "model.safetensors and config.json there (MODEL_FILES.md)"
    )


def classify_draft_dir(directory: Path) -> DraftKind:
    """Classify a drafter directory with the same precedence as the core loader."""
    has_weights = (directory / DFLASH_FILES[0]).is_file()
    has_config = (directory / DFLASH_FILES[1]).is_file()
    if has_weights and has_config:
        return DraftKind.DFLASH
    if (directory / "dflash-manifest.json").is_file():
        return DraftKind.DFLASH_LEGACY
    if has_weights or has_config:
        return DraftKind.DFLASH_PARTIAL
    if (directory / "mtp-manifest.json").is_file():
        return DraftKind.MTP
    return DraftKind.NONE


def require_dflash_or_mtp(directory: Path) -> DraftKind:
    """Classify an explicitly requested drafter directory, raising on legacy, partial or absent layouts."""
    kind = classify_draft_dir(directory)
    if kind is DraftKind.DFLASH_LEGACY:
        raise split_layout_error(directory)
    if kind is DraftKind.DFLASH_PARTIAL:
        missing = DFLASH_FILES[1] if (directory / DFLASH_FILES[0]).is_file() else DFLASH_FILES[0]
        raise FileNotFoundError(f"{directory} is an incomplete DFlash 2 directory: missing {missing}")
    if kind is DraftKind.NONE:
        raise FileNotFoundError(f"no drafter in {directory}")
    return kind


def is_dflash_dir(directory: Path) -> bool:
    """True when `directory` holds published model.safetensors and config.json; raises on legacy split manifests."""
    kind = classify_draft_dir(directory)
    if kind is DraftKind.DFLASH_LEGACY:
        raise split_layout_error(directory)
    return kind is DraftKind.DFLASH


def find_dflash_dir(model: Path) -> Path | None:
    """Find a published dflash/ in the model directory or beside the model file, else None.
    Raise FileNotFoundError for the retired split manifest."""
    dflash = (model if model.is_dir() else model.parent) / "dflash"
    return dflash if is_dflash_dir(dflash) else None


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def read_dflash_shapes(
    directory: Path, *, expected: dict[str, tuple[int, ...]] | None = None
) -> dict[str, tuple[int, ...]]:
    """Read the directory's model.safetensors header, excluding metadata and the unused candidate selector.
    With expected, require those exact BF16 tensors, dimensions and byte lengths.
    Raise ValueError on malformed or incompatible headers and OSError on I/O."""

    weights = directory / DFLASH_FILES[0]
    file_size = weights.stat().st_size
    if file_size < 8:
        raise ValueError(f"{weights}: no safetensors header")
    with weights.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n == 0 or n > _MAX_HEADER_BYTES or n > file_size - 8:
            raise ValueError(f"{weights}: invalid safetensors header length {n}")
        raw = f.read(n)
    if len(raw) != n:
        raise ValueError(f"{weights}: short safetensors header")
    parsed: object = json.loads(raw, object_pairs_hook=_strict_object_pairs)
    if not isinstance(parsed, dict):
        raise ValueError(f"{weights}: safetensors header must be an object")
    payload_size = file_size - (8 + n)
    shapes: dict[str, tuple[int, ...]] = {}
    for name, entry in cast("dict[str, object]", parsed).items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{weights}: {name} entry must be an object")
        meta = cast("dict[str, object]", entry)
        shape = meta.get("shape")
        if not isinstance(shape, list) or not all(_is_nonneg_int(d) for d in cast("list[object]", shape)):
            raise ValueError(f"{weights}: {name} has invalid shape")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(cast("list[object]", offsets)) != 2
            or not _is_nonneg_int(cast("list[object]", offsets)[0])
            or not _is_nonneg_int(cast("list[object]", offsets)[1])
        ):
            raise ValueError(f"{weights}: {name} has invalid data_offsets")
        begin, end = cast("tuple[int, int]", tuple(cast("list[int]", offsets)))
        if end < begin or end > payload_size:
            raise ValueError(f"{weights}: {name} data_offsets out of bounds")
        if not name.startswith(DFLASH_UNUSED):
            dims = tuple(cast("list[int]", shape))
            if expected is not None and (
                expected.get(name) != dims or meta.get("dtype") != "BF16" or end - begin != 2 * math.prod(dims)
            ):
                raise ValueError(f"{weights}: incompatible DFlash 2 tensor {name}")
            shapes[name] = dims
    if expected is not None and (missing := expected.keys() - shapes.keys()):
        raise ValueError(f"{weights}: missing DFlash 2 tensor {min(missing)}")
    return shapes


def dflash_hidden_size(directory: Path) -> object:
    """Read `hidden_size` from DFlash 2's `config.json`."""
    return cast("dict[str, object]", json.loads((directory / DFLASH_FILES[1]).read_text())).get("hidden_size")

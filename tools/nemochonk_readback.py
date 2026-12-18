"""Check NemoChonk expert readbacks against the original checkpoint on CPU."""

import json
import re
from collections import Counter
from collections.abc import Callable
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tools.nemochonk_dequant import dequant_mxfp4


def _pairs(output: Path) -> dict[tuple[str, str], str]:
    tiers: dict[tuple[str, str], str] = {}
    for path in sorted(output.iterdir()):
        match = re.fullmatch(r"(gpu|host|disk)-(0|[1-9][0-9]*)-(0|[1-9][0-9]*)\.(packed|f32)", path.name)
        if not match or not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid readback: {path}")
        tier, layer, expert, kind = match.groups()
        if tiers.setdefault((layer, expert), tier) != tier:
            raise ValueError(f"duplicate expert across tiers: {path}")
        other = ".packed" if kind == "f32" else ".f32"
        if not path.with_suffix(other).is_file():
            raise ValueError(f"{path}: missing {other} companion")
    counts = Counter(tiers.values())
    for tier in ("gpu", "host", "disk"):
        if counts[tier] < 2:
            raise ValueError(f"{tier}: expected at least two experts, got {counts[tier]}")
    return tiers


def checkpoint_reader(model: Path) -> Callable[[str], npt.NDArray[np.uint8]]:
    """Read a named U8 matrix from model by file offset. Raise on invalid spans or I/O errors."""
    mapping = json.loads((model / "consolidated.safetensors.index.json").read_bytes())["weight_map"]

    @cache
    def header(path: Path) -> tuple[int, dict[str, Any]]:
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            return 8 + size, json.loads(f.read(size))

    def read(name: str) -> npt.NDArray[np.uint8]:
        path = model / mapping[name]
        base, entries = header(path)
        entry = entries[name]
        start, end = entry["data_offsets"]
        rows, cols = entry["shape"]
        if entry["dtype"] != "U8" or min(rows, cols) <= 0 or start < 0 or end - start != rows * cols:
            raise ValueError(f"{name}: invalid U8 span")
        with path.open("rb") as f:
            f.seek(base + start)
            data = f.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"{name}: short read")
        return np.frombuffer(data, np.uint8).reshape(rows, cols)

    return read


def verify(model: Path, output: Path) -> None:
    """Check two or more distinct experts per tier in output against model.

    Both paths are read-only directories. Print hashes and bit comparisons.
    Raise ValueError on invalid readbacks or differences. File and checkpoint
    lookup errors propagate.
    """
    pairs = _pairs(output)
    read = checkpoint_reader(model)
    for (layer, expert), tier in pairs.items():
        stem = output / f"{tier}-{layer}-{expert}"
        prefix = f"layers.{layer}.experts.{expert}"
        source = [read(f"{prefix}.{w}.{field}") for w in ("w1", "w2") for field in ("weight", "weight_scale")]
        expected = b"".join(source)
        packed = stem.with_suffix(".packed").read_bytes()
        src_hash, got_hash = sha256(expected).hexdigest(), sha256(packed).hexdigest()
        print(f"{stem.name} packed source_sha256={src_hash} readback_sha256={got_hash}")
        if expected != packed:
            first = next(
                (i for i, (a, b) in enumerate(zip(expected, packed, strict=False)) if a != b),
                min(len(expected), len(packed)),
            )
            raise ValueError(
                f"{stem.name}: packed mismatch at byte {first}, expected {len(expected)} bytes, got {len(packed)}"
            )

        raw = stem.with_suffix(".f32").read_bytes()
        size = 8 * (source[0].size + source[2].size)
        if len(raw) != size:
            raise ValueError(f"{stem.name}: expected {size} f32 bytes, got {len(raw)}")
        bits = np.frombuffer(raw, "<u4")
        errors: list[str] = []
        for w, offset in (("w1", 0), ("w2", 2)):
            cpu = dequant_mxfp4(*source[offset : offset + 2]).view(np.uint32).ravel()
            gpu, bits = bits[: cpu.size], bits[cpu.size :]
            diff = cpu != gpu
            count = np.count_nonzero(diff)
            print(
                f"{stem.name} {w} compared={cpu.size} mismatches={count} "
                f"cpu_sha256={sha256(cpu).hexdigest()} gpu_sha256={sha256(gpu).hexdigest()}"
            )
            if count:
                i = diff.argmax()
                errors.append(f"{w}[{i}] cpu=0x{cpu[i]:08x} gpu=0x{gpu[i]:08x}")
        if errors:
            raise ValueError(f"{stem.name}: " + "; ".join(errors))

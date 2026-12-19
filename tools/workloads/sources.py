"""Pinned inputs for the offline coding workload sampler."""

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

REVISION = "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8"
SWE = f"https://huggingface.co/datasets/nvidia/Open-SWE-Traces/resolve/{REVISION}"
CATALOG = f"https://huggingface.co/api/datasets/nvidia/Open-SWE-Traces/revision/{REVISION}?blobs=true"
TRACE = "https://huggingface.co/datasets/UW-SyFI/TraceLab/resolve/v0.0.2"
MODEL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540"
PARTITIONS = {
    "default": "qwen38_flash_next/scale-swe/train-00000-of-00007.parquet",
    "medium": "qwen38_flash_next/swe-rebench-v2/thinking-medium/train-00000-of-00008.parquet",
}
FILES = {
    "default.parquet": (
        SWE,
        "3d7de59f88baec7c9cac9724395c714f65d7c086754596d672488a9baf86084c",
    ),
    "medium.parquet": (
        SWE,
        "8fa30bf0ab0c6b1bbe5212b01de39c79c0ae7b35f1dd51df5b49d50008b118fa",
    ),
    "rounds.parquet": (
        f"{TRACE}/data/v0.0.2/rounds/train.parquet",
        "cb8c2b1d23307090c8057c747f955663bacde16a49f84a3c5071a1e2e96a7ab8",
    ),
    "tool_calls.parquet": (
        f"{TRACE}/data/v0.0.2/tool_calls/train.parquet",
        "7186e0d86d3d870e5b374cc29678a4754fcb789ebee4f5ad86461dd02db6f68b",
    ),
    "timing_events.parquet": (
        f"{TRACE}/data/v0.0.2/timing_events/train.parquet",
        "a207499989d4f004a6807698c33ad6da57cd30fd45404188bf8593fc4d3b9296",
    ),
    "tokenizer.json": (f"{MODEL}/tokenizer.json", "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
    "chat_template.jinja": (
        f"{MODEL}/chat_template.jinja",
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    ),
}


def _split(cache: Path, download: bool) -> str:
    # Several harnesses use identical partition names. The pinned LFS objects identify exactly one split.
    catalog = cache / "catalog.json"
    if download and not catalog.exists():
        with urllib.request.urlopen(CATALOG, timeout=60) as response:
            catalog.write_bytes(response.read())
    data = json.loads(catalog.read_bytes())
    paths = {s["lfs"]["sha256"]: s["rfilename"] for s in data["siblings"] if s.get("lfs")}
    splits = {paths[FILES[f"{p}.parquet"][1]].split("/")[1] for p in PARTITIONS}
    if data["sha"] != REVISION or len(splits) != 1:
        raise ValueError("inconsistent dataset revision or split")
    split = splits.pop()
    if not split.isalnum() or any(
        paths[FILES[f"{p}.parquet"][1]] != f"data/{split}/{path}" for p, path in PARTITIONS.items()
    ):
        raise ValueError("unexpected partition path")
    return split


def prepare(cache: Path, download: bool, restore: bool = False) -> str:
    """Check pinned files under cache (only replay data for restore). Return split. Fetch only with download."""
    cache.mkdir(parents=True, exist_ok=True)
    split = _split(cache, download)
    for name, (url, digest) in FILES.items():
        if url == SWE:
            url = f"{SWE}/data/{split}/{PARTITIONS[Path(name).stem]}"
        elif restore:
            continue
        path = cache / name
        target = path
        if download and not path.exists():
            target = path.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:
                shutil.copyfileobj(response, out)
        with target.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"{name}: SHA-256 mismatch")
        if target != path:
            target.replace(path)
    return split

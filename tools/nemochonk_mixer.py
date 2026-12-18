"""Shared reference validation and memory guard for Nano mixer comparisons."""

import argparse
import json
import os
import resource
import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import torch
import transformers
from safetensors import safe_open

from tools.check_nemochonk_hc import _DUMPS as _BASE
from tools.check_nemochonk_hc import _MANIFEST as _BASE_SHA
from tools.check_nemochonk_hc import _TOKENS
from tools.nemochonk_inventory import REV, ROOT
from tools.nemochonk_reference import PIN, _digest, _memory, _swap

_L2 = 0.015
_PEAK = 0.12
_Action = Callable[[Path, list[int], list[safe_open]], None]


def _reference(stack: ExitStack, directory: Path, digest: str, tag: str) -> tuple[str, list[int], list[safe_open]]:
    path = directory / "manifest.json"
    sha = _digest(path)
    if sha != digest or _digest(_BASE / "manifest.json") != _BASE_SHA:
        raise ValueError("unexpected reference manifest")
    base_files = json.loads((_BASE / "manifest.json").read_text())["files"]
    manifest = json.loads(path.read_text())
    if manifest["checkpoint"] != REV or manifest["transformers_commit"] != PIN:
        raise ValueError("unexpected checkpoint or Transformers revision")
    hf = Path(transformers.__file__).parent / "models/mistral5_nemochonk"
    # Check the exact capture scripts archived beside these dumps, independent of later hook additions.
    for base, group in ((ROOT, "sha256"), (hf, "reference_sources"), (directory, "harness")):
        for name, expected in manifest[group].items():
            if _digest(base / name) != expected:
                raise ValueError(f"hash mismatch: {base / name}")
    pattern = manifest["schedule"]
    layers = [i for i, symbol in enumerate(pattern) if symbol == tag]
    if (
        len(layers) != {"M": 32, "*": 8}[tag]
        or pattern != json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    ):
        raise ValueError("unexpected mixer schedule")
    dumps = []
    matched = 0
    for step in range(len(_TOKENS)):
        path = directory / f"step-{step}.safetensors"
        if _digest(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"hash mismatch: {path}")
        dumps.append(stack.enter_context(safe_open(path, framework="pt", device="cpu")))
        original = _BASE / path.name
        if _digest(original) != base_files[path.name]["sha256"]:
            raise ValueError(original)
        with safe_open(original, framework="pt", device="cpu") as saved:
            for name in sorted(saved.keys()):
                a, b = saved.get_tensor(name), dumps[-1].get_tensor(name)
                if (
                    a.dtype != b.dtype
                    or a.shape != b.shape
                    or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                ):
                    raise ValueError(f"hook changed step {step} {name}")
                matched += 1
    if matched != 2368:
        raise ValueError(f"expected 2368 original tensors, got {matched}")
    print("original tensors bitwise identical", matched)
    return sha, layers, dumps


def _tensor(data: safe_open, key: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    x = data.get_tensor(key)
    if x.shape != (1, *shape) or x.dtype != dtype or not x.isfinite().all():
        raise ValueError(f"{key}: got {tuple(x.shape)} {x.dtype}, expected finite {(1, *shape)} {dtype}")
    return x[0]


def _read(f: BinaryIO, ref: torch.Tensor) -> torch.Tensor:
    buf = bytearray(ref.nbytes)
    if f.readinto(buf) != len(buf):
        raise EOFError(f"{f.name} at byte {f.tell()}")
    return torch.frombuffer(buf, dtype=ref.dtype).view_as(ref)


@torch.inference_mode()
def _run(
    description: str | None,
    directory: Path,
    digest: str,
    tag: str,
    *,
    prepare: _Action,
    check: _Action,
    long_reference: Callable[[ExitStack], tuple[str, list[int], list[safe_open]]] | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("mode", choices=["prepare", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mem-floor", type=int, default=5, help="minimum available GiB")
    if long_reference:
        parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    low = _memory()
    floor = (args.mem_floor << 30) + (512 << 20)
    if args.mem_floor < 5 or low < floor or torch.version.cuda is not None:
        raise RuntimeError("need CPU torch and memory above the 5 GiB floor")
    stop = threading.Event()

    def guard() -> None:
        nonlocal low
        while not stop.wait(0.05):
            low = min(low, _memory())
            if low < floor:
                print("memory guard", low, _swap(), flush=True)
                os._exit(1)

    before = _swap()
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        with ExitStack() as stack:
            if long_reference and args.long:
                if low < floor + (5 << 30):
                    raise RuntimeError("insufficient memory for long reference and projections")
                sha, layers, dumps = long_reference(stack)
            else:
                sha, layers, dumps = _reference(stack, directory, digest, tag)
            print("manifest.sha256", sha)
            receipt = args.directory / "manifest.sha256"
            if args.mode == "prepare":
                prepare(args.directory, layers, dumps)
                receipt.write_text(sha + "\n")
            else:
                if receipt.read_text().strip() != sha:
                    raise ValueError("reference manifest changed since prepare")
                check(args.directory, layers, dumps)
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())

"""Prepare Nano GDP inputs or check isolated and chained harness output against CPU HF dumps."""

import argparse
import json
import math
import os
import resource
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import torch
import transformers
from safetensors import safe_open

from tools.check_nemochonk_hc import _DUMPS as _BASE
from tools.check_nemochonk_hc import _MANIFEST as _BASE_SHA
from tools.check_nemochonk_hc import _TOKENS, _error
from tools.nemochonk_inventory import REV, ROOT
from tools.nemochonk_reference import PIN, _digest, _memory, _swap

_DUMPS = ROOT / "reference-5c-gdp"
_MANIFEST = "44f72d89595f13de977880c4fd7b4a24e59a235a357f73d2430a29530a504c27"
_L2 = 0.015
_PEAK = 0.12


def _reference(stack: ExitStack) -> tuple[str, list[int], list[safe_open]]:
    path = _DUMPS / "manifest.json"
    sha = _digest(path)
    if sha != _MANIFEST or _digest(_BASE / "manifest.json") != _BASE_SHA:
        raise ValueError("unexpected reference manifest")
    base_files = json.loads((_BASE / "manifest.json").read_text())["files"]
    manifest = json.loads(path.read_text())
    if manifest["checkpoint"] != REV or manifest["transformers_commit"] != PIN:
        raise ValueError("unexpected checkpoint or Transformers revision")
    hf = Path(transformers.__file__).parent / "models/mistral5_nemochonk"
    # Check the exact capture scripts archived beside these dumps, independent of later hook additions.
    for base, group in ((ROOT, "sha256"), (hf, "reference_sources"), (_DUMPS, "harness")):
        for name, expected in manifest[group].items():
            if _digest(base / name) != expected:
                raise ValueError(f"hash mismatch: {base / name}")
    pattern = manifest["schedule"]
    layers = [i for i, symbol in enumerate(pattern) if symbol == "M"]
    if len(layers) != 32 or pattern != json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]:
        raise ValueError("unexpected GDP schedule")
    dumps = []
    matched = 0
    for step in range(len(_TOKENS)):
        path = _DUMPS / f"step-{step}.safetensors"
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
    print("original tensors bitwise identical", matched)
    return sha, layers, dumps


def _tensor(data: safe_open, key: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    x = data.get_tensor(key)
    if x.shape != (1, *shape) or x.dtype != dtype or not x.isfinite().all():
        raise ValueError(f"{key}: got {tuple(x.shape)} {x.dtype}, expected finite {(1, *shape)} {dtype}")
    return x[0]


def _cache(data: safe_open, i: int) -> tuple[torch.Tensor, torch.Tensor]:
    # HF stores channels before time and keys before values. Time stays oldest first.
    conv = _tensor(data, f"gdp.{i}.conv", (16896, 4))
    state = _tensor(data, f"gdp.{i}.state", (24, 128, 64), torch.float32)
    return conv.T.contiguous(), state.transpose(1, 2).contiguous()


def _prepare(out: Path, layers: list[int], dumps: list[safe_open]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src:
        for i in layers:
            for step, tokens in enumerate(_TOKENS):
                x = _tensor(dumps[step], f"gdp.{i}.input", (tokens, 3072))
                src.write(x.view(torch.uint8).numpy())
                if step:
                    for value in _cache(dumps[step - 1], i):
                        src.write(value.view(torch.uint8).numpy())
        print("layers", len(layers), "steps", len(dumps), "input_bytes", src.tell())


def _read(f: BinaryIO, ref: torch.Tensor) -> torch.Tensor:
    buf = bytearray(ref.nbytes)
    if f.readinto(buf) != len(buf):
        raise EOFError(f"{f.name} at byte {f.tell()}")
    return torch.frombuffer(buf, dtype=ref.dtype).view_as(ref)


def _check(out: Path, layers: list[int], dumps: list[safe_open]) -> None:
    rows = []
    with (out / "output.bin").open("rb") as gpu:
        for i in layers:
            for step, tokens in enumerate(_TOKENS):
                data = dumps[step]
                conv, state = _cache(data, i)
                fields = {
                    "mixer": _tensor(data, f"mixer.{i}", (tokens, 3072)),
                    "conv": conv,
                    "state": state,
                    "gated": _tensor(data, f"gdp.{i}.gated", (tokens, 1536)),
                    "projected": _tensor(data, f"gdp.{i}.projected", (tokens, 16896)),
                }
                for mode in ("isolated", "chained"):
                    errors = {name: _error(ref, _read(gpu, ref)) for name, ref in fields.items()}
                    if not all(math.isfinite(x) for error in errors.values() for x in error):
                        raise ValueError(f"nonfinite error at {i} {step} {mode}")
                    mixer = errors["mixer"]
                    score = max(mixer.rel_l2 / _L2, mixer.peak_rms / _PEAK)
                    row = f"layer={i} step={step} mode={mode} " + " ".join(
                        f"{k}={e.rel_l2:.9g}/{e.peak_rms:.9g}/{e.rmse:.9g}" for k, e in errors.items()
                    )
                    rows.append((score, row))
        if gpu.read(1):
            raise ValueError("trailing bytes in output.bin")
    print(f"relL2/peak_over_RMS/RMSE, worst mixer tolerance ratio first (limits {_L2}/{_PEAK})")
    for _, row in sorted(rows, reverse=True):
        print(row)
    failed = sum(score > 1 for score, _ in rows)
    print("rows", len(rows), "failures", failed)
    if failed or len(rows) != 512:
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mem-floor", type=int, default=5, help="minimum available GiB")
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
            sha, layers, dumps = _reference(stack)
            print("manifest.sha256", sha)
            receipt = args.directory / "manifest.sha256"
            if args.mode == "prepare":
                _prepare(args.directory, layers, dumps)
                receipt.write_text(sha + "\n")
            else:
                if receipt.read_text().strip() != sha:
                    raise ValueError("reference manifest changed since prepare")
                _check(args.directory, layers, dumps)
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

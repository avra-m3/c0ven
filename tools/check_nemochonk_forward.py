"""Prepare fixed Nano inputs or check forward and greedy outputs against pinned CPU HF dumps.

Little-endian files in DIR: tokens.bin is the int32 prompt followed by all but the last
HF prediction. logits.bin holds one FP32 vocabulary row per step (last prompt position,
then each decode). residuals.bin holds BF16 [tokens,3,3072] after each schedule entry
0..71 within each step. greedy.bin holds one int32 top candidate per fixed step.
"""

import argparse
import hashlib
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from tools.nemochonk_inventory import REV, ROOT

_CASES = {
    "short": ("reference-5a-hf3", 27, 8, "8420e4eea0a16a6be25400972352042ebd902d5d20244a945d319ac8c1d452a5"),
    "long": ("reference-5e-long", 2338, 3, "bf90534d457a74a8216e32f34b2772fb42cef94c76a69aeb479cdf41383803e6"),
}
_VOCAB = 262144
_WIDTH = 3 * 3072


def _header(file: BinaryIO) -> tuple[int, dict[str, Any]]:
    size = int.from_bytes(file.read(8), "little")
    return 8 + size, json.loads(file.read(size))


def _seek(file: BinaryIO, header: tuple[int, dict[str, Any]], key: str, dtype: str, shape: list[int]) -> None:
    base, entries = header
    entry = entries[key]
    start, end = entry["data_offsets"]
    size = math.prod(shape) * (2 if dtype == "BF16" else 4)
    if entry["dtype"] != dtype or entry["shape"] != shape or start < 0 or end - start != size:
        raise ValueError(f"{file.name}: invalid {key}")
    file.seek(base + start)


def _top(row: NDArray[np.float64]) -> tuple[int, int, float]:
    winner = int(row.argmax())
    others = row.copy()
    others[winner] = -np.inf
    rival = int(others.argmax())
    return winner, rival, float(row[winner] - row[rival])


def _logits(step: int, expected: int, ref: NDArray[np.float64], got: NDArray[np.float64]) -> bool:
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError(f"step={step}: nonfinite logits")
    hf, rival, margin = _top(ref)
    gpu, second, gap = _top(got)
    if hf != expected:
        raise ValueError(f"step={step}: HF argmax disagrees with manifest")
    if hf != gpu:
        print(f"step={step} competing_ids={hf},{gpu} HF_logits={ref[hf]},{ref[gpu]} GPU_logits={got[hf]},{got[gpu]}")
    ref -= ref[hf]
    got -= got[gpu]
    ref -= np.log(np.exp(ref).sum())
    got -= np.log(np.exp(got).sum())
    kl = float((np.exp(ref) * (ref - got)).sum())
    passed = hf == gpu and kl <= 0.05
    print(
        f"step={step} KL(HF||GPU)={kl:.9g} HF={hf} rival={rival} margin={margin:.7g} "
        f"GPU={gpu} rival={second} margin={gap:.7g} GPU_HF_pair_gap={got[hf] - got[rival]:.7g} pass={passed}"
    )
    return passed


def _drift(src: BinaryIO, gpu: BinaryIO, n: int, digest: str | None) -> tuple[float, float, int | None]:
    # Bound scratch memory independently of prompt length.
    sha = hashlib.sha256()
    norm = error = peak = 0.0
    first = None
    for start in range(0, n, 64):
        count = min(n - start, 64) * _WIDTH
        raw = np.fromfile(src, "<u2", count)
        actual = np.fromfile(gpu, "<u2", count)
        if raw.size != count or actual.size != count:
            raise ValueError("short residual read")
        sha.update(raw)
        ref = (raw.astype("<u4") << 16).view("<f4").astype(np.float64)
        diff = (actual.astype("<u4") << 16).view("<f4") - ref
        if not np.isfinite(diff).all():
            raise ValueError(f"nonfinite residual at token block {start}")
        if first is None and np.any(diff):
            first = start + int(np.argmax(diff != 0)) // _WIDTH
        norm += float(np.square(ref).sum())
        error += float(np.square(diff).sum())
        peak = max(peak, float(np.abs(diff).max()))
    if digest is not None and sha.hexdigest() != digest:
        raise ValueError(f"{src.name}: residual hash mismatch")
    if not norm:
        raise ValueError("zero reference residual norm")
    return math.sqrt(error / norm), peak / math.sqrt(norm / (n * _WIDTH)), first


def _check(folder: Path, archive: Path, manifest: dict[str, Any], prompt: int, decode_text: bool) -> None:
    greedy: list[int] = manifest["greedy"]
    steps = len(greedy)
    schedule: str = manifest["schedule"]
    sizes = {
        "logits.bin": steps * _VOCAB * 4,
        "residuals.bin": (prompt + steps - 1) * 72 * _WIDTH * 2,
        "greedy.bin": steps * 4,
    }
    for name, size in sizes.items():
        if (folder / name).stat().st_size != size:
            raise ValueError(f"{name}: expected {size} bytes")
    ids = np.fromfile(folder / "greedy.bin", "<i4").tolist()
    if any(i < 0 or i >= _VOCAB for i in ids):
        raise ValueError("invalid greedy token")
    first_greedy = next((i for i in range(steps) if ids[i] != greedy[i]), None)
    print(f"greedy HF={greedy} GPU={ids} first_greedy_divergence={first_greedy}")
    if decode_text:
        from frontend.tokenizer import decode, from_json  # noqa: PLC0415

        tk = from_json(ROOT / "tekken.json")
        print(f"HF={decode(tk, greedy)!r} GPU={decode(tk, ids)!r}")

    first_diff = first_failure = first_top1 = None
    long = prompt == 2338
    with (folder / "logits.bin").open("rb") as logits, (folder / "residuals.bin").open("rb") as residuals:
        for step, expected in enumerate(greedy):
            n = prompt if step == 0 else 1
            name = f"step-{step}.safetensors"
            hashes: dict[str, Any] = manifest["original_dtype_shape_sha256"][step] if long else {}
            with (archive / name).open("rb") as src:
                if not long:
                    if hashlib.file_digest(src, "sha256").hexdigest() != manifest["files"][name]["sha256"]:
                        raise ValueError(f"{name}: hash mismatch")
                    src.seek(0)
                rows = 1 if long else n
                _seek(src, _header(src), "logits", "F32", [1, rows, _VOCAB])
                src.seek((rows - 1) * _VOCAB * 4, 1)
                row = np.fromfile(src, "<f4", _VOCAB)
                if long and hashlib.sha256(row).hexdigest() != hashes["logits"][2]:
                    raise ValueError(f"{name}: logits hash mismatch")
                got = np.fromfile(logits, "<f4", _VOCAB)
                if got.argmax() != ids[step]:
                    raise ValueError(f"step={step}: engine candidate differs from full logits")
                passed = _logits(step, expected, row.astype(np.float64), got.astype(np.float64))
                if first_top1 is None and got.argmax() != expected:
                    first_top1 = step
                if not passed and first_failure is None:
                    first_failure = step
            source = ROOT / "reference-5g-long" if long else archive
            with (source / name).open("rb") as src:
                header = _header(src)
                first_layer = None
                for layer, symbol in enumerate(schedule):
                    key = f"residual.{layer}"
                    shape = [1, n, 3, 3072]
                    _seek(src, header, key, "BF16", shape)
                    if long and hashes[key][:2] != ["torch.bfloat16", shape]:
                        raise ValueError(f"{name}: unexpected {key} metadata")
                    rel, peak, token = _drift(src, residuals, n, hashes[key][2] if long else None)
                    if token is not None and first_diff is None:
                        first_diff = (step, layer, token)
                    if token is not None and first_layer is None:
                        first_layer = layer
                    print(
                        f"step={step} layer={layer} op={symbol} rel_L2={rel:.8g} peak/RMS={peak:.8g} "
                        f"first_changed_token={token}"
                    )
                print(f"step={step} first_changed_layer={first_layer}")
    print(
        f"first_residual_difference(step,layer,token)={first_diff} "
        f"first_top1_divergence={first_top1} first_failed_step={first_failure}"
    )
    if first_failure is not None or first_greedy is not None:
        raise SystemExit(1)


def main() -> None:
    """Write tokens.bin or check all outputs. Exit nonzero on invalid input, KL, top-1 or greedy failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("case", choices=_CASES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--decode", action="store_true", help="Print greedy text via the shared Tekken frontend")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available host memory in GiB")
    args = parser.parse_args()
    floor = args.mem_floor << 30

    def available() -> int:
        return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024

    if args.mem_floor < 5 or available() < floor + (1 << 30):
        raise RuntimeError("insufficient memory for verification")

    def guard() -> None:
        stop = threading.Event()
        while not stop.wait(0.1):
            if available() < floor + (1 << 29):
                os._exit(2)

    threading.Thread(target=guard, daemon=True).start()
    name, prompt, steps, digest = _CASES[args.case]
    archive = ROOT / name
    data = (archive / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{archive}: unexpected manifest")
    manifest = json.loads(data)
    ids = manifest["prompt"]["input_ids"]
    greedy = manifest["greedy"]
    if manifest["checkpoint"] != REV or len(manifest["schedule"]) != 72 or len(ids) != prompt or len(greedy) != steps:
        raise ValueError("unexpected reference dimensions or revision")
    tokens = np.asarray(ids + greedy[:-1], dtype="<i4")
    path = args.directory / "tokens.bin"
    print(f"case={args.case} prompt={prompt} steps={steps} vocab={_VOCAB} manifest.sha256={digest}")
    if args.action == "prepare":
        path.parent.mkdir(parents=True, exist_ok=True)
        tokens.tofile(path)
    else:
        if path.read_bytes() != tokens.tobytes():
            raise ValueError(f"{path}: unexpected fixed inputs")
        _check(args.directory, archive, manifest, prompt, args.decode)


if __name__ == "__main__":
    main()

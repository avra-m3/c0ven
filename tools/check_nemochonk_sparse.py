"""Prepare sparse Nano MQA inputs or compare isolated and chained records with CPU HF."""

import argparse
import json
import math
import os
import resource
import struct
import threading
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
import torch
import transformers
from numpy.typing import NDArray
from safetensors import safe_open

from tools.check_nemochonk_hc import _TOKENS, _Error, _error
from tools.nemochonk_inventory import REV, ROOT
from tools.nemochonk_mixer import _L2, _PEAK, _read, _tensor
from tools.nemochonk_reference import PIN, _digest, _memory, _swap

_MANIFEST = {
    "short": "0a7ba2fe9070ca21f8b0b8d80892173cfb9cfc3d4fcfab26241ab810534491be",
    "long": "bf90534d457a74a8216e32f34b2772fb42cef94c76a69aeb479cdf41383803e6",
}
_LAYERS = [5, 12, 21, 30, 39, 48, 57, 64]
_K = 2048


def _reference(case: str) -> tuple[str, list[Path], int]:
    directory = ROOT / f"reference-5e-{case}"
    path = directory / "manifest.json"
    sha = _digest(path)
    if sha != _MANIFEST[case]:
        raise ValueError(f"unexpected {case} reference manifest: {sha}")
    manifest = json.loads(path.read_text())
    if manifest["checkpoint"] != REV or manifest["transformers_commit"] != PIN:
        raise ValueError("unexpected checkpoint or Transformers revision")
    hf = Path(transformers.__file__).parent / "models/mistral5_nemochonk"
    for base, group in ((ROOT, "sha256"), (hf, "reference_sources"), (directory, "harness")):
        for name, expected in manifest[group].items():
            if _digest(base / name) != expected:
                raise ValueError(f"hash mismatch: {base / name}")
    pattern = manifest["schedule"]
    schedule = json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    if [i for i, symbol in enumerate(pattern) if symbol == "*"] != _LAYERS or pattern != schedule:
        raise ValueError("unexpected mixer schedule")
    steps = len(_TOKENS) if case == "short" else 3
    paths = [directory / f"step-{step}.safetensors" for step in range(steps)]
    for path in paths:
        if _digest(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"hash mismatch: {path}")
    with safe_open(paths[0], framework="pt", device="cpu") as data:
        batch, prompt, width = data.get_slice("mqa.5.input").get_shape()
    if (batch, width) != (1, 3072) or (prompt != _TOKENS[0] if case == "short" else not 2300 <= prompt <= 2600):
        raise ValueError(f"unexpected {case} prompt shape: {batch}, {prompt}, {width}")
    return sha, paths, prompt


def _cache(data: safe_open, i: int, length: int) -> dict[str, torch.Tensor]:
    return {
        "key": _tensor(data, f"mqa.{i}.key", (1, length, 256))[0],
        "value": _tensor(data, f"mqa.{i}.value", (1, length, 256))[0],
        "index_key": _tensor(data, f"idx.{i}.k", (length, 128)),
    }


def _prepare(out: Path, paths: list[Path], prompt: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src:
        src.write(struct.pack("<II", prompt, len(paths)))
        for i in _LAYERS:
            for step, path in enumerate(paths):
                with safe_open(path, framework="pt", device="cpu") as data:
                    x = _tensor(data, f"mqa.{i}.input", (1 if step else prompt, 3072))
                    src.write(x.view(torch.uint8).numpy())
                if step:
                    with safe_open(paths[step - 1], framework="pt", device="cpu") as prior:
                        for value in _cache(prior, i, prompt + step - 1).values():
                            src.write(value.view(torch.uint8).numpy())
        print("layers", len(_LAYERS), "prompt", prompt, "steps", len(paths), "input_bytes", src.tell())


def _selection(
    ids: NDArray[np.int64], active: NDArray[np.bool_], end: NDArray[np.int64], length: int, label: str
) -> NDArray[np.bool_]:
    if np.any(active & ((ids < 0) | (ids >= end[:, None]))):
        raise ValueError(f"{label}: noncausal ID")
    mask = np.zeros((len(ids), length), dtype=bool)
    row, col = np.nonzero(active)
    mask[row, ids[row, col]] = True
    if np.any(mask.sum(axis=1) != np.minimum(end, _K)):
        raise ValueError(f"{label}: duplicate ID or wrong count")
    return mask


def _audit(
    queries: TextIO,
    differences: TextIO,
    tag: str,
    start: int,
    end: NDArray[np.int64],
    *,
    hf: NDArray[np.float32],
    gpu: NDArray[np.float32],
    expected: NDArray[np.bool_],
    actual: NDArray[np.bool_],
) -> int:
    causal = np.arange(hf.shape[1]) < end[:, None]
    cut = np.min(hf, axis=1, where=expected, initial=np.inf).astype(np.float64)
    outside = np.max(hf, axis=1, where=causal & ~expected, initial=-np.inf)
    if np.any(outside > cut):
        raise ValueError(f"{tag} block={start}: HF IDs disagree with HF scores")
    gpu_cut = np.min(gpu, axis=1, where=actual, initial=np.inf)
    gpu_outside = np.max(gpu, axis=1, where=causal & ~actual, initial=-np.inf)
    # frexp returns one more than floor(log2(abs(x))) for nonzero x.
    exponent = np.where(cut == 0, -133, np.maximum(-133, np.frexp(cut)[1] - 8))
    ulp = np.ldexp(1.0, exponent)
    gap = np.where(end > _K, cut - outside, np.nan)
    count = actual.sum(axis=1)
    missed = (expected & ~actual).sum(axis=1)
    jaccard = (count - missed) / (count + missed)
    rows, pos = np.nonzero(expected ^ actual)
    margin = hf[rows, pos].astype(np.float64) - cut[rows]
    failed = gpu_outside > gpu_cut
    failed[rows[np.abs(margin) > ulp[rows]]] = True
    query = np.arange(start, start + len(end))
    values = np.column_stack(
        (query, end, count, missed, jaccard, cut, ulp, gap, gap / ulp, gpu_cut, gpu_outside, failed)
    )
    np.savetxt(queries, values, fmt=tag + "\t%d\t%d\t%d\t%d" + "\t%.17g" * 7 + "\t%d")
    if rows.size:
        values = np.column_stack(
            (
                query[rows],
                pos,
                expected[rows, pos],
                hf[rows, pos],
                gpu[rows, pos],
                cut[rows],
                margin,
                margin / ulp[rows],
                gap[rows],
            )
        )
        np.savetxt(differences, values, fmt=tag + "\t%d\t%d\t%d" + "\t%.17g" * 6)
    return int(failed.sum())


def _scores(
    gpu: BinaryIO,
    path: Path,
    i: int,
    tokens: int,
    length: int,
    *,
    tag: str,
    queries: TextIO,
    differences: TextIO,
) -> tuple[_Error, float, int]:
    # Read counts and cells ahead of the score stream so each block needs only its own causal masks.
    offset = gpu.tell()
    gpu.seek(offset + 4 * tokens * length)
    counts = _read(gpu, torch.empty(tokens, dtype=torch.uint32)).numpy()
    cells_offset = gpu.tell()
    norm = err = peak = 0.0
    failures = 0
    block = max(1, min(256, (1 << 20) // length))
    for start in range(0, tokens, block):
        stop = min(tokens, start + block)
        end = np.arange(length - tokens + start + 1, length - tokens + stop + 1, dtype=np.int64)
        label = f"{tag} block={start}"
        if np.any(counts[start:stop] != np.minimum(end, _K)):
            raise ValueError(f"{label}: wrong GPU counts")
        gpu.seek(cells_offset + 4 * start * _K)
        cells = _read(gpu, torch.empty((stop - start, _K), dtype=torch.uint32)).numpy()
        active = np.arange(_K) < counts[start:stop, None]
        actual = _selection(cells.astype(np.int64), active, end, length, label)
        # Release mapped pages between blocks, including on large prompt dumps.
        with safe_open(path, framework="pt", device="cpu") as data:
            scores = data.get_slice(f"idx.{i}.scores")
            ids = data.get_slice(f"index.{i}")
            if scores.get_shape() != [1, tokens, length] or ids.get_shape() != [1, tokens, _K]:
                raise ValueError(f"{label}: bad score or ID shape")
            ref = scores[:, start:stop, :][0]
            index = ids[:, start:stop, :][0]
            if ref.dtype != torch.float32 or index.dtype != torch.int32 or index.min() < -1:
                raise ValueError(f"{label}: bad score dtype or IDs")
            picks = index.numpy().astype(np.int64)
            expected = _selection(picks, picks != -1, end, length, label + " HF")
            gpu.seek(offset + 4 * start * length)
            raw = _read(gpu, ref).numpy()
            hf = ref.numpy()
            if not np.isfinite(raw).all() or not np.isfinite(hf).all():
                raise ValueError(f"{label}: nonfinite raw scores")
            delta = np.subtract(raw, hf, dtype=np.float64)
            norm += float(np.square(hf, dtype=np.float64).sum())
            err += float(np.square(delta).sum())
            peak = max(peak, float(np.abs(delta).max()))
            failures += _audit(queries, differences, tag, start, end, hf=hf, gpu=raw, expected=expected, actual=actual)
    gpu.seek(cells_offset + 4 * tokens * _K)
    rms = math.sqrt(norm / (tokens * length))
    rmse = math.sqrt(err / (tokens * length))
    if not rms and peak:
        return _Error(math.inf, math.inf, rmse), peak, failures
    return _Error(rmse / (rms or 1), peak / (rms or 1), rmse), peak, failures


def _mixer(gpu: BinaryIO, ref: torch.Tensor) -> _Error:
    norm = err = peak = 0.0
    for chunk in ref.split(256):
        x = chunk.double()
        delta = _read(gpu, chunk).double() - x
        norm += x.square().sum().item()
        err += delta.square().sum().item()
        peak = max(peak, delta.abs().max().item())
    rms = math.sqrt(norm / ref.numel())
    rmse = math.sqrt(err / ref.numel())
    if not rms and peak:
        return _Error(math.inf, math.inf, rmse)
    return _Error(rmse / (rms or 1), peak / (rms or 1), rmse)


def _prefix(cache: dict[str, torch.Tensor], prior: dict[str, torch.Tensor], label: str) -> None:
    for name, value in prior.items():
        if not torch.equal(cache[name][:-1].view(torch.uint8), value.view(torch.uint8)):
            raise ValueError(f"{label} {name} prefix changed")


def _check(out: Path, paths: list[Path], prompt: int) -> None:
    rows = []
    with (
        (out / "output.bin").open("rb") as gpu,
        (out / "queries.tsv").open("w") as queries,
        (out / "differences.tsv").open("w") as differences,
    ):
        header = "layer\tstep\tmode\tquery\t"
        queries.write(
            header + "causal_length\tcount\tomitted_count\tjaccard\thf_cutoff\tulp\tcutoff_gap\tgap_ulp\t"
            "gpu_cutoff\tgpu_max_unselected\tfailed\n"
        )
        differences.write(
            header + "position\tomitted\thf_score\tgpu_score\thf_cutoff\tmargin\tmargin_ulp\tcutoff_gap\n"
        )
        for i in _LAYERS:
            carried = {}
            for step, path in enumerate(paths):
                tokens, length = (1 if step else prompt), prompt + step
                with safe_open(path, framework="pt", device="cpu") as data:
                    cache = _cache(data, i, length)
                    if step:
                        with safe_open(paths[step - 1], framework="pt", device="cpu") as prior:
                            _prefix(cache, _cache(prior, i, length - 1), f"HF layer={i} step={step}")
                    reference = _tensor(data, f"mixer.{i}", (tokens, 3072))
                    fields = {
                        **cache,
                        "index_q": _tensor(data, f"idx.{i}.q", (tokens, 4, 128)),
                        "weights": _tensor(data, f"idx.{i}.weights", (tokens, 4)),
                    }
                    for mode in ("isolated", "chained"):
                        label = f"layer={i} step={step} mode={mode}"
                        mixer = _mixer(gpu, reference)
                        actual = {name: _read(gpu, ref) for name, ref in fields.items()}
                        if step:
                            prefix = {k: v[:-1] for k, v in cache.items()} if mode == "isolated" else carried
                            _prefix(actual, prefix, label)
                        if mode == "chained":
                            carried = {name: actual[name] for name in cache}
                        errors = {"mixer": mixer}
                        errors.update({name: _error(ref, actual[name]) for name, ref in fields.items()})
                        tag = f"{i}\t{step}\t{mode}"
                        errors["scores"], peak, failed = _scores(
                            gpu, path, i, tokens, length, tag=tag, queries=queries, differences=differences
                        )
                        queries.flush()
                        differences.flush()
                        if not all(math.isfinite(x) for error in errors.values() for x in error):
                            raise ValueError(f"nonfinite error at {label}")
                        ratio = max(mixer.rel_l2 / _L2, mixer.peak_rms / _PEAK)
                        metrics = " ".join(
                            f"{k}={e.rel_l2:.9g}/{e.peak_rms:.9g}/{e.rmse:.9g}" for k, e in errors.items()
                        )
                        summary = f"{label} {metrics} score_max_abs={peak:.9g} failed_queries={failed}"
                        rows.append((ratio, failed, summary))
        if gpu.read(1):
            raise ValueError("trailing bytes in output.bin")
    print(f"relL2/peak_over_RMS/RMSE, worst mixer tolerance ratio first (limits {_L2}/{_PEAK})")
    for _, _, row in sorted(rows, reverse=True):
        print(row)
    failed = sum(ratio > 1 or n > 0 for ratio, n, _ in rows)
    print("rows", len(rows), "failures", failed)
    if failed or len(rows) != 2 * len(_LAYERS) * len(paths):
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mem-floor", type=int, default=5, help="minimum available GiB")
    parser.add_argument("--case", choices=_MANIFEST, required=True)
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
        sha, paths, prompt = _reference(args.case)
        print("manifest.sha256", sha)
        receipt = args.directory / "manifest.sha256"
        if args.mode == "prepare":
            _prepare(args.directory, paths, prompt)
            receipt.write_text(sha + "\n")
        else:
            if receipt.read_text().strip() != sha:
                raise ValueError("reference manifest changed since prepare")
            _check(args.directory, paths, prompt)
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

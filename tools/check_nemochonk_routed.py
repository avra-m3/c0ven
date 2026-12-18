"""Prepare step-major Nano MoE inputs or check forced/output.bin and own/output.bin against HF.

Each step visits E positions in schedule order. Each field holds all tokens, with no padding.
Input: pre- and post-mixer BF16 residuals [n,3,3072], I32 IDs and F32 weights [n,10].
Output: BF16 routed [n,768], BF16 MoE [n,3072], then IDs and weights in the input format.
"""

import argparse
import csv
import math
import os
import resource
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch
from safetensors import safe_open

from tools.check_nemochonk_ffn import _layers
from tools.check_nemochonk_hc import _error
from tools.check_nemochonk_router import _STEPS, _gate, _read
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_reference import _digest, _memory, _swap
from tools.nemochonk_router_reference import _INPUT, _REF, _archive, _write
from tools.nemochonk_sparse_reference import _hash

_L2, _PEAK = 0.035, 0.18


class _Record(NamedTuple):
    step: int
    layer: int
    offset: int
    ids: torch.Tensor
    weights: torch.Tensor
    routed: torch.Tensor
    ffn: torch.Tensor
    pre: torch.Tensor | None
    post: torch.Tensor | None
    shared: torch.Tensor | None


def _records(case: str, *, prepare: bool) -> Iterator[_Record]:
    manifest, paths, steps = _archive(case)
    layers = [i for i, tag in enumerate(manifest["schedule"]) if tag == "E"]
    if len(layers) != 28 or steps != _STEPS[case]:
        raise ValueError("unexpected schedule or step lengths")
    for step, (path, n) in enumerate(zip(paths, steps, strict=True)):
        extra = ROOT / "reference-5h-long" / path.name if case == "long" else path
        hashes = manifest["original_dtype_shape_sha256"][step] if case == "long" else None
        with safe_open(path, framework="pt") as base, safe_open(extra, framework="pt") as moe:
            for index, layer in enumerate(layers):
                # The router fixture is layer-major. Its records are arrays of fields, not token structs.
                offset = index * sum(steps) + sum(steps[:step])
                yield _record(base, moe, hashes, step, layer, offset=offset, n=n, prepare=prepare)


def _record(
    base: safe_open, moe: safe_open, hashes: dict | None, step: int, layer: int, *, offset: int, n: int, prepare: bool
) -> _Record:
    def get(key: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        archive = moe if key.startswith(("ffn.", "shared.")) else base
        x = archive.get_tensor(key)
        if x.shape != shape or x.dtype != dtype or not x.isfinite().all():
            raise ValueError(f"step {step} {key}: expected finite {dtype} {shape}")
        # The original long run retained digests for both sets of recaptured tensors.
        if hashes is not None and [str(dtype), list(shape), _hash(x)] != hashes[key]:
            raise ValueError(f"step {step} {key}: recapture mismatch")
        return x

    return _Record(
        step,
        layer,
        offset,
        get(f"router.{layer}.ids", (n, 10), torch.int64).int(),
        get(f"router.{layer}.weights", (n, 10), torch.float32),
        get(f"routed.{layer}", (n, 768)),
        get(f"ffn.{layer}", (1, n, 3072))[0],
        get(f"residual.{layer - 2}", (1, n, 3, 3072))[0] if prepare else None,
        get(f"residual.{layer - 1}", (1, n, 3, 3072))[0] if prepare else None,
        get(f"shared.{layer}", (1, n, 3072))[0] if prepare else None,
    )


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _prepare(directory: Path, case: str, router: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "input.bin"
    rows = 28 * sum(_STEPS[case])
    for name, stride in (("input.bin", _INPUT), ("ref.bin", _REF)):
        if (router / name).stat().st_size != rows * stride or (router / name).resolve() == path.resolve():
            raise ValueError(f"invalid router fixture: {router / name}")
    with (router / "input.bin").open("rb") as src, (router / "ref.bin").open("rb") as ref, path.open("wb") as dst:
        for r in _records(case, prepare=True):
            if r.pre is None or r.post is None or r.shared is None:
                raise ValueError("missing residual or shared output")
            n = len(r.ids)
            src.seek(r.offset * _INPUT)
            pre = _read(src, n, 3 * 3072, torch.bfloat16).view_as(r.pre)
            routed = _read(src, n, 768, torch.bfloat16)
            # Skip reader, normalized, down and latent norm. HF adds the shared branch after up.
            ref.seek(r.offset * _REF + n * 2 * (2 * 3072 + 2 * 768))
            up = _read(ref, n, 3072, torch.bfloat16)
            gate = _gate(ref, n)
            if not (_same(pre, r.pre) and _same(routed, r.routed) and _same(up + r.shared, r.ffn)):
                raise ValueError(f"router residual, routed or MoE mismatch: step={r.step} layer={r.layer}")
            if not (_same(gate.ids.int(), r.ids) and _same(gate.weights, r.weights)):
                raise ValueError(f"router gate mismatch: step={r.step} layer={r.layer}")
            _write(dst, pre, r.post, r.ids, r.weights)
    if path.stat().st_size != rows * (4 * 3 * 3072 + 80):
        raise ValueError(path)
    print(path, path.stat().st_size, _digest(path))


def _profile(directory: Path, short: Path) -> None:
    # The native trace reader skips all decode entries. Pin the whole fixture
    # so calibration cannot accidentally consume the measured long prompt.
    if _digest(short) != "5911ef481c253a2978d11c239d4bb2d5ad5fa91006ddbbbd05c6889a8299153e":
        raise ValueError("expected short HF router ref.bin")
    shutil.copyfile(short, directory / "profile.bin")


def _compare(stream: BinaryIO, mode: str, r: _Record) -> tuple[int, int]:
    where = f"{mode} step={r.step} layer={r.layer}"
    failures = 0
    n = len(r.ids)
    for field, expected in (("routed", r.routed), ("ffn", r.ffn)):
        actual = _read(stream, n, expected.shape[1], torch.bfloat16)
        error = _error(expected, actual)
        failed = error.rel_l2 > _L2 or error.peak_rms > _PEAK
        print(where, field, f"rel_l2={error.rel_l2:.9g} peak_rms={error.peak_rms:.9g}", "FAIL" if failed else "PASS")
        failures += int(failed)
    ids = _read(stream, n, 10, torch.int32)
    weights = _read(stream, n, 10, torch.float32)
    ordered = ids.sort().values
    invalid = (
        (ids < 0).any()
        or (ids >= 512).any()
        or (ordered.diff() == 0).any()
        or not weights.isfinite().all()
        or (weights < 0).any()
        or (weights.double().sum(1) - 3.16).abs().max() > 1e-5
    )
    if invalid or (mode == "forced" and not (_same(ids, r.ids) and _same(weights, r.weights))):
        print(where, "FAIL invalid or altered forced route")
        failures += 1
    # Keep every own-route row in both numerical gates, including any changed top-ten sets.
    changed = (ordered != r.ids.sort().values).any(1).nonzero().flatten().tolist()
    for row in changed:
        print(where, f"row={row} hf_ids={r.ids[row].tolist()} ids={ids[row].tolist()}")
    return failures, len(changed)


def _timing(directory: Path, case: str, mode: str) -> None:
    """Report per-step sums over the 28 independent mixer replays, excluding fixture I/O."""
    with (directory / mode / "times.tsv").open() as file:
        rows = csv.DictReader(file, delimiter="\t")
        layers = [i for i, _, shared in _layers() if shared]
        decode = [0.0, 0.0, 0.0]
        for step, n in enumerate(_STEPS[case]):
            totals: dict[str, float] = {}
            for layer in layers:
                row = next(rows)
                if (int(row.pop("step")), int(row.pop("layer")), int(row.pop("rows"))) != (step, layer, n):
                    raise ValueError("unexpected timing row")
                for k, v in row.items():
                    if not math.isfinite(float(v)) or float(v) < 0:
                        raise ValueError(f"invalid timing: {k}={v}")
                    totals[k] = totals.get(k, 0.0) + float(v)
            jobs = sum(totals[t] for t in ("gpu", "host", "disk"))
            if jobs != 28 * n * 10:
                raise ValueError("missing expert assignments")
            print(mode, f"step={step}", *(f"{k}={v:.6f}" for k, v in totals.items()))
            if step:
                for i, key in enumerate(("disk_bytes", "read_ms", "wall_ms")):
                    decode[i] += totals[key]
        if next(rows, None):
            raise ValueError("trailing timing rows")
        size, active, wall = decode
        if size:
            print(mode, f"decode active_GB/s={size / active / 1e6:.6f} wall_GB/s={size / wall / 1e6:.6f}")


def _check(directory: Path, case: str) -> None:
    failures = dict.fromkeys(("forced", "own"), 0)
    mismatches = failures.copy()
    rows = 0
    with (directory / "forced/output.bin").open("rb") as forced, (directory / "own/output.bin").open("rb") as own:
        for record in _records(case, prepare=False):
            for mode, stream in (("forced", forced), ("own", own)):
                failed, changed = _compare(stream, mode, record)
                failures[mode] += failed
                mismatches[mode] += changed
            rows += len(record.ids)
        if forced.read(1) or own.read(1) or rows != 28 * sum(_STEPS[case]):
            raise ValueError("incomplete coverage or trailing bytes")
    for mode in failures:
        _timing(directory, case, mode)
    print("queries_by_path", rows, "id_mismatches", mismatches, "failures", failures)
    if any(failures.values()) or any(mismatches.values()):
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=_STEPS, required=True)
    parser.add_argument("--router", type=Path, help="layer-major router fixture directory (prepare only)")
    parser.add_argument("--profile", type=Path, help="short HF router ref.bin (required for long preparation)")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available GiB")
    args = parser.parse_args()
    if (args.action == "prepare") != (args.router is not None):
        parser.error("--router is required only for prepare")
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
        torch.set_num_threads(4)
        if args.action == "prepare":
            if args.case == "long" and not args.profile:
                parser.error("long preparation requires --profile")
            _prepare(args.directory, args.case, args.router)
            _profile(args.directory, args.profile or args.router / "ref.bin")
        else:
            _check(args.directory, args.case)
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

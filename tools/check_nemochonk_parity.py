"""Check one- and two-card fixed Nano runs against the same independent CPU trajectories.

prepare writes tokens.bin and forced routes.bin (step, E entry, I32 IDs then F32 weights).
oracle writes FP64 residuals and post-step GDP states for one routing mode. check requires
both native output directories and compares the complete traces, including sparse cells.
"""

import argparse
import json
import math
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
import torch
from safetensors import safe_open

from tools import check_nemochonk_gdp as gdp
from tools import check_nemochonk_sparse as sparse
from tools import nemochonk_mixer as mixer
from tools.check_nemochonk_forward import _VOCAB, _logits
from tools.check_nemochonk_hc import _error
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_prompt_fp64 import _Selection, _trajectory
from tools.nemochonk_reference import _digest, _memory, _swap
from tools.nemochonk_router_reference import _archive
from tools.nemochonk_sparse_reference import _hash


def _inputs(case: str, directory: Path, prepare: bool) -> tuple[dict, list[Path], tuple[int, ...]]:
    manifest, paths, steps = _archive(case)
    pattern = manifest["schedule"]
    ids = manifest["prompt"]["input_ids"] + manifest["greedy"][:-1]
    if len(ids) != sum(steps) or len(pattern) != 72 or pattern.count("E") != 28:
        raise ValueError("invalid fixed inputs")
    tokens = torch.tensor(ids, dtype=torch.int32).numpy().tobytes()
    if prepare:
        directory.mkdir()
        (directory / "tokens.bin").write_bytes(tokens)
    elif (directory / "tokens.bin").read_bytes() != tokens:
        raise ValueError("unexpected tokens")
    with (directory / "routes.bin").open("xb" if prepare else "rb") as file:
        for step, (path, n) in enumerate(zip(paths, steps, strict=True)):
            with safe_open(path, framework="pt") as src:
                for i, tag in enumerate(pattern):
                    if tag != "E":
                        continue
                    for field, dtype in (("ids", torch.int64), ("weights", torch.float32)):
                        key = f"router.{i}.{field}"
                        value = src.get_tensor(key)
                        if value.shape != (n, 10) or value.dtype != dtype or not value.isfinite().all():
                            raise ValueError(key)
                        if case == "long":
                            expected = manifest["original_dtype_shape_sha256"][step][key]
                            if [str(dtype), [n, 10], _hash(value)] != expected:
                                raise ValueError(f"recapture mismatch: {key}")
                        raw = (value.int() if field == "ids" else value).numpy().tobytes()
                        if prepare:
                            file.write(raw)
                        elif file.read(len(raw)) != raw:
                            raise ValueError(f"altered route: {key}")
        if not prepare and file.read(1):
            raise ValueError("trailing route bytes")
    print("tokens", len(ids), "routes.sha256", _digest(directory / "routes.bin"))
    return manifest, paths, steps


def _route(file: BinaryIO, n: int) -> _Selection:
    ids = torch.from_numpy(np.fromfile(file, "<i4", n * 10).reshape(n, 10)).long()
    weights = torch.from_numpy(np.fromfile(file, "<f4", n * 10).reshape(n, 10))
    if (
        ids.min() < 0
        or ids.max() >= 512
        or (ids.sort().values.diff() == 0).any()
        or not weights.isfinite().all()
        or weights.min() < 0
        or (weights.double().sum(1) - 3.16).abs().max() > 1e-5
    ):
        raise ValueError(f"invalid gate ending at {file.tell()}")
    return _Selection(ids, weights)


def _oracle(directory: Path, mode: str, manifest: dict, steps: tuple[int, ...]) -> None:
    pattern = manifest["schedule"]
    ids = manifest["prompt"]["input_ids"] + manifest["greedy"][:-1]
    forced = None
    if mode == "forced":
        layers = [i for i, tag in enumerate(pattern) if tag == "E"]
        with (directory / "routes.bin").open("rb") as file:
            gates = [{i: _route(file, n) for i in layers} for n in steps]
        forced = {
            i: _Selection(torch.cat([g[i].ids for g in gates]), torch.cat([g[i].weights for g in gates]))
            for i in layers
        }
    w = Weights(ROOT)
    w.config._experts_implementation = "eager"
    out = directory / mode
    out.mkdir()
    # Attention is causal, and GDP carries its own cache across the fixed token boundaries.
    for i, residual in enumerate(_trajectory(w, ids, pattern, out, steps=steps, forced=forced)):
        residual.numpy().tofile(out / f"residual-{i}.bin")
        print(mode, i, pattern[i], "available", _memory(), flush=True)
    hashes = {p.name: _digest(p) for p in sorted(out.glob("*.bin"))}
    record = dict(
        mode=mode,
        steps=steps,
        tokens=_digest(directory / "tokens.bin"),
        routes=_digest(directory / "routes.bin"),
        files=hashes,
    )
    (out / "manifest.json").write_text(json.dumps(record, indent=2))
    print("oracle.sha256", _digest(out / "manifest.json"))


def _placement(args: argparse.Namespace, pattern: str) -> None:
    if args.one.samefile(args.two):
        raise ValueError("expected distinct runs")
    layers = [i - 1 for i, tag in enumerate(pattern) if tag == "E"]
    plans = []
    for cards, folder in enumerate((args.one, args.two), 1):
        case, mode, pci = (folder / "parity.txt").read_text().split()
        devices = pci.split(",")
        if case != args.case or mode != args.mode or len(devices) != cards or len(set(devices)) != cards:
            raise ValueError(f"unexpected native run: {folder}")
        if (folder / "tokens.bin").read_bytes() != (args.directory / "tokens.bin").read_bytes():
            raise ValueError(f"wrong fixed inputs: {folder}")
        lines = (folder / "plan").read_text().splitlines()
        if (cards == 1 and len(lines) != 28) or (cards == 2 and len(lines) <= 28):
            raise ValueError(f"unexpected plan length: {folder}")
        plan = [list(map(int, line.split())) for line in lines[:28]]
        for i, row in zip(layers, plan, strict=True):
            if len(row) != 516 or row[0] != i or min(row) < 0 or sum(row[1:4]) != 512:
                raise ValueError(f"invalid placement for layer {i}")
        plans.append(plan)
        print("cards", cards, "pci", pci, "plan.sha256", _digest(folder / "plan"))
    if plans[0] != plans[1]:
        raise ValueError("expert tier counts or per-ID placement profiles differ")


def _double(out: Path, hashes: dict, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    path = out / name
    if path.stat().st_size != math.prod(shape) * 8 or _digest(path) != hashes[name]:
        raise ValueError(f"invalid oracle file {path}")
    return torch.from_file(str(path), size=math.prod(shape), dtype=torch.float64).reshape(shape)


def _compare(label: str, hf: torch.Tensor, oracle: torch.Tensor, actual: list[torch.Tensor], *, state: bool) -> int:
    h = _error(oracle, hf)
    failed = 0
    for card, tensor in enumerate(actual, 1):
        direct, d = _error(hf, tensor), _error(oracle, tensor)
        if not all(map(math.isfinite, (*direct, *d, *h))):
            raise ValueError(f"{label} nonfinite error")
        strict = direct.rel_l2 <= mixer._L2 and direct.peak_rms <= mixer._PEAK if state else direct.score() <= 1
        fallback = d.rel_l2 <= max(0.015, 1.5 * h.rel_l2) and d.peak_rms <= 1.5 * h.peak_rms
        failed += not (strict or fallback)
        print(
            label,
            "cards",
            card,
            "device/HF",
            *direct[:2],
            "HF/64",
            *h[:2],
            "device/64",
            *d[:2],
            "strict",
            strict,
            "fp64",
            fallback,
        )
    print(label, "two/one", *_error(*actual)[:2])
    return failed


def _cells(
    streams: list[dict[str, BinaryIO]],
    data: safe_open,
    layer: int,
    step: int,
    n: int,
    *,
    length: int,
    queries: TextIO,
    differences: TextIO,
) -> int:
    end = np.arange(length - n + 1, length + 1, dtype=np.int64)
    k = sparse._K
    ids = mixer._tensor(data, f"index.{layer}", (n, k), torch.int32).numpy().astype(np.int64)
    if ids.min() < -1:
        raise ValueError("invalid HF cell padding")
    expected = sparse._selection(ids, ids != -1, end, length, "HF")
    hf = mixer._tensor(data, f"idx.{layer}.scores", (n, length), torch.float32).numpy()
    causal = np.arange(length) < end[:, None]
    masks = []
    failures = 0
    for card, files in enumerate(streams, 1):
        tag = f"{layer}\t{step}\t{card}"
        counts = np.fromfile(files["cells"], "<u4", n)
        if not np.array_equal(counts, np.minimum(end, k)):
            raise ValueError(f"{tag}: unexpected counts")
        cells = np.fromfile(files["cells"], "<u4", n * k).reshape(n, k)
        actual = sparse._selection(cells.astype(np.int64), np.arange(k) < counts[:, None], end, length, tag)
        masks.append(actual)
        missing = (expected & ~actual).sum(1)
        if length <= k:
            if missing.any():
                raise ValueError(f"{tag}: missing dense causal keys")
            continue
        raw = np.fromfile(files["scores"], "<f4", n * length).reshape(n, length)
        if not np.isfinite(raw[causal]).all():
            raise ValueError(f"{tag}: nonfinite device score")
        cutoff = np.min(raw, axis=1, where=actual, initial=np.inf)
        outside = np.max(raw, axis=1, where=causal & ~actual, initial=-np.inf)
        wrong = int((outside > cutoff).sum())
        # On a trajectory the normalized inputs can already differ. Keep the original
        # same-input ULP test visible separately from ranking by the device's own scores.
        failed = sparse._audit(queries, differences, tag, 0, end, hf=hf, gpu=raw, expected=expected, actual=actual)
        failures += failed
        print(
            tag,
            "omitted_HF",
            missing.sum(),
            "changed_queries",
            np.count_nonzero(missing),
            "device_cutoff_failures",
            wrong,
            "trajectory_cutoff_or_HF_ulp_failures",
            failed,
        )
    print("cells", layer, step, "queries", n, "two_vs_one_omitted", (masks[0] & ~masks[1]).sum())
    return failures


def _routes(streams: list[dict[str, BinaryIO]], source: BinaryIO, n: int, mode: str, label: str) -> None:
    ref = _route(source, n)
    gates = [_route(files["routes"], n) for files in streams]
    for card, gate in enumerate(gates, 1):
        if mode == "forced" and not (
            torch.equal(ref.ids, gate.ids)
            and torch.equal(ref.weights.view(torch.int32), gate.weights.view(torch.int32))
        ):
            raise ValueError(f"{label} cards={card}: changed forced routes")
    for pair, first, second in (("one/HF", gates[0], ref), ("two/HF", gates[1], ref), ("two/one", gates[1], gates[0])):
        a, b = first.ids.sort(), second.ids.sort()
        changed = (a.values != b.values).any(dim=1)
        delta = first.weights.gather(1, a.indices) - second.weights.gather(1, b.indices)
        peak = delta[~changed].abs().max().item() if not changed.all() else None
        print(label, pair, "changed_sets", changed.sum().item(), "unchanged_set_weight_peak", peak)


def _head(streams: list[dict[str, BinaryIO]], data: safe_open, step: int, manifest: dict, rows: int) -> int:
    expected = manifest["greedy"][step]
    logits = mixer._tensor(data, "logits", (rows, _VOCAB), torch.float32)
    if "original_dtype_shape_sha256" in manifest and manifest["original_dtype_shape_sha256"][step]["logits"] != [
        str(logits.dtype),
        [1, rows, _VOCAB],
        _hash(logits),
    ]:
        raise ValueError(f"invalid HF logits at step {step}")
    hf = logits[-1].double().numpy()
    failures = 0
    values = []
    for card, files in enumerate(streams, 1):
        got = np.fromfile(files["logits"], "<f4", _VOCAB).reshape(_VOCAB).astype(np.float64)
        token = np.fromfile(files["greedy"], "<i4", 1).item()
        if got.argmax() != token:
            raise ValueError(f"step={step} cards={card} candidate mismatch")
        values.append(got)
        print("cards", card, end=" ")
        failures += not _logits(step, expected, hf.copy(), got.copy())
    print("step", step, "two_vs_one_logit_peak", np.abs(values[0] - values[1]).max())
    return failures


def _check(args: argparse.Namespace, manifest: dict, paths: list[Path], steps: tuple[int, ...]) -> None:
    pattern = manifest["schedule"]
    _placement(args, pattern)
    out = args.directory / args.mode
    record = json.loads((out / "manifest.json").read_text())
    if (
        record["mode"] != args.mode
        or tuple(record["steps"]) != steps
        or any(record[name] != _digest(args.directory / f"{name}.bin") for name in ("tokens", "routes"))
    ):
        raise ValueError("wrong oracle")
    print("oracle.sha256", _digest(out / "manifest.json"))
    long = args.case == "long"
    failures = dict(residual=0, state=0, logits=0, cells=0)
    with ExitStack() as stack:
        if long:
            _, _, states = gdp._long(stack)
        else:
            _, _, states = mixer._reference(stack, gdp._DUMPS, gdp._MANIFEST, "M")
        _, sparse_paths, prompt = sparse._reference(args.case)
        names = ("residuals", "states", "routes", "cells", "scores", "logits", "greedy")
        streams = [
            {key: stack.enter_context((folder / f"{key}.bin").open("rb")) for key in names}
            for folder in (args.one, args.two)
        ]
        routes = stack.enter_context((args.directory / "routes.bin").open("rb"))
        queries = stack.enter_context((args.two / "queries.tsv").open("w"))
        differences = stack.enter_context((args.two / "differences.tsv").open("w"))
        header = "layer\tstep\tcards\tquery\t"
        queries.write(
            header + "causal_length\tcount\tomitted_count\tjaccard\thf_cutoff\tulp\tcutoff_gap\tgap_ulp\t"
            "gpu_cutoff\tgpu_max_unselected\tfailed\n"
        )
        differences.write(
            header + "position\tomitted\thf_score\tgpu_score\thf_cutoff\tmargin\tmargin_ulp\tcutoff_gap\n"
        )
        for step, (path, n, state, sparse_path) in enumerate(zip(paths, steps, states, sparse_paths, strict=True)):
            start = sum(steps[:step])
            with safe_open(path, framework="pt") as src, safe_open(sparse_path, framework="pt") as idx:
                for i, tag in enumerate(pattern):
                    label = f"step={step} layer={i} op={tag}"
                    if tag == "M":
                        hf = mixer._tensor(state, f"gdp.{i}.state", (24, 128, 64), torch.float32)
                        ref = _double(out, record["files"], f"state-{i}-{step}.bin", tuple(hf.shape))
                        actual = [mixer._read(f["states"], hf) for f in streams]
                        failures["state"] += _compare(label + " state", hf, ref, actual, state=True)
                    elif tag == "*":
                        failures["cells"] += _cells(
                            streams, idx, i, step, n, length=prompt + step, queries=queries, differences=differences
                        )
                    elif tag == "E":
                        _routes(streams, routes, n, args.mode, label)
                    key = f"residual.{i}"
                    hf = mixer._tensor(src, key, (n, 3, 3072))
                    if long and manifest["original_dtype_shape_sha256"][step][key] != [
                        str(hf.dtype),
                        [1, *hf.shape],
                        _hash(hf),
                    ]:
                        raise ValueError(f"invalid recapture: {key}")
                    name = f"residual-{i}.bin"
                    if step == 0:
                        ref = _double(out, record["files"], name, (sum(steps), 3, 3072))[:n]
                    else:
                        with (out / name).open("rb") as file:
                            file.seek(start * 9216 * 8)
                            ref = torch.from_numpy(np.fromfile(file, "<f8", n * 9216)).reshape_as(hf)
                    actual = [mixer._read(f["residuals"], hf) for f in streams]
                    failures["residual"] += _compare(label + " residual", hf, ref, actual, state=False)
                failures["logits"] += _head(streams, idx if long else src, step, manifest, 1 if long else n)
        if routes.read(1) or any(file.read(1) for files in streams for file in files.values()):
            raise ValueError("trailing trace data")
    print("case", args.case, "mode", args.mode, "failures", failures)
    if any(failures.values()):
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "oracle", "check"))
    parser.add_argument("case", choices=("short", "long"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("forced", "live"))
    parser.add_argument("--one", type=Path)
    parser.add_argument("--two", type=Path)
    parser.add_argument("--mem-floor", type=int, required=True)
    args = parser.parse_args()
    if (args.action != "prepare") != bool(args.mode) or (args.action == "check" and not (args.one and args.two)):
        parser.error("oracle/check require --mode; check requires --one and --two")
    floor = args.mem_floor << 30
    low = _memory()
    if floor < 5 << 30 or low < floor + (6 << 30) or torch.version.cuda is not None:
        raise RuntimeError("need CPU torch and 6 GiB above floor")

    def guard() -> None:
        nonlocal low
        stop = threading.Event()
        while not stop.wait(0.05):
            low = min(low, _memory())
            if low < floor + (1 << 30):
                print("memory guard", low, _swap(), flush=True)
                os._exit(2)

    threading.Thread(target=guard, daemon=True).start()
    print("before", low, _swap())
    try:
        manifest, paths, steps = _inputs(args.case, args.directory, args.action == "prepare")
        if args.action == "oracle":
            _oracle(args.directory, args.mode, manifest, steps)
        elif args.action == "check":
            _check(args, manifest, paths, steps)
    finally:
        print("low", low, "after", _swap())


if __name__ == "__main__":
    _main()

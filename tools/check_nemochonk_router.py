"""Compare Nano shortcut, latent and both gate replays with HF. Write queries.tsv in DIR."""

import argparse
import json
import os
import resource
import threading
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, NamedTuple, TextIO

import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _error
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_reference import _digest, _memory, _swap

_STEPS = {"short": (27,) + (1,) * 7, "long": (2338, 1, 1)}
_FIELDS = {"reader": 3072, "normalized": 3072, "down": 768, "norm": 768, "up": 3072}
_TIE = 2e-6
_L2, _PEAK = 0.015, 0.12
_WEIGHT = 1e-4
_SUM = 1e-5


def _checkpoint_reader() -> Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    # The expert checkpoint_reader only accepts packed U8 matrices.
    index = ROOT / "consolidated.safetensors.index.json"
    if _digest(index) != "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c":
        raise ValueError("unexpected Nano checkpoint index")
    mapping = json.loads(index.read_bytes())["weight_map"]

    def tensor(key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        with safe_open(ROOT / mapping[key], framework="pt", device="cpu") as shard:
            x = shard.get_tensor(key)
        if x.shape != shape or x.dtype != dtype or not x.isfinite().all():
            raise ValueError(f"{key}: expected finite {dtype} {shape}")
        return x

    def read(layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix = f"layers.{layer - 1}."
        return (
            tensor(prefix + "gate.weight", (512, 3072), torch.bfloat16),
            tensor(prefix + "router_biases", (512,), torch.float32),
            tensor(prefix + "shortcut_moe_pre_norm.weight", (3072,), torch.bfloat16),
        )

    return read


def _read(stream: BinaryIO, n: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    x = torch.empty((n, width), dtype=dtype)
    start = stream.tell()
    if stream.readinto(memoryview(x.view(torch.uint8).numpy()).cast("B")) != x.nbytes:
        raise EOFError(f"{stream.name} at byte {start}")
    if not x.isfinite().all():
        raise ValueError(f"nonfinite {stream.name} at byte {start}")
    return x


class _Gate(NamedTuple):
    logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


def _gate(stream: BinaryIO, n: int) -> _Gate:
    logits = _read(stream, n, 512, torch.float32)
    ids = _read(stream, n, 10, torch.int32).long()
    weights = _read(stream, n, 10, torch.float32)
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort().values.diff() == 0).any() or weights.min() < 0:
        raise ValueError(f"invalid route in {stream.name} ending at byte {stream.tell()}")
    return _Gate(logits, ids, weights)


def _metrics(where: str, field: str, ref: torch.Tensor, got: torch.Tensor) -> int:
    error = _error(ref, got)
    failed = error.score() > 1 if field in ("reader", "normalized") else error.rel_l2 > _L2 or error.peak_rms > _PEAK
    print(where, field, f"rel_l2={error.rel_l2:.9g} peak_rms={error.peak_rms:.9g}", "FAIL" if failed else "PASS")
    return int(failed)


def _order(scores: torch.Tensor, exchanged: list[int]) -> str:
    order = scores.argsort(descending=True, stable=True)
    ranks = order.argsort()
    ids = sorted(set(order[:11].tolist()).union(exchanged), key=lambda i: int(ranks[i]))
    return ",".join(f"{int(ranks[i]) + 1}:{i}:{scores[i]:.15g}" for i in ids)


def _weight_errors(
    where: str, x: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, *, ref: _Gate, got: _Gate, bad: torch.Tensor
) -> None:
    # The route is discrete. Report the FP64 gate on the same input and the normalization
    # on each side's own IDs separately. A changed ID set stays a failed exact match.
    p = (x @ gate.double().T).sigmoid()
    winners = (p + bias.double()).topk(10).indices.sort().values
    for label, output in (("hf", ref), ("gpu", got)):
        values = p.gather(1, output.ids)
        oracle = 3.16 * values / (values.sum(1, keepdim=True) + 1e-20)
        different = (winners != output.ids.sort().values).any(1)
        for row in [None, *bad.nonzero().flatten().tolist()]:
            sl = slice(None) if row is None else row
            e = _error(oracle[sl], output.weights[sl])
            print(
                where,
                "FP64",
                label,
                "mixer" if row is None else f"row={row}",
                f"id_differences={int(different[sl].sum())} own_ids_l2={e.rel_l2:.12g} peak_rms={e.peak_rms:.12g}",
            )


def _compare(
    log: TextIO,
    layer: int,
    step: int,
    path: str,
    ref: _Gate,
    *,
    got: _Gate,
    gate: torch.Tensor,
    bias: torch.Tensor,
    hf_input: torch.Tensor,
    actual_input: torch.Tensor,
    reader: torch.Tensor,
    gamma: torch.Tensor,
) -> int:
    where = f"layer={layer} step={step} path={path}"
    failed = _metrics(where, "logits", ref.logits, got.logits)
    drift = (ref.logits.double() - got.logits.double()).abs().amax(1)
    scores = ref.logits.sigmoid() + bias
    top = scores.topk(11).values.double()
    gap = top[:, 9] - top[:, 10]
    if (scores.gather(1, ref.ids).amin(1) < top[:, 9]).any():
        raise ValueError(f"{where}: HF IDs inconsistent with sigmoid + bias")

    # Match weights only on common IDs. An exchange always fails the ID check.
    match = ref.ids[:, :, None] == got.ids[:, None, :]
    common = match.any(2)
    aligned = got.weights.gather(1, match.int().argmax(2))
    delta = (ref.weights.double() - aligned.double()).abs().masked_fill(~common, 0).amax(1)
    sums = got.weights.double().sum(1)
    hf_sums = ref.weights.double().sum(1)
    bad = (delta > _WEIGHT) | ((sums - 3.16).abs() > _SUM) | ((hf_sums - 3.16).abs() > _SUM)
    mismatch = ~common.all(1)
    if (bad | mismatch).any():
        if path == "isolated":
            x = hf_input.double()
        else:
            # Start at the saved BF16 shortcut reader, before RMSNorm rounds to BF16.
            x = reader.double()
            x = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-5) * gamma.double()
        _weight_errors(where, x, gate, bias, ref=ref, got=got, bad=bad | mismatch)
    rows = mismatch.nonzero().flatten()
    if len(rows):
        matrix = gate.double().T
        hf64 = (hf_input[rows].double() @ matrix).sigmoid() + bias.double()
        gpu64 = hf64 if actual_input is hf_input else (actual_input[rows].double() @ matrix).sigmoid() + bias.double()

    diagnostics = {}
    for j, row in enumerate(rows.tolist()):
        exchanged = sorted(set(ref.ids[row].tolist()) ^ set(got.ids[row].tolist()))
        distance = (scores[row, exchanged].double() - top[row, 9]).abs().max().item()
        near = gap[row] <= _TIE and distance <= _TIE
        diagnostics[row] = ("near_tie" if near else "mismatch", _order(hf64[j], exchanged), _order(gpu64[j], exchanged))

    for row, (margin, raw, weight, hf_sum, total, invalid) in enumerate(
        zip(gap.tolist(), drift.tolist(), delta.tolist(), hf_sums.tolist(), sums.tolist(), bad.tolist(), strict=True)
    ):
        status, hf_order, actual_order = diagnostics.get(row, ("exact", "", ""))
        hf_ids = ",".join(map(str, ref.ids[row].tolist()))
        ids = ",".join(map(str, got.ids[row].tolist()))
        fields = (layer, step, row, path, margin, raw, weight, hf_sum, total, status, int(invalid), int(failed))
        print(*fields, hf_ids, ids, hf_order, actual_order, sep="\t", file=log)
        if invalid or row in diagnostics:
            print(where, f"row={row} FAIL {status} gap={margin} common_weight_err={weight} sums={hf_sum}/{total}")
            if row in diagnostics:
                print("FP64 rank:id:score HF", hf_order, "actual", actual_order)
    print(
        where,
        f"queries={len(gap)} id_mismatches={len(rows)} bad_weights_or_sums={int(bad.sum())}",
        f"min_gap={gap.min():.9g} max_abs_logit={drift.max():.9g} max_common_weight_err={delta.max():.9g}",
    )
    return failed + int((bad | mismatch).sum())


def _check(directory: Path, steps: tuple[int, ...]) -> None:
    params = ROOT / "params.json"
    if _digest(params) != "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297":
        raise ValueError("unexpected Nano params")
    pattern = json.loads(params.read_bytes())["hybrid_layer_pattern"]
    layers = [i for i, tag in enumerate(pattern) if tag == "E"]
    if len(layers) != 28:
        raise ValueError("unexpected E schedule")
    expected = 28 * sum(steps)
    for name, gates in (("ref.bin", 1), ("output.bin", 2)):
        size = expected * (2 * sum(_FIELDS.values()) + gates * 4 * (512 + 10 + 10))
        if (directory / name).stat().st_size != size:
            raise ValueError(f"{name}: expected {size} bytes")
    read = _checkpoint_reader()
    failures = {"fields": 0, "chained": 0, "isolated": 0}
    queries = 0
    with (
        (directory / "ref.bin").open("rb") as ref,
        (directory / "output.bin").open("rb") as gpu,
        (directory / "queries.tsv").open("w") as log,
    ):
        log.write(
            "layer\tstep\trow\tpath\thf_gap\tmax_abs_logit_error\tmax_common_weight_error\thf_sum\tsum\tids_status"
            "\tbad_weight_or_sum\tbad_logit_step\thf_ids\tids\thf_input_fp64\tactual_input_fp64\n"
        )
        for layer in layers:
            gate, bias, gamma = read(layer)
            for step, n in enumerate(steps):
                where = f"layer={layer} step={step}"
                for field, width in _FIELDS.items():
                    target = _read(ref, n, width, torch.bfloat16)
                    actual = _read(gpu, n, width, torch.bfloat16)
                    failures["fields"] += _metrics(where, field, target, actual)
                    if field == "reader":
                        reader = target
                    if field == "normalized":
                        hf_input, gpu_input = target, actual
                hf = _gate(ref, n)
                for path, x in (("chained", gpu_input), ("isolated", hf_input)):
                    failures[path] += _compare(
                        log,
                        layer,
                        step,
                        path,
                        hf,
                        got=_gate(gpu, n),
                        gate=gate,
                        bias=bias,
                        hf_input=hf_input,
                        actual_input=x,
                        reader=reader,
                        gamma=gamma,
                    )
                    queries += n
        if ref.read(1) or gpu.read(1) or queries != 2 * expected:
            raise ValueError("incomplete router coverage or trailing bytes")
    print("queries_by_path", expected, "total", queries, "failures", failures)
    if any(failures.values()):
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=_STEPS, required=True)
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available GiB")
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
        torch.set_num_threads(4)
        _check(args.directory, _STEPS[args.case])
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

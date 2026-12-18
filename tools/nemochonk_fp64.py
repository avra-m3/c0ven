"""Compute Nano prompt mixers in CPU FP64 from captured BF16 projections and HF selections."""

import argparse
import csv
import json
import os
import resource
import threading
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _error
from tools.check_nemochonk_sparse import _K, _LAYERS, _PEAK, _reference, _selection
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _read, _tensor
from tools.nemochonk_reference import _digest, _memory


def _mixer(data: safe_open, layer: int, n: int, wo: torch.Tensor) -> torch.Tensor:
    q = _tensor(data, f"mqa.{layer}.query", (n, 4096)).double()
    k = _tensor(data, f"mqa.{layer}.key", (1, n, 256))[0].double()
    v = _tensor(data, f"mqa.{layer}.value", (1, n, 256))[0].double()
    ids = _tensor(data, f"index.{layer}", (n, _K), torch.int32)
    result = torch.empty((n, 3072), dtype=torch.float64)
    for start in range(0, n, 64):
        stop = min(start + 64, n)
        picks = ids[start:stop].numpy().astype(np.int64)
        ends = np.arange(start + 1, stop + 1)
        mask = _selection(picks, picks != -1, ends, stop, f"layer {layer} row {start}")
        # The 16 query heads share one KV head and one selection per token.
        scores = q[start:stop].view(-1, 256) @ k[:stop].T
        scores = scores.view(-1, 16, stop).div_(16)
        scores.masked_fill_(~torch.from_numpy(mask)[:, None, :], -torch.inf)
        context = scores.softmax(-1).view(-1, stop) @ v[:stop]
        result[start:stop] = context.view(-1, 4096) @ wo.T
    return result


def _prompt(gpu: BinaryIO, n: int, steps: int) -> torch.Tensor:
    # Sparse replay stores both modes, each followed by three cache planes, index queries,
    # head weights, scores, counts and cells. Decode records intervene between layers.
    def tail(rows: int, length: int) -> int:
        return length * (256 + 256 + 128) * 2 + rows * ((512 + 4) * 2 + (length + 1 + _K) * 4)

    ref = torch.empty((n, 3072), dtype=torch.bfloat16)
    isolated = _read(gpu, ref)
    gpu.seek(tail(n, n), 1)
    chained = _read(gpu, ref)
    if not torch.equal(isolated.view(torch.uint8), chained.view(torch.uint8)):
        raise ValueError("prompt modes differ")
    gpu.seek(tail(n, n) + 2 * sum(3072 * 2 + tail(1, n + s) for s in range(1, steps)), 1)
    return isolated.double()


def _compare(out: Path, replay: Path, paths: list[Path], n: int) -> None:
    with (out / "hf.tsv").open() as log:
        hashes = {int(row["layer"]): row["sha256"] for row in csv.DictReader(log, delimiter="\t")}
    ss = device = host = 0.0
    with replay.open("rb") as gpu, safe_open(paths[0], framework="pt", device="cpu") as data:
        for layer in _LAYERS:
            path = out / f"{layer}.bin"
            if _digest(path) != hashes[layer]:
                raise ValueError(f"changed oracle: {path}")
            oracle = torch.from_numpy(np.fromfile(path, dtype="<f8").reshape(n, 3072))
            hf = _tensor(data, f"mixer.{layer}", (n, 3072)).double()
            actual = _prompt(gpu, n, len(paths))
            ss += oracle.square().sum().item()
            device += (actual - oracle).square().sum().item()
            host += (hf - oracle).square().sum().item()
            # Identify every offending row using the original mixer's RMS, then measure it
            # separately against the row's FP64 norm and RMS.
            peaks = (actual - hf).abs().amax(dim=1)
            bad = torch.where(peaks > _PEAK * hf.square().mean().sqrt())[0].tolist()
            for row in [None, *bad]:
                x = slice(None) if row is None else row
                d, h = _error(oracle[x], actual[x]), _error(oracle[x], hf[x])
                print(
                    layer,
                    "mixer" if row is None else row,
                    d.rel_l2,
                    d.peak_rms,
                    h.rel_l2,
                    h.peak_rms,
                    "further" if d.rel_l2 > h.rel_l2 or d.peak_rms > h.peak_rms else "no_further",
                )
        if gpu.tell() != replay.stat().st_size:
            raise ValueError("unexpected replay length")
    print("pooled L2 GPU HF", (device / ss) ** 0.5, (host / ss) ** 0.5)


@torch.inference_mode()
def _run(out: Path, case: str, replay: Path | None) -> None:
    sha, paths, n = _reference(case)
    print("manifest", sha, "tokens", n)
    if replay:
        _compare(out, replay, paths, n)
        return
    weights = Weights(ROOT)
    pattern = json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    positions = [i for i, symbol in enumerate(pattern) if symbol in "M*"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "hf.tsv").open("w") as log:
        print("layer\trel_l2\tpeak_over_rms\trmse\tpeak_row\tpeak_col\tsha256", file=log)
        for layer in _LAYERS:
            projection = torch.nn.Linear(4096, 3072, bias=False, device="meta")
            weights.load(projection, f"layers.{positions.index(layer)}.self_attn.o_proj")
            if projection.weight.dtype != torch.bfloat16:
                raise ValueError(f"layer {layer}: expected BF16 output weights")
            with safe_open(paths[0], framework="pt", device="cpu") as data:
                oracle = _mixer(data, layer, n, projection.weight.double())
                hf = _tensor(data, f"mixer.{layer}", (n, 3072)).double()
            error = (hf - oracle).abs()
            rms = oracle.square().mean().sqrt().item()
            if not error.isfinite().all() or not rms:
                raise ValueError(f"layer {layer}: invalid mixer")
            rmse = error.square().mean().sqrt().item()
            peak = error.max().item() / rms
            row, col = divmod(int(error.argmax()), 3072)
            path = out / f"{layer}.bin"
            oracle.numpy().astype("<f8", copy=False).tofile(path)
            print(layer, rmse / rms, peak, rmse, row, col, _digest(path), sep="\t", file=log, flush=True)
            print(f"layer {layer} HF rel_l2={rmse / rms:.10g} peak_over_rms={peak:.10g} rmse={rmse:.10g}", flush=True)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", choices=("long", "short"), default="long")
    parser.add_argument("--replay", type=Path, help="compare sparse output.bin against an existing oracle")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available GiB")
    args = parser.parse_args()
    low = _memory()
    floor = args.mem_floor << 30
    if torch.version.cuda is not None or args.mem_floor < 5 or low < floor + (5 << 30):
        raise RuntimeError("need CPU torch and 5 GiB above a floor of at least 5 GiB")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    done = threading.Event()

    def guard() -> None:
        nonlocal low
        while not done.wait(0.1):
            low = min(low, _memory())
            if low < floor + (512 << 20):
                print("memory guard", low, flush=True)
                os._exit(1)

    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        _run(args.out, args.case, args.replay)
    finally:
        done.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)


if __name__ == "__main__":
    _main()

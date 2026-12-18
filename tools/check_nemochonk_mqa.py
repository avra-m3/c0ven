"""Prepare Nano MQA inputs or check isolated and chained harness output against CPU HF dumps."""

import math
from pathlib import Path
from typing import BinaryIO

import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _TOKENS, _error
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _L2, _PEAK, _read, _run, _tensor

_DUMPS = ROOT / "reference-5d-mqa"
_MANIFEST = "0bca0d68e1c9ae8b2b5bd6fe5f67a4b7a89b34a1895daed160212e7a5f2d14a0"


def _cache(dumps: list[safe_open], i: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (1, _TOKENS[0] + step, 256)
    key = _tensor(dumps[step], f"mqa.{i}.key", shape)
    value = _tensor(dumps[step], f"mqa.{i}.value", shape)
    return key[0], value[0]


def _prepare(out: Path, layers: list[int], dumps: list[safe_open]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src:
        for i in layers:
            for step, tokens in enumerate(_TOKENS):
                x = _tensor(dumps[step], f"mqa.{i}.input", (tokens, 3072))
                src.write(x.view(torch.uint8).numpy())
                if step:
                    for value in _cache(dumps, i, step - 1):
                        src.write(value.view(torch.uint8).numpy())
        print("layers", len(layers), "steps", len(dumps), "input_bytes", src.tell())


def _prefix(gpu: BinaryIO, tokens: int, length: int, label: str) -> None:
    counts = _read(gpu, torch.empty(tokens, dtype=torch.uint32))
    positions = _read(gpu, torch.empty((tokens, 2048), dtype=torch.uint32))
    for row in range(tokens):
        n = length - tokens + row + 1
        if counts[row].item() != n:
            raise ValueError(f"{label} row={row} count={counts[row].item()} expected {n}")
        prefix = positions[row, :n].tolist()
        if prefix != list(range(n)):
            raise ValueError(f"{label} row={row} expected causal prefix 0..{n - 1}, got {prefix}")


def _check(out: Path, layers: list[int], dumps: list[safe_open]) -> None:
    rows = []
    with (out / "output.bin").open("rb") as gpu:
        for i in layers:
            carried = {}
            for step, tokens in enumerate(_TOKENS):
                data = dumps[step]
                key, value = _cache(dumps, i, step)
                if step:
                    for current, prior in zip((key, value), _cache(dumps, i, step - 1), strict=True):
                        if not torch.equal(current[:-1].view(torch.uint8), prior.view(torch.uint8)):
                            raise ValueError(f"HF cache prefix changed at {i} {step}")
                fields = {
                    "mixer": _tensor(data, f"mixer.{i}", (tokens, 3072)),
                    "key": key,
                    "value": value,
                    "query": _tensor(data, f"mqa.{i}.query", (tokens, 4096)),
                    "context": _tensor(data, f"mqa.{i}.context", (tokens, 4096)),
                }
                for mode in ("isolated", "chained"):
                    label = f"layer={i} step={step} mode={mode}"
                    actual = {name: _read(gpu, ref) for name, ref in fields.items()}
                    for name in ("key", "value"):
                        if step:
                            prefix = fields[name][:-1] if mode == "isolated" else carried[name]
                            if not torch.equal(actual[name][:-1].view(torch.uint8), prefix.view(torch.uint8)):
                                raise ValueError(f"{label} {name} prefix changed")
                        if mode == "chained":
                            carried[name] = actual[name]
                    errors = {name: _error(ref, actual[name]) for name, ref in fields.items()}
                    if not all(math.isfinite(x) for error in errors.values() for x in error):
                        raise ValueError(f"nonfinite error at {label}")
                    _prefix(gpu, tokens, len(key), label)
                    mixer = errors["mixer"]
                    score = max(mixer.rel_l2 / _L2, mixer.peak_rms / _PEAK)
                    metrics = " ".join(f"{k}={e.rel_l2:.9g}/{e.peak_rms:.9g}/{e.rmse:.9g}" for k, e in errors.items())
                    rows.append((score, f"{label} {metrics}"))
        if gpu.read(1):
            raise ValueError("trailing bytes in output.bin")
    print(f"relL2/peak_over_RMS/RMSE, worst mixer tolerance ratio first (limits {_L2}/{_PEAK})")
    for _, row in sorted(rows, reverse=True):
        print(row)
    failed = sum(score > 1 for score, _ in rows)
    print("rows", len(rows), "failures", failed)
    if failed or len(rows) != 128:
        raise SystemExit(1)


if __name__ == "__main__":
    _run(__doc__, _DUMPS, _MANIFEST, "*", prepare=_prepare, check=_check)

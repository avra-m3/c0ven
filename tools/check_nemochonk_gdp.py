"""Prepare Nano GDP inputs or check isolated and chained harness output against CPU HF dumps."""

import math
from pathlib import Path

import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _TOKENS, _error
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _L2, _PEAK, _read, _run, _tensor

_DUMPS = ROOT / "reference-5c-gdp"
_MANIFEST = "44f72d89595f13de977880c4fd7b4a24e59a235a357f73d2430a29530a504c27"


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


if __name__ == "__main__":
    _run(__doc__, _DUMPS, _MANIFEST, "M", prepare=_prepare, check=_check)

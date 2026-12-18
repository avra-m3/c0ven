"""Prepare Nano GDP inputs or check isolated and chained harness output against CPU HF dumps."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _TOKENS, _error
from tools.check_nemochonk_sparse import _reference
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _L2, _PEAK, _read, _run, _tensor
from tools.nemochonk_reference import _digest

_DUMPS = ROOT / "reference-5c-gdp"
_MANIFEST = "44f72d89595f13de977880c4fd7b4a24e59a235a357f73d2430a29530a504c27"


def _long(stack: ExitStack) -> tuple[str, list[int], list[safe_open]]:
    base, paths, n = _reference("long")
    root = ROOT / "reference-5j-gdp"
    digest = _digest(root / "manifest.json")
    if digest != "d638eee7585dce311c9e246dc5907eb511c6a31c913a768d5c24a805e153a63a":
        raise ValueError("unexpected GDP capture")
    manifest = json.loads((root / "manifest.json").read_text())
    original = json.loads((paths[0].parent / "manifest.json").read_text())
    if manifest["base"] != base or manifest["schedule"] != original["schedule"] or n != 2338:
        raise ValueError("unexpected long reference")
    layers = [i for i, tag in enumerate(manifest["schedule"]) if tag == "M"]
    dumps = []
    for path in paths:
        if _digest(root / path.name) != manifest["files"][path.name]:
            raise ValueError(path.name)
        dumps.append(stack.enter_context(safe_open(root / path.name, framework="pt")))
    return digest, layers, dumps


def _sizes(dumps: list[safe_open]) -> tuple[int, ...]:
    return (2338, 1, 1) if len(dumps) == 3 else tuple(_TOKENS)


def _cache(data: safe_open, i: int) -> tuple[torch.Tensor, torch.Tensor]:
    # HF stores channels before time and keys before values. Time stays oldest first.
    conv = _tensor(data, f"gdp.{i}.conv", (16896, 4))
    state = _tensor(data, f"gdp.{i}.state", (24, 128, 64), torch.float32)
    return conv.T.contiguous(), state.transpose(1, 2).contiguous()


def _prepare(out: Path, layers: list[int], dumps: list[safe_open]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src:
        for i in layers:
            for step, tokens in enumerate(_sizes(dumps)):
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
            for step, tokens in enumerate(_sizes(dumps)):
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
    if failed or len(rows) != 64 * len(dumps):
        raise SystemExit(1)


if __name__ == "__main__":
    _run(__doc__, _DUMPS, _MANIFEST, "M", prepare=_prepare, check=_check, long_reference=_long)

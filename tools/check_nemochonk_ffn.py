"""Prepare Nano dense and shared FFN inputs or check BF16 replay against HF and CPU FP64."""

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open

from tools.check_nemochonk_hc import _TOKENS, _bytes, _Error, _error
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _read, _run, _tensor

_DUMPS = ROOT / "reference-5f-ffn"
_MANIFEST = "df3c77f7722153b336dc827de641f44c7a8a646ef657afb6a2c0a835ff924b9d"
_L2, _PEAK = 0.02, 0.15


def _layers() -> Iterator[tuple[int, int, bool]]:
    # _run validates the manifest against params.json for M. HF groups each FFN
    # with its preceding mixer, counting both M and * as decoder layers.
    pattern = json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    if pattern.count("-") != 4 or pattern.count("E") != 28 or set(pattern) != set("M*-E"):
        raise ValueError("unexpected FFN schedule")
    decoder = -1
    for end, tag in enumerate(pattern):
        if tag in "M*":
            decoder += 1
        else:
            yield end, decoder, tag == "E"


def _inputs(end: int, dumps: list[safe_open]) -> list[torch.Tensor]:
    return [_tensor(data, f"ffn_input.{end}", (n, 3072)) for data, n in zip(dumps, _TOKENS, strict=True)]


def _prepare(out: Path, _: list[int], dumps: list[safe_open]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src:
        for end, _decoder, _shared in _layers():
            for x in _inputs(end, dumps):
                src.write(_bytes(x))
        print("input_bytes", src.tell())


def _oracle(weights: Weights, decoder: int, shared: bool, x: torch.Tensor) -> torch.Tensor:
    prefix = f"layers.{decoder}.mlp" + (".shared_experts" if shared else "")
    hidden = 4096 if shared else 12288

    def project(name: str, value: torch.Tensor, width: int) -> torch.Tensor:
        layer = torch.nn.Linear(value.shape[1], width, bias=False, device="meta")
        weights.load(layer, f"{prefix}.{name}")
        if layer.weight.dtype != torch.bfloat16:
            raise ValueError(f"{prefix}.{name}: expected BF16")
        return value @ layer.weight.double().T

    up = project("up_proj", x.double(), hidden)
    result = project("down_proj", (16 * torch.tanh(up / 16)).relu().square(), 3072)
    if not result.isfinite().all():
        raise ValueError(f"{prefix}: nonfinite FP64 result")
    return result


def _score(error: _Error) -> float:
    return max(error.rel_l2 / _L2, error.peak_rms / _PEAK)


def _compare(hf: torch.Tensor, gpu: torch.Tensor, oracle: torch.Tensor) -> tuple[float, bool, str]:
    raw = _error(hf, gpu)
    device, host = _error(oracle, gpu), _error(oracle, hf)
    closer = device.rel_l2 <= host.rel_l2 and device.peak_rms <= host.peak_rms
    report = (
        f"gpu_hf={raw.rel_l2:.12g}/{raw.peak_rms:.12g} "
        f"gpu_fp64={device.rel_l2:.12g}/{device.peak_rms:.12g} "
        f"hf_fp64={host.rel_l2:.12g}/{host.peak_rms:.12g} no_further={closer}"
    )
    return _score(raw), closer, report


def _check(out: Path, _: list[int], dumps: list[safe_open]) -> None:
    weights = Weights(ROOT)
    reports = []
    raw_failures = offending = failures = 0
    with (out / "output.bin").open("rb") as stream:
        for end, decoder, shared in _layers():
            field = "shared" if shared else "ffn"
            oracle = _oracle(weights, decoder, shared, torch.cat(_inputs(end, dumps)))
            for step, ref in enumerate(oracle.split(_TOKENS)):
                target = _tensor(dumps[step], f"{field}.{end}", (len(ref), 3072))
                hf, gpu = target.double(), _read(stream, target).double()
                if not gpu.isfinite().all():
                    raise ValueError(f"nonfinite output at {end} step {step}")
                score, accepted, report = _compare(hf, gpu, ref)
                details = []
                if score > 1:
                    raw_failures += 1
                    # Include peaks over the mixer limit even on high-RMS rows
                    # whose own normalization would hide them.
                    limit = _PEAK * hf.square().mean().sqrt().item()
                    for row in range(len(ref)):
                        ratio, closer, text = _compare(hf[row], gpu[row], ref[row])
                        peak = (gpu[row] - hf[row]).abs().max().item()
                        if ratio > 1 or peak > limit:
                            details.append(f"  row={row} {text}")
                            accepted &= closer
                    offending += len(details)
                    failures += int(not accepted)
                status = "HF" if score <= 1 else "FP64" if accepted else "FAIL"
                line = f"layer={end} field={field} step={step} status={status} {report}"
                reports.append((score, "\n".join([line, *details])))
        if stream.read(1):
            raise ValueError("trailing bytes in output.bin")
    print(f"relL2/peak_over_RMS, worst HF tolerance ratio first (limits {_L2}/{_PEAK})")
    for _, text in sorted(reports, reverse=True):
        print(text)
    print("mixers", len(reports), "raw_failures", raw_failures, "offending_rows", offending, "failures", failures)
    if failures or len(reports) != 256:
        raise SystemExit(1)


if __name__ == "__main__":
    _run(__doc__, _DUMPS, _MANIFEST, "M", prepare=_prepare, check=_check)

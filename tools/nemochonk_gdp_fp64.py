"""Compare Nano GDP replay and HF with a CPU FP64 recurrence from normalized inputs."""

import argparse
import math
import os
import resource
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import torch
from safetensors import safe_open
from torch.nn import functional

from tools.check_nemochonk_gdp import _cache
from tools.check_nemochonk_hc import _TOKENS, _error
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_mixer import _read, _tensor
from tools.nemochonk_reference import _memory, _swap

_LONG = (2338, 1, 1)
_Weights = dict[str, torch.Tensor]
_Cache = tuple[torch.Tensor, torch.Tensor]


def _weights(w: Weights, layer: int) -> _Weights:
    prefix = f"layers.{layer}.attention."
    weights = {}
    projections = ("wq", "wk", "wv", "wo_gate", "w_beta", "w_decay", "wo")
    for name in (*projections, "q_conv1d", "k_conv1d", "v_conv1d", "o_norm", "decay.A_log", "decay.dt_bias"):
        value = w._read(prefix + name + ("" if name.startswith("decay.") else ".weight"))
        if value.dtype != torch.bfloat16:
            raise ValueError(name)
        weights[name] = value.double()
    return weights


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()


def _tile(x: torch.Tensor, w: _Weights, cache: _Cache, eps: float) -> tuple[torch.Tensor, _Cache]:
    history, state = cache
    parts = []
    for name, old in zip("qkv", history.split((3072, 9216, 4608), dim=1), strict=True):
        raw = torch.cat((old, x @ w["w" + name].T))
        taps = w[name + "_conv1d"].T
        filtered = raw[: len(x)] * taps[0]
        for t in range(1, 4):
            filtered.addcmul_(raw[t : t + len(x)], taps[t])
        parts.append((functional.silu(filtered), raw[-3:].clone()))
    (q, q_tail), (k, k_tail), (v, v_tail) = parts
    q = _unit(q.view(-1, 24, 128)) / math.sqrt(128)
    k = _unit(k.view(-1, 24, 3, 128))
    v = v.view(-1, 24, 3, 64)
    beta = (x @ w["w_beta"].T).sigmoid().view(-1, 24, 3, 1)
    dt = torch.logaddexp(x @ w["w_decay"].T + w["decay.dt_bias"], x.new_zeros(()))
    decay = (-w["decay.A_log"].exp() * dt).exp()
    context = x.new_empty((len(x), 24, 64))
    # State is [head, value, key]. Decay precedes the first update; only the last is read.
    for t in range(len(x)):
        state.mul_(decay[t, :, None, None])
        for j in range(3):
            key = k[t, :, j, :, None]
            delta = (v[t, :, j] - torch.bmm(state, key).squeeze(-1)) * beta[t, :, j]
            state.baddbmm_(delta.unsqueeze(-1), key.transpose(1, 2))
        context[t] = torch.bmm(state, q[t, :, :, None]).squeeze(-1)
    context *= functional.silu(x @ w["wo_gate"].T).view_as(context)
    context *= (context.square().mean(-1, keepdim=True) + eps).rsqrt()
    mixer = (context.flatten(1) * w["o_norm"]) @ w["wo"].T
    return mixer, (torch.cat((q_tail, k_tail, v_tail), dim=1), state)


def _forward(w: _Weights, x: torch.Tensor, eps: float, cache: _Cache | None = None) -> tuple[torch.Tensor, _Cache]:
    if cache is None:
        cache = (torch.zeros(3, 16896, dtype=torch.float64), torch.zeros(24, 64, 128, dtype=torch.float64))
    mixer = torch.empty_like(x, dtype=torch.float64)
    for start in range(0, len(x), 256):
        rows = slice(start, start + 256)
        mixer[rows], cache = _tile(x[rows].double(), w, cache, eps)
    return mixer, cache


@torch.inference_mode()
def _prompt(w: Weights, layer: int, x: torch.Tensor) -> torch.Tensor:
    """Run a normalized CPU FP64 prompt [tokens, 3072] from zero cache at a native GDP layer."""
    if x.device.type != "cpu" or x.dtype != torch.float64 or x.ndim != 2 or x.shape[1] != 3072:
        raise ValueError("expected CPU FP64 [tokens, 3072]")
    return _forward(_weights(w, layer), x, w.config.rms_norm_eps)[0]


def _record_size(n: int) -> int:
    return 2 * (n * (3072 + 1536 + 16896) + 4 * 16896) + 4 * 24 * 64 * 128


def _layer(gpu: BinaryIO, layer: int, dumps: list[safe_open], steps: tuple[int, ...], reader: Weights) -> int:
    w, eps = _weights(reader, layer), reader.config.rms_norm_eps
    chain = None
    failed = 0
    for step, (data, n) in enumerate(zip(dumps, steps, strict=True)):
        inputs = _tensor(data, f"gdp.{layer}.input", (n, 3072))
        hf = _tensor(data, f"mixer.{layer}", (n, 3072))
        state = _tensor(data, f"gdp.{layer}.state", (24, 128, 64), torch.float32).transpose(1, 2).contiguous()
        for mode in ("isolated", "chained"):
            # Both prompt records start from zero. Decode in isolation imports HF's rounded cache.
            if step and mode == "isolated":
                old, saved = _cache(dumps[step - 1], layer)
                oracle, cache = _forward(w, inputs, eps, (old[-3:].double(), saved.double()))
            elif step or mode == "isolated":
                oracle, cache = _forward(w, inputs, eps, chain)
                chain = cache
            actual = _read(gpu, hf)
            gpu.seek(4 * 16896 * 2, 1)
            actual_state = _read(gpu, state)
            gpu.seek(n * (1536 + 16896) * 2, 1)
            for field, ref, host, device in (
                ("mixer", oracle, hf, actual),
                ("state", cache[1], state, actual_state),
            ):
                h, d = _error(ref, host), _error(ref, device)
                if not all(map(math.isfinite, (*h, *d))):
                    raise ValueError(f"invalid error: {layer} {step} {mode} {field}")
                passed = d.rel_l2 <= max(0.015, 1.5 * h.rel_l2) and d.peak_rms <= 1.5 * h.peak_rms
                failed += not passed
                print(
                    f"layer={layer} step={step} mode={mode} field={field} "
                    f"hf={h.rel_l2:.9g}/{h.peak_rms:.9g} gpu={d.rel_l2:.9g}/{d.peak_rms:.9g}",
                    "PASS" if passed else "FAIL",
                    flush=True,
                )
    return failed


@torch.inference_mode()
def _run(path: Path, selected: list[int], short: bool) -> None:
    w = Weights(ROOT)
    layers = [i for i, kind in enumerate(w._params["hybrid_layer_pattern"]) if kind == "M"]
    if len(layers) != 32 or len(set(selected)) != len(selected) or not set(selected) <= set(layers):
        raise ValueError(f"expected distinct GDP layer numbers from {layers}")
    steps = _TOKENS if short else _LONG
    directory = ROOT / ("reference-5c-gdp" if short else "reference-5j-gdp")
    stride = 2 * sum(map(_record_size, steps))
    if path.stat().st_size != stride * len(layers):
        raise ValueError(f"expected {stride * len(layers)} bytes in {path}")
    failed = 0
    print(directory, path, "errors relative_L2/peak_over_RMS vs FP64", flush=True)
    with ExitStack() as stack, path.open("rb") as gpu:
        dumps = [
            stack.enter_context(safe_open(directory / f"step-{s}.safetensors", framework="pt", device="cpu"))
            for s in range(len(steps))
        ]
        for i in selected:
            gpu.seek(layers.index(i) * stride)
            failed += _layer(gpu, i, dumps, steps, w)
            if gpu.tell() != (layers.index(i) + 1) * stride:
                raise ValueError(f"record size mismatch at layer {i}")
    print("comparisons", len(selected) * len(steps) * 4, "failures", failed)
    if failed:
        raise SystemExit(1)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="GPU output.bin")
    parser.add_argument("--layers", nargs="+", type=int, required=True, help="native GDP layer numbers")
    parser.add_argument("--short", action="store_true", help="use the 27+7 reference and replay")
    parser.add_argument("--mem-floor", type=int, default=5, help="minimum available GiB")
    args = parser.parse_args()
    floor = (args.mem_floor << 30) + (512 << 20)
    low = _memory()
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
        _run(args.output, args.layers, args.short)
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

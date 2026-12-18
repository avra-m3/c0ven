"""Replay entire Nano MoE layer-steps that exceed the routed checker limits, on CPU.

Both paths use the HF gate by default. With --routes actual each path and HF
are compared to the same oracle built with that path's emitted gate.
"""

import argparse
import json
import math
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO, NamedTuple, Protocol

import numpy as np
import torch
from safetensors import safe_open

from tools.check_nemochonk_ffn import _layers, _oracle
from tools.check_nemochonk_hc import _Error, _error, _modules
from tools.check_nemochonk_routed import _L2, _PEAK, _Record, _records, _same
from tools.check_nemochonk_router import _STEPS, _gate, _read
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_readback import checkpoint_reader
from tools.nemochonk_reference import _memory, _swap
from tools.nemochonk_router_reference import _REF


class _Gate(Protocol):
    @property
    def ids(self) -> torch.Tensor: ...

    @property
    def weights(self) -> torch.Tensor: ...


class _Replay(NamedTuple):
    routed: torch.Tensor
    ffn: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


def _replay(stream: BinaryIO, r: _Record, mode: str) -> _Replay:
    n = len(r.ids)
    routed = _read(stream, n, 768, torch.bfloat16)
    ffn = _read(stream, n, 3072, torch.bfloat16)
    ids = _read(stream, n, 10, torch.int32)
    weights = _read(stream, n, 10, torch.float32)
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort().values.diff() == 0).any() or weights.min() < 0:
        raise ValueError(f"{mode} step={r.step} layer={r.layer}: invalid gate")
    if mode == "forced" and not (_same(ids, r.ids) and _same(weights, r.weights)):
        raise ValueError(f"step={r.step} layer={r.layer}: altered forced gate")
    return _Replay(routed, ffn, ids, weights)


def _down(ref: BinaryIO, r: _Record) -> torch.Tensor:
    n = len(r.ids)
    ref.seek(r.offset * _REF + n * 2 * (3072 + 3072))
    down = _read(ref, n, 768, torch.bfloat16)
    ref.seek(n * 2 * 768, 1)
    up = _read(ref, n, 3072, torch.bfloat16)
    gate = _gate(ref, n)
    if r.shared is None or not _same(up + r.shared, r.ffn):
        raise ValueError("router up and shared branch do not reproduce HF FFN")
    if not (_same(gate.ids.int(), r.ids) and _same(gate.weights, r.weights)):
        raise ValueError("router fixture and HF gate disagree")
    return down.double()


def _lookup() -> np.ndarray:
    # Index by E8M0 scale byte and packed E2M1 pair, low nibble first.
    mag = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    packed = np.arange(256)
    pairs = np.concatenate((mag, -mag))[np.stack((packed & 15, packed >> 4), axis=1)]
    return np.ldexp(pairs[None], np.arange(-127, 128)[:, None, None])


_PAIRS = _lookup()


def _matrix(read: Callable[[str], np.ndarray], key: str, rows: int, cols: int) -> torch.Tensor:
    packed, scale = read(key + ".weight"), read(key + ".weight_scale")
    if packed.shape != (rows, cols // 2) or scale.shape != (rows, cols // 32) or scale.max() == 255:
        raise ValueError(f"{key}: invalid packed matrix or reserved scale")
    values = _PAIRS[scale[:, :, None], packed.reshape(rows, -1, 16)]
    return torch.from_numpy(values.reshape(rows, cols))


def _expert_sum(
    read: Callable[[str], np.ndarray], layer: int, down: torch.Tensor, gates: Sequence[_Gate]
) -> list[torch.Tensor]:
    # One product per distinct (expert, token), even when gate order or weights differ.
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for path, gate in enumerate(gates):
        for row, ids in enumerate(gate.ids.tolist()):
            for slot, expert in enumerate(ids):
                groups.setdefault(expert, []).append((path, row, slot))
    sums = [torch.zeros_like(down) for _ in gates]
    for expert, picks in sorted(groups.items()):
        key = f"layers.{layer - 1}.experts.{expert}"
        paths, rows, slots = torch.tensor(picks).T
        tokens, inverse = rows.unique(return_inverse=True)
        hidden = down[tokens] @ _matrix(read, key + ".w1", 4096, 768).T
        hidden.div_(16).tanh_().mul_(16).relu_().square_()
        output = hidden @ _matrix(read, key + ".w2", 768, 4096).T
        for path, gate in enumerate(gates):
            mask = paths == path
            idx = rows[mask]
            weights = gate.weights[idx, slots[mask]].double()
            sums[path][idx] += output[inverse[mask]] * weights[:, None]
    return sums


def _projection(index: dict[str, str], layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    def load(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        key = f"layers.{layer - 1}.routed_expert_{name}.weight"
        with safe_open(ROOT / index[key], framework="pt", device="cpu") as source:
            x = source.get_tensor(key)
            if x.shape != shape or x.dtype != torch.bfloat16 or not x.isfinite().all():
                raise ValueError(key)
            return x.double()

    return load("norm", (768,)), load("up_proj", (3072, 768))


def _failed(e: _Error) -> bool:
    return e.rel_l2 > _L2 or e.peak_rms > _PEAK


def _report(where: str, hf: torch.Tensor, gpu: torch.Tensor, oracle: torch.Tensor, raw: _Error) -> bool:
    def compare(label: str, x: int | slice, direct: _Error) -> bool:
        device, host = _error(oracle[x], gpu[x]), _error(oracle[x], hf[x])
        within = (
            math.isfinite(host.rel_l2)
            and math.isfinite(host.peak_rms)
            and device.rel_l2 <= max(0.015, 1.5 * host.rel_l2)
            and device.peak_rms <= 1.5 * host.peak_rms
        )
        print(
            where,
            label,
            f"gpu_hf={direct.rel_l2:.10g}/{direct.peak_rms:.10g}",
            f"gpu_fp64={device.rel_l2:.10g}/{device.peak_rms:.10g}",
            f"hf_fp64={host.rel_l2:.10g}/{host.peak_rms:.10g} within={within}",
        )
        return within

    if not oracle.isfinite().all():
        raise ValueError(f"{where}: nonfinite oracle")
    within = compare(f"mixer rows={len(hf)} hf_failed={_failed(raw)}", slice(None), raw)
    # A row with unusually large RMS can violate the mixer peak but pass its own limit.
    peaks = (gpu.double() - hf.double()).abs().amax(1)
    limit = _PEAK * hf.double().square().mean().sqrt().item()
    worst = int(peaks.argmax())
    for row, peak in enumerate(peaks.tolist()):
        direct = _error(hf[row], gpu[row])
        if _failed(direct) or peak > limit or row == worst:
            compare(f"row={row}", row, direct)
    return _failed(raw) and not within


def _run(directory: Path, router: Path, case: str, routes: str) -> None:
    read = checkpoint_reader(ROOT)
    weights = Weights(ROOT)
    modules = _modules(weights, json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"])
    decoders = {i: d for i, d, shared in _layers() if shared}
    index = json.loads((ROOT / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    count = affected = failures = 0
    expected = 28 * sum(_STEPS[case])
    if (router / "ref.bin").stat().st_size != expected * _REF:
        raise ValueError("wrong router fixture size")
    print("metrics=relative_L2/peak_over_RMS routes=" + routes)
    with (
        (router / "ref.bin").open("rb") as ref,
        (directory / "forced/output.bin").open("rb") as forced,
        (directory / "own/output.bin").open("rb") as own,
    ):
        for r in _records(case, prepare=True):
            count += len(r.ids)
            paths = {"forced": _replay(forced, r, "forced"), "own": _replay(own, r, "own")}
            fields = {"routed": r.routed, "ffn": r.ffn}
            raw = {(m, f): _error(h, getattr(p, f)) for m, p in paths.items() for f, h in fields.items()}
            if not any(map(_failed, raw.values())):
                continue
            affected += 1
            where = f"step={r.step} layer={r.layer}"
            print(where, "replaying", len(r.ids), "rows", flush=True)
            down = _down(ref, r)
            # Keep both branches in FP64 through the addition. Reusing HF's rounded
            # shared output here would attribute its arithmetic error only to the GPU.
            assert r.post is not None
            decoder = decoders[r.layer]
            prefix = f"layers.{decoder}."
            _, _, x = modules[prefix + "ffn_hc"](r.post.unsqueeze(0))
            normalized = modules[prefix + "post_attention_layernorm"](x.bfloat16())
            shared = _oracle(weights, decoder, True, normalized.reshape(-1, 3072))
            gamma, up = _projection(index, r.layer)
            groups = [("forced",), ("own",)] if routes == "actual" else [("forced", "own")]
            sums = _expert_sum(read, r.layer, down, [paths[modes[0]] for modes in groups])
            for modes, routed in zip(groups, sums, strict=True):
                norm = routed * (routed.square().mean(1, keepdim=True) + 1e-5).rsqrt() * gamma
                ffn = norm @ up.T + shared
                for mode in modes:
                    for field, oracle in (("routed", routed), ("ffn", ffn)):
                        actual = getattr(paths[mode], field)
                        failures += _report(f"{where} {mode} {field}", fields[field], actual, oracle, raw[mode, field])
            print(where, "cumulative_failures", failures, flush=True)
        if count != expected or forced.read(1) or own.read(1):
            raise ValueError("incomplete coverage or trailing bytes")
    print("queries_by_path", count, "affected_layer_steps", affected, "unresolved_mixers", failures)
    if failures:
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--case", choices=_STEPS, required=True)
    parser.add_argument("--routes", choices=("hf", "actual"), default="hf")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available GiB")
    args = parser.parse_args()
    floor = (args.mem_floor << 30) + (512 << 20)
    low = _memory()
    if args.mem_floor < 5 or low < floor + (3 << 30) or torch.version.cuda is not None:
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
        _run(args.directory, args.router, args.case, args.routes)
    finally:
        stop.set()
        watcher.join()
        print("min_available_B", low, "pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

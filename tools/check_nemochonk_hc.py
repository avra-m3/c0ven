"""Prepare CPU Nano hyperconnection fixtures or check the harness output in DIR."""

import argparse
import hashlib
import json
import math
import os
import resource
import threading
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch
from safetensors.torch import load_file
from transformers.models.mistral5_nemochonk import convert_mistral5_nemochonk_to_hf as converter
from transformers.models.mistral5_nemochonk import modeling_mistral5_nemochonk as hf

from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_reference import _digest, _memory, _swap

_DUMPS = ROOT / "reference-5a-hf3"
_MANIFEST = "8420e4eea0a16a6be25400972352042ebd902d5d20244a945d319ac8c1d452a5"
_TOKENS = (27, 1, 1, 1, 1, 1, 1, 1)


class _Error(NamedTuple):
    rel_l2: float
    peak_rms: float
    rmse: float

    def score(self) -> float:
        return max(self.rel_l2 / 0.005, self.peak_rms / 0.04)


def _error(ref: torch.Tensor, actual: torch.Tensor) -> _Error:
    ref = ref.double()
    delta = actual.double() - ref
    rms = ref.square().mean().sqrt().item()
    rmse = delta.square().mean().sqrt().item()
    peak = delta.abs().max().item()
    if not all(map(math.isfinite, (rms, rmse, peak))) or (not rms and peak):
        return _Error(math.inf, math.inf, rmse)
    return _Error(rmse / (rms or 1), peak / (rms or 1), rmse)


def _bytes(x: torch.Tensor) -> memoryview:
    if x.dtype != torch.bfloat16 or not x.isfinite().all():
        raise ValueError("expected finite BF16")
    return memoryview(x.contiguous().view(torch.uint8).numpy()).cast("B")


def _projections(out: Path, w: Weights, inputs: torch.Tensor) -> None:
    hashes = {}
    for item in w._plan.values():
        if item.operation != "fp8" or not item.targets[0].startswith(converter.TEXT_PREFIX):
            continue
        name, scale = item.sources
        rows, cols = item.shapes[0]
        digest = hashlib.sha256()
        probe = name == "layers.5.attention.wq.weight"
        original, converted = [], []
        squared = 0.0
        for first in range(0, rows, 256):
            count = min(rows - first, 256)
            weight = w._read(name, first, count)
            packed = converter.quantize_mxfp8(weight, w._read(scale, first, count), "cpu")
            rounded = w._dequantize(*packed, torch.bfloat16)
            digest.update(_bytes(rounded))
            if probe:
                squared += (weight.double() - rounded.double()).square().sum().item()
                original.append(inputs @ weight.float().T)
                converted.append(inputs @ rounded.float().T)
        if probe:
            metrics = _error(torch.cat(original, 1), torch.cat(converted, 1))
            print(name, "tokens", len(inputs), "weight_RMSE", math.sqrt(squared / (rows * cols)), "output", metrics)
        hashes[name] = digest.hexdigest()
    if len(hashes) != 96 or "layers.5.attention.wq.weight" not in hashes:
        raise ValueError("unexpected HF projection plan")
    (out / "projections.txt").write_text("".join(f"{name} {sha}\n" for name, sha in hashes.items()))
    print("projections", len(hashes))


def _modules(w: Weights, pattern: str) -> dict[str, torch.nn.Module]:
    modules = {}
    layer = -1
    for symbol in pattern:
        if symbol in "M*":
            layer += 1
            names = ("attn_hc", "input_layernorm")
        else:
            names = ("ffn_hc", "post_attention_layernorm")
        for name in names + (("mlp.hc", "mlp.norm") if symbol == "E" else ()):
            key = f"layers.{layer}.{name}"
            if name.endswith("_hc"):
                modules[key] = hf.Mistral5NemochonkTextHyperConnection(w.config)
            elif name == "mlp.hc":
                modules[key] = hf.Mistral5NemochonkTextHyperHead(w.config)
            else:
                modules[key] = hf.Mistral5NemochonkTextRMSNorm(w.config.hidden_size, eps=w.config.rms_norm_eps)
    modules["hc_head"] = hf.Mistral5NemochonkTextHyperHead(w.config)
    modules["norm"] = hf.Mistral5NemochonkTextRMSNorm(w.config.hidden_size, eps=w.config.rms_norm_eps)
    for key, module in modules.items():
        w.load(module.eval(), key)
    return modules


def _prepare(out: Path, manifest: dict) -> None:
    for module in (hf, converter):
        path = Path(module.__file__)
        if _digest(path) != manifest["reference_sources"][path.name]:
            raise ValueError(path)
    for name, sha in manifest["sha256"].items():
        if _digest(ROOT / name) != sha:
            raise ValueError(name)
    pattern = manifest["schedule"]
    w = Weights(ROOT)
    modules = _modules(w, pattern)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "input.bin").open("wb") as src, (out / "expected.bin").open("wb") as dst:
        for step, tokens in enumerate(_TOKENS):
            path = _DUMPS / f"step-{step}.safetensors"
            if _digest(path) != manifest["files"][path.name]["sha256"]:
                raise ValueError(path)
            data = load_file(path)
            ids = data["input_ids"].reshape(tokens)
            src.write(ids.to(torch.uint32).numpy().tobytes())
            embedding = torch.cat([w._read("tok_embeddings.weight", token, 1) for token in ids.tolist()])
            residual = embedding.view(1, tokens, 1, 3072).expand(-1, -1, 3, -1).contiguous()
            dst.write(_bytes(residual))
            layer = -1
            for i, symbol in enumerate(pattern):
                if symbol in "M*":
                    layer += 1
                    pre_mixer = residual
                    kind, hc, norm = "mixer", "attn_hc", "input_layernorm"
                else:
                    kind, hc, norm = "ffn", "ffn_hc", "post_attention_layernorm"
                src.write(_bytes(residual))
                src.write(_bytes(data[f"{kind}.{i}"]))
                prefix = f"layers.{layer}."
                _, _, read = modules[prefix + hc](residual)
                rms = modules[prefix + norm]
                normalized = rms(read.to(rms.weight.dtype))
                if step == 0 and i == 5:
                    _projections(out, w, normalized[0].float())
                residual = data[f"residual.{i}"]
                for x in (read, normalized, residual):
                    dst.write(_bytes(x))
                if symbol == "E":
                    shortcut = modules[prefix + "mlp.hc"](pre_mixer)
                    dst.write(_bytes(shortcut))
                    dst.write(_bytes(modules[prefix + "mlp.norm"](shortcut.to(normalized.dtype))))
            src.write(_bytes(residual))
            read = modules["hc_head"](residual)
            normalized = modules["norm"](read)
            torch.testing.assert_close(normalized, data["normalized"], atol=0, rtol=0)
            dst.write(_bytes(read))
            dst.write(_bytes(normalized))
            print("step", step, "tokens", tokens, "input_bytes", src.tell(), "expected_bytes", dst.tell())
    sha = _digest(out / "expected.bin")
    (out / "expected.sha256").write_text(sha + "\n")
    print("expected.sha256", sha)


def _read(f: BinaryIO, count: int) -> torch.Tensor:
    buf = bytearray(count * 2)
    if f.readinto(buf) != len(buf):
        raise EOFError(f.name)
    return torch.frombuffer(buf, dtype=torch.bfloat16)


def _check(out: Path, pattern: str) -> None:
    expected = out / "expected.bin"
    if _digest(expected) != (out / "expected.sha256").read_text().strip():
        raise ValueError("expected.bin hash mismatch")
    rows = []
    failed = 0
    with expected.open("rb") as ref, (out / "output.bin").open("rb") as gpu:
        for step, tokens in enumerate(_TOKENS):
            width = tokens * 3072
            a, b = _read(ref, 3 * width), _read(gpu, 3 * width)
            exact = torch.equal(a.view(torch.int16), b.view(torch.int16))
            print("step", step, "embedding_exact", exact)
            failed += not exact
            for i, symbol in enumerate(pattern + "H"):
                fields = {"read": 1, "norm": 1}
                if symbol != "H":
                    fields["write"] = 3
                if symbol == "E":
                    fields.update(shortcut_read=1, shortcut_norm=1)
                errors = {name: _error(_read(ref, width * n), _read(gpu, width * n)) for name, n in fields.items()}
                score = max(e.score() for e in errors.values())
                failed += score > 1
                row = f"step={step} entry={i}:{symbol} " + " ".join(
                    f"{k}={e.rel_l2:.9g}/{e.peak_rms:.9g}/{e.rmse:.9g}" for k, e in errors.items()
                )
                if symbol == "H":
                    print(row)
                else:
                    rows.append((score, row))
        if ref.read(1) or gpu.read(1):
            raise ValueError("trailing bytes")
    print("relL2/peak_over_RMS/RMSE, worst tolerance ratio first")
    for _, row in sorted(rows, reverse=True):
        print(row)
    print("rows", len(rows), "failures", failed)
    if failed or len(rows) != 576:
        raise SystemExit(1)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mem-floor", type=int, default=5, help="minimum available GiB")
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
        path = _DUMPS / "manifest.json"
        if _digest(path) != _MANIFEST:
            raise ValueError(path)
        manifest = json.loads(path.read_text())
        if args.mode == "prepare":
            _prepare(args.directory, manifest)
        else:
            _check(args.directory, manifest["schedule"])
    finally:
        stop.set()
        watcher.join()
        print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "min_available_B", low)
        print("pswp_before", before, "pswp_after", _swap())


if __name__ == "__main__":
    _main()

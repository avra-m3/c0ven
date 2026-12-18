"""Compare both long prompt residual trajectories with an independent FP64 forward."""

import argparse
import hashlib
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from transformers.models.mistral5_nemochonk import modeling_mistral5_nemochonk as hf

from tools.check_nemochonk_ffn import _oracle
from tools.check_nemochonk_hc import _error
from tools.check_nemochonk_sparse import _reference
from tools.nemochonk_attention_double import _attention
from tools.nemochonk_gdp_fp64 import _forward, _prompt, _weights
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_readback import checkpoint_reader
from tools.nemochonk_reference import _digest, _memory, _swap
from tools.nemochonk_routed_fp64 import _expert_sum


class _Selection(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor


def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight


def _trajectory(
    w: Weights,
    ids: list[int],
    pattern: str,
    out: Path,
    *,
    steps: tuple[int, ...] = (),
    forced: dict[int, _Selection] | None = None,
) -> Iterator[torch.Tensor]:
    read = checkpoint_reader(ROOT)
    initial = torch.cat([w._read("tok_embeddings.weight", token, 1) for token in ids]).double()
    residual = initial[:, None, :].expand(-1, 3, -1)
    decoder = -1
    forget = w._params["residual"]["wide_residual"]["retention"]["max_forget"]
    for i, tag in enumerate(pattern):
        mixer = tag in "M*"
        if mixer:
            decoder += 1
            shortcut = residual
        prefix = f"layers.{i - (tag == 'E')}."
        block = prefix + ("attention" if mixer else "ffn")
        base = block + "_connection."
        gain = 2 * w._read(base + "writer.write_logit").double().sigmoid()
        keep = 1 - forget * (-w._read(base + "writer.discount.retention_logit").double()).sigmoid()
        reader = w._read(base + "reader.read_logit").double().sigmoid()
        x = _norm(reader.reshape(3) @ residual, w._read(block + "_norm.weight").double())
        if tag == "M" and steps:
            params = _weights(w, i)
            cache = None
            parts = []
            for step, rows in enumerate(x.split(steps)):
                part, cache = _forward(params, rows, w.config.rms_norm_eps, cache)
                parts.append(part)
                cache[1].transpose(1, 2).contiguous().numpy().tofile(out / f"state-{i}-{step}.bin")
            y = torch.cat(parts)
            del params
        elif tag == "M":
            y = _prompt(w, i, x)
        elif tag == "*":
            with torch.device("meta"):
                attention = hf.Mistral5NemochonkTextAttention(w.config, decoder)
            w.load(attention, f"layers.{decoder}.self_attn")
            y = _attention(attention.double().eval(), x)
            del attention
        elif tag == "-":
            y = _oracle(w, decoder, False, x)
        else:
            pre = w._read(prefix + "shortcut_moe_reader.read_logit").double().sigmoid()
            gate = _norm(pre.reshape(3) @ shortcut, w._read(prefix + "shortcut_moe_pre_norm.weight").double())
            if forced is None:
                scores = (gate @ w._read(prefix + "gate.weight").double().T).sigmoid()
                picks = (scores + w._read(prefix + "router_biases").double()).topk(10).indices
                selected = scores.gather(1, picks)
                weights = 3.16 * selected / (selected.sum(1, keepdim=True) + 1e-20)
            else:
                picks, weights = forced[i]
            picks.numpy().tofile(out / f"ids-{i}.bin")
            latent = gate @ w._read(prefix + "routed_expert_down_proj.weight").double().T
            routed = _expert_sum(read, i, latent, [_Selection(picks, weights)])[0]
            z = _norm(routed, w._read(prefix + "routed_expert_norm.weight").double())
            y = z @ w._read(prefix + "routed_expert_up_proj.weight").double().T + _oracle(w, decoder, True, x)
        if y.dtype != torch.float64 or not y.isfinite().all():
            raise ValueError(f"invalid output at {i}")
        residual = residual * keep.reshape(3, 1) + y[:, None, :] * gain.reshape(3, 1)
        yield residual


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=Path, help="long engine result directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mem-floor", type=int, required=True)
    args = parser.parse_args()
    low = _memory()
    floor = args.mem_floor << 30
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
    sha, paths, n = _reference("long")
    manifest = json.loads((paths[0].parent / "manifest.json").read_text())
    pattern = manifest["schedule"]
    ids = manifest["prompt"]["input_ids"]
    if torch.from_file(str(args.gpu / "tokens.bin"), size=n, dtype=torch.int32).tolist() != ids:
        raise ValueError("prompt mismatch")
    w = Weights(ROOT)
    w.config._experts_implementation = "eager"
    args.output.mkdir()
    print("base", sha, "input", _digest(args.gpu / "residuals.bin"), "pswp_before", _swap())
    failures = []
    with (args.gpu / "residuals.bin").open("rb") as gpu:
        for i, oracle in enumerate(_trajectory(w, ids, pattern, args.output)):
            with safe_open(ROOT / "reference-5g-long/step-0.safetensors", framework="pt") as data:
                key = f"residual.{i}"
                ref = data.get_tensor(key)[0]
                if (
                    hashlib.sha256(ref.view(torch.uint8).numpy()).hexdigest()
                    != manifest["original_dtype_shape_sha256"][0][key][2]
                ):
                    raise ValueError(key)
                got = torch.frombuffer(bytearray(gpu.read(n * 9216 * 2)), dtype=torch.bfloat16).reshape_as(ref)
                h, g = _error(oracle, ref), _error(oracle, got)
                passed = g.rel_l2 <= max(0.015, 1.5 * h.rel_l2) and g.peak_rms <= 1.5 * h.peak_rms
                if not passed:
                    failures.append(i)
                oracle.numpy().tofile(args.output / f"residual-{i}.bin")
                print(i, pattern[i], "HF", *h[:2], "GPU", *g[:2], "within", passed, "low", low)
    print("FP64 failures", failures, "min_available_B", low, "pswp_after", _swap())
    if failures or i != 71:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()

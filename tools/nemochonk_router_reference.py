"""Write layer-major Nano shortcut, latent projection and router fixtures from pinned CPU HF."""

import argparse
import json
import os
import resource
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import torch
from safetensors import safe_open
from transformers.models.mistral5_nemochonk import modeling_mistral5_nemochonk as hf

from tools import nemochonk_reference as ref
from tools.check_nemochonk_hc import _DUMPS, _MANIFEST, _TOKENS
from tools.check_nemochonk_sparse import _reference
from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import REV, ROOT
from tools.nemochonk_sparse_reference import _hash

_INPUT = 2 * (3 * 3072 + 768)
_REF = 2 * (3 * 3072 + 2 * 768) + 4 * (512 + 10 + 10)


def _archive(case: str) -> tuple[dict, list[Path], tuple[int, ...]]:
    if case == "long":
        sha, paths, prompt = _reference(case)
        if prompt != 2338:
            raise ValueError(prompt)
        print("manifest.sha256", sha)
        manifest = json.loads((paths[0].parent / "manifest.json").read_text())
        return manifest, [ROOT / "reference-5g-long" / p.name for p in paths], (prompt, 1, 1)

    path = _DUMPS / "manifest.json"
    if ref._digest(path) != _MANIFEST:
        raise ValueError(path)
    print("manifest.sha256", _MANIFEST)
    manifest = json.loads(path.read_text())
    if manifest["checkpoint"] != REV or manifest["transformers_commit"] != ref.PIN:
        raise ValueError("unexpected short reference revision")
    for base, group in ((ROOT, "sha256"), (Path(hf.__file__).parent, "reference_sources")):
        for name, sha in manifest[group].items():
            if ref._digest(base / name) != sha:
                raise ValueError(base / name)
    paths = [_DUMPS / f"step-{step}.safetensors" for step in range(len(_TOKENS))]
    for path in paths:
        if ref._digest(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(path)
    return manifest, paths, _TOKENS


def _write(file: BinaryIO, *tensors: torch.Tensor) -> None:
    for tensor in tensors:
        file.write(tensor.contiguous().view(torch.uint8).numpy())


def _record(src: BinaryIO, dst: BinaryIO, data: dict, mlp: torch.nn.Module, end: int, *, tokens: int) -> None:
    residual = data[f"residual.{end - 2}"]
    routed = data[f"routed.{end}"]
    if residual.shape != (1, tokens, 3, 3072) or routed.shape != (tokens, 768):
        raise ValueError(f"bad inputs at {end}")
    reader = mlp.hc(residual)
    normalized = mlp.norm(reader)
    gate = mlp.gate(normalized)
    logits, weights, ids = saved = tuple(data[f"router.{end}.{k}"] for k in ("logits", "weights", "ids"))
    for actual, expected in zip(gate, saved, strict=True):
        if actual.dtype != expected.dtype or not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
            raise ValueError(f"router mismatch at {end}")
    if logits.shape != (tokens, 512) or ids.shape != (tokens, 10) or weights.shape != ids.shape:
        raise ValueError(f"bad router shape at {end}")
    if logits.dtype != torch.float32 or weights.dtype != torch.float32 or ids.dtype != torch.int64:
        raise ValueError(f"bad router dtype at {end}")
    down = mlp.fc1_latent_proj(normalized.reshape(tokens, 3072))
    norm = mlp.latent_norm(routed)
    up = mlp.fc2_latent_proj(norm)
    if reader.shape != (1, tokens, 3072) or normalized.shape != reader.shape or up.shape != (tokens, 3072):
        raise ValueError(f"bad shortcut or up shape at {end}")
    if down.shape != routed.shape or norm.shape != routed.shape:
        raise ValueError(f"bad latent shape at {end}")
    if any(x.dtype != torch.bfloat16 for x in (residual, routed, reader, normalized, down, norm, up)):
        raise ValueError(f"expected BF16 at {end}")
    _write(src, residual, routed)
    _write(dst, reader, normalized, down, norm, up, logits, ids.int(), weights)


@torch.inference_mode()
def _run(out: Path, case: str) -> None:
    manifest, paths, lengths = _archive(case)
    pattern = manifest["schedule"]
    if pattern.count("E") != 28 or pattern != json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]:
        raise ValueError("unexpected schedule")
    mixers = [i for i, c in enumerate(pattern) if c in "M*"]
    layers = [(mixers.index(i - 1), i) for i, c in enumerate(pattern) if c == "E"]
    weights = Weights(ROOT)
    weights.config._experts_implementation = "eager"
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        archives = [stack.enter_context(safe_open(p, framework="pt", device="cpu")) for p in paths]
        src = stack.enter_context((out / "input.bin").open("wb"))
        dst = stack.enter_context((out / "ref.bin").open("wb"))
        for layer, end in layers:
            with torch.device("meta"):
                mlp = hf.Mistral5NemochonkTextMoE(weights.config, layer).eval()
            for name in ("hc", "norm", "gate", "fc1_latent_proj", "latent_norm", "fc2_latent_proj"):
                weights.load(getattr(mlp, name), f"layers.{layer}.mlp.{name}")
            keys = [f"residual.{end - 2}", f"routed.{end}"]
            keys.extend(f"router.{end}.{k}" for k in ("logits", "weights", "ids"))
            for step, (archive, tokens) in enumerate(zip(archives, lengths, strict=True)):
                data = {key: archive.get_tensor(key) for key in keys}
                if case == "long":
                    # The sparse archive kept digests only. Check the recaptured tensors before use.
                    hashes = manifest["original_dtype_shape_sha256"][step]
                    for key, x in data.items():
                        if [str(x.dtype), list(x.shape), _hash(x)] != hashes[key]:
                            raise ValueError(f"step {step} recapture mismatch: {key}")
                _record(src, dst, data, mlp, end, tokens=tokens)
            print("E", end, "bitwise exact HF gates", lengths)
    for name, stride in (("input.bin", _INPUT), ("ref.bin", _REF)):
        path = out / name
        if path.stat().st_size != len(layers) * sum(lengths) * stride:
            raise ValueError(path)
        print(name, path.stat().st_size, ref._digest(path))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=("short", "long"), required=True)
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available GiB")
    args = parser.parse_args()
    floor = args.mem_floor << 30
    low = ref._memory()
    if args.mem_floor < 5 or low < floor + (1 << 30) or torch.version.cuda is not None:
        raise RuntimeError("expected CPU torch and sufficient memory above the 5 GiB floor")
    stop = threading.Event()
    before = ref._swap()

    def guard() -> None:
        nonlocal low
        while not stop.wait(0.1):
            low = min(low, ref._memory())
            if low < floor:
                print("memory guard", low, ref._swap(), flush=True)
                os._exit(2)

    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        _run(args.directory, args.case)
    finally:
        stop.set()
        watcher.join()
        print("min_available_B", low, "peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print("pswp", before, ref._swap())


if __name__ == "__main__":
    _main()

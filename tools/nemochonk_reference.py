"""Stream the pinned Transformers Nano draft on CPU. Run with its src directory first on PYTHONPATH.

The converter groups a mixer and its optional FFN in one decoder layer. The input to ffn_hc
is the intermediate residual. The layer output is the last residual of the pair.
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

import safetensors
import torch
import transformers
from safetensors.torch import save_file
from transformers import Mistral5NemochonkForCausalLM

from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import REV, ROOT

PIN = "793e698992c59d7ccf369ae999b24f2d3244f957"


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _memory() -> int:
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024


def _swap() -> list[int]:
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return [int(vm[k]) for k in ("pswpin", "pswpout")]


def _capture(
    model: Mistral5NemochonkForCausalLM,
    weights: Weights,
    pattern: str,
    tensors: dict[str, torch.Tensor],
    *,
    gdp_cache: bool,
    mqa_cache: bool,
    ffn_input: bool = False,
) -> None:
    def stream(module: torch.nn.Module, name: str) -> None:
        def load(m: torch.nn.Module, args: tuple) -> None:
            weights.load(m, name)

        def release(m: torch.nn.Module, args: tuple, output: object) -> None:
            m.to_empty(device="meta")

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release)

    def record(m: torch.nn.Module, args: tuple, output: torch.Tensor, *, key: str) -> None:
        if key in tensors:
            raise ValueError(f"duplicate {key}")
        tensors[key] = output.detach().clone().contiguous()

    def layer_hooks(layer: torch.nn.Module, i: int) -> None:
        def gdp(m: torch.nn.Module, args: tuple, kwargs: dict, output: torch.Tensor) -> None:
            cache = kwargs["cache"]
            state = cache.get_recurrent_state(m.layer_idx, state_idx=0)
            if state.dtype != torch.float32:
                raise ValueError(f"expected FP32 recurrent state at {i}")
            record(m, args, kwargs["hidden_states"], key=f"gdp.{i}.input")
            record(m, args, cache.get_conv_state(m.layer_idx, state_idx=0), key=f"gdp.{i}.conv")
            record(m, args, state, key=f"gdp.{i}.state")

        def mqa(m: torch.nn.Module, args: tuple, kwargs: dict, output: tuple) -> None:
            # The cache holds one KV head before eager attention repeats it for the query heads.
            slot = kwargs["cache"].layers[m.layer_idx]
            record(m, args, kwargs["hidden_states"], key=f"mqa.{i}.input")
            record(m, args, slot.keys, key=f"mqa.{i}.key")
            record(m, args, slot.values, key=f"mqa.{i}.value")

        def router(m: torch.nn.Module, args: tuple, output: tuple[torch.Tensor, ...]) -> None:
            logits, scores, ids = output
            tensors[f"router.{i + 1}.ids"] = ids.contiguous()
            tensors[f"router.{i + 1}.weights"] = scores.contiguous()
            tensors[f"router.{i + 1}.logits"] = logits.contiguous()

        def check_shared(m: torch.nn.Module, args: tuple) -> None:
            # Only the routed branch takes its input from the pre-mixer residual.
            x = tensors[f"ffn_input.{end}"]
            if args[0].dtype != x.dtype or not torch.equal(args[0].view(torch.int16), x.view(torch.int16)):
                raise ValueError(f"shared input differs from MLP input at {end}")

        end = i
        if layer.mlp is not None:
            end += 1
            layer.ffn_hc.register_forward_pre_hook(lambda m, a: record(m, a, a[0], key=f"residual.{i}"))
            if ffn_input:
                layer.mlp.register_forward_pre_hook(lambda m, a: record(m, a, a[0], key=f"ffn_input.{end}"))
            if pattern[end] == "E":
                if ffn_input:
                    layer.mlp.shared_experts.register_forward_pre_hook(check_shared)
                layer.mlp.gate.register_forward_hook(router)
                layer.mlp.experts.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"routed.{end}"))
                layer.mlp.shared_experts.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"shared.{end}"))
            layer.mlp.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"ffn.{end}"))
        layer.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"residual.{end}"))
        layer.self_attn.register_forward_hook(
            lambda m, a, y: record(m, a, y[0] if isinstance(y, tuple) else y, key=f"mixer.{i}")
        )
        if pattern[i] == "*":
            layer.self_attn.indexer.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"index.{i}"))
            if mqa_cache:
                layer.self_attn.register_forward_hook(mqa, with_kwargs=True)
                layer.self_attn.q_proj.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"mqa.{i}.query"))
                layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda m, a: record(m, a, a[0], key=f"mqa.{i}.context")
                )
        elif gdp_cache:
            layer.self_attn.register_forward_hook(gdp, with_kwargs=True)
            layer.self_attn.in_proj_qkv.register_forward_hook(lambda m, a, y: record(m, a, y, key=f"gdp.{i}.projected"))
            layer.self_attn.out_proj.register_forward_pre_hook(lambda m, a: record(m, a, a[0], key=f"gdp.{i}.gated"))

    for name in ("embed_tokens", "hc_head", "norm"):
        stream(getattr(model.model, name), name)
    stream(model.lm_head, "lm_head")
    model.model.norm.register_forward_hook(lambda m, a, y: record(m, a, y, key="normalized"))
    positions = [i for i, symbol in enumerate(pattern) if symbol in "M*"]
    for n, (i, layer) in enumerate(zip(positions, model.model.layers, strict=True)):
        layer_hooks(layer, i)
        stream(layer, f"layers.{n}")


@torch.inference_mode()
def _run(out: Path, start: float, gdp_cache: bool, mqa_cache: bool, ffn_input: bool) -> dict[str, object]:
    source = Path(transformers.__file__).parent
    hf = source / "models/mistral5_nemochonk"
    hashes = {
        "modeling_mistral5_nemochonk.py": "ee3b33a51497bc845bb5fba5db9fdde4ca233dadbf8889c45922fe9036b9a129",
        "convert_mistral5_nemochonk_to_hf.py": "e30e4a799842d66404d57b76a528f709a876e5130231dffe7eb53c0f76b2be52",
    }
    if torch.version.cuda is not None or any(_digest(hf / k) != v for k, v in hashes.items()):
        raise RuntimeError("expected pinned Transformers archive and CPU torch")
    prompt = ROOT / "reference-5a-tokenizer/prompt.json"
    if _digest(prompt) != "d6a2543f44775d72d0db7eba11a6f46f0d1d239ae08a31252c3af9311fca2f67":
        raise ValueError("unexpected prompt")
    ids = torch.tensor([json.loads(prompt.read_text())["input_ids"]])
    pattern = json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    weights = Weights(ROOT)
    # HF's eager implementation indexes an expert at a time; batched_mm expects a resident stack.
    weights.config._experts_implementation = "eager"
    with torch.device("meta"):
        model = Mistral5NemochonkForCausalLM(weights.config).eval()
    tensors = {}
    _capture(model, weights, pattern, tensors, gdp_cache=gdp_cache, mqa_cache=mqa_cache, ffn_input=ffn_input)
    length = 0
    cache = None
    greedy = []
    files = {}
    for step in range(8):
        tensors.clear()
        tensors["input_ids"] = ids
        length += ids.numel()
        output = model(input_ids=ids, use_cache=True, cache=cache)
        cache = output.cache
        if cache is None:
            raise ValueError("missing recurrent cache")
        tensors["logits"] = output.logits.contiguous()
        for i, symbol in enumerate(pattern):
            if tensors[f"residual.{i}"].shape != (1, ids.numel(), 3, 3072):
                raise ValueError(f"bad residual {i}")
            if symbol == "*" and mqa_cache:
                for name in ("key", "value"):
                    kv = tensors[f"mqa.{i}.{name}"]
                    if kv.shape != (1, 1, length, 256) or kv.dtype != torch.bfloat16:
                        raise ValueError(f"bad MQA {name} at {i}")
            if ffn_input and symbol in "-E":
                x = tensors[f"ffn_input.{i}"]
                if x.shape != (1, ids.numel(), 3072) or x.dtype != torch.bfloat16:
                    raise ValueError(f"bad FFN input at {i}")
            if symbol == "E":
                picks = tensors[f"router.{i}.ids"]
                scores = tensors[f"router.{i}.weights"]
                if picks.shape != (ids.numel(), 10) or scores.shape != picks.shape:
                    raise ValueError(f"bad router {i}")
                if picks.min() < 0 or picks.max() >= 512 or (picks.sort().values.diff() == 0).any():
                    raise ValueError(f"bad ids {i}")
                torch.testing.assert_close(scores.sum(-1), torch.full((ids.numel(),), 3.16))
        if output.logits.shape != (1, ids.numel(), 262144):
            raise ValueError("bad logits")
        for k, v in tensors.items():
            if not torch.isfinite(v).all():
                raise ValueError(f"nonfinite {k}")
        ids = output.logits[:, -1].argmax(-1, keepdim=True)
        tensors["next_id"] = ids
        greedy.append(ids.item())
        path = out / f"step-{step}.safetensors"
        save_file(tensors, path)
        files[path.name] = {"sha256": _digest(path), "bytes": path.stat().st_size, "tensors": len(tensors)}
        print(step, greedy[-1], files[path.name], "elapsed_s", time.monotonic() - start, flush=True)
    return dict(
        checkpoint=REV,
        transformers_commit=PIN,
        reference_sources=hashes,
        transformers_version=transformers.__version__,
        torch=torch.__version__,
        safetensors=safetensors.__version__,
        python=sys.version,
        threads=torch.get_num_threads(),
        schedule=pattern,
        prompt=json.loads(prompt.read_text()),
        greedy=greedy,
        files=files,
        sha256={
            str(p.relative_to(ROOT)): _digest(p)
            for p in (prompt, ROOT / "params.json", ROOT / "consolidated.safetensors.index.json", ROOT / "verified.txt")
        },
        harness={p.name: _digest(p) for p in (Path(__file__), Path(__file__).with_name("nemochonk_hf_weights.py"))},
        mode="HF eager CPU BF16 dequantized, BF16 indexer/KV, FP32 head; cached steps 1..7",
        keys="Zero-based schedule. residual.[0..71] = [batch,token,stream,width] after entry; router.E.* at E entry."
        + (
            " gdp.M: normalized input, projected QKV, gated out_proj input, post-step conv and state."
            if gdp_cache
            else ""
        )
        + (
            " mqa.*: normalized input, q_proj query, o_proj input context, post-step single-head key and value."
            if mqa_cache
            else ""
        )
        + (" ffn_input.[-/E]: normalized dense or shared expert input [batch,token,width]." if ffn_input else ""),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mem-floor", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gdp-cache", action="store_true", help="save GDP activations and post-step cache")
    parser.add_argument("--mqa-cache", action="store_true", help="save MQA activations and post-step cache")
    parser.add_argument("--ffn-input", action="store_true", help="save normalized dense and shared expert inputs")
    args = parser.parse_args()
    floor = args.mem_floor << 30
    low = _memory()
    if args.mem_floor < 5 or low < floor + (7 << 30):
        raise RuntimeError("insufficient budget for FP32 head, BF16 source and scratch")
    stop = threading.Event()

    def guard() -> None:
        nonlocal low
        while not stop.wait(0.05):
            low = min(low, _memory())
            if low < floor + (512 << 20):
                print("memory guard", low, _swap(), flush=True)
                os._exit(1)

    before = _swap()
    start = time.monotonic()
    args.output.mkdir()
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        manifest = _run(args.output, start, args.gdp_cache, args.mqa_cache, args.ffn_input)
    finally:
        stop.set()
        watcher.join()
        stats = dict(
            seconds=time.monotonic() - start,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            min_available_B=low,
            pswp_before=before,
            pswp_after=_swap(),
        )
        print(stats)
    path = args.output / "manifest.json"
    path.write_text(json.dumps({**manifest, **stats}, indent=2) + "\n")
    print(path, _digest(path))


if __name__ == "__main__":
    _main()

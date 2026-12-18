"""Record Nano CPU sparse attention and compare original hook bytes across runs."""

import argparse
import hashlib
import inspect
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from contextlib import AbstractContextManager
from pathlib import Path
from unittest.mock import patch

import safetensors
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.mistral5_nemochonk import modeling_mistral5_nemochonk as hf

from tools import nemochonk_reference as ref
from tools.nemochonk_inventory import REV, ROOT


def _tokenize() -> None:
    # inspect.getsource sends this function alone to the tokenizer's separate interpreter.
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from importlib.metadata import version  # noqa: PLC0415

    from mistral_common.protocol.instruct.messages import UserMessage  # noqa: PLC0415
    from mistral_common.protocol.instruct.request import ChatCompletionRequest  # noqa: PLC0415
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # noqa: PLC0415

    tokenizer = MistralTokenizer.from_file(sys.argv[1])
    text = sys.stdin.read()
    lo, hi = 0, len(text)
    while lo <= hi:
        mid = (lo + hi) // 2
        content = "Summarize this document:\n\n" + text[:mid].rsplit("\n", 1)[0]
        result = tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=content)]))
        if 2300 <= len(result.tokens) <= 2400:
            print(
                json.dumps(
                    dict(
                        messages=[dict(role="user", content=content)],
                        input_ids=result.tokens,
                        rendered=result.text,
                        tokenizer=version("mistral-common"),
                        tiktoken=version("tiktoken"),
                    )
                )
            )
            return
        if len(result.tokens) < 2300:
            lo = mid + 1
        else:
            hi = mid - 1
    raise ValueError("no suitable prefix")


def _hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


class _Sink(dict):
    # Only digests survive each original hook, except for the sparse attention dump.
    def __init__(self, positions: list[int], capture: bool) -> None:
        super().__init__()
        self.positions = positions
        self.capture = capture
        self.dump = {}

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        if key in self:
            raise ValueError(key)
        super().__setitem__(key, [str(value.dtype), list(value.shape), _hash(value)])
        if key.startswith("residual.") and int(key.split(".")[1]) in self.positions:
            print(key, time.monotonic(), ref._memory())
        if self.capture and (
            key.startswith(("index.", "mqa."))
            or key in ("input_ids", "next_id", "logits")
            or key in {f"mixer.{i}" for i in self.positions}
        ):
            self.dump[key] = value


def _observe(model: ref.Mistral5NemochonkForCausalLM, pattern: str, sink: _Sink) -> AbstractContextManager:
    original = hf.select_indexer_tokens
    current = None

    def inputs(module: torch.nn.Module, args: tuple) -> None:
        nonlocal current
        current = positions[module]
        sink.dump[f"idx.{current}.q"] = args[0].contiguous()
        sink.dump[f"idx.{current}.k"] = args[1].contiguous()

    def weights(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        sink.dump[f"idx.{current}.weights"] = output.contiguous()

    def select(scores: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        sink.dump[f"idx.{current}.scores"] = scores.clone().contiguous()
        return original(scores, *args, **kwargs)

    positions = {}
    mixers = [i for i, c in enumerate(pattern) if c in "M*"]
    for i, layer in zip(mixers, model.model.layers, strict=True):
        if i in sink.positions:
            selector = layer.self_attn.indexer.selector
            positions[selector] = i
            selector.register_forward_pre_hook(inputs)
            selector.weights_proj.register_forward_hook(weights)
    return patch.object(hf, "select_indexer_tokens", select)


def _verify(dump: dict[str, torch.Tensor], positions: list[int], length: int, old: Path | None) -> None:
    tokens = dump["input_ids"].numel()
    for i in positions:
        scores = dump[f"idx.{i}.scores"]
        if scores.dtype != torch.float32 or scores.shape != (1, tokens, length) or not scores.isfinite().all():
            raise ValueError(f"bad scores {i}")
        for name in ("q", "k", "weights"):
            if dump[f"idx.{i}.{name}"].shape[1] != (length if name == "k" else tokens):
                raise ValueError(f"bad {name} {i}")
    if old:
        with safe_open(old, framework="pt") as source:
            for key, tensor in dump.items():
                if key.startswith("idx."):
                    continue
                expected = source.get_tensor(key)
                if tensor.dtype != expected.dtype or not torch.equal(
                    tensor.view(torch.uint8), expected.view(torch.uint8)
                ):
                    raise ValueError(f"changed {key}")


@torch.inference_mode()
def _run(out: Path, tokenizer: Path | None, start: float) -> dict:
    sources = {
        "modeling_mistral5_nemochonk.py": "ee3b33a51497bc845bb5fba5db9fdde4ca233dadbf8889c45922fe9036b9a129",
        "convert_mistral5_nemochonk_to_hf.py": "e30e4a799842d66404d57b76a528f709a876e5130231dffe7eb53c0f76b2be52",
    }
    if torch.version.cuda is not None or any(
        ref._digest(Path(hf.__file__).with_name(k)) != v for k, v in sources.items()
    ):
        raise RuntimeError("expected pinned Transformers and CPU torch")
    inputs = ["params.json", "verified.txt", "consolidated.safetensors.index.json"]
    archive = [
        Path(__file__),
        Path(ref.__file__),
        Path(__file__).with_name("nemochonk_hf_weights.py"),
        Path(__file__).with_name("nemochonk_inventory.py"),
    ]
    if tokenizer:
        doc = Path("docs/measurements/LEVEL_ZERO.md")
        archive.append(doc)
        inputs.append("tekken.json")
        prompt = json.loads(
            subprocess.check_output(
                [tokenizer, "-c", inspect.getsource(_tokenize) + "\n_tokenize()", ROOT / "tekken.json"],
                input=doc.read_bytes(),
            )
        )
    else:
        old = ROOT / "reference-5d-mqa"
        inputs.append("reference-5d-mqa/manifest.json")
        if ref._digest(old / "manifest.json") != "0bca0d68e1c9ae8b2b5bd6fe5f67a4b7a89b34a1895daed160212e7a5f2d14a0":
            raise ValueError("unexpected short reference")
        previous = json.loads((old / "manifest.json").read_text())
        prompt = previous["prompt"]
    print("prompt tokens", len(prompt["input_ids"]))
    out.mkdir()
    harness = {p.name: ref._digest(shutil.copyfile(p, out / p.name)) for p in archive}
    pattern = json.loads((ROOT / "params.json").read_text())["hybrid_layer_pattern"]
    positions = [i for i, c in enumerate(pattern) if c == "*"]
    reader = ref.Weights(ROOT)
    reader.config._experts_implementation = "eager"
    files, baseline, timings = {}, [], []
    for capture in [False, True] if tokenizer else [True]:
        with torch.device("meta"):
            model = ref.Mistral5NemochonkForCausalLM(reader.config).eval()
        sink = _Sink(positions, capture)
        ref._capture(model, reader, pattern, sink, gdp_cache=False, mqa_cache=True)
        ids = torch.tensor([prompt["input_ids"]])
        cache, length, greedy = None, 0, []
        with _observe(model, pattern, sink) if capture else torch.no_grad():
            for step in range(3 if tokenizer else 8):
                sink.clear()
                sink.dump.clear()
                sink["input_ids"] = ids
                length += ids.numel()
                output = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1 if tokenizer else 0)
                cache = output.cache
                if cache is None:
                    raise ValueError("missing cache")
                sink["logits"] = output.logits.contiguous()
                ids = output.logits[:, -1].argmax(-1, keepdim=True)
                sink["next_id"] = ids
                greedy.append(ids.item())
                if not capture or not tokenizer:
                    baseline.append(dict(sink))
                elif baseline[step] != sink:
                    raise ValueError(
                        [k for k in baseline[step].keys() | sink.keys() if baseline[step].get(k) != sink.get(k)]
                    )
                if capture:
                    path = out / f"step-{step}.safetensors"
                    if not tokenizer and ref._digest(old / path.name) != previous["files"][path.name]["sha256"]:
                        raise ValueError(path.name)
                    _verify(sink.dump, positions, length, None if tokenizer else old / path.name)
                    save_file(sink.dump, path)
                    files[path.name] = dict(sha256=ref._digest(path), bytes=path.stat().st_size, tensors=len(sink.dump))
                timings.append(time.monotonic() - start)
                print(capture, step, greedy[-1], len(sink), timings[-1], ref._swap())
    return dict(
        checkpoint=REV,
        transformers_commit=ref.PIN,
        reference_sources=sources,
        harness=harness,
        torch=torch.__version__,
        transformers_version=transformers.__version__,
        safetensors=safetensors.__version__,
        python=sys.version,
        threads=torch.get_num_threads(),
        prompt=prompt,
        schedule=pattern,
        greedy=greedy,
        files=files,
        sha256={k: ref._digest(ROOT / k) for k in inputs},
        step_elapsed_s=timings,
        original_dtype_shape_sha256=baseline,
        compared="baseline hooks" if tokenizer else "5d sparse tensors and logits",
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mem-floor", type=int, required=True)
    parser.add_argument("--tokenizer-python", type=Path, help="Mistral Python for long prompt; omit for short")
    args = parser.parse_args()
    floor = args.mem_floor << 30
    low = ref._memory()
    if args.mem_floor < 5 or low < floor + (7 << 30):
        raise RuntimeError("insufficient memory")
    stop = threading.Event()

    def guard() -> None:
        nonlocal low
        while not stop.wait(0.05):
            low = min(low, ref._memory())
            if low < floor + (512 << 20):
                print("memory guard", low, ref._swap(), flush=True)
                os._exit(1)

    start, before = time.monotonic(), ref._swap()
    out = ROOT / ("reference-5e-long" if args.tokenizer_python else "reference-5e-short")
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        manifest = _run(out, args.tokenizer_python, start)
    finally:
        stop.set()
        watcher.join()
        stats = dict(
            seconds=time.monotonic() - start,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            min_available_B=low,
            pswp_before=before,
            pswp_after=ref._swap(),
        )
        print(stats)
    path = out / "manifest.json"
    path.write_text(json.dumps({**manifest, **stats}, indent=2) + "\n")
    print(path, ref._digest(path))


if __name__ == "__main__":
    _main()

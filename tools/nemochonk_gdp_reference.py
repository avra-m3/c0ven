"""Capture long GDP tensors while verifying every original long HF hook."""

import argparse
import json
import math
import os
import resource
import threading

import torch

from tools import nemochonk_reference as ref
from tools.check_nemochonk_sparse import _reference
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_sparse_reference import _Sink

_OUT = ROOT / "reference-5j-gdp"


class _GDP(_Sink):
    # Stream tensors at hook time. Retaining all projected rows competes with the expert bank.
    def begin(self, step: int, rows: int, pattern: str, expected: dict) -> None:
        self.clear()
        self.expected = expected
        self.header = {}
        end = 0
        for i, tag in enumerate(pattern):
            if tag != "M":
                continue
            for field, shape in (
                ("input", [1, rows, 3072]),
                ("conv", [1, 16896, 4]),
                ("state", [1, 24, 128, 64]),
                ("projected", [1, rows, 16896]),
                ("gated", [1, rows, 1536]),
                ("mixer", [1, rows, 3072]),
            ):
                name = f"mixer.{i}" if field == "mixer" else f"gdp.{i}.{field}"
                dtype, size = ("F32", 4) if field == "state" else ("BF16", 2)
                start = end
                end += math.prod(shape) * size
                self.header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, end])
        header = json.dumps(self.header).encode()
        header += b" " * (-len(header) % 8)
        self.base = 8 + len(header)
        self.path = _OUT / f"step-{step}.safetensors"
        self.file = self.path.open("xb")
        self.file.write(len(header).to_bytes(8, "little") + header)

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        super().__setitem__(key, value)
        if not key.startswith("gdp.") and self[key] != self.expected[key]:
            raise ValueError(f"hook changed {key}")
        if key in self.header:
            entry = self.header[key]
            dtype = torch.float32 if entry["dtype"] == "F32" else torch.bfloat16
            if list(value.shape) != entry["shape"] or value.dtype != dtype:
                raise ValueError(f"{key}: unexpected shape or precision")
            self.file.seek(self.base + entry["data_offsets"][0])
            self.file.write(memoryview(value.contiguous().view(torch.uint8).numpy()))


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mem-floor", type=int, required=True)
    floor = parser.parse_args().mem_floor << 30
    low = ref._memory()
    if floor < 5 << 30 or low < floor + (11 << 30) or torch.version.cuda is not None:
        raise RuntimeError("need CPU torch and 11 GiB above the floor")

    def guard() -> None:
        nonlocal low
        stop = threading.Event()
        while not stop.wait(0.05):
            low = min(low, ref._memory())
            if low < floor + (1 << 30):
                print("memory guard", low, ref._swap(), flush=True)
                os._exit(2)

    threading.Thread(target=guard, daemon=True).start()
    print("before", low, ref._swap())
    sha, paths, _ = _reference("long")
    manifest = json.loads((paths[0].parent / "manifest.json").read_text())
    pattern = manifest["schedule"]
    _OUT.mkdir()
    reader = ref.Weights(ROOT)
    reader.config._experts_implementation = "eager"
    with torch.device("meta"):
        model = ref.Mistral5NemochonkForCausalLM(reader.config).eval()
    sink = _GDP([i for i, tag in enumerate(pattern) if tag == "*"], False)
    ref._capture(model, reader, pattern, sink, gdp_cache=True, mqa_cache=True)
    ids = torch.tensor([manifest["prompt"]["input_ids"]])
    cache = None
    files = {}
    for step, expected in enumerate(manifest["original_dtype_shape_sha256"]):
        sink.begin(step, ids.numel(), pattern, expected)
        with sink.file:
            sink["input_ids"] = ids
            result = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
            sink["logits"] = result.logits.contiguous()
            ids = result.logits[:, -1].argmax(-1, keepdim=True)
            sink["next_id"] = ids
        if sink.keys() != expected.keys() | sink.header.keys() or not expected.keys() <= sink.keys():
            raise ValueError("incomplete capture")
        files[sink.path.name] = ref._digest(sink.path)
        print(step, "original hashes matched", len(expected), "GDP fields", len(sink.header), ids.item(), low)
    path = _OUT / "manifest.json"
    path.write_text(json.dumps(dict(base=sha, files=files, schedule=pattern), indent=2))
    print("manifest", ref._digest(path), "min_available_B", low, "pswp_after", ref._swap())
    print("rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    _main()

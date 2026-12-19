# /// script
# dependencies = ["numpy==2.5.5", "ml-dtypes==0.7.0"]
# ///
"""Write the native split test's unsplit Nano draft reference from raw safetensors headers."""

import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np


def main() -> None:
    """Read the checkpoint directory and create a new binary file. Fail on unexpected coverage or I/O."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spans = {}
    for shard in args.model.glob("consolidated-*.safetensors"):
        with shard.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            for name, record in json.loads(f.read(size)).items():
                if name.startswith("mtp_"):
                    start, end = record["data_offsets"]
                    spans[name] = shard, 8 + size + start, end - start
    assert len(spans) == 2081
    assert sum(s[2] for s in spans.values()) == 1_878_470_656

    def read(name: str) -> bytes:
        path, start, size = spans.pop(name)
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(size)
        assert len(data) == size
        return data

    with args.output.open("xb") as out:
        names = sorted(n for n in spans if ".experts." not in n and not n.endswith(".qscale_weight"))
        assert len(names) == 25
        for name in names:
            data = read(name)
            scale = name.removesuffix("weight") + "qscale_weight"
            if scale in spans:
                s = np.frombuffer(read(scale), "<f4").reshape(-1, 1)
                if ".indexer." not in name:
                    # Mistral's file-order round trip, independently cast by ml_dtypes.
                    w = np.frombuffer(data, ml_dtypes.bfloat16).astype(np.float32).reshape(-1, 32)
                    q = np.clip(w / s, -448, 448).astype(ml_dtypes.float8_e4m3fn)
                    data = (q.astype(np.float32) * s).astype(ml_dtypes.bfloat16).tobytes()
            out.write(data)
            print(name, len(data))
        for expert in range(512):
            for w in ("w1", "w2"):
                for plane in ("weight", "weight_scale"):
                    out.write(read(f"mtp_layers.0.experts.{expert}.{w}.{plane}"))
        assert not spans
        print("512 packed experts, 2048 planes; reference bytes", out.tell())


if __name__ == "__main__":
    main()

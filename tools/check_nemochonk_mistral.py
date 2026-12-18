r"""Compare Nano w1 with Mistral's vLLM unpacker on CPU, including zero signs.

From the repo root with the Nano snapshot at nemochonk_inventory.ROOT:

    work=$(mktemp -d)
    rev=16916ca8d880553d3fa46e40715654c1b6d2f2c3
    url=https://raw.githubusercontent.com/mistral/Mistral5-NemoChonk-Preview/$rev
    curl -fsSL "$url/vllm/model_executor/layers/quantization/utils/mxfp4_utils.py" -o "$work/mxfp4_utils.py"
    uv --no-config run --no-project --isolated --python 3.12.16 \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --with torch==2.8.0+cpu --with safetensors==0.8.0 --with numpy==2.3.5 \
        python -B tools/check_nemochonk_mistral.py "$work/mxfp4_utils.py"
"""

import argparse
import ast
import json
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np
import safetensors
import torch

from nemochonk_dequant import dequant_mxfp4
from nemochonk_inventory import ROOT


def check_hash(name: str, data: bytes | np.ndarray, expected: str) -> None:
    """Print the SHA-256 of contiguous data and exit on a mismatch with the expected hex digest."""
    digest = sha256(data).hexdigest()
    print(name, digest)
    if digest != expected:
        raise SystemExit(f"{name}: expected SHA-256 {expected}")


def read_w1() -> tuple[np.ndarray, np.ndarray]:
    """Return Nano's packed w1 and scales as CPU uint8 arrays; reject unexpected shapes or hashes."""
    print(platform.python_version(), torch.__version__, np.__version__, safetensors.__version__)
    mapping = json.loads((ROOT / "consolidated.safetensors.index.json").read_text())["weight_map"]

    def read(suffix: str, width: int, digest: str) -> np.ndarray:
        key = "layers.5.experts.0.w1." + suffix
        with safetensors.safe_open(ROOT / mapping[key], framework="numpy") as shard:
            data = shard.get_tensor(key)
        check_hash(f"{mapping[key]} {key} {data.shape} {data.dtype}", data, digest)
        if data.dtype != np.uint8 or data.shape != (4096, width):
            raise SystemExit(f"Unexpected layout for {key}")
        return data

    weight = read("weight", 384, "e072c1a83752ddf5b2036b48db8cc4ad10e489de0c49ab15f8eb26e9cc7d19bd")
    scale = read("weight_scale", 24, "fddce6dbc71029b5c06ce67c6a72bc7dc8a2afac8b474b2469f4522e4ed5fd35")
    print("scale range", scale.min(), scale.max())
    return weight, scale


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Mistral mxfp4_utils.py")
    source = parser.parse_args().source
    data = source.read_bytes()
    check_hash(str(source), data, "a50903e5fedca123f2f7b34740b626162d7b8cae709208743888270b7e687098")
    # Only the torch import, two constants and unpacker are needed. Avoid importing vLLM's GPU stack.
    tree = ast.parse(data)
    tree.body = [node for node in tree.body if node.lineno in (6, 247, 251, 256)]
    namespace = {}
    exec(compile(tree, str(source), "exec"), namespace)

    weight, scale = read_w1()
    codes = torch.arange(255, dtype=torch.uint8)
    errors = torch.count_nonzero(codes.view(torch.float8_e8m0fnu).float() != torch.exp2(codes.float() - 127))
    print("scale bias check 0..254 mismatches", errors.item())
    if errors.item():
        raise SystemExit("Unexpected E8M0 decoding")

    unpack = namespace["dequantize_mxfp4_e8m0"]
    ref = unpack(torch.from_numpy(weight), torch.from_numpy(scale), torch.float32).numpy()
    local = dequant_mxfp4(weight, scale)
    if ref.shape != local.shape or ref.dtype != local.dtype:
        raise SystemExit("Output shape or dtype mismatch")
    print("first bytes", weight[0, :4], "first scale", scale[0, 0], "decoded", ref[0, :8])
    print("vllm", ref.shape, ref.dtype, sha256(ref).hexdigest(), "local", sha256(local).hexdigest())
    bits = np.count_nonzero(ref.view("u4") != local.view("u4"))
    print("elements", ref.size, "bit mismatches", bits, "max abs", np.abs(ref - local).max())
    if bits:
        raise SystemExit("Mistral and local float32 bits differ")


if __name__ == "__main__":
    _main()

# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.3.5", "safetensors==0.8.0", "torch==2.8.0+cpu", "transformers==4.57.3"]
# [tool.uv.sources]
# torch = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare whole NemoChonk expert matrices with Transformers on CPU."""

import inspect
import json
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np
import safetensors
import torch
import transformers
from nemochonk_dequant import dequant_mxfp4
from nemochonk_inventory import ROOT
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

EXPERTS = (
    "layers.5.experts.0.w1",
    "layers.30.experts.257.w2",
    "layers.66.experts.511.w1",
    "mtp_layers.0.experts.42.w2",
)


def _read(mapping: dict[str, str], name: str) -> np.ndarray:
    with safetensors.safe_open(ROOT / mapping[name], framework="np") as shard:
        data = shard.get_tensor(name)
    print(f"{name} {data.dtype} {data.shape} sha256={sha256(data).hexdigest()}")
    return data


def _check(mapping: dict[str, str], base: str) -> None:
    weight = _read(mapping, base + ".weight")
    scale = _read(mapping, base + ".weight_scale")
    # Transformers takes [experts, rows, blocks, bytes] and returns
    # [experts, cols, rows]. Restore checkpoint axes for the byte comparison.
    blocks = torch.from_numpy(weight).reshape(1, *scale.shape, 16)
    result = convert_moe_packed_tensors(blocks, torch.from_numpy(scale)[None], dtype=torch.float32)
    reference = result[0].T.contiguous().numpy()
    decoded = dequant_mxfp4(weight, scale)
    for label, matrix in (("numpy", decoded), ("transformers", reference)):
        finite = np.isfinite(matrix).all()
        print(f"  {label} {matrix.dtype} {matrix.shape} finite={finite} sha256={sha256(matrix).hexdigest()}")
        if not finite:
            raise ValueError(f"{base}: nonfinite {label} output")
    if decoded.shape != reference.shape or decoded.dtype != reference.dtype:
        raise ValueError(f"{base}: output shape or dtype mismatch")
    diff = np.abs(decoded - reference).max()
    exact = np.array_equal(decoded.view(np.uint32), reference.view(np.uint32))
    print(f"  max_abs_diff={diff} bitwise_equal={exact}")
    if not exact or diff != 0:
        raise ValueError(f"{base}: unequal output")


def _main() -> None:
    if transformers.__version__ != "4.57.3" or torch.__version__ != "2.8.0+cpu":
        raise RuntimeError("run with the pinned uv script dependencies")
    print(ROOT)
    print(
        f"python={platform.python_version()} numpy={np.__version__} "
        f"safetensors={safetensors.__version__} torch={torch.__version__} "
        f"transformers={transformers.__version__}"
    )
    source = Path(inspect.getfile(convert_moe_packed_tensors))
    print(f"{source} sha256={sha256(source.read_bytes()).hexdigest()}")
    print(inspect.getsource(convert_moe_packed_tensors))
    mapping = json.loads((ROOT / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    for base in EXPERTS:
        _check(mapping, base)


if __name__ == "__main__":
    _main()

# /// script
# dependencies = ["numpy==2.5.5", "ml-dtypes==0.7.0"]
# ///
"""Compare Nano's MXFP8 and unchanged BF16 query weights on the CPU.

Mistral divides BF16 weights by the block scale before rounding to E4M3FN
at load. The scaled product restores the scale. The BF16 path ignores it.

https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py#L133-L181
https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/model_executor/layers/quantization/utils/mxfp8_utils.py#L340-L353
https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/conversion/nemochonk.py#L99-L120
"""

import json
import struct

import ml_dtypes
import numpy as np
from nemochonk_inventory import REV, ROOT

PREFIX = "layers.5.attention.wq."


def _read(mapping: dict[str, str], leaf: str, dtype: str, shape: tuple[int, int]) -> np.ndarray:
    name = PREFIX + leaf
    with (ROOT / mapping[name]).open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        entry = json.loads(f.read(size))[name]
        lo, hi = entry["data_offsets"]
        fmt = {"BF16": "<u2", "F32": "<f4"}[dtype]
        if (
            entry["dtype"] != dtype
            or tuple(entry["shape"]) != shape
            or hi - lo != np.prod(shape) * np.dtype(fmt).itemsize
        ):
            raise ValueError(f"unexpected header: {name}: {entry}")
        f.seek(8 + size + lo)
        return np.fromfile(f, fmt, count=int(np.prod(shape))).reshape(shape)


def _probe() -> None:
    mapping = json.loads((ROOT / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    bits = _read(mapping, "weight", "BF16", (4096, 3072))
    w = (bits.astype(np.uint32) << 16).view(np.float32)
    s = _read(mapping, "qscale_weight", "F32", (4096, 96))
    mantissa, exponent = np.frexp(s)
    biased = exponent + 126
    if not np.all((mantissa == 0.5) & (biased >= 1) & (biased <= 254)):
        raise ValueError("expected normal positive power-of-two scales")
    if not np.isfinite(w).all():
        raise ValueError("nonfinite BF16 weight")

    x = w.reshape(*s.shape, 32) / s[..., None]
    clipped = np.count_nonzero(np.abs(x) > 448)
    np.clip(x, -448, 448, out=x)
    # E4M3FN has three fraction bits. Subnormals share the 2^-9 step.
    step = np.ldexp(np.float32(1), np.maximum(np.frexp(x)[1] - 4, -9))
    q = np.rint(x / step) * step
    e8m0 = biased.astype(np.uint8)
    decoded = (q * np.exp2(e8m0.astype(np.float32) - 127)[..., None]).reshape(w.shape)
    if np.any(decoded.view(np.uint32) & 0xFFFF):
        raise ValueError("decoded values require BF16 rounding")

    original = bits.view(ml_dtypes.bfloat16).astype(np.float32)
    scales = s.repeat(32, axis=1)
    reference = np.clip(original / scales, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    restored = reference.astype(np.float32) * scales
    np.testing.assert_array_equal(restored.view(np.uint32), decoded.view(np.uint32))
    print(f"ml_dtypes={ml_dtypes.__version__} bitwise match {restored.size}")
    print(REV, PREFIX + "weight", w.shape, w.size)
    codes, counts = np.unique(e8m0, return_counts=True)
    print("qscale_weight", s.shape, s.size, "E8M0 counts", dict(zip(codes.tolist(), counts.tolist(), strict=True)))
    for label, a in (("BF16", w), ("F32 scale", s), ("E4M3FN", q), ("decoded", decoded)):
        print(f"{label}: min={a.min():.9g} max={a.max():.9g} mean={a.mean(dtype=np.float64):.9g}")
    delta = decoded - w
    print(
        f"clipped={clipped} changed={np.count_nonzero(delta)} "
        f"max_abs_error={np.abs(delta).max():.9g} rmse={np.sqrt(np.mean(delta**2, dtype=np.float64)):.9g}"
    )
    i, j = np.unravel_index(np.abs(delta).argmax(), w.shape)
    print(
        f"[{i},{j}] BF16={w[i, j]:.9g} scale={s[i, j // 32]:.9g} "
        f"E4M3FN={q[i, j // 32, j % 32]:.9g} decoded={decoded[i, j]:.9g}"
    )


if __name__ == "__main__":
    _probe()

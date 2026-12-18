"""Independent FP32 checks of the grouped B60 expert products."""

from pathlib import Path

import numpy as np
import numpy.typing as npt

from tools.nemochonk_dequant import dequant_mxfp4
from tools.nemochonk_readback import checkpoint_reader


def _routes(tokens: int, gpu: int, host: int) -> npt.NDArray[np.uint32]:
    rng = np.random.default_rng(342 + tokens)
    if tokens == 512:
        # Include a hot expert to exercise a full tile and a second, partial tile.
        return np.stack([np.r_[0, rng.choice(511, 9, replace=False) + 1] if i < 73
                         else rng.choice(512, 10, replace=False) for i in range(tokens)]).astype("<u4")
    # Eight disjoint working sets exceed L2. Each token in a group shares the ten experts.
    if min(gpu, host, 512 - gpu - host) < 2:
        raise ValueError("need two experts per tier")
    first = [0, 1, gpu, gpu + 1, gpu + host, gpu + host + 1]
    ids = np.r_[first, rng.choice(np.setdiff1d(np.arange(512), first), 74, replace=False)]
    return np.repeat(ids.reshape(8, 1, 10), tokens, axis=1).reshape(-1, 10).astype("<u4")


def _inputs(tokens: int, w: int, routes: npt.NDArray[np.uint32]) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(34200 + 2 * tokens + w)
    if w == 1:
        x = rng.standard_normal((len(routes), 768), dtype=np.float32)
        x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True))
        return np.repeat(x, 10, axis=0)
    x = rng.standard_normal((routes.size, 4096), dtype=np.float32)
    np.maximum(x, 0, out=x)
    return np.square(x)


_WIDTHS = (1, 2, 3, 4, 512)


def prepare(output: Path, gpu: int, host: int) -> None:
    """Write routes and FP16 and pre-quantization FP32 inputs. Raise on insufficient tier sizes or I/O errors."""
    for tokens in _WIDTHS:
        routes = _routes(tokens, gpu, host)
        routes.tofile(output / f"{tokens}.routes")
        for w in (1, 2):
            x = _inputs(tokens, w, routes)
            if tokens == 512:
                x = x[routes.ravel().argsort(kind="stable")]
            else:
                x.tofile(output / f"{tokens}.w{w}.f32")
            x.astype("<f2").tofile(output / f"{tokens}.w{w}.x")


def _unpack(path: Path, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    rows, k = x.shape
    raw = np.fromfile(path, np.int8).reshape(rows, k + k // 8)
    scales = raw[:, k:].view("<f4")
    blocks = x.reshape(rows, -1, 32)
    np.testing.assert_allclose(scales, np.max(np.abs(blocks), axis=2) / 127, rtol=2e-7, atol=0)
    restored = raw[:, :k].astype(np.float32).reshape(blocks.shape) * scales[:, :, None]
    if not np.all(np.abs(restored - blocks) <= scales[:, :, None] * 0.5001):
        raise ValueError(f"{path}: quantization error beyond half a step")
    return restored.reshape(x.shape)


def verify_products(model: Path, output: Path, layer: int, gpu: int, host: int) -> None:
    """Compare every output in output with the original model layer, using the planned GPU and host counts.

    Raise on missing tiers, invalid products or I/O errors. Each expert must pass both error bounds.
    """
    read = checkpoint_reader(model)
    for tokens in _WIDTHS:
        routes = _routes(tokens, gpu, host)
        ids = routes.ravel()
        for w, n in ((1, 4096), (2, 768)):
            x = _inputs(tokens, w, routes)
            stem = f"{tokens}.w{w}"
            y = np.fromfile(output / f"{stem}.y", "<f4").reshape(ids.size, n)
            a8 = None
            if tokens == 512:
                y = y[ids.argsort(kind="stable").argsort()]
            else:
                qa = _unpack(output / f"{stem}.a8", x)
                ay = np.fromfile(output / f"{stem}.a8.y", "<f4").reshape(y.shape)
                if not np.isfinite(ay).all():
                    raise ValueError(f"nonfinite A8 result: {stem}")
                a8 = qa, ay
            a8_max = np.zeros(3)
            if not np.isfinite(y).all():
                raise ValueError(f"nonfinite GPU result: tokens={tokens} w{w}")
            worst = np.zeros((3, 2))
            counts = [0, 0, 0]
            for expert in np.unique(ids):
                tier = 0 if expert < gpu else 1 if expert < gpu + host else 2
                counts[tier] += 1
                prefix = f"layers.{layer}.experts.{expert}.w{w}"
                weight = dequant_mxfp4(read(prefix + ".weight"), read(prefix + ".weight_scale"))
                rows = ids == expert
                ref = x[rows] @ weight.T
                err = (y[rows] - ref).astype(np.float64)
                rms = np.sqrt(np.mean(np.square(ref, dtype=np.float64)))
                if not np.isfinite(rms) or rms <= 0:
                    raise ValueError(f"invalid reference: {prefix}")
                rel = np.sqrt(np.mean(err * err)) / rms
                peak = np.max(np.abs(err)) / rms
                if rel > 0.001 or peak > 0.005:
                    raise ValueError(f"{prefix} tokens={tokens} rel_L2={rel} peak/RMS={peak}")
                worst[tier] = np.maximum(worst[tier], [rel, peak])
                if a8 is not None:
                    quantized, result = a8
                    diff = (result[rows] - ref).astype(np.float64)
                    l2 = np.sqrt(np.mean(diff * diff)) / rms
                    maximum = np.max(np.abs(diff)) / rms
                    # Isolate arithmetic from activation rounding using the device's actual A8 bytes.
                    expected = quantized[rows].astype(np.float64) @ weight.astype(np.float64).T
                    ratio = np.max(np.abs(result[rows] - expected)) / np.max(np.abs(expected))
                    if not (l2 <= 0.02 and maximum <= 0.12 and ratio <= 1e-5):
                        raise ValueError(
                            f"{prefix} tokens={tokens} A8 rel_L2={l2} peak/RMS={maximum} arithmetic={ratio}"
                        )
                    a8_max = np.maximum(a8_max, [l2, maximum, ratio])
            if min(counts) < 2:
                raise ValueError("missing tier coverage")
            print(f"FP32 tokens={tokens} w{w} values={y.size} gpu/host/disk={counts} "
                  f"worst_rel_L2={worst[:, 0].max():.7g} worst_peak/RMS={worst[:, 1].max():.7g}")
            if a8 is not None:
                print(f"A8 tokens={tokens} w{w} values={y.size} gpu/host/disk={counts} "
                      f"worst_rel_L2={a8_max[0]:.7g} worst_peak/RMS={a8_max[1]:.7g} arithmetic={a8_max[2]:.7g}")

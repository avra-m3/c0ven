"""Decode NemoChonk routed expert weights on the CPU."""

import numpy as np

_MAGNITUDES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
_E2M1 = np.concatenate((_MAGNITUDES, -_MAGNITUDES))


def dequant_mxfp4(weight: np.ndarray, weight_scale: np.ndarray) -> np.ndarray:
    """Return a new float32 [rows, cols] matrix in checkpoint order.

    Both inputs are read-only here: uint8 weight [rows, cols/2], low nibble
    first, and uint8 E8M0 weight_scale [rows, cols/32]. Raise ValueError
    for wrong types or dimensions, incomplete blocks or reserved scale 255.
    """
    if weight.dtype != np.uint8 or weight_scale.dtype != np.uint8:
        raise ValueError("MXFP4 weights and scales must be uint8")
    if weight_scale.ndim != 2:
        raise ValueError("expected a matrix of scales")
    rows, blocks = weight_scale.shape
    if weight.shape != (rows, 16 * blocks):
        raise ValueError("expected 16 packed bytes per scale in each row")
    if np.any(weight_scale == 255):
        raise ValueError("reserved E8M0 scale")

    out = np.empty((rows, blocks * 32), dtype=np.float32)
    out[:, 0::2] = _E2M1[weight & 15]
    out[:, 1::2] = _E2M1[weight >> 4]
    groups = out.reshape(rows, blocks, 32)
    np.ldexp(groups, weight_scale.astype(np.int16)[:, :, None] - 127, out=groups)
    return out

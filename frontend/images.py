"""Decode request images and place their merged patches in the prompt (docs/spec/MODEL_VISION.md).
The front end sends channel-first RGB bytes. The encoder applies the model's normalization.
"""

from __future__ import annotations

import base64
import binascii
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

import protocol

PATCH = protocol.IMAGE_LAYOUT.side
FACTOR = protocol.IMAGE_LAYOUT.factor
"""The patch size times the merge size: an image's sides are multiples of it."""
MIN_PIXELS = 65_536
"""`preprocessor_config.json`'s `shortest_edge`, which is a pixel count."""
MAX_SOURCE_PIXELS = 64 * 2**20
"""The largest image decoded, before resizing: a guard against decompression bombs."""
IMAGE_PAD = "<|image_pad|>"


class ImageError(ValueError):
    """The client's image is unreadable or not allowed."""


@dataclass(frozen=True, slots=True)
class PromptImage:
    """An image, or a video's frame pair, of the prompt: its tokens start at `first`; `pixels` holds grid_h x grid_w
    patches of `frames` x the model's bytes per patch. Each token covers a square of `merge` patches per side."""

    first: int
    grid_h: int
    grid_w: int
    pixels: bytes = field(repr=False)
    frames: int = 1
    merge: int = 2

    @property
    def tokens(self) -> int:
        return (self.grid_h // self.merge) * (self.grid_w // self.merge)


def decode_data_url(url: str, media: str, article: str, plural: str) -> bytes:
    """The bytes of a `data:<media>/...;base64,` URL. Other URLs are refused: this engine does not fetch."""
    if not url.startswith("data:"):
        raise ImageError(f"only data: URLs are read; this engine does not fetch {plural}")
    head, sep, data = url.partition(",")
    if not sep or not head.endswith(";base64") or not head[5:].startswith(f"{media}/"):
        raise ImageError(f"{article} {media} URL must be data:{media}/<type>;base64,<data>")
    return from_base64(data)


def from_data_url(url: str) -> bytes:
    """The bytes of a `data:image/...;base64,` URL. Other URLs are refused: fetching is not on (ADR-0031, item 7)."""
    return decode_data_url(url, "image", "an", "images")


def from_base64(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except binascii.Error, ValueError:
        raise ImageError("the image's base64 does not decode") from None


def smart_resize(
    height: int, width: int, max_pixels: int, min_pixels: int = MIN_PIXELS, factor: int = FACTOR
) -> tuple[int, int]:
    """The processor's size rule (spec/MODEL_VISION.md, section 2.1), with `factor` pixels per merged side."""
    if max(height, width) / min(height, width) > 200:
        raise ImageError(f"an image's sides may differ at most 200 times, not {height} x {width}")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def patches(rgb: np.ndarray, side: int = PATCH, merge: int = 2) -> bytes:
    """An H x W x 3 uint8 image as row-major merge windows of row-major patches, each channel, row, column.
    Both sizes must be multiples of `merge * side` pixels."""
    height, width, _ = rgb.shape
    gh, gw = height // side, width // side
    blocks = rgb.reshape(gh // merge, merge, side, gw // merge, merge, side, 3)  # R, dr, y, C, dc, x, channel
    return np.ascontiguousarray(blocks.transpose(0, 3, 1, 4, 6, 2, 5)).tobytes()


def _row_grid(height: int, width: int, max_tokens: int) -> tuple[int, int]:
    ratio = max(1, height / 1540, width / 1540)
    h = math.ceil(max(1, round(height / ratio)) / 28)
    w = math.ceil(max(1, round(width / ratio)) / 28)
    if h * w > max_tokens:
        scale = math.sqrt(max_tokens / (h * w))
        h = max(1, int(h * scale))
        w = max(1, int(w * scale))
        h, w = min(h, max_tokens), min(w, max_tokens)
    return h * 28, w * 28


def _area(rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    """Average pixel coverage before rounding to the wire's byte precision."""

    def axis(src: np.ndarray, size: int) -> np.ndarray:
        old, width, channels = map(int, src.shape)
        if old == size:
            return src
        # A dense projection would need old * size weights, even for a one-pixel panorama.
        # Each output covers only a short run. Batch those runs without copying the whole image.
        taps = min(old, -(-old // size) + int(old % size != 0))
        batch = max(1, (4 << 20) // (taps * (width * channels * src.itemsize + 32)))
        dst = np.empty((size, width, channels), dtype=np.float32)
        offsets = np.arange(taps, dtype=np.int64)
        for start in range(0, size, batch):
            stop = min(size, start + batch)
            # Edges in units of 1/size source pixels. Each output interval has length old.
            left = np.arange(start, stop, dtype=np.int64)[:, None] * old
            indices = left // size + offsets
            overlap = np.minimum(left + old, (indices + 1) * size) - np.maximum(left, indices * size)
            weights = np.maximum(overlap, 0).astype(np.float32) / old
            np.minimum(indices, old - 1, out=indices)  # zero-weight padding at the far edge
            np.einsum("ij,ijwc->iwc", weights, src[indices], out=dst[start:stop])
        return dst

    # Shrink the longer side first to bound the intermediate even for narrow panoramas.
    if rgb.shape[1] > rgb.shape[0]:
        rgb = axis(rgb.swapaxes(0, 1), w).swapaxes(0, 1)
        rgb = axis(rgb, h)
    else:
        rgb = axis(rgb, h)
        rgb = axis(rgb.swapaxes(0, 1), w).swapaxes(0, 1)
    return np.rint(rgb).astype(np.uint8)


def prepare(
    raw: bytes, max_tokens: int, layout: protocol.ImageLayout = protocol.IMAGE_LAYOUT
) -> tuple[int, int, bytes]:
    """Decode `raw` with the model's layout. Return grid dimensions in patches and RGB bytes for at most
    `max_tokens` projected rows. Raise ImageError for invalid data or a nonpositive limit."""
    if max_tokens <= 0:
        raise ImageError("this engine reads no images")
    try:
        with PILImage.open(io.BytesIO(raw)) as im:
            if im.width * im.height > MAX_SOURCE_PIXELS:
                raise ImageError(f"an image of {im.width} x {im.height} pixels is too large to read")
            if layout.row_ends and im.mode != "RGB":
                rgba = im.convert("RGBA")
                rgb = PILImage.new("RGB", im.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError, PILImage.DecompressionBombError) as exc:
        raise ImageError(f"the image does not decode: {exc}") from None
    if layout.row_ends:
        h, w = _row_grid(rgb.height, rgb.width, max_tokens)
        data = np.asarray(rgb, dtype=np.uint8)
        if (rgb.height, rgb.width) != (h, w):
            data = _area(data, h, w)
        return h // layout.side, w // layout.side, patches(data, layout.side)
    factor = layout.factor
    h, w = smart_resize(rgb.height, rgb.width, max_tokens * factor**2, factor=factor)
    # The minimum can push a small limit over: the longer side gives way.
    while (h // factor) * (w // factor) > max_tokens:
        if h >= w:
            h -= factor
        else:
            w -= factor
    if (rgb.height, rgb.width) != (h, w):
        rgb = rgb.resize((w, h), PILImage.Resampling.BICUBIC)
    data = patches(np.asarray(rgb, dtype=np.uint8), layout.side, layout.merge)
    return h // layout.side, w // layout.side, data


def expand(
    ids: Sequence[int],
    pad_id: int,
    images: Sequence[tuple[int, int, bytes]],
    video_pad_id: int = -1,
    pairs: Sequence[tuple[int, int, bytes]] = (),
    *,
    row_ends: tuple[int, int] | None = None,
    merge: int = 2,
) -> tuple[list[int], list[PromptImage]]:
    """The prompt with each image's one pad token repeated once per token of the image, and each frame pair's one
    video pad likewise, and where each starts, in prompt order. `row_ends` adds a separator token after each row
    of `merge` by `merge` windows and an end token after the last. Raise ImageError for missing or extra places."""
    pads = [i for i, t in enumerate(ids) if t == pad_id]
    if len(pads) != len(images):
        raise ImageError(f"the rendered prompt has {len(pads)} image places for {len(images)} images")
    vpads = [i for i, t in enumerate(ids) if t == video_pad_id] if pairs else []
    if len(vpads) != len(pairs):
        raise ImageError(f"the rendered prompt has {len(vpads)} places for {len(pairs)} frame pairs")
    places = sorted(
        [(at, pad_id, 1, im) for at, im in zip(pads, images, strict=True)]
        + [(at, video_pad_id, 2, p) for at, p in zip(vpads, pairs, strict=True)]
    )
    out: list[int] = []
    placed: list[PromptImage] = []
    start = 0
    for at, pad, frames, (gh, gw, pixels) in places:
        out.extend(ids[start:at])
        im = PromptImage(len(out), gh, gw, pixels, frames, merge)
        if row_ends is None:
            out.extend([pad] * im.tokens)
        else:
            for row in range(gh // merge):
                out.extend([pad] * (gw // merge))
                out.append(row_ends[1] if row + 1 == gh // merge else row_ends[0])
        placed.append(im)
        start = at + 1
    out.extend(ids[start:])
    return out, placed

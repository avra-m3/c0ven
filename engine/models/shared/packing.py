"""Bounded-memory packing of indexed safetensors into a model's native weight layout."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gguf
import numpy as np

from engine.gguf_files import shard_identity
from engine.safetensors import Index, Tensor

type Array = np.ndarray[Any, Any]
type Fields = Mapping[str, int | float | str | list[int] | list[float] | list[str]]
Kind = gguf.GGMLQuantizationType
log = logging.getLogger("engine.load")


@dataclass(frozen=True, slots=True)
class Weight:
    """One packed tensor: native name, row-major shape, storage type and repeatable source of packed byte chunks."""

    name: str
    shape: tuple[int, ...]
    kind: Kind
    chunks: Callable[[], Iterable[Array]]

    @property
    def nbytes(self) -> int:
        """Bytes excluding padding. Raise ValueError for an incomplete quantization block."""
        block, size = gguf.GGML_QUANT_SIZES[self.kind]
        if not self.shape or min(self.shape) < 1 or self.shape[-1] % block:
            raise ValueError(f"{self.name}: invalid {self.kind.name} shape {self.shape}")
        return math.prod(self.shape) // block * size


def mapped(index: Index, tensor: Tensor) -> Array:
    """Map one checked tensor read-only in file order. BF16 returns raw uint16 words. I/O errors propagate."""
    dtype = {"BF16": "<u2", "I64": "<i8", "F32": "<f4", "U8": "u1"}[tensor.dtype]
    return np.memmap(index.shard_paths[tensor.shard], dtype=dtype, mode="r", offset=tensor.offset, shape=tensor.shape)


def bf16_chunks(words: Array, kind: Kind, *, add_one: bool = False, decay: bool = False) -> Iterator[Array]:
    """Encode BF16 words in row order. Apply a zero-centred gain or -exp to F32 outputs when selected.
    Raise ValueError for a format other than BF16, F32 or Q8_0, a transform on non-F32 output
    or values outside the quantizer's range."""
    if (add_one or decay) and kind != Kind.F32:
        raise ValueError("add_one and decay require F32 output")
    # A split expert view can be strided. Bound copies before flattening it.
    step = max(1, (1 << 21) // math.prod(words.shape[1:]))
    for start in range(0, len(words), step):
        chunk = np.ascontiguousarray(words[start : start + step])
        if kind == Kind.BF16:
            yield chunk
            continue
        values = np.left_shift(chunk.astype("<u4"), 16).view("<f4")
        if kind == Kind.F32:
            if add_one:
                values += 1
            if decay:
                values = -np.exp(values)
            yield values
        elif kind == Kind.Q8_0:
            if not np.isfinite(values).all() or np.abs(values).max() > 65504 * 127:
                raise ValueError("values outside Q8_0 range")
            # gguf groups by row. A whole chunk as one row keeps it in vectorized blocks.
            yield gguf.quantize(values.reshape(1, -1), kind)
        else:
            raise ValueError(f"unsupported conversion to {kind.name}")


def write_gguf(path: Path, architecture: str, fields: Fields, weights: tuple[Weight, ...]) -> None:
    """Write a single GGUF using explicit shapes and bounded chunks. Raise ValueError on a byte count mismatch.
    The caller owns the destination, including any partial file after an I/O error."""
    writer = gguf.GGUFWriter(path, architecture)
    for key, value in fields.items():
        if isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif value and isinstance(value[0], int):
            writer.add_key_value(key, value, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT64)
        else:
            writer.add_array(key, value)
    for w in weights:
        writer.add_tensor_info(w.name, w.shape, np.dtype("uint16"), w.nbytes, raw_dtype=w.kind)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        assert writer.fout is not None
        out = writer.fout[0]
        writer.write_padding(out, out.tell())
        for w in weights:
            start = out.tell()
            for chunk in w.chunks():
                chunk.tofile(out)
            if out.tell() - start != w.nbytes:
                raise ValueError(f"{w.name}: wrong packed length")
            writer.write_padding(out, w.nbytes)
    finally:
        writer.close()


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cached_files(
    sources: tuple[Path, ...],
    layout: str,
    size: int,
    build: Callable[[Path], None],
    *,
    identity: str | None = None,
) -> Path:
    """Build one immutable directory under ENGINE_CACHE_DIR for source identities and a versioned layout.
    When given, `identity` is the shard identity at planning time. Refuse changed sources even on a cache hit.
    Require at least `size` free bytes on a miss. `build` writes and closes files directly inside the given directory.
    Raise OSError or ValueError without publishing partial files."""
    cache = os.environ.get("ENGINE_CACHE_DIR")
    if not cache:
        raise ValueError("set ENGINE_CACHE_DIR to a writable drive for packed model files")
    stamp = shard_identity(sources)
    if identity is not None and stamp != identity:
        raise ValueError("source files changed since planning; plan again before packing")
    key = hashlib.sha256(f"{layout}\n{stamp}".encode()).hexdigest()
    root = Path(cache) / "packed"
    root.mkdir(parents=True, exist_ok=True)
    target = root / key
    if target.is_dir():
        return target
    with (root / f"{key}.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            return target
        # The key lock excludes live builders of this layout, including ones using the same shards via symlinks.
        prefix = f"{key}.tmp-"
        for orphan in root.glob(prefix + "*"):
            shutil.rmtree(orphan)
        if shutil.disk_usage(root).free < size:
            raise ValueError(f"{root}: need at least {size} free bytes to pack {layout}")
        log.info("packing %s (%d payload bytes) into %s", layout, size, target)
        with tempfile.TemporaryDirectory(dir=root, prefix=prefix) as directory:
            tmp = Path(directory)
            build(tmp)
            for path in tmp.iterdir():
                _sync(path)
            _sync(tmp)
            if shard_identity(sources) != stamp:
                raise ValueError("source files changed while packing")
            tmp.rename(target)
            _sync(root)
    return target

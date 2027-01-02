"""Read indexed safetensors checkpoints without reading tensor data."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

_WIDTH = {"U8": 1, "BF16": 2, "F32": 4, "I64": 8}
_INDEXES = {
    "consolidated.safetensors.index.json": "params.json",
    "model.safetensors.index.json": "config.json",
}


def is_safetensors(model: Path) -> bool:
    """Whether to interpret model as a checkpoint directory, index or shard. Does not validate its contents."""
    return model.is_dir() or model.name.endswith((".safetensors", ".safetensors.index.json"))


def index_path(model: Path) -> Path:
    """Find the index for a directory, index or shard. Raise ValueError for ambiguous or unknown layouts."""
    root = model if model.is_dir() else model.parent
    if model != root and model.name in _INDEXES:
        return model
    indexes = [root / name for name in _INDEXES if (root / name).is_file()]
    if len(indexes) != 1:
        raise ValueError(f"{model}: expected one supported safetensors index")
    return indexes[0]


def checkpoint_files(model: Path) -> tuple[Path, ...]:
    """Ordered shards followed by the index and parameters for a directory, index or shard.
    Raise ValueError for an invalid index or shard name, OSError on index I/O failure."""
    shards = read_index(model).shard_paths
    path = index_path(model)
    return (*shards, path, path.with_name(_INDEXES[path.name]))


@dataclass(frozen=True, slots=True)
class Tensor:
    """Header name, dtype and shape in file order, zero-based shard, absolute byte offset and stored byte count."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    shard: int
    offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class Index:
    """Sorted shard paths, tensor name to shard filename, and expected total payload bytes."""

    shard_paths: tuple[Path, ...]
    weight_map: dict[str, str]
    total_size: int


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object from name/value pairs. Raise ValueError on duplicate names at any nesting level."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a JSON object")
    return cast(dict[str, Any], value)


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number: {value}")


def _parse(data: bytes, path: Path) -> dict[str, Any]:
    return _object(
        json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=_invalid_constant), str(path)
    )


def read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 object at path; raise ValueError for invalid JSON or duplicate keys, OSError on I/O failure."""
    if path.stat().st_size > 100_000_000:
        raise ValueError(f"{path}: oversized metadata")
    return _parse(path.read_bytes(), path)


def read_index(model: Path) -> Index:
    """Accept a directory, index or indexed shard. Raise ValueError on ambiguous or invalid input, OSError on I/O."""
    path = index_path(model)
    root = path.parent
    index = read_json(path)
    mapping = _object(index.get("weight_map"), "weight_map")
    total = _object(index.get("metadata"), "metadata").get("total_size")
    if path.name == "model.safetensors.index.json" and type(total) is float and total.is_integer() and total < 2**53:
        total = int(total)
    if type(total) is not int or total < 0 or not mapping:
        raise ValueError(f"{path}: invalid total_size or empty weight_map")
    names: set[str] = set()
    for name, file in mapping.items():
        if not name or not isinstance(file, str) or not file.endswith(".safetensors") or Path(file).name != file:
            raise ValueError(f"{path}: invalid shard entry for {name}")
        names.add(file)
    if model not in (root, path) and model.name not in names:
        raise ValueError(f"{model}: not an indexed shard")
    paths = tuple(root / name for name in sorted(names))
    if any(not shard.is_file() for shard in paths):
        raise ValueError(f"{path}: missing indexed shard")
    return Index(paths, mapping, total)


def unsigned_list(value: object, name: str, field: str = "dimensions or offsets") -> tuple[int, ...]:
    """Read nonnegative integer entries of a JSON array. Raise ValueError naming the tensor and field on bad input."""
    if not isinstance(value, list) or any(type(n) is not int or n < 0 for n in cast(list[object], value)):
        raise ValueError(f"{name}: invalid {field}")
    return tuple(cast(list[int], value))


def _shard(path: Path, shard: int) -> list[Tensor]:
    with path.open("rb", buffering=0) as stream:
        size = os.fstat(stream.fileno()).st_size
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError(f"{path}: invalid header length")
        data = stream.read(length)
    if len(data) != length or not data.startswith(b"{"):
        raise ValueError(f"{path}: invalid header")
    header = _parse(data, path)
    metadata = _object(header.pop("__metadata__", {}), "__metadata__")
    if not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"{path}: invalid metadata")
    base = 8 + length
    tensors: list[Tensor] = []
    for name, value in header.items():
        entry = _object(value, name)
        dtype = entry.get("dtype")
        shape = unsigned_list(entry.get("shape"), name)
        offsets = unsigned_list(entry.get("data_offsets"), name)
        if not isinstance(dtype, str) or dtype not in _WIDTH or len(offsets) != 2:
            raise ValueError(f"{name}: invalid dtype or offsets")
        start, end = offsets
        if end <= start or end - start != math.prod(shape) * _WIDTH[dtype]:
            raise ValueError(f"{name}: wrong span length")
        tensors.append(Tensor(name, dtype, shape, shard, base + start, end - start))
    tensors.sort(key=lambda t: (t.offset, t.nbytes))
    cursor = base
    for tensor in tensors:
        if tensor.offset != cursor:
            raise ValueError(f"{path}: gap or overlap at {tensor.name}")
        cursor += tensor.nbytes
    if cursor != size:
        raise ValueError(f"{path}: payload size mismatch")
    return tensors


def read_headers(index: Index) -> tuple[Tensor, ...]:
    """Return tensors in shard and byte order. Raise ValueError on header or index errors, OSError on I/O."""
    tensors: list[Tensor] = []
    for shard, path in enumerate(index.shard_paths):
        for tensor in _shard(path, shard):
            if index.weight_map.get(tensor.name) != path.name:
                raise ValueError(f"{path}: misindexed tensor {tensor.name}")
            tensors.append(tensor)
    if missing := index.weight_map.keys() - {t.name for t in tensors}:
        raise ValueError(f"missing tensor: {min(missing)}")
    if sum(t.nbytes for t in tensors) != index.total_size:
        raise ValueError("payload total differs from index")
    return tuple(tensors)

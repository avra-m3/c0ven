"""Identify a source from its metadata. Packing, when needed, belongs to OpenConfig.prepare."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gguf

from engine.gguf_files import first_shard
from engine.models import ModelSetup
from engine.models.nemochonk import setup as nano
from engine.models.nemochonk.tensors import indexed_family
from engine.models.qwen4 import setup as qwen4
from engine.models.qwen4exp import setup as flash
from engine.models.qwen_checkpoint import recognize as transformers
from engine.models.qwen_family import family, file_table
from engine.safetensors import index_path, is_safetensors

SETUPS: Mapping[str, ModelSetup] = {"nemochonk": nano, "qwen4": qwen4, "qwen4exp": flash}
_INDEXED: Mapping[str, Callable[[Path], str]] = {
    "consolidated.safetensors.index.json": indexed_family,
    "model.safetensors.index.json": transformers,
}


@dataclass(frozen=True, slots=True)
class Source:
    """Input format, first GGUF shard or checkpoint index, and the implementation key for model_module."""

    kind: Literal["gguf", "indexed"]
    path: Path
    key: str


def indexed_source(model: Path) -> Source:
    """Resolve a directory, index or shard. Raise ValueError or OSError for unsupported or unreadable inputs."""
    index = index_path(model)
    identify = _INDEXED.get(index.name)
    if identify is None:
        raise ValueError(f"unsupported safetensors checkpoint: {model}")
    # Check membership of the caller's shard before replacing it with the index.
    return Source("indexed", index, identify(model))


def file_family(model: Path, hint: str | None = None, cache: Path | None = None) -> str:
    """Read the first GGUF shard of model. Exit on missing architecture or conflicting hint.
    A Qwen hint lets selection and planning share one read of the tensor table, optionally cached under cache.
    Unknown architecture names pass through to model_module for diagnosis. Invalid widths raise ValueError."""
    first = first_shard(model)
    if hint in ("qwen4exp", "qwen4"):
        table = file_table(model, cache)
        arch = table.architecture
        width = table.fields.get(f"{arch}.embedding_length")
    else:
        reader = gguf.GGUFReader(first)
        field = reader.get_field("general.architecture")
        if field is None:
            raise SystemExit(f"{first} has no general.architecture")
        arch = str(field.contents())
        embd = reader.get_field(f"{arch}.embedding_length")
        width = embd.contents() if embd else None
    result = family(arch, width)
    if hint is not None and hint not in (arch, result):
        raise SystemExit(f"{model}: --arch {hint!r} disagrees with the file (expected {result})")
    return result


def source(model: Path, hint: str | None = None, cache: Path | None = None) -> Source:
    """Resolve any shard of model with file_family or indexed_source. Never prepare weights.
    Exit on a conflicting hint or a bad checkpoint. cache holds optional GGUF tables."""
    if not is_safetensors(model):
        return Source("gguf", first_shard(model), file_family(model, hint, cache))
    try:
        result = indexed_source(model)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if hint is not None and hint != result.key:
        raise SystemExit(f"{model}: --arch {hint!r} disagrees with the file (expected {result.key})")
    return result

"""Check the pinned NemoChonk safetensors headers and write the inventory."""

import json
import math
import struct
from collections import Counter
from pathlib import Path

MODEL = "NemoChonk-Nano-95B-A7B-Preview"
REV = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
ROOT = Path("/models/lode") / MODEL / REV
OUT = Path(__file__).resolve().parents[1] / "docs/model"
WIDTH = {"U8": 1, "BF16": 2, "F32": 4}
_Tensors = dict[str, tuple[str, tuple[int, ...]]]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _headers() -> tuple[_Tensors, dict[str, str], int]:
    index = json.loads((ROOT / "consolidated.safetensors.index.json").read_bytes(), object_pairs_hook=_unique)
    mapping: dict[str, str] = index["weight_map"]
    shards = sorted(ROOT.glob("*.safetensors"))
    if {p.name for p in shards} != set(mapping.values()):
        raise ValueError("shard set differs from index")
    tensors: _Tensors = {}
    total = 0
    for path in shards:
        size = path.stat().st_size
        with path.open("rb", buffering=0) as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if not 0 < length <= min(size - 8, 100_000_000):
                raise ValueError(f"invalid header length: {path}")
            header = json.loads(f.read(length), object_pairs_hook=_unique)
        spans: list[tuple[int, int, str]] = []
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if name in tensors or mapping.get(name) != path.name:
                raise ValueError(f"duplicate or misindexed: {path.name}: {name}")
            dtype, shape = entry["dtype"], entry["shape"]
            start, end = entry["data_offsets"]
            if any(type(n) is not int or n < 0 for n in [start, end, *shape]):
                raise ValueError(f"invalid dimensions or offsets: {name}")
            if end - start != math.prod(shape) * WIDTH[dtype]:
                raise ValueError(f"wrong span length: {name}")
            spans.append((start, end, name))
            tensors[name] = dtype, tuple(shape)
        cursor = 0
        for start, end, name in sorted(spans):
            if start != cursor:
                raise ValueError(f"gap or overlap at {name}")
            cursor = end
        if cursor + length + 8 != size:
            raise ValueError(f"payload size mismatch: {path}")
        total += cursor
    if missing := mapping.keys() - tensors.keys():
        raise ValueError(f"missing tensor: {min(missing)}")
    if total != index["metadata"]["total_size"]:
        raise ValueError("payload total differs from index")
    return tensors, mapping, total


def _pairs(tensors: _Tensors) -> dict[str, str]:
    # Expected sites and logical (output, input) dimensions from params.json.
    roles: dict[str, str] = {}

    def pair(base: str, rows: int, cols: int, packed: bool = False) -> None:
        scope = "mtp" if base.startswith("mtp_") else "text"
        if packed:
            kind, weight, scale = "mxfp4", ("U8", (rows, cols // 2)), "weight_scale"
        else:
            kind, weight, scale = "fp8", ("BF16", (rows, cols)), "qscale_weight"
        expected = ("U8" if packed else "F32", (rows, cols // 32))
        for suffix, spec in (("weight", weight), (scale, expected)):
            name = f"{base}.{suffix}"
            if tensors.get(name) != spec:
                raise ValueError(f"{name}: expected {spec}, got {tensors.get(name)}")
            roles[name] = f"{scope}.{kind}.{suffix}"

    pattern = json.loads((ROOT / "params.json").read_bytes())["hybrid_layer_pattern"]
    # Shortcut MoE stores E tensors under the preceding attention layer.
    layers = [(f"layers.{i - (tag == 'E')}", tag) for i, tag in enumerate(pattern)]
    for layer, tag in [*layers, ("mtp_layers.0", "*"), ("mtp_layers.0", "E")]:
        if tag == "*":
            for proj, rows in (("wq", 4096), ("wk", 256), ("wv", 256), ("indexer.wq_b", 512)):
                pair(f"{layer}.attention.{proj}", rows, 3072)
            pair(f"{layer}.attention.wo", 3072, 4096)
        if tag == "E":
            for i in range(512):
                pair(f"{layer}.experts.{i}.w1", 4096, 768, packed=True)
                pair(f"{layer}.experts.{i}.w2", 768, 4096, packed=True)
            pair(f"{layer}.shared_experts.w1", 4096, 3072)
            pair(f"{layer}.shared_experts.w2", 3072, 4096)
        if tag == "-":
            pair(f"{layer}.ffn.ffn.w1", 12288, 3072)
            pair(f"{layer}.ffn.ffn.w2", 3072, 12288)
    pair("mtp_linear", 3072, 6144)
    return roles


def _other(name: str, dtype: str) -> str:
    if dtype == "U8" or name.endswith((".weight_scale", ".qscale_weight")):
        raise ValueError(f"unexpected quantized tensor: {name}")
    if name.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm.")):
        return "vision"
    if name.startswith("mtp_"):
        return "mtp.other"
    if name.startswith("layers."):
        return "text." + name.split(".")[2]
    return "text." + name.split(".", maxsplit=1)[0]


def _main() -> None:
    tensors, mapping, total = _headers()
    roles = _pairs(tensors)
    counts: Counter[tuple[str, str]] = Counter()
    sizes: Counter[tuple[str, str]] = Counter()
    rows = ["name\tdtype\tshape\trole\tshard"]
    for name, (dtype, shape) in sorted(tensors.items()):
        role = roles.get(name) or _other(name, dtype)
        counts[role, dtype] += 1
        sizes[role, dtype] += math.prod(shape) * WIDTH[dtype]
        rows.append(f"{name}\t{dtype}\t{list(shape)}\t{role}\t{mapping[name]}")

    summary = f"""# NemoChonk tensor inventory

[{MODEL} at `{REV}`](https://huggingface.co/mistralai/{MODEL}/tree/{REV})
contains {len(tensors):,} tensors in {len(set(mapping.values()))} shards.
The [inventory](nemochonk_inventory.tsv) lists physical header types and shapes.
Bytes exclude headers. The tool checks the index, contiguous spans and scale pairs
without reading tensor values.

For logical shape `[R, C]`, `params.json` specifies packed MXFP4 routed experts
(U8 `[R, C/2]`, U8 `weight_scale` `[R, C/32]`). The FP8 E4M3 configuration
corresponds to BF16 `[R, C]` weights with F32 `qscale_weight` `[R, C/32]`.
No header declares an FP8 dtype. Both layouts include MTP.

On each card the loader packs every BF16 projection with a `qscale_weight`, including
`attention.indexer.wq_b`, as MXFP8. The card stores one E4M3FN byte per weight, then
one UE8M0 scale byte per block of 32 weights. The loader rounds to nearest even
and clamps magnitudes above 448 times the block scale. A column split keeps whole blocks.
GGUF projections have no separate scales and stay in BF16.

Run `uv run --no-config --no-project python tools/nemochonk_inventory.py` from the repository root.

| Role | Dtype | Tensors | Payload bytes |
|---|---|---:|---:|
"""
    for key, count in sorted(counts.items()):
        summary += f"| {key[0]} | {key[1]} | {count:,} | {sizes[key]:,} |\n"
    summary += f"| Total | | {len(tensors):,} | {total:,} |\n"
    (OUT / "nemochonk_inventory.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (OUT / "nemochonk_inventory.md").write_text(summary, encoding="utf-8")
    print(f"{len(tensors)} tensors, {total} payload bytes, {len(roles) // 2} weight/scale pairs")


if __name__ == "__main__":
    _main()

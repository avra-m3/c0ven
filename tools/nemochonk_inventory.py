"""Check the pinned NemoChonk safetensors headers and write the inventory."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.safetensors import Tensor, read_headers, read_index, read_json

MODEL = "NemoChonk-Nano-95B-A7B-Preview"
REV = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
ROOT = Path("/models/lode") / MODEL / REV
OUT = Path(__file__).resolve().parents[1] / "docs/model"


def _pairs(tensors: dict[str, Tensor]) -> dict[str, str]:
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
            t = tensors.get(name)
            actual = (t.dtype, t.shape) if t else None
            if actual != spec:
                raise ValueError(f"{name}: expected {spec}, got {actual}")
            roles[name] = f"{scope}.{kind}.{suffix}"

    pattern = read_json(ROOT / "params.json")["hybrid_layer_pattern"]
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
    index = read_index(ROOT / "consolidated.safetensors.index.json")
    if set(ROOT.glob("*.safetensors")) != set(index.shard_paths):
        raise ValueError("shard set differs from index")
    tensors = {t.name: t for t in read_headers(index)}
    roles = _pairs(tensors)
    counts: Counter[tuple[str, str]] = Counter()
    sizes: Counter[tuple[str, str]] = Counter()
    rows = ["name\tdtype\tshape\trole\tshard"]
    for name, tensor in sorted(tensors.items()):
        if tensor.dtype not in {"U8", "BF16", "F32"}:
            raise ValueError(f"unexpected dtype: {tensor.dtype}")
        role = roles.get(name) or _other(name, tensor.dtype)
        counts[role, tensor.dtype] += 1
        sizes[role, tensor.dtype] += tensor.nbytes
        rows.append(f"{name}\t{tensor.dtype}\t{list(tensor.shape)}\t{role}\t{index.weight_map[name]}")

    summary = f"""# NemoChonk tensor inventory

[{MODEL} at `{REV}`](https://huggingface.co/mistralai/{MODEL}/tree/{REV})
contains {len(tensors):,} tensors in {len(index.shard_paths)} shards.
The [inventory](nemochonk_inventory.tsv) lists physical header types and shapes.
Bytes exclude headers. The tool checks the index, contiguous spans and scale pairs
without reading tensor values.

For logical shape `[R, C]`, `params.json` specifies packed MXFP4 routed experts
(U8 `[R, C/2]`, U8 `weight_scale` `[R, C/32]`). The FP8 E4M3 configuration
corresponds to BF16 `[R, C]` weights with F32 `qscale_weight` `[R, C/32]`.
No header declares an FP8 dtype. Both layouts include MTP.

Run `uv run --no-config --no-project python tools/nemochonk_inventory.py` from the repository root.

| Role | Dtype | Tensors | Payload bytes |
|---|---|---:|---:|
"""
    for key, count in sorted(counts.items()):
        summary += f"| {key[0]} | {key[1]} | {count:,} | {sizes[key]:,} |\n"
    summary += f"| Total | | {len(tensors):,} | {index.total_size:,} |\n"
    (OUT / "nemochonk_inventory.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (OUT / "nemochonk_inventory.md").write_text(summary, encoding="utf-8")
    print(f"{len(tensors)} tensors, {index.total_size} payload bytes, {len(roles) // 2} weight/scale pairs")


if __name__ == "__main__":
    _main()

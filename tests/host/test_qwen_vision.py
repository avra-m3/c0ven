"""Alternate Qwen image encoders through planning and indexed checkpoint conversion."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from engine.memory_plan import GIB, PlanOptions, working_file
from engine.models.qwen4 import setup as small
from engine.models.qwen4exp import setup as large
from engine.models.qwen_checkpoint import _Layout  # pyright: ignore[reportPrivateUsage]
from engine.models.qwen_vision import VisionShape
from engine.models.shared.packing import Kind, Weight, write_gguf
from engine.safetensors import Index, Tensor


def _config() -> dict[str, int]:
    return {
        "hidden_size": 96,
        "depth": 2,
        "num_heads": 4,
        "intermediate_size": 80,
        "patch_size": 14,
        "spatial_merge_size": 3,
        "num_position_embeddings": 64,
        "out_hidden_size": 2048,
    }


def test_indexed_vision_dimensions_round_trip():
    s = VisionShape.from_config(_config())
    raw: list[Tensor] = []

    def add(name: str, *shape: int) -> None:
        raw.append(Tensor("model.visual." + name, "BF16", shape, 0, 0, 2 * int(np.prod(shape))))

    def pair(name: str, rows: int, *cols: int) -> None:
        add(name + ".weight", rows, *cols)
        add(name + ".bias", rows)

    pair("patch_embed.proj", 96, 3, 2, 14, 14)
    add("pos_embed.weight", 64, 96)
    for i in range(2):
        root = f"blocks.{i}."
        pair(root + "norm1", 96)
        pair(root + "norm2", 96)
        pair(root + "attn.proj", 96, 96)
        pair(root + "attn.qkv", 288, 96)
        pair(root + "mlp.linear_fc1", 80, 96)
        pair(root + "mlp.linear_fc2", 96, 80)
    pair("merger.norm", 96)
    pair("merger.linear_fc1", 864, 864)
    pair("merger.linear_fc2", 2048, 864)
    layout = _Layout(Index((), {}, 0), tuple(raw))
    fields = layout.vision(s)
    assert not layout.remaining
    assert fields["clip.vision.block_count"] == 2
    assert fields["clip.vision.spatial_merge_size"] == 3
    assert fields["clip.vision.attention.head_count"] == 4
    shapes = {t.name: t.shape for t in layout.weights}
    assert shapes["v.patch_embd.weight.1"] == (96, 3, 14, 14)
    assert shapes["v.blk.1.ffn_down.weight"] == (96, 80)
    assert shapes["mm.2.weight"] == (2048, 864)


@pytest.mark.parametrize(
    ("name", "value"),
    [("depth", 0), ("num_heads", 7), ("num_position_embeddings", 56), ("intermediate_size", 33), ("patch_size", True)],
)
def test_bad_vision_geometry(name: str, value: int):
    with pytest.raises(ValueError, match="vision"):
        VisionShape.from_config({**_config(), name: value})


def test_replacing_the_projector_invalidates_working_memory(tmp_path: Path):
    model, projector = tmp_path / "m.gguf", tmp_path / "mmproj.gguf"
    model.write_bytes(b"x")
    projector.write_bytes(b"y")
    opts = PlanOptions(vision=projector)
    old = working_file(tmp_path, model, opts, "")
    projector.write_bytes(b"yy")
    assert old != working_file(tmp_path, model, opts, "")


@pytest.mark.parametrize("width", [2048, 2560])
def test_plans_use_projector_geometry_and_check_text_width(tmp_path: Path, width: int):
    setup, wrong = (small, large) if width == 2048 else (large, small)
    shape = VisionShape.from_config({**_config(), "out_hidden_size": width})
    path = tmp_path / "mmproj.gguf"
    table = np.zeros((64, 96), dtype=np.float32)
    weight = Weight("v.position_embd.weight", table.shape, Kind.F32, lambda: (table,))
    write_gguf(path, "clip", shape.fields(), (weight,))
    options = PlanOptions(usable_vram=24 * GIB, context=4096)
    _, base = setup.open_config(None, options)
    _, with_image = setup.open_config(None, replace(options, vision=path))
    host, device = shape.working(4096, 2)
    assert with_image.options.host_working - base.options.host_working == host
    assert with_image.working_per_card - base.working_per_card == device
    with pytest.raises(ValueError, match="projection_dim"):
        wrong.open_config(None, replace(options, vision=path))

"""Check the public encoder inputs and answer format without loading projector weights."""

import hashlib
import json
import struct
from pathlib import Path

import gguf
import numpy as np
import pytest

from tools import check, fixtures
from tools.vision_refs import generate


def test_pinned_pixels(tmp_path: Path):
    inputs = {case.name: case for case in generate.inputs()}
    assert set(inputs) == {"img8", "img64", "img192", "img252", "img4096", "vid64", "vid252"}
    for name, (size, digest) in check.FLASH_VISION.items():
        if name.endswith(".u8") and name != "img192.u8":
            data = generate.pixels(inputs[Path(name).stem], tmp_path)
            assert (len(data), hashlib.sha256(data).hexdigest()) == (size, digest)
    photo_bytes = (fixtures.REFERENCE / "vision/img192.u8").read_bytes()
    assert (len(photo_bytes), hashlib.sha256(photo_bytes).hexdigest()) == check.FLASH_VISION["img192.u8"]
    largest = inputs["img4096"]
    assert largest.h * largest.w == 4 * 4096
    photo = tmp_path / "image"
    photo.write_bytes(b"not the pinned image")
    with pytest.raises(ValueError, match="wrong photograph"):
        generate.pixels(inputs["img192"], photo)


@pytest.mark.parametrize("width", [2048, 2560])
def test_projector_family(tmp_path: Path, width: int):
    path = tmp_path / "projector.gguf"
    writer = gguf.GGUFWriter(path, "clip")
    writer.add_name("Qwen4-35B-A3B")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    writer.add_uint32("clip.vision.patch_size", 16)
    writer.add_uint32("clip.vision.spatial_merge_size", 2)
    writer.add_uint32("clip.vision.projection_dim", width)
    writer.add_tensor("test", np.zeros(1, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if width == 2048:
        assert generate.projector_info(path) == ("qwen4", width)
    else:
        with pytest.raises(ValueError, match="unsupported projector"):
            generate.projector_info(path)


def test_pair_manifest(tmp_path: Path):
    case = next(c for c in generate.inputs() if c.name == "vid64")
    stem = tmp_path / "vision" / case.name
    stem.parent.mkdir()
    stem.with_suffix(".grid").write_text("16 16 2\n")
    stem.with_suffix(".u8").write_bytes(generate.pixels(case, tmp_path))
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"test projector")
    model = generate.file_entry(tmp_path, projector)
    emb = stem.with_suffix(".emb")
    emb.write_bytes(struct.pack("<ii", 64, 2048) + bytes(64 * 2048 * 4))
    row = generate.manifest_case(tmp_path, case, "qwen4", 2048, flags="test", model=model)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "cases": [row]}))
    assert fixtures.verify(tmp_path, fixtures.Digests(), manifest=manifest) == {emb}
    emb.write_bytes(struct.pack("<ii", 128, 2048) + bytes(128 * 2048 * 4))
    with pytest.raises(ValueError, match="expected 64 x 2048"):
        generate.manifest_case(tmp_path, case, "qwen4", 2048, flags="test", model=model)

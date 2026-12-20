"""Build one encoder bundle from a BF16 projector and a pinned CPU mtmd build."""

import argparse
import hashlib
import json
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import gguf
import numpy as np
from PIL import Image

REVISION = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
PHOTO = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png"
PHOTO_SHA = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"
FLAGS = {
    "CMAKE_BUILD_TYPE": "Release",
    "BUILD_SHARED_LIBS": "OFF",
    "GGML_NATIVE": "ON",
    "GGML_SYCL": "OFF",
    "GGML_CUDA": "OFF",
    "GGML_BLAS": "OFF",
    "GGML_OPENMP": "ON",
    "MTMD_VIDEO": "OFF",
}


class _Input(NamedTuple):
    name: str
    h: int
    w: int
    frames: int
    source: str
    seed: int | None = None


def inputs() -> list[_Input]:
    """Return the image and pair specifications, with height and width in 16-pixel patches."""
    cases = [_Input("img8", 4, 8, 1, "RGB (2x, 4y, x+3y) modulo 256, origin top left")]
    for h, w in ((16, 16), (28, 36), (128, 128)):
        for frames in (1, 2) if h < 128 else (1,):
            name = ("img" if frames == 1 else "vid") + str(h * w // 4)
            cases.append(_Input(name, h, w, frames, "Python Random(seed).randbytes in encoder order", 324 + h + frames))
    cases.append(_Input("img192", 24, 32, 1, f"NASA Eileen Collins, {PHOTO} SHA256 {PHOTO_SHA}, crop (0,64,512,448)"))
    return cases


def pixels(case: _Input, photo: Path) -> bytes:
    """Return packed RGB bytes. The natural case requires the exact PNG or raises ValueError."""
    if case.seed is not None:
        return random.Random(case.seed).randbytes(case.h * case.w * case.frames * 768)
    if case.name == "img8":
        y, x = np.indices((64, 128))
        rgb = np.stack((2 * x, 4 * y, x + 3 * y), axis=-1).astype(np.uint8)
    else:
        if hashlib.sha256(photo.read_bytes()).hexdigest() != PHOTO_SHA:
            raise ValueError(f"{photo}: wrong photograph")
        with Image.open(photo) as image:
            rgb = np.asarray(image.convert("RGB").crop((0, 64, 512, 448)))
    # Split each spatial axis into merged tokens, patches and pixels.
    return rgb.reshape(case.h // 2, 2, 16, case.w // 2, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5).tobytes()


def _compile(build: Path, exe: Path) -> str:
    cache: dict[str, str] = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    src = Path(cache["CMAKE_HOME_DIRECTORY"])
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip() != REVISION:
        raise ValueError(f"expected llama.cpp {REVISION}")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=src, check=True)
    for key, value in FLAGS.items():
        if cache.get(key) != value:
            raise ValueError(f"expected {key}={value}")
    compiler = cache["CMAKE_CXX_COMPILER"]
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Itools/mtmd",
            "-Iggml/include",
            "-Iinclude",
            "-Ivendor",
            str(Path(__file__).resolve().with_name("encode.cpp")),
            "-o",
            str(exe),
            "-Wl,--start-group",
            str(build / "tools/mtmd/libmtmd.a"),
            str(build / "src/libllama.a"),
            *(str(build / f"ggml/src/lib{name}.a") for name in ("ggml", "ggml-base", "ggml-cpu")),
            str(build / "vendor/hash/libvendor-hash.a"),
            "-Wl,--end-group",
            "-fopenmp",
            "-lpthread",
            "-ldl",
        ],
        cwd=src,
        check=True,
    )
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    return f"{version}; CPU, four threads, flash attention disabled; " + " ".join(
        f"-D{k}={v}" for k, v in FLAGS.items()
    )


def projector_info(path: Path) -> tuple[str, int]:
    """Return family and row width. Reject missing or incompatible GGUF fields with KeyError or ValueError."""
    reader = gguf.GGUFReader(path)
    fields = reader.fields
    for key, value in {
        "general.file_type": gguf.LlamaFileType.MOSTLY_BF16,
        "clip.projector_type": "qwen3vl_merger",
        "clip.vision.patch_size": 16,
        "clip.vision.spatial_merge_size": 2,
    }.items():
        if fields[key].contents() != value:
            raise ValueError(f"{path}: expected {key}={value}")
    name = fields["general.name"].contents()
    width = fields["clip.vision.projection_dim"].contents()
    if isinstance(name, str) and isinstance(width, int):
        if name.startswith("Qwen3.8-Flash-Next") and width == 2560:
            return "flash-next", width
        if name.startswith("Qwen4-35B-A3B") and width == 2048:
            return "qwen4", width
    raise ValueError(f"{path}: unsupported projector {name}, width {width}")


def file_entry(root: Path, path: Path, shape: list[int] | None = None) -> dict[str, object]:
    """Hash a bundle file and describe its optional array shape. Paths outside root raise ValueError."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "path": path.relative_to(root).as_posix(),
        "size": path.stat().st_size,
        "sha256": digest,
        "dimensions": shape,
    }


def manifest_case(
    root: Path, case: _Input, family: str, width: int, *, flags: str, model: dict[str, object]
) -> dict[str, object]:
    """Describe a generated trio for the given family, build flags and projector entry. Reject wrong row shapes."""
    stem = root / "vision" / case.name
    emb = stem.with_suffix(".emb")
    tokens = case.h // 2 * (case.w // 2)
    with emb.open("rb") as stream:
        if stream.read(8) != struct.pack("<ii", tokens, width) or emb.stat().st_size != 8 + tokens * width * 4:
            raise ValueError(f"{emb}: expected {tokens} x {width}")
    return {
        "id": f"{family}-{case.name}",
        "model_family": family,
        "quantization": "BF16",
        "model_shards": [model],
        "source_model": None,
        "projector": [model],
        "drafter": None,
        "tokenizer": None,
        "template": None,
        "positions": None,
        "seed": case.seed,
        "input_provenance": case.source,
        "licence": "NASA public domain" if case.name == "img192" else "MIT (synthetic)",
        "preprocessing": "2x2 patches per token; patch, frame, channel, y, x; RGB / 127.5 - 1",
        "reference_implementation": "llama.cpp/mtmd",
        "reference_revision": REVISION,
        "build_flags": flags,
        "tolerance_source": "core/tests/encoder_test.cpp: mean row cosine >= 0.999, minimum >= 0.95",
        "inputs": [
            file_entry(root, stem.with_suffix(".grid")),
            file_entry(root, stem.with_suffix(".u8"), [case.h * case.w, case.frames, 3, 16, 16]),
        ],
        "expected_files": [file_entry(root, emb, [tokens, width])],
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "projector", "photo", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("the encoder format requires a little-endian host")
    root: Path = args.output.resolve()
    cases = inputs()
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "encode"
        flags = _compile(args.build.resolve(), exe)
        root.mkdir(parents=True)
        model = root / "projector.gguf"
        shutil.copyfile(args.projector, model)
        family, width = projector_info(model)
        (root / "vision").mkdir()
        for case in cases:
            stem = root / "vision" / case.name
            frames = "" if case.name == "img8" else f" {case.frames}"
            stem.with_suffix(".grid").write_text(f"{case.h} {case.w}{frames}\n")
            stem.with_suffix(".u8").write_bytes(pixels(case, args.photo))
        subprocess.run([exe, model, *(f"vision/{c.name}" for c in cases)], cwd=root, check=True)
    projector = file_entry(root, model)
    rows = [manifest_case(root, case, family, width, flags=flags, model=projector) for case in cases]
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    _main()

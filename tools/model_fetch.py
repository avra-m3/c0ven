"""Download a model file and the parts that go with it into one directory (README.md, Quick start).

Fetches the file's shards, the image encoder and the DFlash 2 drafter at pinned revisions, and checks each shard's
size and sha256. A stopped download resumes when run again, and files already there are kept.

    python -m tools.model_fetch IQ3_S --dir /models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from tools import fixtures

HUB = "https://huggingface.co"
CHUNK = 1 << 22
TRIES = 5
TIMEOUT = 60
"""Seconds without data before a read gives up and the download resumes."""
DEFAULT_DIR = Path("/models")
START = (
    'docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" --ulimit memlock=-1:-1 '
    "--read-only -p 127.0.0.1:8080:8080 -v ~/c0ven-models:/models:ro -v c0ven-cache:/cache "
    "-e ENGINE_CACHE_DIR=/cache ghcr.io/avra-m3/c0ven/serve:main --model /models/{shard} "
    "--slots 1 --context 262144 --host 0.0.0.0 --port 8080"
)
"""The README's start command, printed when the download ends."""


@dataclass(frozen=True, slots=True)
class Source:
    repo: str
    revision: str


@dataclass(frozen=True, slots=True)
class RemoteFile:
    url: str
    name: str
    size: int
    sha256: str


ISTA = Source("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "ed59f92082b1e93c0e96d60a8b11aab089b52f09")
ENCODER = Source("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "1c04b8102ca5346f1faf4d9914503e378d713021")
UNSLOTH = Source("unsloth/Qwen3.8-Flash-Next-GGUF", "766911a6b7369840a91dbcd95f9f997acaab6cd6")
ENCODER_FILE = RemoteFile(
    f"{HUB}/{ENCODER.repo}/resolve/{ENCODER.revision}/mmproj-Qwen3.8-Flash-Next-BF16.gguf",
    "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
    907_543_008,
    "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0",
)
DFLASH = Source("incoai/Qwen3.8-Flash-Next-DFlash2", "a22a1744e85c17364dcc54a6a420af7135d4c7f6")
DRAFTER_FILES = [
    RemoteFile(
        f"{HUB}/{DFLASH.repo}/resolve/{DFLASH.revision}/model.safetensors",
        "model.safetensors",
        1_206_140_008,
        "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f",
    ),
    RemoteFile(
        f"{HUB}/{DFLASH.repo}/resolve/{DFLASH.revision}/config.json",
        "config.json",
        1_236,
        "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9",
    ),
]
"""The DFlash 2 drafter, into dflash/ as published. config.json comes last: the engine takes the directory as the
drafter once both files are there."""
MODELS = {
    **dict.fromkeys(("IQ3_S", "IQ3_XXS", "IQ2_XS", "Q2_0"), ISTA),
    **dict.fromkeys(
        (
            "UD-IQ4_XS",
            "UD-IQ1_S",
            "UD-IQ1_M",
            "UD-Q2_K_XL",
            "UD-IQ3_XXS",
            "UD-Q3_K_XL",
            "UD-Q4_K_XL",
            "UD-Q5_K_XL",
            "UD-Q6_K_XL",
            "Q8_0",
        ),
        UNSLOTH,
    ),
}


NANO = Source("mistralai/NemoChonk-Nano-95B-A7B-Preview", "734979ee6f2e51b194a223139ce58b00f7a6dde2")
NANO_GGUF = Source("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b")
NANO_DRAFT = Source("tlwu/NemoChonk-Nano-95B-A7B-DFlash2", "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6")


def _pin(source: Source, name: str, size: int, digest: str) -> RemoteFile:
    return RemoteFile(f"{HUB}/{source.repo}/resolve/{source.revision}/{name}", name, size, digest)


NANO_MTP = _pin(
    NANO_GGUF,
    "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    3_530_462_432,
    "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
)
NANO_TARGET = _pin(
    NANO_GGUF,
    "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    53_382_640_032,
    "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
)
NANO_PROJECTOR = _pin(
    NANO_GGUF,
    "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    1_827_190_752,
    "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345",
)
NANO_INDEXED = [
    _pin(
        NANO,
        "consolidated-00001-of-00004.safetensors",
        19_998_636_842,
        "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    ),
    _pin(
        NANO,
        "consolidated-00002-of-00004.safetensors",
        19_978_548_978,
        "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    ),
    _pin(
        NANO,
        "consolidated-00003-of-00004.safetensors",
        19_998_712_196,
        "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    ),
    _pin(
        NANO,
        "consolidated-00004-of-00004.safetensors",
        3_314_684_526,
        "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    ),
    _pin(NANO, "tekken.json", 33_528_416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
    _pin(NANO, "params.json", 3_908, "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"),
    _pin(
        NANO,
        "consolidated.safetensors.index.json",
        5_169_469,
        "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    ),
]
NANO_DRAFTER = [
    _pin(
        NANO_DRAFT,
        "model.safetensors",
        1_119_685_744,
        "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53",
    ),
    _pin(NANO_DRAFT, "config.json", 1_234, "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3"),
]

_QWEN4 = {"qwen4": "UD-Q4_K_XL", "qwen4-q6": "UD-Q6_K_XL"}


def _package(name: str) -> tuple[list[RemoteFile], list[RemoteFile], list[RemoteFile]]:
    if name == "nano":
        return NANO_INDEXED, [], NANO_DRAFTER
    if name == "nano-gguf":
        return [NANO_TARGET], [NANO_PROJECTOR], NANO_DRAFTER
    if name in _QWEN4:
        files = {
            key: RemoteFile(item["url"], Path(key).name, item["size"], item["sha256"])
            for key, item in fixtures.downloads()["files"].items()
            if key.startswith("qwen4/")
        }
        model = [files[key] for key in sorted(files) if f"-{_QWEN4[name]}-" in key]
        return (
            model,
            [files["qwen4/mmproj-BF16.gguf"]],
            [files[f"qwen4/dflash/{f}"] for f in ("model.safetensors", "config.json")],
        )
    return shards(name), [ENCODER_FILE], DRAFTER_FILES


def shards(name: str, hub: str = HUB) -> list[RemoteFile]:
    """The file's shards at the pinned revision. The Hub's listing at a commit cannot change, so its sums are pins."""
    source = MODELS[name]
    with urllib.request.urlopen(f"{hub}/api/models/{source.repo}/tree/{source.revision}/{name}") as r:
        listing = cast(list[dict[str, Any]], json.load(r))
    return [
        RemoteFile(
            f"{hub}/{source.repo}/resolve/{source.revision}/{item['path']}",
            Path(item["path"]).name,
            item["lfs"]["size"],
            item["lfs"]["oid"],
        )
        for item in sorted(listing, key=lambda i: i["path"])
        if item["path"].endswith(".gguf")
    ]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def link_shared(file: RemoteFile, directory: Path) -> None:
    """ISTA-DASLab's files share their second shard, so a copy already here saves its 28.8 GB."""
    dest = directory / file.name
    if dest.exists():
        return
    for other in directory.glob("*.gguf"):
        if other.stat().st_size == file.size and sha256_of(other) == file.sha256:
            dest.hardlink_to(other)
            print(f"{file.name}: linked to {other.name}", flush=True)
            return


def download(file: RemoteFile, directory: Path) -> None:
    """Fetch the file to a `.part` beside it, resuming what is there, and give it its name once it checks out."""
    dest = directory / file.name
    if dest.exists():
        if dest.stat().st_size != file.size or sha256_of(dest) != file.sha256:
            raise SystemExit(f"{dest}: existing file differs from the pin; choose another --dir.")
        print(f"{file.name}: already here", flush=True)
        return
    part = directory / f"{file.name}.part"
    for attempt in range(1, TRIES + 1):
        try:
            _fetch_part(file, part)
            break
        except (urllib.error.URLError, OSError) as exc:
            if attempt == TRIES:
                raise SystemExit(f"{file.name}: {exc}. Run the same command again to resume.") from exc
            print(f"{file.name}: {exc}; trying again", flush=True)
            time.sleep(attempt)
    print(f"{file.name}: checking", flush=True)
    if part.stat().st_size != file.size or sha256_of(part) != file.sha256:
        part.unlink()
        raise SystemExit(f"{file.name}: size or sha256 does not match the pinned revision. Run the command again.")
    part.replace(dest)


def _fetch_part(file: RemoteFile, part: Path) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have >= file.size:
        return
    request = urllib.request.Request(file.url, headers={"Range": f"bytes={have}-"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as r:
        # A server that ignores the range sends the whole file with 200.
        mode = "ab" if r.status == 206 else "wb"
        have = have if r.status == 206 else 0
        step = max(file.size // 20, 1)
        shown = have // step
        with part.open(mode) as f:
            while block := r.read(CHUNK):
                f.write(block)
                have += len(block)
                if have // step > shown:
                    shown = have // step
                    print(f"{file.name}: {have / 1e9:.1f} of {file.size / 1e9:.1f} GB", flush=True)


def missing_bytes(files: list[RemoteFile], directory: Path) -> int:
    total = 0
    for file in files:
        if not (directory / file.name).exists():
            part = directory / f"{file.name}.part"
            total += max(0, file.size - (part.stat().st_size if part.exists() else 0))
    return total


def finished(directory: Path, first_shard: str) -> str:
    """What to do next. Inside the image the host's folder is unknown, so the command assumes the README's."""
    if directory != DEFAULT_DIR:
        return f"Done. Start the server with --model {directory / first_shard}"
    return f"Done. Start the server with this command:\n\n{START.format(shard=first_shard)}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m tools.model_fetch", description=(__doc__ or "").splitlines()[0])
    choices = sorted([*MODELS, *_QWEN4, "nano", "nano-gguf"])
    p.add_argument("model", choices=choices, help="Flash-Next quant, Qwen4 or Nano (docs/MODEL_FILES.md)")
    p.add_argument("--dir", type=Path, help="exact destination; defaults to a family directory under /models")
    p.add_argument("--no-draft", action="store_true", help="skip the separate DFlash 2 files")
    p.add_argument("--no-vision", action="store_true", help="skip the separate projector")
    a = p.parse_args(argv)
    folder = "" if a.model in MODELS else ("qwen4" if a.model in _QWEN4 else a.model)
    directory: Path = a.dir or DEFAULT_DIR / folder
    model, projector, draft = _package(a.model)
    if not model:
        p.exit(1, f"{a.model}: no shards at the pinned revision.\n")
    directory.mkdir(parents=True, exist_ok=True)
    if a.model in MODELS:
        for file in model:
            link_shared(file, directory)
    files = model if a.no_vision else [*model, *projector]
    drafter = directory / "dflash"
    if a.no_draft:
        draft = []
    need = missing_bytes(files, directory) + missing_bytes(draft, drafter)
    free = shutil.disk_usage(directory).free
    if need > free:
        p.exit(1, f"{directory} has {free / 1e9:.1f} GB free and this needs {need / 1e9:.1f} GB.\n")

    for file in files:
        download(file, directory)
    if draft:
        drafter.mkdir(exist_ok=True)
        for file in draft:
            download(file, drafter)
    target = directory if a.model == "nano" else directory / model[0].name
    if a.dir:
        print(f"Done. Start the server with --model {target}", flush=True)
    else:
        print(finished(DEFAULT_DIR, str(target.relative_to(DEFAULT_DIR))), flush=True)


if __name__ == "__main__":
    main()

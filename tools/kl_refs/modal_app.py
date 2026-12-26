"""Make Nemochonk's KL base and llama.cpp's dumps on Modal (REFERENCE_OUTPUTS.md, "The KL set").

    modal run tools/kl_refs/modal_app.py::fetch
    modal run tools/kl_refs/modal_app.py::base --out <dir>
    modal run tools/kl_refs/modal_app.py::quants --out <dir>

Volume `kl-refs` holds the model files at the revisions below. `base` runs generate.py with Mistral's vLLM fork;
`quants` runs llama_dump.cpp on each GGUF file.
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
NEMOCHONK = ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "734979ee6f2e51b194a223139ce58b00f7a6dde2")
QWEN4_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
QWEN4_GGUF = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c")
NEMOCHONK_GGUF = ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "230bd63684ec5070de38c6feecec8ce2767de429")
# name: (repository and revision, directory in it, first shard, KL set, base checkpoint revision)
GGUF = {
    "qwen4-q4": (QWEN4_GGUF, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL", "kl-set.jsonl", QWEN4_REVISION),
    "qwen4-q6": (QWEN4_GGUF, "UD-Q6_K_XL", "Qwen4-35B-A3B-UD-Q6_K_XL", "kl-set.jsonl", QWEN4_REVISION),
    "nemochonk-q4": (
        NEMOCHONK_GGUF,
        "UD-Q4_K_XL",
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL",
        "nemochonk-kl-set.jsonl",
        NEMOCHONK[1],
    ),
    "nemochonk-q8": (
        NEMOCHONK_GGUF,
        "UD-Q8_K_XL",
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL",
        "nemochonk-kl-set.jsonl",
        NEMOCHONK[1],
    ),
}

FORK = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
FORK_COMMIT = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
LLAMA_CPP = "b13597"

app = modal.App("kl-refs")
volume = modal.Volume.from_name("kl-refs", create_if_missing=True)
hub = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]")
vllm = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04")
    .run_commands(
        "apt-get update && apt-get install -y python3.12 python3.12-venv python3-pip git",
        "python3.12 -m venv /opt/venv",
    )
    .env({"PATH": "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .run_commands(
        f"git clone {FORK} /opt/vllm && git -C /opt/vllm checkout {FORK_COMMIT}",
        "pip install --no-cache-dir uv && uv pip install --no-cache 'setuptools>=78.1.1,<81.0.0' "
        "'setuptools-rust>=1.9.0,<1.14' setuptools-scm wheel packaging torch==2.14.0",
        f"cd /opt/vllm && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT={WHEEL_COMMIT} "
        "uv pip install --no-cache --prerelease allow -e '.[runai]' --no-build-isolation",
    )
    .add_local_file(HERE / "generate.py", "/src/generate.py")
)
llama = (
    modal.Image.from_registry(
        f"ghcr.io/ggml-org/llama.cpp:full-cuda-{LLAMA_CPP}",
        setup_dockerfile_commands=[
            "USER root",
            "RUN apt-get update && apt-get install -y python3 python3-pip python3-venv g++ git",
            "RUN python3 -m venv /opt/venv",
            "ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "ENTRYPOINT []",
        ],
    )
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP} https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
    )
    .add_local_file(HERE / "llama_dump.cpp", "/src/llama_dump.cpp", copy=True)
    .run_commands(
        "g++ -O3 -march=x86-64-v3 -std=c++17 -I/opt/llama.cpp/include -I/opt/llama.cpp/ggml/include "
        "/src/llama_dump.cpp -o /app/llama_dump -L/app -lllama -lggml -lggml-base -Wl,-rpath,/app"
    )
)


@app.function(image=hub, volumes={"/models": volume}, timeout=3600, cpu=8, memory=16384)
def download(repository: str, revision: str, patterns: list[str] | None) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- only in the container

    path = snapshot_download(
        repository, revision=revision, allow_patterns=patterns, local_dir=f"/models/{repository}/{revision}"
    )
    volume.commit()
    return path


@app.function(image=vllm, gpu="H200", volumes={"/models": volume}, timeout=5400, cpu=16, memory=131072)
def run_base(rows: str) -> tuple[str, dict[str, bytes]]:
    Path("/tmp/set.jsonl").write_text(rows)
    command = ["python", "/src/generate.py", f"--checkpoint=/models/{NEMOCHONK[0]}/{NEMOCHONK[1]}"]
    command += [f"--revision={NEMOCHONK[1]}", "--set=/tmp/set.jsonl", "--out=/tmp/out/base.bin", "--mistral"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(result.stdout[-12000:])
    out = Path("/tmp/out")
    return result.stdout, {p.name: p.read_bytes() for p in out.iterdir()} if out.exists() else {}


@app.function(image=llama, gpu="H100", volumes={"/models": volume}, timeout=3600, cpu=8, memory=98304)
def run_llama(name: str, rows: str) -> tuple[str, dict[str, bytes]]:
    (repository, at), directory, stem, _, revision = GGUF[name]
    tokens = [json.loads(line)["tokens"] for line in rows.splitlines()]
    Path("/tmp/tokens.txt").write_text("".join(" ".join(map(str, t)) + "\n" for t in tokens))
    model = f"/models/{repository}/{at}/{directory}/{stem}-00001-of-00002.gguf"
    command = ["/app/llama_dump", model, "/tmp/tokens.txt", revision, "/tmp/step.bin", "/tmp/batch.bin"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log = result.stdout.decode(errors="replace")
    print(log[-6000:])
    names = ("step.bin", "batch.bin") if result.returncode == 0 else ()
    return log, {n: Path("/tmp", n).read_bytes() for n in names}


def keep(out: str, name: str, result: tuple[str, dict[str, bytes]]) -> bool:
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.log").write_text(result[0])
    for file, data in result[1].items():
        (directory / f"{name}-{file}").write_bytes(data)
    print(name, {file: len(data) for file, data in result[1].items()} or "FAILED")
    return bool(result[1])


def rows_of(name: str) -> str:
    return (HERE.parents[1] / "reference" / name).read_text()


@app.local_entrypoint()
def fetch() -> None:
    jobs = [(*NEMOCHONK, None)]
    jobs += [(*source, [f"{directory}/{stem}-*.gguf"]) for source, directory, stem, _, _ in GGUF.values()]
    for path in download.starmap(jobs):
        print(path)


@app.local_entrypoint()
def base(out: str) -> None:
    if not keep(out, "nemochonk", run_base.remote(rows_of("nemochonk-kl-set.jsonl"))):
        raise SystemExit(1)


@app.local_entrypoint()
def quants(out: str, only: str = "") -> None:
    names = [n for n in GGUF if not only or n in only.split(",")]
    results = run_llama.starmap([(n, rows_of(GGUF[n][3])) for n in names], return_exceptions=True)
    failed = False
    for name, result in zip(names, results, strict=True):
        if isinstance(result, Exception):
            print(name, "FAILED", result)
            failed = True
        elif not keep(out, name, result):
            failed = True
    if failed:
        raise SystemExit(1)

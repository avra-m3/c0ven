"""Run generate.py on Modal (REFERENCE_OUTPUTS.md, "The long-position references").

    modal deploy tools/long_refs/modal_app.py

Volume `long-refs-ckpt` holds each checkpoint at its pinned revision under the family's name. Volume `long-refs-work`
holds this directory under `src/` and render.py's output under `prompts/`; each run writes `out-<family>/`.
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import modal

# Qwen4 needs vLLM's CI wheel at 937ab38 (vllm-project/vllm#71659): the 0.35.0 release does not register its model.
WHEEL = (
    "https://wheels.vllm.ai/937ab3837e9b19af5e79681c800e3c2edd3920e5/"
    "vllm-0.35.0rc1.dev267%2Bg937ab3837-cp38-abi3-manylinux_2_28_x86_64.whl"
)
SETUP = (
    "apt-get update && apt-get install -y python3.12 python3.12-venv python3-pip git && rm -rf /var/lib/apt/lists/*",
    "python3.12 -m venv /opt/venv",
)
PATH = "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
IMAGES = {
    "flash-next": modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04")
    .run_commands(*SETUP)
    .env({"PATH": PATH})
    .run_commands("pip install --no-cache-dir vllm==0.32.0 numpy"),
    "qwen4": modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04")
    .run_commands(*SETUP)
    .env({"PATH": PATH})
    .run_commands(f'pip install --no-cache-dir torch==2.14.0 numpy "vllm @ {WHEEL}"'),
}

app = modal.App("long-refs")
ckpt = modal.Volume.from_name("long-refs-ckpt")
work = modal.Volume.from_name("long-refs-work")
common = {
    "volumes": {"/ckpt": ckpt, "/work": work},
    "timeout": 3 * 3600,
    "cpu": 16,
    "memory": 131072,
    "max_containers": 1,
}


def run(family: str) -> int:
    """Run generate.py with tensor parallelism over every GPU the container got, and keep its log and output."""
    work.reload()
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    command = [
        "python",
        "/work/src/generate.py",
        f"--family={family}",
        f"--checkpoint=/ckpt/{family}",
        f"--prompts=/work/prompts/{family}-prompts.json",
        "--out=/tmp/out",
        f"--tensor-parallel-size={sum(line.startswith('GPU ') for line in gpus.splitlines())}",
    ]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")  # greedy needs no FlashInfer sampler to be compiled
    with Path("/tmp/log.txt").open("w") as log:
        log.write(gpus)
        log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
    out = Path(f"/work/out-{family}")
    out.mkdir(exist_ok=True)
    shutil.copy("/tmp/log.txt", out / "log.txt")
    if result.returncode == 0:
        for path in Path("/tmp/out").iterdir():
            shutil.copy(path, out / path.name)
    work.commit()
    return result.returncode


# Flash-Next's 360 GB of weights need two B300s, four H200s or four B200s; its 24 attention heads rule out eight GPUs.
@app.function(image=IMAGES["flash-next"], gpu=["B300:2", "H200:4", "B200:4"], **common)
def flash_next() -> int:
    return run("flash-next")


@app.function(image=IMAGES["qwen4"], gpu="H200", **common)
def qwen4() -> int:
    return run("qwen4")

r"""Compare Nano w1 with llama.cpp's repacker and both CPU unpackers.

From the repo root in Bash on Linux with GCC and the Nano snapshot at nemochonk_inventory.ROOT:

    set -e
    work=$(mktemp -d)
    rev=80ca635e13fe0baadbb82861e5937b0400ce7ba2
    curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o "$work/llama.tar.gz"
    echo "6b1622fbca9d5549b0ad040729dd552f242f3848568bf97575247755eddfb62d  $work/llama.tar.gz" | sha256sum -c -
    tar -xzf "$work/llama.tar.gz" -C "$work"
    src="$work/llama.cpp-$rev"
    (cd "$src" && gcc -O2 -fPIC -ffunction-sections -fdata-sections -Iggml/include -Iggml/src \
        -c ggml/src/ggml-quants.c -o "$work/quants.o")
    gcc -shared -Wl,--gc-sections -Wl,--undefined=dequantize_row_mxfp4 \
        -Wl,--version-script=<(echo '{global: dequantize_row_mxfp4; local: *;};') \
        "$work/quants.o" -o "$work/quants.so" -lm
    sha256sum "$work/quants.so"
    uv --no-config venv --python 3.12.16 "$work/env"
    uv --no-config pip install --python "$work/env/bin/python" \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        torch==2.9.1+cpu numpy==2.5.5 safetensors==0.8.0 transformers==5.27.1 sentencepiece==0.2.3 \
        protobuf==7.37.0 pyyaml==6.0.5 tqdm==4.70.2 regex==2026.12.10
    OMP_NUM_THREADS=2 "$work/env/bin/python" -B tools/check_nemochonk_llama.py "$src" "$work/quants.so"

The binary digest depends on GCC and the linker. For a different build from the verified archive,
append --so-sha256 followed by the digest printed at build time.
"""

import argparse
import ctypes
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from check_nemochonk_mistral import check_hash, read_w1
from nemochonk_dequant import dequant_mxfp4

_SOURCES = {
    "conversion/base.py": "961073071a90a0468dbcab9c10136a8bf1d46b317a783cc51768a6aa5dcc8117",
    "conversion/nemochonk.py": "caa2a7ed9bd4f082029e8352f91a7a987eec7992668e00d7419cf302c4cc2f40",
    "gguf-py/gguf/quants.py": "466a8e7219b00bf9744fa09d34072aafe36174f6a22a0f3b9b80d9ae3618c133",
    "ggml/src/ggml-quants.c": "dcaf2b907467d7a156b6bd4404cfff2a81a7ad1b59ce00cead1aaa7673a6715d",
    "ggml/src/ggml-common.h": "91f31037bd196c40f650beec541435f4c2ab3612804f6662350e29069891c7dd",
    "ggml/src/ggml-impl.h": "61cbc03968188c6e04ea15d1630710597b6a633455a3487919496a7c7655c126",
}


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="llama.cpp source root")
    parser.add_argument("library", type=Path, help="ggml-quants shared object")
    parser.add_argument("--so-sha256", default="2112d8263989efcbf64a254277b7bb2528cfedad73f0eeebef779909ecfc8fc3")
    args = parser.parse_args()
    src = args.source.resolve()
    library = args.library.resolve()
    for name, digest in _SOURCES.items():
        check_hash(name, (src / name).read_bytes(), digest)
    check_hash(str(library), library.read_bytes(), args.so_sha256)
    sys.path[:0] = [str(src), str(src / "gguf-py")]
    from conversion.nemochonk import NemoChonkModel, gguf  # noqa: PLC0415 - import only the checked source

    weight, scale = read_w1()
    raw = NemoChonkModel.repack_mxfp4_blocks(torch.from_numpy(weight), torch.from_numpy(scale))
    if raw.shape != (4096, 408) or raw.dtype != np.uint8 or not raw.flags.c_contiguous:
        raise SystemExit("Unexpected packed row layout")
    check_hash("repacked", raw, "8ae529665eff64cd161a9fa14c07da71946cb14d575610a1ba9c69346359a3f1")
    local = dequant_mxfp4(weight, scale)
    python = gguf.dequantize(raw, gguf.GGMLQuantizationType.MXFP4)
    cpu = np.empty((4096, 768), dtype=np.float32)
    unpack = ctypes.CDLL(str(library)).dequantize_row_mxfp4
    unpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    unpack.restype = None
    for packed, row in zip(raw, cpu, strict=True):
        unpack(packed.ctypes.data, row.ctypes.data, row.size)

    # GGML's integer lookup table collapses both signs of zero.
    for name, result in (("local", local), ("ggml C", cpu), ("gguf Python", python)):
        if result.shape != cpu.shape or result.dtype != cpu.dtype:
            raise SystemExit(f"{name}: unexpected output layout")
        print(name, result.shape, result.dtype, result.size, sha256(result).hexdigest())
        diff = result.view("u4") != local.view("u4")
        zeros = np.count_nonzero(diff & (result == 0) & (local == 0))
        numeric = np.count_nonzero(result != local)
        print("numeric mismatches", numeric, "max abs", np.abs(result - local).max())
        negative = np.count_nonzero(np.signbit(result) & (result == 0))
        print("bit mismatches", diff.sum(), "of which signed zeros", zeros, "negative zeros", negative)
        if numeric or diff.sum() != zeros:
            raise SystemExit(f"{name}: mismatch beyond signed zeros")
    if cpu.tobytes() != python.tobytes():
        raise SystemExit("ggml C and gguf Python float32 bits differ")


if __name__ == "__main__":
    _main()

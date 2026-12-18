"""Stream prompt residuals against the pinned HF dumps. Positions and entries are zero-based."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
from numpy.typing import NDArray

from tools.check_nemochonk_forward import _CASES, _WIDTH, _header, _seek
from tools.nemochonk_inventory import ROOT


def _guard(floor: int) -> None:
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if available < (floor + 1) * 1024**2 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 350_000:
        raise SystemExit("memory guard")


def _block(file: BinaryIO, count: int) -> NDArray[np.uint16]:
    return np.fromfile(file, "<u2", count * _WIDTH).reshape(count, _WIDTH)


def _float(raw: NDArray[np.uint16]) -> NDArray[np.float64]:
    return (raw.astype("<u4") << 16).view("<f4").astype(np.float64)


def _audit(case: str, folder: Path, out: TextIO, floor: int) -> NDArray[np.float64]:
    archive, n, steps, digest = _CASES[case]
    data = (ROOT / archive / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected manifest")
    manifest = json.loads(data)
    ids = manifest["prompt"]["input_ids"]
    tokens = np.asarray(ids + manifest["greedy"][:-1], dtype="<i4")
    if (folder / "tokens.bin").read_bytes() != tokens.tobytes():
        raise ValueError("unexpected inputs")
    path = folder / "residuals.bin"
    if path.stat().st_size != (n + steps - 1) * 72 * _WIDTH * 2:
        raise ValueError("unexpected residual size")
    rows = np.empty((72, n))
    name = "step-0.safetensors"
    ref = ROOT / ("reference-5g-long" if case == "long" else archive) / name
    with ref.open("rb") as src, path.open("rb") as got:
        if case == "short":
            if hashlib.file_digest(src, "sha256").hexdigest() != manifest["files"][name]["sha256"]:
                raise ValueError("short HF hash mismatch")
            src.seek(0)
        header = _header(src)
        for entry, op in enumerate(manifest["schedule"]):
            key = f"residual.{entry}"
            _seek(src, header, key, "BF16", [1, n, 3, 3072])
            sha = hashlib.sha256()
            for start in range(0, n, 32):
                _guard(floor)
                count = min(32, n - start)
                raw = _block(src, count)
                sha.update(raw)
                x = _float(raw)
                y = _float(_block(got, count))
                diff = y - x
                norm = np.linalg.norm(x, axis=1)
                if not np.isfinite(diff).all() or not norm.all():
                    raise ValueError("invalid residual")
                err = np.linalg.norm(diff, axis=1)
                rel = err / norm
                rows[entry, start : start + count] = rel
                peak = np.abs(diff).max(axis=1)
                metrics = np.column_stack((norm, np.linalg.norm(y, axis=1), err, rel, peak, peak * _WIDTH**0.5 / norm))
                for pos, values in enumerate(metrics, start):
                    print(case, entry, op, pos, ids[pos], *values, sep="\t", file=out)
            if case == "long" and sha.hexdigest() != manifest["original_dtype_shape_sha256"][0][key][2]:
                raise ValueError(f"long HF hash mismatch: {key}")
            print(case, entry, op, "p50 p95 max pos", *np.quantile(rows[entry], [0.5, 0.95, 1]), rows[entry].argmax())
    return rows


def main() -> None:
    """Write row metrics for both result directories; abort on low memory or inconsistent inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mem-floor", type=int, required=True, help="GiB to reserve plus 1 GiB headroom")
    parser.add_argument("short", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mem_floor < 5:
        parser.error("minimum floor is 5 GiB")
    _guard(args.mem_floor)
    with args.output.open("x") as out:
        print("case\tentry\top\tpos\ttoken\thf_l2\tengine_l2\terror_l2\trel_l2\tpeak_abs\tpeak_over_hf_rms", file=out)
        short = _audit("short", args.short, out, args.mem_floor)
        long = _audit("long", args.long, out, args.mem_floor)
    for q in (0.5, 0.95):
        a, b = (np.quantile(rows, q, axis=1) for rows in (short, long))
        above = (b > a) & (b >= 1.5 * a)
        starts = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
        print(q, "first 3 consecutive long >= 1.5x short:", starts[0] if starts.size else None)
    print("peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()

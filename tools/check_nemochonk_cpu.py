"""Measure CPU expert misses with a recorded Sysman card size and the current host budget."""

import argparse
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import numpy.typing as npt

from engine.host import read
from engine.memory_plan import GIB, PlanOptions, plan
from engine.models.nemochonk.memory import model_memory
from engine.models.nemochonk.tensors import read_table
from tools.check import meminfo_gib
from tools.check_nemochonk_load import swap_pages
from tools.nemochonk_dequant import dequant_mxfp4
from tools.nemochonk_readback import checkpoint_reader

Array = npt.NDArray[np.float32]


def _activation(x: Array) -> Array:
    return np.square(np.maximum(16 * np.tanh(x / 16), 0))


def _dot(stem: Path, x: Array, weight: Array) -> tuple[Array, float]:
    raw = np.fromfile(stem.with_suffix(stem.suffix + ".q"), np.int8).reshape(len(x), -1, 36)
    scale = raw[:, :, 32:].view("<f4")
    blocks = x.reshape(len(x), -1, 32)
    np.testing.assert_allclose(scale, np.abs(blocks).max(axis=2, keepdims=True) / 127, rtol=2e-7, atol=0)
    restored = raw[:, :, :32].astype(np.float32) * scale
    if not np.all(np.abs(restored - blocks) <= 0.5001 * scale):
        raise ValueError(f"bad quantization {stem}")
    ref = restored.reshape(x.shape).astype(np.float64) @ weight.astype(np.float64).T
    got = np.fromfile(stem.with_suffix(stem.suffix + ".y"), "<f4").reshape(ref.shape)
    ratio = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    if not ratio <= 1e-5:
        raise ValueError(f"{stem}: arithmetic error {ratio}")
    return got, float(ratio)


def _error(got: Array, ref: Array) -> tuple[float, float]:
    rms = np.sqrt(np.mean(np.square(ref, dtype=np.float64)))
    diff = (got - ref).astype(np.float64)
    rel = np.sqrt(np.mean(diff * diff)) / rms
    peak = np.max(np.abs(diff)) / rms
    if not (rel <= 0.035 and peak <= 0.18):
        raise ValueError(f"rel_L2={rel} peak/RMS={peak}")
    return float(rel), float(peak)


def _check(model: Path, folder: Path, layer: int, ids: list[int], inputs: Array) -> None:
    source = checkpoint_reader(model)
    for tokens in range(1, 5):
        x = inputs[:tokens]
        mix = np.zeros_like(x)
        worst = np.zeros((2, 4))
        for i, expert in enumerate(ids):
            prefix = f"layers.{layer}.experts.{expert}"
            w1, w2 = [
                dequant_mxfp4(source(f"{prefix}.{w}.weight"), source(f"{prefix}.{w}.weight_scale"))
                for w in ("w1", "w2")
            ]
            stem = folder / f"{tokens}-{i}"
            g, dot1 = _dot(stem.with_suffix(".w1"), x, w1)
            hidden = np.fromfile(stem.with_suffix(".hidden"), "<f4").reshape(g.shape)
            np.testing.assert_array_max_ulp(hidden, _activation(g), maxulp=6)
            y, dot2 = _dot(stem.with_suffix(".w2"), hidden, w2)
            got = np.fromfile(stem.with_suffix(".out"), "<f4").reshape(x.shape)
            np.testing.assert_array_equal(y, got)
            ref = _activation(x @ w1.T) @ w2.T
            mix += np.float32((i + 1) / 10) * ref
            worst[i // 2] = np.maximum(worst[i // 2], [*_error(got, ref), dot1, dot2])
        actual = np.fromfile(folder / f"{tokens}.mix", "<f4").reshape(x.shape)
        rel, peak = _error(actual, mix)
        for tier, (l2, maximum, d1, d2) in zip(("arena", "disk"), worst, strict=True):
            print(
                f"threads={folder.name} tokens={tokens} {tier} values={2 * x.size} rel_L2={l2:.7g} "
                f"peak/RMS={maximum:.7g} w1_dot={d1:.7g} w2_dot={d2:.7g}"
            )
        print(f"threads={folder.name} tokens={tokens} mixed rel_L2={rel:.7g} peak/RMS={peak:.7g}")


def _run(model: Path, out: Path, binary: Path, card: int, floor: int) -> None:
    table = read_table(model)
    available = int(meminfo_gib() * GIB)
    options = PlanOptions(cards=1, usable_vram=card, context=4096, draft=False, host_memory=available)
    mp = plan(model_memory(table, 1), options)
    tiers = mp.tiers
    if tiers is None or available - max(mp.host_bytes, 3 * GIB) < floor:
        raise RuntimeError("insufficient host memory")
    layer = min(t.layer for t in table.tensors if t.role == "text.gate")
    first = tiers.vram[0]
    disk = first + tiers.arena[0]
    ids = [first, first + 1, disk, disk + 1]
    threads, reason = read().cpu_workers()
    print(f"card_B={card} MemAvailable_B={available} floor_B={floor} threads={threads} source={reason}")
    print(
        f"plan gpu/arena/disk={sum(tiers.vram)}/{sum(tiers.arena)}/{sum(tiers.ssd)} "
        f"layer={layer} arena_ids={ids[:2]} disk_ids={ids[2:]}"
    )
    x = np.random.default_rng(342).standard_normal((4, 768), dtype=np.float32)
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    out.mkdir()
    x.tofile(out / "x")
    subprocess.run([binary, model, out, str(layer), str(first), str(disk), str(threads)], check=True)
    for n in (1, threads):
        _check(model, out / str(n), layer, ids, x)


def main() -> None:
    """Check CPU-only products and the mixed miss sum. Fail on a floor breach, I/O or numeric error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--card-bytes", type=int, required=True, help="Measured isolated Sysman total in bytes")
    parser.add_argument("--mem-floor", type=int, required=True)
    args = parser.parse_args()
    if args.mem_floor != 5 or os.environ.get("ENGINE_UNLOCKED_ARENA") != "1" or Path("/dev/dri").exists():
        raise RuntimeError("expected CPU-only container, unlocked arena and --mem-floor 5")
    stop = threading.Event()
    low = meminfo_gib()
    before = swap_pages()

    def watch() -> None:
        nonlocal low
        while not stop.wait(0.05):
            low = min(low, meminfo_gib())
            if low < args.mem_floor:
                print(f"memory floor breached: {low} GiB", flush=True)
                os._exit(1)

    guard = threading.Thread(target=watch, daemon=True)
    guard.start()
    try:
        _run(args.model, args.output, args.binary, args.card_bytes, args.mem_floor * GIB)
    finally:
        stop.set()
        guard.join()
        after = swap_pages()
        print(
            f"MemAvailable low_GiB={low:.4f} pswpin/out before={before} after={after} "
            f"delta={after[0] - before[0]}/{after[1] - before[1]}"
        )


if __name__ == "__main__":
    main()

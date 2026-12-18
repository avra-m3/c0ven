"""Capture a one-card trunk, then check two-card residency with measured capacities."""

import argparse
import os
import subprocess
from pathlib import Path

from engine.memory_plan import GIB, PlanOptions
from engine.models.nemochonk.memory import memory_plan, model_memory
from engine.models.nemochonk.placement import routing_counts
from engine.models.nemochonk.split import card_slice
from engine.models.nemochonk.tensors import read_table
from tools.check import meminfo_gib


def main() -> None:
    """Run one phase on isolated render nodes. Raise on budget, coverage or byte mismatches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--capacity", type=int, required=True, help="smallest measured Sysman total in bytes")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available host GiB")
    args = parser.parse_args()
    if len(list(Path("/dev/dri").glob("renderD*"))) != (1 if args.capture else 2):
        raise RuntimeError("isolate one GPU for capture and both for verification")
    if args.mem_floor < 5 or os.getenv("ENGINE_UNLOCKED_ARENA") != "1":
        raise RuntimeError("expected a 5 GiB or higher floor and ENGINE_UNLOCKED_ARENA=1")
    table = read_table(args.model)
    memory = model_memory(table, 2)
    available = int(meminfo_gib() * GIB)
    mp = memory_plan(
        memory, PlanOptions(cards=2, usable_vram=args.capacity, context=8704, draft=False, host_memory=available)
    )
    tiers = mp.tiers
    if tiers is None or available < mp.host_bytes + args.mem_floor * GIB:
        raise RuntimeError("insufficient host memory")
    pool = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")
    free = int((pool / "free_hugepages").read_text()) - int((pool / "resv_hugepages").read_text())
    per_piece = GIB // memory.expert_bytes
    pieces = -(-sum(tiers.arena) // per_piece)
    if not args.capture and pieces > free:
        raise RuntimeError("insufficient unreserved 1 GiB pages")
    print(f"{available=} host_plan={mp.host_bytes} {free=} {pieces=} capacity={args.capacity}", flush=True)
    counts = routing_counts()
    files: list[Path] = []
    for reverse in range(1 if args.capture else 2):
        path = args.output / ("coverage.txt" if reverse else "placement.txt")
        files.append(path)
        with path.open("x") as out:
            gpu_bytes = tiers.bytes_of(tiers.vram) // 2
            print(mp.weights_per_card, gpu_bytes, mp.arena_bytes, tiers.bytes_of(tiers.ssd), file=out)
            for layer, gpu, host, disk in zip(sorted(counts), tiers.vram, tiers.arena, tiers.ssd, strict=True):
                row = counts[layer]
                if gpu < len(row) // 2:
                    raise RuntimeError("two passes cannot cover all experts")
                if reverse:
                    # Give every first-pass miss priority, including ties broken by ID.
                    order = sorted(range(len(row)), key=lambda i: -row[i])
                    row = [0] * len(row)
                    for rank, expert in enumerate(order):
                        row[expert] = rank
                print(layer, gpu, host, disk, *row, file=out)
            for t in table.tensors:
                if not t.loaded:
                    continue
                a, b = (card_slice(t, card, 2) for card in range(2))
                if a.offset != t.offset or b.offset != t.offset + (0 if a.nbytes == t.nbytes else a.row_bytes):
                    raise ValueError(f"unsupported split offsets: {t.name}")
                print(t.name, a.rows, a.row_bytes, a.stride, file=out)
    cmd = [args.binary, args.model, files[0]]
    if args.capture:
        if args.reference.exists():
            raise FileExistsError(args.reference)
        subprocess.run([*cmd, "--reference", args.reference], check=True)
    else:
        subprocess.run([*cmd, args.reference, files[1]], check=True)


if __name__ == "__main__":
    main()

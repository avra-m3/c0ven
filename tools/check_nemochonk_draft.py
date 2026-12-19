"""Check the two-card Nano MTP load against nemochonk_draft_reference.py."""

import argparse
import os
import subprocess
from dataclasses import replace
from pathlib import Path

from engine.memory_plan import GIB, PlanOptions
from engine.models.nemochonk.memory import memory_plan, model_memory
from engine.models.nemochonk.placement import routing_profile
from engine.models.nemochonk.tensors import read_table
from tools.check import meminfo_gib


def main() -> None:
    """Run under the GPU lock. Require measured Sysman capacity, host floor and free 1 GiB pages.
    Write the placement manifest and raise on a short budget or failed native readback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--capacity", type=int, required=True, help="smaller Sysman total, bytes")
    parser.add_argument("--mem-floor", type=int, required=True, help="minimum available host GiB")
    parser.add_argument("--step", choices=("short", "long"), help="replay a target trace instead of load readback")
    parser.add_argument("--prefix", type=int, help="use the first N prompt rows and the following token")
    parser.add_argument("--context", type=int, default=8704)
    args = parser.parse_args()
    if len(list(Path("/dev/dri").glob("renderD*"))) != 2 or os.getenv("ENGINE_UNLOCKED_ARENA") != "1":
        raise RuntimeError("expected two cards and ENGINE_UNLOCKED_ARENA=1")
    available = int(meminfo_gib() * GIB)
    options = PlanOptions(cards=2, context=args.context, usable_vram=args.capacity, host_memory=available)
    text = memory_plan(model_memory(read_table(args.model), 2), replace(options, draft=False))
    table = read_table(args.model, draft=True)
    memory = model_memory(table, 2)
    mp = memory_plan(memory, options)
    tiers = mp.tiers
    if tiers is None or args.mem_floor < 5 or available < mp.host_bytes + args.mem_floor * GIB:
        raise RuntimeError("insufficient host memory")
    pool = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")
    free = int((pool / "free_hugepages").read_text()) - int((pool / "resv_hugepages").read_text())
    pieces = -(-sum(tiers.arena) // (GIB // memory.expert_bytes))
    if pieces > free:
        raise RuntimeError("insufficient unreserved 1 GiB pages")
    gpu = tiers.bytes_of(tiers.vram) // 2
    print(f"{available=} host_plan={mp.host_bytes} {free=} {pieces=} capacity={args.capacity}")
    print(f"text={text.experts_cached} target={mp.experts_cached} displaced={text.experts_cached - mp.experts_cached}")
    print(f"weights/card target={mp.weights_per_card} draft={mp.draft_per_card} target_experts={gpu}")
    print(
        f"prospective/card pages={mp.pages} reserve={mp.reserve_per_card} working={mp.working_per_card} "
        f"prompt_stage={memory.prompt_staging_per_card}",
        flush=True,
    )
    with args.manifest.open("xb") as out:
        if not args.step:
            out.write(f"{mp.weights_per_card} {gpu} {mp.arena_bytes} {tiers.bytes_of(tiers.ssd)}\n".encode())
        out.write(routing_profile(mp, table))
    cmd = [args.binary, args.model, args.manifest, "--draft", args.reference, str(mp.draft_per_card)]
    if args.step:
        cmd = [args.binary, args.model, args.reference, args.manifest.parent, args.step]
        prompt = 27 if args.step == "short" else 2338
        cmd.extend([str(prompt if args.prefix is None else args.prefix), str(args.context)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

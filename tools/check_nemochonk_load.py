"""Check loading, expert products or routed replay on a single isolated render node."""

import argparse
import hashlib
import os
import struct
import subprocess
import threading
from pathlib import Path

from engine.api.interface import CORE_RESERVE
from engine.memory_plan import GIB, MemoryPlan, PlanOptions, plan
from engine.models import safetensors_architecture
from engine.models.nemochonk.memory import model_memory
from engine.models.nemochonk.tensors import read_table
from tools.check import meminfo_gib
from tools.nemochonk_products import prepare, verify_products
from tools.nemochonk_readback import verify


def swap_pages() -> tuple[int, int]:
    """Return host-wide pages swapped in and out since boot. Propagate procfs errors."""
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return int(vm["pswpin"]), int(vm["pswpout"])


def _probe(binary: Path, phase: str) -> tuple[int, int]:
    total, free = map(int, subprocess.check_output([binary, "--probe"], text=True, timeout=30).split())
    print(f"Sysman {phase} total_B={total} free_B={free} used_B={total - free}")
    if phase == "before" and (free <= 0 or total - free > 128 * 2**20):
        raise RuntimeError("card is not idle")
    return total, free


def _resident(pid: int, pci: str) -> int:
    """Bytes charged to this child's xe clients, or zero if fdinfo lacks VRAM accounting."""
    clients: dict[str, int] = {}
    try:
        for path in Path(f"/proc/{pid}/fdinfo").iterdir():
            try:
                text = path.read_text()
            except FileNotFoundError:
                continue
            if pci not in text:
                continue
            info = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
            if "drm-client-id" in info:
                clients[info["drm-client-id"]] = sum(
                    int(v.split()[0]) * {"B": 1, "KiB": 1024, "MiB": 2**20, "GiB": 2**30}[v.split()[1]]
                    for k, v in info.items()
                    if k.startswith("drm-resident-vram") and len(v.split()) == 2
                )
    except OSError:
        return 0
    return sum(clients.values())


def _placement(binary: Path, model: Path, floor: int) -> tuple[MemoryPlan, list[tuple[int, int, int, int]], int, int]:
    if safetensors_architecture(model) != "nemochonk":
        raise ValueError("expected Nano")
    table = read_table(model)
    memory = model_memory(table, 1)
    total, free = _probe(binary, "before")
    available = int(meminfo_gib() * GIB)
    opts = PlanOptions(cards=1, usable_vram=total, context=4096, draft=False, host_memory=available)
    mp = plan(memory, opts)
    tiers = mp.tiers
    if tiers is None or available - mp.host_bytes < floor:
        raise RuntimeError("no safe three-tier plan")
    layers = sorted({t.layer for t in table.tensors if t.role == "text.gate"})
    rows = list(zip(layers, tiers.vram, tiers.arena, tiers.ssd, strict=True))
    print(f"plan MemAvailable_B={available} floor_B={floor} host_B={mp.host_bytes} arena_B={mp.arena_bytes}")
    print(f"plan card_B={total} working_including_reserve_B={mp.working_per_card} normal_reserve_B={CORE_RESERVE}")
    print(f"plan KV_state_B={mp.reserve_per_card} prompt_staging_B={mp.prompt_staging_per_card}")
    print(
        f"plan trunk_B={mp.weights_per_card} GPU_expert_B={tiers.bytes_of(tiers.vram)} "
        f"disk_B={tiers.bytes_of(tiers.ssd)}"
    )
    print("plan layer/gpu/host/disk", rows)
    return mp, rows, total, free


def _calibration(path: Path) -> list[list[int]]:
    # Layer-major 5g records: count only the short prompt, never its suffix.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "5911ef481c253a2978d11c239d4bb2d5ad5fa91006ddbbbd05c6889a8299153e":
        raise ValueError("expected the short router fixture")
    result: list[list[int]] = []
    for layer in range(28):
        counts = [0] * 512
        offset = layer * 34 * 23632 + 27 * (23632 - 80)
        for row in range(27):
            ids = struct.unpack_from("<10I", data, offset + row * 40)
            if len(set(ids)) != 10 or max(ids) >= 512:
                raise ValueError("invalid calibration IDs")
            for expert in ids:
                counts[expert] += 1
        result.append(counts)
    return result


def _run(
    binary: Path,
    model: Path,
    output: Path,
    pci: str,
    floor: int,
    *,
    products: bool,
    routed: Path | None,
    case: str,
    forward: bool,
) -> None:
    mp, rows, total, free = _placement(binary, model, floor)
    tiers = mp.tiers
    assert tiers is not None
    output.mkdir()
    cmd = [binary, model, output, pci]
    layer, gpu, host, _ = rows[0]
    if routed is not None:
        with (output / "plan").open("w") as layout:
            profile: list[list[int]] = _calibration(routed / "profile.bin") if forward else [[] for _ in rows]
            for row, counts in zip(rows, profile, strict=True):
                print(*row, *counts, file=layout)
        name = "nemochonk_forward" if forward else "nemochonk_routed"
        cmd = [binary.with_name(name), model, routed, output, Path(case), Path(pci)]
    elif products:
        prepare(output, gpu, host)
        cmd.append(Path("products"))
    if products or routed is not None:
        _, free = _probe(binary, "before")
        if int(meminfo_gib() * GIB) - mp.arena_bytes < floor + 3 * GIB:
            raise RuntimeError("not enough host memory for arena, layer staging and floor")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        assert proc.stdin is not None
        assert proc.stdout is not None
        stop = threading.Event()
        # Compare the global change with our xe client, including runtime allocations.
        # Without fdinfo, bound them by the same reserve used by the planner.
        expected = mp.weights_per_card + tiers.bytes_of(tiers.vram)

        def watch_card() -> None:
            while not stop.wait(0.05 if routed is not None else 0.5):
                try:
                    previous = _resident(proc.pid, pci)
                    _, remaining = map(int, subprocess.check_output([binary, "--probe"], text=True, timeout=5).split())
                    # An entire cache can be freed while Sysman is sampling.
                    ours = max(previous, _resident(proc.pid, pci))
                    limit = ours + 128 * 2**20 if ours or routed is not None else expected + CORE_RESERVE
                    budget = total - CORE_RESERVE if forward else expected + CORE_RESERVE
                    if free - remaining <= min(limit, budget):
                        continue
                    print(f"unexpected device use: free_B={remaining} xe_client_B={ours}, stopping load", flush=True)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(f"device monitor failed: {exc}", flush=True)
                proc.terminate()
                return

        monitor = threading.Thread(target=watch_card, daemon=True)
        monitor.start()
        try:
            if routed is None:
                print(total - CORE_RESERVE, mp.weights_per_card, mp.arena_bytes, file=proc.stdin)
                for row in rows:
                    print(*row, file=proc.stdin)
                proc.stdin.flush()
            observed = False
            for line in proc.stdout:
                print(line, end="")
                if line.strip() == "LOADED":
                    _, remaining = _probe(binary, "loaded")
                    used = free - remaining
                    print(f"Sysman delta_B={used} xe_client_B={_resident(proc.pid, pci)}")
                    if used < mp.weights_per_card + tiers.bytes_of(tiers.vram):
                        raise RuntimeError("device memory delta below planned weight payload")
                    observed = True
                    print("verify", file=proc.stdin, flush=True)
            if proc.wait() or not observed:
                raise RuntimeError(f"load verification failed: exit {proc.returncode}")
        finally:
            stop.set()
            monitor.join()
            if proc.poll() is None:
                proc.terminate()
    _probe(binary, "released")
    if routed is not None:
        return
    if products:
        verify_products(model, output, layer, gpu, host)
    else:
        verify(model, output)


def main() -> None:
    """Run the isolated load proof. Fail on a busy card, unsafe plan, memory floor breach or mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--mem-floor", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--products", action="store_true")
    mode.add_argument("--routed", type=Path, help="input.bin and calibration profile.bin for nemochonk_routed")
    mode.add_argument("--forward", type=Path, help="tokens.bin and short profile.bin for the engine replay")
    parser.add_argument("--case", choices=("short", "long", "greedy", "probe"), default="short")
    args = parser.parse_args()
    if (args.case == "probe" and not args.routed) or (args.case == "greedy" and not args.forward):
        parser.error("probe requires --routed; greedy requires --forward")
    nodes = list(Path("/dev/dri").iterdir())
    if nodes != [Path("/dev/dri") / args.node] or not nodes[0].is_char_device():
        raise RuntimeError(f"expected only {args.node}, found {nodes}")
    pci = (Path("/sys/class/drm") / args.node / "device").resolve(strict=True).name
    print(f"isolated={nodes[0]} PCI={pci} ENGINE_UNLOCKED_ARENA={os.environ.get('ENGINE_UNLOCKED_ARENA')}")
    if args.mem_floor != 5 or os.environ.get("ENGINE_UNLOCKED_ARENA") != "1":
        raise ValueError("expected --mem-floor 5 and ENGINE_UNLOCKED_ARENA=1")
    floor = args.mem_floor * GIB
    before = swap_pages()
    low = int(meminfo_gib() * GIB)
    done = threading.Event()

    def watch() -> None:
        nonlocal low
        while not done.wait(0.05):
            low = min(low, int(meminfo_gib() * GIB))
            if low < floor + (GIB // 2 if args.routed or args.forward else 0):
                print(f"MemAvailable guard at {low} B; terminating proof container", flush=True)
                print(f"pswpin/pswpout before={before} after={swap_pages()}", flush=True)
                os._exit(1)

    guard = threading.Thread(target=watch, daemon=True)
    guard.start()
    try:
        _run(
            args.binary,
            args.model,
            args.output,
            pci,
            floor,
            products=args.products,
            routed=args.routed or args.forward,
            case=args.case,
            forward=args.forward is not None,
        )
    finally:
        done.set()
        guard.join()
        after = swap_pages()
        print(f"MemAvailable low_B={low} pswpin/pswpout before={before} after={after}")
        print(f"swap pages in={after[0] - before[0]} out={after[1] - before[1]}")


if __name__ == "__main__":
    main()

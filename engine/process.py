"""The engine process: the protocol on stdin and stdout, the scheduler between (DESIGN.md, sections 1 and 2).

The front end starts it as its child. One thread reads commands, one writes events, so the loop never blocks on
I/O (vLLM's engine core does the same). The loop admits, plans and polls through the scheduler. On `SLEEP` it
drains the scheduler and gives the cards back; on `WAKE` it loads them again with a new scheduler (ADR-0032). `STATS`
is answered from the counters the core and the scheduler keep, awake or asleep. With `ENGINE_CACHE_DIR` set, the
scheduler's cost model is written there at each sleep and at exit, and the next start and wake begin from it.

    python -m engine --model /models/<file>-00001-of-00002.gguf --slots 4 --context 262144
    python -m engine --backend mock --arch <arch> --slots 4 --context 32768
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import queue
import resource
import sys
import threading
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import TextIO

import protocol
from engine import fit, host, placement
from engine.api import abi
from engine.api.interface import Engine, EngineError, EngineFacts, Image, OpenConfig
from engine.memory_plan import (
    GIB,
    MemoryPlan,
    PlanOptions,
    model_files,
    ngram_auto,
    read_working,
    working_file,
    write_working,
)
from engine.models import ModelSetup
from engine.models.select import SETUPS, source
from engine.scheduler import CheckpointRule, Scheduler, SchedulerOptions
from engine.seqstate.disk import DiskTier
from engine.timing import CostModel

log = logging.getLogger("engine")

BACKENDS = ("native", "mock", "reference")

GATHER_S = 0.002
"""After a GEN reaches an idle engine, the loop waits this long for the next command before it plans, so requests
sent together read their prompts in one plan."""

FAILED_WRITE_S = 5.0
"""How long a failed engine waits for its last lines to reach the pipe before it exits anyway."""

VMSTAT_KEYS = ("pswpout", "compact_stall")
"""What a load is checked by: pages the host swapped out, and the times an allocation stalled to compact memory
(ADR-0032)."""


def vmstat(path: Path = Path("/proc/vmstat")) -> dict[str, int]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    out: dict[str, int] = {}
    for line in lines:
        key, _, value = line.partition(" ")
        if key in VMSTAT_KEYS:
            out[key] = int(value)
    return out


class Load:
    """One open or wake, timed, with the host's swapping and compaction across it."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.before = vmstat()

    def facts(self) -> dict[str, str]:
        after = vmstat()
        out = {"load_s": f"{time.monotonic() - self.t0:.2f}"}
        for key in VMSTAT_KEYS:
            if key in self.before and key in after:
                out[key] = str(after[key] - self.before[key])
        return out


class SwapWatch:
    """The pages the host has swapped out since the first load ended. Its own thread reads `pswpout`, so the engine's
    loop only takes an int. If the first read finds no `pswpout` the thread ends and `pages` stays None. A later read
    that finds none keeps `pages` at its last value, and the next read goes on.

    path: the file in `/proc/vmstat`'s format. interval_s: seconds between reads. pages: the count, None before a read
    has found one. `stop` ends the thread."""

    def __init__(self, path: Path = Path("/proc/vmstat"), interval_s: float = 1.0) -> None:
        self.path = path
        self.interval_s = interval_s
        self.pages: int | None = None
        self._first: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="swap-watch", daemon=True)

    def poll(self) -> bool:
        """One read; False if neither this read nor any before it found `pswpout`, so this host has none."""
        now = vmstat(self.path).get("pswpout")
        if now is None:
            return self._first is not None
        if self._first is None:
            self._first = now
        self.pages = now - self._first
        return True

    def _run(self) -> None:
        while self.poll() and not self._stop.wait(self.interval_s):
            pass

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()


class State(Enum):
    AWAKE = "awake"
    DRAINING = "draining"
    """SLEEP came: no request is admitted, and the running ones end, or are cancelled at the deadline."""
    ASLEEP = "asleep"


def architecture(model: Path, hint: str | None = None, cache: Path | None = None) -> str:
    """Identify a GGUF shard or safetensors directory, index or shard. Exit on a conflicting architecture hint.
    The optional cache holds the GGUF tensor table."""
    return source(model, hint, cache).key


def model_module(arch: str) -> ModelSetup:
    """Return the setup module registered for arch. Exit on an unknown implementation key."""
    if arch not in SETUPS:
        raise SystemExit(f"architecture {arch!r} is not supported")
    return SETUPS[arch]


def make_engine(backend: str, realtime: bool = False, arch: str | None = None) -> Engine:
    """The backend's engine. arch: the model's architecture, which the reference must have records of. Exits on an
    unknown backend or an architecture the reference has no records of."""
    match backend:
        case "native":
            from engine.api.native import NativeEngine  # noqa: PLC0415

            return NativeEngine()
        case "mock":
            from engine.api.mock import MockEngine  # noqa: PLC0415

            return MockEngine(realtime=realtime)
        case "reference":
            from engine.api.reference import ReferenceEngine  # noqa: PLC0415

            try:
                return ReferenceEngine(arch=arch)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        case _:
            raise SystemExit(f"unknown backend {backend!r}")


def hugetlb_pool(wanted: bool, the_host: host.Host | None) -> int | None:
    """The reserved huge pages `--hugepages` gives the arena, bytes; None without the flag. A host with none free
    gives 0, and the arena is then in ordinary memory."""
    if not wanted:
        return None
    free = the_host.huge_pages_free if the_host is not None else None
    if not free:
        log.warning(
            "--hugepages: the host has no free reserved huge pages (vm.nr_hugepages); the arena is in ordinary memory"
        )
    return free or 0


def ngram_placement(mode: str, plan: MemoryPlan, mem_total: int | None) -> tuple[bool, int]:
    """`--ngram-ram`'s choice: whether the n-gram table goes in RAM, and the reserved huge pages it takes, bytes.
    `on` and `off` force the first and take none; `auto` is memory_plan.ngram_auto."""
    match mode:
        case "on":
            return True, 0
        case "auto":
            # A model without an n-gram table (Nano) keeps none in RAM.
            return ngram_auto(plan, mem_total) if plan.ngram_bytes else (False, 0)
        case _:
            return False, 0


def add_placement_args(p: argparse.ArgumentParser) -> None:
    """Register memory caps and prompt sizing on a server or offline planner parser."""

    p.add_argument(
        "--ram-max", type=protocol.positive_gib, help="ordinary host memory limit in GiB; spill cold experts first"
    )
    p.add_argument("--experts", type=int, help="maximum resident experts per layer; 0 caches none")
    p.add_argument("--prompt-chunk", type=int, help="prompt rows per pass, a multiple of 64; 0 uses single-token steps")
    p.add_argument("--kv-resident", type=protocol.tokens, help="resident KV tokens per slot; 0 forces full VRAM")


def add_component_args(p: argparse.ArgumentParser) -> None:
    """Register optional drafter and image encoder paths and opt-outs on a server or planner parser."""
    p.add_argument(
        "--draft-dir",
        type=Path,
        help="the drafter, a directory or a file; default: the one the model finds beside the model file",
    )
    p.add_argument("--no-draft", action="store_true", help="decode without the draft layer")
    p.add_argument(
        "--vision",
        type=Path,
        help="image encoder: a matching mmproj file or indexed checkpoint; overrides discovery",
    )
    p.add_argument("--no-vision", action="store_true", help="read no images")


def component_paths(
    setup: ModelSetup, model: Path | None, cards: int, args: argparse.Namespace, table_cache: Path | None = None
) -> tuple[Path | None, Path | None]:
    """Return the drafter and vision paths selected by add_component_args for model, or neither without a model.
    Disable flags skip discovery even with explicit paths. Otherwise pass cards and table_cache to the model's
    drafter lookup. Serial prompts disable vision discovery.
    Check both selected paths exist. A bad file or directory raises ValueError or OSError."""
    if model is None:
        return None, None
    draft = None if args.no_draft else args.draft_dir or setup.draft_dir(model, table_cache, cards=cards)
    serial = getattr(args, "prompt_chunk", None) == 0
    if serial and args.vision and not args.no_vision:
        raise ValueError("--vision requires a positive prompt chunk")
    vision = None if args.no_vision or serial else args.vision or setup.vision_file(model)
    for component in (draft, vision):
        if component is not None:
            component.stat()
    return draft, vision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m engine", description=(__doc__ or "").splitlines()[0])
    p.add_argument("--backend", choices=BACKENDS, default="native")
    p.add_argument("--model", type=Path, help="GGUF shard or indexed safetensors checkpoint for the native backend")
    p.add_argument("--arch", help="the architecture, when there is no model file (mock, reference)")
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--context", type=int, default=0, help="tokens per slot; default: the model file's context length")
    p.add_argument(
        "--checkpoints",
        type=int,
        default=8,
        help="slot checkpoints in pinned host memory, each a slot's running state; 0: none, every prompt is read whole",
    )
    p.add_argument(
        "--kv-disk",
        type=Path,
        help="a folder on a fast drive for the disk tier: a checkpoint the KV pool or the checkpoint pool has no room"
        " for is written there instead of dropped, and a prompt that starts with one reads it back; it is kept"
        " across restarts. Default: none",
    )
    p.add_argument(
        "--kv-disk-gib",
        type=float,
        default=64.0,
        help="GiB the disk tier's folder holds at most; the checkpoints used longest ago go first",
    )
    p.add_argument(
        "--kv-tokens",
        type=protocol.tokens,
        default=0,
        help="the KV pool the slots share, in tokens (512k = 524,288), at least --context; default: slots x context",
    )
    p.add_argument(
        "--ngram-ram",
        choices=("auto", "on", "off"),
        default="auto",
        help="the n-gram table in RAM; auto: when the host has room for it beside the plan, with"
        " half of its memory, at least 8 GiB, left free; with --hugepages, the reserved huge pages the arena leaves"
        " count as room and need no margin, and when the table does not fit, its row cache fills them",
    )
    p.add_argument(
        "--hugepages",
        action="store_true",
        help="use the host's reserved huge pages (vm.nr_hugepages) in order: expert arena, n-gram table or cache, "
        "streamed KV and checkpoints; the arena can yield space to a required KV slab",
    )
    p.add_argument(
        "--card-memory",
        type=float,
        help="GiB of each card the engine may use at most, for a card that also drives a display or that another"
        " program uses; the core leaves the rest free. Default: all reported memory on each card",
    )
    p.add_argument("--table-cache", type=Path, help="a directory that keeps the model's tensor table between starts")
    p.add_argument(
        "--swapout-limit-mib",
        type=float,
        help="fail a load or wake that makes the host swap out more than this (ERR -); default: report it only",
    )
    p.add_argument("--deterministic", action="store_true", help="ADR-0016's switches, for level-6 tests")
    p.add_argument("--fixed-work", action="store_true", help="freeze timing choices for single-request speed checks")
    add_component_args(p)
    add_placement_args(p)
    p.add_argument("--prompt-budget-ms", type=float, default=SchedulerOptions().prompt_budget_ms)
    p.add_argument("--decode-share", type=float, default=SchedulerOptions().decode_share)
    p.add_argument("--chunk-rows", type=int, default=SchedulerOptions().chunk_rows)
    p.add_argument("--realtime", action="store_true", help="the mock sleeps for the step times it reports")
    p.add_argument("--log-level", default="WARNING")
    args = p.parse_args(argv)
    if args.backend == "native" and args.model is None:
        p.error("the native backend needs --model")
    if args.model is None and args.arch is None:
        p.error("give --model or --arch")
    if not (math.isfinite(args.kv_disk_gib) and args.kv_disk_gib > 0):
        p.error("--kv-disk-gib must be a positive number")
    if args.card_memory is not None and not 1 <= args.card_memory * GIB < 1 << 64:
        p.error("--card-memory must be positive and fit in uint64 bytes")
    if args.experts is not None and not 0 <= args.experts < 1 << 31:
        p.error("--experts must be a nonnegative int32")
    return args


type _Command = protocol.Command | placement.Prepared | protocol.Placement


def _reader(stream: TextIO, commands: queue.Queue[_Command], controller: placement.Controller | None = None) -> None:
    """A line that does not parse is the front end's bug, not a request's: it is logged and skipped."""

    def size(control: placement.Controller, request: protocol.Reshard) -> None:
        commands.put(control.prepare(request))

    planning: threading.Thread | None = None
    exiting = False
    for line in stream:
        if not line.strip():
            continue
        try:
            command = protocol.parse_command(line)
            # Only control commands must stay behind sizing. Let GEN, STOP and STATS
            # through until the scheduler reaches the prepared change.
            if planning is not None and isinstance(
                command, (protocol.Sleep, protocol.Wake, protocol.Reshard, protocol.Quit)
            ):
                planning.join()
                planning = None
            if controller is not None and isinstance(command, protocol.Reshard):
                try:
                    planning = threading.Thread(target=size, args=(controller, command), name="gpu-plan", daemon=True)
                    planning.start()
                except RuntimeError, MemoryError:
                    planning = None
                    commands.put(protocol.Placement("failed", {"error": "cannot start GPU planner"}))
            else:
                commands.put(command)
            if isinstance(command, protocol.Sleep) and command.exit_after:
                exiting = True  # Still accept STOP, but EOF must not cut the drain short.
        except protocol.ProtocolError as exc:
            log.error("bad command: %s", exc)
    if planning is not None:
        planning.join()
    if not exiting:
        commands.put(protocol.Quit())


def read_image(img: protocol.Img, layout: protocol.ImageLayout = protocol.IMAGE_LAYOUT) -> Image:
    """Read IMG's file as `layout` patches. Raise ValueError if frame count or byte size disagrees."""
    if img.frames not in (1, 2):
        raise ValueError(f"an image has 1 frame or 2, not {img.frames}")
    size = img.grid_h * img.grid_w * img.frames * layout.patch_bytes
    with Path(img.path).open("rb") as f:
        pixels = f.read(size + 1)
    if len(pixels) != size:
        raise ValueError(f"{img.path} holds {len(pixels)} bytes, not {size}")
    image = Image(img.first, img.grid_h, img.grid_w, pixels, img.frames, layout)
    image.check()
    return image


def _writer(stream: TextIO, events: queue.Queue[protocol.Event | None]) -> None:
    while (event := events.get()) is not None:
        stream.write(event.encode() + "\n")
        if events.empty():
            stream.flush()
    stream.flush()


def read_cost(file: Path | None) -> CostModel | None:
    """The cost model kept in `file`, or None if there is none to use."""
    if file is None:
        return None
    try:
        cost = CostModel.from_dict(json.loads(file.read_text()))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.info("the cost model in %s is not used: %s", file, exc)
        return None
    log.info("cost model from %s: %.2f ms a row, %.1f ms a chunk", file, cost.row_ms, cost.chunk_ms)
    return cost


def write_cost(file: Path | None, cost: CostModel) -> None:
    """The cost model to `file`, replaced whole. A failure is logged only."""
    if file is None:
        return
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cost.to_dict()) + "\n")
        tmp.replace(file)
    except OSError as exc:
        log.warning("the cost model was not written to %s: %s", file, exc)


def serve(
    engine: Engine,
    config: OpenConfig,
    *,
    rule: CheckpointRule,
    options: SchedulerOptions,
    stdin: TextIO,
    stdout: TextIO,
    info: Callable[[], dict[str, str]] = dict,
    swapout_limit_mib: float | None = None,
    fit_report: Callable[[EngineFacts], tuple[list[fit.Row], list[str]]] | None = None,
    cost_file: Path | None = None,
    swap_watch: SwapWatch | None = None,
    disk: Callable[[EngineFacts], DiskTier] | None = None,
    check_loaded: Callable[[EngineFacts], str | None] | None = None,
    controller: placement.Controller | None = None,
) -> int:
    """`disk` makes the disk tier for the loaded engine; it outlives each sleep's scheduler."""
    if config.fixed_work:
        cost_file = None
        options = dataclasses.replace(options, fixed_work=True)
    swap_watch = swap_watch or SwapWatch()
    events: queue.Queue[protocol.Event | None] = queue.Queue()
    commands: queue.Queue[_Command] = queue.Queue()
    writer = threading.Thread(target=_writer, args=(stdout, events), name="protocol-writer", daemon=True)
    writer.start()

    def load_info(facts: EngineFacts, load: Load) -> protocol.Info:
        """Prepare INFO or reject a load past the swap-out or fallback limit."""
        measured = load.facts()
        pages = int(measured.get("pswpout", "0"))
        if swapout_limit_mib is not None and pages * 4096 > swapout_limit_mib * 2**20:
            raise RuntimeError(
                f"the host swapped out {pages * 4096 / 2**20:.0f} MiB while loading, over {swapout_limit_mib:g}"
            )
        if check_loaded is not None and (reason := check_loaded(facts)) is not None:
            raise RuntimeError(reason)
        rows, notes = fit_report(facts) if fit_report is not None else ([], [])
        if rows:
            fit.write(rows, notes)
        layout = facts.image_layout or config.image_layout
        facts_info = {
            "version": facts.version,
            "cards": str(facts.cards),
            "slots": str(facts.slots),
            "max_context": str(facts.max_context),
            "pages": str(facts.pages),
            "checkpoints": str(facts.checkpoints),
            "experts_cached": str(facts.experts_cached),
            "pid": str(os.getpid()),
            "timing_fd": str(facts.timing_fd),
            "image_tokens_max": str(facts.image_tokens_max),
            "image_patch_side": str(layout.side),
            "image_merge": str(layout.merge),
            **measured,
            **info(),
            **fit.info(rows),
        }
        if controller is not None:
            controller.active = facts
            facts_info["placement"] = json.dumps(controller.current(facts), separators=(",", ":"))
            facts_info["visible_gpus"] = json.dumps(controller.inventory.visible(), separators=(",", ":"))
        return protocol.Info(facts_info)

    load = Load()
    try:
        facts = engine.open(config)
    except EngineError as exc:
        events.put(protocol.Error(None, f"open failed: {exc}"))
        events.put(None)
        writer.join()
        return 1
    scheduler: Scheduler | None = None
    images: dict[int, list[Image]] = {}
    """Each request's images from its IMG lines, until its GEN."""
    bad_images: dict[int, str] = {}
    state = State.AWAKE
    sleep_t0 = 0.0
    deadline = 0.0
    cancelled = False
    wake_after = False
    exit_after = False
    status = 0
    try:
        initial_info = load_info(facts, load)
        tier = disk(facts) if disk is not None else None
        scheduler = Scheduler(engine, facts, options, rule, cost=read_cost(cost_file), disk=tier)
        swap_watch.start()
        reader = threading.Thread(
            target=_reader, args=(stdin, commands, controller), name="protocol-reader", daemon=True
        )
        reader.start()
        events.put(initial_info)
        events.put(protocol.Ready(facts.max_context, facts.slots))
        while True:
            idle_wait = scheduler.idle and not (state is State.AWAKE and scheduler.can_write_ahead)
            try:
                command = commands.get(timeout=0.5) if idle_wait else commands.get_nowait()
            except queue.Empty:
                command = None
            quit_now = False
            wake_now = False
            gather = scheduler.idle
            while command is not None:
                match command:
                    case protocol.Img(rid=rid):
                        try:
                            layout = facts.image_layout or config.image_layout
                            images.setdefault(rid, []).append(read_image(command, layout))
                        except (OSError, ValueError) as exc:
                            bad_images.setdefault(rid, f"image {len(images.get(rid, []))}: {exc}")
                    case protocol.Gen(rid=rid) if state is not State.AWAKE:
                        images.pop(rid, None)
                        bad_images.pop(rid, None)
                        why = "asleep" if state is State.ASLEEP else "going to sleep"
                        events.put(protocol.Error(rid, f"the engine is {why}"))
                    case protocol.Gen(rid=rid):
                        ims = tuple(images.pop(rid, ()))
                        if (problem := bad_images.pop(rid, None)) is not None:
                            events.put(protocol.Error(rid, problem))
                        else:
                            for e in scheduler.add(command, images=ims):
                                events.put(e)
                    case protocol.Stop(rid=rid):
                        for e in scheduler.cancel(rid):
                            events.put(e)
                    case protocol.Stats():
                        report = scheduler.report()
                        # Major faults: pages read back from swap or from a file, an unlocked arena's among them.
                        report["major_faults"] = str(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
                        if swap_watch.pages is not None:
                            report["swapped_out_pages"] = str(swap_watch.pages)
                        events.put(protocol.StatsReport(report))
                    case protocol.Placement():
                        events.put(command)
                    case protocol.Reshard():
                        events.put(protocol.Placement("failed", {"error": "GPU control is not available"}))
                    case placement.Prepared():
                        if state is not State.AWAKE or controller is None:
                            events.put(protocol.Placement("failed", {"error": "GPU control is not available"}))
                        else:
                            controller.change(scheduler, command, events.put)
                            if scheduler.facts is not facts:
                                facts, tier = scheduler.facts, scheduler.disk
                                # Startup timings and fit checks are keyed by the original placement only.
                                cost_file = fit_report = check_loaded = None
                    case protocol.Sleep(drain_ms=drain_ms) if state is State.AWAKE:
                        state, sleep_t0, cancelled, wake_after = State.DRAINING, time.monotonic(), False, False
                        exit_after = command.exit_after
                        deadline = sleep_t0 + drain_ms / 1e3
                        for e in scheduler.refuse_waiting("the engine is going to sleep"):
                            events.put(e)
                    case protocol.Sleep():
                        if command.exit_after:
                            exit_after = True
                            if state is State.ASLEEP:
                                sleep_t0 = time.monotonic()
                                quit_now = True
                        elif state is State.ASLEEP:
                            events.put(protocol.Asleep(0.0))
                    case protocol.Wake():
                        match state:
                            case State.ASLEEP:
                                wake_now = True
                            case State.DRAINING:
                                wake_after = True
                            case State.AWAKE:
                                events.put(protocol.Ready(facts.max_context, facts.slots))
                    case protocol.Quit():
                        quit_now = True
                        exit_after = False
                wait = gather and isinstance(command, protocol.Gen)
                try:
                    command = commands.get(timeout=GATHER_S) if wait else commands.get_nowait()
                except queue.Empty:
                    command = None
            if quit_now:
                if state is not State.ASLEEP:  # draining for a sleep, the cards are still up
                    write_all(scheduler)
                break
            if state is State.DRAINING:
                if not scheduler.idle and not cancelled and time.monotonic() >= deadline:
                    cancelled = True
                    for rid in list(scheduler.by_rid):
                        for e in scheduler.cancel(rid):
                            events.put(e)
                if scheduler.idle:
                    write_all(scheduler)
                    if exit_after:
                        break
                    engine.sleep()
                    write_cost(cost_file, scheduler.cost)
                    state = State.ASLEEP
                    events.put(protocol.Asleep((time.monotonic() - sleep_t0) * 1e3))
                    wake_now = wake_after
            if wake_now:
                load = Load()
                facts = engine.wake()
                # Check the retained disk tier against the new facts before publishing READY.
                scheduler = Scheduler(engine, facts, options, rule, cost=read_cost(cost_file), disk=tier)
                events.put(load_info(facts, load))
                events.put(protocol.Ready(facts.max_context, facts.slots))
                state = State.AWAKE
            if not scheduler.idle:
                for e in scheduler.tick(0.002):
                    events.put(e)
            elif state is State.AWAKE and commands.empty():
                scheduler.write_ahead()  # one checkpoint at a time, so a request that comes waits for one at most
    except Exception as exc:  # every failure ends the process with ERR -, so the front end restarts it
        log.exception("engine failed")
        events.put(protocol.Error(None, str(exc)))
        status = 1
    finally:
        swap_watch.stop()
        if scheduler is not None and state is not State.ASLEEP:  # asleep, it was written at the sleep
            write_cost(cost_file, scheduler.cost)
        # A stuck queue never finishes, and closing would wait on it. The process is ending, so the kernel frees the
        # cards.
        if engine.queue_stuck():
            if not status:
                events.put(protocol.Error(None, "cannot close: a queue is stuck"))
                status = 1
        else:
            try:
                engine.close()
            except EngineError as exc:
                log.exception("close failed")
                if not status:
                    events.put(protocol.Error(None, f"close failed: {exc}"))
                    status = 1
        if exit_after and not status:
            events.put(protocol.Asleep((time.monotonic() - sleep_t0) * 1e3))
        events.put(None)
        writer.join(FAILED_WRITE_S if status else None)
    return status


def card_memory(reported: list[int], limit_gib: float | None) -> int | None:
    """The smallest reported card in bytes, capped at limit_gib. None: no cards read and no limit set."""
    limit = round(limit_gib * GIB) if limit_gib is not None else None
    sizes = [*reported, *([limit] if limit is not None else [])]
    return min(sizes) if sizes else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    native = args.backend == "native"
    # Only the native backend reads the host and the cards; the mock and the reference plan for the test machine with
    # no host limit.
    the_host = host.read() if native else None
    cards: list[host.Card] = []
    if native:
        from engine.api.native import cards as read_cards  # noqa: PLC0415

        try:
            cards = [host.slot_link(c) for c in read_cards()]
        except EngineError as exc:
            print(protocol.Error(None, f"cards: {exc}").encode(), flush=True)
            return 1
    if len(cards) > abi.MAX_CARDS:
        print(protocol.Error(None, abi.too_many_cards_error(len(cards))).encode(), flush=True)
        return 1
    arch = args.arch if args.model is None else architecture(args.model, args.arch, args.table_cache)
    model = model_module(arch)
    card_size = card_memory([c.memory for c in cards], args.card_memory)
    if card_size is None and not native:
        from engine.api.mock import CARD_MEMORY  # noqa: PLC0415

        card_size = CARD_MEMORY
    limit_bytes = round(args.card_memory * GIB) if args.card_memory is not None else None
    per_card_vram = tuple(min(c.memory, limit_bytes) if limit_bytes is not None else c.memory for c in cards)
    inventory = None
    original = None
    restart = os.environ.pop(protocol.RESTART_GPUS, None)
    try:
        if not native and args.backend == "mock" and os.environ.get("ENGINE_GPUS"):
            # The mock uses explicit, simulated devices for exercising the control protocol.
            cards = [host.Card("mock", f"0000:{i:02x}:00.0", card_size or 0, 0, 0, 0, -1, -1, -1) for i in range(1, 9)]
        if cards and (all(c.pci for c in cards) or "ENGINE_GPUS" in os.environ or "ENGINE_GPU_LIMITS" in os.environ):
            inventory = placement.Inventory.read(cards, args.card_memory)
            target = inventory.initial()
            if restart is not None:
                original = len(target.devices)
                saved = protocol.parse_command(restart)
                if not isinstance(saved, protocol.Reshard):
                    raise ValueError("invalid GPU restart target")
                target = saved
            cards, per_card_vram = inventory.select(target)
            card_size = min(per_card_vram)
        elif restart is not None:
            raise ValueError("cannot restore the active cards without a PCI inventory")
        devices = placement.members(cards, per_card_vram, original=original) if inventory else ()
    except ValueError as exc:
        print(protocol.Error(None, f"cards: {exc}").encode(), flush=True)
        return 1
    options = PlanOptions(
        cards=len(cards) or 2,
        usable_vram=card_size,
        card_vram=per_card_vram,
        experts_per_layer=args.experts,
        prompt_chunk=args.prompt_chunk,
        kv_resident=args.kv_resident,
        vm_blocks=tuple(c.vm_block_bytes or 2 * 2**20 for c in cards),
        slots=args.slots,
        context=args.context,
        checkpoints=args.checkpoints,
        kv_tokens=args.kv_tokens,
        host_memory=the_host.memory_limit if the_host is not None else None,
        arena_memlock=the_host.memlock if the_host and not os.environ.get("ENGINE_UNLOCKED_ARENA") else None,
        ram_max=round(args.ram_max * GIB) if args.ram_max is not None else None,
        hugetlb_pool=hugetlb_pool(args.hugepages and native, the_host),
    ).placed(devices=devices)
    if the_host is not None and the_host.huge_page_size:
        options = dataclasses.replace(options, huge_page=the_host.huge_page_size)
    try:
        draft, vision = component_paths(model, args.model if native else None, options.cards, args, args.table_cache)
    except (OSError, ValueError) as exc:
        print(protocol.Error(None, f"model files: {exc}").encode(), flush=True)
        return 1
    workers: dict[str, int] = {}
    if the_host is not None:
        n, source = the_host.cpu_workers()
        workers["cpu_workers"] = n
        log.info("CPU workers: %d, bounded by %s (ENGINE_CPU_WORKERS overrides)", n, source)
    options = dataclasses.replace(options, vision=vision or False)
    # The core's working memory from an earlier load with the same options, in place of the estimate. It is kept
    # beside the draft layer's cache.
    working: Path | None = None
    cost: Path | None = None
    if native and (cache := cache_dir()) and args.model is not None:
        try:
            working = working_file(
                Path(cache), args.model, options, f"draft={draft} vision={vision} deterministic={args.deterministic}"
            )
        except (OSError, ValueError) as exc:
            print(protocol.Error(None, f"model files: {exc}").encode(), flush=True)
            return 1
        # The scheduler's cost model, under the same key: its times follow the model file, the engine and the options.
        cost = working.with_name(f"cost-{working.name.removeprefix('working-')}")
        if (kept := read_working(working)) is not None:
            options = dataclasses.replace(options, working_per_card=kept)
    mem_total = the_host.mem_total if the_host is not None else None
    try:
        if native and options.hugetlb_pool:
            probe_opts = dataclasses.replace(options, host_memory=None, ram_max=None)
            _, probe_plan = model.open_config(
                args.model, probe_opts, args.deterministic, draft, args.table_cache, **workers
            )
            # Keep any host allowance the model adds for the selected image encoder.
            probe_opts = dataclasses.replace(
                probe_plan.options, host_memory=options.host_memory, ram_max=options.ram_max
            )
            probe_plan = dataclasses.replace(probe_plan, options=probe_opts)
            in_ram, ngram_huge = ngram_placement(args.ngram_ram, probe_plan, mem_total)
            budget = dataclasses.replace(
                probe_plan,
                options=dataclasses.replace(probe_opts, ngram_in_ram=in_ram, ngram_hugetlb=ngram_huge),
            ).host_page_budget()
            options = dataclasses.replace(
                options,
                ngram_in_ram=in_ram,
                ngram_hugetlb=ngram_huge,
                kv_hugetlb=budget.kv,
                checkpoint_hugetlb=budget.checkpoints,
            )
            config, plan = model.open_config(
                args.model, options, args.deterministic, draft, args.table_cache, **workers
            )
        else:
            config, plan = model.open_config(
                args.model if native else None, options, args.deterministic, draft, args.table_cache, **workers
            )
            in_ram, ngram_huge = ngram_placement(args.ngram_ram, plan, mem_total) if native else (False, 0)
            if in_ram or ngram_huge:
                options = dataclasses.replace(options, ngram_in_ram=in_ram, ngram_hugetlb=ngram_huge)
                config, plan = model.open_config(
                    args.model, options, args.deterministic, draft, args.table_cache, **workers
                )
    except (OSError, ValueError) as exc:
        print(protocol.Error(None, f"memory plan: {exc}").encode(), flush=True)
        return 1
    if options.hugetlb_pool is not None:
        if (short := plan.arena_bytes - plan.arena_reserved_bytes) > 0:
            log.warning(
                "--hugepages: the reserved huge pages hold %.1f of the arena's %.1f GiB; the other %.1f GiB is in"
                " ordinary memory. Raise vm.nr_hugepages to hold it all",
                plan.arena_reserved_bytes / GIB,
                plan.arena_bytes / GIB,
                short / GIB,
            )
        if options.ngram_hugetlb:
            log.info(
                "--hugepages: %.1f GiB of reserved huge pages for the n-gram %s, after %.1f GiB kept for the arena",
                options.ngram_hugetlb / GIB,
                "table" if options.ngram_in_ram else f"cache, {plan.ngram_cache_rows:,} rows",
                plan.arena_hugetlb_claim / GIB,
            )
        if options.kv_hugetlb:
            log.info(
                "--hugepages: %.2f GiB of reserved huge pages budgeted for streamed KV (%.2f GiB payload)",
                options.kv_hugetlb / GIB,
                plan.kv_reserved_bytes / GIB,
            )
        if options.checkpoint_hugetlb:
            log.info(
                "--hugepages: %.2f GiB of reserved huge pages budgeted for checkpoints (%.2f GiB payload)",
                options.checkpoint_hugetlb / GIB,
                plan.checkpoint_reserved_bytes / GIB,
            )

    def check_hugetlb_fallback(facts: EngineFacts) -> str | None:
        fell_back = 0
        if plan.tiers is not None:
            short = plan.arena_reserved_bytes - plan.arena_payload(facts.arena_huge_bytes)
            if short > 0:
                log.warning("--hugepages: %.2f GiB of arena payload fell back to ordinary memory", short / GIB)
                fell_back += short
        if config.kv_hugetlb > 0 and facts.kv_huge_bytes == 0:
            log.warning(
                "--hugepages: streamed KV fell back from reserved huge pages to ordinary pinned host memory (%.2f GiB)",
                plan.kv_reserved_bytes / GIB,
            )
            fell_back += plan.kv_reserved_bytes
        if config.checkpoint_hugetlb > 0 and facts.checkpoint_huge_bytes == 0:
            log.warning(
                "--hugepages: checkpoints fell back from reserved huge pages to ordinary pinned host memory (%.2f GiB)",
                plan.checkpoint_reserved_bytes / GIB,
            )
            fell_back += plan.checkpoint_reserved_bytes - plan.checkpoint_staging_bytes
        limit = plan.ordinary_host_limit
        if fell_back > 0 and limit is not None and plan.host_bytes + fell_back > limit:
            return (
                f"huge-page fallback pushed ordinary host memory to {(plan.host_bytes + fell_back) / GIB:.1f} GiB, "
                f"over the {limit / GIB:.1f} GiB limit"
            )
        return None

    if args.fixed_work:
        config = dataclasses.replace(config, fixed_work=True)
    if limit_bytes is not None:
        config = dataclasses.replace(config, card_memory_bytes=limit_bytes)
    if vision is not None:
        config = dataclasses.replace(config, vision_path=str(vision))
    if plan.tiers is not None:
        log.info(
            "placement bytes: card=%d host_limit=%s host_plan=%d experts device=%d arena=%d disk=%d",
            plan.usable_vram,
            options.host_memory,
            plan.host_bytes,
            plan.tiers.bytes_of(plan.tiers.vram),
            plan.arena_bytes,
            plan.tiers.bytes_of(plan.tiers.ssd),
        )
    sched = SchedulerOptions(
        prompt_budget_ms=args.prompt_budget_ms, decode_share=args.decode_share, chunk_rows=args.chunk_rows
    )
    rule: CheckpointRule = model.checkpoint_rule(args.model if native else None, args.table_cache)
    engine = make_engine(args.backend, args.realtime, arch)
    controller = None
    if inventory is not None and config.replan is not None:
        config = dataclasses.replace(config, ranks=placement.bind(cards, plan))
        controller = placement.Controller(inventory, options, config, plan, native, startup_cards=original)
    status = serve(
        engine,
        config,
        rule=rule,
        options=sched,
        stdin=sys.stdin,
        stdout=sys.stdout,
        info=lambda: {
            "backend": args.backend,
            "arch": arch,
            "experts_planned": str((controller.plan if controller else plan).experts_per_layer),
        },
        swapout_limit_mib=args.swapout_limit_mib,
        fit_report=(lambda facts: report(the_host, cards, plan, config.cpu_workers, facts, working=working))
        if the_host is not None
        else None,
        cost_file=cost,
        disk=(
            (
                lambda facts: DiskTier(
                    args.kv_disk,
                    disk_identity(args.model if native else None, facts, shard_paths=config.shard_paths),
                    round(args.kv_disk_gib * GIB),
                    facts=facts,
                )
            )
            if args.kv_disk is not None
            else None
        ),
        check_loaded=check_hugetlb_fallback if native else None,
        controller=controller,
    )
    # A stuck queue makes the driver's teardown at a normal exit wait forever, so the process skips it. serve has
    # flushed the protocol's lines by now. Otherwise the process exits normally: the teardown stops the driver's loop on
    # each card's copy engine, and a process that ends with one running can leave that copy engine unable to run new
    # work, so the next start hangs on its first copy
    # (docs/measurements/MEASUREMENTS.md#2026-11-06-copy-engine-stuck-after-exit).
    if engine.queue_stuck():
        os._exit(status)
    return status


def write_all(scheduler: Scheduler) -> None:
    """Before a sleep or an exit, which drop the checkpoints: every one not on disk yet goes there."""
    t0 = time.monotonic()
    if n := scheduler.write_all():
        log.info("disk tier: %d checkpoints written in %.1f s", n, time.monotonic() - t0)


def disk_identity(model: Path | None, facts: EngineFacts, *, shard_paths: tuple[str, ...] = ()) -> str:
    """The disk tier's subfolder for a model, engine version, card layout and context length.
    Include the opened shard_paths: a separate MTP checkpoint can contribute KV too.
    With no model, only the engine facts name it. Raise ValueError for an invalid index or shard name,
    OSError if a file cannot be read."""
    layout = f"{facts.version}-{facts.cards}-{facts.max_context}-{facts.checkpoint_layout:x}"
    if model is None:
        return layout
    files = model_files(model)
    stamps: dict[Path, str] = {}
    for path in (*files, *map(Path, shard_paths)):
        resolved = path.resolve()
        if resolved in stamps:
            continue
        st = resolved.stat()
        # Replacing a shard can preserve both size and modification time.
        stamps[resolved] = f"{resolved}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}|{st.st_ctime_ns}"
    key = "|".join([*stamps.values(), layout])
    return f"{files[0].stem}-{hashlib.blake2b(key.encode(), digest_size=8).hexdigest()}"


def cache_dir() -> str | None:
    """`ENGINE_CACHE_DIR`, or `ENGINE_MTP_CACHE_DIR` (its old name) while that is unset, as the core reads them."""
    if d := os.environ.get("ENGINE_CACHE_DIR"):
        return d
    if d := os.environ.get("ENGINE_MTP_CACHE_DIR"):
        log.warning("ENGINE_MTP_CACHE_DIR is the old name of ENGINE_CACHE_DIR")
        return d
    return None


def report(
    the_host: host.Host,
    cards: list[host.Card],
    plan: MemoryPlan,
    workers: int,
    facts: EngineFacts,
    *,
    working: Path | None = None,
) -> tuple[list[fit.Row], list[str]]:
    """The fit report after a load: the cards, the host and the CPU, with the core's figures. The core's working
    memory per card for uniform plans is kept in `working` for the next start's plan."""
    working_core = plan.working_from(min(facts.expert_budget)) if facts.expert_budget and not plan.grouped else None
    if working is not None and working_core is not None and working_core > 0:
        write_working(working, working_core)
    rows = (
        fit.card_rows(cards, plan, facts.experts_cached, working_core, experts_floor=facts.experts_floor)
        + fit.host_rows(the_host, plan, facts.host_pinned, fit.rss())
        + fit.cpu_rows(the_host, workers, facts.host_read_bytes_per_s)
        + fit.storage_rows(plan, facts)
        + fit.tier_rows(plan, facts.experts_cached, fit.anon_huge_pages() if plan.tiers is not None else None)
    )
    comparable = facts.experts_floor if facts.experts_floor is not None else facts.experts_cached
    notes = (
        fit.card_notes(plan, comparable, working_core)
        + fit.notes(the_host, bool(os.environ.get("ENGINE_UNLOCKED_ARENA")))
        + fit.storage_notes(facts, plan)
    )
    return rows, notes

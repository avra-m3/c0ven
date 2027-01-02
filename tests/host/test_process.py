"""The engine process over its pipe, with the mock behind it."""

from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TextIO, cast

import pytest

import protocol
from engine import fit, process
from engine.api.interface import EngineError, EngineFacts, ErrorCode, StepPlan
from engine.api.mock import MockEngine
from engine.api.reference import ReferenceEngine
from engine.process import SwapWatch, architecture, cache_dir, make_engine, model_module, read_cost, serve
from engine.scheduler import SchedulerOptions, every_16k
from engine.seqstate.disk import DiskTier
from engine.timing import CostModel
from tests.helpers import open_config, plan_options, write_gguf


def run_engine(lines: list[str], *args: str) -> list[protocol.Event]:
    """Send the lines, read until each request has ended, then QUIT. (QUIT, or the pipe closing, ends the engine at
    once, as when the front end goes away.)"""
    argv = [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", *args]
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdin is not None
    assert p.stdout is not None
    for line in lines:
        p.stdin.write(line + "\n")
    p.stdin.flush()
    events: list[protocol.Event] = []
    ended = 0
    while ended < len(lines):
        line = p.stdout.readline()
        assert line, "the engine closed its output"
        events.append(protocol.parse_event(line))
        ended += isinstance(events[-1], (protocol.Done, protocol.Error))
    p.stdin.write("QUIT\n")
    p.stdin.close()
    assert p.wait(timeout=30) == 0
    return events


def test_info_ready_and_requests():
    events = run_engine(
        [protocol.Gen(1, 3, (1, 2, 3)).encode(), protocol.Gen(2, 2, (4, 5)).encode()],
        "--slots",
        "2",
        "--context",
        "1024",
    )
    assert isinstance(events[0], protocol.Info)
    assert events[0].facts["slots"] == "2"
    assert events[1] == protocol.Ready(1024, 2)
    done = {e.rid: e for e in events if isinstance(e, protocol.Done)}
    assert sorted(done) == [1, 2]
    tokens = {
        rid: [t for e in events if isinstance(e, protocol.Tokens) and e.rid == rid for t in e.ids] for rid in done
    }
    assert [len(tokens[1]), len(tokens[2])] == [done[1].generated, done[2].generated]
    assert all(d.generated <= 3 for d in done.values())


def test_a_request_too_long_is_refused_and_others_go_on():
    events = run_engine([protocol.Gen(1, 5000, (1,)).encode(), protocol.Gen(2, 1, (7,)).encode()], "--context", "512")
    assert protocol.Error(1, "prompt (1) plus max_new (5000) exceeds the context (512)") in events
    assert any(isinstance(e, protocol.Done) and e.rid == 2 for e in events)


def test_a_plan_that_does_not_fit_is_refused():
    p = subprocess.run(
        [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", "--slots", "64"],
        input="",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p.returncode == 1
    assert p.stdout.startswith("ERR - memory plan:")


def test_a_tight_arena_can_spill_before_shortening_the_context():
    config, memory = model_module("qwen4exp").open_config(None, plan_options(slots=1, ram_max=20 * 2**30))
    assert memory.tiers is not None
    assert sum(memory.tiers.ssd) > 0
    assert config.host_experts == memory.tiers.arena
    assert memory.host_bytes <= 20 * 2**30


def test_a_plan_over_ram_max_is_refused_with_options_that_fit():
    p = subprocess.run(
        [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", "--ram-max", "6"],
        input="",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p.returncode == 1
    assert p.stdout.startswith("ERR - memory plan:")
    assert "--ram-max allows" in p.stdout
    assert "--context" in p.stdout


def test_card_memory_lowers_the_cards_memory_and_never_raises_it():
    from engine.process import card_memory  # noqa: PLC0415

    assert card_memory([], None) is None
    assert card_memory([], 10) == 10 * 2**30
    assert card_memory([24 * 2**30, 23 * 2**30], None) == 23 * 2**30
    assert card_memory([24 * 2**30], 11.5) == round(11.5 * 2**30)
    assert card_memory([12 * 2**30], 16) == 12 * 2**30


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf", str(1 << 34)])
def test_card_memory_must_fit_the_native_limit(limit: str):
    from engine.process import parse_args  # noqa: PLC0415

    with pytest.raises(SystemExit) as error:
        parse_args(["--backend", "mock", "--arch", "qwen4exp", "--card-memory", limit])
    assert error.value.code == 2


def test_a_card_memory_too_small_is_refused_with_what_fits():
    p = subprocess.run(
        [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", "--card-memory", "4"],
        input="",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p.returncode == 1
    assert p.stdout.startswith("ERR - memory plan:")
    assert "each has 4.00 GiB" in p.stdout


class Pipe:
    """The engine process, one line at a time."""

    def __init__(self, *args: str) -> None:
        argv = [sys.executable, "-m", "engine", "--backend", "mock", "--arch", "qwen4exp", *args]
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(self, command: protocol.Command) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(command.encode() + "\n")
        self.p.stdin.flush()

    def until(self, kind: type[protocol.Event]) -> list[protocol.Event]:
        """The events up to and with the first of kind."""
        assert self.p.stdout is not None
        out: list[protocol.Event] = []
        while not out or not isinstance(out[-1], kind):
            line = self.p.stdout.readline()
            assert line, "the engine closed its output"
            out.append(protocol.parse_event(line))
        return out

    def quit(self) -> int:
        self.send(protocol.Quit())
        return self.p.wait(timeout=30)


def test_asleep_the_engine_refuses_requests_and_after_wake_it_serves_again():
    e = Pipe("--context", "1024")
    first = e.until(protocol.Ready)[0]
    assert isinstance(first, protocol.Info)
    e.send(protocol.Gen(1, 4, (1, 2, 3)))
    assert isinstance(e.until(protocol.Done)[-1], protocol.Done)
    e.send(protocol.Sleep())
    assert isinstance(e.until(protocol.Asleep)[-1], protocol.Asleep)
    e.send(protocol.Gen(2, 4, (1, 2, 3)))
    assert e.until(protocol.Error)[-1] == protocol.Error(2, "the engine is asleep")
    e.send(protocol.Wake())
    woke = e.until(protocol.Ready)
    info = woke[0]
    assert isinstance(info, protocol.Info)
    assert info.facts.keys() == first.facts.keys()
    assert woke[-1] == protocol.Ready(1024, 1)
    e.send(protocol.Gen(3, 4, (1, 2, 3)))
    done = e.until(protocol.Done)[-1]
    assert isinstance(done, protocol.Done)
    assert done.rid == 3
    assert e.quit() == 0


def test_images_sent_while_asleep_go_with_their_refused_request():
    """An IMG whose file is missing, then its GEN, while asleep: the GEN is refused for the sleep, and the image does
    not wait for a later request of the same id."""
    e = Pipe("--context", "1024")
    e.until(protocol.Ready)
    e.send(protocol.Sleep())
    e.until(protocol.Asleep)
    e.send(protocol.Img(2, 0, 2, 2, "/nonexistent/image"))
    e.send(protocol.Gen(2, 4, (1, 2, 3)))
    assert e.until(protocol.Error)[-1] == protocol.Error(2, "the engine is asleep")
    e.send(protocol.Wake())
    e.until(protocol.Ready)
    e.send(protocol.Gen(2, 4, (1, 2, 3)))
    e.send(protocol.Gen(3, 4, (1, 2, 3)))
    events = e.until(protocol.Done)
    assert not [x for x in events if isinstance(x, protocol.Error)]
    done = events[-1]
    assert isinstance(done, protocol.Done)
    assert done.rid == 2
    assert e.quit() == 0


@pytest.mark.parametrize("exit_after", [False, True])
def test_sleep_cancels_the_running_request_and_refuses_the_queued_one(exit_after: bool):
    """One slot: request 1 runs (the mock taking 11 ms a step), request 2 waits for the slot."""
    e = Pipe("--context", "8192", "--realtime")
    e.until(protocol.Ready)
    e.send(protocol.Gen(1, 4000, (1, 2, 3)))
    e.send(protocol.Gen(2, 4, (4, 5)))
    e.until(protocol.Tokens)
    e.send(protocol.Sleep(drain_ms=50, exit_after=exit_after))
    events = e.until(protocol.Asleep)
    assert protocol.Error(2, "the engine is going to sleep") in events
    (done,) = [x for x in events if isinstance(x, protocol.Done)]
    assert done.rid == 1
    assert done.finish is protocol.Finish.CANCEL
    assert done.generated < 4000
    asleep = events[-1]
    assert isinstance(asleep, protocol.Asleep)
    assert asleep.ms >= 50
    assert (e.p.wait(timeout=30) if exit_after else e.quit()) == 0


def test_startup_rejects_invalid_disk_root_before_ready(tmp_path: Path):
    root = tmp_path / "not-a-directory"
    root.touch()
    engine = MockEngine()
    out = io.StringIO()
    status = serve(
        engine,
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO("QUIT\n"),
        stdout=out,
        disk=lambda facts: DiskTier(root, "test", 2**20, facts=facts),
    )
    assert status == 1
    with pytest.raises(EngineError, match="not open"):
        _ = engine.config
    (failure,) = [protocol.parse_event(line) for line in out.getvalue().splitlines()]
    assert isinstance(failure, protocol.Error)
    assert failure.rid is None
    assert str(root) in failure.message


def test_wake_rejects_changed_disk_policy_before_ready(tmp_path: Path):
    class ChangedTail(MockEngine):
        def wake(self) -> EngineFacts:
            return replace(super().wake(), private_prefix_tail=True)

    out = io.StringIO()
    status = serve(
        ChangedTail(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", lines_apart(["SLEEP", "WAKE"], apart_s=0.01, quit_after_s=0.2)),
        stdout=out,
        disk=lambda facts: DiskTier(tmp_path, "test", 2**20, facts=facts),
    )
    assert status == 1
    events = [protocol.parse_event(line) for line in out.getvalue().splitlines()]
    assert [type(e) for e in events] == [protocol.Info, protocol.Ready, protocol.Asleep, protocol.Error]
    assert "private prefix tail policy mismatch" in events[-1].encode()


def test_exit_does_not_acknowledge_a_failed_close():
    class FailsAtClose(MockEngine):
        def close(self) -> None:
            raise EngineError(ErrorCode.INTERNAL, "close failed")

    out = io.StringIO()
    status = serve(
        FailsAtClose(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO("SLEEP 0 EXIT\n"),
        stdout=out,
    )
    assert status == 1
    events = [protocol.parse_event(line) for line in out.getvalue().splitlines()]
    assert not any(isinstance(e, protocol.Asleep) for e in events)
    failure = events[-1]
    assert isinstance(failure, protocol.Error)
    assert failure.rid is None
    assert "close failed" in failure.message


def test_stats_are_answered_awake_and_asleep():
    e = Pipe("--context", "1024")
    e.until(protocol.Ready)
    e.send(protocol.Gen(1, 3, (1, 2, 3)))
    e.until(protocol.Done)
    e.send(protocol.Stats())
    report = e.until(protocol.StatsReport)[-1]
    assert isinstance(report, protocol.StatsReport)
    assert int(report.counts["plans"]) > 0
    assert int(report.counts["steps"]) >= 2
    assert report.counts["writing"] == "0"
    assert int(report.counts["major_faults"]) >= 0
    e.send(protocol.Sleep())
    e.until(protocol.Asleep)
    e.send(protocol.Stats())
    asleep = e.until(protocol.StatsReport)[-1]
    assert isinstance(asleep, protocol.StatsReport)
    assert asleep.counts["plans"] == report.counts["plans"]
    assert e.quit() == 0


def test_the_load_facts_are_in_the_info_line():
    e = Pipe()
    info = e.until(protocol.Ready)[0]
    assert e.quit() == 0
    assert isinstance(info, protocol.Info)
    assert float(info.facts["load_s"]) >= 0
    try:
        available: set[str] = {line.partition(" ")[0] for line in Path("/proc/vmstat").read_text().splitlines()}
    except OSError:
        available = set()
    counters = {"pswpout", "compact_stall"}
    assert counters & info.facts.keys() == counters & available


def test_load_counters_report_changes_only_when_read_twice(monkeypatch: pytest.MonkeyPatch):
    readings = iter([{"pswpout": 7, "compact_stall": 3}, {"pswpout": 16, "compact_stall": 5}, {"pswpout": 20}])
    monkeypatch.setattr(process, "vmstat", lambda: next(readings))
    load = process.Load()
    facts = load.facts()
    assert facts["pswpout"] == "9"
    assert facts["compact_stall"] == "2"
    assert "compact_stall" not in load.facts()


class Recording(MockEngine):
    def __init__(self) -> None:
        super().__init__()
        self.plans: list[StepPlan] = []
        self.submitted = threading.Event()

    def submit(self, plan: StepPlan) -> None:
        self.plans.append(plan)
        self.submitted.set()
        super().submit(plan)


def lines_apart(lines: list[str], apart_s: float, quit_after_s: float) -> Iterator[str]:
    """A front end writing its lines one by one, then QUIT."""
    for line in lines:
        time.sleep(apart_s)
        yield line + "\n"
    time.sleep(quit_after_s)
    yield protocol.Quit().encode() + "\n"


def test_requests_sent_together_read_their_prompts_in_one_plan(monkeypatch: pytest.MonkeyPatch):
    engine = Recording()
    gens = (protocol.Gen(rid, 4, tuple(range(3, 11))) for rid in range(1, 5))

    def burst(_stream: TextIO, commands: queue.Queue[protocol.Command], _controller: object) -> None:
        get = commands.get

        # Only the first GEN is ready. Each further one arrives during a gather wait.
        def receive(block: bool = True, timeout: float | None = None) -> protocol.Command:
            if block and timeout == process.GATHER_S and process.GATHER_S > 0:
                if (gen := next(gens, None)) is not None:
                    return gen
                raise queue.Empty
            return get(block, timeout)

        monkeypatch.setattr(commands, "get", receive)
        commands.put(next(gens))
        engine.submitted.wait(timeout=5)
        commands.put(protocol.Quit())

    monkeypatch.setattr(process, "_reader", burst)
    status = serve(
        engine,
        open_config(slots=4),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO(),
        stdout=io.StringIO(),
    )
    assert status == 0
    first = next(p for p in engine.plans if p.prompt)
    assert sorted(span.slot for span in first.prompt) == [0, 1, 2, 3]


def test_the_swap_watch_counts_from_its_first_read(tmp_path: Path):
    file = tmp_path / "vmstat"
    file.write_text("nr_free_pages 9\npswpout 10\ncompact_stall 2\n")
    watch = SwapWatch(file)
    assert watch.pages is None
    assert watch.poll()
    assert watch.pages == 0
    file.write_text("nr_free_pages 9\npswpout 13\ncompact_stall 2\n")
    assert watch.poll()
    assert watch.pages == 3


def test_the_swap_watch_ends_on_a_host_without_the_file(tmp_path: Path):
    watch = SwapWatch(tmp_path / "none", interval_s=3600)
    assert not watch.poll()
    watch.start()
    watch.stop()
    assert watch.pages is None


def wait_for_pages(watch: SwapWatch, pages: int) -> None:
    deadline = time.monotonic() + 5
    while watch.pages != pages:
        assert time.monotonic() < deadline, f"the watch stopped at {watch.pages} pages"
        time.sleep(0.001)


def test_the_swap_watch_outlasts_a_read_that_finds_nothing(tmp_path: Path):
    """Once the host has shown a count, a failed read is not a host without one: the next read goes on from it."""
    file = tmp_path / "vmstat"
    file.write_text("pswpout 10\n")
    watch = SwapWatch(file, interval_s=0.001)
    watch.start()
    try:
        wait_for_pages(watch, 0)
        file.unlink()
        time.sleep(0.05)
        assert watch.pages == 0
        file.write_text("pswpout 17\n")
        wait_for_pages(watch, 7)
    finally:
        watch.stop()


def stats_after(file: Path | None) -> Iterator[str]:
    """A front end that sees the host swap, asks for STATS once the watch can have read it, then quits."""
    time.sleep(0.2)
    if file is not None:
        file.write_text("pswpout 15\n")
    time.sleep(0.2)
    yield protocol.Stats().encode() + "\n"
    time.sleep(0.2)
    yield protocol.Quit().encode() + "\n"


def test_swap_out_is_in_the_counters(tmp_path: Path):
    file = tmp_path / "vmstat"
    file.write_text("pswpout 10\n")
    out = io.StringIO()
    status = serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", stats_after(file)),
        stdout=out,
        swap_watch=SwapWatch(file, interval_s=0.01),
    )
    assert status == 0
    report = next(line for line in out.getvalue().splitlines() if line.startswith("STATS"))
    assert "swapped_out_pages=5" in report.split()


def test_no_swap_counter_without_the_file(tmp_path: Path):
    out = io.StringIO()
    status = serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", stats_after(None)),
        stdout=out,
        swap_watch=SwapWatch(tmp_path / "none", interval_s=0.01),
    )
    assert status == 0
    report = next(line for line in out.getvalue().splitlines() if line.startswith("STATS"))
    assert "swapped_out_pages" not in report


def test_the_fit_report_is_in_the_info_line():
    rows = [fit.Row("arena", "arena", "", "1.00GiB", "0.98GiB"), fit.Row("swap", "swap", "8.00GiB,cgroup:-")]
    out = io.StringIO()
    status = serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO("QUIT\n"),
        stdout=out,
        fit_report=lambda _facts: (rows, []),
    )
    assert status == 0
    info = protocol.parse_event(out.getvalue().splitlines()[0])
    assert isinstance(info, protocol.Info)
    assert info.facts["fit_arena"] == "-/1.00GiB/0.98GiB"
    assert info.facts["fit_swap"] == "8.00GiB,cgroup:-/-/-"


def test_the_core_far_from_the_plan_is_noted():
    from engine.memory_plan import plan  # noqa: PLC0415
    from engine.models.qwen4exp.memory import model_memory  # noqa: PLC0415
    from engine.models.qwen4exp.tensors import from_tsv  # noqa: PLC0415

    p = plan(model_memory(from_tsv()), plan_options())
    assert fit.card_notes(p, p.experts_per_layer + 3) == []
    assert "the core's expert floor" in fit.card_notes(p, p.experts_per_layer + 60)[0]
    assert fit.card_notes(p, p.experts_per_layer, p.working_per_card + 2**20) == []
    assert "working memory" in fit.card_notes(p, p.experts_per_layer, p.working_per_card + 2**30)[0]


def test_the_whole_fit_report_after_a_load(tmp_path: Path):
    import dataclasses  # noqa: PLC0415

    from engine import host  # noqa: PLC0415
    from engine.memory_plan import plan  # noqa: PLC0415
    from engine.models.qwen4exp.memory import model_memory  # noqa: PLC0415
    from engine.models.qwen4exp.tensors import from_tsv  # noqa: PLC0415
    from engine.process import report  # noqa: PLC0415
    from tests.helpers import open_config as config  # noqa: PLC0415

    p = plan(model_memory(from_tsv()), plan_options())
    card = host.Card("B60", "0000:03:00.0", 24 * 2**30, 0xE211, (20 << 22) | (1 << 14), 20, 5, 8, -1)
    facts = dataclasses.replace(MockEngine().open(config()), host_read_bytes_per_s=40e9)
    rows, _ = report(host.read(tmp_path, affinity={0, 1}), [card, card], p, 2, facts)
    info = fit.info(rows)
    assert info["fit_host_read"] == "-/-/40.0GB/s"
    assert info["fit_cpu"].endswith("/2_workers")


def test_the_cache_dir_is_read_under_its_new_name_then_its_old(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENGINE_CACHE_DIR", raising=False)
    monkeypatch.delenv("ENGINE_MTP_CACHE_DIR", raising=False)
    assert cache_dir() is None
    monkeypatch.setenv("ENGINE_MTP_CACHE_DIR", "/old")
    assert cache_dir() == "/old"
    monkeypatch.setenv("ENGINE_CACHE_DIR", "/new")
    assert cache_dir() == "/new"


def serve_lines(lines: list[str], cost_file: Path) -> int:
    stdin = cast("TextIO", lines_apart(lines, apart_s=0.01, quit_after_s=0.3))
    return serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=stdin,
        stdout=io.StringIO(),
        cost_file=cost_file,
    )


def test_fixed_work_ignores_measurements_and_the_cost_file(tmp_path: Path):
    file = tmp_path / "cost.json"
    original = json.dumps(CostModel.initial(decode_ms=50).to_dict())
    file.write_text(original)
    lines = [protocol.Gen(1, 4, tuple(range(3, 300))).encode(), protocol.Stats().encode()]
    out = io.StringIO()
    assert (
        serve(
            MockEngine(decode_step_ms=90),
            replace(open_config(), fixed_work=True),
            rule=every_16k,
            options=SchedulerOptions(),
            stdin=cast("TextIO", lines_apart(lines, apart_s=0.1, quit_after_s=0.3)),
            stdout=out,
            cost_file=file,
        )
        == 0
    )
    stats = next(line for line in out.getvalue().splitlines() if line.startswith("STATS")).split()
    assert "decode_ms=11.000" in stats
    assert "steps=3" in stats
    assert any(field.startswith("plan_hash=") and field != "plan_hash=0" for field in stats)
    assert file.read_text() == original


def test_the_cost_model_is_kept_at_exit_and_read_at_the_next_start(tmp_path: Path):
    file = tmp_path / "cache" / "cost-x.json"
    assert serve_lines([protocol.Gen(1, 4, tuple(range(3, 300))).encode()], file) == 0
    kept = read_cost(file)
    assert kept is not None
    assert kept.to_dict()["s"] != CostModel.initial().to_dict()["s"], "the mock's prompt chunk was fitted"
    seen = CostModel.initial(decode_ms=3.0, row_ms=0.2, chunk_ms=50.0)
    file.write_text(json.dumps(seen.to_dict()))
    assert serve_lines([], file) == 0, "no plan: the model read at start is written back as it came"
    back = read_cost(file)
    assert back is not None
    assert (back.row_ms, back.chunk_ms) == (0.2, 50.0)


def test_the_cost_model_is_kept_at_a_sleep(tmp_path: Path):
    file = tmp_path / "cost-x.json"
    done = threading.Event()
    asleep = threading.Event()

    class Replies(io.StringIO):
        saved: CostModel | None = None

        def write(self, line: str, /) -> int:
            event = protocol.parse_event(line)
            if isinstance(event, protocol.Done):
                done.set()
            if isinstance(event, protocol.Asleep):
                self.saved = read_cost(file)
                asleep.set()
            return super().write(line)

    def requests() -> Iterator[str]:
        yield protocol.Gen(1, 4, tuple(range(3, 300))).encode() + "\n"
        if done.wait(timeout=5):
            yield "SLEEP\n"
            asleep.wait(timeout=5)

    replies = Replies()
    status = serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", requests()),
        stdout=replies,
        cost_file=file,
    )
    assert status == 0
    kept = replies.saved
    assert kept is not None
    assert kept.to_dict()["s"] != CostModel.initial().to_dict()["s"]


class FailsAtSubmit(MockEngine):
    """A core whose plan failed."""

    closed = False
    stuck = False

    def submit(self, plan: StepPlan) -> None:
        raise RuntimeError("card 0 did not finish a list in 60 s")

    def close(self) -> None:
        self.closed = True
        super().close()

    def queue_stuck(self) -> bool:
        return self.stuck


@pytest.mark.parametrize("stuck", [False, True])
def test_a_failed_engine_says_so_and_closes_the_core_unless_a_queue_is_stuck(stuck: bool):
    engine = FailsAtSubmit()
    engine.stuck = stuck
    out = io.StringIO()
    stdin = cast("TextIO", lines_apart([protocol.Gen(1, 4, tuple(range(3, 40))).encode()], 0.0, 30.0))
    status = serve(engine, open_config(), rule=every_16k, options=SchedulerOptions(), stdin=stdin, stdout=out)
    assert status == 1
    assert engine.closed is not stuck
    last = protocol.parse_event(out.getvalue().splitlines()[-1])
    assert isinstance(last, protocol.Error)
    assert last.rid is None
    assert "did not finish a list" in last.message


# The engine's own entry point, with a core whose first plan leaves a queue stuck, and whose close and exit-time
# teardown would both wait for as long as the test does: the process has to skip both.
STUCK_ENGINE = """
    import atexit, runpy, sys, time
    from engine import process
    from engine.api.mock import MockEngine

    class Stuck(MockEngine):
        def submit(self, plan):
            raise RuntimeError("card 0 did not finish a list in 60 s")
        def close(self):
            time.sleep(600)
        def queue_stuck(self):
            return True

    process.make_engine = lambda *args: Stuck()
    atexit.register(time.sleep, 600)
    sys.argv = ["engine", "--backend", "mock", "--arch", "qwen4exp"]
    runpy.run_module("engine", run_name="__main__")
"""


def test_a_failed_engine_exits_without_waiting_on_its_teardown():
    argv = [sys.executable, "-c", textwrap.dedent(STUCK_ENGINE)]
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdin is not None
    assert p.stdout is not None
    try:
        p.stdin.write(protocol.Gen(1, 4, tuple(range(3, 40))).encode() + "\n")
        p.stdin.flush()
        assert p.wait(timeout=30) == 1
        events = [protocol.parse_event(line) for line in p.stdout]
    finally:
        p.kill()
    assert isinstance(events[-1], protocol.Error)
    assert "did not finish a list" in events[-1].message


# The engine's own entry point with a core that has no stuck queue, after a clean stop and after a failure: both have
# to run the exit-time teardown, where the driver stops its copy loops.
UNSTUCK_ENGINE = """
    import atexit, runpy, sys
    from engine import process
    from engine.api.mock import MockEngine

    class Fails(MockEngine):
        def submit(self, plan):
            raise RuntimeError("out of memory")

    mark, how = sys.argv[1:3]
    atexit.register(lambda: open(mark, "w").write("torn down"))
    process.make_engine = lambda *args: Fails() if how == "fail" else MockEngine()
    sys.argv = ["engine", "--backend", "mock", "--arch", "qwen4exp"]
    runpy.run_module("engine", run_name="__main__")
"""


@pytest.mark.parametrize(
    ("how", "command", "status"), [("quit", protocol.Quit(), 0), ("fail", protocol.Gen(1, 4, tuple(range(3, 40))), 1)]
)
def test_an_engine_without_a_stuck_queue_exits_through_the_teardown(
    tmp_path: Path, how: str, command: protocol.Command, status: int
):
    mark = tmp_path / "mark"
    argv = [sys.executable, "-c", textwrap.dedent(UNSTUCK_ENGINE), str(mark), how]
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdin is not None
        p.stdin.write(command.encode() + "\n")
        p.stdin.flush()
        assert p.wait(timeout=30) == status
    finally:
        p.kill()
    assert mark.read_text() == "torn down"


def test_a_cost_file_that_does_not_read_is_left_for_the_estimates(tmp_path: Path):
    assert read_cost(None) is None
    assert read_cost(tmp_path / "none.json") is None
    bad = tmp_path / "cost-x.json"
    bad.write_text("{")
    assert read_cost(bad) is None
    bad.write_text(json.dumps({"row_ms": 1.0}))
    assert read_cost(bad) is None


def test_the_architecture_is_read_from_the_first_shard(tmp_path: Path):
    write_gguf(tmp_path / "m-00001-of-00006.gguf", "testarch")
    (tmp_path / "m-00004-of-00006.gguf").write_bytes(b"")
    assert architecture(tmp_path / "m-00004-of-00006.gguf") == "testarch"
    assert architecture(tmp_path / "m-00001-of-00006.gguf") == "testarch"


def test_an_architecture_without_a_setup_module_is_refused():
    with pytest.raises(SystemExit, match="'testarch' is not supported"):
        model_module("testarch")
    with pytest.raises(SystemExit, match="'shared' is not supported"):
        model_module("shared")


def test_the_reference_backend_refuses_an_architecture_it_has_no_records_of():
    with pytest.raises(SystemExit, match="records of qwen4exp only, not of testarch"):
        make_engine("reference", arch="testarch")
    assert isinstance(make_engine("reference", arch="qwen4exp"), ReferenceEngine)


def test_hugepages_gives_the_hosts_free_reserved_pages_or_none():
    from engine.host import Host  # noqa: PLC0415
    from engine.process import hugetlb_pool  # noqa: PLC0415

    def a_host(free: int | None) -> Host:
        return Host(None, None, None, None, None, None, 1, None, 1, frozenset(), "", huge_pages_free=free)

    assert hugetlb_pool(False, a_host(8 * 2**30)) is None
    assert hugetlb_pool(True, a_host(8 * 2**30)) == 8 * 2**30
    assert hugetlb_pool(True, a_host(None)) == 0
    assert hugetlb_pool(True, None) == 0


def test_indexed_checkpoint_identities(tmp_path: Path):
    from engine.memory_plan import working_file  # noqa: PLC0415
    from engine.process import disk_identity  # noqa: PLC0415

    facts = MockEngine().open(open_config(context=8192))
    first, last = (tmp_path / f"{name}.safetensors" for name in ("a", "z"))
    first.write_bytes(b"first")
    last.write_bytes(b"last")
    index = tmp_path / "consolidated.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 9}, "weight_map": {"x": last.name, "y": first.name}}))
    params = tmp_path / "params.json"
    params.write_text("{}")

    def keys(model: Path) -> tuple[Path, str]:
        return working_file(tmp_path, model, plan_options(), "draft=None"), disk_identity(model, facts)

    previous = keys(first)
    for path in (last, index, params, first):
        path.write_bytes(path.read_bytes() + b" ")
        current = keys(first)
        assert current[0] != previous[0], path
        assert current[1] != previous[1], path
        assert current == keys(tmp_path) == keys(index) == keys(last)
        previous = current


def test_disk_identity_includes_external_mtp_shards(tmp_path: Path):
    from engine.process import disk_identity  # noqa: PLC0415

    facts = replace(MockEngine().open(open_config(context=8192)), private_prefix_tail=True)
    target = tmp_path / "nano.gguf"
    mtp = tmp_path / "mtp-nano.gguf"
    alias = tmp_path / "target.gguf"
    alias.symlink_to(target)
    target.write_bytes(b"one")
    mtp.write_bytes(b"two")

    def keys() -> tuple[str, str]:
        embedded = disk_identity(target, facts)
        assert embedded == disk_identity(target, facts, shard_paths=(str(alias),))
        companion = disk_identity(target, facts, shard_paths=(str(alias), str(mtp)))
        assert companion != embedded
        return embedded, companion

    previous = keys()
    for path in (mtp, target):
        st = path.stat()
        new = tmp_path / "new"
        new.write_bytes(b"new")
        os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
        new.replace(path)
        current = keys()
        assert (current[0] != previous[0]) == (path == target)
        assert current[1] != previous[1]
        previous = current


def test_disk_identity_depends_on_context_and_all_shards(tmp_path: Path):
    from engine.process import disk_identity  # noqa: PLC0415

    f_a = MockEngine().open(open_config(context=8192))
    f_b = MockEngine().open(open_config(context=16384))
    assert disk_identity(None, f_a) != disk_identity(None, f_b)

    s1 = tmp_path / "m-00001-of-00003.gguf"
    s2 = tmp_path / "m-00002-of-00003.gguf"
    s3 = tmp_path / "m-00003-of-00003.gguf"
    write_gguf(s1, "qwen4exp")
    s2.write_bytes(b"one")
    s3.write_bytes(b"")
    original = disk_identity(s1, f_a)
    assert original == disk_identity(s3, f_a)
    assert original == disk_identity(s3, f_a, shard_paths=tuple(map(str, (s1, s2, s3))))
    assert original != disk_identity(s1, f_b)
    assert original != disk_identity(s1, replace(f_a, checkpoint_layout=42))
    st = s2.stat()
    replacement = tmp_path / "new-table"
    replacement.write_bytes(b"two")
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(s2)
    assert original != disk_identity(s1, f_a) == disk_identity(s2, f_a)


@pytest.mark.parametrize("arch", ["qwen4", "qwen4exp", "nemochonk"])
def test_common_disk_options(arch: str, tmp_path: Path) -> None:
    from engine.process import parse_args  # noqa: PLC0415

    args = ["--backend", "mock", "--arch", arch, "--kv-disk", str(tmp_path), "--kv-disk-gib"]
    options = parse_args([*args, "16"])
    assert options.kv_disk == tmp_path
    assert options.kv_disk_gib == 16
    for bad in ("0", "-2", "nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args([*args, bad])


def test_more_than_max_cards_is_refused_with_a_helpful_nudge(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from engine import host, process  # noqa: PLC0415
    from engine.api import abi, native  # noqa: PLC0415

    cards = [
        host.Card("Arc B60", f"0000:0{i}:00.0", 24 * 2**30, 0xE211, 0, 20, 4, 8, 16 * 10**9)
        for i in range(abi.MAX_CARDS + 1)
    ]

    def read_cards() -> list[host.Card]:
        return cards

    def same_card(card: host.Card) -> host.Card:
        return card

    machine = host.read(tmp_path, affinity={0})
    monkeypatch.setattr(host, "read", lambda: machine)
    monkeypatch.setattr(native, "cards", read_cards)
    monkeypatch.setattr(host, "slot_link", same_card)
    assert process.main(["--backend", "native", "--model", "fake.gguf", "--arch", "qwen4exp"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("ERR - ")
    assert "vLLM" in out
    assert "SGLang" in out
    assert "ZE_AFFINITY_MASK" in out


@pytest.mark.parametrize("arch", ["qwen4", "qwen4exp"])
def test_worker_override(arch: str, monkeypatch: pytest.MonkeyPatch):
    setup = model_module(arch)
    for value in ("0", "  +6 "):
        monkeypatch.setenv("ENGINE_CPU_WORKERS", value)
        config, _ = setup.open_config(None, plan_options(context=4096), cpu_workers=3)
        assert config.cpu_workers == int(value)


@pytest.mark.parametrize("arch", ["qwen4", "qwen4exp"])
def test_planning_cards(arch: str):
    setup = model_module(arch)
    config, mp = setup.open_config(None, plan_options(cards=4, context=4096))
    assert config.max_cards == mp.cards == 4


def test_qwen4exp_setup_plans_for_up_to_eight_cards() -> None:
    from engine.models.qwen4exp import setup  # noqa: PLC0415

    config, mp = setup.open_config(None, plan_options(cards=3))
    assert mp.cards == 3
    assert config.max_cards == 3
    config4, mp4 = setup.open_config(None, plan_options(cards=4))
    assert mp4.cards == 4
    assert config4.max_cards == 4
    assert mp4.experts_cached >= mp.experts_cached


def test_hugetlb_fallback_past_host_limit_fails_serve() -> None:
    from engine.models.qwen4 import setup as q4_setup  # noqa: PLC0415
    from engine.process import serve  # noqa: PLC0415

    gib = 2**30
    opts = plan_options(
        slots=2,
        context=262_144,
        checkpoints=4,
        kv_resident=32768,
        hugetlb_pool=32 * gib,
        huge_page=gib,
        host_memory=20 * gib,
    )
    cfg, mp = q4_setup.open_config(None, replace(opts, kv_hugetlb=6 * gib, checkpoint_hugetlb=gib))
    assert cfg.hugetlb_arena
    assert mp.kv_reserved_bytes > 0
    assert mp.ordinary_host_limit == 15 * gib
    assert cfg.huge_fallback_bytes == mp.ordinary_host_limit - mp.host_bytes
    engine = MockEngine()

    def reject_fallback(facts: EngineFacts) -> str | None:
        assert facts.kv_huge_bytes == 0
        return "huge-page fallback pushed ordinary host memory over the limit"

    out = io.StringIO()
    status = serve(
        engine,
        cfg,
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=io.StringIO("QUIT\n"),
        stdout=out,
        check_loaded=reject_fallback,
    )
    assert status == 1
    assert out.getvalue().startswith("ERR - huge-page fallback")
    assert len(mp.rows()) > 0

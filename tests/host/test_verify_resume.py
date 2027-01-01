"""Synthetic private run directories. No server, model, git checkout or device needed."""

import argparse
import hashlib
import itertools
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tools import check
from tools.verify_budget import Case, History, Leg, Profile, Setup, plan
from tools.verify_files import digest, encode, parse, publish
from tools.verify_resume import (
    Boundary,
    CandidateFailure,
    Comparison,
    Served,
    Stream,
    begin,
    complete,
    finish,
    freeze,
    progress,
    recover,
    run_block,
)

PROFILE = Profile("local", ("first", "second"), "driver", "runtime", "mask", "peer", "recipe")
SETUP = Setup("deployed", "seed", "warm")
LEFT = Case("left", SETUP, True, "drafts", True)
SHORT = Case("short", replace(SETUP, seed="cold"), True, "speed", True)
MIXED = replace(SHORT, workload="mixed")
RIGHT = replace(LEFT, workload="right")
WARM = Stream("warm-up", "alone", "a" * 64)
ONE = Stream("edit", "alone", "b" * 64)
TWO = Stream("tool", "at once", "c" * 64)
THREE = Stream("edit", "at once", "d" * 64)
SINGLE = Served(("a", "--serve"), ("b", "--serve"), WARM, ((ONE,),))
PAIR = replace(SINGLE, requests=((ONE,), (TWO, THREE)))
PLAN = Comparison(
    run_id="independent-run",
    base="1" * 40,
    head="2" * 40,
    runner="3" * 40,
    build_a="4" * 64,
    build_b="5" * 64,
    toolchain="6" * 64,
    dependencies="7" * 64,
    image="8" * 64,
    fixtures="9" * 64,
    profile=PROFILE,
    cases=(LEFT, SHORT, MIXED, RIGHT),
    served=(SINGLE, PAIR, SINGLE),
    argv=("verify", "--quick"),
    objective="decode",
    limits="default",
    target=80,
    cap=100,
    floor_gib=5,
    swap_limit=10,
)
END = Boundary(True, 40, 6)
NOW = Boundary(True, 55, 8)
type Row = dict[str, Any]


@pytest.mark.parametrize("supply_manifest", [True, False])
def test_interrupted_freeze_pins_whole_comparison(tmp_path: Path, supply_manifest: bool):
    offline = encode({"version": 2})
    publish(tmp_path / "offline.json", offline)
    manifest = encode(dict(version=1, offline_sha256=digest(offline), target={}, draft_sha256=None))
    frozen = replace(PLAN, argv=("plan", "--quick"), fixtures=digest(manifest))
    admission = tmp_path / "admission.json"
    path = tmp_path / "plan.json"

    def crash(destination: Path, data: bytes):
        if destination == path:
            raise OSError("stopped before plan")
        publish(destination, data)

    with patch("tools.verify_resume._publish", side_effect=crash), pytest.raises(OSError, match="stopped before plan"):
        freeze(tmp_path, frozen, manifest)
    pinned = admission.read_bytes()
    assert parse(pinned) == {"comparison_sha256": frozen.plan_id, "manifest": parse(manifest)}
    retry = manifest if supply_manifest else None
    for drift in (
        replace(frozen, run_id="second"),
        replace(frozen, build_a="a" * 64),
        replace(frozen, build_b="b" * 64),
        replace(frozen, toolchain="c" * 64),
        replace(frozen, image="d" * 64),
        replace(frozen, limits="e" * 64),
        replace(frozen, floor_gib=6),
        replace(frozen, swap_limit=11),
        replace(frozen, cap=None),
        replace(frozen, profile=replace(PROFILE, transport="staged")),
    ):
        with pytest.raises(ValueError, match="comparison changed"):
            freeze(tmp_path, drift, retry)
        assert not path.exists()
        assert admission.read_bytes() == pinned
    freeze(tmp_path, frozen, retry)
    assert admission.read_bytes() == pinned
    assert digest(path.read_bytes()) == frozen.plan_id
    assert progress(tmp_path, frozen).count == 0
    admission.write_bytes(encode(parse(pinned) | {"comparison_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="comparison changed"):
        progress(tmp_path, frozen)
    with pytest.raises(ValueError, match="comparison changed"):
        recover(tmp_path, frozen, 1, 1, END)


@pytest.mark.parametrize("stop", ["none", "candidate", "guard", "crash", "drift"])
def test_run_block(tmp_path: Path, stop: str):
    args = argparse.Namespace(
        a=tmp_path / "main",
        out=tmp_path,
        model="model",
        devices=2,
        test_profile="flash",
        skip=[],
        engine_arg=[],
        baseline_key="",
        claim=None,
        rounding=False,
        baselines=None,
        port=9000,
        mem_floor=5,
        pause=0,
    )

    def checkout(tree: Path, *args: str) -> str:
        return PLAN.base if tree == tmp_path / "main" else PLAN.head

    def stream(label: str, body: Row) -> Stream:
        wire = json.dumps(body | {"temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
        return Stream(label, "alone", hashlib.sha256(wire.encode()).hexdigest())

    with patch.object(check, "git", side_effect=checkout):
        runner = check.Check(args)
    warm = stream(
        "warm-up",
        {
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    short = stream("gpqa-1", check.reference_body(runner.messages, "gpqa-1", "short", 2048))
    served = Served(tuple(runner.command("A", "deployed")), tuple(runner.command("B", "deployed")), warm, ((short,),))
    frozen = replace(
        PLAN, cases=(replace(LEFT, setup=replace(SETUP, arms="B")), SHORT), served=(None, served), cap=None
    )
    freeze(tmp_path, frozen)
    # Neither index starts at one. The abandoned directory must stay separate.
    first = begin(tmp_path, frozen, 2, Boundary(True, 0, 0), None)
    finish(tmp_path, frozen, first, Boundary(True, 1, 0), "interrupted", reason="operator")
    folder = tmp_path / "block-2-attempt-2"
    ticks = itertools.count(2)

    def boundary() -> Boundary:
        now = next(ticks)
        return Boundary(stop != "guard" or now != 3, now, 0)

    def metrics(*args: object) -> tuple[int, Row]:
        return 200, {"engine": {"pid": str(spawn.call_count), "cards": "2"}, "core": {"rounds": 2}}

    def snapshot(raw: Row) -> check.vm.Snapshot:
        return check.vm.Snapshot(f"{spawn.call_count}:1", raw["core"])

    def launch(*args: object, **kwargs: Any) -> MagicMock:
        kwargs["stdout"].write(b"ready\n")
        return MagicMock(poll=MagicMock(return_value=None))

    def response() -> MagicMock:
        if spawn.call_count == 2 and stop == "crash":
            raise SystemExit
        reply = MagicMock(status=200)
        if spawn.call_count == 2 and stop == "candidate":
            reply.status = 503
            reply.read.return_value = b"unavailable"
        reply.__iter__.return_value = [
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
            b'data: {"choices":[],"usage":{"completion_tokens":1,"prompt_tokens":42}}',
            b"data: [DONE]",
        ]
        return reply

    def execute() -> None:
        state = run_block(tmp_path, frozen, 2, runner, boundary)
        assert state.completed == frozenset({(SHORT,)})

    with (
        patch.object(check, "git", side_effect=checkout),
        patch.object(check, "head", return_value="test"),
        patch.object(check.subprocess, "Popen", side_effect=launch) as spawn,
        patch.object(check, "stop_tree") as cleanup,
        patch.object(check, "meminfo_gib", return_value=20),
        patch.object(check, "swapped_out", return_value=0),
        patch.object(check.time, "monotonic_ns", side_effect=itertools.count(1, 1000)),
        patch.object(check.Client, "get", side_effect=metrics),
        patch.object(check, "_snapshot", side_effect=snapshot),
        patch.object(check.http.client, "HTTPConnection") as http,
    ):
        http.return_value.getresponse.side_effect = response
        if stop == "drift":
            args.port += 1
            with pytest.raises(ValueError, match="server command"):
                execute()
            assert progress(tmp_path, frozen).count == 1
            spawn.assert_not_called()
            return
        if stop == "none":
            execute()
            assert (folder / "sealed").exists()
            assert len((folder / "events.jsonl").read_text().splitlines()) == 20
            with pytest.raises(ValueError, match="unexpected block"):
                execute()
        else:
            error = {"crash": SystemExit, "candidate": CandidateFailure, "guard": ValueError}[stop]
            with pytest.raises(error):
                execute()
            if stop == "guard":
                execute()
                assert (tmp_path / "block-2-attempt-3/sealed").exists()
            else:
                with pytest.raises(CandidateFailure if stop == "candidate" else ValueError):
                    execute()
            assert not (folder / "receipt.json").exists()
            if stop == "crash":
                assert progress(tmp_path, frozen).pending is not None
            else:
                assert json.loads((folder / "outcome.json").read_bytes())["kind"] == stop
        expected = {"none": "ABBA", "guard": "AABBA", "candidate": "AB", "crash": "AB"}[stop]
        assert [call.kwargs["cwd"] for call in spawn.call_args_list] == [runner.tree(arm) for arm in expected]
        assert cleanup.call_count == len(expected)
        assert not runner.runs
        assert not (first.directory / "events.jsonl").exists()


def _attempt(root: Path, attempt: int = 17) -> tuple[Path, list[Row]]:
    directory = root / f"block-2-attempt-{attempt}"
    directory.mkdir(exist_ok=True)
    rows: list[Row] = []

    def server(leg: int, arm: str, run: int) -> None:
        log = f"server-{attempt}-{run:02}-{arm}-deployed.log"
        (directory / log).write_text(f"loaded {run}\n")
        seed = digest(encode({}))
        engine = {"cards": "2", "pid": str(100 + run)}
        process = f"{100 + run}:777"

        def emit(kind: str, scenario: str, **payload: Any) -> None:
            seq = len(rows) + 90
            stream = kind in ("warm-up", "request")
            rows.append(
                dict(
                    version=1,
                    kind=kind,
                    plan_id=PLAN.plan_id,
                    attempt=attempt,
                    block=2,
                    leg=leg,
                    arm=arm,
                    config="deployed",
                    scenario=scenario,
                    sequence=seq,
                    utc="2026-01-01T00:00:00Z",
                    monotonic_ns=seq * 10**9,
                    payload=dict(run=run, **payload),
                    request_instance=f"{run}:{seq}" if stream else None,
                    mode=payload.get("mode"),
                )
            )

        def send(name: str, label: str, mode: str, digest: str) -> None:
            start = (len(rows) + 89) * 10**9
            emit(
                "warm-up" if name == "warm-up" else "request",
                name,
                arm=arm,
                config="deployed",
                mode=mode,
                id=label,
                status=200,
                error=None,
                bad=[],
                finish="stop",
                input_sha256=digest * 64,
                response_sha256=hashlib.sha256(b'[{"content":"ok"}]').hexdigest(),
                deltas=[{"content": "ok"}],
                send_ns=start,
                arrivals_ns=[start + 500000000],
                finish_ns=start + 10**9,
                tokens=1,
                usage={"completion_tokens": 1},
                completion_tokens=1,
                seconds=1,
                ttft=0.5,
            )
            rows[-1]["payload"]["scenario"] = name

        def counters(name: str) -> None:
            emit(
                "scenario_counters",
                name,
                process_before=process,
                process_after=process,
                before={"engine": engine, "core": {"steps": 1}},
                after={"engine": engine, "core": {"steps": 3}},
            )

        emit(
            "start",
            "server",
            command=[arm.lower(), "--serve"],
            scenarios=["short", "mixed"],
            log=log,
            seed_before=seed,
        )
        send("warm-up", "warm-up", "alone", "a")
        send("short", "edit", "alone", "b")
        counters("short")
        send("mixed", "edit", "at once", "d")
        send("mixed", "tool", "at once", "c")
        counters("mixed")
        emit(
            "end",
            "server",
            engine=engine,
            failures=[],
            mem_low_gib=5,
            swapped_pages=1,
            seed_after=seed,
        )

    server(1, "A", 5)
    server(2, "B", 6)
    server(3, "B", 7)
    server(4, "A", 8)
    return directory / "events.jsonl", rows


def _write(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


ORIGIN = Boundary(True, 0, 0)
COSTS = History(
    PROFILE,
    {"A": 0, "B": 0},
    {
        (case.setup, names, arm): Leg(1, 1, 1, 7 if case == SHORT else 0)
        for case, names in [(LEFT, ("left",)), (SHORT, ("short", "mixed")), (RIGHT, ("right",))]
        for arm in ("A", "B")
    },
)


@pytest.mark.parametrize("legs", [0, 2, 4])
def test_reconcile_interruption_before_fresh_attempt(tmp_path: Path, legs: int):
    freeze(tmp_path, PLAN)
    first = begin(tmp_path, PLAN, 2, ORIGIN, COSTS)
    path, rows = _attempt(tmp_path, first.number)
    _write(path, rows[: legs * 8])
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="unresolved"):
        begin(tmp_path, PLAN, 2, END, COSTS)
    pending = progress(tmp_path, PLAN).pending
    assert pending is not None
    assert pending == first
    finish(tmp_path, PLAN, pending, END, "interrupted", reason="operator cancelled")
    for reset in (Boundary(True, 39, 6), Boundary(True, 40, 5)):
        with pytest.raises(ValueError, match="reset"):
            begin(tmp_path, PLAN, 2, reset, COSTS)
    retry = begin(tmp_path, PLAN, 2, END, COSTS)
    fresh, rows = _attempt(tmp_path, retry.number)
    _write(fresh, rows)
    end = Boundary(True, 80, 10)
    finish(tmp_path, PLAN, retry, end, "complete")
    state = progress(tmp_path, PLAN)
    assert state.completed == frozenset({(SHORT, MIXED)})
    assert state.last == end
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="unexpected block"):
        begin(tmp_path, PLAN, 2, end, COSTS)
    with pytest.raises(FileExistsError):
        finish(tmp_path, PLAN, retry, end, "interrupted")
    fresh.write_text("changed")
    with pytest.raises(ValueError, match="invalid block evidence"):
        progress(tmp_path, PLAN)


@pytest.mark.parametrize(
    ("end", "reason"),
    [
        (Boundary(False, 11, 12), "cumulative swap limit exceeded"),
        (Boundary(False, 101, 2), "time cap exceeded"),
    ],
)
def test_exhausted_guard_survives_restart(tmp_path: Path, end: Boundary, reason: str):
    freeze(tmp_path, PLAN)
    attempt = begin(tmp_path, PLAN, 2, ORIGIN, COSTS)
    path, rows = _attempt(tmp_path, attempt.number)
    _write(path, rows[:16])
    if end.elapsed > 100:
        finish(tmp_path, PLAN, attempt, end, "guard", reason="host unsafe")
    else:
        with pytest.raises(ValueError, match=reason):
            finish(tmp_path, PLAN, attempt, end, "guard", reason="host unsafe")
    assert json.loads((attempt.directory / "outcome.json").read_bytes())["end"]["pages"] == end.pages
    for block in (2, 3):
        with pytest.raises(ValueError, match=reason):
            begin(tmp_path, PLAN, block, replace(end, eligible=True), COSTS)
    with pytest.raises(FileExistsError):
        finish(tmp_path, PLAN, attempt, NOW, "interrupted")


def test_partial_costs_exhaust_budget(tmp_path: Path):
    freeze(tmp_path, PLAN)
    first = begin(tmp_path, PLAN, 2, ORIGIN, COSTS)
    finish(tmp_path, PLAN, first, Boundary(True, 61, 6), "interrupted")
    with pytest.raises(ValueError, match="deferred"):
        begin(tmp_path, PLAN, 2, progress(tmp_path, PLAN).last, COSTS)


def test_interruption_cannot_clear_guard_breach(tmp_path: Path):
    freeze(tmp_path, PLAN)
    attempt = begin(tmp_path, PLAN, 2, END, COSTS)
    with pytest.raises(ValueError, match="cumulative swap"):
        finish(tmp_path, PLAN, attempt, Boundary(True, 50, 11), "interrupted")
    with pytest.raises(ValueError, match="cumulative swap"):
        begin(tmp_path, PLAN, 2, NOW, COSTS)
    outcome = attempt.directory / "outcome.json"
    row = json.loads(outcome.read_bytes())
    row["end"]["pages"] = 6
    outcome.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="invalid outcome"):
        progress(tmp_path, PLAN)


@pytest.mark.parametrize("end", [Boundary(True, 60, 10), Boundary(True, 80, 9)])
def test_previous_spend_cannot_cover_new_evidence(tmp_path: Path, end: Boundary):
    freeze(tmp_path, PLAN)
    attempt = begin(tmp_path, PLAN, 2, END, COSTS)
    path, rows = _attempt(tmp_path, attempt.number)
    _write(path, rows)
    with pytest.raises(ValueError, match="inconsistent"):
        finish(tmp_path, PLAN, attempt, end, "complete")
    with pytest.raises(ValueError, match="invalid completion"):
        begin(tmp_path, PLAN, 2, end, COSTS)


def _crash_at_link(root: Path, monkeypatch: pytest.MonkeyPatch, name: str, *, failure: bool = False) -> Path:
    freeze(root, PLAN)
    attempt = begin(root, PLAN, 2, ORIGIN, COSTS)
    events, rows = _attempt(root, attempt.number)
    if failure:
        request = rows[2]["payload"]
        sent = request["finish_ns"] - 400_000_000
        request.update(send_ns=sent, arrivals_ns=[sent + 100_000_000], ttft=0.1, seconds=0.4)
    _write(events, rows)
    link = os.link

    def crash(src: str | Path, dst: Path):
        if dst == attempt.directory / name:
            raise SystemExit("power loss")
        link(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", crash)
        with pytest.raises(SystemExit, match="power loss"):
            finish(root, PLAN, attempt, END, "complete")
    assert (attempt.directory / "outcome.json").is_file()
    assert not (attempt.directory / name).exists()
    return attempt.directory


@pytest.mark.parametrize("name", ["receipt.json", "sealed"])
def test_resume_publication_without_repeating_the_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    directory = _crash_at_link(tmp_path, monkeypatch, name)
    intent = (directory / "outcome.json").read_bytes()
    state = progress(tmp_path, PLAN)
    assert state.completed == frozenset({(SHORT, MIXED)})
    assert state.last == END
    assert state == progress(tmp_path, PLAN)
    assert hashlib.sha256((directory / "receipt.json").read_bytes()).hexdigest() == json.loads(intent)["receipt_sha256"]
    with pytest.raises(ValueError, match="reset"):
        begin(tmp_path, PLAN, 1, ORIGIN, COSTS)
    assert begin(tmp_path, PLAN, 1, END, COSTS).number == 2


def test_crash_before_receipt_retains_candidate_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    directory = _crash_at_link(tmp_path, monkeypatch, "receipt.json", failure=True)
    for block in (2, 1):
        with pytest.raises(CandidateFailure, match="run 6: short"):
            begin(tmp_path, PLAN, block, NOW, COSTS)
    assert json.loads((directory / "receipt.json").read_bytes())["candidate_failures"]


def test_changed_candidate_cannot_be_resealed_as_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    directory = _crash_at_link(tmp_path, monkeypatch, "receipt.json", failure=True)
    events = directory / "events.jsonl"
    rows = [json.loads(line) for line in events.read_bytes().splitlines()]
    request = rows[2]["payload"]
    sent = request["finish_ns"] - 1_000_000_000
    request.update(send_ns=sent, arrivals_ns=[sent + 500_000_000], ttft=0.5, seconds=1)
    _write(events, rows)
    with pytest.raises(ValueError, match="changed completion evidence"):
        begin(tmp_path, PLAN, 1, NOW, COSTS)
    assert not (directory / "receipt.json").exists()


@pytest.mark.parametrize("damage", ["partial", "valid edit", "receipt"])
def test_crash_does_not_authorize_changed_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str):
    directory = _crash_at_link(tmp_path, monkeypatch, "sealed" if damage == "receipt" else "receipt.json")
    receipt = directory / "receipt.json"
    if damage == "receipt":
        receipt.write_bytes(b"{}")
    elif damage == "partial":
        events = directory / "events.jsonl"
        events.write_bytes(b"\n".join(events.read_bytes().splitlines()[:16]) + b"\n")
    else:
        next(directory.glob("*.log")).write_text("another valid server log\n")
    with pytest.raises(ValueError, match=r"incomplete block|changed completion evidence|receipt mismatch"):
        progress(tmp_path, PLAN)
    assert not (directory / "sealed").exists()
    assert (receipt.read_bytes() if receipt.exists() else None) == (b"{}" if damage == "receipt" else None)


def test_missing_sealed_receipt_is_not_recreated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    directory = _crash_at_link(tmp_path, monkeypatch, "receipt.json")
    progress(tmp_path, PLAN)
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    freeze(damaged, PLAN)
    copy = damaged / directory.name
    copy.mkdir()
    for source in directory.iterdir():
        if source.name == "receipt.json":
            continue
        if source.is_dir():
            shutil.copytree(source, copy / source.name)
        else:
            os.link(source, copy / source.name)
    with pytest.raises(ValueError, match="missing regular file"):
        progress(damaged, PLAN)
    assert not (copy / "receipt.json").exists()


@pytest.fixture
def evidence(tmp_path: Path):
    freeze(tmp_path, PLAN)
    path, rows = _attempt(tmp_path)
    _write(path, rows)
    return path, rows


def test_resume_charges_elapsed_and_preserves_group_boundaries(tmp_path: Path, evidence: tuple[Path, list[Row]]):
    path, _ = evidence
    assert recover(tmp_path, PLAN, 2, 17, NOW) == ()
    complete(tmp_path, PLAN, 2, 17, END)
    with pytest.raises(FileExistsError):
        complete(tmp_path, PLAN, 2, 17, NOW)
    with pytest.raises(FileExistsError):
        freeze(tmp_path, replace(PLAN, run_id="other"))
    receipt = json.loads((path.parent / "receipt.json").read_bytes())
    assert receipt["end"] == {"eligible": True, "elapsed": 40, "pages": 6}
    assert receipt["plan_id"] == hashlib.sha256((tmp_path / "plan.json").read_bytes()).hexdigest()
    assert len(receipt["artifacts"]) == 5
    found = recover(tmp_path, PLAN, 2, 17, NOW)
    assert found == (SHORT, MIXED)
    history = History(
        PROFILE,
        {"A": 2, "B": 3},
        {
            (SETUP, ("left",), "A"): Leg(1, 0, 1, 4),
            (SETUP, ("left",), "B"): Leg(1, 0, 1, 4),
            (SETUP, ("right",), "A"): Leg(1, 0, 1, 4),
            (SETUP, ("right",), "B"): Leg(1, 0, 1, 4),
        },
    )
    budget = plan(
        PLAN.cases, PROFILE, history, target=80, cap=100, elapsed=NOW.elapsed, completed=frozenset((found, found))
    )
    assert [b.cases for b in budget.blocks] == [(LEFT,), (RIGHT,)]
    # 55 already spent, 5 to build and four legs at 6 each. Another 24 would cross 100.
    assert budget.blocks[0].cumulative == 84
    assert budget.uncovered == (RIGHT,)
    assert budget.remaining == 24
    with pytest.raises(ValueError, match="complete groups"):
        plan(PLAN.cases, PROFILE, None, target=80, completed=frozenset(((SHORT,),)))


@pytest.mark.parametrize("count", [0, 16, 31])
def test_restart_whole_interrupted_block(tmp_path: Path, evidence: tuple[Path, list[Row]], count: int):
    path, rows = evidence
    _write(path, rows[:count])
    original = path.read_bytes()
    with pytest.raises(ValueError, match=r"incomplete|empty"):
        complete(tmp_path, PLAN, 2, 17, END)
    assert not (path.parent / "receipt.json").exists()
    retry, fresh = _attempt(tmp_path, 18)
    _write(retry, fresh)
    complete(tmp_path, PLAN, 2, 18, NOW)
    assert recover(tmp_path, PLAN, 2, 17, NOW) == ()
    assert recover(tmp_path, PLAN, 2, 18, NOW) == (SHORT, MIXED)
    assert path.read_bytes() == original


@pytest.mark.parametrize("suffix", [b'{"kind":', b'{"kind":"guard"}\n', b"\n"])
def test_trailing_evidence_prevents_publication(tmp_path: Path, evidence: tuple[Path, list[Row]], suffix: bytes):
    path, _ = evidence
    with path.open("ab") as events:
        events.write(suffix)
    with pytest.raises(ValueError, match=r"partial event|unexpected trailing"):
        complete(tmp_path, PLAN, 2, 17, END)


def test_hard_failure_in_server_log_invalidates_clean_events(tmp_path: Path, evidence: tuple[Path, list[Row]]):
    path, _ = evidence
    (path.parent / "server-17-07-B-deployed.log").write_text("Traceback\n")
    with pytest.raises(ValueError, match="server log error"):
        complete(tmp_path, PLAN, 2, 17, END)


def test_mixed_full_legs_do_not_make_a_pair(tmp_path: Path, evidence: tuple[Path, list[Row]]):
    path, rows = evidence
    _, fresh = _attempt(tmp_path, 18)
    _write(path, rows[:16] + fresh[16:])
    with pytest.raises(ValueError, match="foreign event"):
        complete(tmp_path, PLAN, 2, 17, END)


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (0, "plan_id", "other"),
        (7, "attempt", 18),
        (16, "leg", 2),
        (8, "arm", "A"),
        (9, "block", 1),
        (15, "config", "one-slot"),
        (8, "kind", "guard"),
        (23, "kind", "failure"),
        (1, "version", True),
        (2, "request_instance", "5:91"),
        (6, "sequence", 98),
        (11, "monotonic_ns", 2),
        (3, "utc", "bad"),
        (0, "payload.command", ["wrong"]),
        (8, "payload.log", "../foreign"),
        (0, "payload.scenarios", ["mixed", "short"]),
        (1, "payload.status", 500),
        (2, "payload.finish", None),
        (4, "payload.error", "disconnect"),
        (5, "payload.input_sha256", "d" * 64),
        (9, "payload.bad", ["failed"]),
        (10, "payload.run", 5),
        (10, "payload.response_sha256", "0" * 64),
        (10, "payload.arrivals_ns", []),
        (10, "payload.seconds", float("nan")),
        (11, "payload.process_after", "105:777"),
        (6, "payload.before", {}),
        (7, "payload.failures", ["bad"]),
        (15, "payload.mem_low_gib", 4),
        (15, "payload.swapped_pages", 5),
        (31, "payload.engine", {"cards": "1", "pid": "108"}),
    ],
)
def test_invalid_event_cannot_be_sealed(
    tmp_path: Path, evidence: tuple[Path, list[Row]], index: int, key: str, value: Any
):
    path, rows = evidence
    if key.startswith("payload."):
        rows[index]["payload"][key.split(".")[1]] = value
    else:
        rows[index][key] = value
    _write(path, rows)
    with pytest.raises(ValueError, match="invalid block evidence"):
        complete(tmp_path, PLAN, 2, 17, END)
    assert not (path.parent / "receipt.json").exists()


@pytest.mark.parametrize(
    ("location", "cards"),
    [
        ("before", "1"),
        ("before", "02"),
        ("before", "2 "),
        ("before", "+2"),
        ("before", "2.0"),
        ("before", True),
        ("before", 2.0),
        ("before", None),
        ("after", "1"),
        ("end", "1"),
    ],
)
def test_exact_topology_at_each_boundary(
    tmp_path: Path, evidence: tuple[Path, list[Row]], location: str, cards: object
):
    path, rows = evidence
    sample = rows[7]["payload"] if location == "end" else rows[3]["payload"][location]
    sample["engine"] = dict(sample["engine"], cards=cards)
    _write(path, rows)
    with pytest.raises(ValueError, match="unexpected card count"):
        complete(tmp_path, PLAN, 2, 17, END)


@pytest.mark.parametrize("cards", ["1", 1, True])
def test_single_device_is_not_a_boolean(tmp_path: Path, cards: str | int):
    single = replace(PLAN, profile=replace(PROFILE, devices=("second",)))
    freeze(tmp_path, single)
    path, rows = _attempt(tmp_path)
    for row in rows:
        row["plan_id"] = single.plan_id
        payload = row["payload"]
        if row["kind"] == "scenario_counters":
            for key in ("before", "after"):
                payload[key]["engine"]["cards"] = cards
        elif row["kind"] == "end":
            payload["engine"]["cards"] = cards
    _write(path, rows)
    if cards is True:
        with pytest.raises(ValueError, match="unexpected card count"):
            complete(tmp_path, single, 2, 17, END)
    else:
        complete(tmp_path, single, 2, 17, END)
        assert recover(tmp_path, single, 2, 17, NOW) == (SHORT, MIXED)


@pytest.mark.parametrize("baseline_ms", [800, 500, 400])
def test_retain_slower_candidate(tmp_path: Path, evidence: tuple[Path, list[Row]], baseline_ms: int):
    path, rows = evidence
    for index in (2, 26):
        request = rows[index]["payload"]
        sent = request["finish_ns"] - baseline_ms * 1_000_000
        request.update(send_ns=sent, arrivals_ns=[sent + 100_000_000], ttft=0.1, seconds=baseline_ms / 1000)
    _write(path, rows)
    if baseline_ms == 400:
        # Both B legs take more than twice A's time. The hard stop must survive a restart.
        with pytest.raises(CandidateFailure, match="run 6: short"):
            complete(tmp_path, PLAN, 2, 17, END)
        with pytest.raises(CandidateFailure, match="run 7: short"):
            recover(tmp_path, PLAN, 2, 17, NOW)
    else:
        complete(tmp_path, PLAN, 2, 17, END)
        assert recover(tmp_path, PLAN, 2, 17, NOW) == (SHORT, MIXED)
    receipt = json.loads((path.parent / "receipt.json").read_bytes())
    assert receipt["slower"] == ["short"]
    assert len(receipt["candidate_failures"]) == (2 if baseline_ms == 400 else 0)


@pytest.mark.parametrize("part", ["events", "log", "receipt", "plan", "end"])
def test_recheck_sealed_bytes(tmp_path: Path, evidence: tuple[Path, list[Row]], part: str):
    path, rows = evidence
    complete(tmp_path, PLAN, 2, 17, END)
    if part == "events":
        rows[1]["utc"] = "2026-01-02T00:00:00Z"
        _write(path, rows)
    elif part == "log":
        (path.parent / "server-17-06-B-deployed.log").write_text("other valid log")
    elif part == "receipt":
        (path.parent / "receipt.json").write_bytes(b'{"version":1')
    elif part == "end":
        receipt = path.parent / "receipt.json"
        receipt.write_bytes(receipt.read_bytes().replace(b'"pages":6', b'"pages":4'))
    else:
        (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match=r"receipt mismatch|invalid receipt|comparison changed"):
        recover(tmp_path, PLAN, 2, 17, NOW)


@pytest.mark.parametrize(
    "boundary",
    [
        Boundary(False, 55, 8),
        Boundary(True, 55, 11),
        Boundary(True, 101, 8),
        Boundary(True, 39, 8),
        Boundary(True, 55, 5),
    ],
)
def test_guard_must_continue_across_reservations(tmp_path: Path, evidence: tuple[Path, list[Row]], boundary: Boundary):
    with pytest.raises(ValueError, match="ineligible"):
        complete(tmp_path, PLAN, 2, 17, Boundary(False, 40, 6))
    complete(tmp_path, PLAN, 2, 17, END)
    with pytest.raises(
        ValueError, match=r"ineligible|cumulative swap limit exceeded|time cap exceeded|guard totals reset"
    ):
        recover(tmp_path, PLAN, 2, 17, boundary)


def test_identity_is_rebuilt_at_admission(tmp_path: Path, evidence: tuple[Path, list[Row]]):
    complete(tmp_path, PLAN, 2, 17, END)
    changes = [
        replace(PLAN, run_id="fresh"),
        replace(PLAN, base="a" * 40),
        replace(PLAN, head="b" * 40),
        replace(PLAN, runner="c" * 40),
        replace(PLAN, build_a="a" * 64),
        replace(PLAN, build_b="b" * 64),
        replace(PLAN, toolchain="c" * 64),
        replace(PLAN, dependencies="d" * 64),
        replace(PLAN, image="e" * 64),
        replace(PLAN, fixtures="f" * 64),
        replace(PLAN, target=81),
        replace(PLAN, cap=None),
        replace(PLAN, objective="prompt"),
        replace(PLAN, limits="tight"),
        replace(PLAN, argv=("verify",)),
        replace(PLAN, cases=(LEFT, MIXED, SHORT, RIGHT)),
        replace(PLAN, cases=(LEFT, replace(SHORT, workload="long"), MIXED, RIGHT)),
        replace(PLAN, cases=(replace(LEFT, setup=replace(SETUP, seed="new")), SHORT, MIXED, RIGHT)),
        replace(PLAN, cases=(replace(LEFT, setup=replace(SETUP, warmup="none")), SHORT, MIXED, RIGHT)),
        replace(PLAN, served=(SINGLE, replace(PAIR, command_b=("new",)), SINGLE)),
    ]
    for profile in (
        replace(PROFILE, devices=("second", "first")),
        replace(PROFILE, devices=("first",)),
        replace(PROFILE, driver="new"),
        replace(PROFILE, runtime="new"),
        replace(PROFILE, host="new"),
        replace(PROFILE, affinity="new"),
        replace(PROFILE, transport="staged"),
        replace(PROFILE, build="other"),
    ):
        changes.append(replace(PLAN, profile=profile))
    for changed in changes:
        with pytest.raises(ValueError, match="comparison changed"):
            recover(tmp_path, changed, 2, 17, NOW)

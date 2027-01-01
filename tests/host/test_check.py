"""tools/check.py's verdicts and request bodies, on runs written in the test."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tools import check, check_coverage, verify_judge, verify_pieces
from tools import verify_metrics as vm
from tools.check import (
    Client,
    Run,
    against_a,
    apart,
    draft_acceptance,
    drift,
    reference_body,
    run_scenario,
    slower,
)
from tools.verify_execution import observe

ROOT = Path(__file__).resolve().parents[2]


def run(arm: str, seconds: dict[str, float], swapped: int = 0) -> Run:
    r = Run(1, arm, "deployed", tuple(seconds), swapped_pages=swapped, configured="off", drafter="off")
    r.requests = [
        {"scenario": s, "seconds": t, "ttft": t / 10, "decode_tps": 500 / t, "tokens": 512} for s, t in seconds.items()
    ]
    return r


def test_long_first_token_allows_one_percent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path)
    baseline = run("A", {"long": 1000})
    runner.base = [baseline]
    with patch.object(runner, "served", return_value=baseline) as fresh, patch.object(runner, "save_base"):
        assert "long pass" in runner.long_against_main(run("B", {"long": 1010}))
        fresh.assert_not_called()
        with pytest.raises(check.Stop, match="long: first token"):
            runner.long_against_main(run("B", {"long": 1011}))
        fresh.assert_called_once()


@pytest.mark.parametrize(
    ("claim", "operations", "cached"),
    [
        ("decode", "kl edges long long-two", False),
        ("decode", "kl edges long long-two", True),
        ("prompt", "prompt kl kl-prompt-512 edges long-two", True),
        ("near-full", "near-full kl edges long", True),
    ],
)
def test_piece_verdict_matches_uninterrupted_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claim: str, operations: str, cached: bool
):
    args = ["--test-profile", "qwen4", "--claim", claim, "--rounding", "--skip", "same-tokens=reason"]
    calls: list[str] = []

    def serve(runner: check.Check, arm: str, config: str, scenarios: list[str], **_: object):
        calls.append(arm + ":" + scenarios[0])
        leg = run(arm, {s: 10 if arm == "A" else 8 for s in scenarios})
        leg.n = len(runner.runs) + 1
        leg.config = config
        if config == "fixed":
            leg.work["fixed"] = dict(plan_hash=1, experts_cached=1, deltas=dict.fromkeys(verify_judge.WORK_COUNTERS, 1))
            leg.work["fixed"]["deltas"].update(swapped_out_pages=0, swap_rounds_skipped=0)
            leg.requests[0].update(sha="same", finish="length")
        runner.runs.append(leg)
        return leg

    def kl(_: check.Check, prompt: int = 0):
        calls.append(f"kl:{prompt}")
        return check.Step("KL", str(prompt), "pass")

    stored = [run("A", dict.fromkeys(check.QUICK, 10))] if cached else []
    host = {"swap_used_gib": 0}
    with (
        patch.object(check.Check, "fingerprint", side_effect=host.copy),
        patch.object(check.Check, "load_base", side_effect=stored.copy),
        patch.object(check.Check, "served", serve),
        patch.object(check.Check, "ctest", return_value="passed"),
        patch.object(check.Check, "kl_ab", kl),
    ):
        whole = parse_check(monkeypatch, tmp_path, *args)
        whole.sequence()
        expected = calls.copy()
        calls.clear()
        if cached and claim == "decode":
            # A matching stored long would save a load, but the host moves before we use it.
            stored.append(run("A", {"long": 10}))
        store = tmp_path / "baseline.json"
        passed: tuple[Path, ...] = ()
        worker = None
        name = "gpu"
        for op in f"gpu matvec quick quick-fixed {operations} one-card".split():
            assert name == op
            worker = parse_check(monkeypatch, tmp_path / op, *args)
            if cached:
                worker.store = store
            if op == "kl":
                host["swap_used_gib"] += 3
            if op == "one-card":
                store.write_text("another check")
            verify_pieces.run_check(worker, passed, name)
            if op == "long" and cached and claim == "decode":
                assert json.loads(store.read_text())["host"] == host
            passed += (worker.out,)
            name = json.loads((worker.out / "check.json").read_text())["next"]
        assert name is None
        assert calls == expected
        assert calls[:2] == ["A:short", "B:short"]
        assert store.read_text() == "another check"
        assert worker is not None
        assert worker.steps == whole.steps
        assert worker.verdict == whole.verdict == "pass, with edges not run"


@pytest.mark.parametrize("claim", [False, True])
def test_decision_runs_edges_before_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claim: bool):
    runner = parse_check(monkeypatch, tmp_path, *(["--claim", "decode"] if claim else []))
    legs = [run(arm, dict.fromkeys(check.QUICK, 10)) for arm in "ABBA"]
    if not claim:
        for row in legs[0].requests:
            row["decode_tps"] *= 1.3
        for row in legs[-1].requests:
            row["decode_tps"] /= 1.3
    with (
        patch.object(runner, "preflight"),
        patch.object(runner, "step2", return_value=check.Step("GPU", "mock", "pass")),
        patch.object(runner, "_first_quick", return_value=legs),
        patch.object(runner, "round", return_value=legs.copy()),
        patch.object(runner, "step5", return_value=check.Step("edges", "mock", "pass")) as edges,
        patch.object(runner, "summary"),
        patch("tools.check.head", return_value="revision"),
        patch("tools.verify_report.write_check"),
    ):
        assert runner.main() == 4
    edges.assert_called_once()
    assert runner.verdict == "needs a decision"


def test_apart_needs_every_run_of_one_arm_to_beat_every_run_of_the_other():
    assert apart([10.0, 10.2, 10.1, 10.3], [9.8, 9.9, 9.7, 9.9]) == 1
    assert apart([9.8, 9.9], [10.0, 10.1]) == -1
    assert apart([10.0, 10.2, 10.1, 10.3], [9.8, 10.1, 9.7, 9.9]) == 0


@pytest.mark.parametrize(
    ("times", "count"), [([10.5, 10], 4), ([12.46, 10, 10, 10], 8), ([11, 11, 11, 11], 8), ([20.1], 2)]
)
def test_quick_round_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: list[float], count: int):
    runner = parse_check(monkeypatch, tmp_path)
    legs: list[str] = []
    delays = iter(times)

    def served(arm: str, *_: object, **kwargs: object) -> Run:
        legs.append(arm)
        duration = 10 if arm == "A" else next(delays)
        return run(arm, {"short": 6, "four": duration, "mixed": duration if times[-1] == 11 else 13})

    with patch.object(runner, "fingerprint", return_value={}), patch.object(runner, "served", side_effect=served):
        if times[-1] == 10:
            assert runner.step3()[0].verdict == "pass"
        elif count == 8:
            with pytest.raises(check.Stop, match=r"quick: regression"):
                runner.step3()
        else:
            with pytest.raises(check.CandidateStop, match=r"four: 20\.1 s"):
                runner.step3()
    assert "".join(legs) == "ABBAABBA"[:count]


def test_against_a_fails_twice_the_time_and_a_gib_more_swap():
    a = run("A", {"short": 6.3, "four": 12.8}, swapped=14_499)
    assert against_a(a, run("B", {"short": 6.3, "four": 12.9}, swapped=0)) == []
    assert len(against_a(a, run("B", {"short": 13.0, "four": 12.9}))) == 1
    assert len(against_a(a, run("B", {"short": 6.3, "four": 12.9}, swapped=14_499 + (1 << 18) + 1))) == 1


def test_against_a_leaves_out_a_scenario_a_failed_run_did_not_reach():
    a = run("A", {"short": 6.3, "four": 12.8, "mixed": 16.5})
    b = run("B", {"short": 6.3, "four": 12.9})
    b.scenarios = ("short", "four", "mixed")
    assert against_a(a, b) == []
    assert against_a(b, a) == []


def test_reference_body_tags_the_first_message_and_wraps_tool_calls():
    rows = [json.loads(x) for x in (ROOT / "reference/messages.jsonl").read_text().splitlines() if x.strip()]
    messages = {r["id"]: r for r in rows}
    body = reference_body(messages, "agent-turn2", "four", 512)
    assert body["messages"][0]["content"].startswith("Request four.\n")
    assert body["max_tokens"] == 512
    messages_out: list[dict[str, Any]] = body["messages"]
    calls: list[dict[str, Any]] = []
    for m in messages_out:
        calls += m.get("tool_calls") or []
    assert calls
    assert all(c["type"] == "function" and "function" in c for c in calls)
    assert messages["agent-turn2"]["messages"][0]["content"] in body["messages"][0]["content"]


def test_slower_needs_every_b_run_slower_than_every_a_run():
    a = [run("A", {"short": 6.2, "four": 13.1}), run("A", {"short": 6.2, "four": 13.2})]
    b = [run("B", {"short": 6.4, "four": 12.0}), run("B", {"short": 6.5, "four": 13.5})]
    assert slower(a, b, ("short", "four")) == ["short"]


def test_drift_lets_small_moves_stand_and_names_large_ones():
    then = {
        "mem_avail_gib": 56.0,
        "swap_used_gib": 3.0,
        "cpu_busy": 0.02,
        "governor": "powersave",
        "card0_free_gib": 23.9,
    }
    assert drift(then, then | {"mem_avail_gib": 52.0, "cpu_busy": 0.1}) == []
    moved = drift(then, then | {"card0_free_gib": 1.3, "governor": "performance", "cpu_busy": 0.6})
    assert len(moved) == 3
    assert moved[0].startswith("card0_free_gib")


def test_a_stored_run_gives_the_same_verdict_inputs():
    a = run("A", {"short": 6.2, "four": 13.1}, swapped=7)
    back = Run.from_stored(json.loads(json.dumps(a.stored())))
    assert back.seconds("four") == 13.1
    assert back.first_token("short") == a.first_token("short")
    assert back.swapped_pages == 7


def test_same_code_screen_keeps_hard_limits_without_repeating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner = parse_check(monkeypatch, tmp_path)
    runner.impact = check.verify_judge.SAME
    runner._configured[runner.a] = {"configured_drafter": "off"}  # pyright: ignore[reportPrivateUsage]
    stored = run("A", dict.fromkeys(check.QUICK, 10.0))
    with (
        patch.object(runner, "fingerprint", return_value={}),
        patch.object(runner, "load_base", return_value=[stored]),
        patch.object(runner, "served", return_value=run("B", dict.fromkeys(check.QUICK, 12.46))) as serve,
    ):
        runner.step3()
        assert serve.call_count == 2
        assert runner.decisions[-1].regression == "not compared"
        serve.return_value = run("B", dict.fromkeys(check.QUICK, 21.0))
        with pytest.raises(check.Stop, match="against A"):
            runner.step3()
        runner.impact = check.verify_judge.UNKNOWN
        with patch.object(runner, "round", return_value=[stored] * 4) as fresh:
            runner._first_quick()  # pyright: ignore[reportPrivateUsage]
            fresh.assert_called_once_with("deployed", check.QUICK)


def test_draft_acceptance_uses_only_this_scenarios_verified_tokens():
    before = {"layer_drafts": 100, "layer_accepted": 70, "lookup_drafts": 9, "lookup_accepted": 6}
    after = before | {"layer_drafts": 104, "layer_accepted": 71}
    snapshots = iter([(200, {"engine": {"pid": str(os.getpid())}, "core": core}) for core in (before, after)])
    rows: list[dict[str, Any]] = []
    client = Client(0, run("B", {}), rows.append)
    with patch.object(client, "get", side_effect=snapshots) as get, patch.object(client, "send") as send:
        run_scenario("short", client, {"gpqa-1": {"messages": [{"content": "hello"}]}}, ROOT)
    assert get.call_count == 2
    send.assert_called_once()
    assert rows[0]["scenario"] == "short"
    assert rows[0]["draft_acceptance"] == {
        "layer": {"verified": 4, "accepted": 1, "rate": 0.25},
        "lookup": {"verified": 0, "accepted": 0, "rate": None},
    }
    assert draft_acceptance(vm.scenario_work(vm.Snapshot("p", after), vm.Snapshot("p", before))) is None
    assert draft_acceptance(vm.scenario_work(vm.Snapshot("p", {}), vm.Snapshot("p", after))) is None


def parse_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *args: str) -> check.Check:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check.py",
            "--a",
            str(tmp_path),
            "--model",
            "model.gguf",
            "--out",
            str(tmp_path / "out"),
            "--mem-floor",
            "0",
            *args,
        ],
    )
    with (
        patch.object(check.Check, "main", autospec=True, return_value=0) as run_check,
        pytest.raises(SystemExit) as exc,
    ):
        check.main()
    assert exc.value.code == 0
    return run_check.call_args.args[0]  # type: ignore[reportAny]


def test_control_reads_only_the_frozen_coding_history(tmp_path: Path):
    read = check._control_request  # pyright: ignore[reportPrivateUsage]
    body = {"messages": [{"role": "user", "content": "Review this change."}], "tools": []}
    line = json.dumps(body).encode()
    source = tmp_path / "requests.jsonl"
    source.write_bytes(b"{}\n" + line + b"\n")
    selection: check.Rec = {
        "requests_sha256": check.sha256(source),
        "cases": [
            {"class": "short-tools", "turns": [{}]},
            {"class": "reasoning-edit", "id": "edit", "turns": [{"input_sha256": hashlib.sha256(line).hexdigest()}]},
        ],
    }
    (tmp_path / "workloads").mkdir()
    (tmp_path / "workloads/selection.json").write_text(json.dumps(selection))
    pid, request = read(str(source), tmp_path)
    assert pid == "edit"
    assert request == body | {"max_tokens": 128}
    assert json.loads(check.request_bytes(request))["temperature"] == 0
    source.write_bytes(line)
    with pytest.raises(ValueError, match="frozen"):
        read(str(source), tmp_path)


def test_control_collects_single_request_work():
    name = check.CONTROL
    client = Client(0, run("A", {}), MagicMock())
    recent = [{"request_id": f"1:{name}:edit:alone:1", "prompt_pieces": [20, 12]}]
    snapshots: list[tuple[check.Rec, vm.Snapshot]] = [
        ({}, vm.Snapshot("process", {"steps": 10})),
        ({"recent": recent}, vm.Snapshot("process", {"steps": 137, "plan_hash": 8, "experts_cached": 5})),
    ]
    body: check.Body = {"max_tokens": 128, "messages": []}
    with (
        patch.object(client, "snapshot", side_effect=snapshots),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.return_value = _response({"prompt_tokens": 32, "completion_tokens": 128})
        messages = {name: {"id": "edit", "body": body}}
        assert check.scenario_requests(name, messages, ROOT) == (("alone", "edit", body),)
        run_scenario(name, client, messages, ROOT)
    assert len(client.run.requests) == 1
    assert client.run.requests[0]["id"] == "edit"
    work = client.run.work[name]
    assert work["prompt_pieces"] == [20, 12]
    assert work["plan_hash"] == 8
    assert work["experts_cached"] == 5
    assert work["deltas"]["steps"] == 127


def test_control_refuses_overrides(monkeypatch: pytest.MonkeyPatch):
    args = ["check.py", "--a", ".", "--out", ".", "--controlled-long", "long-255k", "--engine-arg=--draft-max=8"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2


def test_control_uses_one_fresh_round_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--controlled-long", "long-255k", "--pause", "0")
    normal = parse_check(monkeypatch, tmp_path)
    for arm in "AB":
        args = runner.command(arm, "one-slot")
        for flag in ("--no-draft", "--fixed-work", "--deterministic", "--checkpoints=0"):
            assert f"--engine-arg={flag}" in args
            assert f"--engine-arg={flag}" not in normal.command(arm, "one-slot")
    assert check.CONTROL not in check.STANDARD
    with (
        patch.object(check, "_model"),
        patch.object(check, "head", return_value="test"),
        patch.object(check.Check, "served", autospec=True, side_effect=_control_leg) as serve,
    ):
        assert runner.main() == 0
    assert serve.call_count == 4
    assert [r.arm for r in runner.runs] == list("ABBA")
    source = json.loads((ROOT / "reference/check/long-255k.json").read_text())
    assert runner.messages[check.CONTROL]["body"] == check.file_body(source, 128)
    summary = (runner.out / "summary.md").read_text()
    assert "diagnostic only" in summary
    assert "matching work" in summary
    assert "First token" in summary
    assert "Prompt, s" in summary
    assert "Decode, tokens/s" in summary
    assert not (runner.out / "pr.md").exists()


def _control_leg(runner: check.Check, arm: str, config: str, scenarios: tuple[str, ...], **_: object):
    assert config == "one-slot"
    assert scenarios == (check.CONTROL,)
    leg = run(arm, {check.CONTROL: 10.0})
    leg.n = len(runner.runs) + 1
    leg.config = config
    leg.requests[0].update(id="long", prompt_tokens=32, sha="same", tokens=128, finish="length")
    deltas: dict[str, int] = {k: 0 for k in verify_judge.WORK_COUNTERS}
    deltas.update(
        prompt_ns=900_000_000, prompt_rows=32, prompt_chunks=2, steps=127, draft_passes=127, swapped_out_pages=0
    )
    leg.work[check.CONTROL] = dict(plan_hash=1, experts_cached=1, deltas=deltas, prompt_pieces=[20, 12])
    runner.runs.append(leg)
    return leg


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("drafter", "dflash"),
        ("lookup_drafts", 1),
        ("layer_drafts", 1),
        ("steps", 126),
        ("swap_rounds_skipped", 1),
        ("sha", "different"),
        ("tokens", 127),
        ("plan_hash", 2),
        ("prompt_pieces", [16, 16]),
        ("prompt_ns", None),
        ("swapped_out_pages", verify_judge.SWAP_RETRY),
    ],
)
def test_control_rejects_changed_work_without_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, value: object
):
    runner = parse_check(monkeypatch, tmp_path, "--controlled-long", "long-255k")

    def leg(*args: Any, **kwargs: Any):
        r = _control_leg(*args, **kwargs)
        if r.n == 2:
            work = r.work[check.CONTROL]
            if key == "drafter":
                r.drafter = str(value)
            elif key in r.requests[0]:
                r.requests[0][key] = value
            elif key in work:
                work[key] = value
            else:
                work["deltas"][key] = value
        return r

    with (
        patch.object(check, "_model"),
        patch.object(check, "head", return_value="test"),
        patch.object(check.Check, "served", autospec=True, side_effect=leg),
    ):
        code = runner.main()
    if key == "swapped_out_pages":
        assert code == 4
        assert len(runner.runs) == 4
        assert "inconclusive" in runner.verdict
    else:
        assert code == 1
        assert len(runner.runs) == 2
        assert "not compared" in runner.verdict
        assert not runner.steps


@pytest.mark.parametrize("cache", [None, "ENGINE_MTP_CACHE_DIR", "ENGINE_CACHE_DIR"])
def test_served_preserves_check_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache: str | None):
    monkeypatch.delenv("ENGINE_CACHE_DIR", raising=False)
    monkeypatch.delenv("ENGINE_MTP_CACHE_DIR", raising=False)
    if cache:
        monkeypatch.setenv(cache, str(tmp_path / "shared"))
    runner = parse_check(monkeypatch, tmp_path)
    expected = os.environ | {
        "ENGINE_EXPECT_GPUS": str(runner.devices),
        "ENGINE_LIBRARY": str(runner.b / "build/core/libengine.so"),
        "C0VEN_TOKEN_TIMING": "1",
    }
    with (
        patch.object(check.subprocess, "Popen", side_effect=FileNotFoundError("no server")) as launch,
        pytest.raises(FileNotFoundError, match="no server"),
    ):
        runner.served("B", "deployed", ())
    assert launch.call_args.kwargs["env"] == expected
    assert not list(runner.out.glob("cache-*"))


def test_verification_one_card_mask_is_narrow_and_leaves_ordinary_checks_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    runner = parse_check(monkeypatch, tmp_path)
    assert runner._gpu_env(one_card=True)["ZE_AFFINITY_MASK"] == "2"  # pyright: ignore[reportPrivateUsage]
    bound = runner.for_attempt(tmp_path / "attempt", "1" * 64, 1, 1, one_card_mask="7")
    assert bound._gpu_env(one_card=True)["ZE_AFFINITY_MASK"] == "7"  # pyright: ignore[reportPrivateUsage]
    for invalid in ("", "3", "2,7", "7.0"):
        with pytest.raises(check.Blocked):
            runner.for_attempt(tmp_path / "attempt", "1" * 64, 1, 1, one_card_mask=invalid)._gpu_env(one_card=True)  # pyright: ignore[reportPrivateUsage]
    assert runner._gpu_env(one_card=True)["ZE_AFFINITY_MASK"] == "2"  # pyright: ignore[reportPrivateUsage]
    monkeypatch.delenv("ZE_AFFINITY_MASK")
    single = parse_check(monkeypatch, tmp_path, "--devices", "1")
    bound = single.for_attempt(tmp_path / "single", "1" * 64, 1, 1, one_card_mask="0")
    assert bound._gpu_env(one_card=True)["ZE_AFFINITY_MASK"] == "0"  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("existing", [False, True])
def test_private_outputs_before_first_write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing: bool):
    with patch.object(check.time, "time_ns", return_value=42):
        runner = parse_check(monkeypatch, tmp_path, "--pause", "0")
    events = runner.out / "events.jsonl"
    log = runner.out / "server-42-01-B-deployed.log"
    if existing:
        for path in (events, log):
            path.write_bytes(b"prior\n")
            path.chmod(0o666)
    encode = vm.Event.to_json

    def before_write(event: vm.Event):
        assert stat.S_IMODE(events.stat().st_mode) == 0o600
        return encode(event)

    def launch(*args: object, **kwargs: Any):
        output = kwargs["stdout"]
        info = os.fstat(output.fileno())
        assert stat.S_IMODE(info.st_mode) == 0o600
        assert info.st_size == 0
        output.write(b"private log\n")
        events.chmod(0o644)  # Each subsequent append must secure its reopened descriptor too.
        raise FileNotFoundError("no server")

    mask = os.umask(0)
    try:
        with (
            patch.object(vm.Event, "to_json", before_write),
            patch.object(check.subprocess, "Popen", side_effect=launch),
            pytest.raises(FileNotFoundError, match="no server"),
        ):
            runner.served("B", "deployed", ())
    finally:
        os.umask(mask)
    assert log.read_bytes() == b"private log\n"
    lines = events.read_text().splitlines()
    if existing:
        assert lines.pop(0) == "prior"
    assert [json.loads(line)["kind"] for line in lines] == ["start", "failure"]
    assert stat.S_IMODE(events.stat().st_mode) == stat.S_IMODE(log.stat().st_mode) == 0o600


@pytest.mark.parametrize("filename", ["events.jsonl", "server-42-01-B-deployed.log"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "directory"])
def test_private_outputs_refuse_unsafe_destinations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filename: str, kind: str
):
    with patch.object(check.time, "time_ns", return_value=42):
        runner = parse_check(monkeypatch, tmp_path)
    target = tmp_path / "other"
    target.write_bytes(b"preserve me")
    target.chmod(0o644)
    path = runner.out / filename
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "hardlink":
        path.hardlink_to(target)
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    original = path.lstat()
    with patch.object(check.subprocess, "Popen") as launch, pytest.raises(check.Blocked, match=re.escape(filename)):
        runner.served("B", "deployed", ())
    launch.assert_not_called()
    assert path.lstat().st_mode == original.st_mode
    assert target.read_bytes() == b"preserve me"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def _response(usage: check.Rec | None = None):
    reply = MagicMock(status=200)
    chunks: list[check.Rec] = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"reasoning_content": "private reasoning"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    if usage is not None:
        chunks.append({"choices": [], "usage": usage})
    reply.__iter__.return_value = [b"data: " + json.dumps(chunk).encode() for chunk in chunks] + [b"data: [DONE]"]
    return reply


@pytest.mark.parametrize("profile", ["flash-next", "qwen4"])
def test_dflash_rejects_an_unpinned_vocabulary(profile: str, tmp_path: Path):
    (tmp_path / "model.safetensors").touch()
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "draft-vocab.u32").write_bytes((42).to_bytes(4, "little"))
    drafter = check._drafter  # pyright: ignore[reportPrivateUsage]
    with patch.object(check, "_verify_model_file"), pytest.raises(check.Stop, match="unpinned drafter vocabulary"):
        drafter("draft", tmp_path, profile, check.fixtures.Digests())


def test_runtime_drafting_reads_only_an_explicit_provider():
    runtime_drafting = check._runtime_drafting  # pyright: ignore[reportPrivateUsage]
    open_line = (
        "2026-01-01 00:00:00,001 engine.native core open: 2 card(s), 6 experts per layer, prompt chunk 64, "
        "drafting 1, images up to 0 tokens, swaps 1, 1.0 s"
    )
    assert runtime_drafting(open_line + "\nengine: drafter: dflash\n")["actual_drafter"] == "dflash"
    assert runtime_drafting(open_line + "\nengine: drafter: mtp\n")["actual_drafter"] == "mtp"
    assert runtime_drafting(open_line)["actual_drafter"] is None
    assert runtime_drafting(open_line + "\nengine: drafter: dflash\nengine: drafter: mtp\n")["actual_drafter"] is None
    off = open_line.replace("drafting 1", "drafting 0")
    assert runtime_drafting(off + "\nengine: drafter: dflash\n")["actual_drafter"] == "off"


def test_served_events(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--pause", "0")
    engine = {"cards": "2", "pid": str(os.getpid()), "experts_cached": "32"}
    before = {
        "layer_drafts": 5,
        "layer_accepted": 3,
        "lookup_drafts": 7,
        "lookup_accepted": 2,
        "rounds": 11,
        "round_ns": 100,
        "major_faults": 8,
    }
    after = {
        "layer_drafts": 14,
        "layer_accepted": 9,
        "lookup_drafts": 10,
        "lookup_accepted": 4,
        "rounds": 15,
        "round_ns": 12_000_100,
        "major_faults": 10,
    }
    usage = {"completion_tokens": 7, "prompt_tokens": 21, "prompt_tokens_details": {"cached_tokens": 15}}
    gaps = {"count": 6, "p50_ns": 1, "p95_ns": 2, "p99_ns": 3, "max_ns": 4}
    recent = [{"request_id": "1:short:gpqa-1:alone:2", "receive_gaps_ns": gaps, "prompt_pieces": [21]}]
    snapshots = [
        (200, {"engine": engine, "core": {}}),
        (200, {"engine": engine, "core": before}),
        (200, {"engine": engine, "core": after, "recent": recent}),
    ]
    with (
        patch.object(check, "head", return_value="test"),
        patch.object(check.subprocess, "Popen") as spawn,
        patch.object(check, "client_ready", return_value=True),
        patch.object(check, "stop_tree"),
        patch.object(Client, "get", side_effect=snapshots) as get,
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        spawn.return_value.poll.return_value = None
        connection.return_value.getresponse.side_effect = [_response(), _response(usage)]
        run = runner.served("A", "deployed", ["short"], block=4, leg=4)
    assert not run.failures
    assert get.call_count == 3
    events = [vm.Event.from_json(line) for line in (runner.out / "events.jsonl").read_text().splitlines()]
    assert [e.kind for e in events] == ["start", "warm-up", "request", "scenario_counters", "end"]
    assert [e.sequence for e in events] == [0, 1, 2, 3, 4]
    assert (runner.out / "events.jsonl").stat().st_mode & 0o077 == 0
    assert {(e.arm, e.block, e.leg) for e in events} == {("A", 4, 4)}
    assert len({(e.plan_id, e.attempt) for e in events}) == 1
    start, warm, req, counters, end = [json.loads(e.to_json())["payload"] for e in events]
    assert start["requested_drafter"] is None
    assert end["actual_drafter"] is end["drafting_enabled"] is None
    assert warm["usage"] is warm["tokens"] is warm["decode_tps"] is None
    assert req["usage"] == usage
    assert req["decode_policy"] == "complete"
    results = [json.loads(line) for line in (runner.out / "results.jsonl").read_text().splitlines()]
    assert [row["decode_policy"] for row in results if "decode_tps" in row] == ["complete", "complete"]
    assert req["path"] == connection.return_value.request.call_args.args[1] == "/v1/chat/completions"
    assert req["tokens"] == req["completion_tokens"] == 7
    assert req["timing"]["chunk_gaps_ns"]["count"] == 1
    assert req["timing"]["emission_gaps_ns"] is None
    assert req["receive_gaps_ns"] == gaps
    assert req["prompt_pieces"] == [21]
    request_obs = observe("events", events[2])
    counters_obs = observe("events", events[3])
    assert request_obs.receive_gaps_ns == vm.Gaps(6, 1, 2, 3, 4)
    assert counters_obs.prompt_pieces == (21,)
    assert req["finish"] == "tool_calls"
    assert req["deltas"][1]["tool_calls"][0]["function"]["name"] == "read"
    assert req["input_sha256"] == hashlib.sha256(connection.return_value.request.call_args.args[2]).hexdigest()
    expected = b'[{"reasoning_content":"private reasoning"},{"tool_calls":[{"function":{"name":"read"},"index":0}]}]'
    assert req["response_sha256"] == hashlib.sha256(expected).hexdigest()
    assert "before" not in req
    assert "work" not in req
    assert counters["before"]["core"] == before
    assert counters["after"]["core"] == after
    assert counters["work"]["accepted_per_window"] == 2
    assert counters["work"]["wall_ms_per_window"] == 3
    assert counters["work"]["layer"]["verified"] == 9
    assert counters["work"]["deltas"]["steps"] is None
    assert counters["makespan_ns"] == req["finish_ns"] - req["send_ns"]
    assert counters["prompt_pieces"] == [21]
    host = json.loads((runner.out / "host-01.json").read_text())
    assert (host["requested"], host["requested_count"]) == ("auto", 2)
    assert host["before"] == host["after"] == engine
    metrics = json.loads((runner.out / "metrics-01-short.json").read_text())
    assert metrics["before"]["core"] == before
    assert metrics["after"]["core"] == after
    for filename in ("summary.md", "results.jsonl"):
        assert "private reasoning" not in (runner.out / filename).read_text()


def _leg(runner: check.Check, arm: str, cards: str, rounds: int) -> Run:
    engine = {"cards": cards, "pid": str(os.getpid()), "experts_cached": "32"}
    usage = {"completion_tokens": 7, "prompt_tokens": 21}
    snapshots = [
        (200, {"engine": engine, "core": {}}),
        (200, {"engine": engine, "core": {"rounds": 1}}),
        (200, {"engine": engine, "core": {"rounds": rounds}}),
    ]
    with (
        patch.object(check, "head", return_value="test"),
        patch.object(check.subprocess, "Popen") as spawn,
        patch.object(check, "client_ready", return_value=True),
        patch.object(check, "stop_tree"),
        patch.object(Client, "get", side_effect=snapshots),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        spawn.return_value.poll.return_value = None
        connection.return_value.getresponse.side_effect = [_response(), _response(usage)]
        config = "one-card" if cards == "1" else "deployed"
        return runner.served(arm, config, ["short"])


def test_each_leg_keeps_its_own_host_and_metrics_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--pause", "0")
    _leg(runner, "A", "2", 5)
    _leg(runner, "B", "2", 9)
    host_a = json.loads((runner.out / "host-01.json").read_text())
    host_b = json.loads((runner.out / "host-02.json").read_text())
    metrics_a = json.loads((runner.out / "metrics-01-short.json").read_text())
    metrics_b = json.loads((runner.out / "metrics-02-short.json").read_text())
    assert host_a["requested_count"] == host_b["requested_count"] == 2
    assert metrics_a["after"]["core"] == {"rounds": 5}
    assert metrics_b["after"]["core"] == {"rounds": 9}
    assert not (runner.out / "host.json").exists()
    assert not (runner.out / "metrics-short.json").exists()


def test_one_card_leg_records_one_requested_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--pause", "0")
    _leg(runner, "B", "1", 9)
    host = json.loads((runner.out / "host-01.json").read_text())
    results = [json.loads(x) for x in (runner.out / "results.jsonl").read_text().splitlines()]
    cards = [r for r in results if r.get("note") == "cards"]
    assert cards[0]["expected_cards"] == 1
    assert host["requested_count"] == 1
    assert host["after"]["cards"] == "1"


@pytest.mark.parametrize("count", [None, -1, True, "3"])
def test_missing_or_invalid_completion_count(count: object):
    rows: list[check.Rec] = []
    client = Client(0, run("A", {}), rows.append)
    with (
        patch.object(check.http.client, "HTTPConnection") as connection,
        patch.object(
            check.time, "monotonic_ns", side_effect=[n * 10**9 for n in (1, 1, 2, 5, 5, 6, 6, 6, 6, 7, 9, 9, 10, 11)]
        ),
    ):
        connection.return_value.getresponse.side_effect = [
            _response({"completion_tokens": 10}),
            _response({"completion_tokens": count}),
        ]
        client.send("four", "at once", "a", {})
        client.send("four", "at once", "b", {})
        assert not rows
        group = client.flush()
    assert group.makespan_ns == 10_000_000_000
    assert group.tokens_per_s is None
    assert rows[0]["decode_tps"] == 3
    assert rows[1]["tokens"] is rows[1]["decode_tps"] is None
    assert rows[1]["ttft"] == 1
    assert rows[1]["max_gap"] == 2


def test_concurrent_requests_share_one_counter_interval():
    rows: list[check.Rec] = []
    events: list[check.Rec] = []
    client = Client(0, run("A", {}), rows.append, lambda kind, _, data: events.append({"kind": kind, **data}))
    barrier = threading.Barrier(4, timeout=5)

    def reply():
        barrier.wait()
        return _response({"completion_tokens": 5})

    metrics = [(200, {"engine": {"pid": os.getpid()}, "core": {"rounds": n}}) for n in (2, 8)]
    messages = {f"agent-turn{i}": {"messages": [{"content": "hello"}]} for i in range(1, 5)}
    with patch.object(client, "get", side_effect=metrics), patch.object(check.http.client, "HTTPConnection") as conn:
        conn.return_value.getresponse.side_effect = reply
        run_scenario("four", client, messages, ROOT)
    assert [e["kind"] for e in events] == ["request"] * 4 + ["scenario_counters"]
    requests = events[:4]
    assert max(e["send_ns"] for e in requests) < min(e["finish_ns"] for e in requests)
    span = max(e["finish_ns"] for e in requests) - min(e["send_ns"] for e in requests)
    assert events[-1]["makespan_ns"] == span
    assert events[-1]["tokens_per_s"] == 20_000_000_000 / span
    assert events[-1]["work"]["deltas"]["rounds"] == 6
    assert all("work" not in e for e in requests)


def test_refused_connection_still_has_ordered_client_times():
    client = Client(0, run("A", {}), lambda _: None)
    with patch.object(check.http.client.HTTPConnection, "connect", side_effect=ConnectionRefusedError("refused")):
        row = client.send("short", "alone", "a", {})
    assert "ConnectionRefusedError" in row["error"]
    assert client.pending[0].stream.send_ns <= client.pending[0].stream.finish_ns
    group = client.flush()
    assert group.makespan_ns is not None
    assert group.tokens_per_s is None


@pytest.mark.parametrize("pids", [(os.getpid(), os.getppid()), (None, None), (2**40, 2**40)])
def test_scenario_requires_proven_engine_identity(pids: tuple[int | None, int | None]):
    rows: list[check.Rec] = []
    client = Client(0, run("A", {}), rows.append)
    snapshots = [
        (200, {"engine": {"pid": pid} if pid else {}, "core": {"rounds": n}})
        for pid, n in zip(pids, (1, 9), strict=True)
    ]
    with (
        patch.object(client, "get", side_effect=snapshots),
        patch.object(client, "send"),
        patch.object(client, "emit") as emit,
    ):
        run_scenario("short", client, {"gpqa-1": {"messages": [{"content": "hello"}]}}, ROOT)
    work = emit.call_args.args[2]["work"]
    assert work["deltas"]["rounds"] is None
    assert work["reasons"]["rounds"] == "missing or changed process identity"


def test_qwen4_profile_selects_gpu_and_edge_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--test-profile", "qwen4")
    with patch.object(runner, "ctest", return_value="passed") as ctest, patch.object(runner, "served"):
        runner.step2()
        runner.step5({"same-tokens", "long", "long-two", "one-card"})

    gpu, matvec, edges = ctest.call_args_list
    assert gpu.args == (
        "gpu",
        [
            "-L",
            "gpu",
            "-R",
            "^(ze_smoke|moe|step_rows|topk|gemm|qgemm|swiglu_limit|dflash_attn|attn|"
            "yarn_kernel|kv16|qwen_router|qwen4_gdn|qwen4_features|qwen4_hc|qwen4_prompt_p2p|"
            "qwen4_qsa_selection|qwen4_gdn_chunk|qwen4_dflash_provider_gpu|qwen4_dflash|"
            "qwen4_mtp_provider_gpu|qwen4_kl|hugetlb_kv_ckpt)_test$",
        ],
    )
    assert matvec.args == ("matvec", ["-L", "gpu", "-R", "^matvec_test$"])
    assert matvec.kwargs == {"extra_env": {"FLASH_MODEL": str(ROOT / "model.gguf")}}
    assert edges.args == ("edges", ["-R", "^(qwen4_api|qwen4_encoder)_test$"])


def test_flash_next_profile_excludes_qwen4_gpu_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path)
    with patch.object(runner, "ctest", return_value="passed") as ctest, patch.object(runner, "served"):
        runner.step2()
        runner.step5({"same-tokens", "long", "long-two", "one-card"})

    assert [call.args[:2] for call in ctest.call_args_list] == [
        ("gpu", ["-L", "gpu", "-E", "^(api|vision|encoder|qwen4_.*|hugetlb_kv_ckpt)_test$"]),
        ("edges", ["-R", "^(api|vision|encoder)_test$"]),
    ]


def test_qwen4_profile_passes_model_and_drafter_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(
        monkeypatch,
        tmp_path,
        "--test-profile",
        "qwen4",
        "--qwen4-dflash-dir",
        "draft-dflash",
        "--qwen4-mtp-dir",
        "draft-mtp",
    )
    with patch.object(
        check.check_ctest, "run", return_value={"returncode": 0, "summary": "ok", "verdict": "pass"}
    ) as spawn:
        runner.ctest("gpu", ["-L", "gpu"])
    env = spawn.call_args.kwargs["env"]
    assert env["ENGINE_EXPECT_GPUS"] == "2"
    assert env["QWEN4_35B_GGUF"] == str(ROOT / "model.gguf")
    assert env["QWEN4_DFLASH_DIR"] == str(ROOT / "draft-dflash")
    assert env["QWEN4_MTP_DIR"] == str(ROOT / "draft-mtp")


def test_engine_args_go_to_both_arms_and_separate_their_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--engine-arg=--no-draft", "--engine-arg=--hugepages")
    default = parse_check(monkeypatch, tmp_path)
    assert runner.key != default.key
    assert runner.store is None

    with (
        patch.object(check.subprocess, "Popen") as spawn,
        patch.object(check, "client_ready", return_value=None),
        patch.object(check, "stop_tree"),
        patch.object(check.time, "sleep"),
        patch.object(runner, "summary"),
    ):
        spawn.return_value.poll.return_value = 1
        for arm in ("A", "B"):
            runner.served(arm, "deployed", ())
    assert spawn.call_count == 2
    for call in spawn.call_args_list:
        cmd = call.args[0]
        assert cmd[-2:] == ["--engine-arg=--no-draft", "--engine-arg=--hugepages"]
    assert spawn.call_args_list[0].kwargs["cwd"] == tmp_path
    assert spawn.call_args_list[1].kwargs["cwd"] == ROOT


@pytest.mark.parametrize("profile", ["flash-next", "qwen4"])
@pytest.mark.parametrize("claim", [(), ("--claim", "prompt")])
def test_rounding_pairs_matching_kl_dumps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str, claim: tuple[str, ...]
):
    monkeypatch.setenv("FLASH_REF_DIR", str(tmp_path))
    runner = parse_check(monkeypatch, tmp_path, "--test-profile", profile, "--rounding", *claim)
    runs = [run(arm, {"long": 10.0 if arm == "A" else 8.0}) for arm in "ABBA"]
    ok = check.subprocess.CompletedProcess[str]([], 0)
    results = [ok, ok, check.subprocess.CompletedProcess[str]([], 0, stdout="decode result\n", stderr="")]
    if claim:
        results += [ok, ok, check.subprocess.CompletedProcess[str]([], 0, stdout="prompt result\n", stderr="")]
    with (
        patch.object(runner, "round", return_value=runs),
        patch.object(check.check_ctest, "kl_cards", return_value=2),
        patch.object(check.subprocess, "run", side_effect=results) as spawn,
    ):
        steps = list(runner.step4([]))

    pairs = [("kl", "0", "decode only", "decode result")]
    if claim:
        pairs.append(("kl-prompt-512", "512", "prompt=512", "prompt result"))
    test = "qwen4_kl_test" if profile == "qwen4" else "kl_test"
    model_var = "QWEN4_35B_GGUF" if profile == "qwen4" else "FLASH_MODEL"
    base = ROOT / "reference/qwen4-kl-base-bf16.bin" if profile == "qwen4" else tmp_path / "kl-base-bf16.bin"
    assert spawn.call_count == 3 * len(pairs)
    for i, (prefix, prompt, mode, result) in enumerate(pairs):
        a, b, ab = spawn.call_args_list[3 * i : 3 * i + 3]
        dumps = [str(runner.out / f"{prefix}-{arm}.bin") for arm in "AB"]
        for call, tree, dump in ((a, tmp_path, dumps[0]), (b, ROOT, dumps[1])):
            assert call.args[0] == [
                str(tree / "build/core/tests" / test),
                str(ROOT / "reference/kl-set.jsonl"),
                str(base),
                "2",
                prompt,
                dump,
            ]
            assert call.kwargs["env"][model_var] == str(ROOT / "model.gguf")
            assert Path(call.kwargs["stdout"].name) == Path(dump).with_suffix(".log")
        assert ab.args[0] == [str(ROOT / "build/core/tests" / test), "--ab", str(base), *dumps]
        assert (runner.out / f"{prefix}-ab.log").read_text().strip() == result
        step = steps[-len(pairs) + i]
        assert mode in step.ran
        assert step.verdict == result


def test_prompt_kl_failure_keeps_decode_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--claim", "prompt", "--rounding")
    runs = [run(arm, {"long": 10.0 if arm == "A" else 8.0}) for arm in "ABBA"]
    ok = check.subprocess.CompletedProcess[str]([], 0, stdout="decode result\n", stderr="")
    fail = check.subprocess.CompletedProcess[str]([], 1, stdout="", stderr="bad dump")
    with (
        patch.object(runner, "round", return_value=runs),
        patch.object(check.check_ctest, "kl_cards", return_value=2),
        patch.object(check.subprocess, "run", side_effect=[ok] * 5 + [fail]),
        pytest.raises(check.Stop, match=r"--ab prompt=512: rc 1 .*kl-prompt-512-ab.log"),
    ):
        runner.steps.extend(runner.step4([]))
    assert runner.steps[-1].verdict == "decode result"


@pytest.fixture
def ctest_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    build = tmp_path / "build"
    build.mkdir()
    exe = tmp_path / "ctest"
    exe.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path("calls").open("a") as stream:
    print(json.dumps([args, os.getenv("ENGINE_EXPECT_GPUS"), os.getenv("ZE_AFFINITY_MASK")]), file=stream)
if "--show-only=json-v1" in args:
    print(Path("discovery").read_text())
else:
    if not Path("suite").exists():
        print("No tests were found!!!")
        sys.exit(8 if "--no-tests=error" in args else 0)
    Path(args[args.index("--output-junit") + 1]).write_bytes(Path("suite").read_bytes())
    print("100% tests passed")
    sys.exit(8 if "<failure" in Path("suite").read_text() else 0)
"""
    )
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return build


def _discover(build: Path, names: list[str]):
    tests = [{"name": name, "command": [f"/bin/{name}"], "properties": []} for name in names]
    (build / "discovery").write_text(
        json.dumps({"kind": "ctestInfo", "version": {"major": 1, "minor": 0}, "tests": tests})
    )


@pytest.mark.parametrize(("devices", "mask", "observed"), [(1, "3", 1), (2, "3,1", 2), (2, "3", 1)])
def test_gpu_evidence(ctest_build: Path, monkeypatch: pytest.MonkeyPatch, devices: int, mask: str, observed: int):
    monkeypatch.setenv("ZE_AFFINITY_MASK", mask)
    monkeypatch.setenv("ENGINE_EXPECT_GPUS", "99")
    runner = parse_check(monkeypatch, ctest_build.parent, "--devices", str(devices))
    runner.b = ctest_build.parent
    names = [
        "ze_smoke",
        "matvec",
        "moe",
        "step_rows",
        "topk",
        "gemm",
        "qgemm",
        "swiglu_limit",
        "gdn_chunk",
        "dflash_attn",
        "attn",
        "kv16",
        "qwen_router",
        "qwen4exp_hugetlb_kv_ckpt",
        "yarn_kernel",
        "mxfp4",
        "nemochonk_kernels",
        "pixtral_gpu",
        "batch",
        "event_batch",
        "pack",
        "mtp_provider_gpu",
        "dflash_provider_gpu",
        "dflash",
        "kl",
    ]
    _discover(ctest_build, [f"{name}_test" for name in names] + ["new_test"])
    output = {
        "ze_smoke": f"PASS: {observed} card(s)",
        "kl": "x" * 1100 + f"\nloaded in 1.2 s: {devices} card(s), 0 experts per layer cached",
    }
    suite = "".join(
        f'<testcase name="{name}_test" status="run"><system-out>{output.get(name, "")}</system-out></testcase>'
        for name in reversed(names)
    )
    (ctest_build / "suite").write_text(f'<testsuite>{suite}<testcase name="new_test" status="run"/></testsuite>')
    if devices != observed:
        with pytest.raises(check.Blocked, match="ze_smoke_test: expected 2 cards, observed 1"):
            runner.step2()
        return
    runner.step2()
    row, legacy = [json.loads(line) for line in (runner.out / "results.jsonl").read_text().splitlines()]
    assert row["event"] == row["note"] == "ctest"
    assert row["v"] == 1
    assert row.keys().isdisjoint({"step", "rc"})
    assert row["results"]["hugetlb_kv_ckpt_test"] == {"status": "not_applicable", "reason": "Qwen4 test; Flash profile"}
    assert row["verdict"] == "pass"
    assert set(row["required"]) == {f"{name}_test" for name in names}
    assert "new_test" in row["selected"]
    assert row["results"]["new_test"]["status"] == "passed"
    assert row["results"]["ze_smoke_test"]["cards"] == devices
    assert legacy == {"step": "gpu", "rc": 0, "summary": f"{len(names)} required tests passed"}
    filters = ["-L", "gpu", "-E", "^(api|vision|encoder|qwen4_.*|hugetlb_kv_ckpt)_test$"]
    assert [json.loads(line) for line in (ctest_build / "calls").read_text().splitlines()] == [
        [[*filters, "--show-only=json-v1"], str(devices), mask],
        [
            [
                *filters,
                "--no-tests=error",
                "--output-junit",
                str(runner.out / "ctest-gpu.xml"),
                "--output-on-failure",
                "--test-output-size-passed",
                "1048576",
                "--test-output-size-failed",
                "1048576",
            ],
            str(devices),
            mask,
        ],
    ]


@pytest.mark.parametrize(
    ("case", "verdict", "reason"),
    [
        ('<testcase name="matvec_test" status="run"/>', "pass", "required tests passed"),
        ('<testcase name="matvec_test" status="fail"><failure message="Failed"/></testcase>', "fail", "failed"),
        (
            '<testcase name="matvec_test" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>'
            "<system-out>missing weights</system-out></testcase>",
            "blocked",
            "missing weights",
        ),
        ('<testcase name="matvec_test" status="disabled"/>', "blocked", "not run"),
        ("", "blocked", "missing"),
        (None, "blocked", "xml"),
    ],
)
def test_ctest_verdict(ctest_build: Path, monkeypatch: pytest.MonkeyPatch, case: str | None, verdict: str, reason: str):
    runner = parse_check(monkeypatch, ctest_build.parent, "--test-profile", "qwen4")
    runner.b = ctest_build.parent
    _discover(ctest_build, ["matvec_test"])
    if case is not None:
        (ctest_build / "suite").write_text(f"<testsuite>{case}</testsuite>")
    args = ["-L", "gpu", "-R", "^matvec_test$"]
    if verdict == "pass":
        assert reason in runner.ctest("matvec", args)
    else:
        with pytest.raises(check.Blocked if verdict == "blocked" else check.Stop, match=reason):
            runner.ctest("matvec", args)
    row = json.loads((runner.out / "results.jsonl").read_text().splitlines()[0])
    assert row["verdict"] == verdict
    if case is None:
        assert row["returncode"] == 8
        assert "No tests" in (runner.out / "ctest-matvec.log").read_text()


def test_extra_failure_fails_step(ctest_build: Path, monkeypatch: pytest.MonkeyPatch):
    runner = parse_check(monkeypatch, ctest_build.parent)
    runner.b = ctest_build.parent
    _discover(ctest_build, ["api_test", "vision_test", "encoder_test", "new_test"])
    (ctest_build / "suite").write_text(
        '<testsuite><testcase name="api_test" status="run"/><testcase name="vision_test" status="run"/>'
        '<testcase name="encoder_test" status="run"/>'
        '<testcase name="new_test" status="fail"><failure message="Failed"/></testcase></testsuite>'
    )
    with pytest.raises(check.Stop, match="failed: new_test"):
        runner.ctest("edges", ["-L", "gpu"])
    encoder, row, legacy = [json.loads(line) for line in (runner.out / "results.jsonl").read_text().splitlines()]
    assert encoder["verdict"] == "blocked"
    assert row["verdict"] == "fail"
    assert legacy["rc"] == 8


@pytest.mark.parametrize(
    ("tail", "verdict", "reason"),
    [
        ("SUBCASE img64 run\nSUBCASE img64 passed 0.999 0.95\nSUBCASES END", "pass", "2 encoder subcases passed"),
        ("SUBCASES END", "blocked", "img64: missing"),
        (
            "SUBCASE img64 run\nSUBCASE img64 skipped 64 tokens over the limit\nSUBCASES END",
            "blocked",
            "over the limit",
        ),
        ("SUBCASE img64 run\nSUBCASE img64 passed 0.99899999 0.99\nSUBCASES END", "fail", "img64: failed"),
        ("SUBCASE img64 run\nSUBCASE img64 passed 1 0.94999999\nSUBCASES END", "fail", "img64: failed"),
        ("SUBCASE img64 run\nSUBCASE img64 failed 1 1\nSUBCASES END", "fail", "img64: failed"),
        ("SUBCASE img64 run\nSUBCASE img64 passed nan 1\nSUBCASES END", "fail", "non-finite"),
        (
            "SUBCASE img64 run\nSUBCASE img64 passed 1 1\nSUBCASE other run\nSUBCASE other passed 1 1\nSUBCASES END",
            "blocked",
            "unlisted: other",
        ),
        ("SUBCASE img64 run\nSUBCASE img64 passed 1 1\nSUBCA", "blocked", "incomplete encoder output"),
    ],
)
def test_encoder_evidence(ctest_build: Path, monkeypatch: pytest.MonkeyPatch, tail: str, verdict: str, reason: str):
    runner = parse_check(monkeypatch, ctest_build.parent, "--test-profile", "qwen4")
    runner.b = ctest_build.parent
    runner.encoder_cases = ["img8", "img64"]
    _discover(ctest_build, ["qwen4_api_test", "qwen4_encoder_test"])
    (ctest_build / "suite").write_text(
        '<testsuite><testcase name="qwen4_api_test" status="run"/>'
        '<testcase name="qwen4_encoder_test" status="run"><system-out>'
        "loaded on 2 card(s); images up to 4096 tokens\nSUBCASE img8 run\n"
        "img8     8 tokens: 1.0 ms (second run)\nSUBCASE img8 passed 0.9998 0.9993\n"
        f"{tail}</system-out></testcase></testsuite>"
    )
    args = ["-R", check.QWEN4_EDGE_TESTS]
    if verdict == "pass":
        assert reason in runner.ctest("edges", args)
    else:
        with pytest.raises(check.Stop, match=reason) as stop:
            runner.ctest("edges", args)
        assert isinstance(stop.value, check.Blocked) == (verdict == "blocked")
    row = json.loads((runner.out / "results.jsonl").read_text().splitlines()[0])
    assert row["event"] == row["note"] == "encoder"
    assert row["v"] == 1
    assert row.keys().isdisjoint({"step", "rc"})
    assert row["required"] == ["img8", "img64"]
    assert row["verdict"] == verdict
    assert row["results"]["img8"] == {"status": "passed", "mean_cos": 0.9998, "min_cos": 0.9993}


def test_missing_inventory_stops_before_execution(ctest_build: Path, monkeypatch: pytest.MonkeyPatch):
    runner = parse_check(monkeypatch, ctest_build.parent, "--test-profile", "qwen4")
    runner.b = ctest_build.parent
    _discover(ctest_build, ["qwen4_api_test", "other_test"])
    with pytest.raises(check.Blocked, match="missing from discovery: qwen4_encoder_test"):
        runner.step5(set())
    assert len((ctest_build / "calls").read_text().splitlines()) == 1
    with pytest.raises(check.Blocked, match=r"missing from discovery: .*hugetlb_kv_ckpt_test"):
        runner.step2()


def test_failed_discovery_reports_missing_required_tests(ctest_build: Path, monkeypatch: pytest.MonkeyPatch):
    runner = parse_check(monkeypatch, ctest_build.parent)
    runner.b = ctest_build.parent
    with pytest.raises(check.Blocked, match="--show-only=json-v1"):
        runner.step2()
    rows = [json.loads(line) for line in (runner.out / "results.jsonl").read_text().splitlines()]
    assert check_coverage.ctest_statuses(rows) == {
        "gpu": dict.fromkeys(check.check_ctest.REQUIRED["flash-next"]["gpu"], "missing")
        | {"hugetlb_kv_ckpt_test": "not_applicable"}
    }


def test_kl_checks_loaded_devices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "3")
    runner = parse_check(monkeypatch, tmp_path, "--devices", "1")
    exe = tmp_path / "build/core/tests/kl_test"
    exe.parent.mkdir(parents=True)
    exe.write_text(
        '#!/bin/sh\n[ "$3:$ENGINE_EXPECT_GPUS:$ZE_AFFINITY_MASK" = "1:1:3" ] || exit 1\n'
        'echo "loaded in 0.1 s: 2 card(s), 0 experts per layer cached"\n'
    )
    exe.chmod(0o755)
    with pytest.raises(check.Blocked, match="kl_test on A: expected 1 cards, observed 2"):
        runner.kl_ab()


@pytest.mark.parametrize(
    ("status", "chunk", "why"),
    [
        (503, {}, "status 503"),
        (200, {}, "finish None"),
        (200, {"choices": [{"finish_reason": "stop"}], "error": "bad stream"}, "bad stream"),
    ],
)
def test_warm_up_stops_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int, chunk: check.Rec, why: str):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "3,1")
    runner = parse_check(monkeypatch, tmp_path, "--pause", "0")
    with (
        patch.object(check.subprocess, "Popen") as spawn,
        patch.object(check, "client_ready", return_value=True),
        patch.object(check, "stop_tree"),
        patch.object(runner, "summary"),
        patch.object(Client, "get", return_value=(200, {"engine": {"cards": "1"}})),
        patch.object(check.http.client, "HTTPConnection") as connection,
        patch.object(check, "run_scenario") as scenario,
    ):
        spawn.return_value.poll.return_value = None
        response = connection.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = b"unavailable"
        response.__iter__.return_value = [b"data: " + json.dumps(chunk).encode()]
        result = runner.served("B", "one-card", ["one-card"])
        events = [vm.Event.from_json(line) for line in (runner.out / "events.jsonl").read_text().splitlines()]
        assert [e.kind for e in events] == ["start", "warm-up", "failure", "end"]
        cards = json.loads((runner.out / "results.jsonl").read_text().splitlines()[0])
        assert cards["event"] == cards["note"] == "cards"
        assert cards["v"] == 1
        assert cards.keys().isdisjoint({"step", "rc"})
        assert spawn.call_args.kwargs["env"]["ZE_AFFINITY_MASK"] == "3"
        assert not result.requests
        assert any("warm-up" in s and why in s for s in result.failures)
        scenario.assert_not_called()

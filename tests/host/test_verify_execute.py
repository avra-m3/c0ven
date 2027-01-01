"""Synthetic execution of planned ABBA blocks: fake servers, real receipts and guards."""

import argparse
import itertools
import json
import multiprocessing
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from engine.memory_plan import GIB, MIB
from engine.models.qwen4exp import setup
from engine.models.qwen4exp.tensors import from_tsv
from tools import check, check_ctest, verify, verify_budget, verify_history, verify_pieces, verify_report, verify_resume
from tools.verify_files import digest, encode, parse, raw
from tools.verify_hardware import Arm, Card, Inventory, Resources, resolve

FIRST = Card("left", 7, 0x8086, "20.1.0", 48 * GIB, True, True)
SECOND = Card("right", 2, 0x8086, "20.1.0", 48 * GIB, True, True)
HOST = Inventory("local", "driver", "runtime", "2,7", (FIRST, SECOND))
RAM = Resources((FIRST.memory, SECOND.memory), 512 * GIB, 256 * GIB, 240 * GIB, 0, 2 * MIB)
TABLE = from_tsv()
REVISION = "a" * 40

CTEST, GPU_TESTS = check.Check.ctest, check.Check.step2


def test_missing_stop_charges_all_swap_until_recovery(tmp_path: Path):
    start = dict(
        host=verify.verify_probe.host_identity(),
        piece={},
        boot_ns=0,
        pswpout=100,
        boundary=dict(eligible=True, elapsed=0, pages=10),
    )
    (tmp_path / "start.json").write_bytes(encode(start))
    tracker = verify.HostGuard(1, 2000, 0, 900, verify_resume.Boundary(True, 0, 0))
    recover = verify._recover_reservation  # pyright: ignore[reportPrivateUsage]
    assert recover(tmp_path, replace(tracker, swap_limit=810)).pages == 810
    with pytest.raises(ValueError, match="start a new check"):
        recover(tmp_path, replace(tracker, swap_limit=809))
    (tmp_path / "detected.json").write_bytes(encode(dict(boot_ns=1, pswpout=123)))
    assert verify._recover_reservation(tmp_path, tracker).pages == 33  # pyright: ignore[reportPrivateUsage]
    for record in (dict(boot_ns=1), dict(boot_ns=1, pswpout=99), dict(boot_ns=1, pswpout=901)):
        (tmp_path / "detected.json").write_bytes(encode(record))
        with pytest.raises(ValueError, match="invalid stop counter"):
            recover(tmp_path, tracker)


def _plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    seed: Path | None = None,
    directory: str = "run",
) -> tuple[verify.Plan, Path, str]:
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"synthetic")
    root = tmp_path / directory
    args = ["plan", "--a", str(tmp_path), "--runner", ".", "--model", str(model), "--out", str(root)]
    if "--suite" not in extra:
        args += ["--suite", "investigation", "--cases", "short,four,mixed", "--target", "900"]
    args.extend(extra)
    if seed is not None:
        args += ["--seed", str(seed)]
    with patch("tools.verify._commit", return_value=REVISION):
        verify.main(args)
    data = raw(root / "offline.json")
    with patch("tools.verify._commit", return_value=REVISION):
        plan = verify.load(root / "offline.json", digest(data))
    return plan, root, digest(data)


def _arm(plan: verify.Plan) -> Arm:
    return Arm(
        plan.plan_id,
        REVISION,
        plan.inputs["profile"],
        tuple(plan.inputs["shards"]),
        None,
        None,
        setup,
        HOST,
        RAM,
    )


def _cases(plan: verify.Plan) -> tuple[verify_budget.Case, ...]:
    return tuple(case for block in plan.budget.blocks for case in block.cases)


def _history(plan: verify.Plan, cost: float = 1.0) -> verify_budget.History:
    profile = verify_budget.Profile(
        HOST.host, ("left", "right"), HOST.driver, HOST.runtime, HOST.mask or "unset", "peer", "release"
    )
    legs: dict[tuple[Any, ...], verify_budget.Leg] = {}
    for block in verify_budget.groups(_cases(plan)):
        names = tuple(case.workload for case in block)
        for arm in ("A", "B"):
            legs[block[0].setup, names, arm] = verify_budget.Leg(cost, cost, cost, cost)
    return verify_budget.History(profile, {"A": cost, "B": cost}, legs)


class _Policy:
    def __init__(self, data: bytes, objective: str) -> None:
        self.data = data
        self.objective = objective

    @property
    def sha256(self) -> str:
        return digest(self.data)


def _args(plan: verify.Plan, root: Path, floor: float = 1) -> argparse.Namespace:
    return argparse.Namespace(
        a=Path(plan.inputs["a"]),
        out=root,
        model=Path(plan.inputs["model"]),
        devices=2,
        test_profile=plan.inputs["profile"],
        skip=[],
        engine_arg=list(plan.inputs.get("engine_arg", [])),
        baseline_key="",
        claim=plan.inputs.get("claim"),
        rounding=bool(plan.inputs.get("rounding")),
        baselines=None,
        port=8455,
        mem_floor=floor,
        pause=10,
    )


class _Reply:
    def __init__(self, status: int = 200, body: bytes = b"unavailable") -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __iter__(self):
        return iter(
            [
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
                b'data: {"choices":[],"usage":{"completion_tokens":1,"prompt_tokens":42}}',
                b"data: [DONE]",
            ]
        )


def _execute(
    root: Path,
    offline_id: str,
    plan: verify.Plan | None,
    *,
    history: verify_budget.History | None,
    fail_leg: int | None = None,
    crash: bool = False,
    failed_response: int | None = None,
    reconcile: Any = None,
    overrides: dict[str, Any] | None = None,
    launches: list[dict[str, Any]] | None = None,
    guard_fail_at: int | None = None,
    tick_start: int = 1,
    standalone: bool = False,
    cli: list[str] | None = None,
    on_launch: Callable[[Path], None] | None = None,
    response_delay: Callable[[int, int], float] | None = None,
    swap_deltas: tuple[int, ...] = (),
) -> verify_resume.Progress:
    launches = [] if launches is None else launches
    overrides = overrides or {}
    active = False
    ticks = itertools.count(tick_start)
    policy_data: bytes | None = None

    def boundary() -> verify_resume.Boundary:
        assert active
        now = next(ticks)
        return verify_resume.Boundary(guard_fail_at != len(launches), now, len(launches))

    @contextmanager
    def reserve(quick: verify.Plan):
        nonlocal active, policy_data
        assert not active
        active = True
        target = resolve(quick, HOST)
        effective = replace(HOST, mask=target.mask, visible=target.cards)
        ram = replace(RAM, free=tuple(RAM.free[i] for i in target.ordinals))
        arm = replace(_arm(quick), effective=effective, resources=ram)
        with patch.object(setup, "table_of", return_value=TABLE), patch.object(setup, "draft_dir", return_value=None):
            eligible = quick.admit(HOST, arm, arm)
        transport = overrides.get("transport", "peer")
        build = overrides.get("build", "release")
        policy_data = quick.make_policy(eligible, transport=transport, build=build)
        previous_mask = os.environ.get("ZE_AFFINITY_MASK")
        if target.mask is not None:
            os.environ["ZE_AFFINITY_MASK"] = target.mask
        held = verify.Reservation(
            eligibility=eligible,
            build_a="1" * 64,
            build_b="2" * 64,
            toolchain="3" * 64,
            image="4" * 64,
            transport="peer",
            build="release",
            floor_gib=1,
            swap_limit=100,
            policy=_Policy(policy_data, quick.objective),
            runner=check.Check(_args(quick, root)),
            gpu_passed=True,
            boundary=boundary,
            history=history,
            reconcile=reconcile,
        )
        try:
            yield replace(held, **overrides)
        finally:
            if previous_mask is None:
                os.environ.pop("ZE_AFFINITY_MASK", None)
            else:
                os.environ["ZE_AFFINITY_MASK"] = previous_mask
            active = False

    def launch(*args: Any, **kwargs: Any) -> MagicMock:
        data = (root / "policy.json").read_bytes()
        if not standalone:
            assert active
            assert data == policy_data
        assert parse((root / "plan.json").read_bytes())["limits"] == digest(data)
        record: dict[str, Any] = {
            "tree": kwargs["cwd"],
            "env": kwargs["env"],
            "command": [str(part) for part in args[0]] if args else [],
        }
        launches.append(record)
        if on_launch:
            on_launch(Path(kwargs["env"]["ENGINE_CACHE_DIR"]))
        kwargs["stdout"].write(b"ready\n")
        return MagicMock(poll=MagicMock(return_value=None))

    def metrics(*args: object):
        mask = launches[-1]["env"].get("ZE_AFFINITY_MASK")
        cards = str(sum(mask is None or str(card.root) in mask.split(",") for card in HOST.visible))
        return 200, {"engine": {"pid": str(len(launches)), "cards": cards}, "core": {"rounds": 2}}

    snapshots = iter(s for delta in swap_deltas for s in (0, delta))

    def snapshot(raw: check.Rec):
        if swap_deltas:
            raw["core"]["swapped_out_pages"] = next(snapshots)
        return check.vm.Snapshot(f"{len(launches)}:1", raw["core"])

    responses: dict[int, int] = {}

    def response():
        leg = len(launches)
        if response_delay:
            with lock:
                request = responses[leg] = responses.get(leg, 0) + 1
            sleep(response_delay(leg, request))
        if fail_leg is not None and leg == fail_leg:
            if crash:
                raise SystemExit
            raise KeyboardInterrupt
        if failed_response is not None and leg == failed_response:
            return _Reply(503)
        return _Reply()

    # Concurrent streams share the run's elapsed time, but another stream's reads and delays
    # must not inflate a request's measured latency.
    lock = threading.Lock()
    stream = threading.local()
    clock = 0
    send = check.Client.send

    def timed_send(client: check.Client, *args: Any, **kwargs: Any) -> check.Rec:
        with lock:
            stream.now = clock
        try:
            return send(client, *args, **kwargs)
        finally:
            del stream.now

    def advance(ns: int) -> int:
        nonlocal clock
        with lock:
            clock += ns
            if hasattr(stream, "now"):
                stream.now += ns
                return stream.now
            return clock

    def sleep(seconds: float):
        advance(round(seconds * 1e9))

    with (
        patch.object(verify, "_commit", return_value=REVISION),
        patch.object(check, "git", return_value=REVISION),
        patch.object(check, "head", return_value="test"),
        patch.object(check.subprocess, "Popen", side_effect=launch),
        patch.object(check, "stop_tree"),
        patch.object(check, "meminfo_gib", return_value=64 if standalone else 20),
        patch.object(check, "swapped_out", return_value=0),
        patch.object(check.time, "sleep", side_effect=sleep if standalone else None),
        patch.object(check.time, "monotonic_ns", side_effect=lambda: advance(1000)),
        patch.object(check.Client, "send", timed_send),
        patch.object(check.Client, "get", side_effect=metrics),
        patch.object(check, "_snapshot", side_effect=snapshot),
        patch.object(check.http.client, "HTTPConnection") as http,
    ):
        http.return_value.getresponse.side_effect = response
        if cli is not None:
            verify.main(cli)
            if cli[0] == "piece":
                raise SystemExit(0)
            saved = verify_history.read(root)
            assert saved is not None
            return verify_resume.progress(root, saved.comparison, publish=False)
        if standalone:
            return verify.run_standalone(root, plan_id=offline_id, swap_limit=10, reconcile_reason=reconcile)
        return verify.execute_plan(root, offline_id, "first", reserve)


def _ctest(monkeypatch: pytest.MonkeyPatch, outcome: Callable[[str], bool]) -> None:
    """Run the real CTest wrapper against a fake `ctest` command. `outcome` says whether a suite's tests pass."""

    def run(command: list[str], *, cwd: Path, **_: Any) -> subprocess.CompletedProcess[bytes]:
        assert command[0] == "ctest"
        suite = "edges" if check.EDGE_TESTS in command else "gpu"
        names = check_ctest.REQUIRED["flash-next"][suite]
        if "--show-only=json-v1" in command:
            found = {"kind": "ctestInfo", "version": {"major": 1}, "tests": [{"name": name} for name in names]}
            return subprocess.CompletedProcess(command, 0, json.dumps(found).encode())
        output = "PASS: 2 card(s)\nloaded in 1.0 s: 2 card(s), 48 layers\n"
        failure = "" if outcome(suite) else "<failure/>"
        cases = "".join(
            f'<testcase name="{name}" status="run">{failure}<system-out>{output}</system-out></testcase>'
            for name in names
        )
        result = cwd / command[command.index("--output-junit") + 1]
        if result.parent.is_dir():
            result.write_text(f"<testsuite>{cases}</testsuite>")
        return subprocess.CompletedProcess(command, 1 if failure else 0, b"")

    monkeypatch.setattr(check_ctest.check_child, "run", run)
    encoder = MagicMock(return_value={"summary": "encoder rows match", "verdict": "pass"})
    monkeypatch.setattr(check_ctest, "encoder", encoder)
    monkeypatch.setattr(check.Check, "ctest", CTEST)
    monkeypatch.setattr(check.Check, "step2", GPU_TESTS)


def _build(tree: Path) -> Path:
    python = tree / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    build = tree / "build"
    for name in ("core/libengine-v3.so", "core/tests/kl_test", "kernels/20.1.0/mm.bin", "kernels/mm.options"):
        path = build / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (build / "core/tests/kl_test").chmod(0o755)
    return build


def test_build_digest_tracks_runtime_artifacts_across_ctest(tmp_path: Path):
    build_digest = verify._build_digest  # pyright: ignore[reportPrivateUsage]
    build = _build(tmp_path)
    log = build / "Testing/Temporary/LastTest.log"
    log.parent.mkdir(parents=True)
    log.write_text("first test run")
    before = build_digest(tmp_path)
    log.write_text("second test run")
    assert build_digest(tmp_path) == before
    (build / "core/libengine.so").symlink_to("libengine-v3.so")
    for name in ("core/libengine-v3.so", "core/tests/kl_test", "kernels/20.1.0/mm.bin", "kernels/mm.options"):
        before = build_digest(tmp_path)
        (build / name).write_text("rebuilt")
        assert build_digest(tmp_path) != before


@pytest.mark.parametrize("more_pages", [4, 5])
def test_standalone_resume_counts_both_reservations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more_pages: int):
    b = tmp_path / "candidate"
    _build(tmp_path)
    _build(b)
    (b / "reference").symlink_to(Path.cwd() / "reference")
    plan, root, offline_id = _plan(tmp_path, monkeypatch, "--b", str(b))
    monkeypatch.chdir(b)
    arm = _arm(plan)
    with patch.object(setup, "table_of", return_value=TABLE), patch.object(setup, "draft_dir", return_value=None):
        eligible = plan.admit(HOST, arm, arm)
    pages = 100

    def step2():
        nonlocal pages
        pages += 6 if pages == 100 else more_pages

    with (
        patch.object(verify.Plan, "admit_reserved", return_value=eligible),
        patch.object(verify, "_available_gib", return_value=64),
        patch.object(verify, "_swap_pages", side_effect=lambda: pages),
        patch.object(verify, "_tool_version", return_value="test"),
        patch.object(check.Check, "preflight"),
        patch.object(check.Check, "step2", side_effect=step2),
        patch.object(check.Check, "ctest"),
    ):
        with pytest.raises(KeyboardInterrupt):
            _execute(root, offline_id, plan, history=None, standalone=True, fail_leg=1)
        first = parse(raw(root / "block-1-attempt-1/start.json"))["start"]
        assert parse(raw(root / "block-1-attempt-1/outcome.json"))["kind"] == "interrupted"
        assert first["elapsed"] > 0
        assert first["pages"] == 6

        def resume():
            return _execute(root, offline_id, plan, history=None, standalone=True)

        if more_pages == 5:
            with pytest.raises(ValueError, match="cumulative swap limit exceeded"):
                resume()
            assert not (root / "block-1-attempt-2").exists()
        else:
            state = resume()
            assert state.completed
            assert state.count == 2
            assert state.last.pages == 10
            assert parse(raw(root / "block-1-attempt-2/start.json"))["start"]["elapsed"] >= 2 * first["elapsed"]


@pytest.mark.parametrize("legacy", [True, False])
def test_legs_inherit_private_scheduler_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool):
    seed = tmp_path / "shared"
    seed.mkdir()
    monkeypatch.delenv("ENGINE_CACHE_DIR", raising=False)
    monkeypatch.setenv("ENGINE_MTP_CACHE_DIR", str(seed if legacy else tmp_path / "unused"))
    if not legacy:
        monkeypatch.setenv("ENGINE_CACHE_DIR", str(seed))
    initial = {
        "cost-0123456789abcdef.json": b'{"row_ms":1,"chunk_ms":2}',
        "working-0123456789abcdef.json": b'{"working_per_card":1234}',
        "loader-1-2-3-4.txt": b"4 12345\n",
    }
    experts = seed / "mtp-experts-0123456789abcdef-card0.bin"
    experts.write_bytes(b"quantised experts")
    (seed / "unrelated").write_text("not part of the engine cache")
    for name, data in initial.items():
        (seed / name).write_bytes(data)
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    caches: set[Path] = set()

    def update(cache: Path):
        assert cache not in caches
        caches.add(cache)
        assert not (cache / "unrelated").exists()
        for name, data in initial.items():
            assert (cache / name).read_bytes() == data
            assert not (cache / name).samefile(seed / name)
            (cache / name).write_text(f"leg {len(caches)}")
        assert (cache / experts.name).samefile(experts)

    state = _execute(root, offline_id, plan, history=_history(plan), on_launch=update)
    assert state.completed
    assert len(caches) == 4
    for name, data in initial.items():
        assert (seed / name).read_bytes() == data
    events = (root / "block-1-attempt-1/events.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in events]
    before = [row["payload"]["seed_before"] for row in rows if row["kind"] == "start"]
    after = [row["payload"]["seed_after"] for row in rows if row["kind"] == "end"]
    manifest = {name: digest(data) for name, data in initial.items()}
    manifest[experts.name] = digest(b"quantised experts")
    assert before == [digest(encode(manifest))] * 4
    assert len(set(after)) == 4
    assert before[0] not in after
    experts.write_bytes(b"changed experts")
    with pytest.raises(ValueError, match="comparison changed"):
        _execute(root, offline_id, plan, history=_history(plan))


@pytest.mark.parametrize("delay", [0.1246, 0.21])
def test_quick_block_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delay: float):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    launches: list[dict[str, Any]] = []

    def latency(leg: int, request: int) -> float:
        # First concurrent request after warm-up and short.
        if request == 3:
            return delay if leg == 2 else 0.1
        return 0.01

    def execute():
        return _execute(root, offline_id, plan, history=_history(plan), launches=launches, response_delay=latency)

    if delay > 0.2:
        with pytest.raises(verify_resume.CandidateFailure, match=r"four: 0\.2 s"):
            execute()
        assert len(launches) == 2
    else:
        assert execute().completed == frozenset({_cases(plan)})
        assert len(launches) == 4
        receipt = parse(raw(root / "block-1-attempt-1/receipt.json"))
        assert not receipt["slower"]
        assert not receipt["candidate_failures"]


def test_fixed_keeps_swapped_leg_that_failed_against_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(
        tmp_path, monkeypatch, "--suite", "investigation", "--cases", "fixed", "--target", "900"
    )
    with pytest.raises(verify_resume.CandidateFailure, match="fixed:"):
        _execute(
            root,
            offline_id,
            plan,
            history=None,
            swap_deltas=(0, 6000),
            response_delay=lambda leg, request: 0.3 if leg == request == 2 else 0.1,
        )
    events = [parse(line) for line in raw(root / "block-1-attempt-1/events.jsonl").splitlines()]
    assert [e["payload"]["discarded"] for e in events if e["kind"] == "end"] == [False, False]
    comparison = verify_history.comparison(root)
    with pytest.raises(verify_resume.CandidateFailure, match="fixed:"):
        verify_resume.progress(root, comparison, publish=False)
    # A live hard stop leaves only AB. The receipt reader must accept B's boundary before asking for leg three.
    with pytest.raises(ValueError, match="incomplete block"):
        verify_resume.complete(root, comparison, 1, 1, verify_resume.Boundary(True, 10, 2))


def test_fixed_retries_once_and_keeps_only_the_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(
        tmp_path, monkeypatch, "--suite", "investigation", "--cases", "fixed", "--target", "900"
    )
    launches: list[dict[str, Any]] = []
    _execute(root, offline_id, plan, history=None, launches=launches, swap_deltas=(5000, 0, 6000, 6000, 0, 0))
    assert len(launches) == 6
    directory = root / "block-1-attempt-1"
    events = [parse(line) for line in raw(directory / "events.jsonl").splitlines()]
    assert [r["leg"] for r in events if r["kind"] == "start"] == [1, 1, 2, 2, 3, 4]
    assert [r["payload"]["run"] for r in events if r["kind"] == "end" and r["payload"]["discarded"]] == [1, 3]
    report, _ = verify_report.build(root)
    assert report["metrics"]["A"]["fixed"]["requests"] == 2
    assert report["metrics"]["B"]["fixed"]["requests"] == 2
    assert report["verification"]["swap_retries"] == 2
    assert verify_history.read(root) is not None


def test_abba_order_fresh_servers_and_isolated_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "cost.json").write_text('{"row_ms":1.0,"chunk_ms":2.0}\n')
    plan, root, offline_id = _plan(tmp_path, monkeypatch, seed=seed)
    launches: list[dict[str, Any]] = []
    state = _execute(root, offline_id, plan, history=_history(plan), launches=launches)
    assert state.completed == frozenset({_cases(plan)})
    assert state.deferred == ()
    trees = [Path(record["tree"]).name for record in launches]
    assert trees == [
        Path(plan.inputs["a"]).name,
        Path(plan.inputs["b"]).name,
        Path(plan.inputs["b"]).name,
        Path(plan.inputs["a"]).name,
    ]
    caches = [Path(record["env"]["ENGINE_CACHE_DIR"]) for record in launches]
    assert len(set(caches)) == 4
    for cache in caches:
        assert (cache / "cost.json").read_text() == '{"row_ms":1.0,"chunk_ms":2.0}\n'
    assert [record["env"]["ENGINE_EXPECT_GPUS"] for record in launches] == ["2"] * 4
    assert len({record["env"]["ENGINE_LIBRARY"] for record in launches}) == 2
    assert (root / "block-1-attempt-1" / "sealed").exists()
    receipt = parse((root / "block-1-attempt-1" / "receipt.json").read_bytes())
    assert receipt["slower"] == []
    assert receipt["candidate_failures"] == []
    report = verify_report.write(root)
    assert report["coverage"]["blocks"][0]["status"] == "complete"
    assert "short" in report["metrics"]["A"]


@pytest.mark.parametrize(("devices", "physical", "mask"), [("auto", "left", "7"), ("1", "right", "2")])
def test_one_card_uses_first_selected_visible_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: str, physical: str, mask: str
):
    plan, root, offline_id = _plan(
        tmp_path,
        monkeypatch,
        "--suite",
        "investigation",
        "--cases",
        "one-card",
        "--target",
        "30",
        "--devices",
        devices,
    )
    launches: list[dict[str, Any]] = []
    state = _execute(root, offline_id, plan, history=_history(plan), launches=launches)
    assert state.completed
    frozen = verify_history.comparison(root)
    assert frozen.block_profile(1).devices == (physical,)
    assert frozen.block_profile(1).affinity == mask
    saved = verify_history.read(root)
    assert saved is not None
    assert saved.history.profile == frozen.block_profile(1)
    assert [row["env"]["ZE_AFFINITY_MASK"] for row in launches] == [mask] * 4
    rows = [json.loads(line) for line in (root / "block-1-attempt-1/events.jsonl").read_text().splitlines()]
    assert [row["payload"]["affinity_mask"] for row in rows if row["kind"] == "start"] == [mask] * 4


def test_one_card_rejects_unplanned_affinity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(
        tmp_path, monkeypatch, "--suite", "investigation", "--cases", "one-card", "--target", "30"
    )
    original = check.Check.for_attempt

    def wrong_mask(self: check.Check, *args: Any, **kwargs: Any) -> check.Check:
        kwargs["one_card_mask"] = "2"
        return original(self, *args, **kwargs)

    with (
        patch.object(check.Check, "for_attempt", wrong_mask),
        pytest.raises(ValueError, match="invalid block evidence: different one-card affinity"),
    ):
        _execute(root, offline_id, plan, history=_history(plan))
    assert not (root / "block-1-attempt-1/receipt.json").exists()


@pytest.mark.parametrize("fail_leg", [1, 2, 3, 4])
def test_failure_after_each_leg_is_restarted_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_leg: int):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    launches: list[dict[str, Any]] = []
    with pytest.raises(SystemExit):
        _execute(root, offline_id, plan, history=_history(plan), launches=launches, fail_leg=fail_leg, crash=True)
    assert len(launches) == fail_leg
    first = root / "block-1-attempt-1"
    assert (first / "start.json").exists()
    assert not (first / "outcome.json").exists()
    partial = (first / "events.jsonl").read_bytes()
    assert partial
    with pytest.raises(ValueError, match="unresolved"):
        _execute(root, offline_id, plan, history=_history(plan), tick_start=100)
    reconcile = MagicMock(return_value=("interrupted", "operator confirmed stop"))
    resumed = _execute(
        root, offline_id, plan, history=_history(plan), launches=launches, reconcile=reconcile, tick_start=100
    )
    assert resumed.completed
    assert (first / "events.jsonl").read_bytes() == partial
    assert not (first / "receipt.json").exists()
    assert parse((first / "outcome.json").read_bytes())["kind"] == "interrupted"
    assert (root / "block-1-attempt-2" / "sealed").exists()
    assert len(launches) == fail_leg + 4
    restarted = [Path(record["tree"]).name for record in launches[fail_leg:]]
    assert restarted == [
        Path(plan.inputs["a"]).name,
        Path(plan.inputs["b"]).name,
        Path(plan.inputs["b"]).name,
        Path(plan.inputs["a"]).name,
    ]


@pytest.mark.parametrize(("leg", "kind"), [(1, "baseline"), (2, "candidate")])
def test_arm_failure_is_a_terminal_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leg: int, kind: str):
    plan, root, offline_id = _plan(tmp_path, monkeypatch, "--claim", "prompt")
    assert len(verify_budget.groups(_cases(plan))) == 2
    launches: list[dict[str, Any]] = []
    error = verify_resume.BaselineFailure if kind == "baseline" else verify_resume.CandidateFailure
    with pytest.raises(error, match=f"run {leg}"):
        _execute(root, offline_id, plan, history=_history(plan), launches=launches, failed_response=leg)
    assert parse((root / "block-1-attempt-1" / "outcome.json").read_bytes())["kind"] == kind
    with pytest.raises(error, match=f"run {leg}"):
        _execute(root, offline_id, plan, history=_history(plan), launches=launches)
    assert len(launches) == leg
    report = verify_report.write(root)
    blocks = report["coverage"]["blocks"]
    assert blocks[0]["status"] == kind
    assert f"run {leg}" in blocks[0]["reason"]
    assert blocks[1]["status"] == "not run"


def test_io_error_is_an_interruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    with (
        patch.object(check.Check, "served", side_effect=OSError(f"log unavailable: '{root}/private log'")),
        pytest.raises(OSError, match="log unavailable"),
    ):
        _execute(root, offline_id, plan, history=None)
    outcome = parse(raw(root / "block-1-attempt-1/outcome.json"))
    assert outcome["kind"] == "interrupted"
    assert str(root) in outcome["reason"]
    report, summary = verify_report.build(root)
    assert report["coverage"]["blocks"][0]["reason"].endswith("log unavailable: [path]")
    assert str(root) not in summary
    assert str(root) not in str(report)
    assert _execute(root, offline_id, plan, history=None, tick_start=3).completed


def test_missing_guard_and_changed_identity_stop_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    for key, message in (
        ("eligibility", "missing guarded admission"),
        ("policy", "missing frozen policy"),
        ("gpu_passed", "required GPU tests did not pass"),
    ):
        with pytest.raises(ValueError, match=message):
            _execute(root, offline_id, plan, history=_history(plan), overrides={key: None})
        assert not (root / "plan.json").exists()
    launches: list[dict[str, Any]] = []
    _execute(root, offline_id, plan, history=_history(plan), launches=launches)
    assert len(launches) == 4
    with pytest.raises(ValueError, match="guard totals reset"):
        _execute(
            root,
            offline_id,
            plan,
            history=_history(plan),
            overrides={"boundary": lambda: verify_resume.Boundary(True, 0, 0)},
        )
    for key, message in (
        ("build_a", "comparison changed"),
        ("build_b", "comparison changed"),
        ("toolchain", "comparison changed"),
        ("image", "comparison changed"),
        ("transport", "policy changed"),
        ("build", "policy changed"),
    ):
        with pytest.raises(ValueError, match=message):
            _execute(root, offline_id, plan, history=_history(plan), overrides={key: "9" * 64})
    changed = parse((root / "policy.json").read_bytes())
    changed["simulated"] = True
    (root / "policy.json").write_bytes(encode(changed))
    with pytest.raises(ValueError, match="policy changed"):
        _execute(root, offline_id, plan, history=_history(plan))


@pytest.fixture
def calibrated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    b = tmp_path / "candidate"
    monkeypatch.setenv("FLASH_REF_DIR", str(b / "reference"))
    _build(tmp_path)
    _build(b)
    (b / "reference").symlink_to(Path.cwd() / "reference")
    args = ("--b", str(b))
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", directory="calibration")
    arm = _arm(plan)
    # _ctest restores the real methods on this same teardown stack.
    gpu = MagicMock()
    monkeypatch.setattr(check.Check, "step2", gpu)
    monkeypatch.setattr(check.Check, "ctest", MagicMock())
    with patch.object(setup, "table_of", return_value=TABLE), patch.object(setup, "draft_dir", return_value=None):
        eligible = plan.admit(HOST, arm, arm)
    with (
        patch.object(verify.Plan, "admit_reserved", return_value=eligible) as probe,
        patch.object(verify, "_available_gib", return_value=64),
        patch.object(verify, "_swap_pages", return_value=0),
        patch.object(verify, "_tool_version", return_value="test"),
        patch("tools.verify_probe.host_identity", return_value=HOST.host),
        patch.object(check.Check, "preflight"),
    ):
        with monkeypatch.context() as work:
            work.chdir(b)
            state = _execute(root, offline_id, plan, history=None, standalone=True)
        assert state.completed
        gpu.reset_mock()
        yield (*args, "--history", str(root)), probe, gpu, eligible


@pytest.mark.parametrize(
    ("case", "delay", "expected"),
    [("four", 1.05, "equal"), ("four", 1.15, "different"), ("mixed", 1.05, "different")],
)
def test_grouping_control_compares_same_arm_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, *, case: str, delay: float, expected: str
):
    args, probe, _, eligible = calibrated
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "cost.json").write_text('{"row_ms":1,"chunk_ms":2}')
    options = (*args[:2], "--isolate", case)
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *options, seed=seed)
    grouped, isolated = plan.all_served
    index = check.QUICK.index(case)
    assert isolated == replace(grouped, requests=(grouped.requests[index],))
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    launches: list[dict[str, Any]] = []

    def latency(leg: int, request: int) -> float:
        # Delay the first request of this case, after warm-up and the preceding grouped requests.
        if leg <= 4 and request == 2 + sum(len(group) for group in grouped.requests[:index]):
            return 1
        if leg > 4 and request == 2:
            return delay if leg in (6, 7) else 1
        return 0

    with monkeypatch.context() as work:
        work.chdir(plan.inputs["b"])
        state = _execute(
            root, offline_id, plan, history=None, standalone=True, launches=launches, response_delay=latency
        )
    assert len(state.completed) == 2
    assert [str(row["tree"]) for row in launches] == [plan.inputs[a] for a in "abbaabba"]
    caches = {Path(row["env"]["ENGINE_CACHE_DIR"]) for row in launches}
    assert len(caches) == 8
    assert all(raw(cache / "cost.json") == raw(seed / "cost.json") for cache in caches)
    report, summary = verify_report.build(root)
    control = report["grouping_control"]
    assert control["status"] == expected
    assert control["tolerance"] == check.SPREAD[case]
    assert control["arms"]["A"]["status"] == "equal"
    assert control["arms"]["B"]["status"] == expected
    assert report["coverage"]["blocks"][0]["grouping_flagged"] == (expected == "different")
    assert ("order/cache effect" in summary) == (expected == "different")
    assert report["plan"]["cases"] == list(check.QUICK)
    assert report["metrics"]["B"][case]["requests"] == 8
    priced, _, _ = _plan(
        tmp_path, monkeypatch, *options, "--history", str(root), "--cap", "60", seed=seed, directory="priced"
    )
    first, second = priced.budget.blocks
    assert first.deferred is None
    assert second.seconds is not None
    assert second.seconds > 40
    assert second.deferred == "hard cap"


def test_unpriced_grouping_control_is_unknown_under_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--isolate", "mixed", "--cap", "60")
    assert plan.budget.blocks[1].deferred == "unknown cost under hard cap"
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []
    state = _execute(root, offline_id, plan, history=None, standalone=True, launches=launches)
    assert len(launches) == 4
    assert len(state.deferred) == 1
    report, summary = verify_report.build(root)
    assert report["grouping_control"]["status"] == "unknown"
    assert "deferred by the time cap: no estimate available" in summary
    assert not (root / "block-2-attempt-2").exists()


def test_isolation_requires_grouped_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit):
        _plan(tmp_path, monkeypatch, "--suite", "screen", "--isolate", "short")
    assert "must belong to a group" in capsys.readouterr().err


def test_guard_at_second_leg_restarts_whole_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def run():
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches)

    with (
        patch.object(verify, "_available_gib", side_effect=lambda: 10 if len(launches) == 2 else 64),
        patch.object(verify, "_swap_pages", side_effect=lambda: len(launches)),
        pytest.raises(ValueError, match="ineligible host boundary"),
    ):
        run()
    assert len(launches) == 2
    first = root / "block-1-attempt-1"
    events = raw(first / "events.jsonl")
    assert parse(raw(first / "outcome.json"))["kind"] == "guard"
    with patch.object(verify, "_swap_pages", side_effect=lambda: len(launches)):
        result = run()
    assert [str(row["tree"]) for row in launches] == [plan.inputs[arm] for arm in "ababba"]
    assert result.last.pages == 6
    assert result.last.elapsed >= 60
    assert raw(first / "events.jsonl") == events
    assert not (first / "receipt.json").exists()
    assert (root / "block-1-attempt-2/sealed").exists()
    assert [row["status"] for row in verify_report.write(root)["coverage"]["attempts"]] == ["guard", "complete"]


def test_cpu_preparation_precedes_live_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    monkeypatch.chdir(plan.inputs["b"])
    order: list[str] = []
    original = verify.prepare

    def prepare(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        order.append("prepared")
        return result

    def admit(guard: Callable[[], int], *, prepared: verify.Prepared):
        assert guard() == 22 * GIB
        handoff = verify.Prepared(prepared.data, prepared.sha256)
        with patch.object(check, "sha256", side_effect=AssertionError("file hash on worker")):
            restored = handoff.restore(root / "offline.json")
        assert restored == plan
        assert handoff.checked(restored)["model"]["shards"] == plan.inputs["shards"]
        order.append("live")
        return replace(eligible, plan_id=plan.plan_id)

    def preflight(runner: check.Check):
        order.append("preflight")
        runner.test_env["TEST_INPUT"] = "validated"
        runner.encoder_cases = ["checked"]
        check.time.sleep(3)

    def step2(runner: check.Check):
        assert runner.test_env["TEST_INPUT"] == "validated"
        assert runner.encoder_cases == ["checked"]
        order.append("gpu")

    probe.side_effect = admit
    monkeypatch.setattr(verify, "prepare", prepare)
    with (
        patch.object(check.Check, "preflight", preflight),
        patch.object(check.Check, "step2", step2),
        patch.object(verify_history, "read", wraps=verify_history.read) as read_history,
        patch.object(check, "sha256", wraps=check.sha256) as hashes,
    ):
        state = _execute(root, offline_id, plan, history=None, standalone=True)
    assert state.completed
    assert order == ["preflight", "prepared", "live", "gpu"]
    assert read_history.call_count == 1
    assert sum(call.args[0].name == "libengine-v3.so" for call in hashes.call_args_list) == 2
    assert parse(raw(root / "block-1-attempt-1/start.json"))["start"]["elapsed"] >= 3


@pytest.mark.parametrize("change", ["model", "build", "kernel", "seed", "history", "env", "handoff"])
def test_preparation_rejects_changes_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, change: str
):
    args, _, _, _ = calibrated
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "cost.json").write_text("1")
    plan, root, _ = (
        _plan(tmp_path, monkeypatch, *args)
        if change == "history"
        else _plan(tmp_path, monkeypatch, *args[:2], seed=seed)
    )
    monkeypatch.chdir(plan.inputs["b"])
    with patch.object(check, "git", return_value=REVISION):
        prepared = verify.prepare(plan, root, 18)
    handoff = verify.Prepared(bytes(prepared.data), prepared.sha256)
    if change == "model":
        Path(plan.inputs["model"]).write_bytes(b"synthetix")
    elif change == "build":
        (tmp_path / "build/core/libengine-v3.so").write_text("replacement")
    elif change == "kernel":
        Path("build/kernels/added.spv").write_bytes(b"new")
    elif change == "seed":
        (seed / "cost.json").write_text("2")
    elif change == "history":
        (tmp_path / "calibration/block-1-attempt-1/events.jsonl").write_text("changed")
    elif change == "env":
        monkeypatch.setenv("C0VEN_VERIFY_IMAGE", "different")
    else:
        handoff = replace(handoff, data=handoff.data + b" ")
    with pytest.raises(ValueError, match="changed"):
        handoff.checked(plan)


def test_exhausted_swap_blocks_new_gpu_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    limit = "cumulative swap limit exceeded"
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--cap", "50")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    with patch.object(verify, "_swap_pages", side_effect=lambda: len(launches) * 6):
        for _ in range(2):
            with pytest.raises(ValueError, match=limit):
                _execute(root, offline_id, plan, history=None, standalone=True, launches=launches)
    assert len(launches) == 2
    gpu.assert_called_once()
    assert limit in verify_report.write(root)["coverage"]["blocks"][0]["reason"]
    assert not (root / "block-1-attempt-2").exists()


def _cli(root: Path, offline_id: str, plan: verify.Plan, launches: list[dict[str, Any]], *args: str, **options: Any):
    """The one-token reply has no decode speed. A finished comparison needs a decision."""
    try:
        _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, cli=list(args), **options)
    except SystemExit as stop:
        return stop.code
    return 0


def _finished(root: Path, cli: Callable[..., Any], *args: str) -> verify_resume.Progress:
    with pytest.raises(SystemExit) as stopped:
        cli(*args)
    assert stopped.value.code == 4
    return verify_resume.progress(root, verify_history.comparison(root), publish=False)


def test_slow_first_pair_at_cap_defers_instead_of_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--cap", "50")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def delay(leg: int, request: int) -> float:
        return (18.69 if leg == 2 else 15) if request == 3 else 0

    assert _cli(root, offline_id, plan, launches, "run", "--plan", str(root), response_delay=delay) == 3
    assert len(launches) == 2
    assert parse(raw(root / "block-1-attempt-1/outcome.json"))["kind"] == "guard"
    assert _cli(root, offline_id, plan, launches, "resume", str(root), "--cap", "300") == 4
    assert len(launches) == 6


def test_block_overrun_is_deferred_and_restarts_with_a_larger_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str]
):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "85")
    assert not plan.budget.uncovered
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def cli(*args: str, **options: Any):
        return _cli(root, offline_id, plan, launches, *args, **options)

    def slow(leg: int, request: int) -> float:
        return 6 if leg > 4 and request == 2 else 0

    assert cli("run", "--plan", str(root), response_delay=slow) == 3
    assert "deferred by the time cap: long, final tests" in capsys.readouterr().err
    partial = root / "block-2-attempt-2"
    events = raw(partial / "events.jsonl")
    assert parse(raw(partial / "outcome.json"))["kind"] == "guard"
    assert not (partial / "receipt.json").exists()
    count = len(launches)
    assert count < 8
    # Nothing starts, and the cap stays put, until a larger total is given.
    assert cli("resume", str(root)) == 3
    assert cli("resume", str(root), "--cap", "86") == 2
    assert "time cap exceeded" in capsys.readouterr().err
    gpu.assert_called_once()
    report = verify_report.build(root)[0]
    assert report["plan"]["cap"] == 85
    assert report["coverage"]["blocks"][1]["status"] == "deferred"
    assert report["coverage"]["uncovered"] == ["long", "final tests"]
    assert cli("resume", str(root), "--cap", "300") == 4
    assert [str(row["tree"]) for row in launches[count:]] == [plan.inputs[arm] for arm in "abba"]
    assert raw(partial / "events.jsonl") == events
    assert not (partial / "receipt.json").exists()
    assert (root / "block-2-attempt-3/sealed").exists()
    report = verify_report.build(root)[0]
    assert report["coverage"]["uncovered"] == []
    assert [row["status"] for row in report["coverage"]["attempts"]] == ["complete", "guard", "complete"]


@pytest.mark.parametrize("failure", ["request", "time"])
def test_overrun_does_not_hide_a_failed_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, failure: str
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--cap", "50")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def slow(leg: int, request: int) -> float:
        return 45 if leg == 2 and request == (1 if failure == "request" else 2) else 0

    options = {"failed_response": 2} if failure == "request" else {}
    assert _cli(root, offline_id, plan, launches, "run", "--plan", str(root), response_delay=slow, **options) == 2
    assert parse(raw(root / "block-1-attempt-1/outcome.json"))["kind"] == "candidate"
    for extra in ((), ("--cap", "500")):
        assert _cli(root, offline_id, plan, launches, "resume", str(root), *extra) == 2
    assert len(launches) == 2
    assert not list(root.glob("budget-*"))


@pytest.mark.parametrize("frozen", [False, True])
def test_admission_over_cap_is_deferred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, *, frozen: bool
):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "150")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []
    if frozen:
        gpu.side_effect = lambda: check.time.sleep(30)
        with pytest.raises(KeyboardInterrupt):
            _cli(root, offline_id, plan, launches, "run", "--plan", str(root), fail_leg=7)
    gpu.side_effect = lambda: check.time.sleep(160)
    started = len(launches)
    resume = ("resume", str(root))
    assert _cli(root, offline_id, plan, launches, *(resume if frozen else ("run", "--plan", str(root)))) == 3
    assert len(launches) == started
    assert (root / "plan.json").exists()
    report = verify_report.build(root)[0]
    assert report["coverage"]["uncovered"] == ([] if frozen else list(check.QUICK)) + ["long", "final tests"]
    calls = gpu.call_count
    assert _cli(root, offline_id, plan, launches, *resume) == 3
    assert gpu.call_count == calls
    gpu.side_effect = None
    assert _cli(root, offline_id, plan, launches, *resume, "--cap", "1000") == 4
    assert verify_report.build(root)[0]["coverage"]["uncovered"] == []


def test_finished_run_over_cap_stays_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--cap", "50")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []
    assert _cli(root, offline_id, plan, launches, "run", "--plan", str(root)) == 4
    gpu.side_effect = lambda: check.time.sleep(20)
    for _ in range(2):
        assert _cli(root, offline_id, plan, launches, "resume", str(root)) == 4
    assert gpu.call_count == 2
    assert verify_report.build(root)[0]["coverage"]["uncovered"] == []
    assert not list(root.glob("budget-*"))


@pytest.mark.parametrize(("name", "run_id"), [("", None), ("plan.json", "custom")])
def test_relative_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, name: str, run_id: str | None
):
    args, probe, _, eligible = calibrated
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "cost.json").write_text('{"row_ms":1}')
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args[:2], seed=seed, directory="candidate/verify-run")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    _ctest(monkeypatch, lambda _suite: True)
    launches: list[dict[str, Any]] = []
    identity = ["--run-id", run_id] if run_id else []
    with pytest.raises(KeyboardInterrupt):
        _cli(root, offline_id, plan, launches, "run", "--plan", f"./verify-run/{name}", *identity, fail_leg=2)
    assert parse(raw(root / "plan.json"))["run_id"] == (run_id or offline_id)
    assert _cli(root, offline_id, plan, launches, "resume", "./verify-run", *identity) == 4
    for row in launches:
        # The server resolves its cache in its own checkout.
        cache = Path(row["tree"]) / row["env"]["ENGINE_CACHE_DIR"]
        assert (cache / "cost.json").is_file()
    verify.main(["report", "./verify-run"])
    report = verify_report.build(root)[0]
    assert report["coverage"]["uncovered"] == []
    assert [row["status"] for row in report["coverage"]["attempts"]] == ["interrupted", "complete"]
    assert (root / "final-1/ctest-edges.xml").exists()
    with pytest.raises(ValueError, match="absolute run directory"):
        verify.execute_plan(Path("verify-run"), offline_id, "first", MagicMock())


def test_failed_gpu_tests_have_a_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    gpu.side_effect = check.Stop(f"failed: kl_test ({root}/ctest-gpu.log)")
    launches: list[dict[str, Any]] = []
    assert _cli(root, offline_id, plan, launches, "run", "--plan", str(root)) == 2
    report = parse(raw(root / "report.json"))
    assert report["coverage"]["gpu_tests"]["status"] == "failed"
    assert report["coverage"]["uncovered"] == [*check.QUICK, "GPU tests", "final tests"]
    summary = raw(root / "summary.md").decode()
    assert "GPU tests: failed (failed: kl_test" in summary
    assert str(root) not in summary
    status = root / "reservation-1/gpu-tests.json"
    saved = raw(status)
    status.write_bytes(encode(parse(saved) | {"status": "passed", "reason": ""}))
    with pytest.raises(ValueError, match="GPU"):
        verify_report.write(root)
    assert raw(root / "summary.md").decode() == summary
    status.write_bytes(saved)
    gpu.side_effect = None
    assert _cli(root, offline_id, plan, launches, "resume", str(root)) == 4
    assert "GPU tests: passed." in raw(root / "summary.md").decode()


def test_missing_final_test_program_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args[:2], "--rounding")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    monkeypatch.setattr(check.Check, "kl_ab", MagicMock(side_effect=FileNotFoundError("no kl_test")))
    assert _cli(root, offline_id, plan, [], "run", "--plan", str(root)) == 2
    final = parse(raw(root / "report.json"))["coverage"]["final_tests"]
    assert (final["status"], final["reason"]) == ("failed", "required final tests failed: no kl_test")


def _piece_worker(root: Path, pin: str, name: str, mode: str, pages: int):
    """Fresh interpreter and actual piece CLI. Substitute devices, host counters, servers and test executables."""
    launches: list[dict[str, Any]] = []
    host = replace(HOST, driver="changed") if mode == "driver" else HOST
    active = 0

    def log(event: str):
        with (root / "calls").open("a") as stream:
            print(event, file=stream)

    def inventory(checkout: Any):
        assert checkout.guard() == 22 * GIB
        log("probe")
        if mode == "admit":
            check.time.sleep(9)
        return host

    def suite(label: str):
        nonlocal active
        log(label)
        active += 2
        check.time.sleep(90 if mode in ("slow", "kill-cap") else 2)
        return not mode.endswith("fail")

    def response(leg: int, request: int) -> float:
        if request == 1:
            log("leg")
        if mode == "kill" and leg == 2:
            os.kill(os.getpid(), signal.SIGKILL)
        return 0

    def kl(prompt: int):
        return suite(f"kl:{prompt}")

    def swapped():
        if mode == "kill-swap" and (root / "reservation-1/piece.json").exists():
            return pages + (1 << 18) + 1
        return pages if mode.startswith("kill") else pages + active + len(launches)

    with (
        pytest.MonkeyPatch.context() as mp,
        patch.object(verify, "_commit", return_value=REVISION),
        patch.object(verify, "_available_gib", return_value=64),
        patch.object(verify, "_swap_pages", side_effect=swapped),
        patch("tools.verify_probe.host_identity", return_value=HOST.host),
        patch("tools.verify_probe._inventory", side_effect=inventory),
        patch("tools.verify_probe._Checkout.probe", return_value=(host, RAM.free)),
        patch("tools.verify_probe.resources", return_value=RAM),
        patch(
            "tools.verify_probe._Setup",
            return_value=SimpleNamespace(
                profile="flash-next", draft_dir=MagicMock(return_value=None), open_config=setup.open_config
            ),
        ),
        patch.object(setup, "table_of", return_value=TABLE),
        patch.object(check.Check, "preflight", side_effect=AssertionError("repeated preflight")),
        patch.object(verify, "_build_digest", side_effect=AssertionError("repeated build")),
        patch("tools.verify_files._draft_digest", side_effect=AssertionError("repeated draft hash")),
        patch.object(verify, "_priced", side_effect=AssertionError("repeated planning")),
        patch.object(verify_history, "read", side_effect=AssertionError("repeated history")),
        patch.object(verify_report, "write", side_effect=AssertionError("report in worker")),
        patch.object(check.Check, "kl_ab", side_effect=kl),
    ):
        _ctest(mp, suite)
        if mode.startswith("kill-"):

            def stop(*args: Any, **kwargs: Any):
                if mode.startswith("kill-result"):
                    original(*args, **kwargs)
                os.kill(os.getpid(), signal.SIGKILL)

            original = verify_pieces.record
            mp.setattr(verify_pieces, "record" if mode.startswith(("kill-result", "kill-before")) else "seal", stop)
        args = ["piece", str(root), name, "--prepared", str(root / "prepared"), "--prepared-id", pin]
        if mode == "recover":
            args += ["--reconcile", "confirmed killed worker"]
        if mode == "extend":
            args += ["--cap", "300"]
        _execute(root, "", None, history=None, standalone=True, launches=launches, response_delay=response, cli=args)


def _piece_run(root: Path, pin: str, name: str, mode: str = "", *, expected: int | None = None):
    if expected is None:
        expected = 4 if name == "edges" else 0
    pages = 1000 * (1 + len(list(root.glob("reservation-*"))))
    if mode.startswith("kill") or mode == "recover":
        pages = int(
            next(
                line.split()[1] for line in Path("/proc/vmstat").read_text().splitlines() if line.startswith("pswpout ")
            )
        )
    child = multiprocessing.get_context("spawn").Process(target=_piece_worker, args=(root, pin, name, mode, pages))
    child.start()
    child.join(30)
    assert child.exitcode == expected


def _prepare_pieces(plan: verify.Plan, root: Path, monkeypatch: pytest.MonkeyPatch) -> verify.Prepared:
    monkeypatch.chdir(plan.inputs["b"])
    with patch.object(check, "git", return_value=REVISION):
        prepared = verify.prepare(plan, root / "cpu", 22)
    (root / "prepared").write_bytes(prepared.data)
    return prepared


@pytest.mark.parametrize("window", ["before", "result", "end", "recovery", "sealed"])
def test_gpu_failure_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, window: str):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2])
    prepared = _prepare_pieces(plan, root, monkeypatch)
    mode = "end" if window == "recovery" else window
    if mode == "sealed":
        _piece_run(root, prepared.sha256, "gpu", "fail", expected=2)
    else:
        _piece_run(root, prepared.sha256, "gpu", f"kill-{mode}-fail", expected=-signal.SIGKILL)
    directory = root / "reservation-1"
    assert (directory / "end.json").exists() == (mode in ("end", "sealed"))
    assert (directory / "piece.json").exists() == (mode != "before")
    if window == "recovery":
        verify_pieces.seal(directory, interruption="confirmed interruption")
    path = directory / "gpu-tests.json"
    assert parse(raw(path))["status"] == "failed"
    verify.main(["report", str(root)])
    coverage = parse(raw(root / "report.json"))["coverage"]
    gpu = coverage["gpu_tests"]
    assert "GPU tests" in coverage["uncovered"]
    with patch.object(verify, "_commit", return_value=REVISION), pytest.raises(ValueError, match="failed"):
        verify.next_piece(root, prepared, reconcile_reason="confirmed interruption")
    if window == "before":
        assert gpu == {"status": "not run", "reason": ""}
        return
    assert gpu["status"] == "failed"
    assert "ze_smoke_test" in gpu["reason"]
    summary = raw(root / "summary.md").decode()
    assert "GPU tests: failed" in summary
    assert str(root) not in summary + gpu["reason"]
    assert ("incomplete" in gpu["reason"]) == (window != "sealed")
    assert ("incomplete" in summary) == (window != "sealed")
    path.write_bytes(encode({"status": "passed", "reason": ""}))
    with pytest.raises(ValueError, match="changed suite evidence"):
        verify_report.build(root)


@pytest.mark.parametrize("failed", [False, True])
def test_piece_report_gpu_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, failed: bool):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2])
    assert verify_report.write(root)["coverage"]["gpu_tests"]["status"] == "not run"
    prepared = _prepare_pieces(plan, root, monkeypatch)
    _piece_run(root, prepared.sha256, "gpu", "fail" if failed else "", expected=2 if failed else 0)
    verify.main(["report", str(root)])
    saved = raw(root / "report.json")
    status = "failed" if failed else "passed"
    assert parse(saved)["coverage"]["gpu_tests"]["status"] == status
    directory = root / "reservation-1"
    path = directory / "gpu-tests.json"
    original = raw(path)
    path.write_bytes(encode({"status": "passed" if failed else "failed", "reason": "edited"}))
    with pytest.raises(SystemExit) as error:
        verify.main(["report", str(root)])
    assert error.value.code == 2
    assert raw(root / "report.json") == saved
    path.write_bytes(original)
    for filename in ("suite/ctest-gpu.xml", "piece.json", "end.json", "piece.seal"):
        path = directory / filename
        original = raw(path)
        path.write_bytes(encode({}))
        with pytest.raises(ValueError, match=r"changed (suite evidence|piece)"):
            verify_report.build(root)
        path.write_bytes(original)
    assert verify_report.write(root)["coverage"]["gpu_tests"]["status"] == status
    admission = root / "admission.json"
    envelope = parse(raw(admission))
    envelope["manifest"]["offline_sha256"] = "0" * 64
    admission.write_bytes(encode(envelope))
    with pytest.raises(ValueError, match="offline plan changed"):
        verify_report.build(root)


def test_piece_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, *_ = calibrated
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "mtp-experts-0123456789abcdef-card0.bin").write_bytes(b"expert")
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2], "--rounding", "--isolate", "short", seed=seed)
    prepared = _prepare_pieces(plan, root, monkeypatch)
    pin = prepared.sha256
    with patch.object(verify, "_commit", return_value=REVISION):
        for name in ("gpu", "block:1", "block:2", "kl", "edges"):
            assert verify.next_piece(root, prepared) == name
            _piece_run(root, pin, name)
            if name == "gpu":
                _piece_run(root, pin, "gpu", expected=2)
        assert verify.next_piece(root, prepared) is None
    assert (root / "calls").read_text().splitlines() == [
        "probe",
        "gpu",
        "probe",
        *(["leg"] * 4),
        "probe",
        *(["leg"] * 4),
        "probe",
        "kl:0",
        "probe",
        "edges",
    ]
    end = parse(raw(root / "reservation-5/end.json"))
    assert end["pages"] == 14
    assert 6 <= end["elapsed"] < 150
    assert verify_report.write(root)["coverage"]["final_tests"]["status"] == "passed"
    assert verify_history.read(root) is not None


def test_piece_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2])
    pin = _prepare_pieces(plan, root, monkeypatch).sha256
    _piece_run(root, pin, "gpu")
    _piece_run(root, pin, "block:1", "kill", expected=-signal.SIGKILL)
    _piece_run(root, pin, "block:1", expected=2)
    _piece_run(root, pin, "block:1", "recover")
    assert parse(raw(root / "block-1-attempt-1/outcome.json"))["kind"] == "interrupted"
    assert (root / "block-1-attempt-2/sealed").exists()
    calls = (root / "calls").read_text().splitlines()
    assert calls.count("gpu") == 1
    assert calls.count("leg") == 6


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("gpu", "kill-result"),
        ("gpu", "kill-end"),
        ("block:1", "kill-result"),
        ("block:1", "kill-before"),
        ("kl", "kill-end"),
        ("edges", "kill-result"),
    ],
)
def test_piece_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, name: str, mode: str):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2], "--suite", "screen", "--rounding")
    prepared = _prepare_pieces(plan, root, monkeypatch)
    pin = prepared.sha256
    order = ["gpu", "block:1", "kl", "edges"]
    index = order.index(name)
    for step in order[:index]:
        _piece_run(root, pin, step)
    _piece_run(root, pin, name, mode, expected=-signal.SIGKILL)
    old = root / f"reservation-{index + 1}"
    assert (old / "end.json").exists() == (mode == "kill-end")
    assert not (old / "piece.seal").exists()
    saved = {p: raw(p) for p in old.glob("*.json")}
    live = verify_report.write(root)["coverage"]
    if name == "gpu":
        assert live["gpu_tests"]["status"] == "not run"
    elif name == "block:1":
        assert live["blocks"][0]["status"] != "complete"
    else:
        assert live["final_tests"]["attempts"][-1]["status"] == "interrupted"
    if index:
        with pytest.raises(ValueError, match="unresolved piece"):
            verify_history.read(root)
    with patch.object(verify, "_commit", return_value=REVISION):
        with pytest.raises(ValueError, match="unresolved piece"):
            verify.next_piece(root, prepared)
        assert verify.next_piece(root, prepared, reconcile_reason="confirmed kill") == name
        _piece_run(root, pin, name, "recover")
        assert all(raw(p) == data for p, data in saved.items())
        end = parse(raw(old / "end.json"))
        assert end == parse(raw(root / f"reservation-{index + 2}/start.json"))["boundary"]
        assert end["elapsed"] >= max(parse(raw(p))["boundary"]["elapsed"] for p in old.glob("sample-*.json"))
        assert parse(raw(old / "piece.seal"))["interruption"] == "confirmed killed worker"
        for step in order[index + 1 :]:
            assert verify.next_piece(root, prepared) == step
            _piece_run(root, pin, step)
        assert verify.next_piece(root, prepared) is None
    calls = (root / "calls").read_text().splitlines()
    for step, event in zip(order, ["gpu", "leg", "kl:0", "edges"], strict=True):
        assert calls.count(event) == (4 if event == "leg" else 1) * (2 if step == name else 1)
    history = verify_history.read(root)
    assert history is not None
    assert set(history.history.builds) == {"A", "B"}
    assert history.history.final == pytest.approx(4)
    coverage = verify_report.write(root)["coverage"]
    assert coverage["uncovered"] == []
    if name == "block:1":
        assert [row["status"] for row in coverage["attempts"]] == ["interrupted", "complete"]
    if name in ("kl", "edges"):
        assert sum(row["status"] == "interrupted" for row in coverage["final_tests"]["attempts"]) == 1


@pytest.mark.parametrize("damage", ["evidence", "result", "end", "seal", "swap", "cap"])
def test_piece_recovery_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, damage: str):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args, "--cap", "70")
    pin = _prepare_pieces(plan, root, monkeypatch).sha256
    old = root / "reservation-1"
    if damage == "seal":
        _piece_run(root, pin, "gpu")
        (old / "piece.seal").write_bytes(encode({}))
    else:
        mode = f"kill-{damage}" if damage in ("swap", "cap") else "kill-end"
        _piece_run(root, pin, "gpu", mode, expected=-signal.SIGKILL)
        if damage == "evidence":
            (old / "suite/ctest-gpu.xml").write_text("changed")
        elif damage == "result":
            (old / "piece.json").write_bytes(encode({"status": "passed"}))
        elif damage == "end":
            (old / "end.json").write_bytes(encode({"eligible": True, "elapsed": 0, "pages": 0}))
    _piece_run(root, pin, "gpu", "recover", expected=3 if damage == "cap" else 2)
    assert not (root / "reservation-2").exists()
    assert (root / "calls").read_text().splitlines() == ["probe", "gpu"]


@pytest.mark.parametrize("change", ["pin", "driver", "model", "evidence", "fail"])
def test_piece_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, change: str):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args[:2])
    pin = _prepare_pieces(plan, root, monkeypatch).sha256
    _piece_run(root, pin, "gpu", change if change == "fail" else "", expected=2 if change == "fail" else 0)
    if change == "pin":
        pin = "0" * 64
    elif change == "model":
        Path(plan.inputs["model"]).write_bytes(b"changed")
    elif change == "evidence":
        (root / "reservation-1/suite/results.jsonl").write_text("different")
    _piece_run(root, pin, "block:1", change, expected=2)
    assert (root / "calls").read_text().splitlines() == ["probe", "gpu"] + (["probe"] if change == "driver" else [])


@pytest.mark.parametrize("paired", [False, True])
def test_piece_final_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, paired: bool):
    args, *_ = calibrated
    flags = (*args[:2], "--suite", "screen", *(("--rounding",) if paired else ()))
    here = Path.cwd()
    plan, source, _ = _plan(tmp_path, monkeypatch, *flags, directory="source")
    pin = _prepare_pieces(plan, source, monkeypatch).sha256
    for name in ("gpu", "block:1", *(("kl",) if paired else ()), "edges"):
        _piece_run(source, pin, name, "admit" if name == "edges" else "")
    spent = parse(raw(source / "reservation-2/end.json"))["elapsed"]
    monkeypatch.chdir(here)
    plan, root, _ = _plan(tmp_path, monkeypatch, *flags, "--history", str(source), "--cap", str(spent + 12))
    assert plan.budget.final is not None
    assert plan.budget.final.seconds == pytest.approx(4 if paired else 2)
    prepared = _prepare_pieces(plan, root, monkeypatch)
    pin = prepared.sha256
    _piece_run(root, pin, "gpu")
    _piece_run(root, pin, "block:1")
    if paired:
        _piece_run(root, pin, "kl")
        # Admission leaves one second, less than the two seconds needed for edges.
        _piece_run(root, pin, "edges", "admit", expected=3)
        assert "edges" not in (root / "calls").read_text().splitlines()
        assert verify_budget.decisions(root)[-1].deferred[-1].estimate_s == pytest.approx(2)
    else:
        _piece_run(root, pin, "edges", "slow", expected=3)
        before = verify_report.write(root)["coverage"]["final_tests"]
        assert before["attempts"][0]["status"] == "stopped"
        assert before["attempts"][0]["seconds"] == pytest.approx(90)
        unpriced = verify_history.read(root)
        assert unpriced is not None
        assert unpriced.history.final is None
        _piece_run(root, pin, "edges", expected=3)
    saved = raw(root / "final-1/outcome.json")
    _piece_run(root, pin, "edges", "extend")
    assert raw(root / "final-1/outcome.json") == saved
    report, summary = verify_report.build(root)
    final = report["coverage"]["final_tests"]
    assert final["status"] == "passed"
    assert not final["reason"]
    assert "used_s" not in final
    assert "Final tests: passed." in summary
    assert [a["status"] for a in final["attempts"]] == ["complete" if paired else "stopped", "passed"]
    assert (root / "final-2/outcome.json").is_file()
    for attempt in final["attempts"]:
        if attempt["suite"] == "edges":
            assert (root / attempt["logs"] / "ctest-edges.xml").is_file()
            assert attempt["logs"] in summary
    assert final["attempts"][-1]["seconds"] == pytest.approx(2)
    history = verify_history.read(root)
    assert history is not None
    assert history.history.final == pytest.approx(4 if paired else 2)
    with patch.object(verify, "_commit", return_value=REVISION):
        assert verify.next_piece(root, prepared) is None


def test_piece_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, *_ = calibrated
    plan, root, _ = _plan(tmp_path, monkeypatch, *args, "--cap", "70")
    pin = _prepare_pieces(plan, root, monkeypatch).sha256
    _piece_run(root, pin, "gpu", "slow", expected=3)
    _piece_run(root, pin, "gpu", "extend")
    assert verify_budget.decisions(root)[-1].cap == 300


def _kill_runner(root: Path, offline_id: str, duration: int, *, resume_until: str | None = None):
    """Run until the second server, or resume with a larger cap until the GPU tests or the named record's start."""
    os.setsid()
    link = os.link

    def publish(source: str, path: Path):
        if resume_until and path.name == "start.json" and resume_until in str(path.relative_to(root)):
            os.killpg(os.getpid(), signal.SIGKILL)
        link(source, path)

    launches: list[dict[str, Any]] = []
    origin = time.clock_gettime_ns(time.CLOCK_BOOTTIME) - duration * 10**9

    def kill(leg: int, _request: int) -> float:
        if leg == 2 and not resume_until:
            os.killpg(os.getpid(), signal.SIGKILL)
        return 0

    def boot_time(_clock: int) -> int:
        return origin + 10 * len(launches) * 10**9

    def gpu():
        if resume_until == "GPU tests":
            check.time.sleep(duration)
            os.killpg(os.getpid(), signal.SIGKILL)

    def final(*_: object):
        if resume_until == "final tests":
            os.killpg(os.getpid(), signal.SIGKILL)

    with (
        patch.object(verify, "_commit", return_value=REVISION),
        patch.object(verify, "_available_gib", return_value=64),
        patch.object(verify, "_swap_pages", side_effect=lambda: 100 + 3 * len(launches)),
        patch.object(verify, "_tool_version", return_value="test"),
        patch("tools.verify_probe.host_identity", return_value=HOST.host),
        patch.object(check.time, "clock_gettime_ns", side_effect=boot_time),
        patch.object(os, "link", side_effect=publish),
        patch.object(check.Check, "preflight"),
        patch.object(check.Check, "step2", side_effect=gpu),
        patch.object(check.Check, "ctest", side_effect=final),
        patch.object(setup, "table_of", return_value=TABLE),
        patch.object(setup, "draft_dir", return_value=None),
    ):
        plan = verify.load(root / "offline.json", offline_id)
        arm = _arm(plan)
        with patch.object(verify.Plan, "admit_reserved", return_value=plan.admit(HOST, arm, arm)):
            cli = ["resume", str(root), "--cap", "200"] if resume_until else None
            _execute(
                root, offline_id, plan, history=None, standalone=True, launches=launches, response_delay=kill, cli=cli
            )


@pytest.mark.parametrize("stop", ["resume", "time", "swap", "wait"])
def test_reconcile_sigkill_mid_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, stop: str):
    args, probe, gpu, eligible = calibrated
    options = (*args, "--cap", "70") if stop in ("time", "wait") else args[:2]
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *options)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    duration = 71 if stop == "time" else 21
    child = multiprocessing.get_context("spawn").Process(target=_kill_runner, args=(root, offline_id, duration))
    child.start()
    child.join(timeout=30)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("child did not reach the second server")
    assert child.exitcode == -signal.SIGKILL
    end = root / "reservation-1/end.json"
    first = root / "block-1-attempt-1"
    events = raw(first / "events.jsonl")
    assert not end.exists()
    assert not (first / "outcome.json").exists()
    launches: list[dict[str, Any]] = []

    def resume(reason: str | None):
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, reconcile=reason)

    reason = "operator confirmed the kill"
    later = time.clock_gettime_ns(time.CLOCK_BOOTTIME) + 3600 * 10**9
    with (
        patch.object(verify, "_swap_pages", return_value=111 if stop == "swap" else 107),
        patch.object(check.time, "clock_gettime_ns", return_value=later),
    ):
        with pytest.raises(ValueError, match="--reconcile"):
            resume(None)
        if stop == "resume":
            with (
                patch("tools.verify_probe.host_identity", return_value="rebooted"),
                pytest.raises(ValueError, match="different host or boot"),
            ):
                resume(reason)
            with (
                patch.object(verify, "_swap_pages", return_value=102),
                pytest.raises(ValueError, match="swap counter reset"),
            ):
                resume(reason)
        assert not end.exists()
        gpu.assert_not_called()
        if stop == "swap":
            for confirmation in (reason, None):
                with pytest.raises(ValueError, match="swap limit exceeded"):
                    resume(confirmation)
            gpu.assert_not_called()
            assert not launches
            return
        if stop == "time":
            for confirmation in (reason, None):
                state = resume(confirmation)
                assert (state.completed, state.final) == (frozenset(), "deferred")
                report, _ = verify_report.build(root)
                assert report["coverage"]["host_guard"]["status"] == "incomplete"
                assert not report["verification"]["failed"]
            outcome = parse(raw(first / "outcome.json"))
            assert (outcome["kind"], outcome["reason"]) == ("interrupted", reason)
            gpu.assert_not_called()
            options = ("--cap", "500", "--swap-limit", "10")
            assert _cli(root, offline_id, plan, launches, "resume", str(root), *options) == 4
            assert [str(row["tree"]) for row in launches] == [plan.inputs[arm] for arm in "abba"]
            return
        state = resume(reason)
    assert state.completed
    assert state.last.pages == 7
    assert 61 <= state.last.elapsed < 70
    assert parse(raw(end))["elapsed"] >= 21
    assert parse(raw(end))["pages"] == 7
    assert raw(first / "events.jsonl") == events
    assert not (first / "receipt.json").exists()
    outcome = parse(raw(first / "outcome.json"))
    assert (outcome["kind"], outcome["reason"]) == ("interrupted", reason)
    assert [str(row["tree"]) for row in launches] == [plan.inputs[arm] for arm in "abba"]
    assert (root / "block-1-attempt-2/sealed").exists()


def test_runtime_deferral_and_larger_resume_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str]
):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "100")
    assert all(block.deferred is None for block in plan.budget.blocks)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def cli(*args: str):
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, cli=list(args))

    def slow():
        if len(launches) == 2:
            check.time.sleep(30)

    capsys.readouterr()
    with patch.object(check.Check, "summary", side_effect=slow), pytest.raises(SystemExit) as stopped:
        cli("run", "--plan", str(root))
    assert stopped.value.code == 3
    notice = capsys.readouterr().err.splitlines()
    assert len(notice) == 1
    assert "deferred by the time cap" in notice[0]
    assert "long" in notice[0]
    assert len(launches) == 4
    report, summary = verify_report.build(root)
    assert parse(raw(root / "report.json")) == report
    assert (root / "summary.md").read_text() == summary
    block = report["coverage"]["blocks"][1]
    assert block["status"] == "deferred"
    assert block["reason"] == "deferred by the time cap"
    assert block["estimate_s"] == plan.budget.blocks[1].seconds
    assert 70 < block["used_s"] < 71
    assert block["remaining_s"] == 100 - block["used_s"]
    assert report["coverage"]["uncovered"] == ["long", "final tests"]
    assert "deferred by the time cap" in summary
    assert "40.00 s estimated" in summary
    assert "70.00 s used" in summary
    assert "30.00 s remaining" in summary
    assert "Uncovered (2): long, final tests" in summary
    frozen = {
        name: raw(root / name) for name in ("offline.json", "plan.json", "policy.json", "block-1-attempt-1/sealed")
    }
    with pytest.raises(SystemExit) as lower:
        cli("resume", str(root), "--cap", "80")
    assert lower.value.code == 2
    assert "the time cap is already 100 seconds; use resume without --cap" in capsys.readouterr().err
    gpu.assert_called_once()
    state = _finished(root, cli, "resume", str(root), "--cap", "150")
    assert len(state.completed) == 2
    assert state.last.elapsed > 110
    assert len(launches) == 8
    assert all(raw(root / name) == data for name, data in frozen.items())
    assert (root / "block-2-attempt-2/sealed").exists()
    final = verify_report.write(root)
    assert final["coverage"]["uncovered"] == []
    assert final["coverage"]["blocks"][1]["status"] == "complete"
    assert final["plan"]["cap"] == 150
    assert final["plan"]["original_cap"] == 100
    assert _finished(root, cli, "resume", str(root)).completed == state.completed
    for cap, message in (("150", "already 150 seconds"), ("300", "a block has started since the deferral")):
        with pytest.raises(SystemExit) as refused:
            cli("resume", str(root), "--cap", cap)
        assert refused.value.code == 2
        assert message in capsys.readouterr().err
    assert len(launches) == 8
    increase = root / "budget-2.json"
    increase.write_bytes(encode(parse(raw(increase)) | {"cap": 200}))
    with pytest.raises(ValueError, match="changed budget decision"):
        verify_report.build(root)


@pytest.mark.parametrize("first", ["plain", "small", "failure", "sigkill"])
def test_raise_after_costly_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str], first: str
):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "100")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def cli(*args: str):
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, cli=list(args))

    gpu.side_effect = lambda: check.time.sleep(30)
    with pytest.raises(SystemExit) as deferred:
        cli("run", "--plan", str(root))
    assert deferred.value.code == 3
    sealed = root / "block-1-attempt-1/sealed"
    evidence = raw(sealed)
    assert 70 < parse(raw(root / "reservation-1/end.json"))["elapsed"] < 71
    resume = ("resume", str(root))
    capsys.readouterr()
    if first == "sigkill":
        child = multiprocessing.get_context("spawn").Process(
            target=_kill_runner, args=(root, offline_id, 40), kwargs={"resume_until": "GPU tests"}
        )
        child.start()
        child.join(timeout=30)
        if child.is_alive():
            child.kill()
            child.join()
            pytest.fail("resume did not reach GPU tests")
        assert child.exitcode == -signal.SIGKILL
        assert not (root / "reservation-2/end.json").exists()
        resume += ("--reconcile", "confirmed GPU test interruption")
        monkeypatch.setattr(verify, "_swap_pages", lambda: 100)
    else:

        def costly():
            check.time.sleep(40)
            if first == "failure":
                raise check.Stop("probe failure")

        gpu.side_effect = costly
        options = () if first == "plain" else ("--cap", "105" if first == "small" else "200")
        with pytest.raises(SystemExit) as stopped:
            cli(*resume, *options)
        assert stopped.value.code == (2 if first == "failure" else 3)
        assert ("probe failure" if first == "failure" else "deferred by the time cap") in capsys.readouterr().err
        assert 110 < parse(raw(root / "reservation-2/end.json"))["elapsed"] < 111
        if first != "failure":
            with pytest.raises(SystemExit) as refused:
                cli(*resume)
            assert refused.value.code == 3
            assert gpu.call_count == 2
    before = verify_report.build(root)[0]["plan"]["cap"]
    gpu.side_effect = lambda: check.time.sleep(40)
    state = _finished(root, cli, *resume, "--cap", "250")
    assert before == {"plain": 100, "small": 105, "failure": 200, "sigkill": 200}[first]
    assert len(state.completed) == 2
    assert 190 < state.last.elapsed < 250
    assert len(launches) == 8
    assert raw(sealed) == evidence
    assert parse(raw(root / "report.json"))["plan"]["cap"] == 250


@pytest.mark.parametrize("record", ["reservation-2", "block-2-attempt-2", "final-1", "final tests"])
def test_kill_before_start_record_is_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, record: str
):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "100")
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []

    def cli(*args: str):
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, cli=list(args))

    gpu.side_effect = lambda: check.time.sleep(30)
    with pytest.raises(SystemExit) as deferred:
        cli("run", "--plan", str(root))
    assert deferred.value.code == 3
    spent = parse(raw(root / "reservation-1/end.json"))["elapsed"]
    child = multiprocessing.get_context("spawn").Process(
        target=_kill_runner, args=(root, offline_id, 60), kwargs={"resume_until": record}
    )
    child.start()
    child.join(timeout=30)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail(f"resume did not reach {record}")
    assert child.exitcode == -signal.SIGKILL
    if record == "final tests":
        assert (root / "final-1/start.json").exists()
        assert "attempt 1" not in verify_report.build(root)[1]
        assert "Final tests: not run (stopped before saving an outcome)" in verify_report.build(root)[1]
    else:
        assert list(root.glob(f".{record}-*"))
        assert not (root / record).exists()
    monkeypatch.setattr(verify, "_swap_pages", lambda: 112)
    gpu.side_effect = None
    state = _finished(root, cli, "resume", str(root), "--reconcile", "confirmed kill")
    assert len(state.completed) == 2
    assert state.last.elapsed > spent + 40
    report = verify_report.build(root)[0]
    assert report["plan"]["cap"] == 200
    assert report["coverage"]["uncovered"] == []
    attempts = [row["status"] for row in report["coverage"]["final_tests"]["attempts"]]
    assert attempts == (["interrupted", "passed"] if record == "final tests" else ["passed"])


def test_resume_repeats_gpu_tests_with_their_own_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    _ctest(monkeypatch, lambda _suite: True)
    with pytest.raises(KeyboardInterrupt):
        _execute(root, offline_id, plan, history=None, standalone=True, fail_leg=1)
    assert _execute(root, offline_id, plan, history=None, standalone=True).completed
    assert all((root / f"reservation-{number}/ctest-gpu.xml").exists() for number in (1, 2))


def test_failed_start_record_leaves_no_reservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    with patch.object(os, "link", side_effect=OSError("disk full")), pytest.raises(OSError, match="disk full"):
        _execute(root, offline_id, plan, history=None, standalone=True)
    gpu.assert_not_called()
    assert not [path for path in root.iterdir() if "reservation" in path.name]
    assert _execute(root, offline_id, plan, history=None, standalone=True).completed


def test_cap_stops_before_a_block_that_cannot_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, gpu, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--cap", "60")
    quick, long = plan.budget.blocks
    assert quick.seconds is not None
    assert 40 < quick.seconds < 41
    assert quick.builds == (("A", 1e-6), ("B", 1e-6))
    assert not long.builds
    saved = parse(raw(tmp_path / "calibration/block-1-attempt-1/receipt.json"))
    assert quick.cumulative == pytest.approx(saved["end"]["elapsed"], abs=1e-10)
    assert quick.deferred is None
    assert long.seconds is not None
    assert long.seconds > 40
    assert long.deferred == "hard cap"
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    launches: list[dict[str, Any]] = []
    state = _execute(root, offline_id, plan, history=None, standalone=True, launches=launches)
    gpu.assert_called_once()
    assert len(launches) == 4
    assert state.completed == frozenset({tuple(verify_budget.groups(_cases(plan))[0])})
    assert [case.workload for case in state.deferred] == ["long"]
    assert not (root / "block-2-attempt-1").exists()
    report = verify_report.write(root)
    assert report["coverage"]["blocks"][0]["status"] == "complete"
    assert report["coverage"]["blocks"][1]["status"] == "deferred"


def test_unknown_cost_under_cap_refuses_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit):
        _plan(tmp_path, monkeypatch, "--cap", "100")
    assert "unknown cost under hard cap" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_saved_cost_over_cap_refuses_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str]
):
    args, _, gpu, _ = calibrated
    with pytest.raises(SystemExit):
        _plan(tmp_path, monkeypatch, *args, "--cap", "39")
    assert "first block exceeds" in capsys.readouterr().err
    gpu.assert_not_called()
    assert not (tmp_path / "run").exists()


def test_history_rejects_changed_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str]
):
    args, _, _, _ = calibrated
    events = tmp_path / "calibration/block-1-attempt-1/events.jsonl"
    events.write_bytes(events.read_bytes().replace(b'"kind":"request"', b'"kind":"other"', 1))
    with pytest.raises(SystemExit):
        _plan(tmp_path, monkeypatch, *args)
    assert "invalid verification history" in capsys.readouterr().err


def test_history_matches_host_build_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, gpu, eligible = calibrated
    with patch("tools.verify_probe.host_identity", return_value="other"):
        other, _, _ = _plan(tmp_path, monkeypatch, *args, directory="foreign")
        assert other.budget.blocks[0].seconds is None
    changed, _, _ = _plan(tmp_path, monkeypatch, *args, "--engine-arg=--deterministic", directory="changed")
    assert changed.budget.blocks[0].seconds is None
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--cap", "100")
    assert plan.budget.blocks[0].seconds is not None
    inventory = replace(HOST, driver="different")
    probe.return_value = replace(eligible, plan_id=plan.plan_id, target=replace(eligible.target, inventory=inventory))
    with monkeypatch.context() as work:
        work.chdir(plan.inputs["b"])
        with pytest.raises(ValueError, match="history"):
            _execute(root, offline_id, plan, history=None, standalone=True)
    gpu.assert_not_called()
    (tmp_path / "build/core/libengine-v3.so").write_bytes(b"changed")
    rebuilt, _, _ = _plan(tmp_path, monkeypatch, *args, directory="rebuilt")
    assert rebuilt.budget.blocks[0].seconds is None


@pytest.mark.parametrize(("field", "value"), [("base", "b" * 40), ("model", "/other.gguf")])
def test_report_binds_ordinary_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    _execute(root, offline_id, plan, history=_history(plan))
    verify.main(["report", str(root)])
    saved = raw(root / "report.json")
    path = root / "offline.json"
    data = parse(raw(path))
    data["inputs"][field] = value
    path.write_bytes(encode(data))
    with pytest.raises(SystemExit) as error:
        verify.main(["report", str(root)])
    assert error.value.code == 2
    assert raw(root / "report.json") == saved


def test_report_is_deterministic_and_detects_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan, root, offline_id = _plan(tmp_path, monkeypatch)
    _execute(root, offline_id, plan, history=_history(plan))
    _, first = verify_report.build(root)
    verify_report.write(root)
    saved = (root / "report.json").read_bytes(), (root / "summary.md").read_bytes()
    verify_report.write(root)
    assert ((root / "report.json").read_bytes(), (root / "summary.md").read_bytes()) == saved
    assert verify_report.build(root)[1] == first
    outcome = root / "block-1-attempt-1" / "outcome.json"
    row = parse(outcome.read_bytes())
    row["reason"] = "edited"
    outcome.write_bytes(json.dumps(row).encode() + b"\n")
    with pytest.raises(ValueError, match="changed record"):
        verify_report.build(root)


@pytest.mark.parametrize(
    ("extra", "steps"),
    [
        ((), ["edges"]),
        (("--rounding",), ["kl", "edges"]),
        (("--rounding", "--claim", "prompt"), ["kl", "kl-prompt-512", "edges"]),
    ],
)
def test_final_tests_include_paired_kl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, extra: tuple[str, ...], steps: list[str]
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args[:2], *extra)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    ran: list[str] = []

    def kl(runner: check.Check, prompt: int = 0):
        assert runner.out == root / "final-1"
        ran.append(f"kl-prompt-{prompt}" if prompt else "kl")

    monkeypatch.setattr(check.Check, "kl_ab", kl)
    _ctest(monkeypatch, lambda suite: suite != "edges" or not ran.append(suite))
    assert _execute(root, offline_id, plan, history=None, standalone=True).final == "passed"
    assert ran == steps
    assert _execute(root, offline_id, plan, history=None, standalone=True).final == "passed"
    assert ran == steps


def test_final_test_failure_stays_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str]
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    good = False
    _ctest(monkeypatch, lambda suite: suite != "edges" or good)

    def cli(*args: str):
        return _execute(root, offline_id, plan, history=None, standalone=True, cli=list(args))

    with pytest.raises(SystemExit) as failed:
        cli("run", "--plan", str(root))
    assert failed.value.code == 2
    assert "required final tests failed" in capsys.readouterr().err
    report, summary = verify_report.build(root)
    assert parse(raw(root / "report.json")) == report
    assert report["coverage"]["blocks"][0]["status"] == "complete"
    assert report["coverage"]["uncovered"] == ["final tests"]
    assert report["coverage"]["final_tests"]["status"] == "failed"
    assert "Uncovered (1): final tests" in summary
    assert "Final tests: failed (required final tests failed: failed: api_test, vision_test, encoder_test" in summary
    assert str(root) not in summary + str(report)
    first = {path.name: path.read_bytes() for path in (root / "final-1").iterdir()}
    assert {"outcome.json", "ctest-edges.xml", "results.jsonl"} <= first.keys()
    good = True
    _finished(root, cli, "resume", str(root))
    report, summary = verify_report.build(root)
    assert report["coverage"]["uncovered"] == []
    assert [row["status"] for row in report["coverage"]["final_tests"]["attempts"]] == ["failed", "passed"]
    assert "Final tests: passed." in summary
    assert "Earlier final tests, attempt 1: failed (required final tests failed" in summary
    assert {path.name: path.read_bytes() for path in (root / "final-1").iterdir()} == first
    outcome = root / "final-1/outcome.json"
    outcome.write_bytes(encode(parse(raw(outcome)) | {"status": "passed"}))
    with pytest.raises(ValueError, match="changed final test record"):
        verify_report.build(root)


@pytest.mark.parametrize("late", [False, True])
def test_final_tests_respect_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str], *, late: bool
):
    args, probe, _, eligible = calibrated
    monkeypatch.chdir(tmp_path / "candidate")
    seconds = 10 if late else 30

    def tests(suite: str) -> bool:
        if suite == "edges":
            check.time.sleep(seconds)
        return True

    _ctest(monkeypatch, tests)
    monkeypatch.chdir(Path(__file__).parents[2])
    first, history, first_id = _plan(tmp_path, monkeypatch, *args[:2], directory="history")
    probe.return_value = replace(eligible, plan_id=first.plan_id)
    monkeypatch.chdir(first.inputs["b"])
    assert _execute(history, first_id, first, history=None, standalone=True).final == "passed"
    monkeypatch.chdir(Path(__file__).parents[2])
    capsys.readouterr()
    plan, root, offline_id = _plan(
        tmp_path, monkeypatch, *args[:2], "--history", str(history), "--cap", "60", "--target", "60"
    )
    printed = capsys.readouterr().out
    final = plan.budget.final
    assert final is not None
    assert final.seconds == pytest.approx(seconds, abs=0.01)
    assert plan.budget.overrun == pytest.approx(0 if late else 10, abs=0.01)
    assert final.deferred == (None if late else "hard cap")
    assert ("Uncovered: final tests" in printed) == (not late)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    seconds = 50 if late else 30
    launches: list[dict[str, Any]] = []

    def cli(*args: str):
        return _execute(root, offline_id, plan, history=None, standalone=True, launches=launches, cli=list(args))

    with pytest.raises(SystemExit) as deferred:
        cli("run", "--plan", str(root))
    assert deferred.value.code == 3
    assert "deferred by the time cap: final tests" in capsys.readouterr().err
    assert (root / "final-1").exists() == late
    report, summary = verify_report.build(root)
    row = report["coverage"]["final_tests"]
    assert report["coverage"]["uncovered"] == ["final tests"]
    assert (row["status"], row["reason"]) == ("not run", "deferred by the time cap")
    assert row["estimate_s"] == pytest.approx(seconds, abs=0.01)
    assert f"Final tests: not run (deferred by the time cap: {seconds}.00 s estimated" in summary
    assert [entry["status"] for entry in row["attempts"]] == (["stopped"] if late else [])
    with pytest.raises(SystemExit) as again:
        cli("resume", str(root))
    assert again.value.code == 3
    _finished(root, cli, "resume", str(root), "--cap", "200")
    assert len(launches) == 4
    report, summary = verify_report.build(root)
    assert report["coverage"]["uncovered"] == []
    assert report["coverage"]["final_tests"]["status"] == "passed"
    assert ("Earlier final tests, attempt 1: stopped (time cap exceeded" in summary) == late


@pytest.mark.parametrize("cause", ["history failed", "different tests"])
def test_unknown_final_test_cost_defers_under_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any, capsys: pytest.CaptureFixture[str], cause: str
):
    args, probe, _, eligible = calibrated
    monkeypatch.setattr(check.Check, "kl_ab", MagicMock())
    options = args
    if cause == "history failed":
        _ctest(monkeypatch, lambda suite: suite != "edges")
        first, history, first_id = _plan(tmp_path, monkeypatch, *args[:2], directory="history")
        probe.return_value = replace(eligible, plan_id=first.plan_id)
        with monkeypatch.context() as work:
            work.chdir(first.inputs["b"])
            with pytest.raises(ValueError, match="final tests failed"):
                _execute(history, first_id, first, history=None, standalone=True)
        options = (*args[:2], "--history", str(history))
    else:
        options = (*args, "--rounding")
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *options, "--cap", "500")
    assert plan.budget.blocks[0].deferred is None
    assert plan.budget.final == verify_budget.Final(
        None, plan.budget.blocks[0].cumulative, "unknown cost under hard cap"
    )
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    with pytest.raises(SystemExit) as deferred:
        _execute(root, offline_id, plan, history=None, standalone=True, cli=["run", "--plan", str(root)])
    assert deferred.value.code == 3
    assert "final tests" in capsys.readouterr().err
    assert "Final tests: not run (deferred by the time cap: no estimate available" in raw(root / "summary.md").decode()
    assert not (root / "final-1").exists()


def test_swap_limit_during_final_tests_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    pages = [0]
    _ctest(monkeypatch, lambda suite: suite != "edges" or not pages.append(11))
    monkeypatch.setattr(verify, "_swap_pages", lambda: pages[-1])
    for _ in range(2):
        with pytest.raises(ValueError, match="cumulative swap limit exceeded"):
            _execute(root, offline_id, plan, history=None, standalone=True)
    report = verify_report.build(root)[0]
    assert report["coverage"]["final_tests"]["status"] == "not run"
    assert report["coverage"]["final_tests"]["attempts"][0]["status"] == "stopped"
    assert report["coverage"]["uncovered"] == ["final tests"]


@pytest.mark.parametrize("fail_tests", [False, True])
def test_host_guard_at_reservation_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calibrated: Any,
    capsys: pytest.CaptureFixture[str],
    fail_tests: bool,
):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    _ctest(monkeypatch, lambda suite: suite != "edges" or not fail_tests)
    outcome = root / "final-1" / "outcome.json"
    monkeypatch.setattr(verify, "_available_gib", lambda: 0 if outcome.exists() else 64)
    code = _cli(root, offline_id, plan, [], "run", "--plan", str(root))
    assert parse(raw(root / "reservation-1" / "end.json"))["eligible"] is False
    assert code == 2
    expected = "required final tests failed" if fail_tests else "ineligible host boundary"
    assert expected in capsys.readouterr().err
    report, summary = verify_report.build(root)
    assert report == parse(raw(root / "report.json"))
    assert report["verification"]["failed"]
    assert report["verification"]["correctness"] != "passed"
    assert report["coverage"]["gpu_tests"]["status"] == "passed"
    assert "Host guard: ineligible host boundary." in summary


def test_standalone_report_needs_closing_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any):
    args, probe, _, eligible = calibrated
    plan, root, offline_id = _plan(tmp_path, monkeypatch, *args)
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    assert _execute(root, offline_id, plan, history=None, standalone=True).final == "passed"
    end = root / "reservation-1" / "end.json"
    boundary = parse(raw(end))
    end.unlink()
    report, summary = verify_report.build(root)
    assert report["coverage"]["final_tests"]["status"] == "passed"
    assert report["coverage"]["host_guard"]["status"] == "incomplete"
    assert report["verification"]["coverage"] == "partial"
    assert report["verification"]["correctness"] == "unknown"
    assert report["verification"]["exit_code"] != 0
    assert "missing reservation end.json" in summary
    end.write_bytes(encode(dict(eligible=True)))
    with pytest.raises(ValueError, match="invalid standalone reservation end"):
        verify_report.build(root)
    end.write_bytes(encode(dict(boundary, recovered=True)))
    with pytest.raises(ValueError, match="invalid reservation recovery"):
        verify_report.build(root)
    end.write_bytes(encode(dict(boundary, recovered=True, eligible=False, pages=11)))
    report, _ = verify_report.build(root)
    assert report["coverage"]["host_guard"]["reason"] == "cumulative swap limit exceeded: 11 > 10 pages"
    assert report["verification"]["failed"]


def test_deferred_optional_work_does_not_skip_required_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibrated: Any
):
    args, probe, _, eligible = calibrated
    skipped: dict[str, str] = {}
    selected = ((*check.QUICK, "long"), ("long",), skipped)
    with patch.object(verify, "_select_cases", return_value=selected):
        plan, root, offline_id = _plan(tmp_path, monkeypatch, *args, "--claim", "prompt", "--target", "60")
    assert [block.deferred for block in plan.budget.blocks] == ["exceeds budget with mandatory work", None]
    probe.return_value = replace(eligible, plan_id=plan.plan_id)
    monkeypatch.chdir(plan.inputs["b"])
    state = _execute(root, offline_id, plan, history=None, standalone=True)
    assert len(state.completed) == 1
    assert state.final == "passed"
    assert [case.workload for case in state.deferred] == list(check.QUICK)
    assert verify_report.build(root)[0]["coverage"]["uncovered"] == list(check.QUICK)


def test_hardware_rejects_mock_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("C0VEN_TEST_MOCK_PORT", raising=False)
    plan, _, _ = _plan(tmp_path, monkeypatch)
    monkeypatch.setenv("C0VEN_TEST_MOCK_HOST", "fake")
    with pytest.raises(ValueError, match="mock host"):
        verify.HostGuard.start(22, 10, plan.inputs)
    monkeypatch.setenv("C0VEN_TEST_MOCK_PORT", "8455")
    with pytest.raises(ValueError, match="mock verification mode changed"):
        verify.HostGuard.start(22, 10, plan.inputs)


def test_host_guard_floor_and_swap(monkeypatch: pytest.MonkeyPatch):
    values = {"avail": 30.0, "pages": 100}
    monkeypatch.setattr(verify, "_available_gib", lambda: values["avail"])
    monkeypatch.setattr(verify, "_swap_pages", lambda: values["pages"])
    guard = verify.HostGuard.start(22.0, 10)
    assert guard.guard() == 22 * (1 << 30)
    boundary = guard.boundary()
    assert boundary.eligible
    assert boundary.pages == 0
    assert boundary.elapsed >= 0
    values["pages"] = 111
    assert not guard.boundary().eligible
    with pytest.raises(ValueError, match="host swap limit"):
        guard.guard()
    values["pages"] = 100
    values["avail"] = 21.9
    assert not guard.boundary().eligible
    with pytest.raises(ValueError, match="host memory floor"):
        guard.guard()

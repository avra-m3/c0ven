"""Run real workers, servers and CTest in a small clean checkout, also when the source is read-only."""

import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer, models

from tools import check, check_ctest, verify_history, verify_report

pytestmark = pytest.mark.verify_process
ROOT = Path(__file__).resolve().parents[2]
CLI = [sys.executable, "tools/verify.py"]
GUARD = ["--mem-floor", "1"]
ENCODER = """SUBCASE img8 run
SUBCASE img8 passed 0.99999285488585632 0.99998791383562313
SUBCASES END
PASS"""


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def checkout(tree: Path, *, slow: bool = False, baseline_delay: bool = False) -> None:
    for directory in ("engine", "frontend", "tools", "shared"):
        shutil.copytree(ROOT / directory, tree / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for name in (
        "VERSION",
        "uv.lock",
        "protocol.py",
        "docs/model/tensors-IQ3_S.tsv",
        "docs/model/mtp-manifest.json",
        "docs/model/tensors-IQ3_S.json",
        "reference/messages.jsonl",
        "reference/manifest.json",
        "reference/check/long-255k.json",
        "reference/check/prompts-2x240k.json",
    ):
        path = tree / name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, path)
    if slow or baseline_delay:
        engine = tree / "engine/api/mock.py"
        source = engine.read_text()
        assert source.count("time.sleep(t_ms / 1e3)") == 1
        delay = "0.3 if decoded >= 3 else t_ms / 1e3" if slow else "0.03 + t_ms / 1e3"
        engine.write_text(source.replace("time.sleep(t_ms / 1e3)", f"time.sleep({delay})"))
    if slow:
        # Give the test server a one-second drain.
        frontend = tree / "frontend/__main__.py"
        source = frontend.read_text()
        assert source.count("default=30.0,") == 1
        frontend.write_text(source.replace("default=30.0,", "default=1.0,"))
    (tree / ".gitignore").write_text("build/\n.venv/\n__pycache__/\n")
    (tree / ".venv").symlink_to(sys.prefix)
    # A WordLevel vocabulary covers every possible mock output ID. The template keeps prompts small.
    Tokenizer(models.WordLevel({str(i): i for i in range(262144)}, unk_token="0")).save(str(tree / "model.json"))
    (tree / "model.jinja").write_text("{{ messages[0].content }}")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "Host fixture"],
    ):
        subprocess.run(["git", *args], cwd=tree, check=True)
    tests = tree / "build/core/tests"
    tests.mkdir(parents=True)
    rules: list[str] = []
    for suite, names in check_ctest.REQUIRED["flash-next"].items():
        for name in names:
            executable = tests / name
            output = {
                "encoder_test": ENCODER,
                "ze_smoke_test": "PASS: 2 card(s)",
                "kl_test": "loaded in 15.9 s: 2 card(s), 440 experts per layer cached\nPASS",
            }.get(name, "PASS")
            executable.write_text(f"""#!/bin/sh
echo {name} >> "$CALLS"
echo 'C0VEN MOCK TEST'
if [ "{name}" = ze_smoke_test ]; then
    sleep "${{DELAY:-0}}"
    [ -z "$FAIL_GPU" ] || exit 1
    if [ -n "$AFTER_SMOKE" ]; then
        echo "$AFTER_SMOKE" > "$C0VEN_TEST_MOCK_HOST"
    fi
fi
echo '{output}'
""")
            executable.chmod(0o755)
            rules.extend(
                [f'add_test({name} "{executable}")', f'set_tests_properties({name} PROPERTIES LABELS "{suite}")']
            )
    (tree / "build/CTestTestfile.cmake").write_text("\n".join(rules) + "\n")


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("verify")
    checkout(path)
    return path


@pytest.fixture
def job(tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tree)
    for key in ("ZE_AFFINITY_MASK", "FLASH_REF_DIR", "ENGINE_CACHE_DIR", "ENGINE_MTP_CACHE_DIR", "PYTHONPATH"):
        monkeypatch.delenv(key, raising=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("C0VEN_TEST_MOCK_PORT", str(sock.getsockname()[1]))
    monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
    monkeypatch.delenv("C0VEN_TEST_MOCK_HOST", raising=False)
    return Path(os.path.relpath(tmp_path / "run"))


def invoke(*args: str, expected: int = 0, **env: str) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=90, env=os.environ | env, check=False)
    assert result.returncode == expected, result.stdout + result.stderr
    return result.stdout


def plan(root: Path, *args: str) -> None:
    invoke(
        *CLI,
        "plan",
        "--a",
        ".",
        "--model",
        "model.json",
        "--out",
        str(root),
        "--test-mock-port",
        os.environ["C0VEN_TEST_MOCK_PORT"],
        *([] if "--check" in args or "--suite" in args else ["--skip=fixed=single block fixture"]),
        *args,
    )


def prepare(root: Path) -> str:
    return invoke(
        sys.executable,
        "-c",
        """
from pathlib import Path
import sys
from tools import verify
from tools.verify_files import digest, publish
root = Path(sys.argv[1]).absolute()
path = root / 'offline.json'
prepared = verify.prepare(verify.load(path, digest(path.read_bytes())), root / 'cpu', 1)
publish(root / 'prepared', prepared.data)
print(prepared.sha256)
""",
        str(root),
    ).strip()


def piece(root: Path, pin: str, name: str, *args: str) -> list[str]:
    reason = args[args.index("--reconcile") + 1] if "--reconcile" in args else ""
    actual = invoke(
        sys.executable,
        "-c",
        """
from pathlib import Path
import sys
from tools.verify import Prepared, next_piece
root = Path(sys.argv[1]).absolute()
pin = Prepared((root / 'prepared').read_bytes(), sys.argv[2])
print(next_piece(root, pin, reconcile_reason=sys.argv[3] or None))
""",
        str(root),
        pin,
        reason,
    )
    assert actual.strip() == name
    return [*CLI, "piece", str(root), name, "--prepared", str(root / "prepared"), "--prepared-id", pin, *GUARD, *args]


def events(attempt: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (attempt / "events.jsonl").read_bytes().splitlines()]


def during(command: list[str], attempt: Path, action: str, *, pressure: str = "") -> None:
    with subprocess.Popen(command, start_new_session=True) as worker:
        try:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and worker.poll() is None:
                if (attempt / "events.jsonl").exists() and any(
                    e["leg"] == 2 and e["kind"] == "warm-up" for e in events(attempt)
                ):
                    break
                time.sleep(0.01)
            else:
                pytest.fail("no warm B server")
            server = next(
                pid
                for pid in check.descendants(worker.pid)
                if b"\0-m\0frontend\0" in Path(f"/proc/{pid}/cmdline").read_bytes()
                and b"check_child.py" not in Path(f"/proc/{pid}/cmdline").read_bytes()
            )
            if "run" in command:
                environment = Path(f"/proc/{server}/environ").read_bytes().split(b"\0")
                cache = Path(
                    next(os.fsdecode(v.split(b"=", 1)[1]) for v in environment if v.startswith(b"ENGINE_CACHE_DIR="))
                )
                assert cache.is_absolute()
                assert (cache / "cost.json").is_file()
            if pressure:
                path = Path(os.environ["C0VEN_TEST_MOCK_HOST"])
                temp = path.with_suffix(".new")
                temp.write_text(pressure)
                temp.replace(path)
            if action == "kill":
                os.killpg(worker.pid, signal.SIGKILL)
                assert worker.wait(10) == -signal.SIGKILL
            elif action == "guard":
                assert worker.wait(30) == 2
            elif action == "interrupt":
                worker.send_signal(signal.SIGINT)
                assert worker.wait(10) in (130, -signal.SIGINT)
            else:
                time.sleep(0.08)
                if action == "slow":
                    os.kill(server, signal.SIGSTOP)
                    time.sleep(0.44)
                    os.kill(server, signal.SIGCONT)
                    assert worker.wait(60) == 0
                else:
                    os.kill(server, signal.SIGKILL)
                    assert worker.wait(20) == 2
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)


def report(root: Path) -> dict[str, Any]:
    invoke(*CLI, "report", str(root))
    data = read(root / "report.json")
    assert data["simulated"]
    assert "Mock run" in (root / "summary.md").read_text()
    return data


def check_round(root: Path, attempt: Path) -> None:
    data = report(root)
    assert data["verification"]["regression"] == "not compared"
    assert not data["verification"]["repeat"]
    assert "Mock run" in (root / "pr.md").read_text()
    assert read(root / "policy.json")["simulated"]
    assert read(root / "plan.json")["profile"]["build"] == "mock"
    assert not data["coverage"]["uncovered"]
    rows = events(attempt)
    assert [r["arm"] for r in rows if r["kind"] == "end"] == list("ABBA")
    summary = (root / "summary.md").read_text()
    assert "Uncovered (0): none" in summary
    for arm in "AB":
        for case, count in (("short", 2), ("four", 8), ("mixed", 8)):
            samples = [
                r["payload"] for r in rows if r["kind"] == "request" and r["arm"] == arm and r["scenario"] == case
            ]
            assert len(samples) == count
            assert all(not s["bad"] and s["tokens"] for s in samples)
            median = statistics.median(s["seconds"] for s in samples)
            metrics = data["metrics"][arm][case]
            assert metrics["requests"] == count
            assert metrics["seconds"]["median"] == median
            assert f"| {arm} | {case} | {count} | {median:.3f} |" in summary


@pytest.mark.parametrize("adaptive", [False, True])
def test_unconfirmed_claim_finishes_edges_and_needs_decision(job: Path, adaptive: bool):
    claim = ["--claim", "decode", "--min-gain", "99"]
    if adaptive:
        plan(
            job,
            "--check",
            *claim,
            *[f"--skip={case}=scope" for case in ("same-tokens", "long", "long-two", "one-card")],
        )
        pin = check.sha256(job / "prepared")
        for name in ("gpu", "quick", "quick-fixed"):
            invoke(*piece(job, pin, name))
        invoke(*piece(job, pin, "edges"), expected=4)
        assert (
            invoke(*CLI, "next", str(job), "--prepared", str(job / "prepared"), "--prepared-id", pin).strip() == "done"
        )
    else:
        plan(job, *claim)
        invoke(*CLI, "run", "--plan", str(job), *GUARD, expected=4)
    result = read(job / "report.json")["verification"]
    assert result["exit_code"] == 4
    assert "edges" in result["tests"]
    line = next(line for line in (job / "pr.md").read_text().splitlines() if line.startswith("**"))
    assert "Needs a decision" in line
    assert "speed claim not confirmed" in line
    assert "Complete" not in line


def test_mock_round_budget_and_hardware_refusal(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    invoke(
        sys.executable,
        "-c",
        "import fcntl,sys; fcntl.flock(open(sys.argv[1]), fcntl.LOCK_EX | fcntl.LOCK_NB)",
        str(job / ".lock"),
    )
    attempt = job / "block-1-attempt-1"
    during(piece(job, pin, "block:1"), attempt, "slow")
    times = [e["payload"]["seconds"] for e in events(attempt) if e["kind"] == "request" and e["scenario"] == "short"]
    assert 1.03 < times[1] / times[0] < 2
    invoke(*piece(job, pin, "edges"))
    check_round(job, attempt)
    second = job.with_name("priced")
    plan(second, "--history", str(job))
    budget = read(second / "offline.json")["budget"]
    assert budget["final"]["seconds"] > 0
    assert budget["blocks"][0]["seconds"] > 0
    capped = job.with_name("capped")
    cap = budget["final"]["cumulative"] + 1
    plan(capped, "--history", str(job), "--cap", str(cap))
    pin = prepare(capped)
    invoke(*piece(capped, pin, "gpu"), DELAY="3")
    invoke(*piece(capped, pin, "block:1"), expected=3)
    assert not list(capped.glob("block-*"))
    assert report(capped)["coverage"]["uncovered"]
    invoke(*piece(capped, pin, "block:1", "--cap", "180"))
    invoke(*piece(capped, pin, "edges"))
    check_round(capped, capped / "block-1-attempt-1")
    # Offline consumers cannot rely on the environment of the process that made the evidence.
    with pytest.raises(ValueError, match="mock"):
        verify_history.read(job)
    for field, marker in (("policy.json", "simulated"), ("offline.json", "mock_port")):
        for edit in (False, True):
            copy = job.with_name(f"altered-{marker}-{edit}")
            shutil.copytree(job, copy)
            path = copy / field
            data = read(path)
            record = data["inputs"] if field == "offline.json" else data
            if edit:
                record[marker] = False
            else:
                del record[marker]
            path.write_text(json.dumps(data))
            with pytest.raises(ValueError, match="changed"):
                verify_report.build(copy)
            with pytest.raises(ValueError, match="changed"):
                verify_history.read(copy)


@pytest.mark.parametrize("piece_name", ["gpu", "block:1"])
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_worker_pid_only(job: Path, piece_name: str, sig: signal.Signals):
    plan(job)
    pin = prepare(job)
    calls = job.parent / "calls"
    if piece_name != "gpu":
        invoke(*piece(job, pin, "gpu"))
    attempt = job / "block-1-attempt-1"
    command = piece(job, pin, piece_name)
    with subprocess.Popen(command, start_new_session=True, env=os.environ | {"DELAY": "30"}) as worker:
        children: list[int] = []
        try:
            deadline = time.monotonic() + 40
            while worker.poll() is None and time.monotonic() < deadline:
                if piece_name == "gpu":
                    if calls.exists() and "ze_smoke_test" in calls.read_text():
                        break
                elif (attempt / "events.jsonl").exists() and any(
                    e["leg"] == 2 and e["kind"] == "warm-up" for e in events(attempt)
                ):
                    break
                time.sleep(0.02)
            else:
                pytest.fail("worker did not reach requested interruption")
            children = check.descendants(worker.pid)
            assert len(children) >= 3
            worker.send_signal(sig)
            assert worker.wait(10) == -sig
            deadline = time.monotonic() + 8
            while any(map(check.alive, children)) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not [p for p in children if check.alive(p)]
        finally:
            if worker.poll() is None:
                worker.kill()
            for pid in children:
                if check.alive(pid):
                    os.kill(pid, signal.SIGKILL)
    invoke(*piece(job, pin, piece_name, "--reconcile", "confirmed worker exit"))
    if piece_name == "gpu":
        invoke(*piece(job, pin, "block:1"))
    invoke(*piece(job, pin, "edges"))
    assert calls.read_text().splitlines().count("ze_smoke_test") == (2 if piece_name == "gpu" else 1)
    assert not report(job)["coverage"]["uncovered"]


def test_foreign_port(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    port = os.environ["C0VEN_TEST_MOCK_PORT"]
    with socket.create_server(("127.0.0.1", int(port))) as foreign:
        result = subprocess.run(piece(job, pin, "block:1"), timeout=16, capture_output=True, text=True, check=False)
        assert result.returncode == 2
        assert f"port {port}" in result.stderr
        foreign.setblocking(False)
        with pytest.raises(BlockingIOError):
            foreign.accept()
    assert not list(job.glob("block-*"))
    invoke(*piece(job, pin, "block:1"))
    invoke(*piece(job, pin, "edges"))
    assert not report(job)["coverage"]["uncovered"]


@pytest.mark.parametrize("route", ["verify", "client"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_interrupt_streams(job: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, sig: signal.Signals):
    tree = tmp_path / "slow"
    checkout(tree, slow=True)
    monkeypatch.chdir(tree)
    job = tmp_path / job.name
    if route == "verify":
        plan(job)
        pin = prepare(job)
        invoke(*piece(job, pin, "gpu"))
        cmd = piece(job, pin, "block:1")
        log = job / "block-1-attempt-1/server-1-01-A-deployed.log"
        requests = 6  # warm-up, short, then four
    else:
        log = tmp_path / "server.log"
        requests = 4
        cmd = [
            sys.executable,
            "-c",
            """
import os, subprocess, sys, time
from pathlib import Path
from tools import check, check_child, verify_mock
port = int(os.environ["C0VEN_TEST_MOCK_PORT"])
client = check.Client(port, check.Run(1, "A", "deployed", ("mixed",)), lambda row: None)
cmd = verify_mock.command(Path.cwd(), Path("model.json"), port)
with open(sys.argv[1], "wb") as log:
    proc = check_child.launch(cmd, cwd=Path.cwd(), env=dict(os.environ), stdout=log, stderr=subprocess.STDOUT)
    try:
        while check.client_ready(client, proc) is False:
            time.sleep(.05)
        requests = [(str(i), check.warmup_body() | {"max_tokens":32}) for i in range(4)]
        client.after_first("mixed", "writers then one", requests[:3], requests[3])
    finally:
        check.stop_tree(proc)
""",
            str(log),
        ]
    with subprocess.Popen(cmd, start_new_session=True) as worker:
        try:
            deadline = time.monotonic() + 30
            while worker.poll() is None and time.monotonic() < deadline:
                if log.exists() and log.read_bytes().count(b"POST /v1/chat/completions") >= requests:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("four streams did not start")
            children = check.descendants(worker.pid)
            assert len(children) >= 3
            start = time.monotonic()
            worker.send_signal(sig)
            assert worker.wait(20) in (-sig, 128 + sig)
            while any(map(check.alive, children)) and time.monotonic() - start < 15:
                time.sleep(0.02)
            elapsed = time.monotonic() - start
            print(route, sig.name, elapsed)
            assert not any(map(check.alive, children))
            assert elapsed < 5  # one second to drain, plus engine and interpreter teardown
        finally:
            if worker.poll() is None:
                worker.kill()


def test_foreign_listener_after_preflight():
    with socket.create_server(("127.0.0.1", 0)) as foreign:
        port = foreign.getsockname()[1]
        client = check.Client(port, check.Run(1, "A", "deployed", ("short",)), lambda _: None)
        client.supervisor = os.getpid()
        with pytest.raises(check.PortBusy, match=f"port {port}"):
            client.get("/health", 0.2)


def test_double_interrupt_while_loading(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    cmd = piece(job, pin, "block:1")
    # Interrupt at the two boundaries rather than trying to hit a short scan by timing.
    invoke(
        sys.executable,
        "-c",
        """
import signal, sys, time
from tools import check, verify
def loading(client, proc):
    global server
    server = proc
    while not check.descendants(proc.pid):
        time.sleep(.01)
    def interrupted(pid):
        signal.raise_signal(signal.SIGINT)
    check.descendants = interrupted
    signal.raise_signal(signal.SIGINT)
check.client_ready = loading
try:
    verify.main(sys.argv[1:])
except KeyboardInterrupt:
    server.wait(5)
    raise
""",
        *cmd[2:],
        expected=-signal.SIGINT,
    )
    isolated = job.parent / "isolated"
    isolated.mkdir()
    shutil.copyfile(job / "block-1-attempt-1/host-01.json", isolated / "host-01.json")
    assert read(isolated / "host-01.json")["before"] == {}
    out = job.parent / "report"
    invoke(sys.executable, "-m", "tools.check_report", str(isolated), "--out", str(out))
    assert read(out / "report.json")["simulated"]


def test_mock_check_reports(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    invoke(*piece(job, pin, "block:1"))
    suite = job / "reservation-1/suite"
    block = job / "block-1-attempt-1"
    for original in (
        suite,
        block,
        suite / "ctest-gpu.log",
        suite / "ctest-gpu.xml",
        block / "metrics-01-four.json",
        block / "host-01.json",
        block / "server-1-01-A-deployed.log",
    ):
        path = job.parent / original.name
        if original.is_file():
            path.mkdir()
            shutil.copyfile(original, path / original.name)
        else:
            shutil.copytree(original, path)
            rows = (path / "results.jsonl").read_text().splitlines()
            assert rows
            assert all(json.loads(row)["simulated"] is True for row in rows)
            if (path / "summary.md").exists():
                assert "Mock run" in (path / "summary.md").read_text()
        cmd = [sys.executable, "-m", "tools.check_report", str(path)]
        result = subprocess.run([*cmd, "--format", "pr"], capture_output=True, text=True, check=False)
        assert result.returncode == 2
        assert "mock" in result.stderr.lower()
        out = job.parent / f"report-{path.name}"
        invoke(*cmd, "--out", str(out))
        assert read(out / "report.json")["simulated"]
        for name in ("summary.md", "pr.md"):
            assert "Mock run" in (out / name).read_text()


def test_unsealed_result(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    # Snapshot the publication boundary after end.json but before the last atomic link.
    partial = job.with_name("partial")
    shutil.copytree(job, partial, ignore=shutil.ignore_patterns("piece.seal"))
    old = partial / "reservation-1"
    saved = (old / "piece.json").read_bytes()
    assert report(partial)["coverage"]["gpu_tests"]["status"] == "not run"
    invoke(*piece(partial, pin, "gpu", "--reconcile", "worker lost before seal"))
    assert (old / "piece.json").read_bytes() == saved
    assert read(old / "piece.seal")["interruption"] == "worker lost before seal"
    assert read(partial / "reservation-2/start.json")["boundary"] == read(old / "end.json")
    assert report(partial)["coverage"]["gpu_tests"]["status"] == "passed"


def test_check_workers(job: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    host = tmp_path / "host"
    host.write_text("10 256")
    monkeypatch.setenv("C0VEN_TEST_MOCK_HOST", str(host))
    # A real timing verdict on identical mock delays can stop before the edges because of scheduling noise.
    baseline = tmp_path / "baseline"
    checkout(baseline, baseline_delay=True)
    skips = ["--skip", "long=large", "--skip", "long-two=large", "--skip", "one-card=capacity"]
    plan(job, "--a", str(baseline), "--runner", ".", "--check", *skips)
    pin = check.sha256(job / "prepared")
    args = ["--prepared", str(job / "prepared"), "--prepared-id", pin]

    def upcoming():
        return invoke(*CLI, "next", str(job), *args).strip()

    assert upcoming() == "gpu"
    invoke(*piece(job, pin, "gpu"), AFTER_SMOKE="21 256")
    gpu = job / "reservation-1"
    assert read(gpu / "end.json")["pages"] == 11
    host.write_text("999 256")  # unrelated work outside the reservation
    assert upcoming() == "quick"
    during(piece(job, pin, "quick"), job / "reservation-2/suite", "interrupt")
    assert upcoming() == "quick"
    assert read(job / "reservation-2/end.json")["pages"] == 11
    during(piece(job, pin, "quick"), job / "reservation-3/suite", "guard", pressure="999 0")
    host.write_text("999 256")
    assert upcoming() == "quick"
    invoke(*piece(job, pin, "quick"))
    assert upcoming() == "quick-fixed"
    invoke(*piece(job, pin, "quick-fixed"))
    assert upcoming() == "edges"
    invoke(*piece(job, pin, "edges"))
    assert upcoming() == "same-tokens"
    invoke(*piece(job, pin, "same-tokens"))
    assert upcoming() == "done"
    assert (tmp_path / "calls").read_text().splitlines().count("ze_smoke_test") == 1
    rows = [e for e in events(job) if e["kind"] == "end"]
    assert "".join(e["arm"] for e in rows) == "ABBAABBAB"
    fixed = [e["payload"]["work"] for e in events(job) if e["kind"] == "scenario_counters" and e["scenario"] == "fixed"]
    assert len(fixed) == 4
    assert len({w["plan_hash"] for w in fixed}) == 1
    assert fixed[0]["plan_hash"]
    decision = read(job / "report.json")["verification"]["decisions"][1]
    assert decision["cases"] == ["fixed"]
    assert decision["overall"]["seconds"][0] < 0
    assert [e["payload"]["run"] for e in rows] == list(range(1, len(rows) + 1))
    summary = (job / "summary.md").read_text()
    assert "Mock run" in summary
    assert "pass, with edges not run" in summary
    assert "long (large)" in summary
    assert "same-tokens pass" in summary
    excerpt = (job / "pr.md").read_text()
    assert "Partial" in excerpt
    assert "long-two" in excerpt
    assert "Mock run" in excerpt
    assert str(tmp_path) not in excerpt
    assert invoke(*CLI, "report", str(job), "--format", "pr") == excerpt


def test_failed_check_stops(job: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    host = tmp_path / "host"
    host.write_text("10 0")
    monkeypatch.setenv("C0VEN_TEST_MOCK_HOST", str(host))
    plan(job, "--check")
    pin = check.sha256(job / "prepared")
    invoke(*piece(job, pin, "gpu"), expected=2)
    host.write_text("10 256")
    args = [*CLI, "next", str(job), "--prepared", str(job / "prepared"), "--prepared-id", pin]
    assert invoke(*args).strip() == "gpu"
    invoke(*piece(job, pin, "gpu"), expected=2, FAIL_GPU="yes")
    invoke(*args, expected=2)
    assert "ze_smoke_test" in (job / "summary.md").read_text()
    assert "ze_smoke_test (failed)" in (job / "pr.md").read_text()
    assert not (job / "reservation-3").exists()


@pytest.mark.parametrize("available", [1, 64 << 20])
def test_busy_host(job: Path, available: int):
    plan(job)
    # Supply a noisy /proc to the worker, including its watchdog thread.
    invoke(
        sys.executable,
        "-c",
        """
from pathlib import Path
from unittest.mock import patch
from tools import verify
import itertools, sys
pages = itertools.count(0, 1 << 20)
original = Path.read_text
def busy(path, *args, **kwargs):
    if str(path) == "/proc/vmstat":
        return f"pswpout {next(pages)}\\n"
    if str(path) == "/proc/meminfo":
        return f"MemAvailable: {sys.argv[-1]} kB\\nSwapTotal: 0 kB\\nSwapFree: 0 kB\\n"
    return original(path, *args, **kwargs)
with patch.object(Path, "read_text", busy):
    verify.main(sys.argv[1:-1])
""",
        "run",
        "--plan",
        str(job),
        *GUARD,
        str(available),
    )
    check_round(job, job / "block-1-attempt-1")
    assert read(job / "reservation-1/end.json")["pages"] == 0
    ends = [r["payload"] for r in events(job / "block-1-attempt-1") if r["kind"] == "end"]
    assert all(r["mem_low_gib"] == 256 and r["swapped_pages"] == 0 for r in ends)


@pytest.mark.parametrize("level", ["reservation", "leg", "differential", "recovery"])
def test_mock_swap_stop(job: Path, monkeypatch: pytest.MonkeyPatch, level: str):
    host = job.parent / "host"
    host.write_text("100 256")
    monkeypatch.setenv("C0VEN_TEST_MOCK_HOST", str(host.absolute()))
    plan(job)
    pin = prepare(job)
    pressure = "262245 256"
    # Leave spare cumulative budget to test the independent B-versus-A stop.
    limits = ["--swap-limit", "524288"] if level == "differential" else []
    gpu = piece(job, pin, "gpu", *limits)
    if level == "reservation":
        invoke(*gpu, expected=2, AFTER_SMOKE=pressure)
        assert read(job / "reservation-1/end.json")["pages"] == 262145
        return
    invoke(*gpu)
    attempt = job / "block-1-attempt-1"
    during(piece(job, pin, "block:1", *limits), attempt, "kill" if level == "recovery" else "guard", pressure=pressure)
    if level == "recovery":
        invoke(*piece(job, pin, "block:1", "--reconcile", "confirmed kill"), expected=2)
        assert read(job / "reservation-2/detected.json")["pswpout"] == 262245
        assert not (job / "reservation-3").exists()
    else:
        outcome = read(attempt / "outcome.json")
        assert outcome["kind"] == ("candidate" if level == "differential" else "guard")
        if level == "differential":
            assert "swapped out 262145 pages against A's 0" in outcome["reason"]
        assert [r["payload"]["swapped_pages"] for r in events(attempt) if r["kind"] == "end"] == [0, 262145]
    assert read(job / "reservation-2/end.json")["pages"] == 262145
    assert not (attempt / "receipt.json").exists()


def test_mock_floor_stop(job: Path, monkeypatch: pytest.MonkeyPatch):
    host = job.parent / "host"
    host.write_text("0 0")
    monkeypatch.setenv("C0VEN_TEST_MOCK_HOST", str(host.absolute()))
    plan(job)
    invoke(*piece(job, prepare(job), "gpu"), expected=2)
    assert "host memory floor" in read(job / "reservation-1/piece.json")["reason"]


def test_recovery(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"))
    junit = job / "reservation-1/suite/ctest-gpu.xml"
    original = junit.read_bytes()
    for n, action in enumerate(("interrupt", "kill"), 1):
        during(piece(job, pin, "block:1"), job / f"block-1-attempt-{n}", action)
    invoke(*piece(job, pin, "block:1", "--reconcile", "confirmed kill"))
    invoke(*piece(job, pin, "edges"))
    assert junit.read_bytes() == original
    assert (job.parent / "calls").read_text().splitlines().count("ze_smoke_test") == 1
    for n in (1, 2):
        assert read(job / f"block-1-attempt-{n}/outcome.json")["kind"] == "interrupted"
    check_round(job, job / "block-1-attempt-3")


def test_standalone_resume(job: Path):
    seed = job.parent / "seed"
    seed.mkdir()
    (seed / "cost.json").write_text('{"row_ms":1,"chunk_ms":2}')
    plan(job, "--seed", str(seed))
    during([*CLI, "run", "--plan", str(job), *GUARD], job / "block-1-attempt-1", "interrupt")
    invoke(*CLI, "resume", str(job), *GUARD)
    for n in (1, 2):
        assert (job / f"reservation-{n}/ctest-gpu.xml").is_file()
    check_round(job, job / "block-1-attempt-2")


def test_failures(job: Path):
    plan(job)
    pin = prepare(job)
    invoke(*piece(job, pin, "gpu"), expected=2, FAIL_GPU="1")
    assert report(job)["coverage"]["gpu_tests"]["status"] == "failed"
    other = job.with_name("candidate")
    plan(other)
    pin = prepare(other)
    invoke(*piece(other, pin, "gpu"))
    attempt = other / "block-1-attempt-1"
    during(piece(other, pin, "block:1"), attempt, "fail")
    assert read(attempt / "outcome.json")["kind"] == "candidate"
    assert any(e["kind"] == "request" and e["arm"] == "B" and e["payload"]["bad"] for e in events(attempt))

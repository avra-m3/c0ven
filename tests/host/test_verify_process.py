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

from tools import check_ctest, verify_history, verify_report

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


def checkout(tree: Path) -> None:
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
if [ "{name}" = ze_smoke_test ]; then
    sleep "${{DELAY:-0}}"
    [ -z "$FAIL_GPU" ] || exit 1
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


def during(command: list[str], attempt: Path, action: str) -> None:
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
            children = Path(f"/proc/{worker.pid}/task/{worker.pid}/children").read_text().split()
            server = next(int(pid) for pid in children if b"\0frontend\0" in Path(f"/proc/{pid}/cmdline").read_bytes())
            if "run" in command:
                environment = Path(f"/proc/{server}/environ").read_bytes().split(b"\0")
                cache = Path(
                    next(os.fsdecode(v.split(b"=", 1)[1]) for v in environment if v.startswith(b"ENGINE_CACHE_DIR="))
                )
                assert cache.is_absolute()
                assert (cache / "cost.json").is_file()
            if action == "kill":
                os.killpg(worker.pid, signal.SIGKILL)
                assert worker.wait(10) == -signal.SIGKILL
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

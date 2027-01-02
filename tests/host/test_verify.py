"""Offline planning uses the checked-in quick prompts and synthetic device descriptions."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from tools import check, verify
from tools.verify_files import digest, encode, write_report
from tools.verify_metrics import Snapshot


def test_verification_inventory_covers_the_comparison_tools():
    roles: dict[str, str] = json.loads(Path("tools/verify_inputs.json").read_bytes())
    assert set(roles.values()) == {"import", "shared", "worker", "offline"}
    assert all(name.isidentifier() and Path(f"tools/{name}.py").is_file() for name in roles)
    for pattern in ("check*.py", "verify*.py"):
        assert {p.stem for p in Path("tools").glob(pattern)} <= roles.keys()
    # Import in isolation: test collection itself has already loaded unrelated tools.
    imports = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, '.'); import tools.verify; "
            "print(*(m[6:] for m in sys.modules if m.startswith('tools.')))",
        ],
        text=True,
    )
    assert set(imports.split()) == {name for name, role in roles.items() if role in {"import", "shared"}}


def test_memory_guards(monkeypatch: pytest.MonkeyPatch):
    samples = {"/proc/meminfo": "MemAvailable:   2621440 kB\nHugePages_Free: 3\n", "/proc/vmstat": "pswpout 7\n"}

    def read(path: Path):
        return samples[str(path)]

    monkeypatch.setattr(Path, "read_text", read)
    guard = verify.HostGuard.start(2.5, 0)
    assert check.meminfo_gib() == 2.5
    assert guard.guard() == 5 << 29
    assert check.swapped_out() == guard.started_pages == 7
    samples["/proc/meminfo"] = "MemTotal: 123 kB\n"
    with pytest.raises(ValueError, match="missing MemAvailable"):
        guard.guard()
    samples["/proc/vmstat"] = "pswpin 8\n"
    assert check.meminfo_gib() == check.swapped_out() == 0
    with pytest.raises(ValueError, match="missing pswpout"):
        guard.guard()


def test_report_replaces_link_not_evidence(tmp_path: Path):
    source, path = tmp_path / "source", tmp_path / "report"
    source.write_bytes(b"evidence")
    path.symlink_to(source)
    write_report(path, b"report")
    assert path.read_bytes() == b"report"
    assert path.stat().st_mode & 0o777 == 0o600
    assert source.read_bytes() == b"evidence"
    target = tmp_path / "dir"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        write_report(target, b"not a file")
    assert set(tmp_path.iterdir()) == {source, path, target}


def test_visible_order_and_mask(monkeypatch: pytest.MonkeyPatch):
    mask = "2,7,9"
    monkeypatch.setenv("ZE_AFFINITY_MASK", mask)
    rows = [{"ordinal": 0, "free_gib": 0}, {"ordinal": 1}, {"ordinal": 2, "capacity_gib": 16}]
    saved = {"devices": rows, "affinity_mask": mask}
    with pytest.raises(ValueError, match="explicit subset"):
        verify.select("auto", mask, saved)
    result = verify.select("2,0", mask, saved)
    assert result.ordinals == (2, 0)
    assert result.devices
    assert result.devices[0].capacity_gib == 16
    assert [device.free_gib for device in result.devices] == [None, 0]
    assert result.mask == os.environ["ZE_AFFINITY_MASK"] == mask
    assert verify.select("1", None, saved).mask == mask
    with pytest.raises(ValueError, match="mask differs"):
        verify.select("1", "0,1,2", saved)


@pytest.mark.parametrize(
    ("request_text", "mask", "description"),
    [
        ("0,1", None, {"devices": [{"ordinal": 0}]}),
        ("auto", None, {"devices": []}),
        ("auto", None, {"devices": [{"ordinal": 0}, {"ordinal": 0}]}),
        ("auto", None, {"devices": [{"ordinal": 0, "family": "Xe2"}, {"ordinal": 1, "family": "Xe-HPG"}]}),
        ("0,1", "7", None),
        ("0,0", None, None),
        ("0,1,2", None, None),
        ("-1", None, None),
        ("auto", "", None),
    ],
)
def test_no_fallback(request_text: str, mask: str | None, description: check.Rec | None):
    with pytest.raises(ValueError, match=r"device|ordinal|mask|MASK|inventory"):
        verify.select(request_text, mask, description)


def test_unknown_inventory():
    assert verify.select("auto", "7,8", None).ordinals is None
    assert verify.select("1", "7,8", None).ordinals == (1,)
    assert verify.select("auto", None, {"devices": [{"ordinal": 0}]}).ordinals == (0,)


def test_offline_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,4")
    model = tmp_path / "m-00001-of-00002.gguf"
    model.write_bytes(b"first")
    (tmp_path / "m-00002-of-00002.gguf").write_bytes(b"second")
    saved = tmp_path / "devices.json"
    saved.write_text('{"affinity_mask":"2,4","devices":[{"ordinal":0},{"ordinal":1}]}')
    out = tmp_path / "run"
    args = ["plan", "--a", str(tmp_path), "--model", str(model), "--out", str(out)]
    args += ["--runner", ".", "--devices", "1,0", "--description", str(saved)]
    commits = ["b" * 40, "a" * 40, "b" * 40, "b" * 40]
    with patch("tools.verify._commit", side_effect=commits), patch("subprocess.Popen") as launch:
        verify.main(args)
        launch.assert_not_called()
    path = out / "offline.json"
    data = path.read_bytes()
    output = capsys.readouterr().out
    assert f"{path} SHA-256 {digest(data)}" in output
    assert not (out / "plan.json").exists()
    assert "estimate unknown" in output
    assert path.stat().st_mode & 0o077 == out.stat().st_mode & 0o077 == 0
    saved.write_text("{}")
    with patch("tools.verify._commit", return_value="b" * 40), patch("subprocess.Popen") as launch:
        plan = verify.load(path, digest(data))
        launch.assert_not_called()
    assert plan.plan_id == digest(data)
    assert plan.selection.ordinals == (1, 0)
    assert plan.inputs["shards"] == [digest(b"first"), digest(b"second")]
    assert plan.inputs["argv"] == args
    assert plan.budget.blocks[0].seconds is None
    assert not plan.budget.uncovered
    assert [len(group) for group in plan.served.requests] == [1, 4, 4]
    messages = {row["id"]: row for row in map(json.loads, Path("reference/messages.jsonl").read_text().splitlines())}
    first = check.reference_body(messages, "gpqa-1", "short", check.SHORT_TOKENS)
    wire = json.dumps(first | {"temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
    assert plan.served.requests[0][0].input_sha256 == hashlib.sha256(wire.encode()).hexdigest()
    changed = json.loads(data)
    assert changed["eligibility"] == "pending"
    changed["eligibility"] = "eligible"
    path.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="changed"):
        verify.load(path, plan.plan_id)
    with patch("tools.verify._commit", return_value="b" * 40), pytest.raises(ValueError, match="does not match"):
        verify.load(path, digest(path.read_bytes()))


def test_deeply_nested_plan(tmp_path: Path):
    data = b'{"inputs":' + b"[" * 5000 + b"]" * 5000 + b"}"
    path = tmp_path / "plan.json"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="invalid offline plan"):
        verify.load(path, digest(data))


def _checkout(tree: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tree, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", tree.name)
    return git("rev-parse", "HEAD")


def _runner_files(runner: Path, links: dict[Path, Path]) -> None:
    for pattern in (
        "tools/*.py",
        "tools/verify_inputs.json",
        "engine/__init__.py",
        "engine/gguf_files.py",
        "engine/host.py",
        "engine/memory_plan.py",
        "engine/models/__init__.py",
        "engine/models/shared/__init__.py",
        "engine/models/shared/banks.py",
        "engine/safetensors.py",
        "engine/api/__init__.py",
        "engine/api/abi.py",
        "engine/api/interface.py",
        "protocol.py",
        "reference/messages.jsonl",
        "reference/manifest.json",
        "reference/check/*.json",
        "uv.lock",
        ".gitignore",
    ):
        for source in Path().glob(pattern):
            dest = runner / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source in links:
                dest.symlink_to(links[source])
            else:
                dest.write_bytes(source.read_bytes())


@pytest.mark.parametrize(
    "name",
    [
        "tools/__init__.py",
        "engine/__init__.py",
        "tools/check.py",
        "engine/gguf_files.py",
        "engine/api/__init__.py",
        "engine/api/abi.py",
        "engine/api/interface.py",
        "protocol.py",
        "engine/memory_plan.py",
        "engine/models/__init__.py",
        "engine/models/shared/__init__.py",
        "engine/models/shared/banks.py",
        "engine/safetensors.py",
        "tools/verify_hardware.py",
        "tools/verify_worker.py",
        "tools/verify_inputs.json",
        "tools/verify_probe.py",
    ],
)
def test_linked_runner_input(tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    clean, linked = tmp_path / "clean", tmp_path / "linked"
    marker = tmp_path / "marker"
    external = tmp_path / "external.py"
    external.write_text(Path(name).read_text() + f"\nimport pathlib\npathlib.Path({str(marker)!r}).touch()\n")
    _runner_files(linked, {Path(name): external})
    revision = _checkout(linked)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"synthetic")
    args = ["plan", "--a", ".", "--runner", ".", "--model", str(model), "--out", "out"]
    command = [sys.executable, "-I", "tools/verify.py", *args]
    result = subprocess.run(command, cwd=linked, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert result.stderr.startswith("invalid runner:")
    assert f"linked or missing runner input: {name}" in result.stderr
    assert not marker.exists()
    assert not (linked / "out").exists()

    # Give the loader an otherwise matching plan, even down to the linked checkout's own commit.
    _runner_files(clean, {})
    original = _checkout(clean)
    package = [sys.executable, "-m", "tools.verify", *args]
    subprocess.run(package, cwd=clean, check=True)
    data = (clean / "out/offline.json").read_text().replace(str(clean), str(linked)).replace(original, revision)
    plan = tmp_path / "plan.json"
    plan.write_text(data)
    loader = [
        sys.executable,
        "-c",
        "import sys,pathlib; from tools.verify import load; load(pathlib.Path(sys.argv[1]),sys.argv[2])",
        str(plan),
        digest(plan.read_bytes()),
    ]
    for invocation in (package, loader):
        result = subprocess.run(invocation, cwd=linked, capture_output=True, text=True, check=False)
        assert result.returncode != 0
        assert f"linked or missing runner input: {name}" in result.stderr
    assert not (linked / "out").exists()


def test_independent_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    a, b, runner = (tmp_path / name for name in ("baseline", "candidate", "runner"))
    a.mkdir()
    (a / "baseline").write_text("A")
    (b / "tools").mkdir(parents=True)
    (b / "tools/__init__.py").write_text("raise RuntimeError('candidate judge')")
    (b / "reference").mkdir()
    (b / "reference/messages.jsonl").write_text("candidate prompts")
    (b / "uv.lock").write_text("candidate dependencies")
    _runner_files(runner, {})
    base, head, revision = map(_checkout, (a, b, runner))
    monkeypatch.setenv("PYTHONPATH", str(b))
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"synthetic")
    out = tmp_path / "out"
    command = [sys.executable, "-I", str(runner / "tools/verify.py"), "plan"]
    command += ["--a", str(a), "--model", str(model), "--out", str(out)]
    wrong = subprocess.run(command, cwd=b, capture_output=True, text=True, check=False)
    assert wrong.returncode == 2
    assert "selected runner checkout" in wrong.stderr
    command += ["--runner", str(runner)]
    subprocess.run(command, cwd=b, check=True)
    data = (out / "offline.json").read_bytes()
    saved = json.loads(data)
    inputs = saved["inputs"]
    assert (inputs["base"], inputs["head"], inputs["runner"]) == (base, head, revision)
    assert len({base, head, revision}) == 3
    assert inputs["messages"] == check.sha256(runner / "reference/messages.jsonl")
    assert inputs["dependencies"] == check.sha256(runner / "uv.lock")
    assert saved["served"]["command_b"][0] == str(b / ".venv/bin/python")
    with pytest.raises(ValueError, match="selected runner checkout"):
        verify.load(out / "offline.json", digest(data))
    loader = [
        sys.executable,
        "-I",
        "-c",
        "import sys,pathlib; sys.path.insert(0,sys.argv[1]); from tools.verify import load; "
        "load(pathlib.Path(sys.argv[2]),sys.argv[3])",
        str(runner),
        str(out / "offline.json"),
        digest(data),
    ]
    subprocess.run(loader, cwd=b, check=True)
    (runner / "unreviewed").write_text("dirty")
    for invocation in (loader, command):
        result = subprocess.run(invocation, cwd=b, capture_output=True, text=True, check=False)
        assert result.returncode != 0
        assert "dirty checkout" in result.stderr
    _checkout(runner)
    drift = subprocess.run(loader, cwd=b, capture_output=True, text=True, check=False)
    assert drift.returncode != 0
    assert "runner commit changed" in drift.stderr


def _plan_args(tmp_path: Path, *extra: str) -> tuple[Path, Path, list[str]]:
    model = tmp_path / "m-00001-of-00001.gguf"
    model.write_bytes(b"model")
    out = tmp_path / "run"
    args = ["plan", "--a", str(tmp_path), "--runner", ".", "--model", str(model), "--out", str(out)]
    args.extend(extra)
    return model, out, args


def test_suite_selection_cases_and_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    _, out, args = _plan_args(tmp_path, "--suite", "extended")
    with patch("tools.verify._commit", return_value="b" * 40), patch("subprocess.Popen") as launch:
        verify.main(args)
        launch.assert_not_called()
    data = (out / "offline.json").read_bytes()
    with patch("tools.verify._commit", return_value="b" * 40):
        plan = verify.load(out / "offline.json", digest(data))
    output = capsys.readouterr().out
    assert plan.inputs["suite"] == "extended"
    assert plan.inputs["cases"] == ["short", "four", "mixed", "fixed", "same-tokens", "long", "long-two", "one-card"]
    assert plan.inputs["mandatory"] == plan.inputs["cases"]
    assert plan.inputs["target"] == 1800.0
    assert "ABBA block 1 (deployed)" in output
    assert "one-card: mandatory" in output
    assert "Mandatory overrun" in output
    configs = [block.cases[0].setup.config for block in plan.budget.blocks]
    assert configs == ["deployed", "fixed", "same-tokens", "one-slot", "deployed", "one-card"]
    assert [case.workload for case in plan.budget.blocks[0].cases] == ["short", "four", "mixed"]
    assert [len(contract.requests) for contract in plan.all_served] == [3, 1, 1, 1, 1, 1]
    assert plan.all_served[1].requests == plan.all_served[0].requests[:1]
    assert "--engine-arg=--fixed-work" in plan.all_served[1].command_b
    assert [tuple(len(requests) for requests in contract.requests) for contract in plan.all_served] == [
        (1, 4, 4),
        (1,),
        (6,),
        (1,),
        (2,),
        (3,),
    ]
    assert len({contract.warmup for contract in plan.all_served}) == 1
    # One-card uses the one-slot flags and resolves the mask at execution, never a literal zero in the plan.
    assert plan.all_served[-1].command_a[9:] == check.CONFIGS["one-card"][0]


@pytest.mark.parametrize(
    ("extra", "cases", "mandatory", "target"),
    [
        (["--suite", "screen"], ["short"], ["short"], 240.0),
        (["--suite", "standard"], ["short", "four", "mixed", "fixed"], list(check.STANDARD), 900.0),
        (
            ["--suite", "standard", "--claim", "prompt"],
            [*check.STANDARD, "long"],
            [*check.STANDARD, "long"],
            900.0,
        ),
        (
            ["--suite", "standard", "--claim", "near-full"],
            [*check.STANDARD, "long-two"],
            [*check.STANDARD, "long-two"],
            900.0,
        ),
        (["--suite", "standard", "--claim", "decode"], list(check.STANDARD), list(check.STANDARD), 900.0),
        (
            ["--suite", "investigation", "--cases", "one-card,long", "--target", "300"],
            ["long", "one-card"],
            ["long", "one-card"],
            300.0,
        ),
    ],
)
def test_plan_suites(  # noqa: PLR0917
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    cases: list[str],
    mandatory: list[str],
    target: float,
):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    _, out, args = _plan_args(tmp_path, *extra)
    with patch("tools.verify._commit", return_value="b" * 40):
        verify.main(args)
    with patch("tools.verify._commit", return_value="b" * 40):
        plan = verify.load(out / "offline.json", digest((out / "offline.json").read_bytes()))
    assert plan.inputs["cases"] == cases
    assert plan.inputs["mandatory"] == mandatory
    assert plan.inputs["target"] == target
    expected = {"screen": "developer screen: feedback only"}.get(extra[1] if extra[0] == "--suite" else "", "")
    if expected:
        assert plan.inputs["objective"] == expected
    if "--claim" in extra:
        assert plan.inputs["objective"] == f"claim {extra[extra.index('--claim') + 1]}"


def test_investigation_needs_cases_and_target_and_skip_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    _, _, args = _plan_args(tmp_path, "--suite", "investigation", "--cases", "long")
    with patch("tools.verify._commit", return_value="b" * 40), pytest.raises(SystemExit):
        verify.main(args)
    assert "investigation needs --target" in capsys.readouterr().err
    _, _, args = _plan_args(tmp_path, "--suite", "investigation", "--target", "100")
    with patch("tools.verify._commit", return_value="b" * 40), pytest.raises(SystemExit):
        verify.main(args)
    _, out, args = _plan_args(tmp_path, "--skip", "mixed=not affected")
    with patch("tools.verify._commit", return_value="b" * 40):
        verify.main(args)
    with patch("tools.verify._commit", return_value="b" * 40):
        plan = verify.load(out / "offline.json", digest((out / "offline.json").read_bytes()))
    assert plan.inputs["cases"] == ["short", "four", "fixed"]
    assert plan.inputs["skips"] == {"mixed": "not affected"}
    assert [case.workload for block in plan.budget.blocks for case in block.cases] == ["short", "four", "fixed"]
    (tmp_path / "bad").mkdir()
    _, _, bad = _plan_args(
        tmp_path / "bad", "--claim", "decode", "--suite", "investigation", "--cases", "long", "--target", "60"
    )
    with patch("tools.verify._commit", return_value="b" * 40), pytest.raises(SystemExit):
        verify.main(bad)
    assert "claim decode" in capsys.readouterr().err


def test_seed_manifest_is_frozen_and_rechecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    seed = tmp_path / "seed"
    (seed / "nested").mkdir(parents=True)
    (seed / "cost.json").write_text("{}\n")
    (seed / "nested" / "other.json").write_text('{"a":1}\n')
    _, out, args = _plan_args(tmp_path, "--seed", str(seed))
    with patch("tools.verify._commit", return_value="b" * 40):
        verify.main(args)
    data = (out / "offline.json").read_bytes()
    with patch("tools.verify._commit", return_value="b" * 40):
        plan = verify.load(out / "offline.json", digest(data))
    assert plan.inputs["seed"] == str(seed.resolve())
    assert plan.inputs["seed_files"] == {
        "cost.json": digest(b"{}\n"),
        "nested/other.json": digest(b'{"a":1}\n'),
    }
    (seed / "cost.json").write_text('{"changed":true}\n')
    with patch("tools.verify._commit", return_value="b" * 40), pytest.raises(ValueError, match="seed changed"):
        verify.load(out / "offline.json", digest(data))


def test_scenario_requests_match_checked_runner(tmp_path: Path):
    messages = {row["id"]: row for row in map(json.loads, Path("reference/messages.jsonl").read_text().splitlines())}
    ref_dir = Path("reference")

    class FakeClient:
        save_metrics = None
        emit = None

        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str, bytes]] = []
            self.run = SimpleNamespace(n=1, arm="A", config="deployed", work={})

        def snapshot(self) -> tuple[check.Rec, Snapshot]:
            return {}, Snapshot("", {})

        def send(self, scenario: str, mode: str, pid: str, body: check.Body, first: Any = None) -> check.Rec:
            self.calls.append((scenario, mode, pid, check.request_bytes(body)))
            return {"id": pid, "mode": mode, "sha": "x"}

        def together(self, scenario: str, mode: str, requests: list[tuple[str, check.Body]]) -> list[check.Rec]:
            for pid, body in requests:
                self.calls.append((scenario, mode, pid, check.request_bytes(body)))
            return [{"id": pid, "mode": mode, "sha": "x"} for pid, _ in requests]

        def after_first(
            self,
            scenario: str,
            mode: str,
            writers: list[tuple[str, check.Body]],
            late: tuple[str, check.Body],
        ) -> list[check.Rec]:
            return self.together(scenario, mode, [*writers, late])

        def flush(self, recent: Sequence[check.Rec] = ()) -> Any:
            return SimpleNamespace(makespan_ns=0, tokens_per_s=0)

        def write(self, row: check.Rec) -> None:
            pass

    for name in (*check.STANDARD, "same-tokens", "long", "long-two", "one-card"):
        client = FakeClient()
        with patch("tools.check.say"):
            check.run_scenario(name, cast(check.Client, client), messages, ref_dir)
        actual = Counter((mode, pid, hashlib.sha256(body).hexdigest()) for _, mode, pid, body in client.calls)
        expected = Counter(
            (mode, pid, hashlib.sha256(check.request_bytes(body)).hexdigest())
            for mode, pid, body in check.scenario_requests(name, messages, ref_dir)
        )
        assert actual == expected, name

"""Offline planning uses the checked-in quick prompts and synthetic device descriptions."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check, verify
from tools.verify_files import digest, encode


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
    args += ["--runner", ".", "--devices", "1,0", "--description", str(saved), "--cap", "60"]
    commits = ["b" * 40, "a" * 40, "b" * 40, "b" * 40]
    with patch("tools.verify._commit", side_effect=commits), patch("subprocess.Popen") as launch:
        verify.main(args)
        launch.assert_not_called()
    path = out / "offline.json"
    data = path.read_bytes()
    output = capsys.readouterr().out
    assert f"{path} SHA-256 {digest(data)}" in output
    assert not (out / "plan.json").exists()
    assert "unknown cost under hard cap" in output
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
    assert tuple(case.workload for case in plan.budget.uncovered) == check.QUICK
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
        "engine/__init__.py",
        "engine/gguf_files.py",
        "engine/host.py",
        "engine/memory_plan.py",
        "engine/api/__init__.py",
        "engine/api/interface.py",
        "reference/messages.jsonl",
        "reference/manifest.json",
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
        "engine/api/interface.py",
        "engine/memory_plan.py",
        "tools/verify_hardware.py",
        "tools/verify_worker.py",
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

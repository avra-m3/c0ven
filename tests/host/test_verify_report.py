"""The public command reads only the private comparison directory, including across repeats."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from tests.host import test_verify_resume as f
from tools import verify_resume as resume
from tools.verify_evidence import Measure, profile_key
from tools.verify_files import digest, encode
from tools.verify_judge import Calibration, Cost

_SECRET = "/secret/@person <!-- verification:end -->"


def _fixture(
    root: Path,
    *,
    control: bool = False,
    slow: bool = False,
    count: int = 3,
    maximum: int = 10,
    inventory: tuple[str, ...] = ("encoder_test",),
    ordinals: tuple[int, ...] = (0, 1),
    runtime: str = "1.2.3",
    model: str = "Qwen3.8-Flash-Next-Q4_K_M.gguf",
    shard: str = "/secret/renamed.gguf",
) -> dict[str, Any]:
    hardware = replace(f.PROFILE, runtime=runtime)
    profile = profile_key(hardware)
    cost = Cost("duration", 3, 0.01, calibration=Calibration(0.000001, 9, profile))
    measures = {
        key: asdict(Measure(name, "ttft_s", cost, stream))
        for key, name, stream in ((_SECRET, "short", f.ONE), ("two", "mixed", f.TWO), ("three", "mixed", f.THREE))
    }
    scope = dict(profile=profile, cases=[asdict(f.SHORT), asdict(f.MIXED)], measures=measures)
    history = encode(dict(scope=digest(encode(scope)), references=[_SECRET], seconds=40, validated=list(measures)))
    (root / f"history-{digest(history)}.json").write_bytes(history)
    policy = encode(
        dict(
            version=1,
            profile=profile,
            ordinals=ordinals,
            samples={"short": dict(measures=measures, source=digest(history))},
            m=6,
            claim=dict(primary=_SECRET, gain=0.02),
            gates=["numerical"],
            limits={"capacity": maximum},
            suites={"gpu": inventory},
            model=model,
            simulated=True,
        )
    )
    (root / "policy.json").write_bytes(policy)
    ids: list[str] = []
    receipts: list[str] = []
    pair = replace(f.PAIR, command_a=("a", "--model", shard), command_b=("b", "--model", shard))
    for index in range(1, count + 1):
        folder = root if index == 1 else root / f"repeat-{index}"
        folder.mkdir(exist_ok=True)
        optional = replace(f.LEFT, mandatory=False, setup=replace(f.SETUP, arms="B"))
        plan = replace(
            f.PLAN,
            run_id=str(index),
            profile=hardware,
            head=f.PLAN.base if control else f.PLAN.head,
            limits=digest(policy),
            objective=f"gain:{_SECRET}",
            cases=(optional, f.SHORT, f.MIXED),
            served=(None, pair),
            cap=140,
            swap_limit=20,
        )
        ids.append(plan.plan_id)
        resume.freeze(folder, plan)
        attempt = resume.begin(folder, plan, 2, f.ORIGIN, replace(f.COSTS, profile=hardware))
        path, rows = f.attempt_rows(folder, 1)
        for row in rows:
            row["plan_id"] = plan.plan_id
            payload = row["payload"]
            if row["kind"] == "start":
                payload["command"] = pair.command_a if row["arm"] == "A" else pair.command_b
            if row["kind"] == "request" and row["arm"] == "B":
                ns = (600 if slow else 400) * 10**6
                payload["arrivals_ns"] = [payload["send_ns"] + ns]
                payload["ttft"] = ns / 1e9
            if row["kind"] == "scenario_counters":
                pid = payload["process_before"].split(":")[0]
                payload["process_before"] = payload["process_after"] = f"{pid}:{index}"
        path.write_bytes(b"".join(map(encode, rows)))
        resume.finish(folder, plan, attempt, f.END, "complete")
        receipts.append(digest((attempt.directory / "receipt.json").read_bytes()))
    log = b"1/1 Test #1: encoder_test .... Passed 0.10 sec\n"
    (root / "ctest-gpu.log").write_bytes(log)
    devices = dict(
        physical=f.PROFILE.devices,
        requested_count=2,
        cards=2,
        devices=[
            dict(ordinal=i, physical=identity, family="Xe2", capacity_gib=16, kernel_path="aot", exchange="peer")
            for i, identity in zip(ordinals, hardware.devices, strict=True)
        ],
        driver_version=f.PROFILE.driver,
        runtime_version=hardware.runtime,
        affinity_mask=f.PROFILE.affinity,
    )
    return dict(
        plans=ids,
        receipts={"short": receipts},
        logs={"gpu": digest(log)},
        devices=devices,
        gates={"numerical": "pass"},
        limits={"capacity": 8},
        omitted=[],
        untraced=True,
    )


def _seal(root: Path, row: dict[str, Any]):
    (root / "final.json").write_bytes(encode(dict(row, sha256=digest(encode(row)))))


def _cli(root: Path, *args: str):
    process = subprocess.run(
        [sys.executable, "-m", "tools.verify", "report", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not process.stderr
    return process.stdout


def test_report_and_staleness(tmp_path: Path):
    root = tmp_path / "comparison"
    root.mkdir()
    final = _fixture(root)
    _seal(root, final)
    out = tmp_path / "reports"
    markdown = _cli(root, "--format", "pr", "--out", str(out))
    assert markdown == _cli(root) == (out / "pr.md").read_text()
    assert "**simulated, passed**" in markdown
    assert "None detected in the tested scope." in markdown
    assert "| Short #1 | TTFT (s) (primary), lower is better | 0.500 | 0.400 | \N{MINUS SIGN}20.00% |" in markdown
    assert "Mixed #2" in markdown
    assert markdown.count("<!-- verification:end -->") == 1
    assert "secret" not in markdown
    private = json.loads((out / "report.json").read_bytes())
    assert private["success"]
    assert private["elapsed_seconds"] == 120
    evidence = private["review"]["decision"]["findings"][_SECRET]["evidence"]
    assert evidence["references"] == final["receipts"]["short"]
    assert evidence["profile"] == profile_key(replace(f.PROFILE, runtime="1.2.3"))
    assert "**simulated, stale**" in _cli(root, "--head", "a" * 40)
    assert not json.loads(_cli(root, "--head", "a" * 40, "--format", "json"))["success"]


def test_partial_preserves_regression(tmp_path: Path):
    _fixture(tmp_path, slow=True)
    markdown = _cli(tmp_path)
    assert "did not pass, partial run" in markdown
    assert "Regression: regressed." in markdown
    assert "confirmed loss" in markdown
    assert "Investigation required: Short + mixed: TTFT (s) worse on every request." in markdown
    assert "Short + mixed: 3/3 ABBA blocks" in markdown


def test_control_has_no_gain(tmp_path: Path):
    _seal(tmp_path, _fixture(tmp_path, control=True))
    markdown = _cli(tmp_path)
    assert "unchanged control" in markdown
    assert "Benefit: no meaningful gain." in markdown


@pytest.mark.parametrize("change", ["missing", "duplicate", "reversed", "shifted", "physical", "requested", "boolean"])
def test_ordered_open_devices(tmp_path: Path, change: str):
    final = _fixture(tmp_path, ordinals=(1, 3))
    devices = final["devices"]
    rows = devices["devices"]
    if change == "missing":
        rows[0].pop("ordinal")
    elif change == "duplicate":
        rows[1]["ordinal"] = 1
    elif change == "reversed":
        rows.reverse()
    elif change == "shifted":
        rows[0]["ordinal"] = 0
    elif change == "physical":
        rows[1]["physical"] = _SECRET
    elif change == "requested":
        devices["requested"] = [0, 1]
    else:
        rows[0]["ordinal"] = True
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


def test_selected_subset_and_private_runtime(tmp_path: Path):
    runtime = "1.5:" + "a" * 64 + ":" + "b" * 64
    final = _fixture(tmp_path, ordinals=(1, 3), runtime=runtime)
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "**simulated, passed**" in markdown
    assert "runtime identified privately" in markdown
    assert "aaaaaaaa" not in markdown
    assert "bbbbbbbb" not in markdown


@pytest.mark.parametrize("model", ["unknown.gguf", "Qwen3.8-Flash-Next.gguf", _SECRET])
def test_missing_model_or_quantization(tmp_path: Path, model: str):
    _seal(tmp_path, _fixture(tmp_path, model=model))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


def test_model_conflicts_with_command(tmp_path: Path):
    _seal(tmp_path, _fixture(tmp_path, shard="/secret/Qwen3.8-Flash-Next-Q5_K_M.gguf"))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


@pytest.mark.parametrize("runtime", ["unknown", "1.5:" + "a" * 64, _SECRET])
def test_unidentified_runtime(tmp_path: Path, runtime: str):
    _seal(tmp_path, _fixture(tmp_path, runtime=runtime))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


@pytest.mark.parametrize(("observed", "maximum", "success"), [(-1, 10, False), (-2, -1, False), (0, 0, True)])
def test_absolute_cost_domain(tmp_path: Path, observed: int, maximum: int, success: bool):
    final = _fixture(tmp_path, maximum=maximum)
    final["limits"]["capacity"] = observed
    _seal(tmp_path, final)
    assert json.loads(_cli(tmp_path, "--format", "json"))["success"] is success


@pytest.mark.parametrize("counter", ["1/2", "0/1", "2/1"])
def test_contradictory_ctest_progress(tmp_path: Path, counter: str):
    final = _fixture(tmp_path)
    log = f"{counter} Test #7: encoder_test .... Passed 0.10 sec\n".encode()
    (tmp_path / "ctest-gpu.log").write_bytes(log)
    final["logs"]["gpu"] = digest(log)
    _seal(tmp_path, final)
    assert "Coverage: blocked. Correctness: unknown." in _cli(tmp_path)


@pytest.mark.parametrize("second", ["2/2 Test #7", "2/3 Test #7", "1/2 Test #7", "2/2 Test #51"])
def test_parallel_ctest_progress(tmp_path: Path, second: str):
    final = _fixture(tmp_path, inventory=("encoder_test", "matvec_test"))
    log = (
        "    Start 7: encoder_test\n    Start 51: matvec_test\n"
        "1/2 Test #51: matvec_test .... Passed 0.01 sec\n"
        f"{second}: encoder_test .... Passed 0.10 sec\n"
    ).encode()
    (tmp_path / "ctest-gpu.log").write_bytes(log)
    final["logs"]["gpu"] = digest(log)
    _seal(tmp_path, final)
    assert json.loads(_cli(tmp_path, "--format", "json"))["success"] == (second == "2/2 Test #7")


@pytest.mark.parametrize(
    "change", ["coverage", "limit", "gates", "foreign", "policy", "receipt", "traced", "partial", "history", "order"]
)
def test_missing_and_conflicting_evidence(tmp_path: Path, change: str):
    final = _fixture(tmp_path, count=1 if change == "partial" else 3)
    if change == "coverage":
        (tmp_path / "ctest-gpu.log").write_text(f"1/1 Test #1: encoder_test .... Skipped 0.1 sec\n{_SECRET}")
    elif change == "limit":
        final["limits"] = {}
    elif change == "gates":
        final["gates"] = {}
    elif change == "foreign":
        final["plans"].reverse()
    elif change == "policy":
        path = tmp_path / "policy.json"
        path.write_bytes(path.read_bytes().replace(b"0.02", b"0.01"))
    elif change == "receipt":
        (tmp_path / "block-2-attempt-1/events.jsonl").write_text(_SECRET)
    elif change == "traced":
        final["untraced"] = False
    elif change == "history":
        next(tmp_path.glob("history-*.json")).write_text(_SECRET)
    elif change == "order":
        final["devices"]["physical"] = list(reversed(f.PROFILE.devices))
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "partial run" in markdown
    assert "Coverage: blocked" in markdown
    assert "secret" not in markdown
    if change == "partial":
        assert "1/3 ABBA" in markdown
    if change == "coverage":
        assert "`encoder_test` skipped" in markdown

"""Paired comparisons, including perturbations of the committed check extracts."""

import json
import subprocess
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check, check_pr, verify, verify_report
from tools.verify_judge import SAME, UNKNOWN, impact, judge

ROOT = Path(__file__).parent / "fixtures/checks"


def saved(name: str) -> list[check.Run]:
    runs: list[check.Run] = []
    rows: list[check.Rec] = []
    for line in (ROOT / name / "results.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row.get("scenario") == "end":
            cases = tuple(dict.fromkeys(r["scenario"] for r in rows))
            # The extracts contain no load logs. Isolate the timing rule with drafting disabled.
            runs.append(
                check.Run(row["run"], row["arm"], row["config"], cases, requests=rows, drafter="off", configured="off")
            )
            rows = []
        elif "id" in row and row["scenario"] != "warm-up":
            rows.append(row)
    return runs


def test_saved_controls():
    assert {d.name for d in ROOT.iterdir() if d.is_dir()} == {"pair", "rounds", "lost", "suites"}
    for name in ("pair", "lost", "suites"):
        decision = judge(saved(name), UNKNOWN)
        assert not decision.rounds
        assert decision.stop
    controls = saved("rounds")
    for n in (4, 8):
        same = judge(controls[:n], SAME)
        assert same.regression == "not compared"
        assert not same.repeat
        assert judge(controls[:n], SAME, claim="decode").stop
    assert judge(controls[:2], UNKNOWN).regression == "inconclusive"


def perturb(
    target: str, percent: float, change_length: bool, request: tuple[str, str] = ("mixed", "gpqa-3")
) -> list[check.Run]:
    if target == "long":
        # The only saved long request finished on B. Make a synthetic control from it.
        runs = [deepcopy(saved("lost")[0]) for _ in "ABBAABBA"]
        for i, leg in enumerate(runs):
            leg.arm = "ABBA"[i % 4]
    else:
        runs = saved("rounds")
    lengths = {(r["scenario"], r["id"]): r["tokens"] for r in runs[0].requests}
    for leg in runs:
        for row in leg.requests:
            row["tokens"] = lengths[row["scenario"], row["id"]]
            if leg.arm == "B" and (target != "one" or (row["scenario"], row["id"]) == request):
                if change_length:
                    row["tokens"] = int(row["tokens"] * 0.8)
                row["decode_tps"] *= 1 - percent / 100
            row["seconds"] = row["ttft"] + (row["tokens"] - 1) / row["decode_tps"]
    return runs


@pytest.mark.parametrize("target", ["all", "one", "long"])
@pytest.mark.parametrize("percent", [3, 5, 10])
@pytest.mark.parametrize("change_length", [False, True])
def test_injected_decode_loss(target: str, percent: int, change_length: bool):
    runs = perturb(target, percent, change_length)
    first = judge(runs[:4], UNKNOWN)
    final = judge(runs, UNKNOWN)
    affected = [r for r in final.metrics if r.metric == "decode_tps" and (target != "one" or "gpqa-3" in r.request)]
    print(target, percent, change_length, first.repeat, final.regression, [(r.request, r.status) for r in affected])
    assert affected
    assert not final.repeat
    if target in ("all", "long"):
        assert first.repeat
        assert final.regression in ("regression", "likely regression")
        assert any(r.status == "regression" for r in affected)
    if target == "one":
        assert first.repeat
        assert affected[0].status == ("regression" if percent == 10 else "inconclusive")
    if change_length:
        assert all(
            r.status == "descriptive"
            for r in final.metrics
            if r.metric == "seconds" and (target != "one" or "gpqa-3" in r.request)
        )


def test_small_consistent_loss_below_baseline_range():
    runs = saved("rounds")
    for i, run in enumerate(runs):
        for row in run.requests:
            row.update(tokens=100, seconds=2, ttft=(1, 0.999, 1.003, 1)[i % 4], decode_tps=100, max_gap=0.01)
            if run.arm == "A":
                row["ttft"] += -0.01 if i % 4 == 0 else 0.01
    assert judge(runs[:4], UNKNOWN).repeat
    final = judge(runs, UNKNOWN)
    assert final.regression == "likely regression"
    assert final.stop
    assert all(r.status == "likely regression" for r in final.metrics if r.metric == "ttft")


@pytest.mark.parametrize("percent", [3, 5, 10])
@pytest.mark.parametrize("shorter", [False, True])
def test_each_request_in_isolation(percent: int, shorter: bool):
    # A warning on a different request does not count as detecting the injection.
    outcomes: dict[str, str] = {}
    for row in saved("rounds")[0].requests:
        scenario, name = row["scenario"], row["id"]
        runs = perturb("one", percent, shorter, (scenario, name))
        result = judge(runs[:4], UNKNOWN)
        if result.repeat:
            result = judge(runs, UNKNOWN)
        (hit,) = [
            m
            for m in result.metrics
            if m.scenario == scenario and m.request.startswith(name + " ") and m.metric == "decode_tps"
        ]
        outcomes[f"{scenario}/{name}"] = hit.status or "miss"
    print(percent, shorter, outcomes)
    assert outcomes["short/gpqa-1"] == "regression"
    assert outcomes["mixed/gpqa-4"] == "regression"
    assert len(outcomes) == 9


def test_only_the_disputed_long_group_repeats():
    runner = check.Check.__new__(check.Check)
    runner.base, runner.decisions, runner.store = [], [], None
    runner.args = Namespace(min_gain=0, claim=None)
    runs = perturb("long", 5, True)
    with patch.object(runner, "round", side_effect=[runs[:4], runs[4:]]) as launch:
        with pytest.raises(check.Stop, match="regression"):
            runner._boundary("prompt")  # pyright: ignore[reportPrivateUsage]
        assert [call.args[0] for call in launch.call_args_list] == ["one-slot", "one-slot"]
        assert all(tuple(call.args[1]) == ("long",) for call in launch.call_args_list)
    assert runner.decisions[0].rounds == 2
    assert runner.decisions[0].metrics[1].possible_loss == pytest.approx(5)
    for leg in runs:
        if leg.arm == "B":
            leg.requests[0]["ttft"] *= 1.011
    assert judge(runs[:4], UNKNOWN).regression == "hard stop"
    assert not judge(runs[:4], UNKNOWN).repeat


def test_public_verdict_uses_only_safe_fields(tmp_path: Path):
    private = "@private </details> <!-- verification:end --> /secret"
    runner = check.Check.__new__(check.Check)
    runner.args = Namespace(model=Path("Qwen3.8-Flash-Next-IQ3_S.gguf"), claim="prompt", min_gain=3)
    runner.out, runner.skip = tmp_path, {"one-card": private}
    runner.key, runner.candidate = {"a": "1" * 40}, "2" * 40
    runner.verdict = "fail: " + private
    runner.runs = perturb("long", 10, True)
    for run in runner.runs:
        run.requests[0]["id"] = private
    runner.decisions = [judge(runner.runs, UNKNOWN, claim="prompt", gain=3)]
    tests = {
        "event": "ctest",
        "suite": "edges",
        "results": {"encoder_test": {"status": "skipped", "reason": private}, private: {"status": "failed"}},
    }
    (tmp_path / "results.jsonl").write_text(json.dumps(tests))
    verify_report.write_check(runner)
    report = json.loads((tmp_path / "report.json").read_bytes())
    text = (tmp_path / "pr.md").read_text()
    assert text == check_pr.verification(report)
    assert "Stale" in check_pr.verification(report, "3" * 40)
    assert text.count("<!-- verification:end -->") == 1
    assert "@private" not in text
    assert "/secret" not in text
    for expected in (
        "Failed",
        "coverage: partial",
        "regression: regression",
        "encoder_test (skipped)",
        "one-card",
        "\N{MINUS SIGN}10.00%",
        "93.922",
        "84.530",
        "output lengths differ",
    ):
        assert expected in text.split("<details>")[0]


def test_affected_plan_and_partial_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    model = tmp_path / "test.gguf"
    model.write_bytes(b"model")
    out = tmp_path / "out"
    args = [
        "plan",
        "--a",
        str(tmp_path),
        "--runner",
        ".",
        "--model",
        str(model),
        "--out",
        str(out),
        "--suite",
        "affected",
    ]
    with patch("tools.verify._commit", return_value="b" * 40):
        verify.main(args)
    capsys.readouterr()
    inputs = json.loads((out / "offline.json").read_bytes())["inputs"]
    assert set(inputs["mandatory"]) == {*check.QUICK, "long", "long-two"}
    verify.main(["report", str(out), "--format", "pr"])
    text = capsys.readouterr().out
    assert text.startswith("<!-- verification:start -->")
    assert "Partial" in text
    assert "not assessed" in text
    assert text == (out / "pr.md").read_text()
    assert str(tmp_path) not in text
    verify.main(["report", str(out), "--format", "pr", "--head", "a" * 40])
    assert "Stale" in capsys.readouterr().out
    assert "Stale" in (out / "pr.md").read_text()


def test_claim_requires_two_rounds_and_keeps_acceptance_loss():
    runs = saved("rounds")
    for run in runs:
        for row in run.requests:
            row.update(tokens=100, seconds=2, ttft=1, decode_tps=100 if run.arm == "A" else 110, max_gap=0.01)
    assert judge(runs[:4], UNKNOWN, claim="decode").repeat
    assert judge(runs, UNKNOWN, claim="decode", gain=11).benefit == "no meaningful gain"
    assert not judge(runs, UNKNOWN, claim="decode", gain=9).stop
    for run in runs:
        run.configured = run.drafter = "mtp"
        run.work = {
            s: dict(
                layer=dict(verified=100, rate=0.6 if run.arm == "A" else 0.5),
                lookup=dict(verified=0),
                accepted_per_window=2,
                wall_ms_per_window=1,
            )
            for s in run.scenarios
        }
    result = judge(runs, UNKNOWN, claim="decode")
    assert result.benefit == "improved"
    assert result.regression == "regression"
    assert result.stop
    runs[-1].work = {}
    runs[-1].drafter = "off"
    assert judge(runs, SAME).stop


def test_serving_inputs(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"

    def commit(tree: Path, name: str):
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tree.name)
        for cmd in (
            ["init", "-q"],
            ["add", name],
            ["-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "test"],
        ):
            subprocess.run(["git", *cmd], cwd=tree, check=True)

    for tree in (a, b):
        commit(tree, "VERSION")
        commit(tree, "core/tests/example.cpp")
        commit(tree, ".gitignore")
    assert impact(a, b) == (UNKNOWN, ["long", "long-two"])
    for tree in (a, b):
        (tree / ".gitignore").write_text("build/\n")
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qam", "ignore"],
            cwd=tree,
            check=True,
        )
        (tree / "build").mkdir()
        (tree / "build/CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    assert impact(a, b) == (SAME, [])
    commit(b, "engine/scheduler.py")
    assert impact(a, b)[1] == ["long-two"]
    commit(b, "uv.lock")
    assert impact(a, b)[0] == "Different dependencies"
    (b / "build/CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Debug\n")
    assert impact(a, b)[0] == "Different build settings"

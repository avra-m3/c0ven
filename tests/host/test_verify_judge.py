"""Paired comparisons, including perturbations of the committed check extracts."""

import json
import math
import subprocess
from argparse import Namespace
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import pytest

from tools import check, check_ctest, check_pr, verify, verify_judge, verify_report
from tools.verify_judge import DEFAULT_MARGIN, IDENTICAL, NEEDS_DECISION, SAME, UNKNOWN, impact, judge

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


def fixed_rounds() -> list[check.Run]:
    # Replay the saved short request, supplying the counters absent from the public extract.
    runs = saved("rounds")[:8]
    for run in runs:
        run.config, run.scenarios = "fixed", ("fixed",)
        run.requests = [dict(run.requests[0], scenario="fixed", seconds=10.1 if run.arm == "B" else 10)]
        counts: dict[str, int] = dict.fromkeys(verify_judge.WORK_COUNTERS, 0)
        counts.update(rounds=10, layer_drafts=40, layer_accepted=30, swapped_out_pages=0)
        run.work["fixed"] = dict(plan_hash=12, experts_cached=3, deltas=counts)
    return runs


def test_matching_work_uses_only_total_time_at_one_percent():
    runs = fixed_rounds()
    assert judge(runs[:4], UNKNOWN).repeat
    result = judge(runs, UNKNOWN)
    assert result.code == 1
    assert set(result.overall) == {"seconds"}
    assert result.overall["seconds"][0] == pytest.approx(1)
    assert judge(runs, SAME).regression == "not compared"
    for run in runs:
        run.requests[0]["seconds"] = 10
    assert judge(runs, UNKNOWN).code == 0
    runs[2].work["fixed"]["deltas"]["swapped_out_pages"] = verify_judge.SWAP_RETRY
    assert judge(runs, UNKNOWN).code == NEEDS_DECISION
    del runs[2].work["fixed"]["deltas"]["swapped_out_pages"]
    assert "Host swap readings unavailable" in judge(runs, UNKNOWN).notes


def test_fixed_rounds_cannot_defer_even_when_the_counts_match():
    runs = fixed_rounds()
    for run in runs:
        run.work["fixed"]["deltas"]["swap_rounds_skipped"] = 1
    result = judge(runs, UNKNOWN)
    assert result.code == NEEDS_DECISION
    assert "Fixed work deferred an exchange" in result.notes


def test_work_changes_prevent_timing_but_not_an_acceptance_failure():
    runs = fixed_rounds()
    runs[2].work["fixed"]["plan_hash"] += 1
    runs[1].requests[0]["sha"] = "other"
    result = judge(runs, UNKNOWN)
    assert result.regression == "not compared"
    assert result.differences == ["plan_hash", "sha"]
    assert not result.overall
    runs[1].work["fixed"]["deltas"]["layer_drafts"] += 1
    assert "Lower draft acceptance" in judge(runs, UNKNOWN).notes
    runs[1].work["fixed"]["deltas"]["layer_accepted"] -= 1
    assert judge(runs, UNKNOWN).code == 1
    for reason in (SAME, IDENTICAL):
        observed = judge(runs, reason)
        assert observed.code == 0
        assert observed.regression == "not compared"
        assert "layer_accepted" in observed.differences
    runs[-1].work["fixed"]["deltas"]["round_misses"] += 1
    varied = judge(runs, UNKNOWN)
    assert varied.code == 0
    assert "Baseline work varied" in varied.notes
    runs[0].work.clear()
    assert judge(runs, UNKNOWN).code == NEEDS_DECISION


def test_fixed_report_lists_only_known_work_fields(tmp_path: Path):
    runner = check.Check.__new__(check.Check)
    runner.args = Namespace(model=Path("model.gguf"), claim=None, min_gain=0, margin=DEFAULT_MARGIN)
    runner.out, runner.skip = tmp_path, {}
    runner.key, runner.candidate = {"a": "1" * 40}, "2" * 40
    runner.verdict = "pass"
    runner.runs = fixed_rounds()[:4]
    runner.runs[1].work["fixed"]["deltas"]["round_misses"] += 1
    runner.decisions = [judge(runner.runs, UNKNOWN)]
    runner.decisions[0].differences.append("private detail")
    verify_report.write_check(runner)
    text = (tmp_path / "pr.md").read_text()
    assert "Work changed (round_misses). No time comparison." in text
    assert "private detail" not in text
    assert "+1.00%" not in text
    assert "1% margin on total time" in text
    assert "self-tuning" in text


def test_saved_controls():
    assert {d.name for d in ROOT.iterdir() if d.is_dir()} == {"pair", "rounds", "lost", "suites"}
    for name in ("pair", "lost", "suites"):
        decision = judge(saved(name), UNKNOWN)
        assert not decision.rounds
        assert decision.code == NEEDS_DECISION
    controls = saved("rounds")
    for n in (4, 8):
        same = judge(controls[:n], SAME)
        assert same.regression == "not compared"
        assert not same.repeat
        assert judge(controls[:n], SAME, claim="decode").code == NEEDS_DECISION
    assert judge(controls[:2], UNKNOWN).regression == "inconclusive"


def test_same_code_false_alarm_and_miss():
    # Only seconds to first token and decode tokens/s, in the public quick extract's request order.
    rows = [json.loads(line) for line in (ROOT.parent / "quick-control.jsonl").read_bytes().splitlines()]
    legs = saved("rounds")[:8]
    requests = [{k: r[k] for k in ("scenario", "id", "mode")} for r in legs[0].requests]
    for leg, row in zip(legs, rows, strict=True):
        assert leg.arm == row["arm"]
        leg.requests = [
            dict(identity, ttft=ttft, decode_tps=speed)
            for identity, ttft, speed in zip(requests, row["ttft"], row["decode_tps"], strict=True)
        ]
    assert judge(legs[:4], UNKNOWN).regression == "no regression shown"
    swapped = deepcopy([legs[i] for i in (1, 0, 3, 2, 5, 4, 7, 6)])
    for leg, arm in zip(swapped, "ABBAABBA", strict=True):
        leg.arm = arm
    first = judge(swapped[:4], UNKNOWN)
    assert first.repeat
    assert first.regression == "unfinished"
    assert not judge(swapped[:4], UNKNOWN, margin=8).repeat
    false_alarm = judge(swapped, UNKNOWN)
    assert false_alarm.regression == "regression"
    assert false_alarm.overall["decode_tps"] == pytest.approx((3.91, 5.63), abs=0.005)
    for leg in legs:
        if leg.arm == "B":
            for request in leg.requests:
                request["decode_tps"] *= 0.95
    miss = judge(legs[:4], UNKNOWN)
    assert miss.repeat
    assert miss.regression == "unfinished"
    assert miss.overall["decode_tps"] == pytest.approx((2.25, 4.72), abs=0.005)
    assert judge(legs, UNKNOWN).regression == "no regression shown"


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
    assert not final.repeat
    if target in ("all", "long"):
        assert first.repeat
        assert first.regression == "unfinished"
        assert final.regression == "regression"
        assert final.overall["decode_tps"][0] == pytest.approx(percent, abs=0.2)
    else:
        assert not first.repeat
        assert first.code == 0
    if change_length:
        assert any("different lengths" in s for s in final.notes)


def test_small_consistent_loss_below_baseline_range():
    runs = saved("rounds")
    for i, run in enumerate(runs):
        for row in run.requests:
            row.update(tokens=100, seconds=2, ttft=(1, 0.999, 1.003, 1)[i % 4], decode_tps=100, max_gap=0.01)
            if run.arm == "A":
                row["ttft"] += -0.01 if i % 4 == 0 else 0.01
    assert not judge(runs[:4], UNKNOWN).repeat
    final = judge(runs, UNKNOWN)
    assert final.code == 0
    assert "Review ttft: worse on every request" in final.notes


@pytest.mark.parametrize("shorter", [False, True])
def test_each_request_in_isolation(shorter: bool):
    visible: list[tuple[str, str]] = []
    for row in saved("rounds")[0].requests:
        scenario, name = row["scenario"], row["id"]
        runs = perturb("one", 10, shorter, (scenario, name))
        result = judge(runs[:4], UNKNOWN)
        assert result.repeat == (scenario == "short")
        (hit,) = [
            m
            for m in result.metrics
            if m.scenario == scenario and m.request.startswith(name + " ") and m.metric == "decode_tps"
        ]
        if -100 * math.expm1(-mean(hit.losses)) >= DEFAULT_MARGIN:
            visible.append((scenario, name))
    assert len(visible) == 8
    assert ("four", "agent-turn1") not in visible


@pytest.mark.parametrize("scenario", [*check.QUICK, "long"])
@pytest.mark.parametrize("metric", ["decode_tps", "ttft"])
@pytest.mark.parametrize("percent", [10, 25, 50])
def test_whole_scenario_loss(scenario: str, metric: str, percent: int):
    runs = perturb("long" if scenario == "long" else "all", 0, False)
    for leg in runs:
        for row in leg.requests:
            row.update(ttft=1.0, decode_tps=100.0)
            if leg.arm == "B" and row["scenario"] == scenario:
                row[metric] *= 1 + (percent if metric == "ttft" else -percent) / 100
    first, final = judge(runs[:4], UNKNOWN), judge(runs, UNKNOWN)
    if scenario == "long" and metric == "ttft":
        assert first.regression == final.regression == "hard stop"
        return
    if scenario != "long":
        assert final.overall[metric][0] == 0
    assert first.repeat
    assert first.code == NEEDS_DECISION
    assert not final.repeat
    assert final.code == 1
    loss, upper, status = final.scenarios[scenario][metric]
    assert loss == pytest.approx(percent)
    assert upper > loss
    assert status == "regression"


def test_repeat_must_confirm_the_same_loss():
    runs = perturb("all", 0, False)
    for i, leg in enumerate(runs):
        for row in leg.requests:
            row.update(ttft=1, decode_tps=100 if leg.arm == "A" else 70 if i < 4 else 105)
    assert judge(runs[:4], UNKNOWN).repeat
    final = judge(runs, UNKNOWN)
    assert final.overall["decode_tps"][0] > 10
    assert final.regression == "inconclusive"
    assert final.code == NEEDS_DECISION


@pytest.mark.parametrize(("metric", "loss"), [("decode_tps", 16), ("ttft", 7)])
def test_normal_repeat_discloses_the_first_loss_without_failing(metric: str, loss: int):
    runs = saved("rounds")
    for i, leg in enumerate(runs):
        for row in leg.requests:
            row.update(ttft=1, decode_tps=100)
            if i < 4 and leg.arm == "B" and row["scenario"] == "four":
                row[metric] *= 1 + (loss if metric == "ttft" else -loss) / 100
    first = judge(runs[:4], UNKNOWN)
    assert first.overall[metric][0] == 0
    assert first.repeat
    assert first.scenarios["four"][metric][2] == "unfinished"
    final = judge(runs, UNKNOWN)
    measured, possible, status = final.scenarios["four"][metric]
    assert 0 < measured < 9
    assert measured < possible < 25
    assert not status
    assert final.regression == "no regression shown"
    assert final.code == 0
    assert not final.repeat
    assert final.unrepeated["four"][metric] == pytest.approx(loss)


def test_large_scenario_loss_repeats_even_with_a_wide_margin():
    runs = saved("rounds")[:4]
    for leg in runs:
        for row in leg.requests:
            row.update(ttft=1, decode_tps=100)
            if leg.arm == "B" and row["scenario"] == "four":
                row["ttft"] = 1.25
    assert judge(runs, UNKNOWN, margin=30).repeat


def test_noisy_scenario_alone_can_prevent_a_clean_verdict():
    runs = perturb("all", 0, False)[:4]
    for leg in runs:
        for row in leg.requests:
            row.update(ttft=1, decode_tps=100)
    runs[0].requests[0]["ttft"] = 0.85
    runs[3].requests[0]["ttft"] = 1 / 0.85
    decision = judge(runs, UNKNOWN)
    loss, upper, status = decision.scenarios["short"]["ttft"]
    assert loss == pytest.approx(0)
    assert upper > 25
    assert status == "inconclusive"
    assert not decision.repeat
    assert decision.code == NEEDS_DECISION


def test_only_the_disputed_long_group_repeats():
    runner = check.Check.__new__(check.Check)
    runner.base, runner.decisions, runner.store = [], [], None
    runner.args = Namespace(min_gain=0, margin=DEFAULT_MARGIN, claim=None)
    runs = perturb("long", 5, True)
    with patch.object(runner, "round", side_effect=[runs[:4], runs[4:]]) as launch:
        with pytest.raises(check.Stop, match="regression"):
            runner._boundary("prompt")  # pyright: ignore[reportPrivateUsage]
        assert [call.args[0] for call in launch.call_args_list] == ["one-slot", "one-slot"]
        assert all(tuple(call.args[1]) == ("long",) for call in launch.call_args_list)
    assert runner.decisions[0].rounds == 2
    assert runner.decisions[0].overall["decode_tps"] == pytest.approx((5, 6.71), abs=0.005)
    for leg in runs:
        if leg.arm == "B":
            leg.requests[0]["ttft"] *= 1.011
    assert judge(runs[:4], UNKNOWN).regression == "hard stop"
    assert not judge(runs[:4], UNKNOWN).repeat


def test_public_verdict_uses_only_safe_fields(tmp_path: Path):
    private = "@private </details> <!-- verification:end --> /secret"
    runner = check.Check.__new__(check.Check)
    runner.args = Namespace(
        model=Path("Qwen3.8-Flash-Next-IQ3_S.gguf"), claim="prompt", min_gain=3, margin=DEFAULT_MARGIN
    )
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
        "Loss still possible",
        "can hide a large loss on one request",
    ):
        assert expected in text.split("<details>")[0]


def test_skipped_test_alone_leaves_coverage_partial(tmp_path: Path):
    log = tmp_path / "results.jsonl"
    for state, coverage in (("passed", "complete"), ("skipped", "partial")):
        log.write_text(json.dumps(dict(event="ctest", suite="edges", results={"encoder_test": {"status": state}})))
        result = verify_report._assessment(  # pyright: ignore[reportPrivateUsage]
            {}, [], [], [log], failed=False, complete=True, gaps=[]
        )
        assert result["coverage"] == coverage
        assert result["tests"]["edges"]["encoder_test"] == state


@pytest.mark.parametrize(
    ("name", "output", "expected"),
    [
        ("ze_smoke_test", None, "blocked"),
        ("encoder_test", "skipped over the limit", "blocked"),
        ("encoder_test", "failed 0.8 0.8", "failed"),
    ],
)
def test_public_test_status_includes_runner_checks(tmp_path: Path, name: str, output: str | None, expected: str):
    step = "edges" if output else "gpu"
    rows = [json.loads(line) for line in (ROOT / "suites/results.jsonl").read_bytes().splitlines()]
    suite = next(row for row in rows if row.get("suite") == step)
    if output:
        suite["results"]["api_test"] = {"status": "passed"}
        suite.update(verdict="pass", returncode=0)
        text = f"SUBCASE img64 run\nSUBCASE img64 passed 1 1\nSUBCASE img8 run\nSUBCASE img8 {output}\nSUBCASES END"
        encoder = check_ctest.encoder("flash-next", ["img8", "img64"], text)
        events = [encoder, suite]
    else:
        suite["results"][name]["cards"] = 1
        suite["verdict"] = "blocked"
        events = [suite]
    log = tmp_path / "results.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in events))
    result = verify_report._assessment(  # pyright: ignore[reportPrivateUsage]
        {}, [], [], [log], failed=True, complete=False, gaps=[]
    )
    assert result["tests"][step][name] == expected
    assert result["correctness"] == ("failed" if expected == "failed" else "unknown")
    plan = dict(base="1" * 40, head="2" * 40, model="model.gguf")
    public = check_pr.verification(dict(plan=plan, verification=result))
    assert f"{name} ({expected})" in public.split("<details>")[0]
    assert f"{name} (passed)" not in public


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
        "--margin",
        "7",
    ]
    with patch("tools.verify._commit", return_value="b" * 40):
        verify.main(args)
    capsys.readouterr()
    inputs = json.loads((out / "offline.json").read_bytes())["inputs"]
    assert set(inputs["mandatory"]) == {*check.STANDARD, "long", "long-two"}
    assert inputs["margin"] == 7
    verify.main(["report", str(out), "--format", "pr"])
    text = capsys.readouterr().out
    assert text.startswith("<!-- verification:start -->")
    assert "Partial" in text
    assert "not assessed" in text
    assert "Group margin: 7%" in text
    assert text == (out / "pr.md").read_text()
    assert str(tmp_path) not in text
    verify.main(["report", str(out), "--format", "pr", "--head", "a" * 40])
    assert "Stale" in capsys.readouterr().out
    assert "Stale" in (out / "pr.md").read_text()


def test_claim_uses_group_noise_and_acceptance_is_descriptive():
    runs = saved("rounds")
    for run in runs:
        for row in run.requests:
            row.update(tokens=100, seconds=2, ttft=1, decode_tps=100 if run.arm == "A" else 110, max_gap=0.01)
    assert not judge(runs[:4], UNKNOWN, claim="decode").repeat
    assert judge(runs, UNKNOWN, claim="decode", gain=13).benefit == "no meaningful gain"
    assert judge(runs, UNKNOWN, claim="decode", gain=9).benefit == "inconclusive"
    assert judge(runs, UNKNOWN, claim="decode", gain=7).code == 0
    for run in runs:
        run.requests[0]["decode_tps"] = 100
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
    assert result.code == 0
    assert any(r.metric == "layer" and r.a > r.b for r in result.metrics)
    runs[-1].work = {}
    runs[-1].drafter = "off"
    assert judge(runs, SAME).code == NEEDS_DECISION
    assert judge(runs, SAME).overall


def test_stored_pair_changes_uncertainty_but_not_effect():
    runs = perturb("long", 0, False)[:4]
    old = deepcopy([runs[0], runs[-1]])
    old[0].requests[0]["decode_tps"] *= 1.5
    assert judge(runs, UNKNOWN).code == 0
    noisy = judge(runs, UNKNOWN, stored=old)
    loss, possible = noisy.overall["decode_tps"]
    assert loss == 0
    assert possible > 10
    assert noisy.code == NEEDS_DECISION
    assert not noisy.repeat
    old[0].config = "other"
    assert judge(runs, UNKNOWN, stored=old).code == 0


def test_report_names_noisy_requests_and_unfinished_repeat(tmp_path: Path):
    runner = check.Check.__new__(check.Check)
    runner.args = Namespace(model=Path("model.gguf"), claim=None, min_gain=0, margin=DEFAULT_MARGIN)
    runner.out, runner.skip = tmp_path, {}
    runner.key, runner.candidate = {"a": "1" * 40}, "2" * 40
    runner.verdict = "running"
    runner.runs = perturb("all", 5, False)[:4]
    runner.decisions = [judge(runner.runs, UNKNOWN)]
    complete = verify_report._assessment(  # pyright: ignore[reportPrivateUsage]
        {}, [asdict(runner.decisions[0])], runner.runs, [], failed=False, complete=True, gaps=[]
    )
    assert complete["coverage"] == "partial"
    assert complete["exit_code"] == NEEDS_DECISION
    verify_report.write_check(runner)
    text = (tmp_path / "pr.md").read_text()
    assert "**Needs a decision (Partial)**" in text
    assert "the requested repeat is missing" in text
    assert "four agent-turn3 decode speed (tok/s): baseline variation can hide a 10% loss" in text
    assert "Loss still possible" in text
    runner.runs = saved("rounds")[:4]
    runner.decisions = [judge(runner.runs, UNKNOWN)]
    verify_report.write_check(runner)
    assert "no group loss of 5% or more shown" in (tmp_path / "pr.md").read_text()
    runner.runs = saved("rounds")
    for leg in runner.runs:
        if leg.arm == "B":
            for row in leg.requests:
                if row["scenario"] == "four":
                    row["decode_tps"] /= 2
    runner.decisions = [judge(runner.runs, UNKNOWN)]
    verify_report.write_check(runner)
    text = (tmp_path / "pr.md").read_text()
    assert "four decode: regression" in text.split("### Tested on")[0]
    assert "| four guard | decode |" in text
    assert "no group loss" not in text
    legs = saved("rounds")
    runner.runs = [legs[i] for i in (1, 0, 2, 3, 4, 5, 7, 6)]
    for i, leg in enumerate(runner.runs):
        leg.arm = "ABBA"[i % 4]
        for row in leg.requests:
            if i < 4 and leg.arm == "B" and row["scenario"] == "four":
                row["decode_tps"] *= 0.75
    runner.decisions = [judge(runner.runs, UNKNOWN)]
    verify_report.write_check(runner)
    text = (tmp_path / "pr.md").read_text().split("### Tested on")[0]
    assert runner.decisions[0].code == 0
    assert "no group loss of 5% or more shown; one unrepeated loss listed below" in text
    assert "four decode: 16.77% loss in round 1 (seen once, not repeated)" in text


def commit(tree: Path, name: str, content: str | None = None):
    path = tree / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tree.name if content is None else content)
    if not (tree / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    subprocess.run(["git", "add", name], cwd=tree, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "test"],
        cwd=tree,
        check=True,
    )


@pytest.mark.parametrize(
    "path",
    [
        "engine/scheduler.py",
        "core/models/qwen4/attention.cpp",
        "kernels/quant/moe.cl",
        "CMakeLists.txt",
        "tools/check_new.py",
        "tools/verify_new.py",
        "tools/model_fetch.py",
        "tools/CMakeLists.txt",
        "docs/model/manifest.json",
        "unknown.xyz",
    ],
)
def test_affected_pairs_both_long_groups_for_each_change(tmp_path: Path, path: str):
    a, b = tmp_path / "a", tmp_path / "b"
    for tree in (a, b):
        commit(tree, ".gitignore", "build/\n")
        (tree / "build/core").mkdir(parents=True)
        (tree / "build/core/libengine.so").write_bytes(b"same")
        (tree / "build/CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    assert impact(a, b) == (IDENTICAL, [])
    commit(b, path)
    reason, paired = impact(a, b)
    assert reason not in (SAME, UNKNOWN)
    assert paired == ["long", "long-two"]
    if path in {"docs/model/manifest.json", "unknown.xyz"}:
        assert reason != IDENTICAL
        assert impact(a, b, mock=True) == (reason, paired)


def test_serving_inputs(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"

    for tree in (a, b):
        commit(tree, "VERSION")
        commit(tree, "core/tests/example.cpp")
        commit(tree, ".gitignore", "build/\n")
    paired = ["long", "long-two"]
    assert impact(a, b) == (UNKNOWN, paired)
    for tree in (a, b):
        (tree / "build").mkdir()
        (tree / "build/CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    assert impact(a, b) == (SAME, [])
    for p in (
        "docs/TESTING.md",
        "LICENSE",
        ".github/workflows/ci.yml",
        "reference/messages.jsonl",
        "tools/check.py",
        "tools/check_nano.py",
        "tools/verify_worker.py",
        "tools/verify_inputs.json",
        "tools/benchmark.py",
    ):
        commit(b, p)
    assert impact(a, b) == (SAME, [])
    cache = b / "build/CMakeCache.txt"
    initial = cache.read_text()
    for line in (
        "ENGINE_GGML_SRC_DIR:INTERNAL=/opt/other",
        "CMAKE_CACHE_MAJOR_VERSION:INTERNAL=4",
        "CMAKE_CXX_FLAGS:STRING=-g",
    ):
        cache.write_text(initial + line + "\n")
        assert impact(a, b) == ("Different build settings", paired)
    cache.write_text(initial)
    compiler = b / "build/CMakeFiles/4.2/CMakeCXXCompiler.cmake"
    compiler.parent.mkdir(parents=True)
    compiler.write_text('set(CMAKE_CXX_COMPILER_VERSION "14")')
    assert impact(a, b)[0] == "Different build settings"
    for tree in (a, b):
        (tree / "build/core").mkdir()
        (tree / "build/core/libengine.so").write_bytes(b"same")
    assert impact(a, b) == (IDENTICAL, paired)
    (b / "build/core/libengine.so").write_bytes(b"other")
    assert impact(a, b)[0] == "Different serving binaries"
    (b / "build/core/libengine.so").write_bytes(b"same")
    commit(b, "uv.lock")
    assert impact(a, b)[0] == "Different dependencies"

"""Paired comparisons, including perturbations of the committed check extracts."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from tools import check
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
        assert not decision.rounds and decision.stop
    controls = saved("rounds")
    for n in (4, 8):
        same = judge(controls[:n], SAME)
        assert same.regression == "not compared" and not same.repeat
        assert judge(controls[:n], SAME, claim="decode").stop
    assert judge(controls[:2], UNKNOWN).regression == "inconclusive"


def perturb(target: str, percent: float, change_length: bool) -> list[check.Run]:
    if target == "long":
        # The only saved long request finished on B. Make a synthetic control from it.
        runs = [deepcopy(saved("lost")[0]) for _ in "ABBAABBA"]
        for i, leg in enumerate(runs):
            leg.arm = "ABBA"[i % 4]
    else:
        runs = saved("rounds")
    for leg in runs:
        if leg.arm == "B":
            for row in leg.requests:
                if target == "one" and row["id"] != "gpqa-3":
                    continue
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
    assert affected and not final.repeat
    if target in ("all", "long"):
        assert first.repeat and final.regression in ("regression", "likely regression")
        assert any(r.status == "regression" for r in affected)
    if target == "one" and percent == 10:
        assert first.repeat and affected[0].status == "regression"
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
    assert final.regression == "likely regression" and final.stop
    assert all(r.status == "likely regression" for r in final.metrics if r.metric == "ttft")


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
    assert result.benefit == "improved" and result.regression == "regression" and result.stop
    run.work = {}
    run.drafter = "off"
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

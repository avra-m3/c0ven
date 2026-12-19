"""Offline replay from raw synthetic ABBA artifacts through the repeat decision."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.host import test_verify_resume as fixture
from tools import verify_resume as resume
from tools.verify_evidence import Measure, Sample, observations, profile_key
from tools.verify_files import digest, encode
from tools.verify_judge import Block, Cost, Family, Ratio
from tools.verify_metrics import COUNTERS
from tools.verify_repeat import Group, review

PLAN = replace(fixture.PLAN, cases=(fixture.LEFT, fixture.SHORT, fixture.MIXED), served=(fixture.SINGLE, fixture.PAIR))
RATE = Cost("throughput", 3, 0.01)
TIME = Cost("duration", 3, 0.01)
DECODE = Measure("mixed", "decode_tps", RATE, fixture.TWO)
SAMPLES = {
    "left": Sample({"first": Measure("left", "ttft_s", TIME, fixture.ONE)}, 10),
    "short": Sample({"tool": DECODE}, 12, frozenset({"tool"})),
}


def _run(root: Path, index: int, *, lifetime: int | None = None, unsealed: bool = False):
    root.mkdir()
    plan = replace(PLAN, run_id=root.name)
    resume.freeze(root, plan)
    attempt = resume.begin(root, plan, 2, fixture.ORIGIN, fixture.COSTS)
    resume.finish(root, plan, attempt, fixture.ORIGIN, "interrupted", reason="cancelled")
    retry = resume.begin(root, plan, 2, fixture.ORIGIN, fixture.COSTS)
    path, rows = fixture.attempt_rows(root, retry.number)
    for row in rows:
        row["plan_id"] = plan.plan_id
        payload = row["payload"]
        candidate = row["arm"] == "B"
        if row["kind"] == "request":
            payload["usage"]["prompt_tokens"] = 20
            payload["decode_tps"] = 9999
            if payload["id"] == "tool":
                span = (100, 200 + index, 210 + index, 110)[int(row["leg"]) - 1] * 10**6
                payload["arrivals_ns"].append(payload["arrivals_ns"][0] + span)
                payload["tokens"] = payload["completion_tokens"] = payload["usage"]["completion_tokens"] = 11
                payload["deltas"].append({"content": "different" if candidate else "same"})
                payload["response_sha256"] = digest(encode(payload["deltas"])[:-1])
        if row["kind"] == "scenario_counters":
            pid = payload["process_before"].split(":")[0]
            payload["process_before"] = payload["process_after"] = f"{pid}:{lifetime or index}"
            payload["before"]["core"] = dict.fromkeys(COUNTERS, 0)
            payload["after"]["core"] = dict.fromkeys(COUNTERS, 0) | {
                "rounds": 5 if candidate else 4,
                "round_ns": 8_000_000,
                "layer_drafts": 10,
                "layer_accepted": 5 if candidate else 7,
            }
            payload["work"] = {"rounds": 123}
    path.write_bytes(b"".join(map(encode, rows)))
    if unsealed:
        with patch.object(resume, "_seal", side_effect=InterruptedError), pytest.raises(InterruptedError):
            resume.finish(root, plan, retry, fixture.END, "complete")
    else:
        resume.finish(root, plan, retry, fixture.END, "complete")
    return root, plan


def _review(groups: dict[str, Group], profile: str = profile_key(PLAN.profile)):
    return review(
        groups,
        Family(20),
        None,
        profile=profile,
        remaining_seconds=20,
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=(),
        limits={},
    )


def test_ordered_receipts_through_review(tmp_path: Path):
    runs = tuple(_run(tmp_path / name, i) for i, name in enumerate(("z", "a", "b"), 1))
    first = observations(runs[:1], SAMPLES)
    assert tuple(first) == ("left", "short")
    assert not first["left"].history
    assert _review(first).repeat == {"short": "finish fixed sample"}
    result = _review(observations(runs, SAMPLES))
    finding = result.decision.findings["tool"]
    assert finding.evidence.references == tuple(
        digest((root / "block-2-attempt-2/receipt.json").read_bytes()) for root, _ in runs
    )
    assert finding.evidence.profile == profile_key(PLAN.profile)
    assert finding.evidence.blocks == tuple(
        Block(100, 10000 / i, 10000 / (i + 10), 10000 / 110) for i in (201, 202, 203)
    )
    assert any("output: tool" in item for item in finding.evidence.differences)
    assert any("rounds" in item for item in finding.evidence.differences)
    assert finding.regression == "regressed"
    assert result.decision.coverage == "blocked"
    assert not result.repeat


def test_shared_and_missing_readings(tmp_path: Path):
    measures = {
        "edit": Measure("mixed", "decode_tps", RATE, fixture.THREE),
        "layer": Measure("mixed", "layer", Cost("acceptance", 3, 0)),
        "lookup": Measure("mixed", "lookup", Cost("acceptance", 3, 0)),
        "window": Measure("mixed", "ms_per_window", TIME, fixed_work=True),
        "total": Measure("mixed", "group_tps", RATE),
        "short": Measure("short", "total_s", TIME, fixture.ONE),
    }
    samples = SAMPLES | {"short": Sample(measures, 12)}
    result = _review(observations((_run(tmp_path / "one", 1),), samples))
    findings = result.decision.findings
    assert findings["edit"].evidence.blocks == (Block(None, None, None, None),)
    assert findings["layer"].effects[0].value == pytest.approx(20)
    assert findings["lookup"].evidence.blocks[0].a1 == Ratio(0, 0)
    assert "denominator" in findings["lookup"].effects[0].errors[0]
    assert findings["window"].evidence.blocks == (Block(2, 1.6, 1.6, 2),)
    assert "different work" in findings["window"].evidence.comparison_errors[0]
    assert findings["total"].evidence.blocks == (Block(6, 6, 6, 6),)
    assert [item.split(": ")[-1] for item in findings["short"].evidence.differences] == [
        "layer_accepted",
        "rounds",
        "layer_accepted",
        "rounds",
    ]
    assert not result.repeat


def test_duplicate_and_foreign_evidence(tmp_path: Path):
    first = _run(tmp_path / "one", 1)
    second = _run(tmp_path / "two", 2, lifetime=1)
    with pytest.raises(ValueError, match="duplicate run"):
        observations((first, first), SAMPLES)
    with pytest.raises(ValueError, match="reused server"):
        observations((first, second), SAMPLES)
    foreign = replace(PLAN.profile, runtime="other")
    with pytest.raises(ValueError, match="different comparison"):
        observations((first, (second[0], replace(second[1], profile=foreign))), SAMPLES)
    with pytest.raises(ValueError, match="observation profile"):
        _review(observations((first,), SAMPLES), profile_key(foreign))
    (first[0] / "block-2-attempt-2/events.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="invalid block evidence"):
        observations((first,), SAMPLES)


def test_offline_reader_does_not_repair_publication(tmp_path: Path):
    run = _run(tmp_path / "one", 1, unsealed=True)
    with pytest.raises(ValueError, match="unsealed"):
        observations((run,), SAMPLES)
    assert not (run[0] / "block-2-attempt-2/receipt.json").exists()


def test_unresolved_attempt_and_ambiguous_stream(tmp_path: Path):
    resume.freeze(tmp_path, PLAN)
    resume.begin(tmp_path, PLAN, 2, fixture.ORIGIN, fixture.COSTS)
    with pytest.raises(ValueError, match="unresolved attempt"):
        observations(((tmp_path, PLAN),), SAMPLES)
    pair = replace(fixture.PAIR, requests=((fixture.ONE,), (fixture.TWO, fixture.TWO)))
    ambiguous = replace(PLAN, served=(fixture.SINGLE, pair))
    with pytest.raises(ValueError, match="ambiguous stream"):
        observations(((tmp_path, ambiguous),), SAMPLES)


@pytest.mark.parametrize(
    ("other", "reason"),
    [
        (DECODE, "duplicate measurement"),
        (replace(DECODE, stream=fixture.ONE), "foreign stream"),
        (replace(DECODE, stream=None), "scope"),
        (replace(DECODE, metric="total_s"), "kind"),
        (replace(DECODE, workload="left"), "foreign workload"),
    ],
)
def test_invalid_binding(tmp_path: Path, other: Measure, reason: str):
    samples = SAMPLES | {"short": Sample({"x": DECODE, "y": other}, 1)}
    with pytest.raises(ValueError, match=reason):
        observations(((tmp_path, PLAN),), samples)

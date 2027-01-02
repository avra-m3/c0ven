"""Legacy timings from synthetic request rows."""

import json
from pathlib import Path

import pytest

from tools.check import Run
from tools.check_evidence import Record, read_evidence
from tools.check_metrics import Delta, Group, Range, measurements, summarize


def test_measurements():
    assert measurements([1, True, "5", 3.5, None, float("inf"), float("nan")]) == Range(2, 2.25, 1, 3.5)
    assert measurements([False, None]) == Range(0, None, None, None)


def _write(path: Path, arm: str, requests: list[Record], *, failed: bool = False, verified: int | None = None):
    path.mkdir(parents=True, exist_ok=True)
    base = {"run": 1, "arm": arm, "config": "simple", "scenario": "batch"}
    counts = {"verified": verified, "accepted": 1, "rate": 1 / verified if verified else None}
    rows = [
        *requests,
        {"draft_acceptance": {"layer": counts}},
        {"scenario": "end", "failures": ["stall"] if failed else []},
    ]
    (path / "results.jsonl").write_text("".join(json.dumps(base | r) + "\n" for r in rows))


def _request(pid: str, seconds: float, ttft: float | None, rate: float | None, digest: str) -> Record:
    return dict(mode="mixed", id=pid, seconds=seconds, ttft=ttft, decode_tps=rate, sha=digest * 16)


def test_paired(tmp_path: Path):
    # First leg: requests start at 0 and 5. End at 8 and 11: makespan 11, legacy max 8.
    # Leg rates: (10+30)/2=20, 15 alone, (15+25)/2=20, (20+40)/2=30.
    # A median (20+30)/2=25, B (15+20)/2=17.5: 100*(17.5/25-1)=-30%.
    for i, (arm, duration, first, x, y, digest, verified) in enumerate(
        [
            ("A", 8, 2, 10, 30, "a", 2),
            ("B", 20, 5, 15, None, "a", 0),
            ("B", 10, 3, 15, 25, "b", None),
            ("A", 12, 4, 20, 40, "c", 4),
        ],
        1,
    ):
        requests = [_request("x", duration, 1, x, digest), _request("y", 6, first, y, "f")]
        if i == 2:
            requests[0]["bad"] = ["stall"]
        _write(tmp_path / f"1/batch/{i}-{arm}", arm, requests, failed=i == 2, verified=verified)

    _write(tmp_path, "B", [_request("x", 30, 1, 50, "a")])
    _write(tmp_path / "2/batch/1-A", "A", [_request("x", 50, 4, 60, "a")])
    stored = Run(2, "A", "simple", ("batch",), requests=[dict(scenario="batch", seconds=7, ttft=1, decode_tps=44)])
    groups = summarize(read_evidence(tmp_path), [Run.from_stored(stored.stored())])
    assert len(groups) == 4
    historical = groups[Group("historical", "simple", "batch", None)]
    assert historical.all_legs.arms["A"].decode == Range(1, 44, 44, 44)
    assert not historical.outputs
    candidate = groups[Group("candidate", "simple", "batch", tmp_path)].all_legs
    assert candidate.deltas["decode"] == Delta(None, "higher", "missing arm A")
    assert candidate.arms["B"].seconds == Range(1, 30, 30, 30)
    diagnostic = groups[Group("diagnostic", "simple", "batch", tmp_path / "2/batch/1-A")]
    assert diagnostic.all_legs.arms["A"].decode.median == 60

    metrics = groups[Group("paired", "simple", "batch", Path("batch"))]
    comparison = metrics.all_legs
    a, b = comparison.arms["A"], comparison.arms["B"]
    assert a.seconds == Range(2, 10, 8, 12)
    assert b.seconds == Range(2, 15, 10, 20)
    assert a.first_token == Range(2, 3, 2, 4)
    assert b.first_token == Range(2, 4, 3, 5)
    assert a.decode == Range(2, 25, 20, 30)
    assert b.decode == Range(2, 17.5, 15, 20)
    assert comparison.deltas["seconds"] == Delta(50, "lower", "failed leg in B")
    assert all(delta.reason == "failed leg in B" for delta in comparison.deltas.values())
    assert comparison.deltas["decode"].percent == pytest.approx(-30)
    assert b.failed == 1
    assert b.legs[0].failed
    assert b.legs[0].decode_count == 1
    assert b.legs[0].rows[0].line == 1
    assert a.rates["layer"] == Range(2, 0.375, 0.25, 0.5)
    assert b.rates["layer"] == Range(0, None, None, None)
    assert b.legs[0].rates["layer"] is None
    x, y = ("mixed", "x", "a" * 16), ("mixed", "y", "f" * 16)
    assert metrics.outputs[x] == {"A": 1, "B": 1}
    assert metrics.outputs[y] == {"A": 2, "B": 2}
    assert set(metrics.shared) == {x, y}
    assert metrics.shared[x].arms["A"].decode.median == 10
    assert list(metrics.matching) == [(x, y)]
    assert metrics.matching[x, y].arms["B"].seconds == Range(1, 20, 20, 20)
    assert metrics.matching[x, y].deltas["seconds"].reason == "failed leg in B"
    for leg, expected in zip(a.legs + b.legs, (20, 30, 15, 20), strict=True):
        original = Run(1, "B", "simple", ("batch",), requests=leg.requests)
        assert leg.seconds == original.seconds("batch")
        assert leg.first_token == original.first_token("batch")
        archived = Run.from_stored(
            {
                "n": 1,
                "arm": "B",
                "config": "simple",
                "scenarios": ["batch"],
                "start": "",
                "swapped_pages": 0,
                "requests": leg.requests,
            }
        )
        assert leg.decode == archived.decode("batch") == expected
        assert original.decode("batch") == (None if leg is b.legs[0] else expected)


@pytest.mark.parametrize(("second", "expected"), [(None, None), (25, 20)])
def test_new_stored_rates_require_every_request(tmp_path: Path, second: int | None, expected: int | None):
    requests = [dict(scenario="batch", seconds=5, ttft=1, decode_tps=rate) for rate in (15, second)]
    live = Run(1, "A", "simple", ("batch",), requests=requests)
    saved = Run.from_stored(json.loads(json.dumps(live.stored())))
    (metrics,) = summarize(read_evidence(tmp_path), [saved]).values()
    assert live.decode("batch") == saved.decode("batch") == expected
    assert metrics.all_legs.arms["A"].decode.median == expected


def test_no_observations(tmp_path: Path):
    _write(tmp_path, "B", [_request("x", 3, None, None, "a"), _request("y", 2, None, 0, "b")])
    (group,) = summarize(read_evidence(tmp_path)).values()
    arm = group.all_legs.arms["B"]
    assert arm.legs[0].decode is None
    assert arm.legs[0].first_token is None
    assert arm.first_token == arm.decode == Range(0, None, None, None)


def test_failed_candidate(tmp_path: Path):
    _write(tmp_path, "B", [_request("x", 3, 1, 7, "a")], failed=True)
    screen = summarize(read_evidence(tmp_path))[Group("candidate", "simple", "batch", tmp_path)].all_legs
    assert screen.arms["B"].failed == 1
    assert screen.arms["B"].decode == Range(1, 7, 7, 7)
    assert screen.deltas["decode"] == Delta(None, "higher", "missing arm A; failed leg in B")


def _root_run(run: int, arm: str, config: str, names: tuple[str, ...], rate: int) -> list[Record]:
    base = {"run": run, "arm": arm, "config": config}
    rows: list[Record] = []
    for name in names:
        scenario = base | {"scenario": name}
        rows.append(scenario | _request("x", 6, 2, rate, "f"))
        rows.append(scenario | {"draft_acceptance": None})
    rows.append(base | {"scenario": "end", "failures": []})
    return rows


@pytest.mark.parametrize("screen", [False, True])
def test_root_quick_and_claim_rounds(tmp_path: Path, screen: bool):
    names = ("short", "four", "mixed")
    rows: list[Record] = []
    if screen:
        for n in (1, 2):
            rows.extend(_root_run(n, "B", "deployed", names, 3))
    # A rates 8,12,16,20: median 14. B rates 4,6,8,10: median 7, down 50%.
    for n, (arm, rate) in enumerate(zip("ABBAABBA", (8, 4, 6, 12, 16, 8, 10, 20), strict=True), 3 if screen else 1):
        rows.extend(_root_run(n, arm, "deployed", names, rate))
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    groups = summarize(read_evidence(tmp_path))
    assert len(groups) == (6 if screen else 3)
    for name in names:
        rounds = groups[Group("check rounds", "deployed", name, tmp_path)].all_legs
        assert rounds.arms["A"].decode == Range(4, 14, 8, 20)
        assert rounds.arms["B"].decode == Range(4, 7, 4, 10)
        assert rounds.deltas["decode"] == Delta(-50, "higher", None)
        if screen:
            candidate = groups[Group("candidate", "deployed", name, tmp_path)].all_legs
            assert [leg.run for leg in candidate.arms["B"].legs] == [1, 2]


def test_root_long_and_interrupted_round(tmp_path: Path):
    rows = _root_run(1, "B", "one-slot", ("long",), 15) + _root_run(2, "A", "one-slot", ("long",), 10)
    rows += _root_run(3, "A", "deployed", ("long-two",), 10) + _root_run(4, "B", "deployed", ("long-two",), 20)
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    groups = summarize(read_evidence(tmp_path))
    long = groups[Group("check rounds", "one-slot", "long", tmp_path)].all_legs
    assert long.deltas["decode"] == Delta(50, "higher", None)
    partial = groups[Group("diagnostic", "deployed", "long-two", tmp_path)].all_legs
    assert partial.deltas["decode"] == Delta(None, "higher", "unpaired evidence")


def test_partial_scenario(tmp_path: Path):
    for i, arm in enumerate("ABBA", 1):
        _write(tmp_path / f"1/batch/{i}-{arm}", arm, [] if i == 3 else [_request("x", 3, 1, 5, "a")], failed=i == 3)
    groups = summarize(read_evidence(tmp_path))
    assert len(groups) == 4
    assert all(key.population == "diagnostic" for key in groups)
    assert sum(arm.failed for m in groups.values() for arm in m.all_legs.arms.values()) == 1


def test_unrounded_medians(tmp_path: Path):
    # Both rates display as 1.0, but 1.0302 / 1.01 = 1.02.
    for i, arm in enumerate("ABBA", 1):
        rate = 1.01 if arm == "A" else 1.0302
        _write(tmp_path / f"1/batch/{i}-{arm}", arm, [_request("x", 3, 1, rate, "a" if arm == "A" else "b")])
    (metrics,) = summarize(read_evidence(tmp_path)).values()
    assert metrics.all_legs.deltas["decode"].percent == pytest.approx(2)
    assert not metrics.shared
    assert not metrics.matching

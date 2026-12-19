"""Offline examples for the next-block decision."""

from dataclasses import replace

import pytest

from tools.verify_judge import Block, Claim, Correctness, Cost, Family, HardLimit, Ratio
from tools.verify_repeat import Group, Observation, Request, Round, review


def _group(name: str, *rates: float, marked: float | None = None) -> Group:
    request = Request("decode", Cost("throughput", 3, 0.02), marked)
    history = tuple(
        Round(f"{name}-{i}", {name: Observation(Block(100, rate, rate, 100))}) for i, rate in enumerate(rates)
    )
    return Group({name: request}, 12, history, frozenset({name}))


def _review(
    groups: dict[str, Group],
    seconds: float = 60,
    *,
    claim: Claim | None = None,
    gate: Correctness = "pass",
    gaps: tuple[str, ...] = (),
    limit: float | None = 100,
):
    return review(
        groups,
        Family(10),
        claim,
        profile="example",
        remaining_seconds=seconds,
        coverage_errors=gaps,
        gates={"numerical": gate},
        required_limits=("latency",),
        limits={"latency": HardLimit(limit, 101)},
    )


def test_unbound_round_cannot_complete_a_bound_sample():
    group = _group("s", 120, 121, 122)
    first, *rest = group.history
    mixed = replace(group, history=(replace(first, profile="example"), *rest))
    with pytest.raises(ValueError, match="mixed bound"):
        _review({"short": mixed})


def test_only_disputed_groups_fit_in_order():
    groups = {"short": _group("s", 120, 121, 122), "long": _group("l", 110)}
    result = _review(groups)
    assert result.repeat == {"long": "finish fixed sample"}
    assert result.decision.findings["l"].bounds is None
    groups["pair"] = _group("p", 110, 111)
    assert tuple(_review(groups, 24).repeat) == ("long", "pair")
    limited = _review(groups, 23)
    assert tuple(limited.repeat) == ("long",)
    assert limited.stopped == ("pair: 1 blocks outstanding, time per block: 12 seconds",)
    assert not limited.success
    assert not _review(groups, 0).repeat
    assert not _review({"unknown": replace(groups["long"], seconds=None)}).repeat


@pytest.mark.parametrize("gate", ["fail", "unknown"])
def test_mandatory_stops(gate: Correctness):
    groups = {"long": _group("l", 110)}
    assert not _review(groups, gate=gate).repeat
    assert not _review(groups, gaps=("missing test",)).repeat
    assert not _review(groups, limit=None).repeat
    assert not _review(groups, limit=101.01).repeat
    assert _review(groups, limit=101).repeat


def test_futility_is_not_a_regression():
    groups = {"primary": _group("a", 109, 110, 111), "later": _group("b", 110)}
    # Gain near log(1.1), much smaller than the declared log gain of 1.
    result = _review(groups, claim=Claim("a", 1))
    assert result.decision.benefit == "no meaningful gain"
    assert result.decision.regression == "inconclusive"
    assert not result.repeat


def test_hard_stops_apply_before_an_unrelated_repeat():
    first = _group("x", 105)
    invalid = replace(first, history=(replace(first.history[0], host_errors=("guard",)),))
    for group in (invalid, _group("x", 80, 81, 82)):
        result = _review({"first": group, "other": _group("y", 105)})
        assert not result.repeat
        assert "other: 2 blocks outstanding" in result.stopped


def test_completed_primary_does_not_stop_other_protections_on_a_win():
    memory = Request("peak", Cost("memory", 3, 0))
    rows = tuple(Round(str(i), {"m": Observation(Block(100, b, b, 100))}) for i, b in enumerate((49, 50, 51)))
    group = Group({"m": memory}, 20, rows, frozenset({"m"}))
    assert _review({"memory": group}, claim=Claim("m", 0.2)).success
    result = _review({"memory": group, "other": _group("x", 110)}, claim=Claim("m", 0.2))
    assert not result.success
    assert tuple(result.repeat) == ("other",)


def test_invalid_plans_and_missing_history():
    group = _group("x", 110)
    with pytest.raises(ValueError, match="duplicate request"):
        _review({"a": group, "b": group})
    with pytest.raises(ValueError, match="fixed count"):
        _review({"a": replace(group, requests={**group.requests, "y": Request("decode", Cost("throughput", 2, 0))})})
    with pytest.raises(ValueError, match="time remaining"):
        _review({"a": group}, float("nan"))
    missing = _review({"a": _group("x")})
    assert missing.stopped == ("a: not started",)
    assert not missing.repeat


def test_confirmation_does_not_replace_or_retry_the_original():
    # log(100/80) > .2.
    original = _group("x", 80, marked=0.2)
    assert _review({"long": original}).repeat == {"long": "confirm marked loss: x"}
    for second in (80, 99):
        result = _review({"long": _group("x", 80, second, marked=0.2)})
        assert not result.repeat
        assert "long: marked loss confirmation already used" in result.stopped
        if second == 99:
            assert "x: still worse on confirmation" in result.investigate
        data = result.decision.findings["x"].evidence
        assert data.blocks == (Block(100, 80, 80, 100), Block(100, second, second, 100))
        assert data.references == ("x-0", "x-1")
    capped = _review({"long": _group("x", 105, 106, 80, marked=0.2)})
    assert not capped.repeat
    assert "x: marked loss without room for confirmation" in capped.investigate


@pytest.mark.parametrize("second", [100, 110])
def test_normal_confirmation_leaves_the_remaining_fixed_sample(second: int):
    group = _group("x", 80, second, marked=0.2)
    result = _review({"long": group}, 12)
    assert result.repeat == {"long": "finish fixed sample"}
    assert not result.stopped
    assert result.decision.findings["x"].bounds is None
    assert not _review({"long": group}, 11).repeat
    complete = _review({"long": _group("x", 80, second, 130, marked=0.2)})
    assert not complete.repeat
    finding = complete.decision.findings["x"]
    assert finding.evidence.references == ("x-0", "x-1", "x-2")
    assert finding.evidence.blocks[0] == Block(100, 80, 80, 100)
    assert finding.bounds is not None
    # The first loss still contributes: even with two faster blocks, no gain is established.
    assert finding.bounds.upper > 0


def test_new_outlier_cannot_restart_confirmation():
    group = _group("x", 80, 110, 80, marked=0.2)
    request = replace(group.requests["x"], cost=Cost("throughput", 4, 0.02))
    result = _review({"long": replace(group, requests={"x": request})})
    assert not result.repeat
    assert "long: multiple marked losses" in result.investigate
    assert "long: 1 blocks outstanding" in result.stopped


def _pair(right: float) -> Group:
    # The tiny losses are well inside the .02 log margin even at t(2,.005) < 10.
    requests = {key: Request("decode", Cost("throughput", 3, 0.02)) for key in ("left", "right")}
    rows = tuple(
        Round(
            str(i),
            {
                "left": Observation(Block(100, 99.99 + i * 0.001, 99.99 + i * 0.001, 100)),
                "right": Observation(Block(100, right + i * 0.001, right + i * 0.001, 100)),
            },
        )
        for i in range(3)
    )
    return Group(requests, 1, rows, frozenset(requests))


def test_consistency_is_strict_and_request_local():
    result = _review({"pair": _pair(99.99)})
    assert result.decision.regression == "clear"
    assert result.investigate == ("pair: decode worse on every request",)
    assert not result.success
    assert not result.repeat
    for right in (100, 110):
        mixed = _review({"pair": _pair(right)})
        assert mixed.success
        assert not mixed.investigate
    pair = _pair(99.99)
    partial = replace(pair, history=(Round("first", {"left": pair.history[0].readings["left"]}),))
    incomplete = _review({"pair": partial})
    assert not incomplete.investigate
    assert not incomplete.repeat
    assert not incomplete.success


def test_one_losing_block_is_not_a_full_history_loss():
    pair = _pair(100)
    # Both geometric mean rates exceed 100: .9999 * 1.001 * 1.002 > 1.
    rows = tuple(
        Round(str(i), {key: Observation(Block(100, b, b, 100)) for key in pair.requests})
        for i, b in enumerate((99.99, 100.1, 100.2))
    )
    result = _review({"pair": replace(pair, history=rows)})
    assert result.success
    assert not result.investigate
    assert result.warnings == ("pair: block 1: decode worse on every request in this block",)


def test_matched_history_loss_even_without_a_shared_bad_block():
    pair = _pair(100)
    # .999 * 1.0001 * 1 < 1 for each request. Neither loss occurs in the other's block.
    rows = tuple(
        Round(str(i), {"left": Observation(Block(100, lft, lft, 100)), "right": Observation(Block(100, r, r, 100))})
        for i, (lft, r) in enumerate(((99.9, 100.01), (100.01, 99.9), (100, 100)))
    )
    result = _review({"pair": replace(pair, history=rows)})
    assert result.decision.regression == "clear"
    assert result.investigate == ("pair: decode worse on every request",)
    assert not result.success


def test_valid_served_regression_survives_missing_coverage_and_invalid_kernel():
    # Loss > .19 log units. SD < .013, radius < .076. No comparable kernel work.
    served = _group("served", 79, 80, 81)
    rows = tuple(
        Round(
            row.receipt,
            {key: replace(row.readings["served"], differences=("output changed",)) for key in ("served", "kernel")},
        )
        for row in served.history
    )
    requests = {**served.requests, "kernel": Request("cost", Cost("duration", 3, 0), fixed_work=True)}
    group = Group(requests, 12, rows, frozenset(requests))
    result = _review({"long": group, "other": _group("o", 110)}, claim=Claim("kernel", 0), gaps=("skipped",))
    assert result.decision.coverage == "blocked"
    assert result.decision.regression == "regressed"
    assert result.decision.benefit == "inconclusive"
    assert result.decision.findings["kernel"].bounds is None
    assert result.decision.findings["served"].regression == "regressed"
    assert not result.repeat


def test_invalid_evidence_cannot_win_or_confirm_loss():
    good = _group("x", 150, 151, 152)
    first, second, last = good.history
    for bad in (
        replace(first, receipt=second.receipt),
        replace(first, traced=True),
        replace(first, host_errors=("guard",)),
        replace(first, readings={"x": Observation(Block(100, Ratio(1, 0), 150, 100))}),
        replace(first, readings={"x": Observation(Block(100, 150, 150, 100), ("seed changed",))}),
    ):
        result = _review({"g": replace(good, history=(bad, second, last))}, claim=Claim("x", 0.01))
        assert result.decision.regression == result.decision.benefit == "inconclusive"
        assert not result.repeat
    reused = _group("y", 70, 71, 72)
    reused = replace(reused, history=(replace(reused.history[0], receipt=first.receipt), *reused.history[1:]))
    result = _review({"a": good, "b": reused}, claim=Claim("x", 0))
    assert result.decision.regression == result.decision.benefit == "inconclusive"


def test_unresolved_acceptance_cannot_hide_behind_faster_requests():
    req = Request("accepted", Cost("acceptance", 3, 0))
    rows = tuple(Round(str(i), {"draft": Observation(Block(70, b, b, 70))}) for i, b in enumerate((71, 69, 67)))
    group = Group({"draft": req}, 5, rows, frozenset({"draft"}))
    result = _review({"fast": _group("x", 150, 151, 152), "draft": group}, claim=Claim("x", 0.1))
    assert result.decision.benefit == "improved"
    assert result.decision.regression == "inconclusive"
    assert "draft: falling acceptance" in result.investigate
    assert not result.repeat
    assert not result.success

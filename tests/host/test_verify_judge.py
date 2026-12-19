"""Hand-calculated comparisons for the fixed-block judge."""

import math
from dataclasses import replace

import pytest

from tools.verify_judge import (
    Arm,
    Block,
    Calibration,
    Claim,
    Cost,
    Evidence,
    Family,
    HardLimit,
    Ratio,
    block_effect,
    judge,
    t_critical,
)


def test_rate_loss_is_not_time_growth():
    loss = block_effect("throughput", Block(100, 90, 90, 100)).value
    assert loss is not None
    assert loss == pytest.approx(math.log(100 / 90))
    # 90/100 leaves 90% of the rate, but 100/90 takes 11 1/9% more time.
    assert 1 - math.exp(-loss) == pytest.approx(0.10)
    assert math.expm1(loss) == pytest.approx(1 / 9)


def test_both_legs_and_acceptance_counts():
    # Geometric means: sqrt(4*9) / sqrt(1*4) = 3.
    assert block_effect("duration", Block(1, 4, 9, 4)).value == pytest.approx(math.log(3))
    # (80+60)/2 - (0+50)/2 = 45 points. Zero accepts with proposals is a real zero.
    block = Block(Ratio(4, 5), Ratio(0, 8), Ratio(1, 2), Ratio(6, 10))
    assert block_effect("acceptance", block).value == 45


def test_bad_legs_invalidate_whole_block():
    effect = block_effect("throughput", Block(Ratio(2, 0), Ratio(3, None), 0, -1))
    assert effect.value is None
    assert effect.errors == (
        "a1: missing or invalid denominator",
        "b1: missing or invalid denominator",
        "b2: non-positive value",
        "a2: non-positive value",
    )
    for bad in (None, math.nan, math.inf, Ratio(None, 1), 101, -1):
        assert block_effect("acceptance", Block(80, 80, bad, 80)).value is None


# NIST/SEMATECH e-Handbook 1.3.6.7.2, upper critical values, columns 1-alpha.
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
@pytest.mark.parametrize(
    ("df", "alpha", "critical"),
    [(1, 0.05, 6.314), (2, 0.025, 4.303), (5, 0.01, 3.365), (10, 0.005, 3.169), (100, 0.001, 3.174)],
)
def test_published_quantiles(df: int, alpha: float, critical: float):
    assert t_critical(df, alpha) == pytest.approx(critical, abs=0.0005)


def test_cauchy_quantiles():
    # df=1 gives the Cauchy tail 1/2 - atan(t)/pi, including below t=1.
    for alpha in (0.4, 0.25, 0.00001):
        assert t_critical(1, alpha) == pytest.approx(1 / math.tan(math.pi * alpha), rel=1e-12)


def _single(cost: Cost, data: Evidence, claim: Claim | None = None):
    return judge(
        {"cost": cost},
        {"cost": data},
        Family(2),
        claim,
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=(),
        limits={},
    )


def _blocks(a: float, *candidates: float) -> Evidence:
    return Evidence(tuple(Block(a, b, b, a) for b in candidates), validated=True)


def test_bounds_count_blocks_not_legs():
    # Losses 0, 2, 4: mean 2, sample SD 2. Two directions: .05/2, df=2.
    # For df=2, t/sqrt(2+t²) = 1-2p = .95, so t² = 2*.95²/(1-.95²).
    data = Evidence((Block(70, 70, 70, 70), Block(70, 68, 68, 70), Block(70, 66, 66, 70)), True)
    result = _single(Cost("acceptance", 3, 0), data)
    finding = result.findings["cost"]
    assert finding.a == Arm(70, 70, 70)
    assert finding.b == Arm(68, 66, 70)
    assert finding.bounds is not None
    radius = math.sqrt(2 * 0.95**2 / (1 - 0.95**2)) * 2 / math.sqrt(3)
    assert finding.bounds.lower == pytest.approx(2 - radius)
    assert finding.bounds.upper == pytest.approx(2 + radius)
    assert result.regression == "inconclusive"
    assert not result.success


@pytest.mark.parametrize(
    ("count", "data", "reason"),
    [
        (1, Evidence((Block(5, 1, 1, 5),), True), "two blocks"),
        (2, Evidence((Block(5, 1, 1, 5),) * 2, False), "unvalidated"),
        (3, _blocks(5, 1, 2), "expected 3"),
        (2, _blocks(5, 1, 1), "zero observed variance"),
        (3, _blocks(5, 8, 8, 8), "zero observed variance"),
        (2, _blocks(1, 1.04, 1.04 + 1e-10), "near-zero observed variance"),
        (2, Evidence((Block(5, None, 1, 5), Block(5, 1, 1, 5)), True), "b1"),
        (2, Evidence((Block(5, 1, 1, 5),) * 2, True, ("device changed",)), "device changed"),
    ],
)
def test_no_bound_without_valid_fixed_sample(count: int, data: Evidence, reason: str):
    result = _single(Cost("duration", count, 0), data, Claim("cost", 0))
    assert result.findings["cost"].bounds is None
    assert result.regression == "inconclusive"
    assert result.benefit == "inconclusive"
    assert any(reason in line for line in result.reasons)
    assert not result.success


@pytest.mark.parametrize(
    ("data", "calibrated", "se"),
    [
        # Losses 2,2: s²=0. Pooled variance (1*0 + 1*4)/2=2, SE sqrt(2/2)=1.
        (_blocks(75, 73, 73), 4, 1),
        # Losses 1,3: s²=2. Pooled variance (1*2 + 1*6)/2=4, SE sqrt(4/2).
        (_blocks(75, 74, 72), 6, math.sqrt(2)),
    ],
)
def test_pooled_bounds(data: Evidence, calibrated: float, se: float):
    cost = Cost("acceptance", 2, 1, calibration=Calibration(calibrated, 1, "local"))
    result = _single(cost, replace(data, profile="local"))
    bounds = result.findings["cost"].bounds
    assert bounds is not None
    # Both means are 2. With df=1+1=2, t/sqrt(2+t²) = 1-2*.025.
    radius = math.sqrt(2 * 0.95**2 / (1 - 0.95**2)) * se
    assert bounds.lower == pytest.approx(2 - radius)
    assert bounds.upper == pytest.approx(2 + radius)
    assert result.regression == "inconclusive"


def test_quiet_calibration_cannot_narrow_noisier_sample():
    # Losses 1,3: mean 2, SE 1. Retain the df=1 Cauchy radius despite 30 extra df.
    data = replace(_blocks(75, 74, 72), profile="local")
    cost = Cost("acceptance", 2, 1, calibration=Calibration(0.01, 30, "local"))
    bounds = _single(cost, data).findings["cost"].bounds
    assert bounds is not None
    assert bounds.upper == pytest.approx(2 + 1 / math.tan(math.pi * 0.025))


@pytest.mark.parametrize(
    ("calibration", "reason"),
    [
        (Calibration(0, 1, "local"), "invalid calibrated variance"),
        (Calibration(-1, 1, "local"), "invalid calibrated variance"),
        (Calibration(math.nan, 1, "local"), "invalid calibrated variance"),
        (Calibration(math.inf, 1, "local"), "invalid calibrated variance"),
        (Calibration(2, 0, "local"), "invalid calibration degrees of freedom"),
        (Calibration(2, 1, "other"), "missing or mismatched calibration profile"),
    ],
)
def test_invalid_calibration(calibration: Calibration, reason: str):
    data = replace(_blocks(75, 73, 73), profile="local")
    finding = _single(Cost("acceptance", 2, 1, calibration=calibration), data).findings["cost"]
    assert finding.bounds is None
    assert reason in finding.reasons


def test_no_implied_margin_or_gain():
    result = _single(Cost("duration", 2, None), _blocks(10, 1, 2), Claim("cost", None))
    assert result.regression == "inconclusive"
    assert result.benefit == "inconclusive"
    assert result.reasons == ("cost: missing or invalid loss margin", "cost: missing or invalid useful gain")


def test_control_and_no_claim():
    cost = Cost("duration", 2, 0, control=True)
    control = _single(cost, _blocks(10, 10, 10), Claim("cost", 0))
    assert control.benefit == "inconclusive"
    assert control.regression == "inconclusive"
    assert not control.success
    # For 2 blocks, radius = 12.706 * log(91/90)/2 < .071, gain > .094.
    noisy = _single(cost, _blocks(100, 90, 91), Claim("cost", 0.01))
    assert noisy.benefit == "no meaningful gain"
    assert noisy.regression == "clear"
    assert noisy.reasons == ("cost: calibration warning: apparent gain on unchanged control",)
    assert not noisy.success
    fix = _single(Cost("duration", 2, 0), _blocks(100, 90, 91))
    assert fix.benefit == "not claimed"
    assert fix.success
    assert block_effect("duration", Block(3, 10, 3, 10)).value == 0


@pytest.mark.parametrize(("margin", "expected"), [(0.03, "regressed"), (0.04, "inconclusive"), (0.05, "clear")])
def test_control_reports_loss_against_declared_margin(margin: float, expected: str):
    # log(1.04) ~= .03922, SD ~= .00096. df=2 radius ~= 4.303*.00096/sqrt(3) = .00239.
    data = _blocks(100, 103.9, 104, 104.1)
    for control in (True, False):
        result = _single(Cost("duration", 3, margin, control=control), data, Claim("cost", 0))
        assert result.regression == expected
        assert result.benefit == "no meaningful gain"
        assert "cost: useful gain ruled out" in result.reasons
        if expected == "regressed":
            assert "cost: confirmed loss beyond limit" in result.reasons
        elif expected == "inconclusive":
            assert "cost: loss limit unresolved" in result.reasons
        assert not result.success


def test_loss_and_gain_thresholds():
    # Mean loss 1 point, SD .1. Bounds 1 +/- 4.303 * .1/sqrt(3) lie in (.75, 1.25).
    data = _blocks(75, 73.9, 74, 74.1)
    assert _single(Cost("acceptance", 3, 1.25), data).regression == "clear"
    assert _single(Cost("acceptance", 3, 0.75), data).regression == "regressed"
    gain = _blocks(75, 75.9, 76, 76.1)
    assert _single(Cost("acceptance", 3, 0), gain, Claim("cost", 1.25)).benefit == "no meaningful gain"


@pytest.mark.parametrize("limits", [{}, {"long TTFT": HardLimit(None, 101)}])
def test_missing_required_limit(limits: dict[str, HardLimit]):
    result = judge(
        {"cost": Cost("duration", 2, 0)},
        {"cost": _blocks(100, 90, 91)},
        Family(2),
        None,
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=("long TTFT",),
        limits=limits,
    )
    assert result.coverage == "blocked"
    assert result.correctness == "unknown"
    assert result.regression == "inconclusive"
    assert result.reasons == ("long TTFT: unavailable hard limit or observation",)
    assert not result.success


def test_hard_failure_with_one_block():
    result = judge(
        {"long": Cost("duration", 2, 0)},
        {"long": Evidence((Block(100, 102, 102, 100),), False)},
        Family(2),
        None,
        coverage_errors=(),
        gates={},
        required_limits=("long TTFT",),
        limits={"long TTFT": HardLimit(102, 100 * 1.01)},
    )
    assert result.findings["long"].bounds is None
    assert result.correctness == "unknown"
    assert result.regression == "regressed"
    assert not result.success


def test_memory_only_win():
    # df=2, t(.0125) < 6.21. Memory saves at least log(1024/516) minus
    # 6.21 * .008/sqrt(3) > log(1.25). Speed varies by .1%, radius < .004.
    result = judge(
        {"memory": Cost("memory", 3, 0), "speed": Cost("throughput", 3, math.log(1.01))},
        {"memory": _blocks(1024, 508, 512, 516), "speed": _blocks(100, 99.9, 100, 100.1)},
        Family(4),
        Claim("memory", math.log(1.25)),
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=("long TTFT",),
        limits={"long TTFT": HardLimit(101, 100 * 1.01)},
    )
    assert result.success
    assert result.benefit == "improved"
    assert result.regression == "clear"


@pytest.mark.parametrize(("margin", "expected"), [(1, "regressed"), (3, "clear")])
def test_faster_windows_cannot_buy_acceptance(margin: float, expected: str):
    # df=2, t(.0125) < 6.21. Loss 2 +/- 6.21 * .1/sqrt(3) stays between 1 and 3.
    # Window log cost is near -log(2), SD < .021, radius < .076.
    result = judge(
        {"window": Cost("duration", 3, 0), "acceptance": Cost("acceptance", 3, margin)},
        {"window": _blocks(10, 4.9, 5, 5.1), "acceptance": _blocks(75, 72.9, 73, 73.1)},
        Family(4),
        Claim("window", 0.1),
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=(),
        limits={},
    )
    assert result.benefit == "improved"
    assert result.regression == expected
    assert result.findings["acceptance"].regression == expected
    assert result.success == (expected == "clear")


def test_second_dispute_and_missing_case_stay_in_family():
    # Two blocks per cost, losses 0 and 2 points: mean 1, SE 1.
    data = Evidence((Block(80, 80, 80, 80), Block(80, 78, 78, 80)), True)
    plan = {name: Cost("acceptance", 2, 0) for name in ("first", "second", "third")}
    result = judge(
        plan,
        {"first": data, "second": data},
        Family(6),
        Claim("first", 1),
        coverage_errors=(),
        gates={"numerical": "pass"},
        required_limits=(),
        limits={},
    )
    assert result.coverage == "blocked"
    assert result.regression == "inconclusive"
    assert result.benefit == "inconclusive"
    for name in ("first", "second"):
        finding = result.findings[name]
        assert finding.regression == "inconclusive"
        assert finding.bounds is not None
        # Cauchy upper critical value for six declared bounds, including the missing pair.
        assert finding.bounds.upper == pytest.approx(1 + 1 / math.tan(math.pi * 0.05 / 6))
        assert f"review comparison: {name}" in result.actions
    with pytest.raises(ValueError, match="two bounds"):
        judge(plan, {}, Family(4), None, coverage_errors=(), gates={}, required_limits=(), limits={})


def test_independent_failures():
    invalid = Evidence((), False, ("driver changed",), ("different work",), ("record",), ("output differs",))
    result = judge(
        # Decode loss > log(100/91), SD < .012, radius < .044.
        {"decode": Cost("throughput", 3, 0), "kernel": Cost("duration", 2, None)},
        {"decode": _blocks(100, 89, 90, 91), "kernel": invalid},
        Family(4),
        None,
        coverage_errors=("missing encoder",),
        gates={"numerical": "fail", "server": "unknown"},
        required_limits=("long TTFT", "capacity"),
        limits={"long TTFT": HardLimit(102, 100 * 1.01), "capacity": HardLimit(None, 2)},
    )
    assert result.coverage == "blocked"
    assert result.correctness == "fail"
    assert result.regression == "regressed"
    assert result.benefit == "not claimed"
    assert result.findings["kernel"].evidence == invalid
    assert result.reasons == (
        "missing encoder",
        "numerical: fail",
        "server: unknown",
        "decode: confirmed loss beyond limit",
        "kernel: driver changed",
        "kernel: different work",
        "kernel: expected 2 blocks, got 0",
        "kernel: need at least two blocks",
        "kernel: unvalidated block variability or independence",
        "kernel: missing or invalid loss margin",
        "long TTFT: 102 exceeds hard limit 101.0",
        "capacity: unavailable hard limit or observation",
    )
    assert not result.success

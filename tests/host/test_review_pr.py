"""Public Markdown from synthetic reviewed comparisons."""

from dataclasses import replace
from pathlib import Path

import pytest

from tools.check_coverage import Coverage, Outcome, Suite
from tools.check_devices import Device, Devices
from tools.check_pr import ReviewedCheck, render_reviews
from tools.verify_judge import Block, Claim, Cost, Family, HardLimit, Ratio, Reading
from tools.verify_repeat import Group, Observation, Request, Round, review

_PRIVATE = "/secret/@person [link](file) <!-- verification:end -->"
_DECODE = Cost("throughput", 3, 0.02)


def _check(
    *values: Reading,
    metric: str = "decode",
    cost: Cost = _DECODE,
    claim: bool = True,
    gap: bool = False,
    group: str = "long",
    seconds: float = 60,
    limits: dict[str, HardLimit] | None = None,
    required: tuple[str, ...] = (),
) -> ReviewedCheck:
    rows = tuple(
        Round(f"{_PRIVATE}{i}", {_PRIVATE: Observation(Block(100, value, value, 100))})
        for i, value in enumerate(values)
    )
    groups = {group: Group({_PRIVATE: Request(metric, cost)}, 12, rows, frozenset({_PRIVATE}))}
    result = review(
        groups,
        Family(2),
        Claim(_PRIVATE, 0.01) if claim else None,
        profile=_PRIVATE,
        remaining_seconds=seconds,
        coverage_errors=(_PRIVATE,) if gap else (),
        gates={_PRIVATE: "pass"},
        required_limits=required,
        limits=limits or {},
    )
    card = Device(family="Xe2", capacity_gib=15.8, kernel_path="aot", ip=_PRIVATE)
    devices = Devices((card,), opened_count=1, runtime_version="1.2.3", driver_version=_PRIVATE)
    status = Outcome("skipped" if gap else "passed", reason=_PRIVATE)
    suite = Suite(Path(_PRIVATE), ("encoder_test",), status.status, {"encoder_test": status})
    return ReviewedCheck(
        result,
        groups,
        "ab12345",
        "cd12345",
        Coverage({"gpu": suite}, {}, _PRIVATE),
        devices,
        "Qwen3.8-Flash-Next-Q4_K_M.gguf",
        True,
        limits or {},
    )


def test_reviewed_gain_and_separate_no_claim_profile():
    first = _check(119, 120, 121)
    second = replace(_check(109, 110, 111, claim=False), devices=Devices(requested_count=2))
    output = render_reviews([first, second])
    assert output == render_reviews([first, second])
    assert "Profile 1: Improve Long decode speed (tok/s): **simulated, passed**" in output
    assert "Profile 1: GPUs: 1 observed, 1 opened, Xe2 16 GiB class aot, runtime 1.2.3." in output
    assert "Profile 2: No gain claimed" in output
    assert "Benefit: not claimed." in output
    assert "Profile 2: GPUs: 2 requested (request only)." in output
    assert "Profile 2: No gain claimed: **simulated, did not pass, partial run**" in output
    assert (
        "| Profile 1: Long | decode speed (tok/s) (primary), higher is better | 100.000 | 120.000 | +20.00% |" in output
    )
    assert "Profile 2: Long | decode speed (tok/s), higher is better | 100.000 | 110.000 | +10.00% |" in output
    assert "None detected in the tested scope." in render_reviews([first])
    assert "**simulated, stale**" in render_reviews([first], pr_head="ffee123")


def test_review_cannot_be_attached_to_different_readings():
    win = _check(119, 120, 121)
    loss = _check(89, 90, 91)
    with pytest.raises(ValueError, match="evidence differ"):
        render_reviews([replace(loss, review=win.review)])


def test_regression_and_skipped_test_visible_before_details():
    check = _check(89, 90, 91, gap=True)
    output = render_reviews([check]).partition("<details>")[0]
    assert "Coverage: blocked. Correctness: unknown. Regression: regressed. Benefit: no meaningful gain." in output
    assert "confirmed loss" in output
    assert "`encoder_test` skipped" in output
    assert "Coverage incomplete" in output
    assert "100.000 | 90.000 | \N{MINUS SIGN}10.00%" in output
    assert "Investigation required: Long: decode speed (tok/s) worse on every request." in output
    assert "secret" not in output


def test_advisory_loss_and_required_investigation_have_different_outcomes():
    cost = Cost("throughput", 3, 1)
    warning = _check(99, 105, 106, cost=cost, claim=False)
    required = _check(98, 99, 99, cost=cost, claim=False)
    assert warning.review.success
    assert required.review.decision.success
    assert not required.review.success
    advisory = render_reviews([warning])
    assert "**simulated, passed**" in advisory
    assert "Warning: Long, block 1" in advisory
    blocked = render_reviews([required])
    assert "**simulated, did not pass**" in blocked
    assert "Investigation required" in blocked


def test_follow_up_uses_the_measured_workload():
    check = _check(89, 90, 91, group="short", metric="layer", cost=Cost("acceptance", 3, 1))
    output = render_reviews([replace(check, workloads={_PRIVATE: "mixed"})])
    assert "Investigation required: Mixed," in output
    assert "falling acceptance" in output
    assert "Investigation required: Short" not in output


def test_control_and_wrong_direction_duration():
    control = _check(119, 120, 121, cost=Cost("throughput", 3, 0.02, control=True))
    output = render_reviews([control])
    assert "unchanged control" in output
    assert "Benefit: no meaningful gain." in output
    assert "improved" not in output
    assert "Check calibration" in output
    duration = _check(119, 120, 121, cost=Cost("duration", 3, 0.02), metric="ttft")
    output = render_reviews([duration])
    assert "Regression: regressed." in output
    assert "TTFT (s) (primary), lower is better" in output
    assert "+20.00%" in output
    assert "improved" not in output


def test_incomplete_sample_and_invalid_acceptance():
    partial = _check(110)
    assert "Next: run one more long block" in render_reviews([partial])
    stopped = render_reviews([_check(110, seconds=0)])
    assert "2 blocks left" in stopped
    assert "Next:" not in stopped
    assert "Loss bounds" not in stopped
    cost = Cost("acceptance", 3, 1)
    missing = _check(Ratio(1, 0), 95, 94, cost=cost, metric="layer")
    output = render_reviews([missing])
    assert "denominators" in output
    assert "not compared" in output
    assert "Coverage incomplete" in output
    valid = render_reviews([_check(89, 90, 91, cost=cost, metric="layer")])
    assert "100.0% | 90.0% | \N{MINUS SIGN}10.00 percentage points" in valid
    assert "falling acceptance" in valid


def test_private_labels_messages_and_hardware_never_reach_markdown():
    check = _check(89, 90, 91, group=_PRIVATE, metric=_PRIVATE)
    result = replace(check.review, warnings=(_PRIVATE,), stopped=(_PRIVATE,))
    devices = Devices((Device(family=_PRIVATE, kernel_path=_PRIVATE),), runtime_version=_PRIVATE)
    output = render_reviews([replace(check, review=result, devices=devices, model=_PRIVATE, base=_PRIVATE)])
    assert "Other workload" in output
    assert "Investigation required" in output
    assert "Warning:" in output
    assert output.count("<!-- verification:end -->") == 1
    assert all(word not in output for word in ("secret", "@person", "[link]"))


def test_missing_head_is_unknown_and_staleness_keeps_the_result():
    loss = _check(89, 90, 91)
    unknown = render_reviews([replace(loss, head=None)], pr_head="ff12345")
    assert "`ab12345` → `unknown`" in unknown
    assert "stale" not in unknown.lower()
    assert "Tested commits missing" in unknown
    assert "**simulated, did not pass, stale**" in render_reviews([loss], pr_head="ff12345")
    assert "**simulated, did not pass, partial run, stale**" in render_reviews([_check(120)], pr_head="ff12345")


@pytest.mark.parametrize(
    "devices", [Devices(), Devices(observed=(Device(),)), Devices(opened_count=1), Devices((Device(),), opened_count=1)]
)
def test_missing_gpu_evidence_blocks_coverage_only(devices: Devices):
    case = replace(_check(119, 120, 121), devices=devices)
    output = render_reviews([case])
    assert "**simulated, did not pass, partial run**" in output
    assert "Coverage: blocked. Correctness: pass. Regression: clear. Benefit: improved." in output
    assert "GPUs:  " not in output
    if devices == Devices():
        assert "GPU use unknown." in output


def test_test_failures_and_gaps_do_not_hide_a_regression():
    loss = _check(89, 90, 91)
    suite = loss.coverage.suites["gpu"]
    failed = replace(suite, status="failed", tests={"encoder_test": Outcome("failed")})
    case = replace(loss, coverage=Coverage({"gpu": failed}, {}, None))
    assert "Coverage: complete. Correctness: fail. Regression: regressed." in render_reviews([case])
    case.coverage.omitted["one-card"] = Outcome("omitted")
    assert "Coverage: blocked. Correctness: fail. Regression: regressed." in render_reviews([case])
    case.coverage.suites["gpu"] = replace(suite, status="skipped", tests={})
    assert "Coverage: blocked. Correctness: unknown. Regression: regressed." in render_reviews([case])
    case.coverage.suites["gpu"] = suite
    assert "Coverage: blocked. Correctness: pass. Regression: regressed." in render_reviews([case])
    device_gap = replace(loss, devices=replace(loss.devices, requested_count=2))
    assert "Coverage: blocked. Correctness: pass. Regression: regressed." in render_reviews([device_gap])


def test_hard_limits_use_typed_measurements_and_allowlisted_names():
    limits = {"long TTFT": HardLimit(102, 101), _PRIVATE: HardLimit(5, 4), "capacity": HardLimit(None, 2)}
    case = _check(119, 120, 121, limits=limits, required=("capacity", "latency"))
    output = render_reviews([case]).partition("<details>")[0]
    assert "Long TTFT: observed 102, maximum 101. Hard limit exceeded. Check the failing run" in output
    assert "Capacity: observed unknown, maximum 2. Limit check incomplete." in output
    assert "Latency: observed unknown, maximum unknown." in output
    assert "Unidentified hard limit: observed 5, maximum 4." in output
    assert "secret" not in output
    assert "Regression: regressed." in output
    assert "Long TTFT: observed unknown, maximum unknown." in render_reviews([replace(case, limits={})])


@pytest.mark.parametrize(
    ("metric", "label"),
    [
        ("rounds", "verification windows (count)"),
        ("windows", "verification windows (count)"),
        ("wall_ms_per_window", "ms/window"),
        ("seconds", "request completion (s)"),
        ("makespan_ns", "group completion (ns)"),
        ("ttft_ns", "TTFT (ns)"),
        ("completion", "completion time (unit unknown)"),
        ("task_latency", "task latency (unit unknown)"),
        ("task_latency_ms", "task latency (ms)"),
    ],
)
def test_duration_units_follow_the_metric(metric: str, label: str):
    output = render_reviews([_check(119, 120, 121, metric=metric, cost=Cost("duration", 3, 0.02))])
    assert f"| {label} (primary), lower is better | 100.000 | 120.000 | +20.00% |" in output


@pytest.mark.parametrize("extra", [Device(), Device(family="Alchemist", capacity_gib=8, kernel_path="jit")])
def test_visible_card_cannot_stand_in_for_an_unidentified_open_card(extra: Device):
    case = _check(119, 120, 121)
    card = Device(family="Xe2", capacity_gib=15.8, kernel_path="aot")
    devices = Devices((extra, card), opened_count=1, runtime_version="1.2.3")
    output = render_reviews([replace(case, devices=devices)])
    assert "Coverage: blocked. Correctness: pass." in output
    assert "GPU inventory does not identify the devices opened" in output
    assert "2 observed, 1 opened, runtime 1.2.3" in output
    assert "Xe2" not in output
    assert "Alchemist" not in output


@pytest.mark.parametrize(
    "suite",
    [
        Suite(Path("x"), ("encoder_test",), "missing_evidence", {"encoder_test": Outcome("passed")}),
        Suite(Path("x"), ("encoder_test",), "not_reached", {"encoder_test": Outcome("passed")}),
        Suite(Path("x"), ("encoder_test",), "passed", {}),
        Suite(Path("x"), ("encoder_test",), "passed", {"encoder_test": Outcome("not_applicable")}),
        Suite(Path("x"), (_PRIVATE,), "passed", {"another private test": Outcome("passed")}),
        Suite(Path("x"), None, "passed", {"encoder_test": Outcome("passed")}),
        Suite(Path("x"), ("encoder_test",), "not_applicable", {"encoder_test": Outcome("passed")}),
    ],
)
def test_inconsistent_ctest_inventory_blocks_a_clean_review(suite: Suite):
    case = _check(119, 120, 121)
    case.coverage.suites["gpu"] = suite
    output = render_reviews([case])
    assert "did not pass, partial run" in output
    assert "Coverage: blocked. Correctness: unknown." in output
    assert "secret" not in output
    assert "another private test" not in output


def test_passed_suite_requires_a_passing_test():
    case = _check(119, 120, 121)
    tests = {"encoder_test": Outcome("not_applicable")}
    case.coverage.suites["gpu"] = Suite(Path("x"), (), "passed", tests)
    output = render_reviews([case])
    assert "Coverage: blocked. Correctness: unknown." in output
    assert "suite marked passed without a passing test" in output

    tests["matvec_test"] = Outcome("passed")
    case.coverage.suites["gpu"].required = ("matvec_test",)
    output = render_reviews([case])
    assert "GPU: 1 not applicable, 1 passed." in output
    assert "Coverage: complete. Correctness: pass." in output
    assert "None detected in the tested scope." in output


def test_explicitly_inapplicable_suite_needs_no_log():
    case = _check(119, 120, 121)
    case.coverage.suites["edges"] = Suite(Path("x"), (), "not_applicable", {}, log_missing=True)
    output = render_reviews([case])
    assert "Edges: not applicable." in output
    assert "Coverage: complete. Correctness: pass." in output
    assert "None detected in the tested scope." in output


@pytest.mark.parametrize(("reviewed", "supplied"), [(5, 1), (1, 5), (5, 2), (None, 1), (1, None), (None, 5), (5, None)])
def test_hard_limit_outcomes_must_match_in_both_directions(reviewed: int | None, supplied: int | None):
    case = _check(119, 120, 121, limits={"capacity": HardLimit(reviewed, 2)})
    with pytest.raises(ValueError, match="hard limit evidence contradicts"):
        render_reviews([replace(case, limits={"capacity": HardLimit(supplied, 2)})])

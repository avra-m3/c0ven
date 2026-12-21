"""Offline budgets with synthetic durations and a manually advanced lock clock."""

from dataclasses import replace

import pytest

from tools.verify_budget import Case, Final, History, Leg, Profile, Setup, groups, plan

PROFILE = Profile("host", ("left", "right"), "driver", "runtime", "mask", "peer", "recipe")
SERVED = Setup("deployed", "empty", "short")
PAIR = Setup("numeric", "empty", "none", "AB")
SINGLE = Setup("capacity", "empty", "none", "B")
EDIT = Case("edit", SERVED, True, "draft acceptance", share=True)
TOOL = Case("tool", SERVED, True, "tool schema", share=True)
KL = Case("kl", PAIR, True, "rounding")
EDGE = Case("edge", SINGLE, False, "extra boundary")
A = Leg(2, 1, 3, 4)
B = Leg(3, 1, 2, 8)
HISTORY = History(
    PROFILE,
    {"A": 13, "B": 17},
    {
        (SERVED, ("edit", "tool"), "A"): A,
        (SERVED, ("edit", "tool"), "B"): B,
        (PAIR, ("kl",), "A"): Leg(0, 0, 0, 11),
        (PAIR, ("kl",), "B"): Leg(0, 0, 0, 13),
        (SINGLE, ("edge",), "B"): Leg(4, 0, 0, 5),
    },
)


def test_fresh_legs_shared_builds_and_exact_fit():
    budget = plan((EDIT, TOOL, KL, EDGE), PROFILE, HISTORY, target=111, cap=111)
    quick, numeric, boundary = budget.blocks
    assert quick.cases == (EDIT, TOOL)
    assert quick.legs == (A, B, B, A)
    assert quick.builds == (("A", 13), ("B", 17))
    assert numeric.builds == boundary.builds == ()
    # Two builds and two independent legs per arm: 30 + 10 + 14 + 14 + 10.
    assert [b.seconds for b in budget.blocks] == [78, 24, 9]
    assert [b.cumulative for b in budget.blocks] == [78, 102, 111]
    assert budget.overrun == budget.remaining == 0
    assert not budget.uncovered


def test_optional_work_cannot_displace_required_work_or_consume_its_build():
    cases = (EDGE, EDIT, TOOL, KL)
    budget = plan(cases, PROFILE, HISTORY, target=100)
    assert budget.overrun == 2
    assert budget.uncovered == (EDGE,)
    assert budget.remaining == 9
    assert [b.cumulative for b in budget.blocks] == [0, 78, 102]
    limited = plan(cases, PROFILE, HISTORY, target=120, cap=110)
    assert limited.uncovered == (EDGE,)
    assert limited.blocks[0].seconds == 26
    assert limited.blocks[1].seconds == 78
    full = plan(cases, PROFILE, HISTORY, target=111)
    assert [b.seconds for b in full.blocks] == [26, 61, 24]


def test_cap_never_splits_a_block_or_counts_a_build_twice():
    budget = plan((EDIT, TOOL, KL, EDGE), PROFILE, HISTORY, target=120, cap=77)
    assert budget.uncovered == (EDIT, TOOL, KL, EDGE)
    assert budget.remaining == 111
    assert budget.blocks[0].deferred == "hard cap"
    assert budget.blocks[1].deferred == "not reached after mandatory block"
    assert [b.cumulative for b in budget.blocks] == [0, 0, 0]


def test_zero_cost_block_fits_at_the_cap_only_with_a_verified_build():
    case = replace(EDGE, mandatory=True)
    history = History(PROFILE, {"B": 20}, {(SINGLE, ("edge",), "B"): Leg(0, 0, 0, 0)})
    budget = plan((case,), PROFILE, history, target=30, elapsed=20, cap=20, built=frozenset({"B"}))
    assert not budget.uncovered
    assert budget.blocks[0].seconds == 0
    assert budget.blocks[0].cumulative == 20
    assert plan((case,), PROFILE, history, target=30, elapsed=20, cap=20).uncovered == (case,)


def test_resume_charges_actual_elapsed_time_even_after_an_interruption():
    elapsed = 83  # First block finished later than estimated.
    resumed = plan((KL, EDGE), PROFILE, HISTORY, target=120, cap=107, elapsed=elapsed, built=frozenset({"A", "B"}))
    assert resumed.blocks[0].seconds == 24
    assert resumed.blocks[0].cumulative == 107
    assert resumed.uncovered == (EDGE,)
    elapsed += 24
    exhausted = plan((KL,), PROFILE, HISTORY, target=120, cap=107, elapsed=elapsed, built=frozenset({"A", "B"}))
    assert exhausted.uncovered == (KL,)
    assert exhausted.remaining == 24
    assert exhausted.overrun == 11


@pytest.mark.parametrize(
    "profile",
    [
        None,
        replace(PROFILE, host="other"),
        replace(PROFILE, devices=("right", "left")),
        replace(PROFILE, devices=("right",)),
        replace(PROFILE, driver="updated"),
        replace(PROFILE, runtime="updated"),
        replace(PROFILE, transport="staged"),
        replace(PROFILE, affinity="other"),
        replace(PROFILE, build="other"),
    ],
)
def test_foreign_or_pending_profile_has_no_known_costs(profile: Profile | None):
    budget = plan((EDIT, TOOL, EDGE), profile, HISTORY, target=120)
    assert budget.overrun is None
    assert budget.blocks[0].builds == (("A", None), ("B", None))
    assert budget.blocks[0].legs == (None,) * 4
    assert budget.blocks[0].cumulative is None
    assert budget.uncovered == (EDGE,)
    assert budget.remaining is None


@pytest.mark.parametrize(
    "setup",
    [
        replace(SERVED, config="deterministic"),
        replace(SERVED, seed="populated"),
        replace(SERVED, warmup="long"),
        replace(SERVED, arms="B"),
    ],
)
def test_changed_setup_breaks_group_and_invalidates_history(setup: Setup):
    changed = replace(TOOL, setup=setup)
    assert groups((EDIT, changed)) == ((EDIT,), (changed,))
    cases = (replace(EDIT, setup=setup), changed)
    assert plan(cases, PROFILE, HISTORY, target=120).blocks[0].seconds is None


def test_cold_boundary_and_order_are_preserved():
    cold = replace(EDIT, workload="cold", share=False)
    optional = replace(TOOL, workload="extra", mandatory=False)
    assert groups((EDIT, cold, TOOL, optional)) == ((EDIT,), (cold,), (TOOL,), (optional,))
    for cases in ((TOOL, EDIT), (EDIT,), (EDIT, replace(TOOL, workload="tool-v2"))):
        budget = plan(cases, PROFILE, HISTORY, target=120, cap=200)
        assert budget.uncovered == cases
        assert budget.blocks[0].deferred == "unknown cost under hard cap"
        assert budget.remaining is None


def test_missing_phase_is_not_zero_and_unknown_totals_propagate():
    partial = replace(HISTORY, legs={**HISTORY.legs, (SERVED, ("edit", "tool"), "A"): replace(A, settle=None)})
    budget = plan((EDIT, TOOL, KL), PROFILE, partial, target=120)
    assert not budget.uncovered
    assert budget.blocks[0].seconds is None
    assert budget.blocks[1].seconds == 24
    assert budget.blocks[1].cumulative is None
    assert plan((EDGE,), PROFILE, None, target=120).uncovered == (EDGE,)


def test_missing_build_is_unknown_unless_already_verified():
    partial = replace(HISTORY, builds={"B": 17})
    budget = plan((KL,), PROFILE, partial, target=50, cap=50)
    assert budget.uncovered == (KL,)
    assert budget.remaining is None
    resumed = plan((KL,), PROFILE, partial, target=50, cap=50, built=frozenset({"A"}))
    assert not resumed.uncovered
    assert resumed.blocks[0].seconds == 41


def test_final_tests_are_the_last_required_work():
    history = replace(HISTORY, final=20)
    budget = plan((EDIT, TOOL, KL, EDGE), PROFILE, history, target=122, final=True)
    assert budget.uncovered == (EDGE,)
    assert budget.final == Final(20, 122, None)
    assert budget.overrun == 0
    assert plan((EDIT, TOOL, KL, EDGE), PROFILE, history, target=131, final=True).final == Final(20, 131, None)
    exact = plan((EDIT, TOOL), PROFILE, history, target=98, cap=98, final=True)
    assert exact.final == Final(20, 98, None)
    late = plan((EDIT, TOOL), PROFILE, history, target=98, cap=97, final=True)
    assert late.final == Final(20, 78, "hard cap")
    assert late.remaining == 20
    assert not late.uncovered
    stopped = plan((EDIT, TOOL), PROFILE, history, target=98, cap=77, final=True)
    assert stopped.final == Final(20, 0, "not reached after mandatory block")
    assert stopped.remaining == 98
    unknown = plan((EDIT, TOOL), PROFILE, HISTORY, target=98, cap=1000, final=True)
    assert unknown.final == Final(None, 78, "unknown cost under hard cap")
    assert unknown.remaining is None
    assert plan((EDIT, TOOL), PROFILE, HISTORY, target=98, final=True).final == Final(None, None, None)


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), float("inf")])
def test_invalid_duration_cannot_buy_coverage(seconds: float):
    with pytest.raises(ValueError, match="seconds"):
        plan((KL,), PROFILE, HISTORY, target=120, elapsed=seconds)
    with pytest.raises(ValueError, match="seconds"):
        plan((KL,), PROFILE, replace(HISTORY, builds={"A": seconds}), target=120)


def test_incomplete_identity_and_ambiguous_work_are_rejected():
    with pytest.raises(ValueError, match="profile"):
        replace(PROFILE, devices=("left", "left"))
    with pytest.raises(ValueError, match="profile"):
        replace(PROFILE, driver="")
    with pytest.raises(ValueError, match="unique"):
        groups((EDIT, EDIT))
    with pytest.raises(ValueError, match="reason"):
        groups((replace(EDIT, reason=""),))

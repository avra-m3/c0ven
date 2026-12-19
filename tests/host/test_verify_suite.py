"""Synthetic flags test the selector independently of the statistical decision rules."""

from dataclasses import replace

import pytest

from tools.verify_suite import Case, Evidence, Flag, Setup, Target, select

DECODE = Target("slow", "decode", "loss")
ACCEPT = Target("better", "accept", "gain")
CONTROL = Target("same", "decode", "clear")
METRICS = frozenset({"decode", "accept"})
BOUNDARY = Case("limit", "loaded", 30, frozenset({"capacity"}), required=True)
OLD = Case("old", "cold", 40, METRICS, frozenset({"edit"}))
SHORT = Case("short", "loaded", 2, METRICS)
EDIT = Case("edit", "loaded", 9, METRICS, frozenset({"edit"}))
SETUPS = {"loaded": Setup(21, 4), "cold": Setup(50, 8)}
CLASSES = frozenset({"edit"})
TRAIN = Evidence(
    (DECODE, ACCEPT, CONTROL),
    frozenset({"repo-a"}),
    {
        ("old", "slow", "decode"): Flag("loss", "a"),
        ("old", "better", "accept"): Flag("gain", "b"),
        ("old", "same", "decode"): Flag("clear", "c"),
        ("short", "slow", "decode"): Flag("loss", "d"),
        ("short", "same", "decode"): Flag("clear", "e"),
        ("edit", "slow", "decode"): Flag("loss", "f"),
        ("edit", "better", "accept"): Flag("gain", "g"),
        ("edit", "same", "decode"): Flag("clear", "h"),
    },
)
UNSEEN = Evidence(
    (Target("stall", "decode", "loss"),),
    frozenset({"repo-b"}),
    {("old", "stall", "decode"): Flag("loss", "i"), ("edit", "stall", "decode"): Flag("clear", "j")},
)


def test_load_cost_and_reverse_pruning():
    # At 1/2, short beats edit's 3/9. Edit then adds the gain and class and makes short redundant.
    cold = replace(OLD, seconds=1)
    plan = select((BOUNDARY, cold, SHORT, EDIT), SETUPS, ("limit", "old"), CLASSES, TRAIN)
    assert plan.proposed == (BOUNDARY, EDIT)
    assert len(plan.table) == 12
    assert [c.outcome for c in plan.table[:3]] == ["unknown"] * 3
    assert plan.before.minutes == 102 / 60
    assert plan.before.processes == 12
    assert plan.after.minutes == 1
    assert plan.after.first_loss_seconds == 60
    assert plan.after.processes == 4
    assert plan.after.detected == {DECODE, ACCEPT}
    assert not plan.after.missing_classes
    assert not plan.after.unresolved


def test_unseen_miss_retains_original_without_refitting():
    plan = select((BOUNDARY, OLD, SHORT, EDIT), SETUPS, ("limit", "old"), CLASSES, TRAIN)
    failed = plan.validate(UNSEEN)
    assert failed.before.detected == failed.after.missed == set(UNSEEN.targets)
    assert failed.retain == (BOUNDARY, OLD)
    assert failed.blockers == (
        "missing clear control for edit: accept",
        "held-out gaps or false flags",
        "held-out routine classes lack evidence",
    )
    assert plan.proposed == (BOUNDARY, EDIT)
    assert plan.validate(replace(UNSEEN, flags={})).after.unresolved == set(UNSEEN.targets)
    with pytest.raises(ValueError, match="overlaps"):
        plan.validate(replace(UNSEEN, repositories=TRAIN.repositories))
    with pytest.raises(ValueError, match="overlaps"):
        plan.validate(replace(UNSEEN, targets=(Target("slow", "accept", "gain"),)))


def test_validated_on_disjoint_evidence():
    plan = select((BOUNDARY, OLD, SHORT, EDIT), SETUPS, ("limit", "old"), CLASSES, TRAIN)
    other = Evidence(
        (Target("drop", "accept", "loss"),), frozenset({"repo-c"}), {("edit", "drop", "accept"): Flag("loss", "k")}
    )
    unsupported = plan.validate(other)
    assert unsupported.blockers == ("missing clear control for edit: accept",)
    assert unsupported.retain == plan.original
    control = Target("stable", "accept", "clear")
    result = plan.validate(
        replace(
            other,
            targets=(*other.targets, control),
            flags={**other.flags, ("edit", "stable", "accept"): Flag("clear", "l")},
        )
    )
    assert not result.blockers
    assert result.retain == (BOUNDARY, EDIT)
    assert result.before.unresolved == {*other.targets, control}
    assert result.after.detected == set(other.targets)


def test_untested_routine_case_cannot_borrow_boundary_detection():
    plan = select((BOUNDARY, OLD, SHORT, EDIT), SETUPS, ("limit", "old"), CLASSES, TRAIN)
    other = Evidence(
        (Target("overflow", "capacity", "loss"),),
        frozenset({"repo-c"}),
        {("limit", "overflow", "capacity"): Flag("loss", "k")},
    )
    result = plan.validate(other)
    assert result.blockers == (
        "missing clear control for edit: accept",
        "missing clear control for limit: capacity",
        "held-out routine classes lack evidence",
    )
    assert result.retain == plan.original


def test_wrong_way_false_control_and_noisy_control():
    flags = dict(TRAIN.flags)
    flags["short", "same", "decode"] = Flag("gain", "bad")
    flags["edit", "better", "accept"] = Flag("loss", "wrong")
    flags["edit", "same", "decode"] = Flag("inconclusive", "noise")
    plan = select(
        (BOUNDARY, OLD, SHORT, EDIT), SETUPS, ("limit", "short", "edit"), CLASSES, replace(TRAIN, flags=flags)
    )
    assert [c.case for c in plan.before.false_flags] == [SHORT]
    assert plan.before.unresolved == {CONTROL}
    assert plan.before.missed == {ACCEPT}
    assert plan.proposed == (BOUNDARY, OLD)
    assert not plan.after.false_flags


def test_unknown_cost_and_missing_detections_are_not_free_wins():
    mandatory = replace(BOUNDARY, seconds=None)
    setups = {**SETUPS, "cold": Setup(None, None)}
    pool = (mandatory, OLD, SHORT, replace(EDIT, seconds=None))
    plan = select(pool, setups, ("limit", "old"), CLASSES, TRAIN)
    assert plan.proposed == (mandatory, SHORT)
    assert plan.after.minutes is plan.after.first_loss_seconds is plan.before.processes is None
    assert plan.after.unresolved == {ACCEPT}
    assert plan.after.missing_classes == {"edit"}
    assert "selection gaps or false flags" in plan.validate(UNSEEN).blockers


def test_required_false_flag_cannot_be_pruned():
    required = replace(SHORT, required=True)
    flags = {**TRAIN.flags, ("short", "same", "decode"): Flag("loss", "false")}
    plan = select((OLD, required, EDIT), SETUPS, ("short", "old"), CLASSES, replace(TRAIN, flags=flags))
    assert required in plan.proposed
    assert [c.case for c in plan.after.false_flags] == [required]
    assert "selection gaps or false flags" in plan.validate(UNSEEN).blockers


def test_reject_ambiguous_or_out_of_scope_inputs():
    pool = (BOUNDARY, OLD, SHORT, EDIT)
    with pytest.raises(ValueError, match="original"):
        select(pool, SETUPS, ("old",), CLASSES, TRAIN)
    with pytest.raises(ValueError, match="duplicate target"):
        select(pool, SETUPS, ("limit",), CLASSES, replace(TRAIN, targets=(DECODE, DECODE)))
    with pytest.raises(ValueError, match="unmatched"):
        select(pool, SETUPS, ("limit",), CLASSES, replace(TRAIN, targets=(DECODE,)))
    with pytest.raises(ValueError, match="case time"):
        replace(EDIT, seconds=float("nan"))


def test_required_case_needs_its_own_unseen_detection():
    limit = replace(BOUNDARY, protects=frozenset({"decode", "capacity"}))
    train = Evidence(
        (DECODE, CONTROL),
        frozenset(),
        {
            ("limit", "slow", "decode"): Flag("loss", "a"),
            ("limit", "same", "decode"): Flag("clear", "b"),
        },
    )
    plan = select((limit, SHORT), SETUPS, ("limit", "short"), frozenset(), train)
    assert plan.proposed == (limit,)
    assert plan.after.detected == {DECODE}
    loss = Target("fresh", "decode", "loss")
    held = Evidence((loss,), frozenset(), {("short", "fresh", "decode"): Flag("loss", "c")})
    result = plan.validate(held)
    assert result.before.detected == result.after.unresolved == {loss}
    assert not result.after.detected
    assert result.retain == plan.original
    confirmed = plan.validate(replace(held, flags={("limit", "fresh", "decode"): Flag("loss", "d")}))
    assert confirmed.after.detected == {loss}
    assert not confirmed.blockers


def test_dropped_control_and_unprotected_loss_stay_visible():
    train = Evidence(
        (DECODE, CONTROL),
        frozenset(),
        {
            ("short", "slow", "decode"): Flag("loss", "a"),
            ("edit", "same", "decode"): Flag("clear", "b"),
        },
    )
    plan = select((SHORT, EDIT), SETUPS, ("short", "edit"), frozenset(), train)
    assert plan.proposed == (SHORT,)
    assert plan.after.unresolved == {CONTROL}
    unseen = Evidence((Target("new", "decode", "loss"),), frozenset(), {("short", "new", "decode"): Flag("loss", "c")})
    result = plan.validate(unseen)
    assert "selection gaps or false flags" in result.blockers
    assert result.retain == plan.original
    rare = Target("overflow", "capacity", "loss")
    missing = replace(
        train, targets=(*train.targets, rare), flags={**train.flags, ("short", "same", "decode"): Flag("clear", "d")}
    )
    plan = select((SHORT, EDIT), SETUPS, ("short", "edit"), frozenset(), missing)
    assert plan.after.unresolved == {rare}
    assert plan.validate(unseen).retain == plan.original


def test_columns_are_unique_per_incident_and_metric():
    other = Target("slow", "accept", "clear")
    train = Evidence(
        (DECODE, other),
        frozenset(),
        {
            ("short", "slow", "decode"): Flag("loss", "a"),
            ("short", "slow", "accept"): Flag("clear", "a"),
        },
    )
    assert [c.outcome for c in train.table((SHORT,))] == ["detected", "clear"]
    with pytest.raises(ValueError, match="duplicate target"):
        replace(train, targets=(DECODE, replace(DECODE, expected="clear"))).table((SHORT,))


def test_first_loss_follows_execution_order_even_across_shared_setups():
    long = replace(SHORT, name="long", seconds=640, required=True)
    quick = replace(SHORT, name="quick", seconds=300, required=True)
    cold = replace(OLD, required=True)
    train = Evidence((DECODE,), frozenset(), {("long", "slow", "decode"): Flag("loss", "a")})
    pool = (quick, long, cold)
    original = ("long", "quick", "old")
    default = select(pool, SETUPS, original, frozenset(), train)
    assert default.before.first_loss_seconds == default.after.first_loss_seconds == 661
    plan = select(pool, SETUPS, original, frozenset(), train, planned_order=("quick", "old", "long"))
    assert plan.before.first_loss_seconds == 661
    assert plan.after.first_loss_seconds == 1051  # 21 + 300 + 50 + 40 + 640
    assert plan.after.processes == 12
    with pytest.raises(ValueError, match="planned order"):
        select(pool, SETUPS, original, frozenset(), train, planned_order=("quick", "quick", "old"))


@pytest.mark.parametrize("noisy", [False, True])
def test_prefer_supported_detection_before_cost(noisy: bool):
    cheap = replace(SHORT, seconds=10)
    supported = replace(EDIT, seconds=12)
    flags = {
        ("short", "slow", "decode"): Flag("loss", "a"),
        ("edit", "slow", "decode"): Flag("loss", "b"),
        ("edit", "same", "decode"): Flag("clear", "c"),
    }
    if noisy:
        flags["short", "same", "decode"] = Flag("inconclusive", "d")
    train = Evidence((DECODE, CONTROL), frozenset({"repo-a"}), flags)
    plan = select((cheap, supported), SETUPS, ("edit",), frozenset(), train)
    assert plan.proposed == (supported,)
    assert plan.after.first_loss_seconds == 33
    held = replace(UNSEEN, flags={("edit", "stall", "decode"): Flag("loss", "e")})
    assert not plan.validate(held).blockers
    assert plan.validate(replace(held, repositories=frozenset())).blockers == ("missing repository split",)


def test_unmeasured_class_does_not_displace_evidenced_case():
    required = replace(SHORT, required=True)
    empty = replace(OLD, setup="loaded", seconds=5, protects=frozenset({"other"}))
    measured = replace(EDIT, seconds=8)
    train = Evidence(
        (DECODE, CONTROL),
        TRAIN.repositories,
        {key: value for key, value in TRAIN.flags.items() if key[0] != "old" and key[2] == "decode"},
    )
    plan = select((required, empty, measured), SETUPS, ("short", "old"), CLASSES, train)
    assert plan.before.missing_classes == {"edit"}
    assert plan.proposed == (required, measured)
    assert not plan.after.missing_classes
    held = replace(UNSEEN, flags={("short", "stall", "decode"): Flag("loss", "h")})
    result = plan.validate(held)
    assert result.after.missing_classes == {"edit"}
    assert result.retain == plan.original
    assert not plan.validate(replace(held, flags={("edit", "stall", "decode"): Flag("loss", "i")})).blockers


@pytest.mark.parametrize("opposite", [False, True])
def test_opposing_flag_survives_another_cases_detection(opposite: bool):
    decode_only = replace(SHORT, protects=frozenset({"decode"}))
    second = Target("drop", "accept", "loss")
    direction = "gain" if opposite else "clear"
    train = Evidence(
        (DECODE, CONTROL, second, Target("stable", "accept", "clear")),
        TRAIN.repositories,
        {
            ("short", "slow", "decode"): Flag("loss", "a"),
            ("short", "same", "decode"): Flag("clear", "b"),
            ("edit", "slow", "decode"): Flag(direction, "c"),
            ("edit", "same", "decode"): Flag("clear", "d"),
            ("edit", "drop", "accept"): Flag("loss", "e"),
            ("edit", "stable", "accept"): Flag("clear", "f"),
        },
    )
    held = Evidence(
        (*UNSEEN.targets, replace(second, incident="new")),
        UNSEEN.repositories,
        {
            ("short", "stall", "decode"): Flag("loss", "g"),
            ("edit", "stall", "decode"): Flag(direction, "h"),
            ("edit", "new", "accept"): Flag("loss", "i"),
        },
    )
    plan = select((decode_only, EDIT), SETUPS, ("short",), frozenset(), train)
    result = plan.validate(held)
    assert plan.proposed == (decode_only, EDIT)
    assert result.after.detected == set(held.targets)
    assert not result.after.missed
    if opposite:
        assert result.blockers == ("selection wrong-direction flags", "held-out wrong-direction flags")
        assert [c.flag for c in plan.after.wrong_direction] == [Flag("gain", "c")]
        assert [(c.case, c.flag) for c in result.after.wrong_direction] == [(EDIT, Flag("gain", "h"))]
        assert result.retain == plan.original
    else:
        assert not result.blockers
        assert not result.after.wrong_direction

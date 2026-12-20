"""Controlled tape and checkpoint experiment checks, all offline."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tools.verify_tape import (
    REUSE_FOR_ACCEPTANCE,
    CostProfile,
    Identity,
    ReuseReport,
    RunEvidence,
    Score,
    Step,
    compare_runs,
    evaluate_experiment,
    identity_differences,
    measured_break_even,
    record_tape,
    validate_restore,
)

IDENTITY = Identity("B", "bin", "model", "tok", "prefix", "settings", ("Xe2:0", "Xe2:1"))
PREFIX = 100
TAIL = 3


def _step(position: int, token: int, logit: float, drafts: tuple[int, ...] = ()) -> Step:
    return Step(position, token, (Score(token, logit), Score(token + 1, logit - 1)), drafts)


def _run(*, restored: bool = False, token: int = 10, logit: float = 1.0, identity: Identity = IDENTITY) -> RunEvidence:
    steps = tuple(_step(PREFIX + i, token + i, logit + i) for i in range(TAIL))
    return RunEvidence(
        identity=identity,
        steps=steps,
        draft_state=(7, 8),
        placement=("g0[0,1]",),
        prompt_pieces=(TAIL,),
        backing=("arena_hugetlb",),
        verified=6,
        accepted=4,
        windows=2,
        ordinary_steps=0,
        processed_rows=TAIL if restored else PREFIX + TAIL,
        prefill_rows=TAIL if restored else PREFIX,
        restores=1 if restored else 0,
        resets=1 if restored else 0,
        restored_from=0 if restored else None,
        elapsed_s=1.0,
        prefill_s=0.5,
        save_s=0.1,
        restore_s=0.2,
        decode_s=0.4,
        reset_s=0.05,
        load_s=2.0,
    )


def test_tape_records_unforced_scores_before_advancing_each_forced_token():
    order: list[str] = []

    def score(position: int, before: tuple[int, ...]) -> tuple[Score, ...]:
        order.append(f"score:{position}:{before}")
        return (Score(99, 0.5),)

    def advance(position: int, token: int) -> tuple[int, ...]:
        order.append(f"advance:{position}:{token}")
        return (token + 1,)

    steps = record_tape((1, 2), (10, 11), score=score, advance=advance)
    assert order == ["score:2:(1, 2)", "advance:2:10", "score:3:(1, 2, 10)", "advance:3:11"]
    assert [(s.position, s.token, s.scores, s.drafts) for s in steps] == [
        (2, 10, (Score(99, 0.5),), (11,)),
        (3, 11, (Score(99, 0.5),), (12,)),
    ]


def test_matching_restore_accepts_but_stays_diagnostic():
    fresh, restored = _run(), _run(restored=True)
    assert validate_restore(fresh, restored, prefix_len=PREFIX, tail_len=TAIL, checkpoint_id=0) == []
    profile = CostProfile(prefill_s=100, decode_s=3, save_s=1, restore_s=2, load_s=30, reuse_reset_s=0.5)
    report = evaluate_experiment(
        fresh,
        restored,
        fresh,
        restored,
        restored,
        prefix_len=PREFIX,
        tail_len=TAIL,
        checkpoint_id=0,
        profile=profile,
    )
    assert report == ReuseReport(True, (), profile.break_even(), True, False, report.limitations)
    assert not report.acceptance_allowed
    assert report.diagnostic_only
    assert not REUSE_FOR_ACCEPTANCE


def test_forced_token_match_cannot_hide_an_incorrect_unforced_score():
    fresh, restored = _run(), _run(restored=True, logit=2.0)
    reasons = validate_restore(fresh, restored, prefix_len=PREFIX, tail_len=TAIL)
    assert any("unforced scores differ" in reason for reason in reasons)
    # Tokens and positions are identical, yet the experiment rejects the state.
    assert [s.token for s in fresh.steps] == [s.token for s in restored.steps]
    assert not evaluate_experiment(
        fresh, restored, fresh, restored, restored, prefix_len=PREFIX, tail_len=TAIL
    ).equivalent


def test_missing_scores_are_rejected():
    fresh = _run()
    bad_step = Step(PREFIX, 10, None)
    restored = _run(restored=True)
    restored = replace(restored, steps=(bad_step, *restored.steps[1:]))
    assert any("scores unavailable" in r for r in compare_runs(fresh, restored))


def test_silent_full_prefill_is_rejected():
    restored = _run(restored=True)
    full = replace(restored, processed_rows=PREFIX + TAIL, prefill_rows=PREFIX)
    reasons = validate_restore(_run(), full, prefix_len=PREFIX, tail_len=TAIL)
    assert any("silent full prefill" in reason for reason in reasons)
    no_restore = replace(restored, restores=0, resets=0, restored_from=None)
    reasons = validate_restore(_run(), no_restore, prefix_len=PREFIX, tail_len=TAIL)
    assert {"no restore was performed", "no reset was performed", "restored checkpoint is unidentified"} <= set(reasons)


def test_second_continuation_detects_leakage():
    fresh, restored = _run(), _run(restored=True)
    leaked = _run(restored=True, token=11)
    report = evaluate_experiment(fresh, restored, fresh, restored, leaked, prefix_len=PREFIX, tail_len=TAIL)
    assert not report.equivalent
    assert any("second continuation" in reason for reason in report.reasons)


def test_cross_arm_and_identity_mismatch_are_rejected():
    other = Identity("A", "bin", "model", "tok", "prefix", "settings", ("Xe2:0", "Xe2:1"))
    reasons = identity_differences(IDENTITY, other)
    assert reasons == ["identity arm differs"]
    changed = Identity("B", "other-bin", "model", "tok", "prefix", "settings", ("Xe2:0",))
    reasons = identity_differences(IDENTITY, changed)
    assert "identity binary_sha256 differs" in reasons
    assert "device layout differs" in reasons
    restored = _run(restored=True, identity=other)
    assert any(
        "identity arm differs" in reason
        for reason in validate_restore(_run(), restored, prefix_len=PREFIX, tail_len=TAIL)
    )


def test_break_even_includes_save_restore_reset_and_loads():
    profile = CostProfile(
        prefill_s=10, decode_s=2, save_s=1, restore_s=1, load_s=5, fresh_reset_s=0.5, reuse_reset_s=0.5
    )
    assert profile.fresh_s(1) == 17.5
    assert profile.reuse_s(1) == 19.5
    assert profile.break_even() == 2
    assert profile.savings_s(1) < 0 <= profile.savings_s(2)
    never = CostProfile(prefill_s=1, decode_s=1, save_s=1, restore_s=2)
    assert never.break_even() is None
    first, savings = measured_break_even(profile, (1, 2, 3, 4))
    assert first == 2
    assert len(savings) == 4
    assert savings[1] >= 0 > savings[0]
    with pytest.raises(ValueError, match="positive"):
        measured_break_even(profile, (0,))

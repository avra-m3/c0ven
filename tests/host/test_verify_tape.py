"""Controlled tape and checkpoint experiment checks, all offline."""

from __future__ import annotations

import math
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


def _run(
    *,
    restored: bool = False,
    token: int = 10,
    logit: float = 1.0,
    identity: Identity = IDENTITY,
    checkpoint_identity: Identity | None = None,
) -> RunEvidence:
    steps = tuple(_step(PREFIX + i, token + i, logit + i) for i in range(TAIL))
    load, prefill, decode, reset, save, restore = 0.2, 0.5, 0.4, 0.05, 0.1, 0.2
    elapsed = decode + reset + (restore if restored else prefill)
    if restored:
        prefill = 0.0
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
        checkpoint_identity=(checkpoint_identity if checkpoint_identity is not None else identity)
        if restored
        else None,
        elapsed_s=elapsed,
        prefill_s=prefill,
        save_s=save if restored else 0.0,
        restore_s=restore if restored else 0.0,
        decode_s=decode,
        reset_s=reset,
        load_s=load,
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
    report = evaluate_experiment(
        fresh,
        restored,
        fresh,
        restored,
        restored,
        control_x=fresh,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
        checkpoint_id=0,
    )
    assert report == ReuseReport(True, (), 2, True, False, report.limitations)
    assert report.outcome == "equivalent"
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
        fresh, restored, fresh, restored, restored, control_x=fresh, control_y=fresh, prefix_len=PREFIX, tail_len=TAIL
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
    fresh_x, restored_x = _run(token=10), _run(restored=True, token=10)
    fresh_y, restored_y = _run(token=20), _run(restored=True, token=20)
    distinct = evaluate_experiment(
        fresh_x,
        restored_x,
        fresh_y,
        restored_y,
        restored_x,
        control_x=fresh_x,
        control_y=fresh_y,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert distinct.equivalent is True
    leaked = _run(restored=True, token=11)
    report = evaluate_experiment(
        fresh_x,
        restored_x,
        fresh_y,
        restored_y,
        leaked,
        control_x=fresh_x,
        control_y=fresh_y,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert not report.equivalent
    assert any("second continuation" in reason for reason in report.reasons)


def test_x_and_y_must_restore_the_same_checkpoint():
    fresh, restored = _run(), _run(restored=True)
    other = replace(restored, restored_from=1)
    report = evaluate_experiment(
        fresh,
        restored,
        fresh,
        other,
        restored,
        control_x=fresh,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
        checkpoint_id=0,
    )
    assert report.outcome == "different"
    assert any("different checkpoints" in reason for reason in report.reasons)


def test_cross_arm_and_identity_mismatch_are_rejected():
    other = Identity("A", "bin", "model", "tok", "prefix", "settings", ("Xe2:0", "Xe2:1"))
    reasons = identity_differences(IDENTITY, other)
    assert reasons == ["identity arm differs"]
    changed = Identity("B", "other-bin", "model", "tok", "prefix", "settings", ("Xe2:0",))
    reasons = identity_differences(IDENTITY, changed)
    assert "identity binary_sha256 differs" in reasons
    assert "device layout differs" in reasons
    restored = _run(restored=True, identity=other, checkpoint_identity=other)
    assert any(
        "identity arm differs" in reason
        for reason in validate_restore(_run(), restored, prefix_len=PREFIX, tail_len=TAIL)
    )
    cross = _run(restored=True, checkpoint_identity=other)
    reasons = validate_restore(_run(), cross, prefix_len=PREFIX, tail_len=TAIL)
    assert any("checkpoint identity: identity arm differs" in reason for reason in reasons)
    missing = _run(restored=True)
    missing = replace(missing, checkpoint_identity=None)
    assert any(
        "checkpoint identity missing" in reason
        for reason in validate_restore(_run(), missing, prefix_len=PREFIX, tail_len=TAIL)
    )


def test_break_even_includes_save_restore_reset_and_loads():
    profile = CostProfile(
        prefill_s=10,
        decode_s=2,
        save_s=1,
        restore_s=1,
        load_s=5,
        fresh_reset_s=0.5,
        reuse_reset_s=0.5,
        fresh_extra_s=0.0,
        reuse_extra_s=0.0,
    )
    assert profile.fresh_s(1) == 17.5
    assert profile.reuse_s(1) == 19.5
    assert profile.break_even() == 2
    assert profile.savings_s(1) < 0 <= profile.savings_s(2)
    never = CostProfile(
        prefill_s=1,
        decode_s=1,
        save_s=1,
        restore_s=2,
        load_s=0.0,
        fresh_reset_s=0.0,
        reuse_reset_s=0.0,
        fresh_extra_s=0.0,
        reuse_extra_s=0.0,
    )
    assert never.break_even() is None
    first, savings = measured_break_even(profile, (1, 2, 3, 4))
    assert first == 2
    assert len(savings) == 4
    assert savings[1] >= 0 > savings[0]
    with pytest.raises(ValueError, match="positive"):
        measured_break_even(profile, (0,))
    for kwargs in (
        {
            "prefill_s": 1,
            "decode_s": 1,
            "save_s": -1,
            "restore_s": 1,
            "load_s": 0,
            "fresh_reset_s": 0,
            "reuse_reset_s": 0,
            "fresh_extra_s": 0,
            "reuse_extra_s": 0,
        },
        {
            "prefill_s": 1,
            "decode_s": 1,
            "save_s": 1,
            "restore_s": 1,
            "load_s": 0,
            "fresh_reset_s": 0,
            "reuse_reset_s": 0,
            "fresh_extra_s": 0,
            "reuse_extra_s": 0,
            "reuse_decode_s": math.nan,
        },
        {
            "prefill_s": 1,
            "decode_s": 1,
            "save_s": 1,
            "restore_s": math.inf,
            "load_s": 0,
            "fresh_reset_s": 0,
            "reuse_reset_s": 0,
            "fresh_extra_s": 0,
            "reuse_extra_s": 0,
        },
        {
            "prefill_s": 0,
            "decode_s": 0,
            "save_s": 0,
            "restore_s": 0,
            "load_s": 0,
            "fresh_reset_s": 0,
            "reuse_reset_s": 0,
            "fresh_extra_s": 0,
            "reuse_extra_s": 0,
        },
    ):
        with pytest.raises(ValueError, match=r"finite nonnegative|all zero"):
            CostProfile(**kwargs)
    with pytest.raises(ValueError, match="finite nonnegative"):
        CostProfile(prefill_s=1, decode_s=1, save_s=1, restore_s=1)
    bad = replace(_run(restored=True), save_s=None)
    with pytest.raises(ValueError, match="save_s must be a finite nonnegative"):
        CostProfile.from_runs(_run(), bad)


def test_measured_timings_drive_break_even_and_state_mismatch_has_none():
    fresh, restored = _run(), _run(restored=True)
    assert restored.decode_s is not None
    assert restored.reset_s is not None
    fast = replace(restored, save_s=0.0, restore_s=0.0, elapsed_s=restored.decode_s + restored.reset_s)
    assert CostProfile.from_runs(fresh, fast).break_even() == 1
    assert CostProfile.from_runs(fresh, restored).break_even() == 2
    mismatch = evaluate_experiment(
        fresh, fresh, fresh, restored, restored, control_x=fresh, control_y=fresh, prefix_len=PREFIX, tail_len=TAIL
    )
    assert not mismatch.equivalent
    assert mismatch.outcome == "different"
    assert mismatch.break_even_n is None


def test_cost_profile_loads_once_saves_once_and_charges_continuations():
    fresh, restored = _run(), _run(restored=True)
    assert fresh.elapsed_s is not None
    saved = replace(fresh, save_s=0.25, elapsed_s=fresh.elapsed_s + 0.25)
    profile = CostProfile.from_runs(fresh, restored, saving=saved)
    assert profile.save_s == 0.25
    assert profile.fresh_intercept() == 0.2
    assert profile.reuse_intercept() == 0.2 + 0.5 + 0.25
    assert profile.fresh_s(2) - profile.fresh_s(1) == pytest.approx(profile.fresh_slope())
    assert profile.reuse_s(2) - profile.reuse_s(1) == pytest.approx(profile.reuse_slope())
    from_saving = CostProfile.from_runs(saved, restored, saving=saved)
    assert from_saving.fresh_extra_s == 0.0
    assert from_saving.save_s == 0.25
    assert from_saving.load_s is not None
    assert from_saving.fresh_s(2) == pytest.approx(from_saving.load_s + 2 * from_saving.fresh_slope())


def test_missing_scores_drafts_or_state_give_unknown_not_different():
    fresh, restored = _run(), _run(restored=True)
    unknown_scores = replace(
        fresh,
        steps=tuple(replace(step, scores=None) for step in fresh.steps),
    )
    report = evaluate_experiment(
        unknown_scores,
        restored,
        fresh,
        restored,
        restored,
        control_x=unknown_scores,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert report.equivalent is None
    assert report.outcome == "unknown"
    assert report.break_even_n is None
    assert any("scores unavailable" in reason for reason in report.reasons)
    unknown_drafts = replace(fresh, draft_state=None, steps=tuple(replace(step, drafts=None) for step in fresh.steps))
    report = evaluate_experiment(
        unknown_drafts,
        restored,
        fresh,
        restored,
        restored,
        control_x=unknown_drafts,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert report.equivalent is None
    assert report.outcome == "unknown"
    assert any("draft proposals unavailable" in reason for reason in report.reasons)
    assert any("draft_state unavailable" in reason for reason in report.reasons)
    changed = replace(fresh, draft_state=(9, 10))
    report = evaluate_experiment(
        changed,
        restored,
        fresh,
        restored,
        restored,
        control_x=changed,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert report.equivalent is False
    assert report.outcome == "different"
    assert any("draft_state differs" in reason for reason in report.reasons)


def test_control_mismatch_gives_unknown_and_a_matching_control_keeps_comparisons_exact():
    fresh, restored = _run(), _run(restored=True)
    drifted = _run(logit=1.0 + 1e-7)
    report = evaluate_experiment(
        fresh, restored, fresh, restored, restored, control_x=drifted, control_y=fresh, prefix_len=PREFIX, tail_len=TAIL
    )
    assert report.outcome == "unknown"
    assert report.break_even_n is None
    assert "control X: step 0: unforced scores differ" in report.reasons
    assert any("cannot judge the restore" in reason for reason in report.reasons)
    nudged = _run(restored=True, logit=1.0 + 1e-7)
    report = evaluate_experiment(
        fresh, nudged, fresh, restored, restored, control_x=fresh, control_y=fresh, prefix_len=PREFIX, tail_len=TAIL
    )
    assert report.outcome == "different"
    assert "X: step 0: unforced scores differ" in report.reasons
    report = evaluate_experiment(
        fresh,
        restored,
        fresh,
        restored,
        restored,
        control_x=restored,
        control_y=fresh,
        prefix_len=PREFIX,
        tail_len=TAIL,
    )
    assert report.outcome == "unknown"
    assert "control X: the control run restored a checkpoint" in report.reasons


def test_unobserved_prompt_pieces_and_resets():
    fresh, restored = _run(), _run(restored=True)
    unseen = replace(restored, prompt_pieces=None)
    report = evaluate_experiment(
        fresh, unseen, fresh, restored, restored, control_x=fresh, control_y=fresh, prefix_len=PREFIX, tail_len=TAIL
    )
    assert report.outcome == "unknown"
    assert "X: prompt pieces unavailable" in report.reasons
    split = replace(restored, prompt_pieces=(1, TAIL - 1))
    assert "prompt_pieces differs" in compare_runs(fresh, split)
    no_counter = replace(restored, resets=None)
    assert validate_restore(fresh, no_counter, prefix_len=PREFIX, tail_len=TAIL, checkpoint_id=0) == []

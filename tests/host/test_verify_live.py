"""Live producer adapters, driven with the mock engine and synthetic request results."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from engine.api.interface import EngineError, Event, EventKind, Image, SlotSettings
from engine.api.mock import MockEngine
from tests.helpers import open_config
from tools import verify_costs as vc
from tools import verify_live as vl
from tools import verify_tape as vt

IDENTITY = vt.Identity("B", "b" * 64, "m" * 64, "t" * 64, "p" * 64, "s" * 64, ("Xe2:0", "Xe2:1"))
OTHER_IDENTITY = vt.Identity("A", "b" * 64, "m" * 64, "t" * 64, "q" * 64, "s" * 64, ("Xe2:0", "Xe2:1"))
SETTINGS = SlotSettings(0.0, 1.0, 1, 0.0, 0, 1.0, 0.0, 0.0, 0, 4)
PREFIX = tuple(range(1, 21))
TAIL = (30, 31, 32, 33)
OTHER_PREFIX = tuple(range(50, 70))
OTHER_TAIL = (40, 41, 42, 43)


class PickingEngine(MockEngine):
    """Mock engine that writes the core's PICK stderr line before returning each sampled token."""

    def __init__(self, *, malformed_at: int | None = None, score_every: int = 1, warning: str | None = None) -> None:
        super().__init__()
        self._generated: dict[int, int] = {}
        self._malformed_at = malformed_at
        self._score_every = score_every
        self._warning = warning

    def admit(self, slot: int, settings: SlotSettings, prompt: tuple[int, ...], images: tuple[Image, ...] = ()) -> None:
        super().admit(slot, settings, prompt, images)
        self._generated[slot] = 0

    def release(self, slot: int) -> None:
        self._generated.pop(slot, None)
        super().release(slot)

    def _write_picks(self, events: list[Event]) -> None:
        for event in events:
            if event.kind != EventKind.TOKEN:
                continue
            generated = self._generated.get(event.slot, 0)
            self._generated[event.slot] = generated + 1
            if self._warning is not None:
                os.write(2, f"engine warning: {self._warning}\n".encode())
            if generated % self._score_every:
                continue
            if self._malformed_at == generated:
                line = f"PICK {event.slot} {generated} {event.a} {event.a}:nan\n"
            else:
                line = f"PICK {event.slot} {generated} {event.a} {event.a}:1.5 {event.a + 1}:0.5\n"
            os.write(2, line.encode())

    def poll(self, max_events: int = 256) -> list[Event]:
        events = super().poll(max_events)
        self._write_picks(events)
        return events


class CounterlessRestoreEngine(MockEngine):
    """A restore that works but hides the engine's restores counter."""

    def poll(self, max_events: int = 256) -> list[Event]:
        saved = self._stats.restores
        events = super().poll(max_events)
        if self._stats.restores != saved:
            self._stats = replace(self._stats, restores=saved)
        return events


def _tape(
    engine: MockEngine | None = None, *, identity: vt.Identity = IDENTITY, audit_picks: bool = False
) -> vl.EngineTape:
    return vl.EngineTape(
        engine or MockEngine(),
        open_config(slots=1, context=128, checkpoints=2),
        SETTINGS,
        identity,
        audit_picks=audit_picks,
    )


def _assert_break_even(profile: vt.CostProfile, value: int | None) -> None:
    if value is None:
        assert profile.savings_s(1) < 0
        assert profile.fresh_slope() <= profile.reuse_slope()
    else:
        assert value >= 1
        assert profile.savings_s(value) >= -1e-12
        assert value == 1 or profile.savings_s(value - 1) < 0


def _observed(run: vt.RunEvidence) -> vt.RunEvidence:
    """Give a live run synthetic observed draft fields for testing the comparison outcome."""
    return replace(
        run,
        draft_state=(7, 8),
        steps=tuple(replace(step, drafts=(9,)) for step in run.steps),
    )


def test_engine_tape_produces_uninterrupted_and_restored_evidence():
    tape = _tape()
    try:
        fresh = tape.run(PREFIX, TAIL)
        assert fresh.processed_rows == len(PREFIX) + len(TAIL)
        assert fresh.prefill_rows == len(PREFIX)
        assert fresh.checkpoint_identity is None
        assert fresh.elapsed_s is not None
        assert fresh.prefill_s is not None
        assert fresh.prompt_pieces == (len(TAIL),)
        assert fresh.steps
        assert all(step.scores is None for step in fresh.steps)
        assert all(step.drafts is None for step in fresh.steps)
        assert fresh.draft_state is None
        assert fresh.restores == fresh.resets == 0
        saved = tape.run(PREFIX, TAIL, save_to=0)
        assert saved.save_s is not None
        assert saved.save_s >= 0
        restored = tape.run(PREFIX, TAIL, restore_from=0)
        assert restored.restored_from == 0
        assert restored.checkpoint_identity == IDENTITY
        assert restored.restores == restored.resets == 1
        assert restored.save_s == saved.save_s
        other = OTHER_IDENTITY
        cross = tape.run(PREFIX, TAIL, restore_from=vt.CheckpointBinding(0, other))
        assert cross.checkpoint_identity == other
        assert any(
            "checkpoint identity" in reason
            for reason in vt.validate_restore(fresh, cross, prefix_len=len(PREFIX), tail_len=len(TAIL))
        )
        assert restored.processed_rows == len(TAIL)
        assert restored.prefill_rows == len(TAIL)
        assert restored.prompt_pieces == (len(TAIL),)
    finally:
        tape.close()


def test_engine_tape_rejects_drafting_up_front():
    config = replace(open_config(slots=1, context=128, checkpoints=2), draft_dir="/tmp/draft")
    engine = MockEngine()
    with pytest.raises(ValueError, match="drafting off"):
        vl.EngineTape(engine, config, SETTINGS, IDENTITY)
    with pytest.raises(EngineError, match="not open"):
        engine.admit(0, SETTINGS, PREFIX)


def test_noop_restore_and_missing_counters_are_rejected():
    tape = _tape(CounterlessRestoreEngine())
    try:
        tape.run(PREFIX, TAIL, save_to=0)
        restored = tape.run(PREFIX, TAIL, restore_from=0)
        assert restored.restores == restored.resets == 0
        reasons = vt.validate_restore(tape.run(PREFIX, TAIL), restored, prefix_len=len(PREFIX), tail_len=len(TAIL))
        assert "no restore was performed" in reasons
        assert "no reset was performed" in reasons
    finally:
        tape.close()


def test_live_run_timings_feed_measured_break_even():
    tape = _tape()
    try:
        fresh = tape.run(PREFIX, TAIL)
        saved = tape.run(PREFIX, TAIL, save_to=0)
        restored = tape.run(PREFIX, TAIL, restore_from=0)
        assert fresh.elapsed_s is not None
        assert fresh.load_s is not None
        assert saved.save_s is not None
        assert saved.save_s > 0
        profile = vt.CostProfile.from_runs(fresh, restored, saving=saved)
        assert fresh.prefill_s is not None
        assert restored.restore_s is not None
        assert profile.prefill_s == fresh.prefill_s
        assert profile.save_s == saved.save_s
        assert profile.restore_s == restored.restore_s
        assert profile.fresh_intercept() == fresh.load_s
        _assert_break_even(profile, profile.break_even())
    finally:
        tape.close()


def test_engine_tape_consumes_audit_picks_with_request_identity(capsys: pytest.CaptureFixture[str]):
    tape_x = _tape(PickingEngine(warning="keep me"), audit_picks=True)
    tape_y = _tape(PickingEngine(), identity=OTHER_IDENTITY, audit_picks=True)
    try:
        fresh_x = tape_x.run(PREFIX, TAIL, request_id="req-fresh-x")
        saved_x = tape_x.run(PREFIX, TAIL, save_to=0, request_id="req-save-x")
        restored_x = tape_x.run(PREFIX, TAIL, restore_from=0, request_id="req-restored-x")
        second_x = tape_x.run(PREFIX, TAIL, restore_from=0, request_id="req-second-x")
        fresh_y = tape_y.run(OTHER_PREFIX, OTHER_TAIL, request_id="req-fresh-y")
        tape_y.run(OTHER_PREFIX, OTHER_TAIL, save_to=0, request_id="req-save-y")
        restored_y = tape_y.run(OTHER_PREFIX, OTHER_TAIL, restore_from=0, request_id="req-restored-y")
        assert fresh_x.steps
        assert all(step.scores is not None for step in fresh_x.steps)
        first = fresh_x.steps[0]
        assert first.scores is not None
        assert first.scores[0] == vt.Score(first.token, 1.5)
        assert [pick.request_id for pick in tape_x.picks][: len(fresh_x.steps)] == ["req-fresh-x"] * len(fresh_x.steps)
        assert fresh_y.identity != fresh_x.identity
        assert fresh_y.steps != fresh_x.steps
        assert all(step.scores is not None for step in restored_x.steps)
        assert "engine warning: keep me" in capsys.readouterr().err
        assert saved_x.save_s is not None
        unknown = vt.evaluate_experiment(
            fresh_x,
            restored_x,
            fresh_y,
            restored_y,
            second_x,
            prefix_len=len(PREFIX),
            tail_len=len(TAIL),
            checkpoint_id=0,
        )
        assert unknown.outcome == "unknown"
        assert unknown.equivalent is None
        assert any("draft" in reason for reason in unknown.reasons)
        observed = vt.evaluate_experiment(
            _observed(fresh_x),
            _observed(restored_x),
            _observed(fresh_y),
            _observed(restored_y),
            _observed(second_x),
            prefix_len=len(PREFIX),
            tail_len=len(TAIL),
            checkpoint_id=0,
        )
        assert observed.outcome == "equivalent"
        assert observed.equivalent is True
        profile = vt.CostProfile.from_runs(fresh_x, restored_x, saving=saved_x)
        assert observed.break_even_n == profile.break_even()
        _assert_break_even(profile, observed.break_even_n)
    finally:
        tape_x.close()
        tape_y.close()


def test_partial_pick_coverage_gives_unknown_not_different():
    tape_x = _tape(PickingEngine(score_every=3), audit_picks=True)
    tape_y = _tape(PickingEngine(score_every=3), identity=OTHER_IDENTITY, audit_picks=True)
    try:
        fresh_x = _observed(tape_x.run(PREFIX, TAIL, request_id="x"))
        tape_x.run(PREFIX, TAIL, save_to=0, request_id="xs")
        restored_x = _observed(tape_x.run(PREFIX, TAIL, restore_from=0, request_id="xr"))
        second_x = _observed(tape_x.run(PREFIX, TAIL, restore_from=0, request_id="x2"))
        fresh_y = _observed(tape_y.run(OTHER_PREFIX, OTHER_TAIL, request_id="y"))
        tape_y.run(OTHER_PREFIX, OTHER_TAIL, save_to=0, request_id="ys")
        restored_y = _observed(tape_y.run(OTHER_PREFIX, OTHER_TAIL, restore_from=0, request_id="yr"))
        assert any(step.scores is None for step in fresh_x.steps)
        report = vt.evaluate_experiment(
            fresh_x,
            restored_x,
            fresh_y,
            restored_y,
            second_x,
            prefix_len=len(PREFIX),
            tail_len=len(TAIL),
            checkpoint_id=0,
        )
        assert report.outcome == "unknown"
        assert report.equivalent is None
        assert report.break_even_n is None
        assert all("unavailable" in reason for reason in report.reasons)
    finally:
        tape_x.close()
        tape_y.close()


def test_missing_or_malformed_pick_leaves_that_step_unknown():
    tape = _tape(PickingEngine(malformed_at=1), audit_picks=True)
    try:
        fresh = tape.run(PREFIX, TAIL, request_id="req-bad")
        assert fresh.steps
        assert fresh.steps[0].scores is not None
        assert fresh.steps[1].scores is None
        restored = tape.run(PREFIX, TAIL, request_id="req-bad-2")
        assert any("scores unavailable" in reason for reason in vt.compare_runs(fresh, restored))
    finally:
        tape.close()


def test_audit_picks_are_off_by_default_and_leave_scores_unknown():
    tape = _tape(PickingEngine(), audit_picks=False)
    try:
        fresh = tape.run(PREFIX, TAIL, request_id="req-off")
        assert fresh.steps
        assert all(step.scores is None for step in fresh.steps)
        assert not tape.picks
    finally:
        tape.close()


def test_separate_timed_and_scored_runs_merge_scores_without_timing_penalty():
    timed_tape = _tape(PickingEngine(), audit_picks=False)
    scored_tape = _tape(PickingEngine(), audit_picks=True)
    try:
        timed = timed_tape.run(PREFIX, TAIL, request_id="timed")
        scored = scored_tape.run(PREFIX, TAIL, request_id="scored")
        assert all(step.scores is None for step in timed.steps)
        assert all(step.scores is not None for step in scored.steps)
        merged = vl.merge_scored(timed, scored)
        assert merged.steps == scored.steps
        assert merged.decode_s == timed.decode_s
        assert merged.elapsed_s == timed.elapsed_s
        assert merged.draft_state is None
        different = scored_tape.run(OTHER_PREFIX, OTHER_TAIL, request_id="other")
        with pytest.raises(ValueError, match="tokens"):
            vl.merge_scored(timed, different)
    finally:
        timed_tape.close()
        scored_tape.close()


def test_cost_adapters_keep_missing_observations_unknown():
    cases = vc.image_cases(("img64",))
    case = next(c for c in cases if c.kind == "multimodal" and c.backing == "default" and c.phase == "cold-encode")
    sample = vl.image_sample_from_result(
        case,
        {"request_ns": 10, "cached_tokens": None, "finish": "stop", "backing": "default", "phase": "cold-encode"},
        binary_sha256="a" * 64,
        load_ns=5,
    )
    assert sample.backing == "default"
    assert sample.phase == "cold-encode"
    assert sample.cached_tokens is None
    assert sample.encoder_ns is None
    off = vl.overhead_sample_from_results(
        "short", [{"request_ns": 10}, {"request_ns": 12}], binary_sha256="a" * 64, collection=False
    )
    on = vl.overhead_sample_from_results(
        "short", [{"request_ns": 11}, {"request_ns": 13}], binary_sha256="a" * 64, collection=True
    )
    comparison = vc.compare_instrumentation(off, on)
    assert comparison.same_binary
    assert not comparison.issues
    assert comparison.deltas[0].change_percent == 100 * (12 / 11 - 1)

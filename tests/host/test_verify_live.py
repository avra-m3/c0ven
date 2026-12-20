"""Live producer adapters, driven with the mock engine and synthetic request results."""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

from engine.api.interface import TIMING_DTYPE, EngineError, Event, EventKind, Image, SlotSettings
from engine.api.mock import MockEngine, mix
from tests.helpers import open_config
from tools import verify_costs as vc
from tools import verify_live as vl
from tools import verify_tape as vt

IDENTITY = vt.Identity("B", "b" * 64, "m" * 64, "t" * 64, "p" * 64, "s" * 64, ("Xe2:0", "Xe2:1"))
SETTINGS = SlotSettings(0.0, 1.0, 1, 0.0, 0, 1.0, 0.0, 0.0, 0, 4)
PREFIX = tuple(range(1, 21))
TAIL = (30, 31, 32, 33)
OTHER_TAIL = (31, 30, 32, 33)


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


class SilentReprefillEngine(MockEngine):
    """A restore that silently re-reads the whole prefix: prompt_rows jumps permanently after restore."""

    extra_rows = 0
    pending_extra = False

    def restore(self, slot: int, checkpoint_id: int) -> None:
        self.pending_extra = True
        super().restore(slot, checkpoint_id)

    def poll(self, max_events: int = 256) -> list[Event]:
        events = super().poll(max_events)
        if self.pending_extra:
            self.extra_rows += 10_000
            self.pending_extra = False
        return events

    def stats(self):
        stats = super().stats()
        return replace(stats, prompt_rows=stats.prompt_rows + self.extra_rows)


class StaleRestoreEngine(MockEngine):
    """A restore that leaves stale state from the previous continuation in the slot."""

    stale = 0
    pending_stale = False

    def restore(self, slot: int, checkpoint_id: int) -> None:
        self.pending_stale = True
        super().restore(slot, checkpoint_id)

    def poll(self, max_events: int = 256) -> list[Event]:
        events = super().poll(max_events)
        if self.pending_stale and 0 in self._slots:
            self._slots[0].state = mix(self._slots[0].state, self.stale)
            self.pending_stale = False
        return events

    def release(self, slot: int) -> None:
        self.stale = self._slots[slot].state
        super().release(slot)


class ColdFirstRunEngine(PickingEngine):
    """Restores perfectly, but the first run after open differs once, as a cold start might."""

    admitted = 0

    def admit(self, slot: int, settings: SlotSettings, prompt: tuple[int, ...], images: tuple[Image, ...] = ()) -> None:
        super().admit(slot, settings, prompt, images)
        self.admitted += 1

    def poll(self, max_events: int = 256) -> list[Event]:
        events = super().poll(max_events)
        if self.admitted == 1 and 0 in self._slots:
            self._slots[0].state = mix(self._slots[0].state, 7)
        return events


class LoggingEngine(MockEngine):
    def __init__(self) -> None:
        super().__init__()
        self.log: list[tuple[str, tuple[int, ...]]] = []
        self._prompt: tuple[int, ...] = ()

    def admit(self, slot: int, settings: SlotSettings, prompt: tuple[int, ...], images: tuple[Image, ...] = ()) -> None:
        self._prompt = tuple(prompt)
        super().admit(slot, settings, prompt, images)

    def restore(self, slot: int, checkpoint_id: int) -> None:
        self.log.append(("restore", self._prompt[-4:]))
        super().restore(slot, checkpoint_id)

    def release(self, slot: int) -> None:
        self.log.append(("release", self._prompt[-4:]))
        super().release(slot)


class SplitPassEngine(MockEngine):
    """Reads each prompt span in its timing records as passes of at most two rows, whatever span was requested."""

    def read_timing(self, max_records: int = 4096):  # pyright: ignore[reportIncompatibleMethodOverride]
        records = super().read_timing(max_records)
        out: list[np.void] = []
        for record in records:
            rows = int(record["aux"])
            if rows <= 2:
                out.append(record)
                continue
            while rows > 0:
                piece = record.copy()
                piece["aux"] = min(2, rows)
                out.append(piece)
                rows -= 2
        return np.array(out, dtype=TIMING_DTYPE)


class SilentTimingEngine(MockEngine):
    """Keeps no timing records."""

    def read_timing(self, max_records: int = 4096):  # pyright: ignore[reportIncompatibleMethodOverride]
        return np.zeros(0, dtype=TIMING_DTYPE)


class DraftingEngine(MockEngine):
    """Verifies drafts: its draft round counter moves each step."""

    def stats(self):
        stats = super().stats()
        return replace(stats, rounds=stats.plans, layer_drafts=stats.plans)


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


def _series(tape: vl.EngineTape, *, request_prefix: str = "x") -> dict[str, vt.RunEvidence]:
    """Run fresh Y on clean pages and its control, fresh X saving a checkpoint and its control, then restores from
    X's checkpoint."""
    fresh_y = tape.run(PREFIX, OTHER_TAIL, request_id=f"{request_prefix}-fresh-y")
    control_y = tape.run(PREFIX, OTHER_TAIL, request_id=f"{request_prefix}-control-y")
    fresh_x = tape.run(PREFIX, TAIL, save_to=0, request_id=f"{request_prefix}-fresh-x")
    control_x = tape.run(PREFIX, TAIL, request_id=f"{request_prefix}-control-x")
    restored_y = tape.run(PREFIX, OTHER_TAIL, restore_from=0, request_id=f"{request_prefix}-restored-y")
    restored_x = tape.run(PREFIX, TAIL, restore_from=0, request_id=f"{request_prefix}-restored-x")
    second_x = tape.run(PREFIX, TAIL, restore_from=0, request_id=f"{request_prefix}-second-x")
    return {
        "fresh_x": fresh_x,
        "restored_x": restored_x,
        "fresh_y": fresh_y,
        "restored_y": restored_y,
        "second_x": second_x,
        "control_x": control_x,
        "control_y": control_y,
    }


def test_engine_tape_produces_uninterrupted_and_restored_evidence():
    tape = _tape()
    try:
        runs = _series(tape)
        fresh_x = runs["fresh_x"]
        fresh_y = runs["fresh_y"]
        restored_x = runs["restored_x"]
        restored_y = runs["restored_y"]
        assert fresh_x.processed_rows == len(PREFIX) + len(TAIL)
        assert fresh_x.prefill_rows == len(PREFIX)
        assert fresh_x.checkpoint_identity is None
        assert fresh_x.elapsed_s is not None
        assert fresh_x.prefill_s is not None
        assert fresh_x.prompt_pieces == (len(TAIL),)
        assert fresh_x.steps
        assert all(step.scores is None for step in fresh_x.steps)
        assert all(step.drafts == () for step in fresh_x.steps)
        assert fresh_x.draft_state == ()
        assert fresh_x.restores == 0
        assert fresh_x.resets is None
        assert fresh_x.save_s is not None
        assert fresh_x.save_s > 0
        assert restored_x.restored_from == 0
        assert restored_x.checkpoint_identity == IDENTITY
        assert restored_x.restores == 1
        assert restored_x.resets is None
        assert restored_x.save_s == fresh_x.save_s
        assert restored_x.processed_rows == len(TAIL)
        assert restored_x.prefill_rows == len(TAIL)
        assert restored_x.prompt_pieces == (len(TAIL),)
        assert [step.token for step in restored_y.steps] == [step.token for step in fresh_y.steps]
        assert restored_y.prompt_pieces == (len(OTHER_TAIL),)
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
        assert restored.restores == 0
        assert restored.resets is None
        reasons = vt.validate_restore(tape.run(PREFIX, TAIL), restored, prefix_len=len(PREFIX), tail_len=len(TAIL))
        assert "no restore was performed" in reasons
        assert "no reset was performed" not in reasons
    finally:
        tape.close()


def test_silent_full_recomputation_after_restore_is_caught_from_engine_counter():
    tape = _tape(SilentReprefillEngine())
    try:
        fresh = tape.run(PREFIX, TAIL)
        tape.run(PREFIX, TAIL, save_to=0)
        restored = tape.run(PREFIX, TAIL, restore_from=0)
        assert restored.processed_rows >= 10_000 + len(TAIL)
        reasons = vt.validate_restore(fresh, restored, prefix_len=len(PREFIX), tail_len=len(TAIL), checkpoint_id=0)
        assert any("silent full prefill" in reason for reason in reasons)
    finally:
        tape.close()


def test_cross_continuation_restore_sees_leftover_pages_and_rejects_stale_state():
    engine = LoggingEngine()
    tape = _tape(engine)
    try:
        runs = _series(tape)
        restores = [tail for kind, tail in engine.log if kind == "restore"]
        assert restores == [OTHER_TAIL, TAIL, TAIL]
        releases = [tail for kind, tail in engine.log if kind == "release"]
        assert releases == [OTHER_TAIL, OTHER_TAIL, TAIL, TAIL, OTHER_TAIL, TAIL, TAIL]
        # The X tail tokens were left in the mock's pages before Y was restored from X's checkpoint.
        assert any(30 in cells for cells in engine._pages.values())  # pyright: ignore[reportPrivateUsage]
        assert [step.token for step in runs["restored_y"].steps] == [step.token for step in runs["fresh_y"].steps]
        assert [step.token for step in runs["restored_x"].steps] == [step.token for step in runs["fresh_x"].steps]
    finally:
        tape.close()
    stale = _tape(StaleRestoreEngine())
    try:
        runs = _series(stale)
        reasons = vt.validate_restore(
            runs["fresh_y"],
            runs["restored_y"],
            prefix_len=len(PREFIX),
            tail_len=len(OTHER_TAIL),
            checkpoint_id=0,
        )
        assert any("token" in reason for reason in reasons)
    finally:
        stale.close()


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
    tape = _tape(PickingEngine(warning="keep me"), audit_picks=True)
    try:
        runs = _series(tape)
        fresh_x = runs["fresh_x"]
        fresh_y = runs["fresh_y"]
        assert fresh_x.steps
        assert all(step.scores is not None for step in fresh_x.steps)
        first = fresh_x.steps[0]
        assert first.scores is not None
        assert first.scores[0] == vt.Score(first.token, 1.5)
        before_x = 2 * len(fresh_y.steps)  # fresh Y and its control run first
        x_picks = tape.picks[before_x : before_x + len(fresh_x.steps)]
        assert [pick.request_id for pick in x_picks] == ["x-fresh-x"] * len(fresh_x.steps)
        assert fresh_y.steps != fresh_x.steps
        assert all(step.scores is not None for step in runs["restored_x"].steps)
        assert "engine warning: keep me" in capsys.readouterr().err
        report = vt.evaluate_experiment(
            fresh_x,
            runs["restored_x"],
            fresh_y,
            runs["restored_y"],
            runs["second_x"],
            control_x=runs["control_x"],
            control_y=runs["control_y"],
            prefix_len=len(PREFIX),
            tail_len=len(TAIL),
            checkpoint_id=0,
        )
        assert report.outcome == "equivalent"
        assert report.equivalent is True
        assert report.break_even_n is not None
        profile = vt.CostProfile.from_runs(fresh_x, runs["restored_x"], saving=fresh_x)
        _assert_break_even(profile, report.break_even_n)
    finally:
        tape.close()


def test_a_cold_first_run_gives_unknown_not_different():
    tape = _tape(ColdFirstRunEngine(), audit_picks=True)
    try:
        runs = _series(tape)
    finally:
        tape.close()
    # The restores match the later uninterrupted runs; only the first run after open drifted.
    assert [s.token for s in runs["restored_y"].steps] == [s.token for s in runs["control_y"].steps]
    assert [s.token for s in runs["restored_y"].steps] != [s.token for s in runs["fresh_y"].steps]
    report = vt.evaluate_experiment(
        runs["fresh_x"],
        runs["restored_x"],
        runs["fresh_y"],
        runs["restored_y"],
        runs["second_x"],
        control_x=runs["control_x"],
        control_y=runs["control_y"],
        prefix_len=len(PREFIX),
        tail_len=len(TAIL),
        checkpoint_id=0,
    )
    assert report.outcome == "unknown"
    assert report.break_even_n is None
    assert any(reason.startswith("control Y: step 0: token") for reason in report.reasons)


def test_partial_pick_coverage_gives_unknown_not_different():
    tape = _tape(PickingEngine(score_every=3), audit_picks=True)
    try:
        runs = _series(tape)
        assert any(step.scores is None for step in runs["fresh_x"].steps)
        report = vt.evaluate_experiment(
            runs["fresh_x"],
            runs["restored_x"],
            runs["fresh_y"],
            runs["restored_y"],
            runs["second_x"],
            control_x=runs["control_x"],
            control_y=runs["control_y"],
            prefix_len=len(PREFIX),
            tail_len=len(TAIL),
            checkpoint_id=0,
        )
        assert report.outcome == "unknown"
        assert report.equivalent is None
        assert report.break_even_n is None
        assert all("unavailable" in reason for reason in report.reasons)
    finally:
        tape.close()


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
        assert merged.draft_state == ()
        different = scored_tape.run(PREFIX, OTHER_TAIL, request_id="other")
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
        {
            "request_ns": 10,
            "cached_tokens": None,
            "finish": "stop",
            "backing": "default",
            "phase": "cold-encode",
            "encoder_ns": 99,
        },
        binary_sha256="a" * 64,
        load_ns=5,
    )
    assert sample.backing is None
    assert sample.phase is None
    assert sample.encoder_ns is None
    assert sample.cached_tokens is None
    observed = vl.image_sample_from_result(
        case,
        {"request_ns": 10, "cached_tokens": 0, "finish": "stop"},
        binary_sha256="a" * 64,
        load_ns=5,
        backing="default",
        phase="cold-encode",
        encoder_ns=7,
    )
    assert (observed.backing, observed.phase, observed.encoder_ns) == ("default", "cold-encode", 7)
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


def test_prompt_pieces_come_from_the_engine_timing_records():
    tape = _tape(SplitPassEngine())
    try:
        run = tape.run(PREFIX, TAIL)
        assert run.prompt_pieces == (2, 2)
    finally:
        tape.close()
    silent = _tape(SilentTimingEngine())
    try:
        fresh = silent.run(PREFIX, TAIL)
        assert fresh.prompt_pieces is None
        assert "prompt pieces unavailable" in vt.compare_runs(fresh, fresh)
    finally:
        silent.close()


def test_drafting_is_refused_from_engine_counters_even_with_a_synthetic_config():
    engine = DraftingEngine()
    real = replace(open_config(slots=1, context=128, checkpoints=2), draft_dir="/drafter")
    facts = engine.open(real)
    synthetic = replace(real, draft_dir="")
    tape = vl.EngineTape(engine, synthetic, SETTINGS, IDENTITY, opened_facts=facts, opened_load_s=1.0)
    with pytest.raises(RuntimeError, match="drafting observed"):
        tape.run(PREFIX, TAIL)

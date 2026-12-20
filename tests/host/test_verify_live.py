"""Live producer adapters, driven with the mock engine and synthetic request results."""

from __future__ import annotations

import os

from engine.api.interface import Event, EventKind, Image, SlotSettings
from engine.api.mock import MockEngine
from tests.helpers import open_config
from tools import verify_costs as vc
from tools import verify_live as vl
from tools import verify_tape as vt

IDENTITY = vt.Identity("B", "b" * 64, "m" * 64, "t" * 64, "p" * 64, "s" * 64, ("Xe2:0", "Xe2:1"))
SETTINGS = SlotSettings(0.0, 1.0, 1, 0.0, 0, 1.0, 0.0, 0.0, 0, 4)


class PickingEngine(MockEngine):
    """Mock engine that writes the core's PICK stderr line before returning each sampled token."""

    def __init__(self, *, malformed_at: int | None = None) -> None:
        super().__init__()
        self._generated: dict[int, int] = {}
        self._malformed_at = malformed_at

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
            if self._malformed_at == generated:
                line = f"PICK {event.slot} {generated} {event.a} {event.a}:nan\n"
            else:
                line = f"PICK {event.slot} {generated} {event.a} {event.a}:1.5 {event.a + 1}:0.5\n"
            os.write(2, line.encode())

    def poll(self, max_events: int = 256) -> list[Event]:
        events = super().poll(max_events)
        self._write_picks(events)
        return events


def test_engine_tape_produces_uninterrupted_and_restored_evidence():
    tape = vl.EngineTape(MockEngine(), open_config(slots=1, context=128, checkpoints=2), SETTINGS, IDENTITY)
    try:
        prefix = tuple(range(1, 21))
        tail = (30, 31, 32, 33)
        fresh = tape.run(prefix, tail)
        assert fresh.processed_rows == len(prefix) + len(tail)
        assert fresh.prefill_rows == len(prefix)
        assert fresh.checkpoint_identity is None
        assert fresh.elapsed_s is not None
        assert fresh.prefill_s is not None
        assert fresh.prompt_pieces == (len(tail),)
        assert fresh.steps
        assert all(step.scores is None for step in fresh.steps)
        saved = tape.run(prefix, tail, save_to=0)
        assert saved.save_s is not None
        assert saved.save_s >= 0
        restored = tape.run(prefix, tail, restore_from=0)
        assert restored.restored_from == 0
        assert restored.checkpoint_identity == IDENTITY
        other = vt.Identity("A", "a" * 64, "m" * 64, "t" * 64, "p" * 64, "s" * 64, ("Xe2:0", "Xe2:1"))
        cross = tape.run(prefix, tail, restore_from=vt.CheckpointBinding(0, other))
        assert cross.checkpoint_identity == other
        assert any(
            "checkpoint identity" in reason
            for reason in vt.validate_restore(fresh, cross, prefix_len=len(prefix), tail_len=len(tail))
        )
        assert restored.processed_rows == len(tail)
        assert restored.prefill_rows == len(tail)
        assert restored.restores == 1
        assert restored.resets == 1
        assert restored.prompt_pieces == (len(tail),)
    finally:
        tape.close()


def test_live_run_timings_feed_measured_break_even():
    tape = vl.EngineTape(MockEngine(), open_config(slots=1, context=128, checkpoints=2), SETTINGS, IDENTITY)
    try:
        prefix = tuple(range(1, 21))
        tail = (30, 31, 32, 33)
        fresh = tape.run(prefix, tail)
        tape.run(prefix, tail, save_to=0)
        restored = tape.run(prefix, tail, restore_from=0, save_to=1)
        profile = vt.CostProfile.from_runs(fresh, restored)
        assert fresh.prefill_s is not None
        assert restored.save_s is not None
        assert restored.restore_s is not None
        assert profile.prefill_s == fresh.prefill_s
        assert profile.save_s == restored.save_s
        assert profile.restore_s == restored.restore_s
        break_even = profile.break_even()
        assert break_even is None or break_even >= 1
    finally:
        tape.close()


def test_engine_tape_consumes_audit_picks_with_request_identity():
    tape = vl.EngineTape(PickingEngine(), open_config(slots=1, context=128, checkpoints=2), SETTINGS, IDENTITY)
    try:
        prefix = tuple(range(1, 21))
        tail = (30, 31, 32, 33)
        fresh = tape.run(prefix, tail, request_id="req-fresh")
        assert fresh.steps
        assert all(step.scores is not None for step in fresh.steps)
        first = fresh.steps[0]
        assert first.scores is not None
        assert first.scores[0] == vt.Score(first.token, 1.5)
        assert [pick.request_id for pick in tape.picks] == ["req-fresh"] * len(fresh.steps)
        tape.run(prefix, tail, save_to=0, request_id="req-save")
        restored = tape.run(prefix, tail, restore_from=0, request_id="req-restored")
        assert all(step.scores is not None for step in restored.steps)
        report = vt.evaluate_experiment(
            fresh,
            restored,
            fresh,
            restored,
            restored,
            prefix_len=len(prefix),
            tail_len=len(tail),
            checkpoint_id=0,
        )
        assert report.equivalent
        assert report.break_even_n is None or report.break_even_n >= 1
    finally:
        tape.close()


def test_missing_or_malformed_pick_leaves_that_step_unknown():
    tape = vl.EngineTape(
        PickingEngine(malformed_at=1), open_config(slots=1, context=128, checkpoints=2), SETTINGS, IDENTITY
    )
    try:
        fresh = tape.run(tuple(range(1, 21)), (30, 31, 32, 33), request_id="req-bad")
        assert fresh.steps
        assert fresh.steps[0].scores is not None
        assert fresh.steps[1].scores is None
        restored = tape.run(tuple(range(1, 21)), (30, 31, 32, 33), request_id="req-bad-2")
        assert any("scores unavailable" in reason for reason in vt.compare_runs(fresh, restored))
    finally:
        tape.close()


def test_audit_picks_are_off_by_default_and_leave_scores_unknown():
    tape = vl.EngineTape(
        PickingEngine(),
        open_config(slots=1, context=128, checkpoints=2),
        SETTINGS,
        IDENTITY,
        audit_picks=False,
    )
    try:
        fresh = tape.run(tuple(range(1, 21)), (30, 31, 32, 33), request_id="req-off")
        assert fresh.steps
        assert all(step.scores is None for step in fresh.steps)
        assert not tape.picks
    finally:
        tape.close()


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

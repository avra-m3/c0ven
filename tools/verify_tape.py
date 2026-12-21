"""Controlled replay tape and checkpoint-restore experiment checks.

A run records unforced target scores and draft proposals before each forced token. Comparisons reject any observed
state, score, work, placement or backing difference and any silent full prefill. Unobserved evidence, or two
uninterrupted runs that differ from each other, gives an unknown outcome. Checkpoint reuse is diagnostic only:
restore resets drafting and omits the last row's logits, so acceptance never enables it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Literal

REUSE_FOR_ACCEPTANCE = False
REUSE_LIMITATIONS = ("restore resets drafting state", "restore omits the last row's logits")


@dataclass(frozen=True)
class Identity:
    """What a checkpoint and run are bound to: arm, binary, model, tokenizer, prefix, settings and device layout."""

    arm: str
    binary_sha256: str
    model_sha256: str
    tokenizer_sha256: str
    prefix_sha256: str
    settings_sha256: str
    devices: tuple[str, ...]


@dataclass(frozen=True)
class CheckpointBinding:
    """A saved checkpoint, the identity that created it and the measured cost of saving it once."""

    checkpoint_id: int
    identity: Identity
    save_s: float | None = None


@dataclass(frozen=True)
class Score:
    """One unforced target candidate recorded before advancing the forced token."""

    token: int
    logit: float


@dataclass(frozen=True)
class Step:
    """One forced continuation position with the unforced scores and draft proposals observed before it advanced."""

    position: int
    token: int
    scores: tuple[Score, ...] | None
    drafts: tuple[int, ...] | None = None


def record_tape(
    prefix: Sequence[int],
    continuation: Sequence[int],
    *,
    score: Callable[[int, tuple[int, ...]], tuple[Score, ...] | None],
    advance: Callable[[int, int], tuple[int, ...]],
) -> tuple[Step, ...]:
    """Record unforced scores and draft proposals before advancing each forced token in order.

    `score(position, tokens_before)` returns the unforced target candidates before the step; `advance(position,
    token)` feeds the fixed token and returns the draft proposals observed. Raising leaves the partial tape out.
    """
    steps: list[Step] = []
    before = list(prefix)
    for offset, token in enumerate(continuation):
        position = len(prefix) + offset
        scores = score(position, tuple(before))
        drafts = advance(position, token)
        steps.append(Step(position, token, scores, drafts))
        before.append(token)
    return tuple(steps)


@dataclass(frozen=True)
class RunEvidence:
    """Everything one uninterrupted or restored continuation measured, including work and cost.

    prompt_pieces are the row counts of the engine's prompt passes for the continuation, None when unobserved.
    resets is the observed reset count, None when the engine reports none.
    """

    identity: Identity
    steps: tuple[Step, ...]
    draft_state: tuple[int, ...] | None
    placement: tuple[str, ...]
    prompt_pieces: tuple[int, ...] | None
    backing: tuple[str, ...]
    verified: int
    accepted: int
    windows: int
    ordinary_steps: int
    processed_rows: int
    prefill_rows: int
    restores: int
    resets: int | None
    restored_from: int | None
    checkpoint_identity: Identity | None = None
    elapsed_s: float | None = None
    prefill_s: float | None = None
    save_s: float | None = None
    restore_s: float | None = None
    decode_s: float | None = None
    reset_s: float | None = None
    load_s: float | None = None


@dataclass(frozen=True)
class CostProfile:
    """Measured costs in seconds for one continuation or process. Every required field must be present and valid."""

    prefill_s: float | None = None
    decode_s: float | None = None
    save_s: float | None = None
    restore_s: float | None = None
    load_s: float | None = None
    fresh_reset_s: float | None = None
    reuse_reset_s: float | None = None
    fresh_extra_s: float | None = None
    reuse_extra_s: float | None = None
    reuse_decode_s: float | None = None
    reuse_prefill_s: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "reuse_decode_s" and value is None:
                value = self.decode_s
                object.__setattr__(self, "reuse_decode_s", value)
            if field.name == "reuse_prefill_s" and value is None:
                value = 0.0
                object.__setattr__(self, "reuse_prefill_s", value)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field.name} must be a finite nonnegative measured duration")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be a finite nonnegative measured duration")
        if (
            self.fresh_slope() == 0
            and self.reuse_slope() == 0
            and self.fresh_intercept() == 0
            and self.reuse_intercept() == 0
        ):
            raise ValueError("costs are all zero")

    def fresh_slope(self) -> float:
        """Per-continuation fresh cost: reset, prefix prefill, decode and overhead. Load is paid once."""
        return (
            cast_float(self.fresh_reset_s)
            + cast_float(self.prefill_s)
            + cast_float(self.decode_s)
            + cast_float(self.fresh_extra_s)
        )

    def fresh_intercept(self) -> float:
        """Cost paid once by the fresh arm: the model load."""
        return cast_float(self.load_s)

    def reuse_slope(self) -> float:
        """Per-continuation reuse cost: reset, restore, prompt work, decode and overhead."""
        return (
            cast_float(self.reuse_reset_s)
            + cast_float(self.restore_s)
            + cast_float(self.reuse_prefill_s)
            + cast_float(self.reuse_decode_s)
            + cast_float(self.reuse_extra_s)
        )

    def reuse_intercept(self) -> float:
        """Cost paid once by the reuse arm: the model load, the prefix and one checkpoint save."""
        return cast_float(self.load_s) + cast_float(self.prefill_s) + cast_float(self.save_s)

    def fresh_s(self, n: int) -> float:
        """One load and N uninterrupted continuations, each paying reset, prefill, decode and overhead."""
        if n < 1:
            raise ValueError("n must be at least 1")
        return self.fresh_intercept() + n * self.fresh_slope()

    def reuse_s(self, n: int) -> float:
        """One load, one prefix, one save and N restores; each pays reset, restore, prompt work, decode and overhead."""
        if n < 1:
            raise ValueError("n must be at least 1")
        return self.reuse_intercept() + n * self.reuse_slope()

    def savings_s(self, n: int) -> float:
        """Fresh minus reuse time at N continuations; positive means reuse is cheaper."""
        return self.fresh_s(n) - self.reuse_s(n)

    def break_even(self) -> int | None:
        """The smallest N with nonnegative savings, or None when reuse never catches up."""
        delta_intercept = self.fresh_intercept() - self.reuse_intercept()
        delta_slope = self.fresh_slope() - self.reuse_slope()
        if self.savings_s(1) >= -1e-12:
            return 1
        if delta_slope <= 0:
            return None
        n = max(2, math.ceil(-delta_intercept / delta_slope - 1e-12))
        while self.savings_s(n) < -1e-12:
            n += 1
        return n

    @classmethod
    def from_runs(
        cls, uninterrupted: RunEvidence, restored: RunEvidence, *, saving: RunEvidence | None = None
    ) -> CostProfile:
        """Derive a profile from measured run timings, rejecting missing, negative or nonfinite durations.

        Elapsed run durations exclude the model load, which is paid once per arm. The checkpoint save is paid once
        by the reuse arm: its cost comes from the saving run when supplied, otherwise from the restored evidence's
        measured save cost. A save measured in the uninterrupted run is removed from its per-continuation extra.
        """

        def value(run: RunEvidence, name: str) -> float:
            raw = getattr(run, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"{name} must be a finite nonnegative measured duration")
            if not math.isfinite(raw) or raw < 0:
                raise ValueError(f"{name} must be a finite nonnegative measured duration")
            return float(raw)

        load = value(uninterrupted, "load_s")
        _ = value(restored, "load_s")
        prefill = value(uninterrupted, "prefill_s")
        fresh_decode = value(uninterrupted, "decode_s")
        fresh_reset = value(uninterrupted, "reset_s")
        fresh_save = value(uninterrupted, "save_s")
        fresh_elapsed = value(uninterrupted, "elapsed_s")
        fresh_parts = prefill + fresh_decode + fresh_reset + fresh_save
        if fresh_parts - fresh_elapsed > 1e-12:
            raise ValueError("uninterrupted elapsed_s is less than its measured parts")
        reuse_prefill = value(restored, "prefill_s")
        save = value(saving, "save_s") if saving is not None else value(restored, "save_s")
        restore = value(restored, "restore_s")
        reuse_reset = value(restored, "reset_s")
        reuse_decode = value(restored, "decode_s")
        reuse_elapsed = value(restored, "elapsed_s")
        reuse_parts = reuse_prefill + restore + reuse_reset + reuse_decode
        if reuse_parts - reuse_elapsed > 1e-12:
            raise ValueError("restored elapsed_s is less than its measured parts")
        return cls(
            prefill_s=prefill,
            decode_s=fresh_decode,
            reuse_decode_s=reuse_decode,
            save_s=save,
            restore_s=restore,
            load_s=load,
            fresh_reset_s=fresh_reset,
            reuse_reset_s=reuse_reset,
            fresh_extra_s=max(0.0, fresh_elapsed - fresh_parts),
            reuse_extra_s=max(0.0, reuse_elapsed - reuse_parts),
            reuse_prefill_s=reuse_prefill,
        )


def cast_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a measured number")
    return float(value)


type ReuseOutcome = Literal["equivalent", "different", "unknown"]


@dataclass(frozen=True)
class ReuseReport:
    """Diagnostic result of the checkpoint experiment. Acceptance never enables checkpoint reuse.

    equivalent is True for equivalent, False for a real difference and None when evidence is unavailable; outcome
    names the same three states explicitly.
    """

    equivalent: bool | None
    reasons: tuple[str, ...]
    break_even_n: int | None
    diagnostic_only: bool = True
    acceptance_allowed: bool = False
    limitations: tuple[str, ...] = REUSE_LIMITATIONS

    @property
    def outcome(self) -> ReuseOutcome:
        """Explicit three-way outcome: equivalent, different or unknown."""
        if self.equivalent is None:
            return "unknown"
        return "equivalent" if self.equivalent else "different"


def identity_differences(a: Identity, b: Identity) -> list[str]:
    """Names of identity fields that differ, including the arm, so cross-arm checkpoint reuse is rejected."""
    out: list[str] = []
    for name in ("arm", "binary_sha256", "model_sha256", "tokenizer_sha256", "prefix_sha256", "settings_sha256"):
        if getattr(a, name) != getattr(b, name):
            out.append(f"identity {name} differs")
    if a.devices != b.devices:
        out.append("device layout differs")
    return out


def compare_runs(expected: RunEvidence, actual: RunEvidence) -> list[str]:
    """Differences in observed state, unforced scores, tokens, drafts, work, placement, prompt pieces and backing.

    Unobserved scores, draft proposals, draft state or prompt pieces produce explicit unavailable reasons, which give
    an unknown outcome.
    """
    reasons = identity_differences(expected.identity, actual.identity)
    if len(expected.steps) != len(actual.steps):
        reasons.append(f"step count {len(actual.steps)} != {len(expected.steps)}")
    for i, (want, got) in enumerate(zip(expected.steps, actual.steps, strict=False)):
        if got.position != want.position:
            reasons.append(f"step {i}: position {got.position} != {want.position}")
        if got.token != want.token:
            reasons.append(f"step {i}: token {got.token} != {want.token}")
        if got.scores is None or want.scores is None:
            reasons.append(f"step {i}: unforced scores unavailable")
        elif got.scores != want.scores:
            reasons.append(f"step {i}: unforced scores differ")
        if got.drafts is None or want.drafts is None:
            reasons.append(f"step {i}: draft proposals unavailable")
        elif got.drafts != want.drafts:
            reasons.append(f"step {i}: draft proposals differ")
    if expected.draft_state is None or actual.draft_state is None:
        reasons.append("draft_state unavailable")
    elif expected.draft_state != actual.draft_state:
        reasons.append("draft_state differs")
    if expected.prompt_pieces is None or actual.prompt_pieces is None:
        reasons.append("prompt pieces unavailable")
    elif expected.prompt_pieces != actual.prompt_pieces:
        reasons.append("prompt_pieces differs")
    for name in ("placement", "backing", "verified", "accepted", "windows", "ordinary_steps"):
        if getattr(expected, name) != getattr(actual, name):
            reasons.append(f"{name} differs")
    return reasons


def validate_restore(
    uninterrupted: RunEvidence,
    restored: RunEvidence,
    *,
    prefix_len: int,
    tail_len: int,
    checkpoint_id: int | None = None,
) -> list[str]:
    """Compare a restored run with an uninterrupted one and reject silent full prefill or missing reset/restore."""
    reasons = compare_runs(uninterrupted, restored)
    if restored.restores < 1:
        reasons.append("no restore was performed")
    if restored.resets is not None and restored.resets < 1:
        reasons.append("no reset was performed")
    if restored.restored_from is None:
        reasons.append("restored checkpoint is unidentified")
    elif checkpoint_id is not None and restored.restored_from != checkpoint_id:
        reasons.append(f"restored checkpoint {restored.restored_from} != {checkpoint_id}")
    if restored.checkpoint_identity is None:
        reasons.append("checkpoint identity missing")
    else:
        reasons.extend(
            f"checkpoint identity: {reason}"
            for reason in identity_differences(restored.identity, restored.checkpoint_identity)
        )
    if restored.prefill_rows >= prefix_len:
        reasons.append(f"silent full prefill: {restored.prefill_rows} prefix rows processed")
    if restored.processed_rows >= prefix_len + tail_len:
        reasons.append(f"silent full prefill: {restored.processed_rows} rows processed for a {tail_len}-row tail")
    if restored.processed_rows > tail_len + 1:
        reasons.append(
            f"processed {restored.processed_rows} rows beyond the {tail_len}-row tail (plus one re-read last row)"
        )
    if restored.processed_rows <= 0:
        reasons.append("restored run processed no rows")
    return reasons


def check_leakage(first_x: RunEvidence, second_x: RunEvidence, other_y: RunEvidence) -> list[str]:
    """Reject leakage between repeated X restores; other_y must come from the same checkpoint (cross-restore Y)."""
    reasons = [f"second continuation: {reason}" for reason in compare_runs(first_x, second_x)]
    for name, run in (("first", first_x), ("second", second_x), ("other", other_y)):
        if run.restores < 1:
            reasons.append(f"{name}: no restore was performed")
        if run.resets is not None and run.resets < 1:
            reasons.append(f"{name}: no reset was performed")
    return reasons


_UNAVAILABLE = (
    "scores unavailable",
    "draft proposals unavailable",
    "draft_state unavailable",
    "prompt pieces unavailable",
)


def _unavailable(reason: str) -> bool:
    return any(marker in reason for marker in _UNAVAILABLE)


def evaluate_experiment(
    uninterrupted_x: RunEvidence,
    restored_x: RunEvidence,
    uninterrupted_y: RunEvidence,
    restored_y: RunEvidence,
    second_x: RunEvidence,
    *,
    control_x: RunEvidence,
    control_y: RunEvidence,
    prefix_len: int,
    tail_len: int,
    checkpoint_id: int | None = None,
) -> ReuseReport:
    """Run the full diagnostic check. Even an equivalent result stays diagnostic only and never authorizes reuse.

    control_x and control_y are second uninterrupted runs of X and Y in the same process. Comparisons are exact, so
    they mean something only when each pair of uninterrupted runs matches exactly; when either pair does not, the
    outcome is unknown, never different. Fresh Y is the first run after the load, so its control also catches a
    cold first run that differs from later ones. A real difference gives equivalent=False; missing evidence gives
    equivalent=None and outcome="unknown", with no break-even number in either case. Run order matters for
    leftovers: fresh Y and its control run before X leaves its tail in the pages, then Y and X are restored from
    X's checkpoint so each sees the other's leftovers; restored_y must be that cross-restore Y, not a checkpoint
    saved again by Y.
    """
    control: list[str] = []
    for label, fresh, again in (("X", uninterrupted_x, control_x), ("Y", uninterrupted_y, control_y)):
        control.extend(f"control {label}: {reason}" for reason in compare_runs(fresh, again))
        if again.restored_from is not None or again.restores:
            control.append(f"control {label}: the control run restored a checkpoint")
    if any(not _unavailable(reason) for reason in control):
        control.append("control: exact comparisons cannot judge the restore")
        return ReuseReport(None, tuple(control), None, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)
    reasons: list[str] = list(control)
    for label, uninterrupted, restored in (("X", uninterrupted_x, restored_x), ("Y", uninterrupted_y, restored_y)):
        reasons.extend(
            f"{label}: {reason}"
            for reason in validate_restore(
                uninterrupted, restored, prefix_len=prefix_len, tail_len=tail_len, checkpoint_id=checkpoint_id
            )
        )
    if restored_x.restored_from != restored_y.restored_from:
        reasons.append(
            f"X and Y restored different checkpoints ({restored_x.restored_from} != {restored_y.restored_from})"
        )
    if restored_x.checkpoint_identity != restored_y.checkpoint_identity:
        reasons.append("X and Y restored checkpoints with different identities")
    reasons.extend(check_leakage(restored_x, second_x, restored_y))
    reasons.extend(f"second X vs uninterrupted: {reason}" for reason in compare_runs(uninterrupted_x, second_x))
    if any(not _unavailable(reason) for reason in reasons):
        return ReuseReport(False, tuple(reasons), None, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)
    if reasons:
        return ReuseReport(None, tuple(reasons), None, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)
    try:
        break_even = CostProfile.from_runs(uninterrupted_x, restored_x).break_even()
    except ValueError as exc:
        return ReuseReport(None, (f"cost: {exc}",), None, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)
    return ReuseReport(True, (), break_even, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)


def measured_break_even(profile: CostProfile, counts: Sequence[int] = (1, 2, 3, 4)) -> tuple[int | None, list[float]]:
    """Observed savings at the supplied continuation counts and the first cheaper count among them."""
    if not counts or any(n < 1 for n in counts):
        raise ValueError("counts must be positive")
    savings = [profile.savings_s(n) for n in counts]
    first = next((n for n, saved in zip(counts, savings, strict=True) if saved >= 0), None)
    return first, savings

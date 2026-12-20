"""Controlled replay tape and checkpoint-restore experiment checks.

A run records unforced target scores and draft proposals before each forced token. Comparisons reject any state,
score, work, placement or backing difference and any silent full prefill. Checkpoint reuse is diagnostic only:
restore resets drafting and omits the last row's logits, so acceptance never enables it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
    drafts: tuple[int, ...] = ()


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
    """Everything one uninterrupted or restored continuation measured, including work and cost."""

    identity: Identity
    steps: tuple[Step, ...]
    draft_state: tuple[int, ...]
    placement: tuple[str, ...]
    prompt_pieces: tuple[int, ...]
    backing: tuple[str, ...]
    verified: int
    accepted: int
    windows: int
    ordinary_steps: int
    processed_rows: int
    prefill_rows: int
    restores: int
    resets: int
    restored_from: int | None
    elapsed_s: float
    prefill_s: float
    save_s: float
    restore_s: float
    decode_s: float
    reset_s: float
    load_s: float


@dataclass(frozen=True)
class CostProfile:
    """Measured costs in seconds for one continuation or process, with optional differing overheads."""

    prefill_s: float
    decode_s: float
    save_s: float
    restore_s: float
    load_s: float = 0.0
    fresh_reset_s: float = 0.0
    reuse_reset_s: float = 0.0
    fresh_extra_s: float = 0.0
    reuse_extra_s: float = 0.0

    def fresh_s(self, n: int) -> float:
        """N uninterrupted continuations, each paying its own load, reset, prefill, decode and overhead."""
        if n < 1:
            raise ValueError("n must be at least 1")
        return n * (self.load_s + self.fresh_reset_s + self.prefill_s + self.decode_s + self.fresh_extra_s)

    def reuse_s(self, n: int) -> float:
        """One prefix, save and N restores, each paying reset, restore, decode and overhead."""
        if n < 1:
            raise ValueError("n must be at least 1")
        return (
            self.load_s
            + self.prefill_s
            + self.save_s
            + n * (self.reuse_reset_s + self.restore_s + self.decode_s + self.reuse_extra_s)
        )

    def savings_s(self, n: int) -> float:
        """Fresh minus reuse time at N continuations; positive means reuse is cheaper."""
        return self.fresh_s(n) - self.reuse_s(n)

    def break_even(self) -> int | None:
        """The smallest N with nonnegative savings, or None when reuse never catches up."""
        a = self.load_s + self.fresh_reset_s + self.prefill_s + self.decode_s + self.fresh_extra_s
        c = self.reuse_reset_s + self.restore_s + self.decode_s + self.reuse_extra_s
        b = self.load_s + self.prefill_s + self.save_s
        if a <= c:
            return 1 if b <= 0 else None
        n = max(1, math.ceil(b / (a - c) - 1e-12))
        while self.savings_s(n) < 0:
            n += 1
        return n


@dataclass(frozen=True)
class ReuseReport:
    """Diagnostic result of the checkpoint experiment. Acceptance never enables checkpoint reuse."""

    equivalent: bool
    reasons: tuple[str, ...]
    break_even_n: int | None
    diagnostic_only: bool = True
    acceptance_allowed: bool = False
    limitations: tuple[str, ...] = REUSE_LIMITATIONS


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
    """Differences in state, unforced scores, tokens, drafts, work, placement, prompt pieces and backing."""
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
        if got.drafts != want.drafts:
            reasons.append(f"step {i}: draft proposals differ")
    for name in (
        "draft_state",
        "placement",
        "prompt_pieces",
        "backing",
        "verified",
        "accepted",
        "windows",
        "ordinary_steps",
    ):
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
    if restored.resets < 1:
        reasons.append("no reset was performed")
    if restored.restored_from is None:
        reasons.append("restored checkpoint is unidentified")
    elif checkpoint_id is not None and restored.restored_from != checkpoint_id:
        reasons.append(f"restored checkpoint {restored.restored_from} != {checkpoint_id}")
    if restored.prefill_rows >= prefix_len:
        reasons.append(f"silent full prefill: {restored.prefill_rows} prefix rows processed")
    if restored.processed_rows >= prefix_len + tail_len:
        reasons.append(f"silent full prefill: {restored.processed_rows} rows processed for a {tail_len}-row tail")
    if restored.processed_rows > tail_len:
        reasons.append(f"processed {restored.processed_rows} rows beyond the {tail_len}-row tail")
    if restored.processed_rows <= 0:
        reasons.append("restored run processed no rows")
    return reasons


def check_leakage(first_x: RunEvidence, second_x: RunEvidence, other_y: RunEvidence) -> list[str]:
    """Reject state leakage between a continuation and a second continuation from the same clean boundary."""
    reasons = [f"second continuation: {reason}" for reason in compare_runs(first_x, second_x)]
    for name, run in (("first", first_x), ("second", second_x), ("other", other_y)):
        if run.restores < 1:
            reasons.append(f"{name}: no restore was performed")
        if run.resets < 1:
            reasons.append(f"{name}: no reset was performed")
    return reasons


def evaluate_experiment(
    uninterrupted_x: RunEvidence,
    restored_x: RunEvidence,
    uninterrupted_y: RunEvidence,
    restored_y: RunEvidence,
    second_x: RunEvidence,
    *,
    prefix_len: int,
    tail_len: int,
    checkpoint_id: int | None = None,
    profile: CostProfile | None = None,
) -> ReuseReport:
    """Run the full diagnostic check. Even an equivalent result stays diagnostic only and never authorizes reuse."""
    reasons: list[str] = []
    for label, uninterrupted, restored in (("X", uninterrupted_x, restored_x), ("Y", uninterrupted_y, restored_y)):
        reasons.extend(
            f"{label}: {reason}"
            for reason in validate_restore(
                uninterrupted, restored, prefix_len=prefix_len, tail_len=tail_len, checkpoint_id=checkpoint_id
            )
        )
    reasons.extend(check_leakage(restored_x, second_x, restored_y))
    reasons.extend(f"second X vs uninterrupted: {reason}" for reason in compare_runs(uninterrupted_x, second_x))
    break_even = profile.break_even() if profile is not None else None
    return ReuseReport(not reasons, tuple(reasons), break_even, True, REUSE_FOR_ACCEPTANCE, REUSE_LIMITATIONS)


def measured_break_even(profile: CostProfile, counts: Sequence[int] = (1, 2, 3, 4)) -> tuple[int | None, list[float]]:
    """Observed savings at the supplied continuation counts and the first cheaper count among them."""
    if not counts or any(n < 1 for n in counts):
        raise ValueError("counts must be positive")
    savings = [profile.savings_s(n) for n in counts]
    first = next((n for n, saved in zip(counts, savings, strict=True) if saved >= 0), None)
    return first, savings

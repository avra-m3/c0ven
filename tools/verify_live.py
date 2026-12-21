"""Turn live engine or HTTP observations into the evidence records the verification checks compare.

The engine tape probe drives the Engine interface (native or mock). The cost helpers convert one measured request
result into an ImageSample or OverheadSample without inventing missing fields.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace

from engine.api.interface import (
    MAX_PAGE_CHANGES,
    PAGE_CELLS,
    Engine,
    EngineFacts,
    Event,
    EventKind,
    OpenConfig,
    PageChange,
    PageOp,
    PromptSpan,
    SlotSettings,
    StepPlan,
)
from tools.verify_costs import Backing, ImageCase, ImageSample, OverheadSample, Phase
from tools.verify_picks import Pick, parse_pick_line
from tools.verify_tape import CheckpointBinding, Identity, RunEvidence, Step


@contextmanager
def _capture_stderr() -> Generator[list[str]]:
    """Capture fd 2 during a run so the core's PICK lines stay tied to that request."""
    lines: list[str] = []
    with tempfile.TemporaryFile() as capture:
        saved = os.dup(2)
        try:
            os.dup2(capture.fileno(), 2)
            yield lines
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            capture.seek(0)
            lines.extend(capture.read().decode(errors="replace").splitlines())


_DRAFT_COUNTERS = ("rounds", "layer_runs", "layer_drafts", "lookup_runs", "lookup_drafts")
"""Engine counters that move only when drafts are verified."""


@dataclass
class EngineTape:
    """Runs one fixed prefix and continuation on one Engine and records the observed RunEvidence.

    Drafting must be off (empty config.draft_dir): PICK scores cover only produce(), and drafting changes restore
    work counters. Each run also checks the engine's draft counters and raises if any moved, so an engine opened
    elsewhere with drafting cannot pass. With drafting off there is no draft state or proposal, so those fields are
    recorded as observed empty (a target checkpoint carries no draft KV). Prompt pieces are the row counts of the
    engine's prompt-pass timing records for the continuation, None when it recorded none. The engine has no reset
    counter, so resets stay None. With audit_picks true, ENGINE_AUDIT_PICKS=1 is set only around
    engine open; the core logs PICK candidate scores at each sampling point in produce(), before the sampled token
    advances. The interface cannot force a token other than the model's sample, and PICK lines do not cover forced
    prompt rows or draft-round tokens emitted outside produce(); a step without a matching PICK keeps scores None
    and comparisons give an unknown outcome. Because PICK formatting runs under the engine lock, use audit_picks
    false for timed runs and merge scored steps from a separate scored run.
    """

    engine: Engine
    config: OpenConfig
    settings: SlotSettings
    identity: Identity
    timeout_s: float = 120.0
    audit_picks: bool = False
    opened_facts: EngineFacts | None = None
    opened_load_s: float | None = None

    def __post_init__(self) -> None:
        if self.config.draft_dir:
            raise ValueError(
                "EngineTape requires drafting off: open the engine with an empty draft_dir so PICK covers every "
                "sampled step and restore work counters are comparable"
            )
        self._owns_engine = self.opened_facts is None
        if self.opened_facts is not None:
            if self.opened_load_s is None or self.opened_load_s < 0:
                raise ValueError("opened_load_s must be a measured nonnegative duration")
            self.facts = self.opened_facts
            self.load_s = self.opened_load_s
        else:
            previous = os.environ.get("ENGINE_AUDIT_PICKS")
            if self.audit_picks:
                os.environ["ENGINE_AUDIT_PICKS"] = "1"
            try:
                start = time.monotonic()
                self.facts = self.engine.open(self.config)
                self.load_s = time.monotonic() - start
            finally:
                if self.audit_picks:
                    if previous is None:
                        os.environ.pop("ENGINE_AUDIT_PICKS", None)
                    else:
                        os.environ["ENGINE_AUDIT_PICKS"] = previous
        self._serial = 0
        self._runs = 0
        self._checkpoint_len: dict[int, int] = {}
        self.checkpoints: dict[int, CheckpointBinding] = {}
        self.picks: list[Pick] = []

    def close(self) -> None:
        if self._owns_engine:
            self.engine.close()

    @staticmethod
    def _rows(stats: Mapping[str, object]) -> int:
        total = 0
        for key in ("prompt_rows", "window_rows"):
            value = stats.get(key)
            if type(value) is int:
                total += value
        return total

    @staticmethod
    def _drain_timing(engine: Engine) -> list[int]:
        """Read every pending timing record; return the row counts of the prompt passes among them."""
        rows: list[int] = []
        while True:
            records = engine.read_timing(4096)
            rows.extend(int(aux) for aux in records["aux"] if int(aux) > 0)
            if len(records) < 4096:
                return rows

    def _events(self, engine: Engine, events: list[Event]) -> None:
        for event in events:
            if event.kind in (EventKind.ERROR, EventKind.STALLED):
                raise RuntimeError(f"engine event {event.kind.name} on slot {event.slot}: {event.a}")

    def _wait(self, engine: Engine, kind: EventKind) -> list[Event]:
        deadline = time.monotonic() + self.timeout_s
        seen: list[Event] = []
        while time.monotonic() < deadline:
            events = engine.wait(0.1)
            if not events:
                events = engine.poll()
            self._events(engine, events)
            seen.extend(events)
            if any(event.kind == kind for event in events):
                return seen
        raise TimeoutError(f"engine did not emit {kind.name}")

    def _plan(
        self, engine: Engine, spans: list[PromptSpan], changes: list[PageChange], until: EventKind
    ) -> list[Event]:
        self._serial += 1
        engine.submit(StepPlan(self._serial, prompt=spans, pages=changes, kv_free=0))
        return self._wait(engine, until)

    def run(
        self,
        prefix: Sequence[int],
        tail: Sequence[int],
        *,
        restore_from: int | CheckpointBinding | None = None,
        save_to: int | None = None,
        request_id: str | None = None,
    ) -> RunEvidence:
        """Run one continuation, optionally restoring from or saving to a checkpoint on slot 0.

        A saved checkpoint is bound to this tape's identity. Restoring a checkpoint saved by another identity is
        recorded as such and rejected by the comparisons, not silently relabelled. request_id names the run's typed
        pick events and defaults to a unique arm/index label.
        """
        if not prefix or not tail:
            raise ValueError("prefix and tail must be non-empty")
        if request_id is None:
            self._runs += 1
            request_id = f"{self.identity.arm}:{self._runs}"
        if not request_id.strip():
            raise ValueError("request_id must be nonempty")
        binding: CheckpointBinding | None = None
        if isinstance(restore_from, CheckpointBinding):
            binding = restore_from
            restore_id: int | None = restore_from.checkpoint_id
        elif restore_from is not None:
            restore_id = restore_from
            binding = self.checkpoints.get(restore_from)
            if binding is None:
                raise ValueError(f"restore checkpoint {restore_from} has no saved binding")
        else:
            restore_id = None
        if len(prefix) + len(tail) + self.settings.max_new > self.config.max_context:
            raise ValueError("prefix, tail and max_new exceed the configured context")
        engine = self.engine
        prompt = tuple(prefix) + tuple(tail)
        before = asdict(engine.stats())
        started = time.monotonic()
        captured: list[str] = []
        with _capture_stderr() if self.audit_picks else nullcontext(captured) as captured:
            admit_start = time.monotonic()
            engine.admit(0, self.settings, prompt)
            reset_s = time.monotonic() - admit_start
            restore_s = 0.0
            if restore_id is not None:
                restore_start = time.monotonic()
                engine.restore(0, restore_id)
                engine.poll()
                restore_s = time.monotonic() - restore_start
            pages_start = time.monotonic()
            pages = (len(prompt) + self.settings.max_new + PAGE_CELLS - 1) // PAGE_CELLS
            for first in range(0, pages, MAX_PAGE_CHANGES):
                changes = [
                    PageChange(PageOp.ASSIGN, 0, logical, logical)
                    for logical in range(first, min(first + MAX_PAGE_CHANGES, pages))
                ]
                self._plan(engine, [], changes, EventKind.STEP_DONE)
            reset_s += time.monotonic() - pages_start
            prefill_s = 0.0
            save_s = 0.0
            prefill_rows = 0
            if restore_id is None:
                prefill_start = time.monotonic()
                self._plan(engine, [PromptSpan(0, 0, len(prefix), False)], [], EventKind.PROMPT_DONE)
                prefill_s = time.monotonic() - prefill_start
                prefix_stats = asdict(engine.stats())
                prefill_rows = self._rows(prefix_stats) - self._rows(before)
            if save_to is not None:
                save_start = time.monotonic()
                engine.checkpoint(0, save_to)
                self._wait(engine, EventKind.CHECKPOINT_DONE)
                self._checkpoint_len[save_to] = len(prefix)
                save_s = time.monotonic() - save_start
                self.checkpoints[save_to] = CheckpointBinding(save_to, self.identity, save_s)
            self._drain_timing(engine)
            decode_start = time.monotonic()
            collected = self._plan(engine, [PromptSpan(0, len(prefix), len(tail), True)], [], EventKind.FINISHED)
            collected.extend(engine.poll())
            decode_s = time.monotonic() - decode_start
            engine.release(0)
            tail_pieces = self._drain_timing(engine)
            after = asdict(engine.stats())
            delta = {key: after.get(key, 0) - before.get(key, 0) for key in after}
            drafted = [key for key in _DRAFT_COUNTERS if delta.get(key, 0)]
            if drafted:
                moved = ", ".join(drafted)
                raise RuntimeError(f"drafting observed during a tape run ({moved}); open with drafting off")
            processed_rows = self._rows(after) - self._rows(before)
            if restore_id is not None:
                prefill_rows = processed_rows
        picks: list[Pick] = []
        if self.audit_picks:
            for line in captured:
                pick = parse_pick_line(line, request_id=request_id)
                if pick is not None:
                    picks.append(pick)
                elif line.strip():
                    sys.stderr.write(line + "\n")
            sys.stderr.flush()
        self.picks.extend(picks)
        by_key: dict[tuple[int, int], Pick | None] = {}
        for pick in picks:
            key = (pick.slot, pick.generated)
            by_key[key] = None if key in by_key else pick
        steps: list[Step] = []
        seen_tokens: dict[int, int] = {}
        for event in collected:
            if event.kind != EventKind.TOKEN:
                continue
            slot = int(event.slot)
            generated = seen_tokens.get(slot, 0)
            seen_tokens[slot] = generated + 1
            pick = by_key.get((slot, generated))
            scores = pick.scores if pick is not None and pick.token == event.a else None
            steps.append(Step(int(event.b), int(event.a), scores, ()))
        evidence_save_s = save_s if save_to is not None else (binding.save_s if binding is not None else 0.0)
        # The restores counter is the only restore movement the engine reports; a no-op restore leaves it at zero
        # and validate_restore rejects the run. The engine reports no reset count.
        restores = int(delta.get("restores", 0))
        return self._evidence(
            identity=self.identity,
            steps=tuple(steps),
            prefix_len=len(prefix),
            tail_len=len(tail),
            restored_from=restore_id,
            checkpoint_identity=binding.identity if binding is not None else None,
            pieces=tuple(tail_pieces) if tail_pieces else None,
            prefill_rows=prefill_rows,
            processed_rows=processed_rows,
            prefill_s=prefill_s,
            save_s=evidence_save_s,
            restore_s=restore_s,
            reset_s=reset_s,
            decode_s=decode_s,
            elapsed_s=time.monotonic() - started,
            restores=restores,
            resets=None,
            delta=delta,
            placement=(
                f"cards={self.facts.cards}",
                f"experts_cached={after.get('experts_cached', 0)}",
                f"experts_floor={after.get('experts_floor', 0)}",
            ),
        )

    def _evidence(
        self,
        *,
        identity: Identity,
        steps: tuple[Step, ...],
        prefix_len: int,
        tail_len: int,
        restored_from: int | None,
        checkpoint_identity: Identity | None,
        pieces: tuple[int, ...] | None,
        prefill_rows: int,
        processed_rows: int,
        prefill_s: float,
        save_s: float | None,
        restore_s: float,
        reset_s: float,
        decode_s: float,
        elapsed_s: float,
        restores: int,
        resets: int | None,
        delta: Mapping[str, int],
        placement: tuple[str, ...],
    ) -> RunEvidence:
        facts = self.facts
        backing = ("arena_hugetlb",) if getattr(facts, "arena_huge_bytes", 0) else ("arena_ordinary",)
        verified = int(delta.get("layer_drafts", 0)) + int(delta.get("lookup_drafts", 0))
        accepted = int(delta.get("layer_accepted", 0)) + int(delta.get("lookup_accepted", 0))
        return RunEvidence(
            identity=identity,
            steps=steps,
            draft_state=(),
            placement=placement,
            prompt_pieces=pieces,
            backing=backing,
            verified=verified,
            accepted=accepted,
            windows=int(delta.get("rounds", 0)),
            ordinary_steps=int(delta.get("steps", 0)),
            processed_rows=processed_rows,
            prefill_rows=prefill_rows,
            restores=restores,
            resets=resets,
            restored_from=restored_from,
            checkpoint_identity=checkpoint_identity,
            elapsed_s=elapsed_s,
            prefill_s=prefill_s,
            save_s=save_s,
            restore_s=restore_s,
            decode_s=decode_s,
            reset_s=reset_s,
            load_s=self.load_s,
        )


def merge_scored(timed: RunEvidence, scored: RunEvidence) -> RunEvidence:
    """Return timed evidence with scored steps, after checking both runs observed the same state and tokens.

    Timed runs use PICK off so formatting under the engine lock does not inflate timings; scored runs use PICK on.
    Missing scores in the scored run stay None and keep the comparison outcome unknown.
    """
    if timed.identity != scored.identity:
        raise ValueError("timed and scored runs have different identities")
    for name in (
        "draft_state",
        "placement",
        "prompt_pieces",
        "backing",
        "verified",
        "accepted",
        "windows",
        "ordinary_steps",
        "processed_rows",
        "prefill_rows",
        "restores",
        "resets",
        "restored_from",
        "checkpoint_identity",
    ):
        if getattr(timed, name) != getattr(scored, name):
            raise ValueError(f"timed and scored runs differ in {name}")
    if [(step.position, step.token) for step in timed.steps] != [(step.position, step.token) for step in scored.steps]:
        raise ValueError("timed and scored runs produced different tokens or positions")
    return replace(timed, steps=scored.steps)


def image_sample_from_result(
    case: ImageCase,
    result: Mapping[str, object],
    *,
    binary_sha256: str,
    load_ns: int | None,
    samples: int = 1,
    backing: Backing | None = None,
    phase: Phase | None = None,
    encoder_ns: int | None = None,
) -> ImageSample:
    """Turn one measured HTTP request result into an ImageSample.

    Result labels are never trusted for backing, phase or encoder time: callers pass those only when the engine or
    frontend observed them, otherwise they stay None.
    """
    request_ns = result.get("request_ns")
    cached = result.get("cached_tokens")
    finish = result.get("finish")
    return ImageSample(
        key=case.key,
        binary_sha256=binary_sha256,
        backing=backing if backing in ("default", "staged") else None,
        phase=phase if phase in ("cold-encode", "repeat-encode", "cache-hit") else None,
        encoder_ns=encoder_ns if type(encoder_ns) is int and encoder_ns >= 0 else None,
        request_ns=request_ns if type(request_ns) is int and request_ns >= 0 else None,
        load_ns=load_ns,
        cached_tokens=cached if type(cached) is int and cached >= 0 else None,
        finish=finish if isinstance(finish, str) else None,
        samples=samples if type(samples) is int and samples > 0 else 0,
    )


def overhead_sample_from_results(
    name: str,
    results: Sequence[Mapping[str, object]],
    *,
    binary_sha256: str,
    collection: bool,
    metric: str = "request_ns",
) -> OverheadSample:
    """Collect one named metric from measured request results into an OverheadSample."""
    values: list[int] = []
    for result in results:
        value = result.get(metric)
        if type(value) is not int or value < 0:
            raise ValueError(f"{metric}: missing or invalid measured duration")
        values.append(value)
    return OverheadSample(name, binary_sha256, collection, {metric: tuple(values)})

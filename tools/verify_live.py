"""Turn live engine or HTTP observations into the evidence records the verification checks compare.

The engine tape probe drives the Engine interface (native or mock). The cost helpers convert one measured request
result into an ImageSample or OverheadSample without inventing missing fields.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

from engine.api.interface import (
    MAX_PAGE_CHANGES,
    PAGE_CELLS,
    Engine,
    Event,
    EventKind,
    OpenConfig,
    PageChange,
    PageOp,
    PromptSpan,
    SlotSettings,
    StepPlan,
)
from tools.verify_costs import ImageCase, ImageSample, OverheadSample
from tools.verify_tape import CheckpointBinding, Identity, RunEvidence, Step


@dataclass
class EngineTape:
    """Runs one fixed prefix and continuation on one Engine and records the observed RunEvidence.

    The engine interface does not expose unforced target scores or draft proposals, so live steps carry None scores
    and no drafts; comparisons keep reporting them as unavailable instead of accepting the run.
    """

    engine: Engine
    config: OpenConfig
    settings: SlotSettings
    identity: Identity
    timeout_s: float = 120.0

    def __post_init__(self) -> None:
        start = time.monotonic()
        self.facts = self.engine.open(self.config)
        self.load_s = time.monotonic() - start
        self._serial = 0
        self._checkpoint_len: dict[int, int] = {}
        self.checkpoints: dict[int, CheckpointBinding] = {}

    def close(self) -> None:
        self.engine.close()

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
    ) -> RunEvidence:
        """Run one continuation, optionally restoring from or saving to a checkpoint on slot 0.

        A saved checkpoint is bound to this tape's identity. Restoring a checkpoint saved by another identity is
        recorded as such and rejected by the comparisons, not silently relabelled.
        """
        if not prefix or not tail:
            raise ValueError("prefix and tail must be non-empty")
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
        processed_rows = 0
        tail_pieces: list[int] = []
        if restore_id is not None:
            prefill_rows = 0
        else:
            prefill_start = time.monotonic()
            events = self._plan(engine, [PromptSpan(0, 0, len(prefix), False)], [], EventKind.PROMPT_DONE)
            prefill_s = time.monotonic() - prefill_start
            for event in events:
                if event.kind == EventKind.PROMPT_DONE:
                    prefill_rows += event.b
                    processed_rows += event.b
        if save_to is not None:
            save_start = time.monotonic()
            engine.checkpoint(0, save_to)
            self._wait(engine, EventKind.CHECKPOINT_DONE)
            self._checkpoint_len[save_to] = len(prefix)
            self.checkpoints[save_to] = CheckpointBinding(save_to, self.identity)
            save_s = time.monotonic() - save_start
        decode_start = time.monotonic()
        collected = self._plan(engine, [PromptSpan(0, len(prefix), len(tail), True)], [], EventKind.FINISHED)
        collected.extend(engine.poll())
        decode_s = time.monotonic() - decode_start
        for event in collected:
            if event.kind == EventKind.PROMPT_DONE:
                tail_pieces.append(event.b)
                processed_rows += event.b
        if restore_id is not None:
            prefill_rows = processed_rows
        engine.release(0)
        after = asdict(engine.stats())
        delta = {key: after.get(key, 0) - before.get(key, 0) for key in after}
        steps = tuple(
            Step(int(event.b), int(event.a), None, ()) for event in collected if event.kind == EventKind.TOKEN
        )
        return self._evidence(
            identity=self.identity,
            steps=steps,
            prefix_len=len(prefix),
            tail_len=len(tail),
            restored_from=restore_id,
            checkpoint_identity=binding.identity if binding is not None else None,
            pieces=tuple(tail_pieces),
            prefill_rows=prefill_rows,
            processed_rows=processed_rows,
            prefill_s=prefill_s,
            save_s=save_s,
            restore_s=restore_s,
            reset_s=reset_s,
            decode_s=decode_s,
            elapsed_s=self.load_s + time.monotonic() - started,
            delta=delta,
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
        pieces: tuple[int, ...],
        prefill_rows: int,
        processed_rows: int,
        prefill_s: float,
        save_s: float,
        restore_s: float,
        reset_s: float,
        decode_s: float,
        elapsed_s: float,
        delta: Mapping[str, int],
    ) -> RunEvidence:
        facts = self.facts
        placement = (f"cards={facts.cards}", f"experts={facts.experts_cached}")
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
            restores=int(delta.get("restores", 0)) or (1 if restored_from is not None else 0),
            resets=1,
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


def image_sample_from_result(
    case: ImageCase,
    result: Mapping[str, object],
    *,
    binary_sha256: str,
    load_ns: int | None,
    samples: int = 1,
) -> ImageSample:
    """Turn one measured HTTP request result into an ImageSample, keeping unknown observations None."""
    request_ns = result.get("request_ns")
    cached = result.get("cached_tokens")
    encoder = result.get("encoder_ns")
    finish = result.get("finish")
    backing = result.get("backing")
    phase = result.get("phase")
    return ImageSample(
        key=case.key,
        binary_sha256=binary_sha256,
        backing=cast(Any, backing) if backing in ("default", "staged") else None,
        phase=cast(Any, phase) if phase in ("cold-encode", "repeat-encode", "cache-hit") else None,
        encoder_ns=encoder if type(encoder) is int and encoder >= 0 else None,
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

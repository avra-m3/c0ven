"""Private verification events and measurements for one scenario. None means unavailable."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Literal, get_args

from tools.verify_judge import WORK_COUNTERS

type Kind = Literal["start", "warm-up", "request", "scenario_counters", "end", "failure", "guard"]
type Json = str | int | float | bool | list[Json] | dict[str, Json] | None


@dataclass(frozen=True, kw_only=True)
class Event:
    """One private JSONL record. IDs name the plan, arm, configuration and scenario.

    Attempt, block, leg and sequence are nonnegative indices. UTC is ISO 8601; monotonic_ns
    is local to the run clock. Each request carries an instance ID and mode. Payload holds
    kind-specific JSON, including both raw snapshots once on the scenario counters event.
    """

    version: int
    kind: Kind
    plan_id: str
    attempt: int
    block: int
    leg: int
    arm: str
    config: str
    scenario: str
    sequence: int
    utc: str
    monotonic_ns: int
    payload: dict[str, Json]
    request_instance: str | None = None
    mode: str | None = None

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1 or self.kind not in get_args(Kind.__value__):
            raise ValueError("unknown event version or kind")
        for index in (self.attempt, self.block, self.leg, self.sequence, self.monotonic_ns):
            if type(index) is not int or index < 0:
                raise ValueError("invalid event index or clock")
        for name in (self.plan_id, self.arm, self.config, self.scenario, self.utc):
            if type(name) is not str or not name.strip():
                raise ValueError("missing event identifier or timestamp")
        if datetime.fromisoformat(self.utc).utcoffset() != timedelta(0):
            raise ValueError("expected UTC timestamp")
        stream = self.kind == "request" or self.request_instance is not None or self.mode is not None
        if stream and not all(type(s) is str and s.strip() for s in (self.request_instance, self.mode)):
            raise ValueError("stream requires request instance and mode")
        if type(self.payload) is not dict:
            raise ValueError("expected event payload object")

    def to_json(self) -> str:
        """Encode one record without the newline. Nonfinite numbers raise ValueError."""
        return json.dumps(asdict(self), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> Event:
        """Decode one record. Reject malformed or unsupported events with ValueError."""
        try:
            event = cls(**json.loads(line))
            event.to_json()  # json.loads also accepts nonfinite numbers.
            return event
        except TypeError as exc:
            raise ValueError("invalid event fields") from exc


# engine_stats: steps verify no drafts. Swaps count experts, swap_ns times swap rounds.
# Prompt chunks count prompt-path calls; the count says nothing about their order.
COUNTERS = (
    "layer_drafts",
    "layer_accepted",
    "lookup_drafts",
    "lookup_accepted",
    "rounds",
    "round_ns",
    "steps",
    "step_ns",
    "swaps",
    "swap_ns",
    "prompt_ns",
    "prompt_rows",
    "prompt_chunks",
)


@dataclass(frozen=True)
class Snapshot:
    """A process lifetime ID (unique across restarts) and its /metrics core object."""

    process: str
    core: Mapping[str, object]


@dataclass(frozen=True)
class Acceptance:
    """Draft counts and accepted fraction for one source. A zero denominator has no rate."""

    accepted: int | None
    verified: int | None
    rate: float | None


@dataclass(frozen=True)
class Work:
    """Group-wide counter changes, reasons by unavailable counter and both sources' acceptance.

    Windows count shared draft rounds once, regardless of how many slots participated.
    """

    deltas: dict[str, int | None]
    reasons: dict[str, str]
    layer: Acceptance
    lookup: Acceptance
    accepted_per_window: float | None
    wall_ms_per_window: float | None


def scenario_work(before: Snapshot, after: Snapshot, *, fixed: bool = False) -> Work:
    """Subtract cumulative counters around one group, retaining independent valid evidence."""
    counters = (*COUNTERS, *WORK_COUNTERS, "swapped_out_pages") if fixed else COUNTERS
    deltas: dict[str, int | None] = dict.fromkeys(counters)
    reasons: dict[str, str] = {}
    for key in deltas:
        a, b = before.core.get(key), after.core.get(key)
        if not before.process.strip() or before.process != after.process:
            reasons[key] = "missing or changed process identity"
        elif a is None or b is None:
            reasons[key] = "missing counter"
        elif type(a) is not int or type(b) is not int or min(a, b) < 0:
            reasons[key] = "invalid counter"
        elif b < a:
            reasons[key] = "counter decreased"
        else:
            deltas[key] = b - a

    def source(name: str) -> Acceptance:
        accepted, verified = f"{name}_accepted", f"{name}_drafts"
        for counts in (before.core, after.core, deltas):
            a, v = counts.get(accepted), counts.get(verified)
            if type(a) is int and type(v) is int and a > v:
                for key in (accepted, verified):
                    reasons.setdefault(key, "accepted exceeds verified")
                    deltas[key] = None
                break
        n, d = deltas[accepted], deltas[verified]
        return Acceptance(n, d, n / d if n is not None and d else None)

    layer, lookup = source("layer"), source("lookup")
    rounds, ns = deltas["rounds"], deltas["round_ns"]
    accepted = None
    if rounds and layer.accepted is not None and lookup.accepted is not None:
        accepted = (layer.accepted + lookup.accepted) / rounds
    wall = ns / rounds / 1e6 if rounds and ns is not None else None
    return Work(deltas, reasons, layer, lookup, accepted, wall)


@dataclass(frozen=True)
class WorkFinding:
    """Two different explanations kept apart: fewer accepted drafts versus a same-answer swap stall."""

    cheaper_windows_fewer_accepted: bool
    same_answer_swap_stall: bool
    notes: tuple[str, ...]


def diagnose_work(
    before: Work,
    after: Work,
    *,
    same_output: bool | None,
    elapsed_before_s: float | None = None,
    elapsed_after_s: float | None = None,
) -> WorkFinding:
    """Separate cheaper verification windows with fewer accepted tokens from a same-answer swap stall.

    Only observed counters and elapsed times are used. Unknown inputs leave the corresponding finding false.
    """
    notes: list[str] = []
    cheaper = False
    if (
        before.accepted_per_window is not None
        and after.accepted_per_window is not None
        and before.wall_ms_per_window is not None
        and after.wall_ms_per_window is not None
        and after.accepted_per_window < before.accepted_per_window
        and after.wall_ms_per_window < before.wall_ms_per_window
    ):
        cheaper = True
        notes.append("verification windows are cheaper but accept fewer drafts")
    swap_before = before.deltas.get("swap_ns")
    swap_after = after.deltas.get("swap_ns")
    elapsed_up = elapsed_before_s is not None and elapsed_after_s is not None and elapsed_after_s > elapsed_before_s
    swap_up = swap_before is not None and swap_after is not None and swap_after > swap_before
    stall = bool(same_output is True and elapsed_up and swap_up)
    if stall:
        notes.append("same output took longer while expert swap time rose")
    return WorkFinding(cheaper, stall, tuple(notes))


@dataclass(frozen=True)
class Chunk:
    """Client arrival in monotonic ns and number of output tokens (zero for metadata)."""

    arrival_ns: int
    tokens: int


@dataclass(frozen=True)
class Stream:
    """One client's send, ordered chunks and finish on a shared monotonic clock in ns.

    Optional emission times are one source timestamp per completion token in ns on
    the source's own clock. Do not borrow client arrival times for missing emissions.
    """

    send_ns: int
    chunks: Sequence[Chunk]
    finish_ns: int
    emissions_ns: Sequence[int] | None = None


@dataclass(frozen=True)
class ClientStream:
    """Output-only arrival times on the client's monotonic clock, in ns.

    SSE reports the completion count in a separate usage record, never per chunk.
    A missing count still permits measuring the arrival gaps and group elapsed time.
    """

    send_ns: int
    arrivals_ns: Sequence[int]
    finish_ns: int
    completion_tokens: int | None


@dataclass(frozen=True)
class Gaps:
    """Count and nearest-rank percentiles (one-based ceil(p * count)) of consecutive gaps in ns."""

    count: int
    p50: int | None
    p95: int | None
    p99: int | None
    maximum: int | None


def _gaps(times: Sequence[int]) -> Gaps | None:
    gaps = sorted(b - a for a, b in pairwise(times))
    if not gaps:
        return Gaps(0, None, None, None, None)
    if gaps[0] < 0:
        return None

    def rank(percent: int) -> int:
        return gaps[(percent * len(gaps) - 1) // 100]

    return Gaps(len(gaps), rank(50), rank(95), rank(99), gaps[-1])


@dataclass(frozen=True)
class Timing:
    """Completion count, time to first output, legacy decode rate and separate gap samples."""

    tokens: int | None
    ttft_ns: int | None
    decode_tokens_per_s: float | None
    chunk_gaps_ns: Gaps | None
    emission_gaps_ns: Gaps | None


def stream_timing(stream: Stream | ClientStream) -> Timing:
    """Measure output chunks only. Client times must be nonnegative integer ns in order.

    Negative or noninteger token counts raise ValueError. Incomplete source timestamps
    yield no emission sample. Decode needs a positive first-to-last output span.
    """
    if isinstance(stream, ClientStream):
        tokens = stream.completion_tokens
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("invalid completion token count")
        arrivals = all_times = stream.arrivals_ns
        emissions = None
    else:
        if any(type(c.tokens) is not int or c.tokens < 0 for c in stream.chunks):
            raise ValueError("invalid chunk token count")
        tokens = sum(c.tokens for c in stream.chunks)
        emissions = stream.emissions_ns
        arrivals = [c.arrival_ns for c in stream.chunks if c.tokens]
        all_times = [c.arrival_ns for c in stream.chunks]
    source = _gaps(emissions) if emissions is not None and len(emissions) == tokens else None
    times = [stream.send_ns, *all_times, stream.finish_ns]
    if any(type(t) is not int or t < 0 for t in times) or any(b < a for a, b in pairwise(times)):
        return Timing(tokens, None, None, None, source)
    first = arrivals[0] - stream.send_ns if arrivals else None
    span = arrivals[-1] - arrivals[0] if arrivals else 0
    decode = (tokens - 1) * 1e9 / span if span > 0 and tokens else None
    return Timing(tokens, first, decode, _gaps(arrivals), source)


@dataclass(frozen=True)
class Group:
    """Per-stream timings in input order, elapsed group time and combined completion rate."""

    timings: tuple[Timing, ...]
    makespan_ns: int | None
    tokens_per_s: float | None


def group_timing(streams: Sequence[Stream | ClientStream]) -> Group:
    """Count all completions from earliest send to latest finish. See stream_timing for errors."""
    timings = tuple(map(stream_timing, streams))
    if not streams or any(t.chunk_gaps_ns is None for t in timings):
        return Group(timings, None, None)
    span = max(s.finish_ns for s in streams) - min(s.send_ns for s in streams)
    counts = [t.tokens for t in timings if t.tokens is not None]
    rate = sum(counts) * 1e9 / span if span and len(counts) == len(timings) else None
    return Group(timings, span, rate)

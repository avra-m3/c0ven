"""Estimate one verification run from local history. All durations are seconds; None means unknown."""

from dataclasses import asdict, dataclass
from itertools import groupby
from math import isfinite
from pathlib import Path
from typing import Literal

from tools.verify_files import digest, encode, parse, publish, raw, require

type Arm = Literal["A", "B"]
type Seconds = float | None
_ORDERS: dict[str, tuple[Arm, ...]] = {"ABBA": ("A", "B", "B", "A"), "AB": ("A", "B"), "B": ("B",)}


@dataclass(frozen=True)
class Profile:
    """Private timing identity. Use physical devices in selection order and effective affinity.
    Include the transport path and build recipe. Leave the whole profile unset if any part is unknown.
    """

    host: str
    devices: tuple[str, ...]
    driver: str
    runtime: str
    affinity: str
    transport: str
    build: str

    def __post_init__(self) -> None:
        fields = (self.host, *self.devices, self.driver, self.runtime, self.affinity, self.transport, self.build)
        if not self.devices or len(set(self.devices)) != len(self.devices) or not all(s.strip() for s in fields):
            raise ValueError("need a complete profile with distinct devices")


@dataclass(frozen=True)
class Setup:
    """Shared leg contract. Config identifies model, arguments and placement, seed the initial
    cache and scheduler state, warmup the warm-up and settle policy. Each arm occurrence starts fresh.
    Use AB for paired checks without repeats and B for candidate-only checks.
    """

    config: str
    seed: str
    warmup: str
    arms: Literal["ABBA", "AB", "B"] = "ABBA"

    def __post_init__(self) -> None:
        if self.arms not in _ORDERS or not all(s.strip() for s in (self.config, self.seed, self.warmup)):
            raise ValueError("invalid leg setup")


@dataclass(frozen=True)
class Case:
    """Unique workload ID (including fixture revision), leg setup, coverage requirement and reason.
    Set share only for excerpts qualified to follow one another. Cold and state-changing cases stand alone.
    """

    workload: str
    setup: Setup
    mandatory: bool
    reason: str
    share: bool = False

    @property
    def scenario(self) -> str:
        """Server scenario, retaining the original prompt tags for an isolated control."""
        return self.workload.removeprefix("isolated:")


def groups(cases: tuple[Case, ...]) -> tuple[tuple[Case, ...], ...]:
    """Pack adjacent compatible cases in input order. Reject duplicate or unnamed work and missing reasons."""
    if len({case.workload for case in cases}) != len(cases) or any(
        not case.workload.strip() or not case.reason.strip() for case in cases
    ):
        raise ValueError("each case needs a unique workload and a reason")
    # An optional excerpt must never make a required block too expensive to start.
    return tuple(
        tuple(run) for _, run in groupby(cases, key=lambda c: (c.setup, c.mandatory, None if c.share else c.workload))
    )


@dataclass(frozen=True)
class Leg:
    """Non-overlapping elapsed times for one arm. Requests spans the ordered group, including concurrency."""

    load: Seconds
    settle: Seconds
    warmup: Seconds
    requests: Seconds


@dataclass(frozen=True)
class History:
    """Local estimates for one profile. Builds cost once per arm. Leg keys include exact workload order;
    standalone timings cannot predict the effects of running two excerpts together. Final is the cost of
    the tests required after all blocks. Suites holds their individual costs in execution order when known.
    """

    profile: Profile
    builds: dict[Arm, Seconds]
    legs: dict[tuple[Setup, tuple[str, ...], Arm], Leg]
    final: Seconds = None
    suites: tuple[float, ...] = ()


@dataclass(frozen=True)
class Block:
    """Cases in leg order, fresh leg estimates in execution order, newly charged builds, block cost
    including those builds and cumulative selected time including prior elapsed time. A deferred block
    shows what adding it would cost and why it was left uncovered.
    """

    cases: tuple[Case, ...]
    legs: tuple[Leg | None, ...]
    builds: tuple[tuple[Arm, Seconds], ...]
    seconds: Seconds
    cumulative: Seconds
    deferred: str | None


@dataclass(frozen=True)
class Final:
    """Required tests after all blocks: estimate, cumulative selected time and the reason if they do not fit."""

    seconds: Seconds
    cumulative: Seconds
    deferred: str | None


@dataclass(frozen=True)
class Budget:
    """All blocks, mandatory target excess (zero if within target), and additional seconds needed
    to cover all deferred work, counting missing builds once. Unknown totals are None. Final is None
    when no final tests are outstanding.
    """

    blocks: tuple[Block, ...]
    overrun: Seconds
    remaining: Seconds
    final: Final | None = None

    @property
    def uncovered(self) -> tuple[Case, ...]:
        """Every deferred case, including optional work, in plan order."""
        return tuple(case for block in self.blocks if block.deferred for case in block.cases)


@dataclass(frozen=True)
class Deferral:
    """One uncovered block (None for the final tests), its budget reason and estimated duration in seconds."""

    block: int | None
    reason: str
    estimate_s: Seconds


@dataclass(frozen=True)
class Decision:
    """Time budget at a decision, in seconds. An empty deferred list records an explicit cap increase."""

    attempts: int
    cap: Seconds
    used_s: float
    remaining_s: Seconds
    deferred: tuple[Deferral, ...]


def decisions(root: Path) -> list[Decision]:
    """Read ordered, write-once decisions belonging to the frozen comparison. Reject gaps and changed records."""
    rows: list[Decision] = []
    count = len(list(root.glob("budget-*.json")))
    if not count:
        return rows
    previous = digest(raw(root / "plan.json"))
    for index in range(1, count + 1):
        data = raw(root / f"budget-{index}.json")
        row = parse(data)
        require(
            row.pop("sha256", None) == digest(encode(row)) and row.pop("previous", None) == previous,
            "changed budget decision",
        )
        previous = digest(data)
        try:
            row["deferred"] = tuple(Deferral(**item) for item in row["deferred"])
            rows.append(Decision(**row))
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid budget decision") from exc
    return rows


def record(root: Path, decision: Decision) -> None:
    """Append a deferral or cap increase under the run lock. Existing evidence is never overwritten."""
    count = len(decisions(root))
    previous = root / (f"budget-{count}.json" if count else "plan.json")
    row = dict(asdict(decision), previous=digest(raw(previous)))
    publish(root / f"budget-{count + 1}.json", encode(dict(row, sha256=digest(encode(row)))))


def _sum(*values: Seconds) -> Seconds:
    total = 0.0
    for value in values:
        if value is None:
            continue
        if not isfinite(value) or value < 0 or not isfinite(total + value):
            raise ValueError("expected finite nonnegative seconds")
        total += value
    return None if None in values else total


@dataclass(frozen=True)
class _Estimate:
    cases: tuple[Case, ...]
    legs: tuple[Leg | None, ...]
    seconds: Seconds
    arms: frozenset[Arm]


def _estimate(run: tuple[Case, ...], history: History | None) -> _Estimate:
    setup = run[0].setup
    names = tuple(c.workload for c in run)
    arms = _ORDERS[setup.arms]
    legs = tuple(history.legs.get((setup, names, a)) if history else None for a in arms)
    seconds = _sum(*(_sum(leg.load, leg.settle, leg.warmup, leg.requests) if leg else None for leg in legs))
    return _Estimate(run, legs, seconds, frozenset(arms))


def plan(
    cases: tuple[Case, ...],
    profile: Profile | None,
    history: History | None,
    *,
    target: float,
    cap: Seconds = None,
    elapsed: float = 0,
    built: frozenset[Arm] = frozenset(),
    completed: frozenset[tuple[Case, ...]] = frozenset(),
    final: bool = False,
) -> Budget:
    """Plan outstanding cases against a soft target and optional hard cap, both in total seconds.
    On resume pass the original cases, actual elapsed lock time, verified builds and whole recovered
    groups. Removing cases before grouping could join two formerly separate blocks. Missing or mismatched
    history gives unknown costs. Keep mandatory blocks past the target; stop at the first mandatory
    block that cannot fit the cap. Optional work must fit alongside all mandatory work.
    Set final while the tests after the blocks are outstanding. They are the last mandatory work.
    Raises ValueError for invalid cases or negative or nonfinite durations.
    """
    _sum(target, elapsed)
    _sum(cap)
    matched = history if profile is not None and history and history.profile == profile else None
    builds = matched.builds if matched else {}
    ordered = groups(cases)
    if not completed.issubset(ordered):
        raise ValueError("expected complete groups from this plan")
    estimates = tuple(_estimate(run, matched) for run in ordered if run not in completed)
    arms: tuple[Arm, ...] = ("A", "B")

    def setup_cost(needed: set[Arm] | frozenset[Arm]) -> Seconds:
        return _sum(*(builds.get(a) for a in arms if a in needed and a not in built))

    required: set[Arm] = set()
    reserved: Seconds = elapsed
    for estimate in estimates:
        if estimate.cases[0].mandatory:
            required.update(estimate.arms)
            reserved = _sum(reserved, estimate.seconds)
    last = matched.final if matched else None
    if final:
        reserved = _sum(reserved, last)

    mandatory = _sum(reserved, setup_cost(required))
    overrun = None if mandatory is None else max(0.0, mandatory - target)
    selected = set(built)
    pending: set[Arm] = set()
    remaining: Seconds = 0
    cumulative: Seconds = elapsed
    blocks: list[Block] = []
    stopped = False
    for estimate in estimates:
        case = estimate.cases[0]
        needed = estimate.arms
        cost = estimate.seconds
        charges: tuple[tuple[Arm, Seconds], ...] = tuple((a, builds.get(a)) for a in arms if a in needed - selected)
        seconds = _sum(cost, setup_cost(needed - selected))
        finish = _sum(cumulative, seconds)
        reason = None
        if stopped:
            reason = "not reached after mandatory block"
        elif cap is not None and (finish is None or finish > cap):
            reason = "unknown cost under hard cap" if finish is None else "hard cap"
            stopped = case.mandatory
        elif not case.mandatory:
            projected = _sum(reserved, cost, setup_cost(required | selected | needed))
            if projected is None:
                reason = "unknown total"
            elif projected > target or (cap is not None and projected > cap):
                reason = "exceeds budget with mandatory work"
            else:
                reserved = _sum(reserved, cost)
        if reason:
            pending.update(needed)
            remaining = _sum(remaining, cost)
        else:
            selected.update(needed)
            cumulative = finish
        blocks.append(Block(estimate.cases, estimate.legs, charges, seconds, cumulative, reason))
    tests = None
    if final:
        finish = _sum(cumulative, last)
        reason = None
        if stopped:
            reason = "not reached after mandatory block"
        elif cap is not None and (finish is None or finish > cap):
            reason = "unknown cost under hard cap" if finish is None else "hard cap"
        if reason:
            remaining = _sum(remaining, last)
        tests = Final(last, cumulative if reason else finish, reason)
    return Budget(tuple(blocks), overrun, _sum(remaining, setup_cost(pending - selected)), tests)

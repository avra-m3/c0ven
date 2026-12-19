"""Select case templates from offline comparisons on one profile. No timing thresholds live here."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

type Direction = Literal["loss", "gain", "clear"]
type Outcome = Literal["detected", "missed", "false flag", "clear", "inconclusive", "unknown"]


@dataclass(frozen=True)
class Setup:
    """One shareable batch. Total load seconds and fresh processes include both arms and all repeats."""

    seconds: float | None
    processes: int | None

    def __post_init__(self) -> None:
        if self.seconds is not None and (not math.isfinite(self.seconds) or self.seconds < 0):
            raise ValueError("invalid setup time")
        if self.processes is not None and self.processes < 0:
            raise ValueError("negative process count")


@dataclass(frozen=True)
class Case:
    """Named template, setup key, measured marginal seconds across all legs, protected metrics,
    routine classes and whether required in this scope. None means unmeasured.
    """

    name: str
    setup: str
    seconds: float | None
    protects: frozenset[str]
    routine: frozenset[str] = frozenset()
    required: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.setup or not self.protects:
            raise ValueError("case needs a name, setup and protected behaviour")
        if self.seconds is not None and (not math.isfinite(self.seconds) or self.seconds <= 0):
            raise ValueError("invalid case time")


@dataclass(frozen=True)
class Target:
    """One incident and metric. Expected clear denotes a control."""

    incident: str
    metric: str
    expected: Direction


@dataclass(frozen=True)
class Flag:
    """Recorded decision in the metric's preferred direction and its evidence reference."""

    direction: Direction | Literal["inconclusive"]
    source: str


@dataclass(frozen=True)
class Cell:
    """Case by target, including absent evidence. None means no recorded flag."""

    case: Case
    target: Target
    flag: Flag | None
    outcome: Outcome

    @property
    def wrong_direction(self) -> bool:
        """An opposite sign for an expected effect, distinct from finding no effect."""
        return self.outcome == "missed" and self.flag is not None and self.flag.direction in ("gain", "loss")

    @property
    def unchecked_control(self) -> bool:
        """An applicable control without a conclusive decision."""
        return (
            self.target.expected == "clear"
            and self.target.metric in self.case.protects
            and self.outcome in ("unknown", "inconclusive")
        )


@dataclass(frozen=True)
class Evidence:
    """Incident columns and their source repositories for one partition.

    Flags are keyed by (case name, incident, metric). Omit missing observations.
    Use the same canonical incident and repository IDs across partitions.
    """

    targets: tuple[Target, ...]
    repositories: frozenset[str]
    flags: Mapping[tuple[str, str, str], Flag]

    def table(self, cases: tuple[Case, ...]) -> tuple[Cell, ...]:
        """Return every cell. Reject ambiguous columns, invalid directions or unmatched evidence."""
        columns = {(t.incident, t.metric) for t in self.targets}
        directions = ("loss", "gain", "clear")
        if len(columns) != len(self.targets) or any(
            not t.incident or not t.metric or t.expected not in directions for t in self.targets
        ):
            raise ValueError("invalid or duplicate target")
        cells: list[Cell] = []
        remaining = set(self.flags)
        for case in cases:
            for target in self.targets:
                key = case.name, target.incident, target.metric
                flag = self.flags.get(key)
                remaining.discard(key)
                if flag is None:
                    outcome: Outcome = "unknown"
                elif not flag.source.strip() or flag.direction not in (*directions, "inconclusive"):
                    raise ValueError(f"invalid flag: {key}")
                elif target.metric not in case.protects:
                    raise ValueError(f"unprotected metric: {key}")
                elif flag.direction == "inconclusive":
                    outcome = "inconclusive"
                elif target.expected == "clear":
                    outcome = "clear" if flag.direction == "clear" else "false flag"
                else:
                    outcome = "detected" if flag.direction == target.expected else "missed"
                cells.append(Cell(case, target, flag, outcome))
        if remaining:
            raise ValueError(f"unmatched evidence: {sorted(remaining)}")
        return tuple(cells)


@dataclass(frozen=True)
class Replay:
    """Simulated serial lock minutes to decision and fresh processes, including repeats. First loss is the
    end of the first completed case that detected one. A missing cost propagates as None.
    Unresolved targets lack a conclusive answer or have an unchecked applicable control.
    wrong_direction retains each opposing flag even if another case detected the target.
    """

    minutes: float | None
    processes: int | None
    first_loss_seconds: float | None
    detected: frozenset[Target]
    missed: frozenset[Target]
    unresolved: frozenset[Target]
    false_flags: tuple[Cell, ...]
    wrong_direction: tuple[Cell, ...]
    missing_classes: frozenset[str]


def _tested(cells: tuple[Cell, ...]) -> set[Case]:
    return {c.case for c in cells if c.outcome in ("detected", "clear")}


def _replay(
    cases: tuple[Case, ...], setups: Mapping[str, Setup], cells: tuple[Cell, ...], classes: frozenset[str]
) -> Replay:
    elapsed: float | None = 0
    processes: int | None = 0
    first_loss = None
    selected = [c for c in cells if c.case in cases]
    detected = frozenset(c.target for c in selected if c.outcome == "detected")
    missed = frozenset(c.target for c in selected if c.outcome == "missed") - detected
    unresolved = frozenset(c.target for c in cells) - detected - missed
    unresolved -= {c.target for c in selected if c.outcome in ("clear", "false flag")}
    unresolved |= {c.target for c in selected if c.unchecked_control}
    tested = _tested(cells)
    loaded: set[str] = set()
    for case in cases:
        if case.setup not in loaded:
            loaded.add(case.setup)
            setup = setups[case.setup]
            elapsed = None if elapsed is None or setup.seconds is None else elapsed + setup.seconds
            processes = None if processes is None or setup.processes is None else processes + setup.processes
        elapsed = None if elapsed is None or case.seconds is None else elapsed + case.seconds
        if case in tested:
            classes -= case.routine
        if first_loss is None and any(
            c.case == case and c.outcome == "detected" and c.target.expected == "loss" for c in selected
        ):
            first_loss = elapsed
    return Replay(
        None if elapsed is None else elapsed / 60,
        processes,
        first_loss,
        detected,
        missed,
        unresolved,
        tuple(c for c in selected if c.outcome == "false flag"),
        tuple(c for c in selected if c.wrong_direction),
        classes,
    )


@dataclass(frozen=True)
class Selection:
    """Frozen proposal and training table. Original and proposed costs are simulations.
    Gaps include targets that no eligible case could detect. No replacement is authorised here.
    """

    cases: tuple[Case, ...]
    original: tuple[Case, ...]
    proposed: tuple[Case, ...]
    setups: tuple[tuple[str, Setup], ...]
    classes: frozenset[str]
    repositories: frozenset[str]
    table: tuple[Cell, ...]
    before: Replay
    after: Replay

    def validate(self, unseen: Evidence) -> Validation:
        """Replay once on separate incidents and repositories. Reject overlap; never refit.

        Time and process estimates use the frozen training costs for both suites.
        """
        if self.repositories & unseen.repositories or {c.target.incident for c in self.table} & {
            t.incident for t in unseen.targets
        }:
            raise ValueError("held-out evidence overlaps selection")
        table = unseen.table(self.cases)
        setups = dict(self.setups)
        before = _replay(self.original, setups, table, self.classes)
        after = _replay(self.proposed, setups, table, self.classes)
        reasons: list[str] = []
        if not unseen.targets or not any(t.expected == "loss" for t in unseen.targets):
            reasons.append("no held-out regression")
        needs_split = self.classes or self.repositories or unseen.repositories
        if needs_split and (not self.repositories or not unseen.repositories):
            reasons.append("missing repository split")
        selected = [c for c in (*self.table, *table) if c.case in self.proposed]
        controls = {(c.case.name, c.target.metric) for c in selected if c.outcome == "clear"}
        detections = {(c.case.name, c.target.metric) for c in selected if c.outcome == "detected"}
        for name, metric in sorted(detections - controls):
            reasons.append(f"missing clear control for {name}: {metric}")
        if not controls and not detections:
            reasons.append("no control")
        for label, replay in (("selection", self.after), ("held-out", after)):
            if replay.missed or replay.unresolved or replay.false_flags:
                reasons.append(f"{label} gaps or false flags")
            if replay.wrong_direction:
                reasons.append(f"{label} wrong-direction flags")
            if replay.missing_classes:
                reasons.append(f"{label} routine classes lack evidence")
        return Validation(table, before, after, tuple(reasons), self.original if reasons else self.proposed)


@dataclass(frozen=True)
class Validation:
    """Held-out table and simulations. Retain the original suite on any listed blocker."""

    table: tuple[Cell, ...]
    before: Replay
    after: Replay
    blockers: tuple[str, ...]
    retain: tuple[Case, ...]


def select(
    cases: tuple[Case, ...],
    setups: Mapping[str, Setup],
    original: tuple[str, ...],
    classes: frozenset[str],
    training: Evidence,
    *,
    planned_order: tuple[str, ...] | None = None,
) -> Selection:
    """Freeze a proposal for one profile from templates, batch costs, old execution order,
    required routine classes and training evidence. Both suites must include all mandatory cases.
    planned_order lists all pool names in intended run order; skip unselected cases. By default
    keep original order and append new names alphabetically. Pool order only breaks selection ties.
    Raise ValueError for inconsistent inputs. Unknown added time and false controls exclude optional cases.
    """
    index = {case.name: case for case in cases}
    required = [case for case in cases if case.required]
    if not cases or len(index) != len(cases) or any(case.setup not in setups for case in cases):
        raise ValueError("empty pool, duplicate case or missing setup")
    if (
        not original
        or len(set(original)) != len(original)
        or set(original) - index.keys()
        or any(c.name not in original for c in required)
    ):
        raise ValueError("invalid original suite")
    baseline = tuple(index[name] for name in original)
    if planned_order is None:
        planned_order = (*original, *sorted(index.keys() - set(original)))
    if len(planned_order) != len(index) or set(planned_order) != index.keys():
        raise ValueError("planned order must list each case once")
    table = training.table(cases)
    hits = {case: {c.target for c in table if c.case == case and c.outcome == "detected"} for case in cases}
    excluded = {c.case for c in table if c.outcome == "false flag"}
    tested = _tested(table)
    routine_classes = {case: case.routine & classes if case in tested else frozenset[str]() for case in cases}
    controls = {(c.case, c.target.metric) for c in table if c.outcome == "clear"}
    unsupported = {c.case for c in table if c.outcome == "detected" and (c.case, c.target.metric) not in controls}
    blocked = {c.case for c in table if c.unchecked_control or c.wrong_direction}

    def coverage(group: list[Case]) -> tuple[set[Target], set[str]]:
        return {t for c in group for t in hits[c]}, {k for c in group for k in routine_classes[c]}

    chosen = required.copy()
    while True:
        covered, routine = coverage(chosen)
        scores: dict[Case, tuple[bool, bool, float, float]] = {}
        for case in cases:
            if case in chosen or case in excluded or case.seconds is None:
                continue
            setup = 0 if any(c.setup == case.setup for c in chosen) else setups[case.setup].seconds
            # Multiple incidents of the same kind count once per step. Pruning still checks every incident.
            added = len({(t.metric, t.expected) for t in hits[case] - covered}) + len(routine_classes[case] - routine)
            if added and setup is not None:
                cost = case.seconds + setup
                # Keep unique evidence visible even when no supported alternative exists.
                scores[case] = case not in blocked, case not in unsupported, added / cost, -cost
        if not scores:
            break
        chosen.append(max(scores, key=scores.__getitem__))

    for case in reversed(chosen.copy()):
        smaller = [c for c in chosen if c != case]
        if not case.required and coverage(smaller) == coverage(chosen):
            chosen = smaller
    proposed = tuple(index[name] for name in planned_order if index[name] in chosen)
    return Selection(
        cases,
        baseline,
        proposed,
        tuple(setups.items()),
        classes,
        training.repositories,
        table,
        _replay(baseline, setups, table, classes),
        _replay(proposed, setups, table, classes),
    )

"""Decide which fresh comparisons still need a block. No execution or clock access."""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import mean

from tools.verify_judge import Block, Claim, Correctness, Cost, Decision, Evidence, Family, Finding, HardLimit, judge


@dataclass(frozen=True)
class Request:
    """One request cost. Use the same metric name for all requests measuring it in a group.

    Marked is an optional screening threshold in loss effect units, independent of
    the approved margin. Fixed work requires matching work even if served rates are comparable.
    """

    metric: str
    cost: Cost
    marked: float | None = None
    fixed_work: bool = False


@dataclass(frozen=True)
class Observation:
    """One request's ABBA legs, comparison errors and observed work or output differences."""

    block: Block
    errors: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()


@dataclass(frozen=True)
class Round:
    """One complete block, identified by its unique receipt. Host errors affect every request.

    Keep diagnostics outside this history. A trace supplied as timing invalidates the group.
    Profile binds a receipt to the observed timing identity.
    """

    receipt: str
    readings: Mapping[str, Observation]
    host_errors: tuple[str, ...] = ()
    traced: bool = False
    profile: str | None = None


@dataclass(frozen=True)
class Group:
    """Globally keyed request costs sharing a fixed block count and estimated seconds per block.

    History starts with the original block, in execution order. Validated names the costs
    with independent blocks and validated variability. None for seconds means unknown time.
    """

    requests: Mapping[str, Request]
    seconds: float | None
    history: tuple[Round, ...]
    validated: frozenset[str]


@dataclass(frozen=True)
class Review:
    """Judge result, one next block per eligible group, pending investigations and reasons to wait.

    Repeat keys follow plan order; each value names the reason. Recompute after every block.
    Warnings identify isolated block losses, separate from full-history investigations.
    """

    decision: Decision
    repeat: Mapping[str, str]
    investigate: tuple[str, ...]
    stopped: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def success(self) -> bool:
        """A numerical pass alone cannot settle an outstanding investigation."""
        return self.decision.success and not self.investigate and not self.stopped


def _check(group: Group) -> int:
    counts = {r.cost.blocks for r in group.requests.values()}
    if len(counts) != 1 or not group.validated.issubset(group.requests):
        raise ValueError("need one fixed count and declared validation keys per group")
    count = counts.pop()
    if type(count) is not int or count < 1:
        raise ValueError("invalid block count")
    if group.seconds is not None and (not math.isfinite(group.seconds) or group.seconds <= 0):
        raise ValueError("invalid block estimate")
    kinds: dict[str, str] = {}
    for key, request in group.requests.items():
        if not key.strip() or not request.metric.strip():
            raise ValueError("empty request or metric")
        if kinds.setdefault(request.metric, request.cost.kind) != request.cost.kind:
            raise ValueError("inconsistent metric direction or units")
        if request.marked is not None and (not math.isfinite(request.marked) or request.marked < 0):
            raise ValueError("invalid screening threshold")
    return count


def _evidence(group: Group, key: str, receipts: Counter[str], profile: str) -> Evidence:
    blocks: list[Block] = []
    errors: list[str] = []
    differences: list[str] = []
    for row in group.history:
        if not row.receipt.strip() or receipts[row.receipt] != 1:
            errors.append(f"missing or reused receipt: {row.receipt}")
        if row.traced:
            errors.append(f"{row.receipt}: traced timing")
        obs = row.readings.get(key)
        if obs is None:
            errors.append(f"{row.receipt}: missing request")
            continue
        blocks.append(obs.block)
        errors.extend(obs.errors)
        differences.extend(obs.differences)
        if obs.differences and group.requests[key].fixed_work:
            errors.append(f"{row.receipt}: different work")
    return Evidence(
        tuple(blocks),
        key in group.validated,
        tuple(error for row in group.history for error in row.host_errors),
        tuple(errors),
        tuple(row.receipt for row in group.history),
        tuple(differences),
        profile,
    )


def _screen(
    name: str,
    group: Group,
    findings: Mapping[str, Finding],
    investigate: list[str],
    stopped: list[str],
    *,
    warnings: list[str],
) -> str | None:
    # A screen can prompt investigation without enough samples for inference.
    by_metric: dict[str, list[tuple[float, ...]]] = {}
    marked: list[tuple[str, float | None]] = []
    for key, request in group.requests.items():
        finding = findings[key]
        data = finding.evidence
        values = tuple(e.value for e in finding.effects if e.value is not None)
        rows = by_metric.setdefault(request.metric, [])
        if data.host_errors or data.comparison_errors or len(values) != len(group.history):
            stopped.append(f"{key}: invalid comparison")
            rows.append(())
            continue
        rows.append(values)
        if request.marked is not None:
            for i, loss in enumerate(values):
                if loss > request.marked:
                    marked.append((key, values[i + 1] if i + 1 < len(values) else None))
        if request.cost.kind == "acceptance" and values and mean(values) > 0 and finding.regression != "clear":
            investigate.append(f"{key}: falling acceptance")
    for metric, rows in by_metric.items():
        if not all(rows):
            continue
        if all(mean(row) > 0 for row in rows):
            investigate.append(f"{name}: {metric} worse on every request")
        else:
            for index, column in enumerate(zip(*rows, strict=True), 1):
                if min(column) > 0:
                    warnings.append(f"{name}: block {index}: {metric} worse on every request in this block")
    if not marked:
        return None
    key, confirmation = marked[0]
    if len(marked) > 1:
        investigate.append(f"{name}: multiple marked losses")
    elif confirmation is None:
        return key
    elif confirmation <= 0:
        # The next planned block was the sole confirmation. Keep both in the fixed sample.
        return None
    else:
        investigate.append(f"{key}: still worse on confirmation")
    if len(group.history) < group.requests[key].cost.blocks:
        stopped.append(f"{name}: marked loss confirmation already used")
    return None


def review(
    groups: Mapping[str, Group],
    family: Family,
    claim: Claim | None,
    *,
    profile: str,
    remaining_seconds: float,
    coverage_errors: tuple[str, ...],
    gates: Mapping[str, Correctness],
    required_limits: tuple[str, ...],
    limits: Mapping[str, HardLimit],
) -> Review:
    """Judge one observed profile and reserve estimates against remaining hard-cap seconds.

    Supply mandatory external coverage gaps, all correctness gates, required ceiling names
    and independent limit observations as for judge(). Only started groups can repeat.
    Raise ValueError for inconsistent plans, undeclared costs or invalid budgets.
    """
    if not profile.strip() or not math.isfinite(remaining_seconds) or remaining_seconds < 0:
        raise ValueError("need profile and finite nonnegative time remaining")
    receipts = Counter(row.receipt for group in groups.values() for row in group.history)
    bound = {row.profile is not None for group in groups.values() for row in group.history}
    if len(bound) > 1:
        raise ValueError("mixed bound and unbound observations")
    plan: dict[str, Cost] = {}
    evidence: dict[str, Evidence] = {}
    counts: dict[str, int] = {}
    for name, group in groups.items():
        if any(row.profile is not None and row.profile != profile for row in group.history):
            raise ValueError("different observation profile")
        if not name.strip() or any(row.readings.keys() - group.requests.keys() for row in group.history):
            raise ValueError("empty group name or undeclared reading")
        counts[name] = _check(group)
        for key, request in group.requests.items():
            if key in plan:
                raise ValueError("duplicate request cost")
            plan[key] = request.cost
            evidence[key] = _evidence(group, key, receipts, profile)
    decision = judge(
        plan,
        evidence,
        family,
        claim,
        coverage_errors=coverage_errors,
        gates=gates,
        required_limits=required_limits,
        limits=limits,
    )
    stopped: list[str] = []
    investigate: list[str] = []
    warnings: list[str] = []
    repeat: dict[str, str] = {}
    if coverage_errors or decision.correctness != "pass" or decision.regression == "regressed":
        stopped.append("mandatory coverage, gate or regression stop")
    if any(data.host_errors for data in evidence.values()):
        stopped.append("host validation failed")
    if decision.benefit == "no meaningful gain":
        stopped.append("primary gain ruled out")
    halt = bool(stopped)
    for name, group in groups.items():
        count = len(group.history)
        local: list[str] = []
        confirmation = _screen(name, group, decision.findings, investigate, local, warnings=warnings)
        stopped.extend(local)
        if not count:
            stopped.append(f"{name}: not started")
            continue
        if count >= counts[name]:
            if confirmation:
                investigate.append(f"{confirmation}: marked loss without room for confirmation")
            if any(
                decision.findings[key].regression == "inconclusive" or decision.findings[key].benefit == "inconclusive"
                for key in group.requests
            ):
                stopped.append(f"{name}: unresolved at fixed block cap")
            continue
        if halt or local:
            stopped.append(f"{name}: {counts[name] - count} blocks outstanding")
        elif group.seconds is None or group.seconds > remaining_seconds:
            estimate = "unknown" if group.seconds is None else f"{group.seconds} seconds"
            stopped.append(f"{name}: {counts[name] - count} blocks outstanding, time per block: {estimate}")
        else:
            repeat[name] = f"confirm marked loss: {confirmation}" if confirmation else "finish fixed sample"
            remaining_seconds -= group.seconds
        if confirmation and name not in repeat:
            investigate.append(f"{confirmation}: marked loss awaiting confirmation")
    return Review(decision, repeat, tuple(investigate), tuple(stopped), tuple(warnings))

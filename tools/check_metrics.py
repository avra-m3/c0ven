"""Reproduce saved check timings. A leg contributes at most once to each scenario."""

import math
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tools.check import Run
from tools.check_evidence import Evidence, Record, Row, Source

type Population = Literal["candidate", "historical", "paired", "diagnostic"]
type Output = tuple[str, str, str]  # mode, request id, streamed text and tool data sha (not a token trace)


@dataclass(frozen=True)
class Range:
    """Number of observations and their median and extremes, all None for an empty sample except count."""

    count: int
    median: float | None
    minimum: float | None
    maximum: float | None


@dataclass
class Sample:
    """One scenario in a process. Rows retain source lines; stored runs have only anonymous requests.
    Rates are accepted/verified by draft source. Failure includes process failure. Legacy seconds is
    max request duration, not makespan for staggered starts. First token is in seconds, decode in tokens/s.
    """

    run: int | None
    arm: str | None
    rows: list[Row]
    requests: list[Record]
    failed: bool
    rates: dict[str, float | None]
    seconds: float | None
    first_token: float | None
    decode: float | None
    ttft_count: int
    decode_count: int


@dataclass
class Arm:
    """Contributing legs, failure count, timing ranges in Sample units and draft rate ranges by source."""

    legs: list[Sample]
    failed: int
    seconds: Range
    first_token: Range
    decode: Range
    rates: dict[str, Range]


@dataclass(frozen=True)
class Delta:
    """Percent change from A to B, preferred direction and reason if unavailable."""

    percent: float | None
    better: Literal["lower", "higher"]
    reason: str | None


@dataclass
class Comparison:
    """Arms by recorded name (None if unknown) and timing deltas by metric."""

    arms: dict[str | None, Arm]
    deltas: dict[str, Delta]


@dataclass(frozen=True)
class Group:
    """One population, configuration and scenario. Keep separate investigations and suspect sources apart."""

    population: Population
    config: str | None
    scenario: str | None
    investigation: Path | None


@dataclass
class Metrics:
    """All legs first, counts by output and arm, shared request timings and legs matching on every output."""

    all_legs: Comparison
    outputs: dict[Output, dict[str | None, int]]
    shared: dict[Output, Comparison]
    matching: dict[tuple[Output, ...], Comparison]


def _number(value: object) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) else None


def _sample(run: int | None, arm: str | None, rows: list[Row], requests: list[Record], failed: bool) -> Sample:
    rates: dict[str, float | None] = {}
    for row in rows:
        if row.kind != "aggregate":
            continue
        acceptance = row.data["draft_acceptance"]
        if not isinstance(acceptance, dict):
            continue
        for name, raw in cast(Record, acceptance).items():
            if not isinstance(raw, dict):
                rates[name] = None
                continue
            counts = cast(Record, raw)
            verified = _number(counts.get("verified"))
            rates[name] = _number(counts.get("rate")) if verified and verified > 0 else None

    durations = [v for r in requests if (v := _number(r.get("seconds"))) is not None]
    ttfts = [_number(r.get("ttft")) for r in requests]
    speeds = [v for r in requests if (v := _number(r.get("decode_tps")))]
    # Run uses zero for missing TTFT and an empty rate list. Keep its display values, but
    # distinguish them from observations when summarising legs.
    return Sample(
        run,
        arm,
        rows,
        requests,
        failed,
        rates,
        max(durations, default=None) if len(durations) == len(requests) else None,
        max((t or 0.0 for t in ttfts), default=None),
        statistics.fmean(speeds) if speeds else (0.0 if requests else None),
        sum(t is not None for t in ttfts),
        len(speeds),
    )


def _range(values: Iterable[float | None]) -> Range:
    data = [v for v in values if v is not None]
    return Range(len(data), statistics.median(data) if data else None, min(data, default=None), max(data, default=None))


def _arm(legs: list[Sample]) -> Arm:
    sources = sorted({name for leg in legs for name in leg.rates})
    return Arm(
        legs,
        sum(leg.failed for leg in legs),
        _range(leg.seconds for leg in legs),
        _range(leg.first_token for leg in legs if leg.ttft_count),
        _range(leg.decode for leg in legs if leg.decode_count),
        {name: _range(leg.rates.get(name) for leg in legs) for name in sources},
    )


def _compare(legs: list[Sample], population: Population) -> Comparison:
    grouped: dict[str | None, list[Sample]] = {}
    for leg in legs:
        grouped.setdefault(leg.arm, []).append(leg)
    arms = {arm: _arm(samples) for arm, samples in grouped.items()}
    deltas: dict[str, Delta] = {}
    for metric in ("seconds", "first_token", "decode"):
        reason = next((f"missing arm {arm}" for arm in ("A", "B") if arm not in arms), None)
        percent = None
        if not reason and population != "paired":
            reason = "unpaired evidence"
        if not reason:
            a, b = (getattr(arms[arm], metric).median for arm in ("A", "B"))
            if a is None or b is None:
                reason = "missing median"
            elif not a:
                reason = "zero baseline"
            else:
                percent = 100 * (b / a - 1)
        deltas[metric] = Delta(percent, "higher" if metric == "decode" else "lower", reason)
    return Comparison(arms, deltas)


def _metrics(legs: list[Sample], population: Population) -> Metrics:
    outputs: dict[Output, dict[str | None, int]] = {}
    by_output: dict[Output, list[Sample]] = {}
    signatures: dict[tuple[Output, ...], list[Sample]] = {}
    for leg in legs:
        signature: dict[Output, Row] = {}
        for row in leg.rows:
            mode, pid, sha = row.key.mode, row.key.request_id, row.data.get("sha")
            if row.kind == "request" and mode and pid and isinstance(sha, str) and re.fullmatch("[0-9a-f]{16}", sha):
                signature[mode, pid, sha] = row
        for item, row in sorted(signature.items()):
            counts = outputs.setdefault(item, {})
            counts[leg.arm] = counts.get(leg.arm, 0) + 1
            by_output.setdefault(item, []).append(_sample(leg.run, leg.arm, [row], [row.data], leg.failed))
        if signature and len(signature) == len(leg.requests):
            signatures.setdefault(tuple(sorted(signature)), []).append(leg)
    matching = {
        key: _compare(subset, population)
        for key, subset in signatures.items()
        if {"A", "B"} <= {leg.arm for leg in subset}
    }
    shared = {
        key: _compare(subset, population) for key, subset in by_output.items() if {"A", "B"} <= outputs[key].keys()
    }
    return Metrics(_compare(legs, population), outputs, shared, matching)


def _samples(source: Source) -> Iterable[tuple[str | None, str | None, Sample]]:
    processes: dict[tuple[int | None, str | None, str | None], list[Row]] = {}
    failures = {d.line for d in source.diagnostics if d.is_outcome}
    for row in source.rows:
        if row.kind in ("warm-up", "request", "aggregate", "end"):
            key = row.key
            processes.setdefault((key.run, key.arm, key.config), []).append(row)
    for (run, arm, config), rows in processes.items():
        scenarios: dict[str | None, list[Row]] = {}
        ends = [row for row in rows if row.kind == "end"]
        for row in rows:
            if row.kind in ("request", "aggregate"):
                scenarios.setdefault(row.key.scenario, []).append(row)
        if not scenarios:
            scenarios[None] = rows
            ends = []
        for scenario, records in scenarios.items():
            requests = [r.data for r in records if r.kind == "request"]
            failed = any(r.line in failures for r in records + ends)
            yield config, scenario, _sample(run, arm, records + ends, requests, failed)


def summarize(evidence: Evidence, stored: Sequence[Run] = ()) -> dict[Group, Metrics]:
    """Summarise one check and optional Run.from_stored baselines without modifying either.
    Only complete ABBA blocks support comparisons. Unmapped reruns and incomplete evidence are diagnostic.
    """
    groups: dict[Group, list[Sample]] = {}
    samples_by_source = {s.directory: list(_samples(s)) for s in evidence.sources}
    paired: set[tuple[Path, str | None, str | None]] = set()
    for block in evidence.blocks:
        if block.excluded:
            continue
        # A process can end before reaching a scenario. Do not compare the surviving three legs.
        complete = [
            {(c, n) for c, n, s in samples_by_source[src.directory] if s.seconds is not None and n}
            for src in block.legs
        ]
        for config, scenario in complete[0].intersection(*complete[1:]):
            paired.update((s.directory, config, scenario) for s in block.legs)
    for source in evidence.sources:
        samples = samples_by_source[source.directory]
        suspect = {d.line for d in source.diagnostics if not d.is_outcome and d.reason != "repeated row"}
        suspect_processes = {(r.key.run, r.key.arm, r.key.config) for r in source.rows if r.line in suspect}
        malformed = any(d.reason == "invalid JSON" for d in source.diagnostics)
        for config, scenario, sample in samples:
            population: Population = "diagnostic"
            investigation: Path | None = source.directory
            if scenario and sample.seconds is not None and not malformed:
                if source.leg and (source.directory, config, scenario) in paired:
                    population = "paired"
                    investigation = source.leg.block.parent / source.leg.group
                elif (
                    source is evidence.sources[0]
                    and (sample.run, sample.arm, config) not in suspect_processes
                    and all(s.arm == "B" for c, name, s in samples if (c, name) == (config, scenario))
                ):
                    population = "candidate"
            groups.setdefault(Group(population, config, scenario, investigation), []).append(sample)
    for run in stored:
        for name in run.scenarios:
            requests = [r for r in run.requests if r["scenario"] == name]
            if requests:
                group = Group("historical", run.config, name, None)
                groups.setdefault(group, []).append(_sample(run.n, run.arm, [], requests, bool(run.failures)))
    return {key: _metrics(legs, key.population) for key, legs in groups.items()}

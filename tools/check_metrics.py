"""Reproduce saved check timings. A leg contributes at most once to each scenario.

Failed legs stay in their population and its medians. Every affected delta names the
failed arms, even for a candidate screen without a baseline. Such deltas are descriptive only.
"""

import math
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tools.check import QUICK, Run, decode_mean
from tools.check_evidence import Evidence, Record, Row, Source

type Population = Literal["candidate", "historical", "paired", "check rounds", "diagnostic"]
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
    """Percent change from A to B, preferred direction and reason if unavailable or affected by failure."""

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
    ttfts = [v for r in requests if (v := _number(r.get("ttft"))) is not None]
    decode, count = decode_mean(requests, legacy=not any("decode_policy" in r for r in requests))
    return Sample(
        run,
        arm,
        rows,
        requests,
        failed,
        rates,
        max(durations, default=None) if len(durations) == len(requests) else None,
        max(ttfts, default=None),
        decode,
        len(ttfts),
        count,
    )


def measurements(values: Iterable[object]) -> Range:
    """Count, median and extremes of the finite numbers. Ignore missing values, booleans and other types."""
    data = [v for value in values if (v := _number(value)) is not None]
    return Range(len(data), statistics.median(data) if data else None, min(data, default=None), max(data, default=None))


def _arm(legs: list[Sample]) -> Arm:
    sources = sorted({name for leg in legs for name in leg.rates})
    decode = measurements(leg.decode for leg in legs)
    # Dropping an incomplete leg would still let the remaining runs determine the comparison.
    if decode.count != len(legs) and any("decode_policy" in r for leg in legs for r in leg.requests):
        decode = Range(decode.count, None, None, None)
    return Arm(
        legs,
        sum(leg.failed for leg in legs),
        measurements(leg.seconds for leg in legs),
        measurements(leg.first_token for leg in legs),
        decode,
        {name: measurements(leg.rates.get(name) for leg in legs) for name in sources},
    )


def _compare(legs: list[Sample], population: Population) -> Comparison:
    grouped: dict[str | None, list[Sample]] = {}
    for leg in legs:
        grouped.setdefault(leg.arm, []).append(leg)
    arms = {arm: _arm(samples) for arm, samples in grouped.items()}
    failures = [f"failed leg in {arm}" for arm, summary in arms.items() if summary.failed]
    deltas: dict[str, Delta] = {}
    for metric in ("seconds", "first_token", "decode"):
        reason = next((f"missing arm {arm}" for arm in ("A", "B") if arm not in arms), None)
        percent = None
        if not reason and population not in ("paired", "check rounds"):
            reason = "unpaired evidence"
        if not reason:
            a, b = (getattr(arms[arm], metric).median for arm in ("A", "B"))
            if a is None or b is None:
                reason = "missing median"
            elif not a:
                reason = "zero baseline"
            else:
                percent = 100 * (b / a - 1)
        if failures:
            reason = "; ".join([reason, *failures] if reason else failures)
        deltas[metric] = Delta(percent, "higher" if metric == "decode" else "lower", reason)
    return Comparison(arms, deltas)


def request_comparisons(group: Group, metrics: Metrics) -> dict[tuple[str, str], Comparison]:
    """Compare each (mode, request id) across legs regardless of output. Anonymous stored runs have no row keys."""
    requests: dict[tuple[str, str], list[Sample]] = {}
    for arm in metrics.all_legs.arms.values():
        for leg in arm.legs:
            for row in leg.rows:
                if row.kind == "request" and row.key.mode and row.key.request_id:
                    samples = requests.setdefault((row.key.mode, row.key.request_id), [])
                    samples.append(_sample(leg.run, leg.arm, [row], [row.data], leg.failed))
    return {key: _compare(samples, group.population) for key, samples in requests.items()}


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
        if config == "fixed" and any(row.data.get("discarded") for row in ends):
            continue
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


def _root_populations(source: Source, samples: list[tuple[str | None, str | None, Sample]]) -> dict[int, Population]:
    """Index complete check rounds and screens by the scenario's first line in results.jsonl."""
    suspect = {d.line for d in source.diagnostics if not d.is_outcome and d.reason != "repeated row"}
    bad_runs = {r.key.run for r in source.rows if r.line in suspect}
    groups: dict[tuple[str | None, str | None], list[Sample]] = {}
    for config, name, leg in samples:
        groups.setdefault((config, name), []).append(leg)
    result: dict[int, Population] = {}
    for (config, name), legs in groups.items():
        order = "".join(leg.arm if leg.arm in ("A", "B") else "?" for leg in legs)
        # A stored screen can precede the fresh quick or decode rounds.
        start = 0
        if order == "B" * len(legs):
            start = len(legs)
        elif config == "deployed" and name in QUICK and order.startswith("BBA"):
            start = 2
        for leg in legs[:start]:
            if leg.run not in bad_runs:
                result[leg.rows[0].line] = "candidate"

        # long_against_main starts with B. A prompt claim instead uses Check.round.
        pattern = "BA" if (config, name, order) == ("one-slot", "long", "BA") else "ABBA"
        for offset in range(start, len(legs), len(pattern)):
            if not order.startswith(pattern, offset):
                break
            batch = legs[offset : offset + len(pattern)]
            first = batch[0].run
            if first is None or any(
                leg.run != first + i or leg.run in bad_runs or leg.seconds is None for i, leg in enumerate(batch)
            ):
                continue
            for leg in batch:
                result[leg.rows[0].line] = "check rounds"
    return result


def summarize(evidence: Evidence, stored: Sequence[Run] = ()) -> dict[Group, Metrics]:
    """Summarise one check and optional Run.from_stored baselines without modifying either.
    Compare complete ABBA blocks separately from root check rounds. Unmapped reruns and partial rounds are diagnostic.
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
        root = _root_populations(source, samples) if source is evidence.sources[0] else {}
        malformed = any(d.reason == "invalid JSON" for d in source.diagnostics)
        for config, scenario, sample in samples:
            population: Population = "diagnostic"
            investigation: Path | None = source.directory
            if scenario and sample.seconds is not None and not malformed:
                if source.leg and (source.directory, config, scenario) in paired:
                    population = "paired"
                    investigation = source.leg.block.parent / source.leg.group
                else:
                    population = root.get(sample.rows[0].line, "diagnostic")
            groups.setdefault(Group(population, config, scenario, investigation), []).append(sample)
    for run in stored:
        for name in run.scenarios:
            requests = [r for r in run.requests if r["scenario"] == name]
            if requests:
                group = Group("historical", run.config, name, None)
                groups.setdefault(group, []).append(_sample(run.n, run.arm, [], requests, bool(run.failures)))
    return {key: _metrics(legs, key.population) for key, legs in groups.items()}

"""Format only the public projection of saved checks as a replaceable Markdown section."""

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from tools.check_coverage import Coverage, Outcome, Suite
from tools.check_devices import Devices
from tools.check_metrics import Range
from tools.check_public import (
    Hardware,
    Measure,
    PublicCheck,
    PublicSuite,
    Workload,
    public_coverage,
    public_hardware,
    public_model,
    public_scenario,
)
from tools.verify_judge import Correctness, Finding, HardLimit, Kind
from tools.verify_repeat import Group, Request, Review

_LABEL = {
    "decode": "decode speed (tok/s)",
    "first_token": "TTFT (s)",
    "seconds": "total (s)",
    "layer": "layer acceptance",
    "lookup": "lookup acceptance",
    "windows": "windows",
    "accepted": "drafts kept/window",
    "ms": "ms/window",
}
_TIMING = ("decode", "first_token", "seconds")
_RATES = ("layer", "lookup")
_TABLE = ["| Workload | Metric | Base | Candidate | Change |", "| --- | --- | ---: | ---: | ---: |"]


def _number(key: str, value: float) -> str:
    if key in _RATES:
        return f"{value:.1%}"
    if key == "windows":
        return f"{value:g}"
    return f"{value:.3f}"


def _span(key: str, data: Range) -> str:
    if data.minimum is None or data.maximum is None:
        return "—"
    low, high = _number(key, data.minimum), _number(key, data.maximum)
    return low if low == high else f"{low.removesuffix('%')}\N{EN DASH}{high}"


def _change(m: Measure) -> str:
    return _delta(m.change, m.name in _RATES)


def _delta(change: float | None, points: bool) -> str:
    if change is None:
        return "not compared"
    unit = " percentage points" if points else "%"
    if change == 0:
        return "unchanged"
    sign = "\N{MINUS SIGN}" if change < 0 else "+"
    value = f"{abs(change):.2f}"
    return f"{sign}{'<0.01' if value == '0.00' else value}{unit}"


def _row(label: str, m: Measure) -> str:
    a, b = ("—" if d.median is None else _number(m.name, d.median) for d in (m.base, m.candidate))
    return f"| {label} | {_LABEL[m.name]} | {a} | {b} | {_change(m)} |"


def _hardware(h: Hardware) -> str:
    fields: list[str] = []
    if h.requested is not None:
        fields.append(f"{h.requested} requested")
    if h.visible is not None:
        fields.append(f"{h.visible} observed")
    if h.opened is not None:
        fields.append(f"{h.opened} opened")
    cards: list[str] = []
    for family, size, kernel, exchange in h.cards:
        parts = [family, f"{size} GiB class" if size else None, kernel, exchange]
        if any(parts):
            cards.append(" ".join(v for v in parts if v))
    fields.extend(cards)
    if h.runtime:
        fields.append(f"runtime {h.runtime}")
    return ", ".join(fields)


@dataclass
class _Section:
    failures: list[str] = field(default_factory=list)
    saved: list[str] = field(default_factory=list)
    losses: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    suites: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    rows: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    tested: list[str] = field(default_factory=list)


def _coverage(s: _Section, c: PublicCheck) -> None:
    if "test" in c.saved_failures:
        s.failures.append("A saved test or run failed. Review the failed step before repeating it.")
    if "slowdown" in c.saved_failures:
        s.losses.append("The saved check reported a slowdown. Repeat the affected comparison.")
    if "no gain" in c.saved_failures:
        s.saved.append("The saved check did not confirm the claimed speed gain. Review the claim timings.")
    if "other" in c.saved_failures:
        s.saved.append("The saved check failed (reason not classified). Review the original verdict.")
    if c.verdict in ("blocked", "incomplete"):
        s.gaps.append(f"Saved check {c.verdict}. Obtain a final result.")
    _suites(s, c.suites)
    _omissions(s, c.omitted)
    if c.verdict == "pass with gaps" and not s.gaps:
        s.gaps.append("The saved check omitted tests. Recover the missing results.")
    if c.excluded:
        s.gaps.append(f"{c.excluded} incomplete or invalid blocks. Repeat each full block.")
    for problem in c.problems:
        target = s.failures if problem.startswith("failed") else s.gaps
        target.append(f"Saved evidence: {problem.replace('_', ' ')}. Check the original records.")
    if c.stale:
        s.questions.append("Stale report: the tested head differs. Check the current change.")
    if not c.head or not c.base:
        s.questions.append("Tested commits missing. Confirm both revisions.")


def _suites(s: _Section, suites: list[PublicSuite]) -> None:
    for suite in suites:
        counts = Counter(status.replace("_", " ") for _, status, _ in suite.tests)
        detail = ", ".join(f"{n} {status}" for status, n in counts.items())
        s.suites.append(f"{suite.name}: {detail or suite.status.replace('_', ' ')}.")
        passed: list[str] = []
        for name, status, reason in suite.tests:
            if status == "passed":
                passed.append(f"`{name}`")
            elif status == "failed":
                s.failures.append(f"{suite.name}: `{name}` failed. Inspect the failure and repeat the test.")
            elif status != "not_applicable":
                why = reason.replace("_", " ") if reason != "other" else "reason unavailable"
                s.gaps.append(f"{suite.name}: `{name}` {status.replace('_', ' ')} ({why}). Run the test.")
        if passed:
            s.details.append(f"{suite.name} passed: {', '.join(passed)}.")
        if suite.status == "failed" and "failed" not in counts:
            s.failures.append(f"{suite.name} failed. Check the command result.")
        if suite.status == "unknown_selection":
            s.gaps.append(f"{suite.name}: selection unknown. Supply the test inventory.")
        if suite.missing_log and suite.status not in ("not_applicable", "not_reached"):
            s.gaps.append(f"{suite.name}: missing log. Recover the test results.")
        elif not counts and suite.status in ("missing_evidence", "not_reached"):
            s.gaps.append(f"{suite.name}: {suite.status.replace('_', ' ')}. Run the suite.")


def _omissions(s: _Section, omitted: list[tuple[str, str]]) -> None:
    for name, why in omitted:
        reason = "reason unavailable" if why == "other" else why
        s.gaps.append(f"{name} omitted ({reason}). Check prerequisites and run it.")


def _devices(s: _Section, hardware: list[Hardware], models: list[str]) -> None:
    if not hardware:
        s.tested.append("GPU use unknown.")
        s.questions.append("No hardware record. Confirm which GPUs ran.")
    for h in hardware:
        text = _hardware(h)
        if h.requested and (h.opened if h.opened is not None else h.visible or 0) < h.requested:
            s.gaps.append(f"GPU count: {text}. Verify the requested devices.")
        if h.opened is None and h.visible is None:
            text += " (request only)" if h.requested else " (device count unknown)"
        if h.opened == 0 or h.visible == 0:
            s.gaps.append("No GPUs recorded in use. Verify device availability.")
        s.tested.append(f"GPUs: {text}.")
    if hardware:
        missing: list[str] = []
        if not any(h.runtime for h in hardware):
            missing.append("runtime")
        cards = [card for h in hardware for card in h.cards if any(card)]
        if not cards or any(not all(card[:3]) for card in cards):
            missing.append("full GPU and kernel details")
        if any((h.opened or 0) > 1 for h in hardware) and not any(card[3] for card in cards):
            missing.append("transfer path")
        if not any(h.opened is not None for h in hardware):
            missing.append("number opened")
        if missing:
            s.questions.append(f"Confirm missing hardware information: {', '.join(missing)}.")
    if not models or "unknown" in models:
        s.questions.append("Model unknown. Confirm the model family and quantization.")
    for model in models or ["unknown"]:
        s.tested.append(f"Model: `{model}`.")


def _lengths(values: tuple[int, ...]) -> str:
    if not values:
        return "unknown"
    return str(values[0]) if len(values) == 1 else f"{values[0]}\N{EN DASH}{values[-1]}"


def _separated(w: Workload, m: Measure) -> bool:
    if min(w.runs) <= 1 or (m.base.count, m.candidate.count) != w.runs:
        return False
    baseline = m.base.maximum if m.lower else m.base.minimum
    candidate = m.candidate.minimum if m.lower else m.candidate.maximum
    return (
        baseline is not None and candidate is not None and (candidate > baseline if m.lower else candidate < baseline)
    )


def _scenario(s: _Section, w: Workload, prefix: str) -> None:
    name = w.name.capitalize()
    paired = w.population in ("paired", "check rounds")
    a, b = w.runs
    count = "single run per side" if a == b == 1 else f"{a} base, {b} candidate runs"
    if w.population == "paired":
        blocks = (a + b) // 4
        count = f"{blocks} fresh ABBA {'block' if blocks == 1 else 'blocks'}; {count}"
    elif w.population == "candidate":
        count = f"candidate-only screen, {b} {'run' if b == 1 else 'runs'}"
    else:
        count = f"{w.population}, {count}"
    label = f"{prefix}{name}"
    if w.population != "paired":
        label += " (screen)" if w.population == "candidate" else f" ({w.population})"
    if any(w.failures):
        s.failures.append(
            f"{name}: {w.failures[0]} base and {w.failures[1]} candidate runs failed. "
            "Check errors before relying on these timings."
        )
    if w.population == "diagnostic":
        s.gaps.append(f"{name}: incomplete comparison. Repeat the full sequence.")
    concerns: list[str] = []
    if paired and (not w.matching or w.unmatched):
        what = "no shared output across sides" if not w.shared else "only some outputs match"
        concerns.append(f"{what} in saved hashes")
    if w.incomplete or not w.inputs or not w.outputs or w.name == "other workload":
        concerns.append("incomplete workload data")
    for m in w.measures:
        if (m.base.count, m.candidate.count) != w.runs:
            concerns.append(
                f"{_LABEL[m.name]} available for {m.base.count}/{a} base, {m.candidate.count}/{b} candidate runs"
                if paired
                else f"{_LABEL[m.name]} unavailable on some runs"
            )
    losses: list[str] = []
    rates: list[str] = []
    ranges: list[str] = []
    for m in w.measures:
        visible = paired and (m.name in _TIMING or m.worse or w.name == "long")
        if w.population != "candidate":
            (s.rows if visible else s.extra).append(_row(label, m))
        span = f"{_span(m.name, m.base)} → {_span(m.name, m.candidate)}"
        if paired:
            ranges.append(f"{_LABEL[m.name]} {span}")
        if m.worse:
            if m.name in _TIMING:
                losses.append(f"{_LABEL[m.name]} {_change(m)}")
                if _separated(w, m):
                    losses[-1] += f" (all {b} candidate runs worse than all {a} base runs)"
            elif m.name in _RATES:
                rates.append(f"{m.name} {span} ({_change(m)})")
            elif m.name == "windows":
                concerns.append(f"more verification windows ({span})")
            else:
                concerns.append(f"{_LABEL[m.name]} {_change(m)}")
        elif paired and m.change is None and m.base.median == 0:
            s.questions.append(f"{name}: zero baseline for {_LABEL[m.name]}. Compare absolute values.")
    if losses:
        s.losses.append(f"{name}: {', '.join(losses)}. Repeat the comparison to check the slowdown.")
    if rates:
        concerns.append(f"lower draft acceptance, {', '.join(rates)}")
    if concerns:
        action = "Check work on identical output." if paired else "Recover missing measurements."
        s.questions.append(f"{label.removeprefix(prefix)}: {'; '.join(concerns)}. {action}")
    if w.population == "candidate":
        labels = "; ".join(_LABEL[m.name] for m in w.measures)
        values = "; ".join(
            _number(m.name, m.candidate.median) if m.candidate.median is not None else "—" for m in w.measures
        )
        s.extra.append(f"| {label} | {labels} | — | {values} | not compared |")
    settings = "".join(
        f"; {slots or 'unknown'} {'slot' if slots == 1 else 'slots'}, context {context or 'unknown'}"
        for slots, context in w.settings
    )
    s.details.append(
        f"{name}: {count}{settings}; tokens per request: {_lengths(w.inputs)} in, {_lengths(w.outputs)} out."
    )
    if ranges:
        s.details.append(f"{name} ranges: {'; '.join(ranges)}. Shared hashes: {w.shared}; full matches: {w.matching}.")


def _describe(c: PublicCheck, prefix: str) -> _Section:
    s = _Section()
    _coverage(s, c)
    _devices(s, c.hardware, c.models)
    if c.blocks:
        blocks = c.blocks - c.excluded
        s.tested.append(f"Fresh ABBA blocks (base, candidate, candidate, base): {blocks} complete, {4 * blocks} runs.")
    for w in c.workloads:
        _scenario(s, w, prefix)
    for population in dict.fromkeys(w.population for w in c.workloads):
        names = ", ".join(w.name for w in c.workloads if w.population == population)
        kind = "Candidate-only screen" if population == "candidate" else population.capitalize()
        s.suites.append(f"{kind}: {names}.")
    if not any(w.population in ("check rounds", "paired") for w in c.workloads):
        s.questions.append("No paired timings. Supply comparable base and candidate runs.")
    capped = list(dict.fromkeys(w.name for w in c.workloads if w.capped))
    if capped:
        s.notes.append(f"Token limit reached in {', '.join(capped)}. Check whether answers were complete.")
    for note in c.notes:
        if note == "other":
            s.notes.append("Review an unclassified note in the saved check.")
        else:
            s.notes.append(f"Same-tokens: output varied by request mode ({note}). Check the saved differences.")
    return s


def render(checks: list[PublicCheck]) -> str:
    """Return a newline-terminated GitHub section for nonempty, independently projected archives in input order."""
    prefixes = [f"Check {i}: " if len(checks) > 1 else "" for i in range(1, len(checks) + 1)]
    sections = [_describe(c, p) for c, p in zip(checks, prefixes, strict=True)]

    losses = [(w, m) for c in checks for w in c.workloads for m in w.measures if m.worse and m.name in _TIMING]
    headline: list[str] = []
    if any(c.stale for c in checks):
        headline.append("stale")
    if any(c.verdict == "failed" for c in checks):
        headline.append("saved check failed")
    elif any(s.failures for s in sections):
        headline.append("failure recorded")
    if any(c.verdict == "blocked" for c in checks):
        headline.append("blocked")
    if any(c.verdict == "incomplete" for c in checks):
        headline.append("partial run")
    if all(c.workloads and all(w.population == "candidate" for w in c.workloads) for c in checks):
        headline.append("candidate-only screen")
    if losses:
        w, m = max(losses, key=lambda item: (_separated(*item), abs(item[1].change or 0)))
        headline.append(f"{w.name.capitalize()} {('decode' if m.name == 'decode' else _LABEL[m.name])} {_change(m)}")
    coverage = "incomplete" if any(s.gaps for s in sections) else "complete"
    headline.append(f"coverage {coverage}")
    lines = [
        "<!-- verification:start -->",
        "## Verification",
        "",
        f"Archived comparison of saved results: {'; '.join(headline)}. No new pass.",
        "",
    ]
    for p, c, s in zip(prefixes, checks, sections, strict=True):
        result = "incomplete" if s.gaps else "complete"
        correctness = "failure recorded" if s.failures else "not reassessed"
        regression = "slowdown observed" if s.losses else "not established"
        if "slowdown" in c.saved_failures:
            regression = "saved slowdown"
        elif "no gain" in c.saved_failures and not s.losses:
            regression = "no gain reported, slowdown not established"
        benefit = "claimed gain not confirmed" if "no gain" in c.saved_failures else "not assessed"
        base, head = (v[:12] if v else "unknown" for v in (c.base, c.head))
        lines.append(
            f"- {p}`{base}` → `{head}`. Saved verdict: {c.verdict}. Coverage: {result}. "
            f"Correctness: {correctness}. Regression: {regression}. Benefit: {benefit}."
        )
    lines.append("")
    if any(s.rows or s.extra for s in sections):
        lines.extend(
            [
                "Higher decode speed (tokens per second after the first token) is better. "
                "Lower time to first token (TTFT) and total time (longest request) are better.",
                "",
            ]
        )
    if any(m.name in _RATES for c in checks for w in c.workloads for m in w.measures):
        lines.extend(
            [
                "Higher draft acceptance (share of guessed tokens kept) is better. "
                "Changes compare medians, not the ends of ranges.",
                "",
            ]
        )
    if any(m.name == "windows" for c in checks for w in c.workloads for m in w.measures):
        lines.extend(
            [
                "For the same work, fewer verification windows (batches of guesses), "
                "more drafts kept per window and fewer milliseconds per window are better.",
                "",
            ]
        )
    return _finish(lines, prefixes, sections)


def _finish(lines: list[str], prefixes: list[str], sections: list[_Section]) -> str:
    def collect(field_name: str) -> list[str]:
        return [f"- {p}{line}" for p, s in zip(prefixes, sections, strict=True) for line in getattr(s, field_name)]

    flags = [line for key in ("failures", "saved", "losses", "gaps", "questions", "notes") for line in collect(key)]
    rows = [row for s in sections for row in s.rows]
    extra = [row for s in sections for row in s.extra]
    lines.extend(
        [
            "### Red flags",
            "",
            *(flags or ["None detected in the tested scope."]),
            "",
            "### Tested on",
            "",
            *collect("tested"),
            "",
            "### What ran",
            "",
            *collect("suites"),
            "",
            "### Performance",
            "",
            *(["Medians across runs. Changes use unrounded values.", ""] if rows or extra else []),
            *(_TABLE + rows if rows else ["No paired timings to compare."]),
            "",
            "<details>",
            "<summary>Details</summary>",
            "",
            *collect("details"),
        ]
    )
    if extra:
        lines.extend(["", *_TABLE, *extra])
    lines.extend(["", "</details>", "<!-- verification:end -->", ""])
    return "\n".join(lines)


@dataclass(frozen=True)
class ReviewedCheck:
    """One profile's review with its original groups, tested revisions and CTest inventory.

    Supply the observed devices and model filename, not paths. Set simulated for synthetic
    evidence. Supply the same hard limits as review() in their original units. Without them
    the report can identify a breach but cannot give its readings. Workloads maps cost
    keys to scenario names when several scenarios share one block.
    """

    review: Review
    groups: Mapping[str, Group]
    base: str | None
    head: str | None
    coverage: Coverage
    devices: Devices
    model: str
    simulated: bool
    limits: Mapping[str, HardLimit] = field(default_factory=dict[str, HardLimit])
    workloads: Mapping[str, str] = field(default_factory=dict[str, str])


_METRICS: dict[Kind, dict[str, str]] = {
    "throughput": {
        "decode": _LABEL["decode"],
        "decode_tps": _LABEL["decode"],
        "decode_tokens_per_s": _LABEL["decode"],
        "prompt": "prompt speed (tok/s)",
        "aggregate": "aggregate speed (tok/s)",
        "group_tps": "aggregate speed (tok/s)",
        "tokens_per_s": "aggregate speed (tok/s)",
        "accepted": _LABEL["accepted"],
        "accepted_per_window": _LABEL["accepted"],
    },
    "duration": {
        "first_token": _LABEL["first_token"],
        "ttft": _LABEL["first_token"],
        "ttft_s": _LABEL["first_token"],
        "total_s": _LABEL["seconds"],
        "p99_gap_s": "p99 chunk gap (s)",
        "makespan_s": "group completion (s)",
        "ms_per_window": _LABEL["ms"],
        "ttft_ns": "TTFT (ns)",
        "seconds": "request completion (s)",
        "makespan_ns": "group completion (ns)",
        "completion": "completion time (unit unknown)",
        "task_latency": "task latency (unit unknown)",
        "tail": "tail gap (s)",
        "ms": _LABEL["ms"],
        "wall_ms_per_window": _LABEL["ms"],
        "windows": "verification windows (count)",
        "rounds": "verification windows (count)",
        "round_ns": "total verification time (ns)",
    },
    "memory": {"bytes": "memory (bytes)", "gib": "memory (GiB)"},
    "acceptance": {"layer": _LABEL["layer"], "lookup": _LABEL["lookup"]},
}


def _metric(request: Request) -> str:
    kind = request.cost.kind
    if kind == "duration":
        for key, label in (("task_latency", "task latency"), ("completion", "completion time")):
            for unit in ("s", "ms", "ns"):
                if request.metric == f"{key}_{unit}":
                    return f"{label} ({unit})"
    fallback = "acceptance" if kind == "acceptance" else f"{kind} (native units)"
    return _METRICS[kind].get(request.metric, fallback)


def _finding(s: _Section, prefix: str, name: str, request: Request, result: Finding) -> None:
    kind = request.cost.kind
    points = kind == "acceptance"
    direction = "higher" if kind in ("acceptance", "throughput") else "lower"
    label = _metric(request)
    target = f"{name}, {label}"
    if request.cost.control:
        label += " (unchanged control)"
    if result.benefit != "not claimed":
        label += " (primary)"
    a, b = result.a, result.b
    data = result.evidence
    invalid = data.host_errors or data.comparison_errors or any(effect.errors for effect in result.effects)
    delta = None
    if a and b and not invalid:
        delta = b.median - a.median if points else 100 * (b.median / a.median - 1)

    def value(v: float) -> str:
        return f"{v:.1f}%" if points else f"{v:.3f}"

    left, right = (value(arm.median) if arm else "—" for arm in (a, b))
    s.rows.append(f"| {prefix}{name} | {label}, {direction} is better | {left} | {right} | {_delta(delta, points)} |")
    if result.regression == "regressed":
        s.losses.append(f"{target}: confirmed loss beyond the limit. Investigate the regression.")
    elif invalid:
        s.questions.append(f"{target}: invalid comparison. Check the host, work and readings, including denominators.")
    elif result.regression == "inconclusive":
        s.questions.append(f"{target}: loss not ruled out. Check the sample, calibration and loss limit.")
    if data.differences:
        s.questions.append(f"{target}: output or work differed. Check identical work before attributing a cause.")
    if request.cost.control and "calibration warning: apparent gain on unchanged control" in result.reasons:
        s.questions.append(f"{target}: apparent gain on an unchanged control. Check calibration.")
    spans = [f"{value(arm.minimum)} to {value(arm.maximum)}" if arm else "—" for arm in (a, b)]
    detail = f"{target}: ranges {spans[0]} → {spans[1]}."
    if result.bounds:
        unit = "percentage points" if points else "log cost ratio"
        detail += f" Loss bounds ({unit}): {result.bounds.lower:.5g} to {result.bounds.upper:.5g}."
    s.details.append(detail)


def _group_label(check: ReviewedCheck, group: str, metric: str | None = None) -> str:
    names = dict.fromkeys(
        public_scenario(check.workloads.get(key, group))
        for key, request in check.groups[group].requests.items()
        if metric is None or request.metric == metric
    )
    return " + ".join(names)


def _follow_up(s: _Section, check: ReviewedCheck) -> None:
    review = check.review
    # Review messages embed private keys. Match known forms, never print the original.
    messages = {"host validation failed": "host validation failed"}
    for group, plan in check.groups.items():
        name = _group_label(check, group).capitalize()
        for key, request in plan.requests.items():
            metric = _metric(request)
            affected = _group_label(check, group, request.metric).capitalize()
            workload = public_scenario(check.workloads.get(key, group)).capitalize()
            messages[f"{group}: {request.metric} worse on every request"] = (
                f"{affected}: {metric} worse on every request"
            )
            for reason in (
                "falling acceptance",
                "still worse on confirmation",
                "marked loss without room for confirmation",
                "marked loss awaiting confirmation",
                "invalid comparison",
            ):
                messages[f"{key}: {reason}"] = f"{workload}, {metric}: {reason}"
            for index in range(1, len(plan.history) + 1):
                suffix = "worse on every request in this block"
                messages[f"{group}: block {index}: {request.metric} {suffix}"] = (
                    f"{affected}, block {index}: {metric} worse on every request in this block"
                )
        remaining = next(iter(plan.requests.values())).cost.blocks - len(plan.history)
        estimate = "unknown" if plan.seconds is None else f"{plan.seconds} seconds"
        outstanding = f"{remaining} blocks outstanding"
        messages[f"{group}: {outstanding}, time per block: {estimate}"] = (
            f"{name}: {remaining} blocks left, time per block: {estimate}"
        )
        for reason in (
            "multiple marked losses",
            "not started",
            "unresolved at fixed block cap",
            "marked loss confirmation already used",
            outstanding,
        ):
            messages[f"{group}: {reason}"] = f"{name}: {reason}"
    for item in review.investigate:
        s.questions.append(f"Investigation required: {messages.get(item, 'check the recorded loss')}.")
    for item in review.stopped:
        if item not in ("mandatory coverage, gate or regression stop", "primary gain ruled out"):
            s.questions.append(f"Stopped: {messages.get(item, 'check remaining work and run limits')}.")
    for group, reason in review.repeat.items():
        action = "finish the planned sample" if reason == "finish fixed sample" else "confirm a marked loss"
        s.questions.append(f"Next: run one more {_group_label(check, group)} block to {action}.")
    for item in review.warnings:
        s.notes.append(f"Warning: {messages.get(item, 'check the isolated block loss')}.")


def _limit_value(value: float | None) -> str:
    return str(value) if value is not None and math.isfinite(value) else "unknown"


def _limits(s: _Section, check: ReviewedCheck) -> None:
    labels = {"long TTFT": "Long TTFT", "latency": "Latency", "capacity": "Capacity"}
    actions = check.review.decision.actions
    for key, limit in check.limits.items():
        missing = limit.observed is None or not math.isfinite(limit.observed) or not math.isfinite(limit.maximum)
        exceeded = not missing and limit.observed is not None and limit.observed > limit.maximum
        if missing != (f"supply hard limit evidence: {key}" in actions) or exceeded != (
            f"investigate hard limit: {key}" in actions
        ):
            raise ValueError("hard limit evidence contradicts the review")
    for action in actions:
        code, _, key = action.partition(": ")
        if code not in ("investigate hard limit", "supply hard limit evidence"):
            continue
        # The action identifies the judge's outcome. Values come only from typed observations.
        label = labels.get(key, "Unidentified hard limit")
        limit = check.limits.get(key)
        observed = _limit_value(limit.observed if limit else None)
        maximum = _limit_value(limit.maximum if limit else None)
        facts = f"{label}: observed {observed}, maximum {maximum}."
        if code == "investigate hard limit":
            s.losses.append(f"{facts} Hard limit exceeded. Check the failing run against its baseline.")
        else:
            s.gaps.append(f"{facts} Limit check incomplete. Supply the missing measurement or ceiling.")


def _inventory(suite: Suite) -> Suite:
    # Reconcile private names before the public projection merges unknown names.
    tests = suite.tests.copy()
    for name in suite.required or ():
        if name not in tests or tests[name].status == "not_applicable":
            tests[name] = Outcome("missing_evidence")
    return replace(suite, tests=tests)


def _scope(s: _Section, check: ReviewedCheck) -> tuple[str, Correctness]:
    d = check.review.decision
    inventory = {step: _inventory(suite) for step, suite in check.coverage.suites.items()}
    suites, omitted = public_coverage(replace(check.coverage, suites=inventory))
    _suites(s, suites)
    for source, suite in zip(inventory.values(), suites, strict=True):
        if source.required is None and suite.status != "unknown_selection":
            s.gaps.append(f"{suite.name}: selection unknown. Supply the test inventory.")
        statuses = {status for _, status, _ in suite.tests}
        if suite.status == "not_applicable" and (source.required or statuses - {"not_applicable"}):
            s.gaps.append(f"{suite.name}: tests conflict with the declared scope. Confirm the selection.")
        if suite.status == "passed" and "passed" not in statuses:
            s.gaps.append(f"{suite.name}: suite marked passed without a passing test. Check the inventory and results.")
        incomplete = bool(suite.tests) and suite.status in ("missing_evidence", "not_reached")
        if suite.status not in statuses and (incomplete or suite.status in ("skipped", "omitted")):
            s.gaps.append(f"{suite.name}: suite {suite.status.replace('_', ' ')}. Supply the test results.")
    correctness = d.correctness
    if s.failures:
        correctness = "fail"
    elif correctness == "pass" and s.gaps:
        correctness = "unknown"
    if d.correctness != "pass":
        s.failures.append(f"Correctness gates: {d.correctness}. Check the required tests and safety limits.")

    # Omitted workloads and device gaps affect coverage, independently of CTest outcomes.
    _omissions(s, omitted)
    hardware = public_hardware(check.devices)
    if check.devices.runtime_fingerprinted:
        hardware = replace(hardware, runtime="identified privately")
    if hardware.opened is None:
        s.gaps.append("GPU use unverified. Supply the number of devices opened by the engine.")
    identified = hardware.opened == hardware.visible and all(card[0] for card in hardware.cards)
    if hardware.opened and not identified:
        s.gaps.append("GPU inventory does not identify the devices opened. Supply the engine's device list.")
    if not hardware.opened or not identified:
        hardware = replace(hardware, cards=())
    _devices(s, [hardware] if _hardware(hardware) else [], [public_model(check.model)])
    _limits(s, check)
    coverage = "blocked" if s.gaps else d.coverage
    if coverage == "blocked":
        s.gaps.append("Coverage incomplete. Supply the missing required evidence.")
    return coverage, correctness


def _reviewed(check: ReviewedCheck, prefix: str, pr_head: str | None) -> tuple[str, _Section]:
    s = _Section()
    review = check.review
    d = review.decision
    coverage, correctness = _scope(s, check)
    if d.benefit == "no meaningful gain":
        s.questions.append("The primary comparison did not show a useful gain.")
    elif d.benefit == "inconclusive":
        s.questions.append("The claimed gain is unresolved. Check the threshold and evidence.")
    objective = "No gain claimed"
    seen: set[str] = set()
    for group, plan in check.groups.items():
        name = _group_label(check, group).capitalize()
        count = len(plan.history)
        if not plan.requests:
            raise ValueError("empty request group")
        planned = next(iter(plan.requests.values())).cost.blocks
        s.suites.append(f"{name}: {count}/{planned} ABBA blocks recorded ({4 * count} legs).")
        for i, (key, request) in enumerate(plan.requests.items(), 1):
            if key in seen or key not in d.findings:
                raise ValueError("review and request plan differ")
            seen.add(key)
            result = d.findings[key]
            if (
                result.evidence.references != tuple(row.receipt for row in plan.history)
                or result.evidence.blocks
                != tuple(row.readings[key].block for row in plan.history if key in row.readings)
                or (request.cost.control and result.benefit == "improved")
            ):
                raise ValueError("review and supplied evidence differ")
            workload = public_scenario(check.workloads.get(key, group)).capitalize()
            scope = workload if len(plan.requests) == 1 else f"{workload} #{i}"
            if result.benefit != "not claimed":
                objective = f"Improve {scope} {_metric(request)}"
            _finding(s, prefix, scope, request, result)
    if seen != set(d.findings):
        raise ValueError("review and request plan differ")
    _follow_up(s, check)
    base, head = (
        v.lower() if v and re.fullmatch("[0-9a-fA-F]{7,40}", v) else "unknown" for v in (check.base, check.head)
    )
    if "unknown" in (base, head):
        s.questions.append("Tested commits missing. Confirm both revisions.")
    stale = head != "unknown" and pr_head and not (pr_head.lower().startswith(head) or head.startswith(pr_head.lower()))
    if stale:
        s.questions.append("Stale report: check the current change.")
    status = "passed" if review.success and coverage == "complete" and correctness == "pass" else "did not pass"
    if coverage == "blocked":
        status += ", partial run"
    if stale:
        status = "stale" if status == "passed" else f"{status}, stale"
    if check.simulated:
        status = f"simulated, {status}"
    return (
        f"- {prefix}{objective}: **{status}**. `{base[:12]}` → `{head[:12]}`. Coverage: {coverage}. "
        f"Correctness: {correctness}. Regression: {d.regression}. Benefit: {d.benefit}.",
        s,
    )


def render_reviews(checks: list[ReviewedCheck], *, pr_head: str | None = None) -> str:
    """Render one replaceable Markdown section, keeping each reviewed profile separate.

    Optional PR head checks freshness only. Raise ValueError for no profiles, mismatched
    request keys, receipts or readings, contradictory hard limits, or a gain assigned to a control.
    """
    if not checks:
        raise ValueError("need a reviewed profile")
    lines = ["<!-- verification:start -->", "## Verification", ""]
    prefixes = [f"Profile {i}: " if len(checks) > 1 else "" for i in range(1, len(checks) + 1)]
    sections: list[_Section] = []
    for prefix, check in zip(prefixes, checks, strict=True):
        headline, section = _reviewed(check, prefix, pr_head)
        lines.append(headline)
        sections.append(section)
    lines.append("")
    return _finish(lines, prefixes, sections)

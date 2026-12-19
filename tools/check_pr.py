"""Format only the public projection of saved checks as a replaceable Markdown section."""

from collections import Counter
from dataclasses import dataclass, field

from tools.check_metrics import Range
from tools.check_public import Hardware, Measure, PublicCheck, Workload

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
    if m.change is None:
        return "not compared"
    unit = " percentage points" if m.name in _RATES else "%"
    if m.change == 0:
        return "unchanged"
    sign = "\N{MINUS SIGN}" if m.change < 0 else "+"
    value = f"{abs(m.change):.2f}"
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
    for suite in c.suites:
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
    for name, why in c.omitted:
        reason = "reason unavailable" if why == "other" else why
        s.gaps.append(f"{name} omitted ({reason}). Check prerequisites and run it.")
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


def _devices(s: _Section, c: PublicCheck) -> None:
    if not c.hardware:
        s.tested.append("GPU use unknown.")
        s.questions.append("No hardware record. Confirm which GPUs ran.")
    for h in c.hardware:
        text = _hardware(h)
        if h.requested and (h.opened if h.opened is not None else h.visible or 0) < h.requested:
            s.gaps.append(f"GPU count: {text}. Verify the requested devices.")
        if h.opened is None and h.visible is None:
            text += " (request only)" if h.requested else " (device count unknown)"
        if h.opened == 0 or h.visible == 0:
            s.gaps.append("No GPUs recorded in use. Verify device availability.")
        s.tested.append(f"GPUs: {text}.")
    if c.hardware:
        missing: list[str] = []
        if not any(h.runtime for h in c.hardware):
            missing.append("runtime")
        cards = [card for h in c.hardware for card in h.cards if any(card)]
        if not cards or any(not all(card[:3]) for card in cards):
            missing.append("full GPU and kernel details")
        if any((h.opened or 0) > 1 for h in c.hardware) and not any(card[3] for card in cards):
            missing.append("transfer path")
        if not any(h.opened is not None for h in c.hardware):
            missing.append("number opened")
        if missing:
            s.questions.append(f"Confirm missing hardware information: {', '.join(missing)}.")
    if not c.models or "unknown" in c.models:
        s.questions.append("Model unknown. Confirm the model family and quantization.")
    for model in c.models or ["unknown"]:
        s.tested.append(f"Model: `{model}`.")
    if c.blocks:
        blocks = c.blocks - c.excluded
        s.tested.append(f"Fresh ABBA blocks (base, candidate, candidate, base): {blocks} complete, {4 * blocks} runs.")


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
    _devices(s, c)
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

    def collect(field_name: str) -> list[str]:
        return [f"- {p}{line}" for p, s in zip(prefixes, sections, strict=True) for line in getattr(s, field_name)]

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
    flags = [line for key in ("failures", "saved", "losses", "gaps", "questions", "notes") for line in collect(key)]
    lines.append("")
    rows = [row for s in sections for row in s.rows]
    extra = [row for s in sections for row in s.extra]
    if rows or extra:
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

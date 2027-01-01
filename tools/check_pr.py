"""Format only the public projection of saved checks as a replaceable Markdown section."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from tools import verify_judge
from tools.check_devices import Device, Devices
from tools.check_metrics import Range
from tools.check_public import TESTS, Hardware, Measure, PublicCheck, Workload, public_model, public_view

_LABEL = {
    "decode": "decode speed (tok/s)",
    "first_token": "TTFT (s)",
    "seconds": "total (s)",
    "layer": "layer acceptance",
    "lookup": "lookup acceptance",
    "windows": "windows",
    "accepted": "drafts kept/window",
    "ms": "ms/window",
    "last": "last completion (s)",
    "tokens": "output tokens",
    "prompt_tokens": "input tokens",
    "max_gap": "longest gap (s)",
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


_NAMES = {
    "short",
    "four",
    "mixed",
    "fixed",
    "long",
    "long-two",
    "one-card",
    "same-tokens",
    "gpu",
    "matvec",
    "kl",
    "kl-prompt-512",
    "edges",
    "GPU tests",
    "final tests",
}
_METRICS = {
    "ttft": "first_token",
    "decode_tps": "decode",
    "accepted_per_window": "accepted",
    "wall_ms_per_window": "ms",
}


def _name(value: str) -> str:
    return value if value in _NAMES else "other"


def _target(data: dict[str, Any] | None) -> str:
    if not data:
        return "Hardware not recorded"
    cards = tuple(
        Device(
            family="Xe2" if c["ip"].startswith("20.") else "Xe-HPG" if c["ip"].startswith("12.") else None,
            capacity_gib=c["memory"] / 2**30,
        )
        for c in data["cards"]
    )
    view = public_view(Devices(cards, runtime_version=data["runtime"]))
    return _hardware(
        Hardware(
            None,
            len(cards),
            None,
            tuple((c["family"], c["memory_class_gib"], None, None) for c in view["devices"]),
            view["runtime_version"],
        )
    )


def status_line(report: dict[str, Any]) -> str:
    """Name the verification outcome and mark gaps in coverage."""
    result = report["verification"]
    status = "Failed" if result["failed"] else "Needs a decision" if result["exit_code"] else "Complete"
    if result["coverage"] != "complete":
        return "Partial" if status == "Complete" else f"{status} (Partial)"
    return status


def verification(report: dict[str, Any], head: str | None = None) -> str:
    """Render the verification section from report.json. A supplied full PR head must match the tested revision."""
    plan, result = report["plan"], report["verification"]
    stale = head is not None and plan["head"] != head
    claim = plan.get("claim")
    margin = float(result["margin"])
    objective = (
        f"{claim} gain ≥ {float(result['min_gain']):g}%"
        if claim in ("prompt", "decode", "near-full")
        else "No speed claim"
    )
    status = status_line(report)
    if plan.get("suite") == "screen":
        status += " developer screen"
    if stale:
        status = "Stale: " + status
    if report.get("simulated"):
        status += " (Mock run. No hardware results.)"
    finding = {
        "hard stop": "the long prompt exceeded its time limit",
        "regression": "both rounds show a loss",
        "unfinished": "the requested repeat is missing",
        "inconclusive": "the measurements could not rule out a slowdown",
        "not compared": "the serving code matched, so timings are for reference",
        "no regression shown": f"no group loss of {margin:g}% or more shown",
    }.get(result["regression"], "there is no speed verdict")
    if any("Fewer drafts kept per window" in d["notes"] for d in result["decisions"]):
        finding = "the fixed run kept fewer drafts per window"
    elif any("Lower draft acceptance" in d["notes"] for d in result["decisions"]):
        finding = "draft acceptance fell in the fixed run"
    elif result["regression"] == "not compared" and any(d.get("differences") for d in result["decisions"]):
        finding = "the work varied, so timings are for reference"
    elif result["regression"] == "no regression shown" and any("fixed" in d["cases"] for d in result["decisions"]):
        finding = "no regression shown in the groups compared"
    if claim and result["benefit"] != "improved":
        finding += "; speed claim not confirmed"
    summary: list[str] = []
    for field_name, allowed in (
        ("coverage", ("partial", "complete")),
        ("correctness", ("passed", "failed", "unknown")),
        (
            "regression",
            (
                "regression",
                "unfinished",
                "inconclusive",
                "not compared",
                "hard stop",
                "no regression shown",
                "not assessed",
            ),
        ),
        ("benefit", ("improved", "not claimed", "no meaningful gain", "inconclusive")),
    ):
        value = result[field_name]
        summary.append(f"{field_name}: {value if value in allowed else 'unknown'}")
    flags: list[str] = []
    unrepeated: list[str] = []
    visible: list[str] = []
    details: list[str] = []
    reasons: list[str] = []
    if retries := result.get("swap_retries"):
        reasons.append(f"Retried {int(retries)} fixed-work leg(s) after host swapping. Only replacements count.")
    changes: list[str] = []
    rounds = 0
    for decision in result["decisions"]:
        rounds += int(decision["rounds"])
        cases = ", ".join(map(_name, decision["cases"]))
        reason = decision["reason"]
        if reason not in (
            *verify_judge.UNCHANGED,
            verify_judge.DRAFT,
            "Different build settings",
            "Different serving binaries",
            "Different dependencies",
            "Different request handling",
            "Different scheduling or memory use",
            "Different serving or build inputs",
        ):
            reason = verify_judge.UNKNOWN
        reasons.append(f"{cases}: {reason}; {int(decision['rounds'])} ABBA round(s).")
        if cases == "fixed":
            reasons.append(
                "Fixed work: 1% margin on total time. This request misses self-tuning, parallel requests, "
                "long prompts, one-card loads and memory pressure."
            )
            differences = [k for k in verify_judge.WORK_FIELDS if k in decision.get("differences", [])]
            if differences:
                label = "Baseline work varied" if "Baseline work varied" in decision["notes"] else "Work changed"
                flags.append(f"fixed: {label} ({', '.join(differences)}). No time comparison.")
        for metric, label in (("decode_tps", "decode"), ("ttft", "first-token time"), ("seconds", "total time")):
            if metric in decision.get("overall", {}):
                loss, upper = decision["overall"][metric]
                change = -float(loss) if metric == "decode_tps" else float(loss)
                changes.append(f"| {cases} | {label} | {change:+.2f}% | {max(0.0, float(upper)):.2f}% |")
            for scenario, measures in decision.get("scenarios", {}).items():
                if metric not in measures:
                    continue
                loss, upper, guard = measures[metric]
                name = _name(scenario)
                change = -float(loss) if metric == "decode_tps" else float(loss)
                changes.append(f"| {name} guard | {label} | {change:+.2f}% | {max(0.0, float(upper)):.2f}% |")
                first = decision.get("unrepeated", {}).get(scenario, {}).get(metric)
                if first is not None:
                    unrepeated.append(f"{name} {label}: {float(first):.2f}% loss in round 1 (seen once, not repeated).")
                if guard in ("regression", "unfinished", "inconclusive"):
                    flags.append(f"{name} {label}: {guard} ({float(loss):+.2f}% loss).")
                elif first is None and float(loss) >= margin and reason not in verify_judge.UNCHANGED:
                    flags.append(f"{name} {label}: {float(loss):.2f}% loss, not confirmed by the scenario guard.")
            if f"Review {metric}: worse on every request" in decision["notes"]:
                reasons.append(f"{cases}: review {label}, worse on every request.")
        for note in decision["notes"]:
            if note.startswith("Review "):
                continue
            if "different lengths" in note:
                flags.append(f"{cases}: output lengths differ. Total times reflect different work.")
            elif "finish reasons" in note:
                flags.append(f"{cases}: requests ended differently.")
            elif "output text varied" in note:
                reasons.append(f"{cases}: output text varied. The timings do not isolate kernel cost.")
            elif "no opportunities" in note:
                reasons.append(f"{cases}: no acceptance rate where no drafts were verified.")
            elif note == "Long first token over 1% later":
                flags.append("Long first token over 1% later.")
            elif note in ("Work changed", "Baseline work varied"):
                continue
            elif note in (
                "Fewer drafts kept per window",
                "Lower draft acceptance",
                "Host still swapping",
                "Host swap readings unavailable",
                "Missing work evidence",
            ):
                flags.append(f"fixed: {note}.")
            else:
                flags.append(f"{cases}: missing or mismatched evidence. Check inputs and counters.")
        for data in decision["metrics"]:
            row = verify_judge.Comparison(**data)
            key = _METRICS.get(row.metric, row.metric)
            if key not in _LABEL:
                continue
            label = _name(row.scenario)
            request = row.request.partition(" ")[0]
            if re.fullmatch(r"gpqa-[1-4]|agent-turn[1-4]|long-256k", request):
                label += " " + request
            a, b = float(row.a), float(row.b)
            change = 100 * (b - a) if key in _RATES else 100 * (b / a - 1) if a else None
            if cases == "fixed" and not decision.get("overall") and key in _TIMING:
                change = None
            left, right = [
                Range(2 * len(row.losses), value, float(lo), float(hi))
                for (lo, hi), value in zip(row.ranges, (a, b), strict=True)
            ]
            sample = Measure(key, left, right, change, key not in (*_RATES, "accepted", "decode"))
            line = _row(label, sample)
            if key in ("decode", "first_token") and cases != "fixed":
                sign = -1 if key == "decode" else 1
                loss = 100 * sign * math.expm1(sign * mean(row.losses))
                if reason not in verify_judge.UNCHANGED and loss >= margin:
                    reasons.append(f"Review {label} {_LABEL[key]}: paired loss {loss:.2f}%.")
                lo, hi = row.ranges[0]
                if hi > 0 and (hi - lo) >= 0.10 * (hi if key == "decode" else lo):
                    reasons.append(f"{label} {_LABEL[key]}: baseline variation can hide a 10% loss.")
            if key == "decode" or (row.scenario, row.metric) in (
                ("long", "ttft"),
                ("long-two", "last"),
                ("fixed", "seconds"),
            ):
                visible.append(line)
            details.append(f"{line} {_span(key, left)} → {_span(key, right)} | {2 * len(row.losses)} |")
    for row in result["observations"]:
        side = "candidate" if row["arm"] == "B" else "base"
        values = ", ".join(
            f"{_LABEL[k if k != 'ttft' else 'first_token']} {float(row[k]):.3f}"
            for k in ("ttft", "decode", "seconds")
            if row[k] is not None
        )
        reasons.append(f"{_name(row['scenario'])} {side}: {values}; not compared.")
    if unrepeated:
        count = "one unrepeated loss" if len(unrepeated) == 1 else f"{len(unrepeated)} unrepeated losses"
        finding += f"; {count} listed below"
        flags.extend(unrepeated)
    elif result["regression"] == "no regression shown":
        finding += "; no scenario crossed its guard"
    inventory: list[str] = []
    counts: Counter[str] = Counter()
    for suite, tests in sorted(result["tests"].items()):
        for test, state in sorted(tests.items()):
            name = f"{_name(suite)}: {test if test in TESTS else 'other test'}"
            if state not in ("passed", "failed", "skipped", "blocked", "missing", "not_applicable", "not run"):
                state = "unknown"
            counts[state] += 1
            if state in ("passed", "not_applicable"):
                inventory.append(f"{name} ({state})")
            else:
                flags.insert(0, f"{name} ({state}).")
    if result["missing"]:
        flags.append("Not covered: " + ", ".join(map(_name, result["missing"])) + ".")
    if result["repeat"]:
        flags.append(
            "Needs confirmation: " + "; ".join(", ".join(map(_name, group)) for group in result["repeat"]) + "."
        )
    if result["failed"]:
        flags.insert(0, "The check stopped. Review the failed step before continuing.")
    if stale:
        flags.insert(0, "The PR head differs from the tested commit.")
    if report.get("grouping_control", {}).get("status") in ("different", "unknown"):
        flags.append("Grouping control unresolved. Check the isolated run before attributing a change.")
    commits = [v[:12] if re.fullmatch("[0-9a-f]{40}", v) else "unknown" for v in (plan["base"], plan["head"])]
    model = public_model(plan["model"]) or "model unknown"
    draft = ", ".join(d for d in result["drafters"] if d in ("dflash", "mtp", "off")) or "unknown"
    tested = ", ".join(map(_name, result["tested"])) or "no completed workload"
    totals = ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no recorded test inventory"
    lines = [
        "<!-- verification:start -->",
        "## Verification",
        "",
        f"**{status}** — {finding}.",
        "",
        f"{objective}; {'; '.join(summary)}.",
        "",
        f"`{commits[0]}` → `{commits[1]}`.",
        "",
        "### Red flags",
        "",
    ]
    if not flags:
        flags.append(
            "None detected in the tested scope."
            if result["coverage"] == "complete"
            and rounds
            and result["regression"] in ("not compared", "no regression shown")
            else "Evidence is partial or unpaired."
        )
    lines.extend(f"- {item}" for item in dict.fromkeys(flags))
    lines.extend(
        [
            "",
            "### Tested on",
            "",
            f"{_target(result['hardware'])}. {model}; drafter: {draft}.",
            "",
            "### What ran",
            "",
            f"{tested}. {rounds} fresh ABBA rounds ({4 * rounds} legs). CTest: {totals}.",
            "",
            *dict.fromkeys(reasons),
            "",
            "### Performance",
            "",
            f"Group margin: {margin:g}%. Noise can cause a false alarm or hide a slowdown, even one of 10%. "
            "A scenario median can hide a large loss on one request. Check the individual rows.",
            "Higher decode speed and lower first-token time are better. Possible loss is an estimate.",
            "",
        ]
    )
    if changes:
        lines.extend(
            ["| Group | Measure | Change | Loss still possible |", "| --- | --- | ---: | ---: |", *changes, ""]
        )
    if visible:
        lines.extend(["Individual medians for context:", "", *_TABLE, *visible])
    lines.extend(
        [
            "",
            "<details><summary>All observations and tests</summary>",
            "",
            "Upper estimates use pooled same-arm differences and a half-margin floor. "
            "Scenario guards use twice the allowance. These are not confidence limits.",
            "",
        ]
    )
    if details:
        lines.extend([_TABLE[0] + " Ranges | A count |", _TABLE[1] + " --- | ---: |", *details, ""])
    lines.extend([*(f"- {item}" for item in inventory), "", "</details>", "", "<!-- verification:end -->", ""])
    return "\n".join(lines)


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
        elif suite.status in ("blocked", "missing_evidence", "not_reached"):
            state = suite.status.replace("_", " ")
            if state not in counts:
                s.gaps.append(f"{suite.name}: {state}. Run the suite.")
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

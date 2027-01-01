"""Replay archived checks offline. Only pr.md is for publication."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from tools.check_coverage import Coverage, read_coverage, read_summary
from tools.check_devices import Snapshot, read_devices
from tools.check_evidence import Record, Source, read_evidence
from tools.check_metrics import Comparison, Group, Metrics, Output, Population, Range, request_comparisons, summarize
from tools.check_pr import render
from tools.check_public import PublicCheck, public_check

type Inventory = dict[str, list[str]]
_METRICS = (("decode", "decode"), ("first_token", "TTFT"), ("seconds", "total"))
_ORDER = ("paired", "check rounds", "candidate", "historical", "diagnostic")


@dataclass
class _Details:
    population: Population
    performance: list[str] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)
    acceptance: list[str] = field(default_factory=list)


@dataclass
class _Summary:
    simulated: bool = False
    inputs: list[str] = field(default_factory=list)
    verdicts: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    suites: list[str] = field(default_factory=list)
    details: list[_Details] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = ["# Archived offline replay", "", "Private evidence. No new statistical or merge verdict."]
        if self.simulated:
            lines.insert(0, "**Mock run. No hardware results.**\n")
        ordered = sorted(self.details, key=lambda item: _ORDER.index(item.population))
        performance = [line for item in ordered for line in item.performance]
        matches = [line for item in ordered for line in item.matches]
        for title, items in (
            ("What was read", self.inputs),
            ("Legacy verdicts", self.verdicts),
            ("Findings", [*self.findings, f"Coverage gaps: {len(self.gaps)} entries across the supplied checks."]),
            ("Coverage gaps", self.gaps),
            ("CTest suites", self.suites),
            ("All legs", performance),
            ("Matching subsets", matches),
            ("Draft acceptance by source", [line for item in ordered for line in item.acceptance]),
            ("Diagnostics and notes", self.diagnostics),
            ("Unresolved questions", self.questions),
            ("Next comparisons", self.next_steps),
        ):
            lines.extend(("", f"## {title}", ""))
            if items is performance:
                lines.extend(
                    (
                        "Median [min, max] A → B (change from A). Lower is better for TTFT and max duration (seconds); "
                        "higher is better for decode (tok/s). Duration is not makespan.",
                        "",
                    )
                )
            if items is matches:
                lines.extend(
                    ("Mode, request ID and 16-digit streamed output hash (includes tool data), not tokens.", "")
                )
            lines.extend(f"- {item}" for item in items or ["None recorded."])
        return "\n".join(lines) + "\n"


def _coverage(summary: _Summary, label: str, coverage: Coverage) -> None:
    verdict = coverage.legacy_verdict
    ref = f"summary.md:{coverage.verdict_line}" if verdict else "summary.md"
    summary.verdicts.append(f"{label} {ref}: {verdict or 'unknown'}")
    before = len(summary.gaps)
    for step, suite in coverage.suites.items():
        counts = Counter(test.status for test in suite.tests.values())
        detail = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
        summary.suites.append(f"{label} {step}: {suite.status}" + (f" ({detail})" if detail else ""))
        for name, test in suite.tests.items():
            if test.status not in ("passed", "not_applicable"):
                reason = f": {test.reason}" if test.reason else ""
                summary.gaps.append(f"{label} {step}: {test.status} {name}{reason}")
        if suite.status not in ("passed", "not_applicable"):
            missing = " (log missing)" if suite.log_missing else ""
            if suite.status not in counts or missing:
                summary.gaps.append(f"{label} {step}: {suite.status}{missing}")
    for name, outcome in coverage.omitted.items():
        summary.gaps.append(f"{label} omitted {name}: {outcome.reason}")
    if len(summary.gaps) > before:
        summary.questions.append(f"{label}: coverage incomplete. Which gaps affect the comparison?")


def _value(value: Range) -> str:
    if value.median is None or value.minimum is None or value.maximum is None:
        return "—"
    return f"{value.median:.3f} [{value.minimum:.3f}, {value.maximum:.3f}]"


def _separation(a: Range, b: Range) -> str:
    if a.count == b.count == 1:
        return "single run per side"
    if a.minimum is not None and b.maximum is not None and b.maximum < a.minimum:
        return f"all {b.count} B below all {a.count} A"
    if b.minimum is not None and a.maximum is not None and b.minimum > a.maximum:
        return f"all {b.count} B above all {a.count} A"
    return "ranges overlap"


def _timing(comparison: Comparison) -> str:
    counts = ", ".join(f"{len(data.legs)} {arm or '?'}" for arm, data in comparison.arms.items())
    cells: list[str] = []
    for key, name in _METRICS:
        delta = comparison.deltas[key]
        change = f"{delta.percent:+.2f}%" if delta.percent is not None else "not compared"
        values = [_value(getattr(data, key)) if (data := comparison.arms.get(arm)) else "—" for arm in ("A", "B")]
        cells.append(f"{name} {' → '.join(values)} ({change})")
    reasons = dict.fromkeys(d.reason for d in comparison.deltas.values() if d.reason)
    return "; ".join([counts, *cells, *reasons])


def _rate(rate: Range) -> str:
    if rate.minimum is None or rate.maximum is None:
        return "unavailable (n=0)"
    return f"{rate.minimum:.1%} to {rate.maximum:.1%} (n={rate.count})"


def _describe(summary: _Summary, label: str, group: Group, metrics: Metrics) -> _Details:
    details = _Details(group.population)
    name = f"{label} {group.population} {group.config}/{group.scenario}"
    if group.investigation and group.investigation != Path():
        name += f" [{group.investigation}]"
    all_legs = metrics.all_legs
    details.performance.append(f"{name}: {_timing(all_legs)}")
    for arm, data in all_legs.arms.items():
        rates = ", ".join(f"{source} {_rate(rate)}" for source, rate in data.rates.items())
        details.acceptance.append(f"{name} {arm}: {rates or 'unavailable'}")
    if {"A", "B"} <= all_legs.arms.keys():
        details.matches.append(
            f"{name}: {len(metrics.matching)} shared full signatures, {len(metrics.shared)} shared request hashes"
        )
        if not metrics.shared:
            summary.questions.append(f"{name}: no shared output across arms in the recorded hashes. Was work equal?")
        for signature, comparison in metrics.matching.items():
            hashes = ", ".join("/".join(key) for key in signature)
            details.matches.append(f"{name} full {hashes}: {_timing(comparison)}")
        for key, comparison in metrics.shared.items():
            details.matches.append(f"{name} request {'/'.join(key)}: {_timing(comparison)}")
    losses: list[str] = []
    for key, metric in _METRICS:
        delta = all_legs.deltas[key]
        if delta.percent is None or (delta.percent >= 0 if delta.better == "higher" else delta.percent <= 0):
            continue
        losses.append(metric)
        a, b = (getattr(all_legs.arms[arm], key) for arm in ("A", "B"))
        reason = f"; {delta.reason}" if delta.reason else ""
        summary.findings.append(f"{name}: {metric} {delta.percent:+.2f}%; {_separation(a, b)}{reason}")
    if losses:
        summary.next_steps.append(f"{name}: fresh ABBA to check the observed loss in {', '.join(losses)}.")
    return details


def _comparison(comparison: Comparison, verdicts: dict[Path, str]) -> Record:
    arms: list[Record] = []
    for arm, data in comparison.arms.items():
        legs: list[Record] = []
        for leg in data.legs:
            legs.append(
                {
                    "run": leg.run,
                    "failed": leg.failed,
                    "seconds": leg.seconds,
                    "first_token": leg.first_token,
                    "decode": leg.decode,
                    "ttft_count": leg.ttft_count,
                    "decode_count": leg.decode_count,
                    "rates": leg.rates,
                    "file": leg.rows[0].file,
                    "lines": [row.line for row in leg.rows],
                    "legacy_verdict": verdicts.get(leg.rows[0].key.directory),
                }
            )
        arms.append(
            {
                "arm": arm,
                "count": len(legs),
                "failed": data.failed,
                "legs": legs,
                "seconds": asdict(data.seconds),
                "first_token": asdict(data.first_token),
                "decode": asdict(data.decode),
                "acceptance": {name: asdict(rate) for name, rate in data.rates.items()},
            }
        )
    return {"arms": arms, "deltas": {key: asdict(delta) for key, delta in comparison.deltas.items()}}


def _output(key: Output) -> Record:
    mode, pid, sha = key
    return {"mode": mode, "id": pid, "sha": sha}


def _population(group: Group, metrics: Metrics, verdicts: dict[Path, str]) -> Record:
    return {
        **asdict(group),
        "all_legs": _comparison(metrics.all_legs, verdicts),
        "requests": [
            {"mode": mode, "id": pid, **_comparison(data, verdicts)}
            for (mode, pid), data in request_comparisons(group, metrics).items()
        ],
        "outputs": [
            {**_output(key), "counts": [{"arm": arm, "count": n} for arm, n in counts.items()]}
            for key, counts in metrics.outputs.items()
        ],
        "shared": [{**_output(key), **_comparison(data, verdicts)} for key, data in metrics.shared.items()],
        "matching": [
            {"signature": [_output(key) for key in signature], **_comparison(data, verdicts)}
            for signature, data in metrics.matching.items()
        ],
    }


def _source(root: Path, source: Source, label: str, summary: _Summary, snapshots: list[Snapshot]) -> Record:
    directory = source.directory.relative_to(root)
    path = directory / "results.jsonl"
    for issue in source.diagnostics:
        summary.diagnostics.append(f"{label} {path}:{issue.line or '?'}: {issue.reason}")
    for row in source.rows:
        if row.kind == "note":
            summary.diagnostics.append(
                f"{label} {path}:{row.line}: {row.data['note']} {row.key.request_id or ''}".rstrip()
            )
    devices: list[Record] = []
    for snapshot in snapshots:
        data = snapshot.devices
        devices.append({**asdict(snapshot), "observed_count": data.observed_count, "missing": data.missing})
        if snapshot.problem:
            summary.diagnostics.append(
                f"{label} {snapshot.file.relative_to(root)} {snapshot.phase}: {snapshot.problem}"
            )
    return {
        "directory": directory,
        "files": source.files,
        "leg": asdict(source.leg) if source.leg else None,
        "rows": [{"file": row.file, "line": row.line, "kind": row.kind, "data": row.data} for row in source.rows],
        "diagnostics": [asdict(issue) for issue in source.diagnostics],
        "devices": devices,
    }


def _relative(root: Path, value: object) -> object:
    if isinstance(value, Path):
        return str(value.relative_to(root) if value.is_absolute() else value)
    if isinstance(value, dict):
        return {key: _relative(root, item) for key, item in cast(Record, value).items()}
    if isinstance(value, tuple | list):
        return [_relative(root, item) for item in cast(Sequence[object], value)]
    return value


def _mock_file(path: Path) -> bool:
    if path.match("ctest-*.log") or path.match("ctest-*.xml"):
        with path.open("rb") as stream:
            return any(b"C0VEN MOCK TEST" in line for line in stream)
    if path.match("server-*.log"):
        with path.open("rb") as stream:
            return any(b"frontend.engine starting the engine:" in line and b"--backend mock" in line for line in stream)
    if path.match("metrics-*.json") or path.match("host*.json"):
        return bool(re.search(rb'"(?:version|backend)"\s*:\s*"mock"', path.read_bytes()))
    return False


def _archive(
    root: Path, label: str, inventory: Inventory, summary: _Summary, head: str | None
) -> tuple[Record, PublicCheck]:
    evidence = read_evidence(root)
    # Older workers marked only the enclosing run. Check it too when a user selects
    # a suite or an attempt, and propagate a mock label across combined reports.
    for directory in (root, *root.parents[:2]):
        policy = directory / "policy.json"
        if policy.is_file() and json.loads(policy.read_bytes()).get("simulated") is True:
            summary.simulated = True
    for source in evidence.sources:
        saved = source.directory / "summary.md"
        if (
            any("simulated" in row.data for row in source.rows)
            or (saved in source.files and saved.read_text(errors="replace").startswith("**Mock run."))
            or any(map(_mock_file, source.files))
        ):
            summary.simulated = True
    if not any(source.files for source in evidence.sources):
        raise ValueError(f"no recognized check evidence in {root}")
    check = evidence.sources[0]
    coverage = read_coverage(check, inventory)
    groups = Counter(s.leg.group for s in evidence.sources if s.leg)
    stray = [s.directory.relative_to(root) for s in evidence.sources[1:] if not s.leg]
    counts = ", ".join(f"{name}: {n}" for name, n in sorted(groups.items()))
    summary.inputs.append(
        f"{label} `{root}`: {groups.total()} fresh leg directories" + (f" ({counts})" if counts else "")
    )
    for directory in stray:
        summary.inputs.append(f"{label} unclassified: {directory}")
    _coverage(summary, label, coverage)
    verdicts: dict[Path, str] = {}
    if coverage.legacy_verdict:
        verdicts[root] = coverage.legacy_verdict
    if not check.files:
        summary.diagnostics.append(f"{label}: no recognized files at the check root")
    snapshots = {s.directory: read_devices(s) for s in evidence.sources}
    sources = [_source(root, s, label, summary, snapshots[s.directory]) for s in evidence.sources]
    headings = [coverage.heading] if coverage.heading else []
    for source, record in zip(evidence.sources[1:], sources[1:], strict=True):
        legacy = read_summary(source)
        if legacy.heading:
            headings.append(legacy.heading)
        record["summary"] = asdict(legacy)
        if legacy.verdict:
            verdicts[source.directory] = legacy.verdict
            if "Verdict: **pass" not in legacy.verdict:
                ref = source.directory.relative_to(root) / "summary.md"
                summary.verdicts.append(f"{label} {ref}:{legacy.line}: {legacy.verdict}")
    blocks: list[Record] = []
    for block in evidence.blocks:
        blocks.append(
            {"path": block.path, "group": block.group, "excluded": block.excluded, "problems": block.problems}
        )
        if block.excluded:
            why = ", ".join(block.problems) or "see leg diagnostics"
            summary.diagnostics.append(f"{label} {block.path}/{block.group}: excluded from pairing: {why}")
    populations: list[Record] = []
    # A failure against the first A can be recorded only in the check verdict.
    verdict = coverage.legacy_verdict or ""
    failure = re.search(r"Verdict: \*\*fail: run (\d+) \(([AB])", verdict)
    comparisons = summarize(evidence)
    for group, metrics in comparisons.items():
        if group.investigation and group.investigation.is_absolute():
            group = Group(group.population, group.config, group.scenario, group.investigation.relative_to(root))
        details = _describe(summary, label, group, metrics)
        if failure and group.investigation == Path():
            arm = metrics.all_legs.arms.get(failure[2])
            if arm and any(str(leg.run) == failure[1] for leg in arm.legs):
                details.performance.append(f"{label} {group.scenario} run {failure[1]}: {verdict}")
        summary.details.append(details)
        populations.append(_population(group, metrics, verdicts))
    public = public_check(
        evidence, coverage, snapshots, comparisons, headings=headings, verdicts=verdicts.values(), head=head
    )
    return {
        "public": asdict(public),
        "label": label,
        "root": str(root),
        "coverage": asdict(coverage),
        "fresh_leg_directories": groups.total(),
        "groups": dict(groups),
        "blocks": blocks,
        "unclassified": stray,
        "sources": sources,
        "populations": populations,
    }, public


def _inventory(path: Path) -> Inventory:
    raw: object = json.loads(path.read_bytes())
    if isinstance(raw, dict) and all(
        re.fullmatch(r"[\w.-]+", step)
        and isinstance(names, list)
        and all(isinstance(name, str) and name for name in cast(list[object], names))
        for step, names in cast(Record, raw).items()
    ):
        return cast(Inventory, raw)
    raise ValueError("inventory must map CTest steps to ordered lists of test names")


def _write(path: Path, text: str) -> None:
    # Replace the directory entry rather than following a link into an archive.
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        stream.write(text.encode())
        stream.close()
        Path(stream.name).replace(path)


def main(argv: Sequence[str] | None = None) -> None:
    """Write report.json, summary.md and public pr.md or print the latter alone with --format pr.
    Parse argv (default: command line); exit on input or I/O errors.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--inventory", type=Path, help='JSON for all roots, e.g. {"gpu":["smoke"],"edges":[]}')
    parser.add_argument("--out", type=Path)
    parser.add_argument("--format", choices=["pr"], help="print public Markdown")
    parser.add_argument("--head", help="check the tested commit against this PR head")
    args = parser.parse_args(argv)
    roots = [path.resolve() for path in cast(list[Path], [args.directory, *args.also])]
    if args.head is not None and not re.fullmatch("[0-9a-fA-F]{7,40}", args.head):
        parser.error("expected a hexadecimal commit ID")
    out: Path | None = args.out.resolve() if args.out else None
    if not out and not args.format:
        parser.error("provide --out or --format pr")
    if out and any(out.is_relative_to(root) for root in roots):
        parser.error("write the report outside the evidence directories")
    if out and args.inventory and args.inventory.resolve() in (out / "summary.md", out / "report.json", out / "pr.md"):
        parser.error("the report would replace the inventory")
    summary = _Summary()
    archives: list[object] = []
    checks: list[PublicCheck] = []
    try:
        inventory = _inventory(args.inventory) if args.inventory else {}
        for index, root in enumerate(roots, 1):
            archive, check = _archive(root, f"#{index}", inventory, summary, args.head)
            checks.append(check)
            archives.append(_relative(root, archive))
        if summary.simulated and args.format:
            parser.error("cannot publish mock results in PR format")
        markdown = "**Mock run. No hardware results.**\n" if summary.simulated else render(checks)
        if args.format:
            print(markdown, end="")
        if not out:
            return
        report = {
            **({"simulated": True} if summary.simulated else {}),
            "schema_version": 1,
            "status": "archived offline replay; no new statistical or merge verdict",
            "sources": archives,
            "diagnostics": summary.diagnostics,
            "unresolved_questions": summary.questions,
            "next_comparisons": summary.next_steps,
        }
        text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
        out.mkdir(parents=True, exist_ok=True)
        _write(out / "report.json", text + "\n")
        _write(out / "summary.md", summary.markdown())
        _write(out / "pr.md", markdown)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""Reconcile saved CTest results and explicit omissions in a check directory."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tools.check_evidence import Source

type Status = Literal[
    "passed", "failed", "skipped", "omitted", "not_reached", "missing_evidence", "not_applicable", "unknown_selection"
]


@dataclass(frozen=True)
class Outcome:
    """One test or group, with one-based lines in its source file and any stated reason."""

    status: Status
    lines: tuple[int, ...] = ()
    reason: str | None = None
    file: Path | None = None


@dataclass
class Suite:
    """Log path, ordered required names (None if unknown), status, outcomes by name and whether the log was absent."""

    log: Path
    required: tuple[str, ...] | None
    status: Status
    tests: dict[str, Outcome]
    log_missing: bool = False


@dataclass
class Coverage:
    """CTest suites by step, omitted served groups by name and the original summary verdict line, if present."""

    suites: dict[str, Suite]
    omitted: dict[str, Outcome]
    legacy_verdict: str | None


_RESULT = re.compile(
    r"\s*(\d+)/(\d+)\s+Test\s+#\d+:\s+(.+?)\s+\.+\s*(?:\*+)?"
    r"(Passed|Skipped|Not Run|Failed|Timeout|Exception|Subprocess aborted|SEGFAULT|ILLEGAL|INTERRUPT|NUMERICAL)"
    r"(?=\W|\d)(?:(.*?)\s*[\d.]+\s+sec|\s+\((Disabled|Skipped)\))\s*$"
)
_LISTED = re.compile(r"\s*\d+\s+-\s+(.+?)\s+\(([^)]+)\)(?:\s+.*)?$")


def _record(tests: dict[str, Outcome], name: str, result: Outcome) -> None:
    previous = tests.get(name)
    if previous:
        # A repeated mention must not turn a failure into a skip or a skip into a pass.
        order = ("failed", "skipped", "passed")
        worst = min(previous, result, key=lambda item: order.index(item.status))
        result = Outcome(worst.status, previous.lines + result.lines, worst.reason or result.reason)
    tests[name] = result


def read_ctest(log: Path, inventory: Sequence[str] | None = None) -> Suite:
    """Read one log. Only an explicit inventory establishes selection. Missing logs yield missing evidence;
    other I/O errors propagate. An empty inventory declares the suite inapplicable unless tests actually ran.
    """
    required = tuple(inventory) if inventory is not None else None
    tests: dict[str, Outcome] = {}
    log_missing = False
    try:
        lines = log.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        log_missing = True
        lines = []
    listed = False
    done = total = 0
    started: set[str] = set()
    for number, line in enumerate(lines, 1):
        if match := _RESULT.match(line):
            done, total = int(match[1]), int(match[2])
            name, label, detail = match[3], match[4], (match[6] or match[5]).strip()
            status: Status = "failed"
            if label == "Passed":
                status = "passed"
            elif label == "Skipped" or (label == "Not Run" and detail.strip("()") in ("Disabled", "Skipped")):
                status = "skipped"
            _record(tests, name, Outcome(status, (number,), detail or None))
        elif listed and (match := _LISTED.match(line)):
            status = "skipped" if match[2] in ("Skipped", "Disabled") else "failed"
            _record(tests, match[1], Outcome(status, (number,), match[2]))
        elif match := re.match(r"\s*Start\s+\d+:\s+(.+)", line):
            started.add(match[1].strip())
        else:
            listed = line.strip() in ("The following tests did not run:", "The following tests FAILED:")

    # A hole in a complete log is different from the unseen tail of an interrupted ordered run.
    if required is not None:
        interrupted = done < total == len(required) and tuple(tests) == required[:done]
        for name in required:
            if name not in tests:
                tests[name] = Outcome("not_reached" if interrupted and name not in started else "missing_evidence")

    if not tests:
        status = "not_applicable" if required == () else "missing_evidence"
    elif any(test.status == "failed" for test in tests.values()):
        status = "failed"
    elif required is None:
        status = "unknown_selection"
    else:
        priority = ("missing_evidence", "not_reached", "skipped", "passed")
        status = min(tests.values(), key=lambda item: priority.index(item.status)).status
    return Suite(log, required, status, tests, log_missing)


def read_coverage(source: Source, inventories: Mapping[str, Sequence[str]] | None = None) -> Coverage:
    """Read a check root, with optional ordered inventories by CTest step. Summary lines refer to summary.md;
    note lines refer to results.jsonl. Missing summaries leave the verdict unknown. Other I/O errors propagate.
    """
    inventories = inventories or {}
    steps = {"gpu", "edges", *inventories}
    steps.update(path.stem.removeprefix("ctest-") for path in source.files if path.match("ctest-*.log"))
    omitted: dict[str, Outcome] = {}
    failed: set[str] = set()
    for row in source.rows:
        if row.kind == "command" and isinstance(step := row.data["step"], str) and "/" not in step:
            steps.add(step)
            if row.data["rc"] != 0:
                failed.add(step)
        elif row.kind == "note" and (match := re.fullmatch(r"(?:edges: )?(\S+) not run: (.+)", str(row.data["note"]))):
            omitted[match[1]] = Outcome("omitted", (row.line,), match[2], row.file)
    suites = {step: read_ctest(source.directory / f"ctest-{step}.log", inventories.get(step)) for step in sorted(steps)}
    for step in failed:
        suites[step].status = "failed"

    verdict = None
    summary = source.directory / "summary.md"
    if summary in source.files:
        for number, line in enumerate(summary.read_text(errors="replace").splitlines(), 1):
            if "Verdict: **" in line and verdict is None:
                verdict = line
            if line.startswith("| 5. Edges |") and "; not run: " in line:
                reasons = line.split("; not run: ", 1)[1].removesuffix(" |")
                for match in re.finditer(r"(?:^|, )(\S+) \((.+?)\)(?=, \S+ \(|$)", reasons):
                    omitted[match[1]] = Outcome("omitted", (number,), match[2], summary)
    return Coverage(suites, omitted, verdict)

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
    """CTest suites by step, omitted groups, verbatim verdict with one-based line and first-line check heading."""

    suites: dict[str, Suite]
    omitted: dict[str, Outcome]
    legacy_verdict: str | None
    verdict_line: int | None = None
    heading: str | None = None


# CMake v4.2.0, Source/CTest/cmCTestRunTest.cxx (EndTest) and cmCTestTestHandler.cxx
# (GetTestStatus). Exception text is system-dependent and failure reasons can span lines.
_RESULT = re.compile(r"\s*(\d+)/(\d+)\s+Test\s+#(\d+):\s+(.+?)\s*\.{3,}\s*(.*)")
_TIMED = re.compile(r"(.*?)\s*\d+\.\d+\s+sec\s*$")
_LISTED = re.compile(r"\s*\d+\s+-\s+(.+?)\s+\(([^)]+)\)(?:\s+.*)?$")


def _outcome(text: str, number: int) -> Outcome:
    timed = _TIMED.fullmatch(text)
    result = (timed[1] if timed else text).strip().removeprefix("***")
    if not result:
        return Outcome("missing_evidence", (number,), "incomplete result")
    if result in ("Passed", "Skipped"):
        if not timed:
            return Outcome("missing_evidence", (number,), "incomplete result")
        return Outcome("passed" if result == "Passed" else "skipped", (number,))
    if result in ("Not Run (Disabled)", "Not Run (Skipped)"):
        return Outcome("skipped", (number,), result.removeprefix("Not Run (").removesuffix(")"))
    return Outcome("failed", (number,), result)


def _record(tests: dict[str, Outcome], name: str, result: Outcome) -> None:
    previous = tests.get(name)
    if previous:
        # A repeated mention must not turn a failure into a skip or a skip into a pass.
        order = ("failed", "missing_evidence", "skipped", "passed")
        worst = min(previous, result, key=lambda item: order.index(item.status))
        result = Outcome(worst.status, previous.lines + result.lines, worst.reason or result.reason)
    tests[name] = result


def read_ctest(log: Path, inventory: Sequence[str] | None = None, *, strict_counts: bool = False) -> Suite:
    """Read one log. Only an explicit inventory establishes selection. Missing logs yield missing evidence;
    other I/O errors propagate. An empty inventory declares the suite inapplicable unless tests actually ran.
    With strict_counts, require a complete set of result positions and distinct CTest IDs for a pass.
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
    positions: set[int] = set()
    identifiers: set[int] = set()
    coherent = True
    started: dict[str, int] = {}
    for number, line in enumerate(lines, 1):
        if match := _RESULT.match(line):
            done, total, identifier = int(match[1]), int(match[2]), int(match[3])
            # Parallel workers need not finish in inventory order. Test IDs can be sparse.
            if (
                required is None
                or total != len(required)
                or not 1 <= done <= total
                or done in positions
                or not identifier
                or identifier in identifiers
                or match[4] in tests
            ):
                coherent = False
            positions.add(done)
            identifiers.add(identifier)
            started.pop(match[4], None)
            _record(tests, match[4], _outcome(match[5], number))
        elif re.match(r"\s*\d+/\d+\s+Test\b", line):
            coherent = False
        elif listed and (match := _LISTED.match(line)):
            started.pop(match[1], None)
            status: Status = "skipped" if match[2] in ("Skipped", "Disabled") else "failed"
            _record(tests, match[1], Outcome(status, (number,), match[2]))
        elif match := re.match(r"\s*Start\s+\d+:\s+(.+)", line):
            started[match[1].strip()] = number
        else:
            listed = line.strip() in ("The following tests did not run:", "The following tests FAILED:")

    # A hole in a complete log is different from the unseen tail of an interrupted ordered run.
    interrupted = required is not None and done < total == len(required) and tuple(tests) == required[:done]
    for name, number in started.items():
        _record(tests, name, Outcome("missing_evidence", (number,), "started but unfinished"))
    if required is not None:
        for name in required:
            if name not in tests:
                tests[name] = Outcome("not_reached" if interrupted else "missing_evidence")

    if not tests:
        status = "not_applicable" if required == () else "missing_evidence"
    elif any(test.status == "failed" for test in tests.values()):
        status = "failed"
    elif required is None:
        status = "unknown_selection"
    else:
        priority = ("missing_evidence", "not_reached", "skipped", "passed")
        status = min(tests.values(), key=lambda item: priority.index(item.status)).status
        if strict_counts and status == "passed" and (not coherent or len(positions) != len(required)):
            status = "missing_evidence"
    return Suite(log, required, status, tests, log_missing)


@dataclass
class Legacy:
    """Verbatim check heading, verdict and one-based verdict line in summary.md, with explicit omissions."""

    heading: str | None
    verdict: str | None
    line: int | None
    omitted: dict[str, Outcome]


def read_summary(source: Source) -> Legacy:
    """Read an inventoried summary once. Missing fields stay unknown. File errors propagate."""
    summary = source.directory / "summary.md"
    result = Legacy(None, None, None, {})
    if summary not in source.files:
        return result
    for number, line in enumerate(summary.read_text(errors="replace").splitlines(), 1):
        if number == 1 and line.startswith("# Check of "):
            result.heading = line
        if "Verdict: **" in line and result.verdict is None:
            result.verdict = line
            result.line = number
        if line.startswith("| 5. Edges |") and "; not run: " in line:
            reasons = line.split("; not run: ", 1)[1].removesuffix(" |")
            for match in re.finditer(r"(?:^|, )(\S+) \((.+?)\)(?=, \S+ \(|$)", reasons):
                result.omitted[match[1]] = Outcome("omitted", (number,), match[2], summary)
    return result


def read_coverage(source: Source, inventories: Mapping[str, Sequence[str]] | None = None) -> Coverage:
    """Read a check root, with optional ordered inventories by CTest step. Summary lines refer to summary.md;
    note lines refer to results.jsonl. Missing summaries leave the verdict unknown. Other I/O errors propagate.
    """
    inventories = inventories or {}
    steps = {"gpu", "edges", *inventories}
    steps.update(path.stem.removeprefix("ctest-") for path in source.files if path.match("ctest-*.log"))
    omitted: dict[str, Outcome] = {}
    commands: set[str] = set()
    failed: set[str] = set()
    for row in source.rows:
        if row.kind == "command" and isinstance(step := row.data["step"], str) and "/" not in step:
            commands.add(step)
            if row.data["rc"] != 0:
                failed.add(step)
        elif row.kind == "note" and (match := re.fullmatch(r"(?:edges: )?(\S+) not run: (.+)", str(row.data["note"]))):
            omitted[match[1]] = Outcome("omitted", (row.line,), match[2], row.file)
    steps.update(commands)
    suites = {step: read_ctest(source.directory / f"ctest-{step}.log", inventories.get(step)) for step in sorted(steps)}
    for step in failed:
        suites[step].status = "failed"

    legacy = read_summary(source)
    verdict = legacy.verdict
    omitted.update(legacy.omitted)

    # Check stops on failure. The optional matvec command follows gpu and precedes edges.
    stopped = verdict is not None and verdict.split("Verdict: **", 1)[1].startswith(("fail", "running"))
    earlier = {"matvec": ("gpu",), "edges": ("gpu", "matvec")}
    reached = commands | {step for step, suite in suites.items() if not suite.log_missing}
    # Quick served runs and claims follow GPU tests but can stop the check before edges.
    if any(row.kind in ("claim", "end") for row in source.rows):
        reached.update(("gpu", "matvec"))
    if any(row.kind == "end" and row.key.config in ("same-tokens", "one-card") for row in source.rows):
        reached.add("edges")
    for later, prior in earlier.items():
        if later in reached:
            reached.update(prior)
    for step, suite in suites.items():
        if step in commands or not suite.log_missing or suite.required == ():
            continue
        prior_failed = any(suites[s].status == "failed" for s in earlier.get(step, ()) if s in suites)
        if step not in reached and (stopped or prior_failed):
            suite.status = "not_reached"
            suite.tests = {name: Outcome("not_reached") for name in suite.tests}
        elif suite.required is None:
            suite.status = "unknown_selection"
    return Coverage(suites, omitted, verdict, legacy.line, legacy.heading)

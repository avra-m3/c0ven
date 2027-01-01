"""Reconcile saved CTest results and explicit omissions in a check directory."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tools.check_ctest import card_gap
from tools.check_evidence import Record, Row, Source

type Status = Literal[
    "passed",
    "failed",
    "blocked",
    "skipped",
    "omitted",
    "not_reached",
    "missing_evidence",
    "not_applicable",
    "unknown_selection",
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
_RESULT = re.compile(r"\s*(\d+)/(\d+)\s+Test\s+#\d+:\s+(.+?)\s*\.{3,}\s*(.*)")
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
    started: dict[str, int] = {}
    for number, line in enumerate(lines, 1):
        if match := _RESULT.match(line):
            done, total = int(match[1]), int(match[2])
            started.pop(match[3], None)
            _record(tests, match[3], _outcome(match[4], number))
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


_VERDICT: dict[str, Status] = {"pass": "passed", "blocked": "blocked", "fail": "failed"}
_SAVED_STATUS: dict[str, Status] = {
    "passed": "passed",
    "failed": "failed",
    "skipped": "skipped",
    "not_applicable": "not_applicable",
}
_STOP = ("failed", "blocked")
_VERDICT_ORDER = ("fail", "blocked", "pass")


def _names(value: object) -> tuple[str, ...] | None:
    if isinstance(value, list):
        items = cast(list[object], value)
        names = tuple(name for name in items if isinstance(name, str))
        if len(names) == len(items):
            return names
    return None


def _devices(data: Record) -> int | None:
    count = data.get("devices")
    return count if type(count) is int and count > 0 else None


def _missing_required(name: str, status: str | None, selected: set[str]) -> bool:
    return status in (None, "not_applicable") or (status == "passed" and name not in selected)


def _saved_ctest(row: Row, log: Path, inventory: Sequence[str]) -> Suite:
    names = _names(row.data.get("required"))
    results = row.data.get("results")
    status = _VERDICT[row.data["verdict"]]
    if names is None or not isinstance(results, dict):
        return Suite(log, None, status if status in _STOP else "missing_evidence", {}, not log.exists())
    required = tuple(dict.fromkeys((*names, *inventory)))
    selected = set(_names(row.data.get("selected")) or ())
    devices = _devices(row.data)
    tests: dict[str, Outcome] = {}
    for name, value in cast(dict[str, object], results).items():
        if not isinstance(value, dict):
            continue
        result = cast(Record, value)
        reported = result.get("status")
        outcome = _SAVED_STATUS.get(reported, "missing_evidence") if isinstance(reported, str) else "missing_evidence"
        reason = result.get("reason")
        if name in required:
            if _missing_required(name, outcome, selected):
                outcome = "missing_evidence"
            elif outcome == "passed" and (gap := card_gap(name, result, devices)):
                outcome, reason = "blocked", gap
        tests[name] = Outcome(outcome, (row.line,), reason if isinstance(reason, str) else None, row.file)

    for name in required:
        tests.setdefault(name, Outcome("missing_evidence"))
    if status == "passed":
        rc = row.data.get("returncode")
        if any(test.status == "failed" for test in tests.values()):
            status = "failed"
        elif (
            type(rc) is not int
            or rc != 0
            or not names
            or not selected <= tests.keys()
            or any(tests[name].status != "passed" for name in required)
        ):
            status = "missing_evidence"
    return Suite(log, required, status, tests, not log.exists())


def _encoder_gap(data: Record) -> tuple[str, Status, str | None] | None:
    status = _VERDICT[data["verdict"]]
    summary = data.get("summary")
    if status == "passed":
        required = _names(data.get("required"))
        results = data.get("results")
        if (
            required
            and isinstance(results, dict)
            and all(
                isinstance(result := cast(Record, results).get(name), dict)
                and cast(Record, result).get("status") == "passed"
                for name in required
            )
        ):
            return None
        status, summary = "missing_evidence", "incomplete encoder results"
    name = "qwen4_encoder_test" if data["profile"] == "qwen4" else "encoder_test"
    return name, status, summary if isinstance(summary, str) else None


def _apply_encoder(suite: Suite, row: Row) -> None:
    gap = _encoder_gap(row.data)
    if not gap:
        return
    name, status, summary = gap
    priority = ("failed", "blocked", "missing_evidence", "passed")
    if (
        (test := suite.tests.get(name)) is None
        or test.status not in priority
        or priority.index(status) < priority.index(test.status)
    ):
        suite.tests[name] = Outcome(status, (row.line,), summary, row.file)
    if suite.status not in priority or priority.index(status) < priority.index(suite.status):
        suite.status = status


def ctest_statuses(events: Iterable[Record]) -> dict[str, dict[str, str]]:
    """Return the last CTest statuses per suite in one runner log, including v1 discovery, card and encoder checks.
    Keep legacy status names. Missing CTest result fields raise KeyError.
    """
    tests: dict[str, dict[str, str]] = {}
    encoder: Record | None = None
    for row in events:
        if row.get("event") != "ctest":
            # Check writes the subcase judgment immediately before its edges invocation.
            if row.get("event") == "encoder" and row.get("v") == 1 and row.get("verdict") in _VERDICT_ORDER:
                encoder = row
            continue
        states = tests[row["suite"]] = {name: result["status"] for name, result in row["results"].items()}
        if row.get("v") == 1:
            selected = set(_names(row.get("selected")) or ())
            for name in _names(row.get("required")) or ():
                state = states.get(name)
                if _missing_required(name, state, selected):
                    states[name] = "missing"
                elif state == "passed" and card_gap(name, row["results"][name], _devices(row)):
                    states[name] = "blocked"
            if (
                row["suite"] == "edges"
                and encoder
                and encoder.get("profile") in ("flash-next", "qwen4")
                and encoder["profile"] == row.get("profile")
                and (gap := _encoder_gap(encoder))
            ):
                name, status, _ = gap
                if states.get(name) in ("passed", "missing"):
                    states[name] = "missing" if status == "missing_evidence" else status
        encoder = None
    return tests


def read_coverage(source: Source, inventories: Mapping[str, Sequence[str]] | None = None) -> Coverage:
    """Read saved verdicts and ordered requirements by CTest step, or reconcile older logs and summary.md.
    An optional inventory can require additional tests. Structured outcomes cite results.jsonl.
    Missing summaries leave the legacy verdict unknown. Other I/O errors propagate.
    """
    inventories = inventories or {}
    steps = {"gpu", "edges", *inventories}
    steps.update(path.stem.removeprefix("ctest-") for path in source.files if path.match("ctest-*.log"))
    omitted: dict[str, Outcome] = {}
    commands: set[str] = set()
    failed: set[str] = set()
    saved: dict[str, Row] = {}
    encoders: list[Row] = []
    for row in source.rows:
        if row.kind == "note" and row.data.get("v") == 1 and row.data.get("verdict") in _VERDICT_ORDER:
            event = row.data.get("event")
            if event == "ctest" and isinstance(step := row.data.get("suite"), str) and "/" not in step:
                prev = saved.get(step)
                rank = _VERDICT_ORDER.index(row.data["verdict"])
                if prev is None or rank < _VERDICT_ORDER.index(prev.data["verdict"]):
                    saved[step] = row
            elif event == "encoder" and row.data.get("profile") in ("qwen4", "flash-next"):
                encoders.append(row)
        elif row.kind == "command" and isinstance(step := row.data["step"], str) and "/" not in step:
            commands.add(step)
            if row.data["rc"] != 0:
                failed.add(step)
        elif row.kind == "note" and (match := re.fullmatch(r"(?:edges: )?(\S+) not run: (.+)", str(row.data["note"]))):
            omitted[match[1]] = Outcome("omitted", (row.line,), match[2], row.file)
    steps.update(commands | saved.keys())
    suites: dict[str, Suite] = {}
    for step in sorted(steps):
        log = source.directory / f"ctest-{step}.log"
        if step in saved:
            suites[step] = _saved_ctest(saved[step], log, inventories.get(step, ()))
        else:
            suites[step] = read_ctest(log, inventories.get(step))
        if step in failed and (step not in saved or saved[step].data["verdict"] == "pass"):
            suites[step].status = "failed"
    recorded = commands | saved.keys()
    for row in encoders:
        if "edges" not in saved or row.data["profile"] == saved["edges"].data.get("profile"):
            _apply_encoder(suites["edges"], row)
            recorded.add("edges")

    legacy = read_summary(source)
    verdict = legacy.verdict
    omitted.update(legacy.omitted)

    # Check stops on failure. The optional matvec command follows gpu and precedes edges.
    stopped = verdict is not None and verdict.split("Verdict: **", 1)[1].startswith(("fail", "running"))
    earlier = {"matvec": ("gpu",), "edges": ("gpu", "matvec")}
    reached = recorded | {step for step, suite in suites.items() if not suite.log_missing}
    # Quick served runs and claims follow GPU tests but can stop the check before edges.
    if any(row.kind in ("claim", "end") for row in source.rows):
        reached.update(("gpu", "matvec"))
    if any(row.kind == "end" and row.key.config in ("same-tokens", "one-card") for row in source.rows):
        reached.add("edges")
    for later, prior in earlier.items():
        if later in reached:
            reached.update(prior)
    for step, suite in suites.items():
        if step in recorded or not suite.log_missing or suite.required == ():
            continue
        prior_failed = any(suites[s].status in _STOP for s in earlier.get(step, ()) if s in suites)
        if step not in reached and (stopped or prior_failed):
            suite.status = "not_reached"
            suite.tests = {name: Outcome("not_reached") for name in suite.tests}
        elif suite.required is None:
            suite.status = "unknown_selection"
    return Coverage(suites, omitted, verdict, legacy.line, legacy.heading)

"""Write-once evidence for separate verification holds. The caller owns the run directory lock."""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from tools import check
from tools.verify_files import digest, encode, files, parse, publish, raw, require
from tools.verify_resume import Boundary


@dataclass(frozen=True)
class Journal:
    """Sealed work, last sealed totals, reservation count and the name awaiting explicit recovery, if any."""

    done: frozenset[str]
    skipped: frozenset[str]
    last: Boundary
    count: int
    unresolved: str | None
    attempts: frozenset[str]
    gpu: check.Rec | None
    passed: tuple[Path, ...]


def _evidence(directory: Path) -> check.Rec:
    logs = directory / "suite"
    gpu = directory / "gpu-tests.json"
    return dict(
        suite=files(logs) if logs.exists(follow_symlinks=False) else None,
        gpu=digest(raw(gpu)) if gpu.exists(follow_symlinks=False) else None,
    )


def _attempt(directory: Path) -> str | None:
    piece = parse(raw(directory / "start.json"))["piece"]
    attempt = piece.get("attempt")
    if attempt is None:
        return None
    name = piece["name"]
    prefix = f"block-{name.removeprefix('block:')}-attempt" if name.startswith("block:") else "final"
    if not isinstance(attempt, str) or not re.fullmatch(r"(?:block-[1-9]\d*-attempt|final)-[1-9]\d*", attempt):
        raise ValueError("invalid piece attempt")
    require(attempt.startswith(prefix + "-"), "wrong piece attempt")
    return attempt


def record(directory: Path, comparison: str, status: str, reason: str = "") -> None:
    """Bind a piece outcome to its start, comparison digest and suite logs. I/O and validation errors propagate."""
    row: check.Rec = dict(
        start=digest(raw(directory / "start.json")),
        comparison=comparison,
        status=status,
        reason=reason,
        evidence=_evidence(directory),
    )
    if status == "passed" and (attempt := _attempt(directory)):
        row["outcome"] = digest(raw(directory.parent / attempt / "outcome.json"))
    publish(directory / "piece.json", encode(dict(row, sha256=digest(encode(row)))))


def _seal(directory: Path, interruption: str | None, attempt: str | None) -> bytes:
    row: check.Rec = dict(result=digest(raw(directory / "piece.json")), end=digest(raw(directory / "end.json")))
    if interruption is not None:
        require(bool(interruption.strip()), "empty interruption")
        row["interruption"] = interruption
        if attempt:
            require(attempt == _attempt(directory), "changed attempt")
            row.update(attempt=attempt, outcome=digest(raw(directory.parent / attempt / "outcome.json")))
        row["sha256"] = digest(encode(row))
    return encode(row)


def seal(directory: Path, *, interruption: str | None = None) -> None:
    """Pin the result and totals once. A confirmed interruption seals diagnostics only, never a pass."""
    attempt = _attempt(directory) if interruption else None
    if not attempt or not (directory.parent / attempt / "outcome.json").exists(follow_symlinks=False):
        attempt = None
    publish(directory / "piece.seal", _seal(directory, interruption, attempt))


def read(root: Path, preparation: str, *, reconcile: str | None = None) -> Journal:
    """Check the chain and suite evidence for this preparation. Only a confirmed last interruption may lack a seal.
    Failures, missing evidence and drift raise ValueError. I/O errors propagate.
    """
    return _read(root, preparation, reconcile=reconcile, reporting=False)


def for_report(root: Path, preparation: str) -> Journal:
    """Read sealed evidence without authorizing execution. Allow a failed or unfinished last worker for diagnosis."""
    return _read(root, preparation, reconcile=None, reporting=True)


def _read(root: Path, preparation: str, *, reconcile: str | None, reporting: bool) -> Journal:
    count = len(list(root.glob("reservation-*")))
    comparison = digest(raw(root / "plan.json")) if (root / "plan.json").exists(follow_symlinks=False) else ""
    done: set[str] = set()
    passed: list[Path] = []
    skipped: set[str] = set()
    attempts: set[str] = set()
    gpu_result = None
    last = Boundary(True, 0, 0)
    unresolved = None
    for index in range(1, count + 1):
        directory = root / f"reservation-{index}"
        require(directory.is_dir() and not directory.is_symlink(), "invalid reservation directory")
        start = raw(directory / "start.json")
        header = parse(start)
        piece: check.Rec = header.get("piece", {})
        require(piece.get("preparation") == preparation, "different preparation or mode")
        require(piece["index"] == index and header["boundary"] == asdict(last), "broken piece accounting")
        name = piece["name"]
        require(isinstance(name, str) and name not in done, "invalid or repeated piece")
        result = directory / "piece.json"
        sealed = directory / "piece.seal"
        complete = sealed.exists(follow_symlinks=False)
        if not complete:
            require(
                index == count and (reporting or bool(reconcile and reconcile.strip())),
                "unresolved piece; confirm interruption",
            )
            gpu = directory / "gpu-tests.json"
            if not reporting and gpu.exists(follow_symlinks=False):
                require(parse(raw(gpu)).get("status") == "passed", "failed GPU tests")
            unresolved = name
        if not result.exists(follow_symlinks=False):
            require(not complete and not (directory / "end.json").exists(follow_symlinks=False), "missing piece result")
            continue
        row = parse(raw(result))
        require(row.pop("sha256", None) == digest(encode(row)) and row["start"] == digest(start), "changed piece")
        if row["status"] == "failed":
            require(reporting and index == count, f"failed piece {name}: {row['reason']}")
        else:
            require(row["status"] in ("passed", "interrupted", "deferred", "skipped"), "unknown piece outcome")
        require(row["evidence"] == _evidence(directory), "changed suite evidence")
        if row["status"] in ("passed", "skipped"):
            require(comparison != "" and comparison == row["comparison"], "different piece comparison")
            if row["status"] == "passed" and (attempt := _attempt(directory)):
                require(row.get("outcome") == digest(raw(root / attempt / "outcome.json")), "changed piece outcome")
        interruption = None
        if complete:
            data = raw(sealed)
            fields = parse(data)
            interruption = fields.get("interruption")
            require(interruption is None or isinstance(interruption, str), "invalid interruption")
            require(data == _seal(directory, interruption, fields.get("attempt")), "changed piece totals")
            current = Boundary(**parse(raw(directory / "end.json")))
            require(current.elapsed >= last.elapsed and current.pages >= last.pages, "piece totals reset")
            last = current
        incomplete = not complete or interruption is not None or row["status"] == "interrupted"
        # The pinned suite failure stands even if the worker died before sealing its totals.
        # Only a fully accounted worker can earn a pass.
        if reporting and row["evidence"]["gpu"] is not None:
            data = raw(directory / "gpu-tests.json")
            require(digest(data) == row["evidence"]["gpu"], "changed GPU test result")
            status = parse(data)
            require(name in ("gpu", "matvec") and status.get("status") in ("passed", "failed"), "invalid GPU result")
            if status["status"] == "failed":
                require(row["status"] == "failed", "inconsistent GPU failure")
                if incomplete:
                    status["reason"] = "incomplete reservation: " + status["reason"]
                gpu_result = status
            elif not incomplete and row["status"] == "passed":
                gpu_result = status
        if incomplete or row["status"] == "failed":
            continue
        require(last.eligible, "ineligible piece end")
        if row["status"] in ("passed", "skipped"):
            done.add(name)
            if row["status"] == "passed":
                passed.append(directory / "suite")
            if row["status"] == "passed" and (attempt := _attempt(directory)):
                attempts.add(attempt)
            if row["status"] == "skipped":
                skipped.add(name)
    return Journal(
        frozenset(done), frozenset(skipped), last, count, unresolved, frozenset(attempts), gpu_result, tuple(passed)
    )


def check_next(journal: Journal) -> str | None:
    """Read the next operation chosen by the check judge. Only sealed passes can advance it."""
    name = parse(raw(journal.passed[-1] / "check.json"))["next"] if journal.passed else "gpu"
    require(journal.unresolved in (None, name), "unexpected interrupted check")
    return name


class _Pending(Exception):
    pass


class _CheckPieces:
    """Replay the judge from sealed operation results. Only the named, not-yet-run operation can use devices."""

    def __init__(self, runner: check.Check, passed: tuple[Path, ...], name: str) -> None:
        self.runner = runner
        self.previous = iter(passed)
        self.name = name
        self.replaying = True
        self.row: check.Rec = {"name": name, "next": None}

    def perform[T: (str, check.Step, list[check.Run])](self, name: str, work: Callable[[], T]) -> T:
        runner = self.runner
        if previous := next(self.previous, None):
            row = parse(raw(previous / "check.json"))
            require(name == row["name"], "check sequence changed")
            runs = [check.Run.from_stored(r) for r in row["runs"]]
            runner.runs.extend(runs)
            runner.host = row["host"]
            runner.base = [check.Run.from_stored(r) for r in row["base"]]
            runner.started = row["started"]
            if "step" in row:
                return cast(T, check.Step(**row["step"]))
            return cast(T, row.get("text", [r for r in runs if not r.discarded]))
        if not self.replaying:
            self.row["next"] = name
            raise _Pending
        require(name == self.name, "wrong check operation")
        self.first_run = len(runner.runs)
        self.replaying = False
        if name == "long" and any("long" in run.scenarios for run in runner.base):
            current = runner.fingerprint()
            if moved := check.drift(runner.host, current):
                check.say(f"main's stored runs not used, the host has moved: {'; '.join(moved)}")
                runner.host, runner.base = current, []
        result = work()
        if isinstance(result, check.Step):
            self.row["step"] = asdict(result)
        elif isinstance(result, str):
            self.row["text"] = result
        return result


def run_check(runner: check.Check, passed: tuple[Path, ...], name: str) -> None:
    """Replay verified suite directories in order, then run only name on runner. Save state and propagate failures."""
    pieces = _CheckPieces(runner, passed, name)
    runner.pieces = pieces
    try:
        runner.sequence()
    except _Pending:
        pass
    except (check.Blocked, check.PortBusy) as exc:
        runner.verdict = f"blocked: {exc}"
        raise
    except check.Stop as exc:
        runner.verdict = f"fail: {exc}"
        raise
    finally:
        if not pieces.replaying:
            row = dict(
                pieces.row,
                host=runner.host,
                base=[r.stored() for r in runner.base],
                started=runner.started,
                runs=[dict(r.stored(), failures=r.failures) for r in runner.runs[pieces.first_run :]],
                steps=[asdict(s) for s in runner.steps],
                decisions=[asdict(item) for item in runner.decisions],
                verdict=runner.verdict,
            )
            publish(runner.out / "check.json", encode(row))
    require(not pieces.replaying, "missing check operation")


def check_suites(root: Path, journal: Journal) -> tuple[list[Path], str | None]:
    """Return accounted suites and any last failure, including a pinned failure before interruption."""
    suites = list(journal.passed)
    failure = None
    if journal.count:
        last = root / f"reservation-{journal.count}"
        if (last / "piece.json").exists():
            result = parse(raw(last / "piece.json"))
            if result["status"] == "failed":
                failure = "fail: " + result["reason"]
                suites.append(last / "suite")
    return suites, failure


def report_check(runner: check.Check, journal: Journal) -> None:
    """Rebuild the flat check files outside a reservation, excluding interrupted attempts."""
    suites, failure = check_suites(runner.out, journal)
    if failure:
        runner.verdict = failure
    for name in ("results.jsonl", "events.jsonl"):
        with NamedTemporaryFile(dir=runner.out, delete=False) as combined:
            for suite in suites:
                if (suite / name).exists():
                    combined.write(raw(suite / name))
        Path(combined.name).replace(runner.out / name)
    for suite in suites:
        if (suite / "check.json").exists():
            row = parse(raw(suite / "check.json"))
            for saved in row["runs"]:
                runner.runs.append(check.Run.from_stored(saved))
            runner.started = row["started"]
            runner.steps = [check.Step(**s) for s in row["steps"]]
            if row["verdict"].startswith(("blocked:", "fail:")) or not runner.verdict.startswith("fail:"):
                runner.verdict = row["verdict"]
    runner.summary()

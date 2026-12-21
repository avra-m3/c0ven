"""Write-once evidence for separate verification holds. The caller owns the run directory lock."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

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
            if row["status"] == "passed" and (attempt := _attempt(directory)):
                attempts.add(attempt)
            if row["status"] == "skipped":
                skipped.add(name)
    return Journal(frozenset(done), frozenset(skipped), last, count, unresolved, frozenset(attempts), gpu_result)

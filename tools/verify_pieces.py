"""Write-once evidence for separate verification holds. The caller owns the run directory lock."""

from dataclasses import asdict, dataclass
from pathlib import Path

from tools import check
from tools.verify_files import digest, encode, files, parse, publish, raw, require
from tools.verify_resume import Boundary


@dataclass(frozen=True)
class Journal:
    """Completed and skipped names, last charged boundary and reservation number (zero before the first)."""

    done: frozenset[str]
    skipped: frozenset[str]
    last: Boundary
    count: int


def _evidence(directory: Path) -> check.Rec:
    logs = directory / "suite"
    gpu = directory / "gpu-tests.json"
    return dict(
        suite=files(logs) if logs.exists(follow_symlinks=False) else None,
        gpu=digest(raw(gpu)) if gpu.exists(follow_symlinks=False) else None,
    )


def record(directory: Path, comparison: str, status: str, reason: str = "") -> None:
    """Bind a piece outcome to its start, comparison digest and suite logs. I/O and validation errors propagate."""
    row = dict(
        start=digest(raw(directory / "start.json")),
        comparison=comparison,
        status=status,
        reason=reason,
        evidence=_evidence(directory),
    )
    publish(directory / "piece.json", encode(dict(row, sha256=digest(encode(row)))))


def seal(directory: Path) -> None:
    """Pin a reservation's outcome and final totals together. Missing files raise ValueError."""
    publish(
        directory / "piece.seal",
        encode(dict(result=digest(raw(directory / "piece.json")), end=digest(raw(directory / "end.json")))),
    )


def read(root: Path, preparation: str, *, reconcile: str | None = None) -> Journal:
    """Check the chain and suite evidence for this preparation. Only a confirmed last interruption may lack a seal.
    Failures, missing evidence and drift raise ValueError. I/O errors propagate.
    """
    count = len(list(root.glob("reservation-*")))
    comparison = digest(raw(root / "plan.json")) if (root / "plan.json").exists(follow_symlinks=False) else ""
    done: set[str] = set()
    skipped: set[str] = set()
    last = Boundary(True, 0, 0)
    for index in range(1, count + 1):
        directory = root / f"reservation-{index}"
        require(directory.is_dir() and not directory.is_symlink(), "invalid reservation directory")
        start = raw(directory / "start.json")
        header = parse(start)
        piece: check.Rec = header.get("piece", {})
        require(piece.get("preparation") == preparation, "different preparation or mode")
        require(piece["index"] == index and header["boundary"] == asdict(last), "broken piece accounting")
        name = piece["name"]
        result = directory / "piece.json"
        sealed = directory / "piece.seal"
        if not sealed.exists(follow_symlinks=False):
            require(index == count and bool(reconcile and reconcile.strip()), "unresolved piece; confirm interruption")
        if not result.exists(follow_symlinks=False):
            require(not sealed.exists(follow_symlinks=False), "missing piece result")
            continue
        else:
            row = parse(raw(result))
            require(row.pop("sha256", None) == digest(encode(row)) and row["start"] == digest(start), "changed piece")
            require(row["status"] != "failed", f"failed piece {name}: {row['reason']}")
            require(row["status"] in ("passed", "interrupted", "deferred", "skipped"), "unknown piece outcome")
            if row["status"] in ("passed", "skipped"):
                require(comparison != "" and comparison == row["comparison"], "different piece comparison")
                require(row["evidence"] == _evidence(directory), "changed suite evidence")
                require(name not in done, "repeated piece")
                done.add(name)
                if row["status"] == "skipped":
                    skipped.add(name)
        if sealed.exists(follow_symlinks=False):
            end = raw(directory / "end.json")
            require(raw(sealed) == encode(dict(result=digest(raw(result)), end=digest(end))), "changed piece totals")
            current = Boundary(**parse(end))
            require(current.elapsed >= last.elapsed and current.pages >= last.pages, "piece totals reset")
            if row["status"] != "interrupted":
                require(current.eligible, "ineligible piece end")
            last = current
    return Journal(frozenset(done), frozenset(skipped), last, count)

"""Records of the final tests: required numerical and CTest checks after all served blocks.

Piece workers keep logs in their reservation. A retry never replaces an earlier outcome.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tools.verify_files import create, digest, encode, interrupted_attempts, parse, publish, raw, require

type Status = Literal["passed", "complete", "failed", "stopped", "interrupted"]


@dataclass(frozen=True)
class Attempt:
    """One-based number, outcome, diagnosis and cumulative seconds at the start and, if recorded, the end.

    Complete marks one successful suite with others still due. Passed closes the whole sequence.
    Stopped means the tests passed but the run broke a limit. Interrupted means no outcome was saved.
    """

    number: int
    status: Status
    reason: str
    start_s: float
    end_s: float | None
    suite: str | None
    logs: str

    @property
    def seconds(self) -> float | None:
        """Measured duration, or None without a recorded end."""
        return None if self.end_s is None else self.end_s - self.start_s


def _seal(row: dict[str, Any]) -> bytes:
    return encode(dict(row, sha256=digest(encode(row))))


def _open(path: Path, plan_id: str) -> dict[str, Any]:
    row = parse(raw(path))
    require(row.pop("sha256", None) == digest(encode(row)), f"changed final test record: {path.name}")
    require(row.get("version") == 1 and row.get("plan_id") == plan_id, "final tests belong to another plan")
    return row


def read(root: Path, plan_id: str) -> list[Attempt]:
    """Read every attempt in order for the plan.json digest. Gaps and changed records raise ValueError."""
    attempts: list[Attempt] = []
    interrupted = interrupted_attempts(root)
    for number in range(1, len(list(root.glob("final-*"))) + 1):
        directory = root / f"final-{number}"
        header = _open(directory / "start.json", plan_id)
        start = header["start_s"]
        suite = header.get("suite")
        logs = header.get("logs", directory.name)
        path = directory / "outcome.json"
        if not path.exists(follow_symlinks=False):
            attempts.append(
                Attempt(number, "interrupted", "stopped before saving an outcome", start, None, suite, logs)
            )
            continue
        row = _open(path, plan_id)
        require(row["status"] in ("passed", "complete", "failed", "stopped"), "unknown final test outcome")
        if directory.name in interrupted and row["status"] in ("complete", "passed"):
            row.update(status="interrupted", reason=interrupted[directory.name])
        attempts.append(Attempt(number, row["status"], row["reason"], start, row["end_s"], suite, logs))
    return attempts


def begin(root: Path, plan_id: str, start_s: float, *, suite: str | None = None, logs: Path | None = None) -> Path:
    """Record cumulative seconds under the run lock. For a single suite also name its log directory under root."""
    directory = root / f"final-{len(read(root, plan_id)) + 1}"
    row: dict[str, Any] = dict(version=1, plan_id=plan_id, start_s=start_s)
    if suite is not None:
        if logs is None:
            raise ValueError("missing suite log directory")
        # Check resolves its output directory, but a caller's absolute root may still contain "..".
        row.update(suite=suite, logs=str(logs.resolve().relative_to(root.resolve())))
    create(directory, "start.json", _seal(row))
    return directory


def finish(
    directory: Path,
    plan_id: str,
    status: Literal["passed", "complete", "failed", "stopped"],
    reason: str,
    end_s: float | None,
) -> None:
    """Record the outcome once. Supply cumulative seconds, or None if they are unknown."""
    publish(
        directory / "outcome.json",
        _seal(dict(version=1, plan_id=plan_id, status=status, reason=reason, end_s=end_s)),
    )

"""Read a saved check locally. Paths and raw records can contain private data."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

type Kind = Literal["command", "claim", "request", "warm-up", "aggregate", "end", "note", "unexpected"]
type OutcomeFailure = Literal["failed request", "failed process"]
type EvidenceProblem = Literal[
    "invalid JSON",
    "unexpected shape",
    "conflicting duplicate",
    "repeated row",
    "invalid run",
    "missing failures",
    "missing arm",
    "arm differs from directory",
    "missing end",
    "multiple processes in one leg",
]
type Record = dict[str, Any]


@dataclass(frozen=True)
class Leg:
    """Block path including any prefix, scenario group, one-based position and arm from the directory."""

    block: Path
    group: str
    position: int
    arm: str


def path_leg(relative: Path) -> Leg | None:
    """Match [prefix/]block/group/position-arm under the evidence root, or return None."""
    match = re.fullmatch(r"([1-4])-([AB])", relative.name)
    if not match or len(relative.parts) < 3:
        return None
    return Leg(relative.parent.parent, relative.parent.name, int(match[1]), match[2])


@dataclass(frozen=True)
class Key:
    """Local process and request identity. Missing fields stay unknown, including the arm recorded by the runner."""

    directory: Path
    leg: Leg | None
    run: int | None
    arm: str | None
    config: str | None
    scenario: str | None
    mode: str | None
    request_id: str | None


@dataclass
class Row:
    """One decoded record, with its shape, identity and one-based line in directory/results.jsonl."""

    kind: Kind
    key: Key
    line: int
    data: Record

    @property
    def file(self) -> Path:
        """Original results file."""
        return self.key.directory / "results.jsonl"


@dataclass
class Diagnostic:
    """Problem in a source, with the affected and original line numbers where known."""

    reason: OutcomeFailure | EvidenceProblem
    line: int | None = None
    original: int | None = None

    @property
    def is_outcome(self) -> bool:
        """A recorded failure is evidence, even when it prevents a successful run."""
        return self.reason in ("failed request", "failed process")


@dataclass
class Source:
    """Files, rows in file order (exact keyed repeats appear only in diagnostics), and problems in one directory."""

    directory: Path
    leg: Leg | None
    files: tuple[Path, ...]
    rows: list[Row]
    diagnostics: list[Diagnostic]


@dataclass
class Block:
    """One group within a block path, with structural problems and per-leg diagnostics."""

    path: Path
    group: str
    legs: list[Source]
    problems: list[str]

    @property
    def excluded(self) -> bool:
        """Whether the block is incomplete or has suspect evidence."""
        return bool(self.problems) or any(
            not d.is_outcome and d.reason != "repeated row" for s in self.legs for d in s.diagnostics
        )


@dataclass
class Evidence:
    """Sources in path order (root first). Blocks refer to those same sources."""

    sources: list[Source]
    blocks: list[Block]


def _kind(data: Record) -> Kind:
    if "step" in data and "rc" in data:
        return "command"
    if data.get("step") == "claim" and {"claim", "signs", "runs"} <= data.keys():
        return "claim"
    if "id" in data and "mode" in data:
        return "warm-up" if data.get("scenario") == "warm-up" else "request"
    if "draft_acceptance" in data:
        return "aggregate"
    if data.get("scenario") == "end":
        return "end"
    if "note" in data:
        return "note"
    return "unexpected"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _read_rows(source: Source, path: Path) -> None:
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                value: object = json.loads(raw.decode())
            except ValueError:
                source.diagnostics.append(Diagnostic("invalid JSON", line))
                continue
            data = cast(Record, value) if isinstance(value, dict) else {"value": value}
            run = data.get("run")
            key = Key(
                source.directory,
                source.leg,
                run if type(run) is int else None,
                _text(data.get("arm")),
                _text(data.get("config")),
                _text(data.get("scenario")),
                _text(data.get("mode")),
                _text(data.get("id")),
            )
            source.rows.append(Row(_kind(data), key, line, data))


def _check(source: Source) -> None:
    issues = source.diagnostics
    seen: dict[tuple[Kind, Key, str | None], dict[str, int]] = {}
    runs: dict[tuple[int | None, str | None, str | None], int] = {}
    ends: set[tuple[int | None, str | None, str | None]] = set()
    rows, source.rows = source.rows, []
    for row in rows:
        key, data = row.key, row.data
        # Notes have no reliable duplicate key. Keep distinct conflicting values for inspection.
        if row.kind not in ("note", "unexpected"):
            step = _text(data.get("step")) if row.kind == "command" else None
            variants = seen.setdefault((row.kind, key, step), {})
            value = json.dumps(data, sort_keys=True)
            if value in variants:
                issues.append(Diagnostic("repeated row", row.line, variants[value]))
                continue
            if variants:
                issues.append(Diagnostic("conflicting duplicate", row.line, next(iter(variants.values()))))
            variants[value] = row.line
        source.rows.append(row)
        if "run" in data and key.run is None:
            issues.append(Diagnostic("invalid run", row.line))
        if row.kind == "unexpected":
            issues.append(Diagnostic("unexpected shape", row.line))
        if row.kind in ("note", "unexpected", "command", "claim"):
            continue
        if not key.arm:
            issues.append(Diagnostic("missing arm", row.line))
        elif source.leg and key.arm != source.leg.arm:
            issues.append(Diagnostic("arm differs from directory", row.line))
        process = (key.run, key.arm, key.config)
        runs.setdefault(process, row.line)
        if row.kind == "end":
            ends.add(process)
            if data.get("failures") is None:
                issues.append(Diagnostic("missing failures", row.line))
            elif data["failures"]:
                issues.append(Diagnostic("failed process", row.line))
        if row.kind in ("request", "warm-up") and (
            data.get("bad") or data.get("error") or ("status" in data and data["status"] != 200)
        ):
            issues.append(Diagnostic("failed request", row.line))
    for process, line in runs.items():
        if process not in ends:
            issues.append(Diagnostic("missing end", line))
    if source.leg and not runs:
        issues.append(Diagnostic("missing end"))
    if source.leg and len(runs) > 1:
        issues.append(Diagnostic("multiple processes in one leg"))


def _block(path: Path, group: str, sources: list[Source]) -> Block:
    legs = [s.leg for s in sources if s.leg]
    problems: list[str] = []
    for position, arm in enumerate("ABBA", 1):
        if Leg(path, group, position, arm) not in legs:
            problems.append(f"missing leg {position}-{arm}")
    if len(legs) > 4:
        problems.append("extra legs")
    if len({r.key.config for s in sources for r in s.rows if r.kind == "end"}) > 1:
        problems.append("different configurations")
    return Block(path, group, sources, problems)


def read_evidence(root: Path, map_leg: Callable[[Path], Leg | None] = path_leg) -> Evidence:
    """Inventory files and decode results once. map_leg maps a root-relative directory to a leg or None if unmatched.
    File access errors propagate. Bad lines produce diagnostics and do not hide subsequent records.
    """
    sources: list[Source] = []
    groups: dict[tuple[Path, str], list[Source]] = {}
    patterns = (
        "results.jsonl",
        "summary.md",
        "host.json",
        "host-*.json",
        "metrics-*.json",
        "ctest-*.log",
        "ctest-*.xml",
        "server-*.log",
    )
    for directory, children, names in root.walk(on_error=_raise):
        children.sort()
        files = tuple(directory / n for n in sorted(names) if any(Path(n).match(p) for p in patterns))
        leg = map_leg(directory.relative_to(root)) if directory != root else None
        if directory != root and not files and not leg:
            continue
        source = Source(directory, leg, files, [], [])
        if "results.jsonl" in names:
            _read_rows(source, directory / "results.jsonl")
        _check(source)
        sources.append(source)
        if leg:
            groups.setdefault((leg.block, leg.group), []).append(source)
    return Evidence(sources, [_block(path, group, members) for (path, group), members in groups.items()])


def _raise(error: OSError) -> None:
    raise error

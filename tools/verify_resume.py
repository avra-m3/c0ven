"""Private receipts for complete served comparisons. Each attempt keeps its own block directory."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from tools import check
from tools.verify_budget import Case, Profile, groups


def _encode(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: object) -> bool:
    return (type(value) is float or type(value) is int) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Stream:
    """Expected request label, scheduling mode and SHA-256 of the exact request body."""

    name: str
    mode: str
    input_sha256: str


@dataclass(frozen=True)
class Served:
    """One budget group in order: exact A and B commands, warm-up and request inventory per workload.

    Concurrent requests can finish in any order. Only ABBA groups have served receipts.
    """

    command_a: tuple[str, ...]
    command_b: tuple[str, ...]
    warmup: Stream
    requests: tuple[tuple[Stream, ...], ...]


@dataclass(frozen=True, kw_only=True)
class Comparison:
    """Reconstruct from verified inputs on each admission. Use a unique run ID, clean commit IDs,
    verified build tree hashes and hashes of the toolchain, dependencies, image and fixture manifest.
    Cases include the initial seed and warm-up policy. Supply one served contract per budget group
    (None for non-ABBA), the runner arguments, objective, limit policy and budgets in seconds.
    Memory floor is in GiB; swap limit counts pages across all attempts. Invalid inputs raise ValueError.
    """

    run_id: str
    base: str
    head: str
    runner: str
    build_a: str
    build_b: str
    toolchain: str
    dependencies: str
    image: str
    fixtures: str
    profile: Profile
    cases: tuple[Case, ...]
    served: tuple[Served | None, ...]
    argv: tuple[str, ...]
    objective: str
    limits: str
    target: float
    cap: float | None
    floor_gib: float
    swap_limit: int

    def __post_init__(self) -> None:
        for sha in (self.base, self.head, self.runner):
            _require(bool(re.fullmatch("[0-9a-f]{40}", sha)), "expected full commit ID")
        for digest in (self.build_a, self.build_b, self.toolchain, self.dependencies, self.image, self.fixtures):
            _require(bool(re.fullmatch("[0-9a-f]{64}", digest)), "expected SHA-256")
        _require(bool(self.run_id.strip() and self.objective.strip() and self.limits.strip()), "missing run identity")
        _require(bool(self.cases and self.argv and self.profile), "missing cases, arguments or profile")
        _require(_number(self.target) and (self.cap is None or _number(self.cap)), "invalid budget")
        _require(_number(self.floor_gib) and self.floor_gib > 0, "invalid memory floor")
        _require(type(self.swap_limit) is int and self.swap_limit >= 0, "invalid swap limit")
        for cases, contract in zip(groups(self.cases), self.served, strict=True):
            _require((contract is not None) == (cases[0].setup.arms == "ABBA"), "wrong served contract")
            if contract is None:
                continue
            _require(bool(contract.command_a and contract.command_b), "missing arm command")
            _require(len(contract.requests) == len(cases) and all(contract.requests), "missing scenario requests")
            for streams in ((contract.warmup,), *contract.requests):
                for stream in streams:
                    _require(bool(stream.name.strip() and stream.mode.strip()), "missing request identity")
                    _require(bool(re.fullmatch("[0-9a-f]{64}", stream.input_sha256)), "invalid input hash")

    @property
    def plan_id(self) -> str:
        """SHA-256 of the exact private plan.json bytes, including the final newline."""
        return _digest(_plan(self))


def _plan(plan: Comparison) -> bytes:
    return _encode({"version": 1, **asdict(plan)})


def _publish(path: Path, data: bytes) -> None:
    # A crash can leave a temporary file. Only the final name counts, and never replaces an earlier receipt.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    _sync_directory(path.parent)


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def freeze(root: Path, plan: Comparison) -> None:
    """Publish plan.json once in an existing private run directory. I/O errors propagate."""
    _publish(root / "plan.json", _plan(plan))


@dataclass(frozen=True)
class Boundary:
    """Trusted guard result for this plan. Eligible requires all host and prior end checks to pass.

    Supply elapsed reservation seconds and swapped-out pages since the run began, including failed
    attempts. Unknown or reset accounting must block admission.
    """

    eligible: bool
    elapsed: float
    pages: int

    def check(self, plan: Comparison) -> None:
        """Raise ValueError for ineligible state, invalid totals or a breached run limit."""
        _require(self.eligible is True, "ineligible host boundary")
        _require(_number(self.elapsed) and (plan.cap is None or self.elapsed <= plan.cap), "invalid elapsed time")
        _require(type(self.pages) is int and 0 <= self.pages <= plan.swap_limit, "invalid cumulative swap")


def _unique(items: list[tuple[str, Any]]) -> check.Rec:
    result = dict(items)
    _require(len(result) == len(items), "duplicate JSON key")
    return result


def _object(data: bytes) -> check.Rec:
    row: check.Rec = json.loads(data.decode(), object_pairs_hook=_unique)
    _require(type(row) is dict, "expected JSON object")
    _encode(row)  # Reject nonfinite numbers even in nested payloads.
    return row


def _raw(path: Path, *, sync: bool = False) -> bytes:
    _require(path.is_file() and not path.is_symlink(), f"missing regular file: {path.name}")
    with path.open("rb") as file:
        data = file.read()
        if sync:
            os.fsync(file.fileno())
    _require(bool(data.strip()), f"empty file: {path.name}")
    return data


def _stream(row: check.Rec, payload: check.Rec) -> Stream:
    _require(payload["bad"] == [] and payload["error"] is None, "failed request")
    _require(type(payload["status"]) is int and payload["status"] == 200, "bad HTTP status")
    _require(payload["finish"] in check.FINISHES, "bad finish")
    _require(_number(payload["seconds"]) and payload["seconds"] > 0, "invalid duration")
    _require(type(payload["tokens"]) is int and payload["tokens"] > 0, "missing output")
    _require(_number(payload["ttft"]) and payload["ttft"] <= payload["seconds"], "invalid first token time")
    _require(all(row[k] == payload[k] for k in ("arm", "config", "scenario", "mode")), "foreign request")
    _require(type(payload["deltas"]) is list and bool(payload["deltas"]), "missing response")
    _require(_digest(_encode(payload["deltas"])[:-1]) == payload["response_sha256"], "invalid response hash")
    arrivals: list[int] = payload["arrivals_ns"]
    sent, finished = payload["send_ns"], payload["finish_ns"]
    _require(type(arrivals) is list and len(arrivals) == len(payload["deltas"]), "missing output timestamps")
    times: list[int] = [sent, *arrivals, finished, row["monotonic_ns"]]
    _require(all(type(t) is int and t >= 0 for t in times) and times == sorted(times), "invalid stream clock")
    _require(all(b - a <= check.GAP_S * 1e9 for a, b in pairwise(arrivals)), "output gap")
    _require(
        payload["seconds"] == (finished - sent) / 1e9 and payload["ttft"] == (arrivals[0] - sent) / 1e9,
        "inconsistent timing",
    )
    _require(
        all(
            type(n) is int and n == payload["tokens"]
            for n in (payload["completion_tokens"], payload["usage"]["completion_tokens"])
        ),
        "inconsistent usage",
    )
    return Stream(payload["id"], row["mode"], payload["input_sha256"])


def _topology(cards: object, profile: Profile) -> None:
    # The engine publishes decimal strings. Do not coerce boolean, padded or fractional counts.
    expected = len(profile.devices)
    _require((type(cards) is int and cards == expected) or cards == str(expected), "unexpected card count")


class CandidateFailure(RuntimeError):
    """A complete comparison hit a hard A/B stop. Report the saved failure; do not retry it."""


def _evidence(
    directory: Path, plan: Comparison, block: int, attempt: int, end: Boundary, *, sync: bool
) -> tuple[dict[str, str], list[check.Run]]:
    cases = groups(plan.cases)[block - 1]
    contract = plan.served[block - 1]
    if contract is None:
        raise ValueError("only a complete ABBA block can be reused")
    names = tuple(c.workload for c in cases)
    config = cases[0].setup.config
    data = _raw(directory / "events.jsonl", sync=sync)
    _require(data.endswith(b"\n"), "partial event line")
    artifacts = {"events.jsonl": _digest(data)}
    rows = iter(data[:-1].split(b"\n"))
    sequence = clock = first = -1
    processes: set[str] = set()
    runs: list[check.Run] = []
    identity = (1, plan.plan_id, attempt, block, config)

    def take(kind: str, scenario: str) -> check.Rec:
        nonlocal sequence, clock, first
        line = next(rows, None)
        if line is None:
            raise ValueError("incomplete block")
        row = _object(line)
        for key in ("version", "attempt", "block", "leg", "sequence", "monotonic_ns"):
            _require(type(row[key]) is int and row[key] >= 0, "invalid event index")
        _require(
            (row["version"], row["plan_id"], row["attempt"], row["block"], row["config"]) == identity, "foreign event"
        )
        _require(
            (row["leg"], row["arm"], row["kind"], row["scenario"]) == (leg, arm, kind, scenario), "unexpected event"
        )
        _require(datetime.fromisoformat(row["utc"]).utcoffset() == timedelta(0), "expected UTC")
        _require(sequence < 0 or row["sequence"] == sequence + 1, "event sequence gap")
        _require(row["monotonic_ns"] >= clock, "clock reset")
        sequence, clock = row["sequence"], row["monotonic_ns"]
        if first < 0:
            first = clock
        payload = row["payload"]
        number = payload["run"]
        _require(type(number) is int and number > 0, "invalid run")
        if kind == "start":
            _require(not runs or number == runs[-1].n + 1, "unexpected run")
            runs.append(check.Run(number, arm, config, names))
        _require(number == runs[-1].n, "mixed runs")
        if kind in ("warm-up", "request"):
            _require(row["request_instance"] == f"{number}:{sequence}", "invalid request instance")
            payload = dict(payload, stream=_stream(row, payload))
        else:
            _require(row.get("request_instance") is None and row.get("mode") is None, "unexpected stream")
        return payload

    for arm in "ABBA":
        leg = len(runs) + 1
        start = take("start", "server")
        run = runs[-1]
        command = contract.command_a if arm == "A" else contract.command_b
        _require(start["command"] == list(command) and start["scenarios"] == list(names), "different workload")
        log = f"server-{attempt}-{run.n:02d}-{arm}-{config}.log"
        _require(Path(log).name == log and start["log"] == log, "unexpected server log")
        raw = _raw(directory / log, sync=sync)
        _require(not check.ERROR.search(raw.decode(errors="replace")), "server log error")
        artifacts[log] = _digest(raw)
        _require(take("warm-up", "warm-up")["stream"] == contract.warmup, "wrong warm-up")
        process = None
        for name, expected in zip(names, contract.requests, strict=True):
            requests = [take("request", name) for _ in expected]
            _require(Counter(r["stream"] for r in requests) == Counter(expected), "different requests")
            run.requests.extend(requests)
            counters = take("scenario_counters", name)
            pid = counters["process_before"]
            _require(
                type(pid) is str and bool(re.fullmatch("[0-9]+:[0-9]+", pid)) and pid == counters["process_after"],
                "process changed",
            )
            _require(pid not in processes and process in (None, pid), "server not fresh or restarted")
            process = pid
            for key in ("before", "after"):
                snapshot = counters[key]
                _require(type(snapshot["core"]) is dict and bool(snapshot["core"]), "missing raw counters")
                _require(str(snapshot["engine"]["pid"]) == pid.split(":")[0], "foreign snapshot")
                _topology(snapshot["engine"]["cards"], plan.profile)
            before, after = counters["before"]["core"], counters["after"]["core"]
            _require("steps" in before or "rounds" in before, "missing engine counters")
            for key in ("rounds", "steps", "layer_drafts", "layer_accepted", "lookup_drafts", "lookup_accepted"):
                if key in before or key in after:
                    _require(
                        type(before[key]) is int and type(after[key]) is int and 0 <= before[key] <= after[key],
                        "invalid counter",
                    )
        assert process is not None
        processes.add(process)
        outcome = take("end", "server")
        _require(str(outcome["engine"]["pid"]) == process.split(":")[0], "different loaded engine")
        _topology(outcome["engine"]["cards"], plan.profile)
        low = outcome["mem_low_gib"]
        _require(_number(low) and low >= plan.floor_gib and outcome["failures"] == [], "invalid leg boundary")
        run.swapped_pages = outcome["swapped_pages"]
        _require(type(run.swapped_pages) is int and run.swapped_pages >= 0, "invalid leg swap")
    _require(next(rows, None) is None, "unexpected trailing events")
    _require((clock - first) / 1e9 <= end.elapsed, "inconsistent elapsed time")
    _require(sum(r.swapped_pages for r in runs) <= end.pages, "inconsistent swap total")
    return artifacts, runs


def _directory(root: Path, plan: Comparison, block: int, attempt: int) -> Path:
    _require(_raw(root / "plan.json") == _plan(plan), "comparison changed")
    _require(type(block) is int and 1 <= block <= len(plan.served), "unknown block")
    _require(type(attempt) is int and attempt >= 0, "invalid attempt")
    directory = root / f"block-{block}-attempt-{attempt}"
    _require(not directory.is_symlink(), "unexpected block symlink")
    return directory


def _receipt(
    directory: Path, plan: Comparison, block: int, attempt: int, end: Boundary, *, sync: bool = False
) -> tuple[bytes, list[str]]:
    end.check(plan)
    try:
        artifacts, runs = _evidence(directory, plan, block, attempt, end, sync=sync)
    except (KeyError, TypeError, OverflowError, RecursionError, ValueError) as exc:
        raise ValueError(f"invalid block evidence: {exc}") from exc
    a, b = (runs[0], runs[3]), runs[1:3]
    failures = [f"run {run.n}: {reason}" for run in b for reason in check.against_a(a[0], run)]
    fields = dict(
        version=1,
        plan_id=plan.plan_id,
        block=block,
        attempt=attempt,
        end=asdict(end),
        artifacts=artifacts,
        slower=check.slower(a, b, a[0].scenarios),
        candidate_failures=failures,
    )
    return _encode(dict(fields, sha256=_digest(_encode(fields)))), failures


def complete(root: Path, plan: Comparison, block: int, attempt: int, end: Boundary) -> None:
    """Seal closed events.jsonl and logs in block-{block}-attempt-{attempt} after successful guard checks.

    Block is one-based; the attempt is the event attempt ID. The caller holds exclusive access and
    supplies the verified plan and cumulative end boundary. Slower scenarios stay in the receipt.
    Hard A/B stops raise CandidateFailure after publication. Invalid evidence raises ValueError;
    I/O errors propagate, including FileExistsError on a second publication.
    """
    directory = _directory(root, plan, block, attempt)
    data, failures = _receipt(directory, plan, block, attempt, end, sync=True)
    _sync_directory(root)
    _publish(directory / "receipt.json", data)
    if failures:
        raise CandidateFailure("; ".join(failures))


def recover(root: Path, plan: Comparison, block: int, attempt: int, current: Boundary) -> tuple[Case, ...]:
    """Return the whole verified group for budget.plan's completed set, or () without a receipt.

    Supply the reverified plan and current cumulative guard state under a new reservation. As in
    complete, use one-based blocks. A saved hard stop raises CandidateFailure again. Invalid receipts
    or drift raise ValueError; I/O errors propagate.
    """
    current.check(plan)
    directory = _directory(root, plan, block, attempt)
    path = directory / "receipt.json"
    if not path.exists(follow_symlinks=False):
        return ()
    data = _raw(path)
    try:
        end = Boundary(**_object(data)["end"])
    except (KeyError, TypeError, OverflowError, RecursionError, ValueError) as exc:
        raise ValueError("invalid receipt") from exc
    expected, failures = _receipt(directory, plan, block, attempt, end)
    _require(data == expected, "receipt mismatch")
    _require(current.elapsed >= end.elapsed and current.pages >= end.pages, "guard totals reset")
    if failures:
        raise CandidateFailure("; ".join(failures))
    return groups(plan.cases)[block - 1]

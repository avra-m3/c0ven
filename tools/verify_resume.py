"""Private receipts for complete served comparisons. Each attempt keeps its own block directory."""

import math
import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

from tools import check, verify_budget, verify_metrics
from tools.verify_budget import Case, Profile, groups
from tools.verify_files import create as _create
from tools.verify_files import digest as _digest
from tools.verify_files import encode as _encode
from tools.verify_files import files as _files
from tools.verify_files import files_digest as _files_digest
from tools.verify_files import interrupted_attempts
from tools.verify_files import parse as _object
from tools.verify_files import publish as _publish
from tools.verify_files import raw as _raw
from tools.verify_files import require as _require
from tools.verify_files import sync_directory as _sync_directory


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
    Memory floor is in GiB; swap limit counts pages across all attempts. Final names the tests required
    after the blocks, in order. Invalid inputs raise ValueError.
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
    profiles: tuple[Profile, ...] = ()
    seed: str | None = None
    seed_files: tuple[tuple[str, str], ...] = ()
    final: tuple[str, ...] = ()
    extended_cap: float | None = None

    @property
    def time_limit(self) -> float | None:
        """Cumulative seconds permitted by the original plan and any recorded increase."""
        return self.cap if self.extended_cap is None else self.extended_cap

    def with_budget(self, root: Path) -> Comparison:
        """Apply the latest recorded time limit without changing the identity of already sealed evidence."""
        rows = verify_budget.decisions(root)
        if not rows or rows[-1].cap == self.cap:
            return self
        cap = rows[-1].cap
        _require(self.cap is not None and cap is not None and _number(cap) and cap > self.cap, "invalid cap increase")
        return replace(self, extended_cap=cap)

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
        _require(not self.profiles or len(self.profiles) == len(groups(self.cases)), "missing block profile")
        if self.seed is None:
            _require(not self.seed_files, "unexpected seed files")
        else:
            _require(bool(self.seed) and Path(self.seed).is_absolute(), "invalid seed path")
            _require(
                all(
                    type(name) is str
                    and bool(name)
                    and not name.startswith("/")
                    and ".." not in Path(name).parts
                    and type(sha) is str
                    and bool(re.fullmatch("[0-9a-f]{64}", sha))
                    for name, sha in self.seed_files
                )
                and len({name for name, _ in self.seed_files}) == len(self.seed_files),
                "invalid seed manifest",
            )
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

    def block_profile(self, block: int) -> Profile:
        """Timing identity and device count for one one-based block."""
        return self.profiles[block - 1] if self.profiles else self.profile

    @property
    def plan_id(self) -> str:
        """SHA-256 of the exact private plan.json bytes, including the final newline."""
        return _digest(_plan(self))


def _plan(plan: Comparison) -> bytes:
    fields = asdict(plan)
    # The original cap remains in the plan. Later grants have their own record chained to its digest.
    del fields["extended_cap"]
    return _encode({"version": 1, **fields})


def _check_admission(root: Path, plan: Comparison, manifest: bytes | None = None) -> None:
    offline = root / "offline.json"
    admission = root / "admission.json"
    if plan.argv[0] != "plan":
        _require(manifest is None, "unexpected admission manifest")
        _require(not any(p.exists(follow_symlinks=False) for p in (offline, admission)), "unbound offline plan")
        return
    # Only the inner manifest contributes to fixtures. The envelope pins the complete comparison,
    # including its run ID, before plan.json becomes visible.
    if manifest is None:
        saved = _raw(admission)
        fields: check.Rec = _object(saved).get("manifest", {})
    else:
        saved = _raw(admission) if admission.exists(follow_symlinks=False) else None
        fields = _object(manifest)
        _require(_encode(fields) == manifest, "noncanonical admission manifest")
    _require(type(fields) is dict and _digest(_encode(fields)) == plan.fixtures, "admission changed")
    _require(_digest(_raw(offline)) == fields.get("offline_sha256"), "offline plan changed")
    expected = _encode(dict(comparison_sha256=plan.plan_id, manifest=fields))
    if saved is None:
        _require(not (root / "plan.json").exists(follow_symlinks=False), "missing admission")
        _publish(admission, expected)
    else:
        _require(saved == expected, "comparison changed")


def _check_plan(root: Path, plan: Comparison) -> None:
    _require(_raw(root / "plan.json") == _plan(plan), "comparison changed")
    if plan.extended_cap is not None:
        _require(replace(plan, extended_cap=None).with_budget(root) == plan, "unrecorded cap increase")
    _check_admission(root, plan)


def check_replay(root: Path, plan: Comparison) -> None:
    """Check the plan and admission before reading sealed pieces without advancing their journal."""
    _check_plan(root, plan)


def freeze(root: Path, plan: Comparison, manifest: bytes | None = None, *, policy: bytes | None = None) -> None:
    """Publish plan.json once in an existing private run directory under exclusive access.
    For an offline plan supply the manifest from Plan.comparison. Supply canonical policy bytes to
    publish them before the plan. Retry an interrupted freeze with identical inputs. Drift raises
    ValueError. I/O errors including an existing plan propagate.
    """
    if policy is not None:
        _require(_digest(policy) == plan.limits, "wrong policy digest")
    _check_admission(root, plan, manifest)
    if policy is not None:
        path = root / "policy.json"
        if path.exists(follow_symlinks=False):
            _require(_raw(path) == policy, "policy changed")
        else:
            _publish(path, policy)
    _publish(root / "plan.json", _plan(plan))


class GuardStop(ValueError):
    """Stop this reservation. A fresh reservation must recheck eligibility and all cumulative limits."""


class CapReached(GuardStop):
    """The run used more than its time cap. A larger explicit cap can continue it from fresh blocks."""


@dataclass(frozen=True)
class Boundary:
    """Trusted guard result for this plan. Eligible requires all host and prior end checks to pass.

    Supply elapsed reservation seconds and swapped-out pages since the run began, including failed
    attempts. Unknown or reset accounting must block admission.
    """

    eligible: bool
    elapsed: float
    pages: int

    def check_totals(self, swap_limit: int | None, cap: float | None) -> None:
        """Validate recorded seconds and swap pages. None omits that limit. Raise ValueError on breach."""
        _require(type(self.eligible) is bool, "invalid eligibility")
        _require(_number(self.elapsed), "invalid elapsed time")
        _require(type(self.pages) is int and self.pages >= 0, "invalid cumulative swap")
        if swap_limit is not None and self.pages > swap_limit:
            raise GuardStop(f"cumulative swap limit exceeded: {self.pages} > {swap_limit} pages")
        if cap is not None and self.elapsed > cap:
            raise CapReached(f"time cap exceeded: {self.elapsed:g} > {cap:g} seconds")

    def check(self, plan: Comparison) -> None:
        """Raise ValueError for ineligible state, invalid totals or a breached run limit.
        CapReached means that time is the only breach.
        """
        self.check_host(plan)
        self.check_totals(plan.swap_limit, plan.time_limit)

    def check_host(self, plan: Comparison) -> None:
        """As check, without the time cap."""
        self.check_totals(plan.swap_limit, None)
        if not self.eligible:
            raise GuardStop("ineligible host boundary")


def read_standalone_end(path: Path) -> tuple[Boundary, bool]:
    """Read a standalone end.json. Return its boundary and whether it was reconstructed.

    Invalid records raise ValueError; I/O errors propagate. Callers enforce the run's limits.
    """
    row = _object(_raw(path))
    recovered = row.pop("recovered", False)
    try:
        boundary = Boundary(**row)
    except TypeError as exc:
        raise ValueError("invalid standalone reservation end") from exc
    boundary.check_totals(None, None)
    _require(type(recovered) is bool and not (recovered and boundary.eligible), "invalid reservation recovery")
    return boundary, recovered


_ORIGIN = Boundary(True, 0, 0)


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
    expected = 0 if profile.build == "mock" else len(profile.devices)
    _require((type(cards) is int and cards == expected) or cards == str(expected), "unexpected card count")


class BaselineFailure(RuntimeError):
    """The baseline failed. No comparison can be made against it."""


class CandidateFailure(RuntimeError):
    """A comparison hit a hard stop. Report the saved failure; do not retry it."""


class Deferred(ValueError):
    """A block cannot start within the remaining budget; report it as uncovered work."""

    def __init__(self, budget: verify_budget.Budget, current: Boundary) -> None:
        super().__init__("deferred block")
        self.budget = budget
        self.current = current


def _evidence(
    directory: Path, plan: Comparison, block: int, attempt: int, end: Boundary, *, sync: bool
) -> tuple[dict[str, str], list[check.Run]]:
    cases = groups(plan.cases)[block - 1]
    contract = plan.served[block - 1]
    if contract is None:
        raise ValueError("only a complete ABBA block can be reused")
    names = tuple(c.scenario for c in cases)
    config = cases[0].setup.config
    profile = plan.block_profile(block)
    expected_seed = _digest(_encode(dict(plan.seed_files)))
    data = _raw(directory / "events.jsonl", sync=sync)
    _require(data.endswith(b"\n"), "partial event line")
    artifacts = {"events.jsonl": _digest(data)}
    rows = iter(data[:-1].split(b"\n"))
    sequence = clock = first = -1
    processes: set[str] = set()
    runs: list[check.Run] = []
    discarded: list[check.Run] = []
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
            _require(not last or number == last + 1, "unexpected run")
            runs.append(check.Run(number, arm, config, names))
        _require(number == runs[-1].n, "mixed runs")
        if kind in ("warm-up", "request"):
            _require(row["request_instance"] == f"{number}:{sequence}", "invalid request instance")
            payload = dict(payload, stream=_stream(row, payload))
        else:
            _require(row.get("request_instance") is None and row.get("mode") is None, "unexpected stream")
        return payload

    last = 0
    retry = False
    while len(runs) < 4:
        arm = "ABBA"[len(runs)]
        leg = len(runs) + 1
        start = take("start", "server")
        run = runs[-1]
        last = run.n
        command = contract.command_a if arm == "A" else contract.command_b
        _require(start["command"] == list(command) and start["scenarios"] == list(names), "different workload")
        if config == "one-card":
            _require(start.get("affinity_mask") == profile.affinity, "different one-card affinity")
        _require(start.get("seed_before") == expected_seed, "different starting seed")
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
            run.work[name] = counters.get("work", {})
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
                _topology(snapshot["engine"]["cards"], profile)
            before, after = counters["before"]["core"], counters["after"]["core"]
            if name == "fixed":
                work = verify_metrics.scenario_work(
                    verify_metrics.Snapshot(pid, before), verify_metrics.Snapshot(pid, after), fixed=True
                )
                expected_work = dict(
                    asdict(work), plan_hash=after.get("plan_hash"), experts_cached=after.get("experts_cached")
                )
                _require(run.work[name] == expected_work, "fixed work does not match raw counters")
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
        _topology(outcome["engine"]["cards"], profile)
        low = outcome["mem_low_gib"]
        _require(_number(low) and low >= plan.floor_gib and outcome["failures"] == [], "invalid leg boundary")
        run.swapped_pages = outcome["swapped_pages"]
        _require(type(run.swapped_pages) is int and run.swapped_pages >= 0, "invalid leg swap")
        after = outcome.get("seed_after")
        _require(type(after) is str and bool(re.fullmatch("[0-9a-f]{64}", after)), "missing seed digest")
        cache = directory / f"cache-{attempt}-{run.n:02d}-{arm}-{config}"
        if plan.seed is None:
            _require(not cache.exists(follow_symlinks=False) and after == expected_seed, "unexpected leg cache")
        else:
            _require(cache.is_dir() and not cache.is_symlink(), "missing leg cache")
            _require(_files_digest(_files(cache, experts_from=Path(plan.seed))) == after, "seed changed")
        retry = check.retry_fixed(run, runs[0] if arm == "B" else None, retry=retry)
        _require(outcome.get("discarded", False) is retry, "invalid swap retry")
        if retry:
            discarded.append(runs.pop())
    _require(next(rows, None) is None, "unexpected trailing events")
    _require((clock - first) / 1e9 <= end.elapsed, "inconsistent elapsed time")
    _require(sum(r.swapped_pages for r in runs + discarded) <= end.pages, "inconsistent swap total")
    return artifacts, runs


def _directory(root: Path, plan: Comparison, block: int, attempt: int) -> Path:
    _check_plan(root, plan)
    _require(type(block) is int and 1 <= block <= len(plan.served), "unknown block")
    _require(type(attempt) is int and attempt >= 0, "invalid attempt")
    directory = root / f"block-{block}-attempt-{attempt}"
    _require(not directory.is_symlink(), "unexpected block symlink")
    return directory


def _receipt(
    directory: Path,
    plan: Comparison,
    block: int,
    attempt: int,
    end: Boundary,
    *,
    sync: bool = False,
    start: Boundary,
) -> tuple[bytes, list[str]]:
    end.check(plan)
    spent = Boundary(True, end.elapsed - start.elapsed, end.pages - start.pages)
    try:
        artifacts, runs = _evidence(directory, plan, block, attempt, spent, sync=sync)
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


def complete(
    root: Path, plan: Comparison, block: int, attempt: int, end: Boundary, *, start: Boundary = _ORIGIN
) -> None:
    """Seal closed events.jsonl and logs in block-{block}-attempt-{attempt} after successful guard checks.

    Block is one-based; the attempt is the event attempt ID. The caller holds exclusive access and
    supplies the verified plan and cumulative boundaries (start defaults to run origin).
    Hard A/B stops raise CandidateFailure after publication. Invalid evidence raises ValueError;
    I/O errors propagate, including FileExistsError on a second publication.
    """
    directory = _directory(root, plan, block, attempt)
    start.check(plan)
    data, failures = _receipt(directory, plan, block, attempt, end, sync=True, start=start)
    _sync_directory(root)
    _publish(directory / "receipt.json", data)
    if failures:
        raise CandidateFailure("; ".join(failures))


def recover(
    root: Path,
    plan: Comparison,
    block: int,
    attempt: int,
    current: Boundary,
    *,
    start: Boundary = _ORIGIN,
    exact: bool = False,
) -> tuple[Case, ...]:
    """Return the whole verified group for budget.plan's completed set, or () without a receipt.

    Supply the reverified plan and current cumulative guard state under a new reservation. As in
    complete, use one-based blocks. A saved hard stop raises CandidateFailure again. Invalid receipts
    or drift raise ValueError; I/O errors propagate. Supply cumulative start to bound this attempt's
    costs (default run origin). Set exact when current is the recorded end of this attempt.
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
    start.check(plan)
    _require(not exact or current == end, "different attempt end")
    expected, failures = _receipt(directory, plan, block, attempt, end, start=start)
    _require(data == expected, "receipt mismatch")
    _advance(end, current, plan)
    if failures:
        raise CandidateFailure("; ".join(failures))
    return groups(plan.cases)[block - 1]


@dataclass(frozen=True)
class Attempt:
    """One-based block and run-wide attempt number, private output directory and cumulative start."""

    block: int
    number: int
    directory: Path
    start: Boundary


@dataclass(frozen=True)
class Progress:
    """Verified groups, attempt count, last cumulative boundary, pending attempt, deferred work and final tests."""

    completed: frozenset[tuple[Case, ...]]
    count: int
    last: Boundary
    pending: Attempt | None
    deferred: tuple[Case, ...] = ()
    final: Literal["passed", "deferred", "not run"] = "not run"


def _advance(previous: Boundary, current: Boundary, plan: Comparison, *, diagnostic: bool = False) -> None:
    if diagnostic:
        # A stopped attempt may end past the cap. Every new start is still checked against it.
        current.check_totals(plan.swap_limit, None)
    else:
        current.check(plan)
    _require(current.elapsed >= previous.elapsed and current.pages >= previous.pages, "guard totals reset")


def _record(attempt: Attempt, plan: Comparison, **fields: object) -> bytes:
    data = dict(
        version=1,
        plan_id=plan.plan_id,
        block=attempt.block,
        attempt=attempt.number,
        start=asdict(attempt.start),
        **fields,
    )
    return _encode(dict(data, sha256=_digest(_encode(data))))


def _outcome(kind: str, reason: str, end: Boundary, attempt: Attempt, plan: Comparison) -> None:
    if kind == "baseline":
        raise BaselineFailure(reason)
    if kind == "candidate":
        raise CandidateFailure(reason)
    if kind == "invalid":
        raise ValueError(f"invalid completion: {reason}")
    _require(kind in ("guard", "interrupted", "complete"), "unknown attempt outcome")
    _advance(attempt.start, end, plan, diagnostic=kind != "complete")


def _seal(path: Path, data: bytes, failures: list[str]) -> None:
    # Once sealed, loss of the receipt is damage, not an interrupted publication.
    receipt = path / "receipt.json"
    if receipt.exists(follow_symlinks=False):
        _require(_raw(receipt) == data, "receipt mismatch")
        _sync_directory(path)
    else:
        _publish(receipt, data)
    os.link(path / "outcome.json", path / "sealed")
    _sync_directory(path)
    if failures:
        raise CandidateFailure("; ".join(failures))


def progress(root: Path, plan: Comparison, *, publish: bool = True) -> Progress:
    """Replay a frozen run under exclusive access. Recheck the live host before using recovered work.

    Finish interrupted receipt publication only for the exact validated evidence pinned by the outcome.
    With `publish=False` read history without changing it; reject unfinished publication.
    A pending attempt needs trusted final accounting and an explicit outcome, even after a crash.
    BaselineFailure, CandidateFailure or ValueError stops the run on hard failure, drift or invalid state.
    I/O errors propagate.
    """
    _check_plan(root, plan)
    directories: list[tuple[int, int, Path]] = []
    for path in root.iterdir():
        if path.name.startswith("block-"):
            match = re.fullmatch(r"block-([1-9]\d*)-attempt-([1-9]\d*)", path.name)
            if not match:
                raise ValueError("unexpected attempt directory")
            directories.append((int(match[2]), int(match[1]), path))
    completed: set[tuple[Case, ...]] = set()
    interrupted = interrupted_attempts(root)
    ordered = groups(plan.cases)
    last = _ORIGIN
    for index, (number, block, path) in enumerate(sorted(directories), 1):
        _require(index == number and path == _directory(root, plan, block, number), "invalid attempt sequence")
        _require(plan.served[block - 1] is not None and ordered[block - 1] not in completed, "unexpected block")
        raw = _raw(path / "start.json")
        try:
            start = Boundary(**_object(raw)["start"])
            attempt = Attempt(block, number, path, start)
            _require(raw == _record(attempt, plan), "invalid attempt start")
            _advance(last, start, plan)
            outcome = path / "outcome.json"
            sealed = path / "sealed"
            published = sealed.exists(follow_symlinks=False)
            if published:
                _require(_raw(sealed) == _raw(outcome), "invalid completion seal")
            if not outcome.exists(follow_symlinks=False):
                _require(
                    index == len(directories) and not (path / "receipt.json").exists(follow_symlinks=False),
                    "missing attempt outcome",
                )
                return Progress(frozenset(completed), index, start, attempt)
            raw = _raw(outcome)
            row = _object(raw)
            last = Boundary(**row["end"])
            kind, reason = row["kind"], row["reason"]
            pin = {"receipt_sha256": row["receipt_sha256"]} if "receipt_sha256" in row else {}
            expected = _record(attempt, plan, kind=kind, reason=reason, end=asdict(last), **pin)
            _require(raw == expected, "invalid outcome")
        except (KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("invalid attempt state") from exc
        _outcome(kind, reason, last, attempt, plan)
        if kind == "complete":
            _require(publish or published, "unsealed historical receipt")
            if pin and not published:
                _require(index == len(directories), "unfinished earlier publication")
                data, failures = _receipt(path, plan, block, number, last, start=start, sync=True)
                _require(_digest(data) == pin["receipt_sha256"], "changed completion evidence")
                _seal(path, data, failures)
                if path.name not in interrupted:
                    completed.add(ordered[block - 1])
                continue
            if pin:
                _require(_digest(_raw(path / "receipt.json")) == pin["receipt_sha256"], "changed receipt")
            cases = recover(root, plan, block, number, last, start=start, exact=True)
            _require(bool(cases), "missing completion receipt")
            if path.name not in interrupted:
                completed.add(cases)
        else:
            _require(not published and not (path / "receipt.json").exists(follow_symlinks=False), "unexpected receipt")
    return Progress(frozenset(completed), len(directories), last, None)


def begin(
    root: Path,
    plan: Comparison,
    block: int,
    current: Boundary,
    history: verify_budget.History | None,
    *,
    built: frozenset[verify_budget.Arm] = frozenset(),
) -> Attempt:
    """Under exclusive access admit a one-based served block using live cumulative totals, local costs
    and verified builds. Return a fresh directory and event identity. Raises as progress, plus ValueError
    for pending, completed or deferred work. Keep exclusive access through finish.
    """
    state = progress(root, plan)
    _require(state.pending is None, "unresolved attempt")
    _advance(state.last, current, plan)
    number = state.count + 1
    path = _directory(root, plan, block, number)
    cases = groups(plan.cases)[block - 1]
    _require(plan.served[block - 1] is not None and cases not in state.completed, "unexpected block")
    budget = verify_budget.plan(
        plan.cases,
        plan.profile,
        history,
        target=plan.target,
        cap=plan.time_limit,
        elapsed=current.elapsed,
        built=built,
        completed=state.completed,
        final=bool(plan.final),
    )
    if cases[0] in budget.uncovered:
        raise Deferred(budget, current)
    attempt = Attempt(block, number, path, current)
    _create(path, "start.json", _record(attempt, plan))
    return attempt


def finish(
    root: Path,
    plan: Comparison,
    attempt: Attempt,
    end: Boundary,
    kind: Literal["complete", "interrupted", "baseline", "candidate", "guard", "invalid"],
    *,
    reason: str = "",
) -> None:
    """Close the pending attempt once under exclusive access with trusted cumulative final totals.

    Guard trips and interruptions retain their costs but no completed legs. Arm failures persist and raise
    BaselineFailure or CandidateFailure. Invalid evidence or accounting raises ValueError and blocks recovery.
    I/O errors propagate.
    """
    path = _directory(root, plan, attempt.block, attempt.number)
    _require(path == attempt.directory and _raw(path / "start.json") == _record(attempt, plan), "foreign attempt")
    outcome = path / "outcome.json"
    if kind != "complete":
        _publish(outcome, _record(attempt, plan, kind=kind, reason=reason, end=asdict(end)))
        _outcome(kind, reason, end, attempt, plan)
        return
    try:
        _advance(attempt.start, end, plan)
        data, failures = _receipt(path, plan, attempt.block, attempt.number, end, start=attempt.start, sync=True)
    except (ValueError, OSError) as exc:
        _publish(outcome, _record(attempt, plan, kind="invalid", reason=str(exc), end=asdict(end)))
        raise
    _publish(outcome, _record(attempt, plan, kind=kind, reason=reason, end=asdict(end), receipt_sha256=_digest(data)))
    _seal(path, data, failures)


def run_block(
    root: Path,
    plan: Comparison,
    block: int,
    runner: check.Check,
    boundary: Callable[[], Boundary],
    *,
    history: verify_budget.History | None = None,
) -> Progress:
    """Run one one-based ABBA group under the caller's lock and live guard. Supply the frozen
    directory, plan rebuilt from verified inputs, preflighted runner with both builds ready, cumulative
    guard sampler and local cost history. The caller owns seed isolation and host eligibility.

    Return checked progress. Admission errors, guard stops and arm failures raise as in begin and finish.
    A crash or missing final accounting requires explicit reconciliation. Never retry here.
    """
    ordered = groups(plan.cases)
    _require(type(block) is int and 1 <= block <= len(ordered), "invalid block")
    cases = ordered[block - 1]
    contract = plan.served[block - 1]
    config = cases[0].setup.config
    names = tuple(case.scenario for case in cases)
    if contract is None or config not in check.CONFIGS:
        raise ValueError("expected a served ABBA configuration")
    _require(
        tuple(runner.command("A", config)) == contract.command_a
        and tuple(runner.command("B", config)) == contract.command_b,
        "different server command",
    )
    _require(
        check.git(runner.a, "rev-parse", "HEAD") == plan.base and check.git(runner.b, "rev-parse", "HEAD") == plan.head,
        "different checkout",
    )
    _require(runner.args.mem_floor == plan.floor_gib, "different memory floor")
    _require(
        (1 if config == "one-card" else runner.devices) == len(plan.block_profile(block).devices),
        "different device count",
    )
    check.require_free_port(runner.args.port)
    attempt = begin(root, plan, block, boundary(), history, built=frozenset(("A", "B")))
    end = attempt.start

    def guard(run: check.Run) -> None:
        nonlocal end
        previous, end = end, boundary()
        over: CapReached | None = None
        try:
            _advance(previous, end, plan)
        except CapReached as exc:
            over = exc
        if not run.mem_low_gib >= plan.floor_gib:
            raise GuardStop("memory below floor")
        _require(0 <= run.swapped_pages <= end.pages - previous.pages, "inconsistent leg swap")
        if over is None:
            return
        # A larger cap must not buy a failed arm another try. The round reports that failure next.
        first = next((r for r in bound.runs if not r.discarded), run)
        if run.failures or (run.arm == "B" and check.against_a(first, run)):
            return
        raise over

    bound = runner.for_attempt(
        attempt.directory,
        plan.plan_id,
        attempt.number,
        block,
        seed=Path(plan.seed) if plan.seed else None,
        seed_files=dict(plan.seed_files),
        one_card_mask=plan.block_profile(block).affinity if config == "one-card" else None,
    )
    try:
        bound.round(config, names, after_leg=guard)
    except check.BaselineStop as exc:
        finish(root, plan, attempt, end, "baseline", reason=str(exc))
        raise
    except check.CandidateStop as exc:
        finish(root, plan, attempt, end, "candidate", reason=str(exc))
        raise
    except GuardStop as exc:
        finish(root, plan, attempt, end, "guard", reason=str(exc))
        raise
    except (OSError, KeyboardInterrupt) as exc:
        finish(root, plan, attempt, boundary(), "interrupted", reason=f"{type(exc).__name__}: {exc}")
        raise
    except (check.Stop, ValueError) as exc:
        finish(root, plan, attempt, end, "invalid", reason=str(exc))
        raise
    finish(root, plan, attempt, end, "complete")
    return progress(root, plan)

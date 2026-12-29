"""Check a change on the cards: GPU tests, served runs against main in ABBA order, the edge cases, and a verdict.

    python3 -I tools/check.py --a <main checkout> --model <first shard> --out <dir>

Run from the change's checkout (B); both checkouts are built (`build/`) and have their `.venv`. The steps, scenarios
and verdicts are TESTING.md's, section "Checking a change". It stops at the first failure and writes `results.jsonl`
and `summary.md` to `--out` as it goes.
"""

from __future__ import annotations

import argparse
import copy
import errno
import hashlib
import http.client
import itertools
import json
import math
import os
import re
import shutil
import signal
import socket
import stat
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Protocol, TypeVar, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import check_cases, check_child, check_ctest, check_long, fixtures, verify_judge
from tools.verify_files import draft_cache
from tools.verify_files import files as _files
from tools.verify_files import files_digest as _files_digest

if sys.version_info >= (3, 14):  # The isolated launcher re-execs in the project environment.
    from tools import verify_metrics as vm

Body = dict[str, Any]
Rec = dict[str, Any]

# Every configuration puts the expert arena in the host's reserved huge pages (`--hugepages`, OPTIONS.md), so the memory
# plan counts them as room for it; a host without them keeps the arena in ordinary memory.
HUGE = ("--engine-arg=--hugepages",)
DEPLOYED = ("--slots", "4", "--context", "262144", "--kv-tokens", "524288", "--default-max-tokens", "32768", *HUGE)
ONE_SLOT = ("--slots", "1", "--context", "262144", *HUGE)
# name: (flags, extra environment). Same-tokens turns checkpoints off, so a prompt sent again is read again.
CONFIGS: dict[str, tuple[tuple[str, ...], dict[str, str]]] = {
    "deployed": (DEPLOYED, {}),
    "fixed": ((*DEPLOYED, "--engine-arg=--fixed-work"), {}),
    "one-slot": (ONE_SLOT, {}),
    "one-card": (ONE_SLOT, {}),
    "same-tokens": ((*DEPLOYED, "--engine-arg=--deterministic", "--engine-arg=--checkpoints=0"), {}),
}
PINS = fixtures.reference_pins()
FLASH_CPU_PROJECTOR = PINS["mmproj-Qwen3.8-Flash-Next-BF16.gguf"]
QWEN4_CPU_PROJECTOR = PINS["qwen4/mmproj-BF16.gguf"]
FLASH_VISION = {Path(p).name: pin for p, pin in PINS.items() if p.startswith("vision/")}
QWEN4_VISION = {Path(p).name: pin for p, pin in PINS.items() if p.startswith("qwen4/vision/")}
LONG_FILES = {
    key: (path, *PINS[path])
    for key, path in (("long", "check/long-255k.json"), ("long-two", "check/prompts-2x240k.json"))
}
CONTROL = "controlled-long"
CONTROL_TOKENS = 128
QUICK = ("short", "four", "mixed")
STANDARD = (*QUICK, "fixed")
EDGE_TESTS = "^(api|vision|encoder)_test$"
NON_FLASH_GPU_TESTS = "^(api|vision|encoder|qwen4_.*|hugetlb_kv_ckpt)_test$"
QWEN4_GPU_TESTS = check_ctest.QWEN4_GPU_TESTS
QWEN4_EDGE_TESTS = "^(qwen4_api|qwen4_encoder)_test$"
ERROR = re.compile(r"\berror\b|traceback|the engine failed|did not (publish|finish)", re.IGNORECASE)
GAP_S = 60.0  # no token for this long while a request is open fails the run
# Each quick-round scenario's run-to-run spread on main, as a share of its time (TESTING.md). Four's time depends on
# how many tokens its tool calls take, which varies from run to run.
SPREAD = {"short": 0.015, "four": 0.10, "mixed": 0.04}
SHORT_TOKENS = 2048  # the first tokens run slower; 512 would be mostly those, and short judges the settled rate
LONG_SLOWER = verify_judge.LONG_SLOWER
# Host state that moves a run's time, and how far it may move before main's stored runs no longer stand for main.
DRIFT = {"mem_avail_gib": 6.0, "swap_used_gib": 2.0, "card0_free_gib": 1.0, "card1_free_gib": 1.0}
# The share of the CPU busy over 5 s while the check runs nothing: above it, another job is on the CPU, which computes
# the expert misses. A load average would count the check's own GPU tests.
BUSY_MAX = 0.25
SWAP_PAGES = 1 << 18  # 1 GiB of 4 KiB pages: more swapped out than the A run fails the B run
FINISHES = ("stop", "length", "tool_calls")
CHAT_PATH = "/v1/chat/completions"


def decode_mean(requests: Sequence[Rec], *, legacy: bool = False) -> tuple[float | None, int]:
    """Mean decode tokens/s and number of measured rates. Only unmarked archives omit missing and zero rates."""
    speeds = [
        rate
        for row in requests
        if isinstance(rate := row.get("decode_tps"), int | float)
        and not isinstance(rate, bool)
        and math.isfinite(rate)
        and (rate or not legacy)
    ]
    complete = len(speeds) == len(requests)
    return (statistics.fmean(speeds) if speeds and (legacy or complete) else None, len(speeds))


@dataclass
class Run:
    """One fresh server: its requests, and what made it fail."""

    n: int
    arm: str
    config: str
    scenarios: tuple[str, ...]
    start: str = ""
    requests: list[Rec] = field(default_factory=list[Rec])
    failures: list[str] = field(default_factory=list[str])
    swapped_pages: int = 0
    mem_low_gib: float = 0.0
    load_s: float = 0.0
    configured: str | None = None
    drafter: str | None = None
    work: dict[str, Rec] = field(default_factory=dict[str, Rec])
    discarded: bool = False
    _legacy_decode: bool = field(default=False, init=False)

    def ran(self, scenario: str) -> bool:
        """Whether any of the scenario's requests ran: a run stops at its first failure."""
        return any(r["scenario"] == scenario for r in self.requests)

    def seconds(self, scenario: str) -> float:
        """The scenario's time: from its first request sent to its last request's end, the slowest request's time."""
        return max(r["seconds"] for r in self.requests if r["scenario"] == scenario)

    def first_token(self, scenario: str) -> float:
        return max(r["ttft"] or 0.0 for r in self.requests if r["scenario"] == scenario)

    def decode(self, scenario: str) -> float | None:
        """Mean tokens/s for the scenario, using the recording's decode policy."""
        requests = [r for r in self.requests if r["scenario"] == scenario]
        return decode_mean(requests, legacy=self._legacy_decode)[0]

    def stored(self) -> Rec:
        """What a stored run keeps: enough for the verdicts, not the text."""
        keep = (
            "scenario",
            "seconds",
            "ttft",
            "decode_tps",
            "id",
            "mode",
            "tokens",
            "prompt_tokens",
            "max_gap",
            "finish",
            "sha",
        )
        policy = {} if self._legacy_decode else {"decode_policy": "complete"}
        return {
            "n": self.n,
            "arm": self.arm,
            "config": self.config,
            "scenarios": list(self.scenarios),
            "start": self.start,
            "swapped_pages": self.swapped_pages,
            "requests": [{k: r[k] for k in keep if k in r} | policy for r in self.requests],
            "configured": self.configured,
            "drafter": self.drafter,
            "work": self.work,
            "discarded": self.discarded,
        }

    @staticmethod
    def from_stored(rec: Rec) -> Run:
        run = Run(rec["n"], rec["arm"], rec["config"], tuple(rec["scenarios"]), start=rec["start"])
        run.swapped_pages, run.requests = rec["swapped_pages"], rec["requests"]
        run.failures = rec.get("failures", [])
        run.discarded = rec.get("discarded", False)
        run.configured, run.drafter, run.work = rec.get("configured"), rec.get("drafter"), rec.get("work", {})
        run._legacy_decode = not any("decode_policy" in r for r in run.requests)
        return run


# The verdicts, kept apart from the runs so the host tests check them.


def against_a(a: Run, b: Run) -> list[str]:
    """The ways B fails against its A run: a scenario over twice A's time, or over 1 GiB more swapped out. A
    scenario either run did not reach is left out; the run's failure says why."""
    out = [
        f"{s}: {b.seconds(s):.1f} s against A's {a.seconds(s):.1f} s"
        for s in b.scenarios
        if s in a.scenarios and a.ran(s) and b.ran(s) and b.seconds(s) > 2 * a.seconds(s)
    ]
    if b.swapped_pages - a.swapped_pages > SWAP_PAGES:
        out.append(f"swapped out {b.swapped_pages} pages against A's {a.swapped_pages}")
    return out


def retry_fixed(run: Run, baseline: Run | None, *, retry: bool) -> bool:
    """Replace a heavily swapped fixed leg once, never a failure. B needs the first retained A."""
    if run.config != "fixed" or retry or run.failures:
        return False
    pages = run.work["fixed"]["deltas"].get("swapped_out_pages")
    return (
        pages is not None
        and pages >= verify_judge.SWAP_RETRY
        and (run.arm == "A" or (baseline is not None and not against_a(baseline, run)))
    )


def slower(a: Sequence[Run], b: Sequence[Run], scenarios: Sequence[str]) -> list[str]:
    """The scenarios where every B run is slower than every A run."""
    return [s for s in scenarios if apart([r.seconds(s) for r in a], [r.seconds(s) for r in b]) < 0]


def drift(old: Rec, new: Rec) -> list[str]:
    """How the host now differs from when main's runs were stored, past what `DRIFT` allows; empty when they stand."""
    out = [
        f"{k} {old[k]} then, {new[k]} now" for k, limit in DRIFT.items() if abs(new.get(k, 0) - old.get(k, 0)) > limit
    ]
    if old.get("governor") != new.get("governor"):
        out.append(f"governor {old.get('governor')} then, {new.get('governor')} now")
    if new.get("cpu_busy", 0) > BUSY_MAX:
        out.append(f"CPU {new['cpu_busy']:.0%} busy with the check idle")
    return out


def apart(a: Sequence[float], b: Sequence[float]) -> int:
    """1 when every B time beats every A time, -1 when every A time beats every B time, else 0 (lower is better)."""
    if max(b) < min(a):
        return 1
    if min(b) > max(a):
        return -1
    return 0


# Requests.


def reference_body(messages: dict[str, Rec], pid: str, tag: str, max_tokens: int) -> Body:
    """A row of reference/messages.jsonl as a chat body. `tag` starts the first message, so one scenario's prompts
    share no prefix with another's; it is the same in both arms."""
    m = messages[pid]
    msgs: list[Rec] = copy.deepcopy(m["messages"])
    msgs[0]["content"] = f"Request {tag}.\n" + msgs[0]["content"]
    for x in msgs:  # the file keeps tool calls as {name, arguments}; the API takes them under `function`
        if x.get("tool_calls"):
            x["tool_calls"] = [c if "function" in c else {"type": "function", "function": c} for c in x["tool_calls"]]
    body: Body = {"messages": msgs, "max_tokens": max_tokens}
    if m.get("tools"):
        body["tools"] = [t if "type" in t else {"type": "function", "function": t} for t in m["tools"]]
    kwargs: Rec = {}
    if not m.get("thinking"):
        kwargs["enable_thinking"] = False
    if m.get("effort"):
        kwargs["reasoning_effort"] = m["effort"]
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    return body


def quick_requests(
    name: str, messages: dict[str, Rec], *, limit: int | None = None
) -> tuple[str, list[tuple[str, Body]]]:
    """Scheduling mode and ordered requests for one STANDARD scenario. The late reader comes last.
    Raise ValueError for other scenarios and KeyError for missing reference data.
    """
    if name in ("short", "fixed"):
        return "alone", [("gpqa-1", reference_body(messages, "gpqa-1", "short", limit or SHORT_TOKENS))]
    if name == "four":
        mode, ids = "at once", [f"agent-turn{i}" for i in range(1, 5)]
    elif name == "mixed":
        mode, ids = "writers then one", ["gpqa-2", "gpqa-3", "gpqa-4", "agent-turn2"]
    else:
        raise ValueError(f"unknown quick scenario {name}")
    return mode, [(pid, reference_body(messages, pid, name, limit or 512)) for pid in ids]


def scenario_requests(name: str, messages: dict[str, Rec], ref_dir: Path) -> tuple[tuple[str, str, Body], ...]:
    """Return `(mode, id, body)` for every request run_scenario sends for `name`, in send order.
    A concurrent group shares one mode. The long scenarios read `ref_dir`; missing files raise OSError.
    """

    def ref(pid: str, tag: str = name, max_tokens: int = 512) -> tuple[str, Body]:
        return pid, reference_body(messages, pid, tag, max_tokens)

    if name in STANDARD:
        mode, requests = quick_requests(name, messages)
        return tuple((mode, pid, body) for pid, body in requests)
    if name == "long":
        row: Rec = json.loads((ref_dir / LONG_FILES[name][0]).read_text())
        return (("alone", str(row["id"]), file_body(row, 256)),)
    if name == "long-two":
        rows: list[Rec] = json.loads((ref_dir / LONG_FILES[name][0]).read_text())
        return tuple(("at once", str(row["id"]), file_body(row, 512)) for row in rows)
    if name == "one-card":
        return (
            ("alone", *ref("gpqa-1", f"{name}-a")),
            ("at once", *ref("gpqa-1", f"{name}-b")),
            ("at once", *ref("edit-py")),
        )
    if name == "same-tokens":
        g, e = ref("gpqa-1"), ref("edit-py")
        return (
            ("alone", *g),
            ("alone", *e),
            ("together", *g),
            ("together", *e),
            ("at once", *g),
            ("at once", *e),
        )
    raise ValueError(f"unknown scenario {name}")


def _control_request(source: str, reference: Path) -> tuple[str, Body]:
    if source == "long-255k":
        path, _, digest = LONG_FILES["long"]
        data = (reference / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("long-255k prompt digest mismatch")
        row = json.loads(data)
        return str(row["id"]), file_body(row, CONTROL_TOKENS)

    # Restore is offline. Never send an unpinned history or execute any archived tool calls.
    selection = json.loads((reference / "workloads/selection.json").read_text())
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != selection["requests_sha256"]:
        raise ValueError("expected the frozen Open-SWE-Traces requests.jsonl")
    lines = iter(data.splitlines())
    for case in selection["cases"]:
        for turn in case["turns"]:
            line = next(lines, b"")
            if case["class"] == "reasoning-edit":
                if hashlib.sha256(line).hexdigest() != turn["input_sha256"]:
                    raise ValueError("coding history digest mismatch")
                return str(case["id"]), json.loads(line) | {"max_tokens": CONTROL_TOKENS}
    raise ValueError("missing reasoning-edit history")


def warmup_body() -> Body:
    """Fresh chat body sent once before the measured requests in each leg."""
    return {
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def request_bytes(body: Body) -> bytes:
    """Encode a chat body exactly as sent. JSON encoding errors propagate."""
    return json.dumps(body | {"temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()


def file_body(row: Rec, max_tokens: int) -> Body:
    body: Body = {"messages": row["messages"], "max_tokens": max_tokens}
    if row.get("tools"):
        body["tools"] = row["tools"]
    if row.get("kwargs"):
        body["chat_template_kwargs"] = row["kwargs"]
    return body


def _snapshot(raw: Rec) -> vm.Snapshot:
    # The engine is a child of the HTTP server. Field 22 distinguishes reused PIDs within this boot.
    pid = str(raw["engine"].get("pid", ""))
    process = ""
    if pid.isascii() and pid.isdecimal():
        try:
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            process = f"{pid}:{int(stat[19])}"
        except (IndexError, ValueError, OSError):
            pass
    return vm.Snapshot(process, raw.get("core") or {})


@dataclass
class Response:
    """One chat exchange: result row, client times in ns, usage or None, request bytes, output deltas,
    request ID and whether the stream reached [DONE]. The caller owns the records, including private text.
    """

    row: Rec
    stream: vm.ClientStream
    usage: Rec | None
    request: bytes
    deltas: list[Rec]
    request_id: str
    done: bool


class PortBusy(OSError):
    """An unrelated listener must not decide an arm's outcome."""

    def __init__(self, port: int) -> None:
        super().__init__(f"port {port} is in use by another server; free the port and retry")


def require_free_port(port: int) -> None:
    """Check the loopback address before starting a leg. Raise PortBusy on a conflict."""
    try:
        with socket.create_server(("127.0.0.1", port)):
            pass
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise PortBusy(port) from exc
        raise


def _listener(supervisor: int, port: int) -> tuple[Path, int]:
    # Older frontends cannot inherit a socket. Pin the listening inode before connecting
    # and check it again on each connected socket before sending any HTTP.
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[1] not in (f"0100007F:{port:04X}", f"00000000:{port:04X}") or fields[3] != "0A":
            continue
        inode = int(fields[9])
        for pid in Path(f"/proc/{supervisor}/task/{supervisor}/children").read_text().split():
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                try:
                    info = fd.stat()
                    if info.st_ino == inode and stat.S_ISSOCK(info.st_mode):
                        return fd, inode
                except FileNotFoundError:
                    continue
        raise PortBusy(port)
    raise ConnectionRefusedError("server not listening yet")


class Client:
    """Streams requests to one server and records each as a line of results.jsonl."""

    def __init__(
        self,
        port: int,
        run: Run,
        write: Callable[[Rec], None],
        emit: Callable[[vm.Kind, str, Rec], None] | None = None,
        save_metrics: Callable[[str, Rec, Rec], None] | None = None,
    ) -> None:
        self.port, self.run, self.write = port, run, write
        self.supervisor: int | None = None
        self.listener: tuple[Path, int] | None = None
        self.emit = emit
        self.save_metrics = save_metrics
        self.pending: list[Response] = []
        self.lock = threading.Lock()
        self._request_ids = itertools.count(1)
        self.last_raw: Rec | None = None
        self.scenario_pieces: list[int] | None = None

    def _connect(self, connection: http.client.HTTPConnection) -> None:
        if self.supervisor is None:
            return
        if self.listener is None:
            self.listener = _listener(self.supervisor, self.port)
        connection.connect()
        fd, inode = self.listener
        try:
            current = fd.stat().st_ino
        except FileNotFoundError as exc:
            raise PortBusy(self.port) from exc
        if current != inode:
            raise PortBusy(self.port)

    def get(self, path: str, timeout: float = 30) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            self._connect(c)
            c.request("GET", path)
            r = c.getresponse()
            data = r.read()
        finally:
            c.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, None

    def snapshot(self) -> tuple[Rec, vm.Snapshot]:
        """Read /metrics once. Keep the failure reason if the snapshot is unavailable."""
        try:
            status, body = self.get("/metrics", 5)
            if status == 200 and isinstance(body, dict):
                raw = cast(Rec, body)
                if isinstance(raw.get("core"), dict) and isinstance(raw.get("engine"), dict):
                    self.last_raw = raw
                    return raw, _snapshot(raw)
            return {"status": status, "body": body}, vm.Snapshot("", {})
        except PortBusy:
            raise
        except (OSError, http.client.HTTPException) as exc:
            return {"error": str(exc)}, vm.Snapshot("", {})

    def send(self, scenario: str, mode: str, pid: str, body: Body, first: threading.Event | None = None) -> Rec:
        """Buffer one greedy stream until flush. Signal first on output or an empty stream's end."""
        response = self.exchange(scenario, mode, pid, body, first)
        rec = response.row
        with self.lock:
            if scenario != "warm-up":
                self.run.requests.append(rec)
            label = scenario if scenario == "warm-up" else f"{scenario} {pid}"
            self.run.failures.extend(f"{label}: {x}" for x in rec["bad"])
            self.pending.append(response)
        return rec

    def exchange(
        self, scenario: str, mode: str, pid: str, body: Body, first: threading.Event | None = None
    ) -> Response:
        """Stream one greedy chat body without logging. Scenario, mode and prompt ID label the request.
        Signal first on output or stream end. Transport and response errors appear in row['bad'];
        request encoding errors and PortBusy propagate.
        """
        request = request_bytes(body)
        with self.lock:
            request_id = f"{self.run.n}:{scenario}:{pid}:{mode}:{next(self._request_ids)}"
        arrivals: list[int] = []
        text: list[str] = []
        deltas: list[Rec] = []
        usage: Rec | None = None
        finish, status, err = None, None, None
        done = False
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
        sent = time.monotonic_ns()
        try:
            if self.listener is not None:
                self._connect(c)
            c.request(
                "POST",
                CHAT_PATH,
                request,
                {"Content-Type": "application/json", "X-C0ven-Request-Id": request_id},
            )
            r = c.getresponse()
            status = r.status
            if status != 200:
                err = r.read()[:500].decode(errors="replace")
            else:
                for raw in r:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    arrived = time.monotonic_ns()
                    chunk: Rec = json.loads(data)
                    if chunk.get("error") is not None:
                        err = str(chunk["error"]) or "stream error"
                        break
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    choices: list[Rec] = chunk.get("choices") or []
                    for choice in choices:
                        delta: Rec = choice.get("delta") or {}
                        piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                        if delta.get("tool_calls"):
                            piece += json.dumps(delta["tool_calls"], sort_keys=True)
                        if piece:
                            arrivals.append(arrived)
                            deltas.append(delta)
                            text.append(piece)
                            if first is not None:
                                first.set()
                        finish = choice.get("finish_reason") or finish
        except PortBusy:
            raise
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError) as e:
            err = f"{type(e).__name__}: {e}"
        finally:
            ended = time.monotonic_ns()
            if first is not None:
                first.set()
            c.close()
        count = (usage or {}).get("completion_tokens")
        made = count if type(count) is int and count >= 0 else None
        stream = vm.ClientStream(sent, arrivals, ended, made)
        timing = vm.stream_timing(stream)
        gap = timing.chunk_gaps_ns.maximum if timing.chunk_gaps_ns else None
        rec: Rec = {
            "run": self.run.n,
            "arm": self.run.arm,
            "config": self.run.config,
            "scenario": scenario,
            "mode": mode,
            "id": pid,
            "status": status,
            "error": err,
            "ttft": timing.ttft_ns / 1e9 if timing.ttft_ns is not None else None,
            "seconds": (ended - sent) / 1e9,
            "finish": finish,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "tokens": made,
            "max_gap": gap / 1e9 if gap is not None else None,
            "decode_tps": timing.decode_tokens_per_s,
            "decode_policy": "complete",
            "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16],
        }
        if os.getenv("CHECK_STREAM_TIMING") == "1":
            rec.update(sent=sent, arrivals=arrivals, usage=usage)
        bad: list[str] = []
        if status != 200 or err:
            bad.append(f"status {status} {err or ''}".strip())
        if finish not in FINISHES:
            bad.append(f"finish {finish}")
        if gap is not None and gap > GAP_S * 1e9:
            bad.append(f"no token for {gap / 1e9:.0f} s")
        rec["bad"] = bad
        return Response(rec, stream, usage, request, deltas, request_id, done)

    def flush(self, recent: Sequence[Rec] = ()) -> vm.Group:
        """After all streams finish, write private evidence and the legacy rows. Return group timing."""
        pending, self.pending = self.pending, []
        by_id: dict[str, Rec] = {}
        for entry in recent:
            key = entry.get("request_id")
            if isinstance(key, str):
                by_id[key] = entry
        pieces: list[int] | None = None
        if len(pending) == 1:
            raw_pieces = by_id.get(pending[0].request_id, {}).get("prompt_pieces")
            if isinstance(raw_pieces, list):
                values = cast(list[object], raw_pieces)
                if values and all(type(n) is int and n > 0 for n in values):
                    pieces = [n for n in values if type(n) is int]
        self.scenario_pieces = pieces
        group = vm.group_timing([p.stream for p in pending])
        for p, timing in zip(pending, group.timings, strict=True):
            rec = p.row
            scenario = rec["scenario"]
            if self.emit:
                response = json.dumps(p.deltas, sort_keys=True, separators=(",", ":")).encode()
                entry = by_id.get(p.request_id, {})
                raw_gaps = entry.get("receive_gaps_ns")
                receive_gaps: Rec | None = None
                if isinstance(raw_gaps, dict):
                    gaps = cast(Rec, raw_gaps)
                    count = gaps.get("count")
                    values = [gaps.get(k) for k in ("p50_ns", "p95_ns", "p99_ns", "max_ns")]
                    if (
                        type(count) is int
                        and count >= 0
                        and all(v is None or (type(v) is int and v >= 0) for v in values)
                        and (count == 0 or all(type(v) is int for v in values))
                    ):
                        receive_gaps = {
                            "count": count,
                            **dict(zip(("p50_ns", "p95_ns", "p99_ns", "max_ns"), values, strict=True)),
                        }
                raw_pieces = entry.get("prompt_pieces")
                prompt_pieces: list[int] | None = None
                if isinstance(raw_pieces, list):
                    sizes = cast(list[object], raw_pieces)
                    if sizes and all(type(n) is int and n > 0 for n in sizes):
                        prompt_pieces = [n for n in sizes if type(n) is int]
                self.emit(
                    "warm-up" if scenario == "warm-up" else "request",
                    scenario,
                    {
                        **rec,
                        **asdict(p.stream),
                        "path": CHAT_PATH,
                        "timing": asdict(timing),
                        "usage": p.usage,
                        "input_sha256": hashlib.sha256(p.request).hexdigest(),
                        "response_sha256": hashlib.sha256(response).hexdigest(),
                        "deltas": p.deltas,
                        "receive_gaps_ns": receive_gaps,
                        "prompt_pieces": prompt_pieces,
                    },
                )
            self.write(rec)
            ttft = f"{rec['ttft']:.2f}" if rec["ttft"] is not None else "-"
            decode = f"{rec['decode_tps']:.1f}" if rec["decode_tps"] is not None else "-"
            bad = rec["bad"]
            note = f" FAIL {'; '.join(bad)}" if bad else ""
            say(
                f"  {scenario} {rec['mode']} {rec['id']}: prompt {rec['prompt_tokens']}, {rec['tokens']} out, "
                f"first token {ttft} s, decode {decode} tokens/s, {rec['seconds']:.1f} s, {rec['finish']}{note}"
            )
        return group

    def together(self, scenario: str, mode: str, reqs: Sequence[tuple[str, Body]]) -> list[Rec]:
        pool = ThreadPoolExecutor(max_workers=len(reqs))
        try:
            calls = [pool.submit(self.send, scenario, mode, *req) for req in reqs]
            return [call.result() for call in calls]
        finally:
            # On interrupt, served() must stop the server before waiting for the streams to close.
            pool.shutdown(wait=False, cancel_futures=True)

    def after_first(
        self, scenario: str, mode: str, writers: Sequence[tuple[str, Body]], late: tuple[str, Body]
    ) -> list[Rec]:
        """The writers at once, and `late` once each writer has its first token."""
        events = [threading.Event() for _ in writers]
        pool = ThreadPoolExecutor(max_workers=len(writers))
        try:
            calls = [
                pool.submit(self.send, scenario, mode, *req, event) for req, event in zip(writers, events, strict=True)
            ]
            for event in events:
                event.wait()
            last = self.send(scenario, mode, *late)
            return [*(call.result() for call in calls), last]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def draft_acceptance(work: vm.Work) -> Rec | None:
    """The legacy row requires valid counts from both sources."""
    if any(x.accepted is None or x.verified is None for x in (work.layer, work.lookup)):
        return None
    return {"layer": asdict(work.layer), "lookup": asdict(work.lookup)}


def run_scenario(
    name: str, client: Client, messages: dict[str, Rec], ref_dir: Path, *, limit: int | None = None
) -> None:
    def ref(pid: str, tag: str = name, max_tokens: int = 512) -> tuple[str, Body]:
        return pid, reference_body(messages, pid, tag, max_tokens)

    raw_before, before = client.snapshot()
    notes: list[Rec] = []
    if name == CONTROL:
        row = messages[CONTROL]
        client.send(name, "alone", row["id"], row["body"])
    elif name in STANDARD:
        mode, requests = quick_requests(name, messages, limit=limit)
        if name in ("short", "fixed"):
            client.send(name, mode, *requests[0])
        elif name == "four":
            client.together(name, mode, requests)
        else:
            client.after_first(name, mode, requests[:-1], requests[-1])
    elif name == "long":
        row: Rec = json.loads((ref_dir / LONG_FILES[name][0]).read_text())
        client.send(name, "alone", str(row["id"]), file_body(row, 256))
    elif name == "long-two":
        rows: list[Rec] = json.loads((ref_dir / LONG_FILES[name][0]).read_text())
        client.together(name, "at once", [(str(r["id"]), file_body(r, 512)) for r in rows])
    elif name == "one-card":
        client.send(name, "alone", *ref("gpqa-1", f"{name}-a"))
        client.together(name, "at once", [ref("gpqa-1", f"{name}-b"), ref("edit-py")])
    elif name == "same-tokens":
        g, e = ref("gpqa-1"), ref("edit-py")
        recs = [client.send(name, "alone", *g), client.send(name, "alone", *e)]
        recs += client.after_first(name, "together", [g], e)
        recs += client.together(name, "at once", [g, e])
        for pid in ("gpqa-1", "edit-py"):
            shas = {r["mode"]: r["sha"] for r in recs if r["id"] == pid}
            # Expected for now, so noted and not failed (TESTING.md, same-tokens): the experts the cards hold depend on
            # the request beside this one, and an expert run on a card and one run on the CPU round differently.
            if len(set(shas.values())) != 1:
                say(f"  note: same-tokens {pid}: different text {shas}, expected for now")
                notes.append({"note": "same-tokens", "id": pid, "text": shas})
    else:
        raise ValueError(f"unknown scenario {name}")
    raw_after, after = client.snapshot()
    if client.save_metrics:
        client.save_metrics(name, raw_before, raw_after)
    raw_recent = raw_after.get("recent")
    recent: list[Rec] = []
    if isinstance(raw_recent, list):
        recent = [row for row in cast(list[object], raw_recent) if isinstance(row, dict)]
    group = client.flush(recent)
    for note in notes:
        client.write(note)
    fixed = name in ("fixed", CONTROL)
    work = vm.scenario_work(before, after, fixed=fixed)
    client.run.work[name] = asdict(work)
    if name == CONTROL:
        client.run.work[name]["prompt_pieces"] = client.scenario_pieces
    if fixed:
        client.run.work[name].update(
            plan_hash=after.core.get("plan_hash"), experts_cached=after.core.get("experts_cached")
        )
    if client.emit:
        client.emit(
            "scenario_counters",
            name,
            {
                "before": raw_before,
                "after": raw_after,
                "process_before": before.process or None,
                "process_after": after.process or None,
                "work": client.run.work[name],
                "makespan_ns": group.makespan_ns,
                "tokens_per_s": group.tokens_per_s,
                "prompt_pieces": client.scenario_pieces,
            },
        )
    client.write(
        {
            "run": client.run.n,
            "arm": client.run.arm,
            "config": client.run.config,
            "scenario": name,
            "draft_acceptance": draft_acceptance(work),
        }
    )


# Processes and the host.


def say(line: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%SZ} {line}", flush=True)


def utc() -> str:
    return f"{datetime.now(UTC):%Y-%m-%d %H:%M:%SZ}"


def meminfo_gib(key: str = "MemAvailable") -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / (1 << 20)
    return 0.0


def cpu_busy(seconds: float) -> float:
    """The share of all CPUs busy over `seconds`, from /proc/stat."""

    def sample() -> tuple[int, int]:
        ticks = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
        return sum(ticks), ticks[3] + ticks[4]  # idle and iowait

    total0, idle0 = sample()
    time.sleep(seconds)
    total1, idle1 = sample()
    return round(1 - (idle1 - idle0) / max(total1 - total0, 1), 3)


def swapped_out() -> int:
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.startswith("pswpout "):
            return int(line.split()[1])
    return 0


def descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    out: list[int] = []
    todo = [pid]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def stop_tree(proc: subprocess.Popen[bytes]) -> None:
    # The supervisor adopts and reaps children. Ask it to stop before a second interrupt
    # can break the scan for stragglers.
    proc.terminate()
    tree = descendants(proc.pid)
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    deadline = time.monotonic() + 30
    while (left := [p for p in tree if alive(p)]) and time.monotonic() < deadline:
        time.sleep(1)
    for p in left:
        os.kill(p, signal.SIGKILL)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def git(checkout: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(checkout), *args], check=False, capture_output=True, text=True
    )
    return out.stdout.strip()


def head(checkout: Path) -> str:
    out = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(checkout), "log", "--oneline", "-1"],
        check=False,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


# The sequence.


class Stop(Exception):
    """The change fails a step; the message says why."""


class Regression(Stop):
    """The paired group failed a speed limit."""


class Blocked(Stop):
    """Required evidence or hardware is missing."""


class BaselineStop(Stop):
    """An A leg failed before the comparison could finish."""


class CandidateStop(Stop):
    """A B leg failed or exceeded the comparison limits."""


def _private_output(path: Path, *, append: bool) -> BinaryIO:
    # Never truncate on open: validate the opened inode before changing permissions or contents.
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    if append:
        flags |= os.O_APPEND
    try:
        fd = os.open(path, flags, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
                raise Blocked(f"{path}: expected an owned regular file with a single link")
            if stat.S_IMODE(info.st_mode) != 0o600:
                os.fchmod(fd, 0o600)
            if not append:
                os.ftruncate(fd, 0)
            return os.fdopen(fd, "ab" if append else "wb")
        except BaseException:
            os.close(fd)
            raise
    except OSError as exc:
        raise Blocked(f"cannot open private output {path}: {exc}") from exc


def _file(label: str, path: Path) -> None:
    if not path.is_file():
        raise Stop(f"{label}: missing or not a regular file: {path}")


def _model(label: str, path: Path, profile: str, digests: fixtures.Digests) -> None:
    from engine.models import qwen_family, select  # noqa: PLC0415

    _file(label, path)
    try:
        table = qwen_family.file_table(path, None)
        arch = table.architecture
        width = table.field(f"{arch}.embedding_length")
        family = select.family(arch, width)
    except (OSError, ValueError, IndexError) as exc:
        raise Stop(f"{label}: cannot read GGUF {path}: {exc}") from exc
    spec = check_cases.profile_for(profile)
    expected = (spec.implementation, spec.width)
    if (family, width) != expected:
        raise Stop(f"{label}: expected {profile} at {path}, got {arch} with embedding length {width}")
    if not table.shard_paths or path != table.shard_paths[0]:
        raise Stop(f"{label}: expected the first GGUF shard at {path}")
    prefix = spec.prefix
    files = fixtures.downloads()["files"]
    for shard in table.shard_paths:
        entry = files.get(prefix + shard.name)
        if not entry or not shard.name.endswith(".gguf") or shard.name.startswith("mmproj-"):
            raise Stop(f"{label}: unpinned model shard: {shard}")
        _verify_model_file(shard, (entry["size"], entry["sha256"]), digests)


def _quantization(profile: str, model: Path) -> str:
    """The pinned check quantization named by the selected model's published shard."""
    try:
        spec = check_cases.profile_for(profile)
    except ValueError as exc:
        raise Stop(str(exc)) from exc
    matches = [quant for quant in spec.quants if quant in model.name]
    if len(matches) != 1:
        raise Stop(f"unsupported check model: {profile} {model.name}")
    return matches[0]


def check_blockers(profile: str, quantization: str, *, no_served: bool = False) -> list[str]:
    """Declared gaps in the selected check's required cases, before any resources are queued."""
    out: list[str] = []
    for case in check_cases.inventory(profile, quantization):
        if case.blocker and case.step != "served" and not (no_served and case.step == "edges"):
            out.append(f"{case.name}: {case.blocker}")
    return out


def _draft_pins(profile: str, kind: str) -> dict[str, tuple[int, str]]:
    data = fixtures.downloads()
    if kind == "mtp":
        return fixtures.mtp_pins(data["mtp"][profile])
    prefix = check_cases.profile_for(profile).prefix
    files = data["files"]
    if kind == "dflash":
        prefix += "dflash/"
        names = ["config.json", "model.safetensors"]
    else:
        names = [Path(p).name for p in files if Path(p).parent == Path(prefix) and p.endswith(".gguf")]
    return {name: (files[prefix + name]["size"], files[prefix + name]["sha256"]) for name in names}


def _verify_model_file(path: Path, pin: tuple[int, str], digests: fixtures.Digests) -> None:
    # Snapshots and loose tensors may link to a read-only model store. Check the bytes at each selected target.
    target = path.resolve()
    fixtures.verify(target.parent, digests, pins={target.name: pin})


def _drafter(label: str, directory: Path, profile: str, digests: fixtures.Digests, kind: str | None = None) -> str:
    if not directory.is_dir():
        raise Stop(f"{label}: missing or not a directory: {directory}")
    weights = directory / "model.safetensors"
    if kind == "dflash" or (kind is None and weights.is_file()):
        _file(label, weights)
        _file(label, directory / "config.json")
        if (directory / "draft-vocab.u32").exists():
            raise Stop(f"{label}: unpinned drafter vocabulary: {directory}/draft-vocab.u32")
        for name, pin in _draft_pins(profile, "dflash").items():
            _verify_model_file(directory / name, pin, digests)
        return "dflash"
    if weights.is_file() or (directory / "dflash-manifest.json").is_file():
        raise Stop(f"{label}: expected flat MTP tensors, found DFlash data in {directory}")
    manifest = directory / "mtp-manifest.json"
    _file(label, manifest)
    try:
        tensors = json.loads(manifest.read_text())
    except ValueError as exc:
        raise Stop(f"{manifest}: {exc}") from exc
    if not isinstance(tensors, dict) or not tensors:
        raise Stop(f"{manifest}: expected a nonempty map of flat MTP tensors")
    for name, entry in cast(Rec, tensors).items():
        if not name.startswith("mtp.") or Path(name).name != name or not isinstance(entry, dict):
            raise Stop(f"{manifest}: invalid tensor {name!r}")
        tensor = cast(Rec, entry)
        shape = tensor.get("shape")
        if tensor.get("dtype") != "BF16" or not isinstance(shape, list) or not shape:
            raise Stop(f"{manifest}: expected BF16 tensor with a shape: {name}")
        dims = cast(list[int], shape)
        if any(type(n) is not int or n < 1 for n in dims):
            raise Stop(f"{manifest}: invalid shape for {name}")
        path = directory / name
        _file(label, path)
        if path.stat().st_size != 2 * math.prod(dims):
            raise Stop(f"{label}: {path} does not match BF16 shape {dims}")
    for name, pin in _draft_pins(profile, "mtp").items():
        _verify_model_file(directory / name, pin, digests)
    return "mtp"


def _runtime_drafting(log: str) -> Rec:
    # Native reports the core's enabled bit, not which provider it opened. Multiple loads are ambiguous.
    states = re.findall(
        r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} engine\.native core open: \d+ card\(s\), "
        r"\d+ experts per layer, prompt chunk \d+, drafting ([01]), images up to ",
        log,
        re.MULTILINE,
    )
    enabled = states[0] == "1" if len(states) == 1 else None
    providers = re.findall(r"^engine: drafter: (dflash|mtp)$", log, re.MULTILINE)
    provider = providers[0] if len(states) == 1 and len(providers) == 1 else None
    return {
        "drafting_enabled": enabled,
        "actual_drafter": "off" if enabled is False else provider if enabled is True else None,
        "drafting_source": "engine.native core open" if enabled is not None else None,
    }


@dataclass
class Step:
    name: str
    ran: str
    verdict: str


_Result = TypeVar("_Result", str, Step, list[Run])


def _control_pattern(run: Run) -> Rec:
    pattern = verify_judge.work_pattern(run, CONTROL)
    if pattern is None:
        raise Blocked("missing controlled work evidence")
    work = run.work[CONTROL]
    row = run.requests[0]
    # draft_passes includes sampling even when no drafter is loaded.
    drafting = (
        "rounds",
        "layer_runs",
        "lookup_runs",
        "layer_drafts",
        "lookup_drafts",
        "layer_accepted",
        "lookup_accepted",
    )
    if run.drafter != "off" or run.configured != "off" or any(pattern[k] for k in drafting):
        raise Blocked("drafting active or unverified")
    if any(pattern[k] for k in ("swap_rounds", "swaps", "checkpoints_taken", "restores")):
        raise Blocked("placement or checkpoint activity during the control")
    if pattern["tokens"] != CONTROL_TOKENS or pattern["finish"] != "length":
        raise Blocked("controlled continuation ended early")
    if not pattern["prompt_rows"] or not pattern["steps"]:
        raise Blocked("missing prompt or decode work")
    pieces = work.get("prompt_pieces")
    if not pieces or sum(pieces) != row.get("prompt_tokens"):
        raise Blocked("missing or incomplete prompt pieces")
    for value in (row.get("ttft"), row.get("decode_tps"), row.get("seconds"), work["deltas"].get("prompt_ns")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise Blocked("missing controlled timing")
    return pattern | {"prompt_pieces": pieces}


def _control_times(runs: Sequence[Run]) -> list[Step]:
    def span(pair: list[float]) -> str:
        return f"{statistics.median(pair):.3f} ({min(pair):.3f} to {max(pair):.3f})"

    rows: list[Step] = []
    for title, values in (
        ("First token, s", [r.first_token(CONTROL) for r in runs]),
        ("Prompt, s", [r.work[CONTROL]["deltas"]["prompt_ns"] / 1e9 for r in runs]),
        ("Decode, tokens/s", [float(r.requests[0]["decode_tps"]) for r in runs]),
        ("Total, s", [r.seconds(CONTROL) for r in runs]),
    ):
        rows.append(Step(title, span([values[0], values[3]]), span(values[1:3])))
    return rows


class Pieces(Protocol):
    """Return a saved result, run one operation, or suspend before starting the next one."""

    replaying: bool

    def perform(self, name: str, work: Callable[[], _Result]) -> _Result: ...


def server_command(tree: Path, model: Path, port: int, config: str, engine_args: Sequence[str]) -> list[str]:
    """Fresh command for a checkout, first shard, HTTP port, CONFIGS key and wrapped engine flags.
    Unknown configurations raise KeyError.
    """
    return [
        str(tree / ".venv/bin/python"),
        "-m",
        "frontend",
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *CONFIGS[config][0],
        *engine_args,
    ]


class Check:
    quick_limit: int | None = None
    mock_backend = False
    pieces: Pieces | None = None
    impact = verify_judge.UNKNOWN
    paired: tuple[str, ...] = ()

    def _piece(self, name: str, work: Callable[[], _Result]) -> _Result:
        return self.pieces.perform(name, work) if self.pieces else work()

    def _pages_out(self) -> int:
        return swapped_out()

    def _available_gib(self) -> float:
        return meminfo_gib()

    def __init__(self, a: argparse.Namespace) -> None:
        self.args = a
        self.devices: int = a.devices
        self.mask = os.environ.get("ZE_AFFINITY_MASK")
        self.qwen4 = a.test_profile == "qwen4"
        self.engine_args = [f"--engine-arg={flag}" for flag in a.engine_arg]
        self.test_env: dict[str, str] = {}
        self.encoder_cases: list[str] = []
        if self.qwen4:
            self.test_env["QWEN4_35B_GGUF"] = str(a.model)
            if a.qwen4_dflash_dir is not None:
                self.test_env["QWEN4_DFLASH_DIR"] = str(a.qwen4_dflash_dir)
            if a.qwen4_mtp_dir is not None:
                self.test_env["QWEN4_MTP_DIR"] = str(a.qwen4_mtp_dir)
        self.b: Path = Path.cwd()
        self.a: Path = a.a.resolve()
        self.out: Path = a.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.ref_dir = Path(os.environ.get("FLASH_REF_DIR", self.b / "reference")).resolve()
        self.skip: dict[str, str] = {k: v for k, _, v in (str(s).partition("=") for s in a.skip)}
        self.runs: list[Run] = []
        self.decisions: list[verify_judge.Decision] = []
        self._attempt = time.time_ns()
        self._sequence = itertools.count()
        self._blocks: Iterator[int] = itertools.count(1)
        self._configured: dict[Path, Rec] = {}
        self._requested: str | None = None
        self.steps: list[Step] = []
        self.started = utc()
        self.verdict = "running"
        lines = (self.b / "reference/messages.jsonl").read_text().splitlines()
        self.messages: dict[str, Rec] = {(r := json.loads(x))["id"]: r for x in lines if x.strip()}
        self.host: Rec = {}
        self.key: Rec = {
            "a": git(self.a, "rev-parse", "HEAD"),
            "model": str(a.model),
            "devices": self.devices,
            "affinity": self.mask,
            "messages": sha256(self.b / "reference/messages.jsonl"),
            "scenarios": hashlib.sha256(repr((CONFIGS, LONG_FILES, QUICK)).encode()).hexdigest(),
            "extra": a.baseline_key,
        }
        if self.engine_args:
            self.key["engine_args"] = self.engine_args
        self.candidate = git(self.b, "rev-parse", "HEAD")
        plan = dict(
            self.key,
            b=self.candidate,
            profile=a.test_profile,
            claim=a.claim,
            gain=getattr(a, "min_gain", 0),
            margin=getattr(a, "margin", verify_judge.DEFAULT_MARGIN),
            rounding=a.rounding,
            skip=self.skip,
            fresh=a.baselines is None,
        )
        self._plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        self.store: Path | None = a.baselines / f"{self.key['a']}.json" if a.baselines else None
        self.base: list[Run] = []
        self._seed: Path | None = None
        self._seed_files: dict[str, str] | None = None
        self._one_card_mask: str | None = None
        self.build_seconds: dict[str, float] = {}
        self.input_digests = fixtures.Digests()

    def preflight(self, digests: fixtures.Digests | None = None) -> None:
        """Check selected inputs and freeze CTest paths. Reuse trusted planning digests or raise Stop on bad inputs."""
        try:
            digests = digests or fixtures.Digests(self.args.identities)
            self._test_inputs(digests)
            quant = _quantization(self.args.test_profile, self.args.model)
            if self.qwen4:
                self.test_env["QWEN4_API_QUANT"] = quant
            if blockers := check_blockers(self.args.test_profile, quant, no_served=self.args.no_served):
                raise Stop("; ".join(blockers))
            repo = self.b / "reference"
            names = ["kl-set.jsonl", "prompts.jsonl", "messages.jsonl"]
            spec = check_cases.profile_for(self.args.test_profile, quant)
            if spec.bundled:
                names.append(spec.kl_base)
            else:
                fixtures.verify(self.ref_dir, digests, pins={spec.kl_base: PINS[spec.kl_base]})
            fixtures.verify(repo, digests, pins={name: PINS[name] for name in names})
            long_root = self.ref_dir / "long"
            if (long_root / "long-set.jsonl").exists() or (
                long_root / check_long.FILES[self.args.test_profile]
            ).exists():
                rows, dump, set_sha, dump_sha = check_long.load_reference(long_root, self.args.test_profile)
                say(
                    f"long references: {len(rows)} rows, {len(dump.segments)} windows, "
                    f"set {set_sha[:12]}, dump {dump_sha[:12]}"
                )
            listed: set[Path] = set()
            if self.args.fixture_manifest:
                listed = fixtures.verify(
                    self.args.fixture_root or self.ref_dir,
                    digests,
                    manifest=self.args.fixture_manifest,
                    requested=self.args.fixture_case,
                )
            if not self.args.no_served:
                self._served_inputs(digests, listed)
                self.impact, paired = verify_judge.impact(self.a, self.b)
                if self._configured.get(self.a) != self._configured.get(self.b):
                    self.impact = verify_judge.DRAFT
                    paired = ["long", "long-two"]
                self.paired = tuple(paired)
            self.input_digests = digests
        except ImportError as exc:
            raise Stop(f"GGUF preflight needs the project dependencies ({exc}); run uv sync --locked") from exc
        except (ValueError, OSError) as exc:
            raise Stop(str(exc)) from exc

    def preflight_state(self) -> Rec:
        """Return the validated test paths, encoder cases and served configuration for a private handoff."""
        return dict(
            env=self.test_env,
            encoder=self.encoder_cases,
            requested=self._requested,
            configured={str(tree): config for tree, config in self._configured.items()},
            impact=self.impact,
            paired=self.paired,
        )

    def use_preflight(self, state: Rec) -> None:
        """Restore trusted preflight_state after checking the same inputs. Missing fields raise KeyError."""
        self.test_env = dict(state["env"])
        self.encoder_cases = list(state["encoder"])
        self._requested = state["requested"]
        self._configured = {Path(tree): config for tree, config in state["configured"].items()}
        self.impact = state.get("impact", verify_judge.UNKNOWN)
        self.paired = tuple(state.get("paired", ("long", "long-two")))

    def _test_inputs(self, digests: fixtures.Digests) -> None:
        from engine.models import qwen_family  # noqa: PLC0415

        args = self.args
        qwen_family.file_table.cache_clear()
        env = os.environ | self.test_env
        flash = env.get("FLASH_MODEL") or env.get("CHECK_MODEL")
        if not flash and self.qwen4:
            raise Stop("set FLASH_MODEL or CHECK_MODEL to the Flash-Next shard for qgemm_test")
        shared = Path(flash or args.model).absolute()
        _model("FLASH_MODEL (CHECK_MODEL)", shared, "flash-next", digests)
        self.test_env["FLASH_MODEL"] = str(shared)
        self.test_env["FLASH_REF_DIR"] = str(self.ref_dir)
        directory = Path(env.get("FLASH_MODEL_DIR", shared.parent)).resolve()
        self.test_env["FLASH_MODEL_DIR"] = str(directory)
        if not self.qwen4:
            for kind in ("dflash", "mtp"):
                key = f"FLASH_{kind.upper()}_DIR"
                draft = Path(env.get(key, directory / kind)).resolve()
                _drafter(key, draft, args.test_profile, digests, kind)
                self.test_env[key] = str(draft)
            projector = directory / "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
            _file("encoder projector", projector)
            _verify_model_file(projector, FLASH_CPU_PROJECTOR, digests)
        if self.qwen4:
            _model("QWEN4_35B_GGUF", args.model, "qwen4", digests)
            for kind in ("dflash", "mtp"):
                key = f"QWEN4_{kind.upper()}_DIR"
                if not env.get(key):
                    raise Stop(f"missing {key}")
                directory = Path(env[key]).resolve()
                _drafter(key, directory, args.test_profile, digests, kind)
                self.test_env[key] = str(directory)

    def _served_inputs(self, digests: fixtures.Digests, listed: set[Path]) -> None:
        from engine import process  # noqa: PLC0415
        from engine.models import qwen_family  # noqa: PLC0415

        args = self.args
        _model("--model", args.model, args.test_profile, digests)
        try:
            engine = process.parse_args(["--model", str(args.model), *args.engine_arg])
        except SystemExit as exc:
            raise Stop("invalid engine arguments") from exc
        if engine.model != args.model:
            raise Stop(f"engine --model {engine.model} differs from --model {args.model}")
        self._requested = "off" if engine.no_draft else str(engine.draft_dir or "auto")
        draft: Path | None = None
        if engine.backend == "native" and not engine.no_draft:
            draft = engine.draft_dir or qwen_family.draft_dir(engine.model, engine.table_cache)
        for tree in {self.a, self.b}:
            path = tree / draft if draft is not None else None
            if path is None:
                kind = "off"
            elif path.is_file():
                try:
                    qwen_family.read_draft_shapes(path, engine.model, engine.table_cache)
                    shards = qwen_family.file_table(path, engine.table_cache).shard_paths
                    pins = _draft_pins(args.test_profile, "gguf")
                    for shard in shards:
                        if shard.name not in pins:
                            raise Stop(f"--draft-dir: unpinned MTP GGUF shard: {shard}")
                        _verify_model_file(shard, pins[shard.name], digests)
                except (OSError, ValueError) as exc:
                    raise Stop(f"--draft-dir: {path}: {exc}") from exc
                kind = "mtp"
            else:
                kind = _drafter("--draft-dir", path, args.test_profile, digests)
            self._configured[tree] = {
                "configured_drafter": kind,
                "configured_draft_path": str(path.resolve()) if path else None,
                "configuration_source": "served preflight",
            }

        claim = {"prompt": "long", "near-full": "long-two"}.get(args.claim)
        pins = {p: (size, h) for s, (p, size, h) in LONG_FILES.items() if s == claim or not self.skip.get(s)}
        fixtures.verify(self.ref_dir, digests, pins=pins)
        if self.qwen4:
            projector = args.model.parent / "mmproj-BF16.gguf"
            vision = self.b / "reference/qwen4/vision"
        else:
            directory = Path(self.test_env["FLASH_MODEL_DIR"])
            projector = directory / "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
            vision = self.ref_dir / "vision"
        _file("encoder projector", projector)
        if not os.access(projector, os.R_OK):
            raise Stop(f"cannot read encoder projector: {projector}")
        directories = {path.parent.resolve() for path in listed if path.suffix == ".emb"}
        if len(directories) > 1:
            raise Stop("select encoder answers in one directory with --fixture-case")
        vision = next(iter(directories), vision.resolve())
        if not vision.is_dir():
            raise Stop(f"missing encoder reference directory: {vision}")
        pins = QWEN4_VISION if self.qwen4 else FLASH_VISION
        if self.qwen4:
            _verify_model_file(projector, QWEN4_CPU_PROJECTOR, digests)
        if engine.backend == "native" and not engine.no_vision:
            served = engine.vision or qwen_family.vision_file(engine.model)
            if served is not None:
                pin = QWEN4_CPU_PROJECTOR if self.qwen4 else FLASH_CPU_PROJECTOR
                for path in {self.a / served, self.b / served}:
                    _verify_model_file(path, pin, digests)
        listed |= fixtures.verify(vision, digests, pins=pins)
        # Match directory aliases, but keep a distinct name for an unlisted symlink to a listed answer.
        listed = {path.parent.resolve() / path.name for path in listed}
        for path in vision.iterdir():
            if path.name.endswith(".emb") and path not in listed:
                raise Stop(f"unlisted encoder reference: {path}")
        self.encoder_cases = sorted(path.stem for path in listed if path.parent == vision and path.suffix == ".emb")
        self.test_env["ENGINE_ENCODER_REF_DIR"] = str(vision)

    def fingerprint(self) -> Rec:
        info = {x.split(":")[0]: int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()}
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        host: Rec = {
            "mem_avail_gib": round(info["MemAvailable"] / (1 << 20), 1),
            "swap_used_gib": round((info["SwapTotal"] - info["SwapFree"]) / (1 << 20), 1),
            "cpu_busy": cpu_busy(5),
            "governor": gov.read_text().strip() if gov.exists() else "",
        }
        if self.args.vram_cmd:
            out = subprocess.run([self.args.vram_cmd], check=False, capture_output=True, text=True, timeout=60)
            for m in re.finditer(r"card (\d+): ([\d.]+) GiB free", out.stdout):
                host[f"card{m[1]}_free_gib"] = float(m[2])
        say(f"host: {host}")
        return host

    def load_base(self) -> list[Run]:
        """Main's stored runs at this commit, when the host has not moved since; otherwise none."""
        if not self.store or not self.store.is_file():
            return []
        rec: Rec = json.loads(self.store.read_text())
        if rec["key"] != self.key:
            say("main's stored runs were taken with other inputs: not used")
            return []
        if moved := drift(rec["host"], self.host):
            say(f"main's stored runs not used, the host has moved: {'; '.join(moved)}")
            return []
        say(f"main's stored runs from {rec['made']} stand for main")
        return [Run.from_stored(r) for r in rec["runs"]]

    def save_base(self, runs: Sequence[Run]) -> None:
        """Adds main's runs that passed to the store. Runs taken on a moved host replace the stored ones."""
        if not self.store or (self.pieces and self.pieces.replaying):
            return
        new = [r for r in runs if r.arm == "A" and not r.failures]
        self.base += [r for r in new if r not in self.base]
        rec = {"key": self.key, "host": self.host, "made": self.started, "runs": [r.stored() for r in self.base]}
        self.store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        tmp.replace(self.store)

    def write(self, rec: Rec) -> None:
        with (self.out / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def tree(self, arm: str) -> Path:
        return self.a if arm == "A" else self.b

    def _gpu_env(self, *, one_card: bool = False) -> dict[str, str]:
        if os.environ.get("ZE_AFFINITY_MASK") != self.mask:
            raise Blocked("ZE_AFFINITY_MASK changed during the check")
        env = os.environ | {"ENGINE_EXPECT_GPUS": str(1 if one_card else self.devices)}
        if one_card and self._one_card_mask is not None:
            root = self._one_card_mask
            if not re.fullmatch(r"0|[1-9][0-9]*", root):
                raise Blocked("invalid one-card root")
            if self.mask is not None and self.mask.split(",").count(root) != 1:
                raise Blocked("one-card affinity is outside the admitted mask or ambiguous")
            env["ZE_AFFINITY_MASK"] = root
        elif one_card and self.devices > 1:
            first = "0" if self.mask is None else self.mask.split(",")[0]
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", first):
                raise Blocked("cannot narrow ZE_AFFINITY_MASK for one-card")
            env["ZE_AFFINITY_MASK"] = first
        return env

    def ctest(self, name: str, args: Sequence[str], *, extra_env: dict[str, str] | None = None) -> str:
        env = self._gpu_env() | self.test_env | (extra_env or {})
        row = check_ctest.run(self.b / "build", self.out, self.args.test_profile, name, args, env=env)
        line = row["summary"]
        verdict = row["verdict"]
        if name == "edges" and row["returncode"] is not None:
            test = "qwen4_encoder_test" if self.qwen4 else "encoder_test"
            output = row["results"][test].pop("output", "")
            evidence = check_ctest.encoder(self.args.test_profile, self.encoder_cases, output)
            self.write(evidence)
            line += f"; {evidence['summary']}"
            if verdict == "pass" or evidence["verdict"] == "fail":
                verdict = evidence["verdict"]
        self.write(row)
        say(f"  {line}")
        self.write({"step": name, "rc": row["returncode"], "summary": line})
        if verdict == "blocked":
            raise Blocked(line)
        if verdict == "fail":
            raise Stop(line)
        return line

    def command(self, arm: str, config: str) -> list[str]:
        """Return fresh server arguments for arm A or B. Unknown configurations raise KeyError."""
        return server_command(self.tree(arm), self.args.model, self.args.port, config, self.engine_args)

    def for_attempt(
        self,
        out: Path,
        plan_id: str,
        attempt: int,
        block: int | None,
        *,
        seed: Path | None = None,
        seed_files: dict[str, str] | None = None,
        one_card_mask: str | None = None,
    ) -> Check:
        """Bind one round to an admitted directory, frozen digest and one-based attempt and block.
        Pass None to number standalone blocks within the attempt. Copy mutable `seed` files and link keyed draft experts
        per leg. Without a seed the server runs with caching disabled. One-card rounds receive the root
        mask bound during admission; other checks keep the ordinary first-mask-entry behaviour.
        Keep shared preflight inputs fixed through the round.
        """
        runner = copy.copy(self)
        runner.out = out
        runner._plan_id = plan_id
        runner._attempt = attempt
        runner._blocks = itertools.count(1) if block is None else iter((block,))
        runner._sequence = itertools.count()
        runner.runs = []
        runner.decisions = []
        runner._seed = seed
        runner._seed_files = dict(seed_files or {})
        runner._one_card_mask = one_card_mask
        return runner

    def _leg_cache(self, run: Run) -> Path | None:
        # Only a verification attempt owns a cache. Ordinary checks inherit the server's cache settings.
        if self._seed_files is None or self._seed is None:
            return None
        root = self.out.parent if self.pieces else self.out
        cache = root / f"cache-{self._attempt}-{run.n:02d}-{run.arm}-{run.config}"
        cache.mkdir(mode=0o700)
        for relative in self._seed_files:
            source = self._seed / relative
            destination = cache / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if draft_cache(relative):
                destination.symlink_to(source)
            else:
                shutil.copyfile(source, destination)
        return cache

    def served(
        self,
        arm: str,
        config: str,
        scenarios: Sequence[str],
        *,
        block: int | None = None,
        leg: int = 1,
        retry: bool = False,
        baseline: Run | None = None,
    ) -> Run:
        """Run a fresh server. Round supplies both ABBA indices, the first A for B and retry on a replacement."""
        require_free_port(self.args.port)
        run = Run(len(self.runs) + 1, arm, config, tuple(scenarios), start=utc())
        self.runs.append(run)
        block_id = next(self._blocks) if block is None else block

        def emit(kind: vm.Kind, scenario: str, payload: Rec) -> None:
            seq = next(self._sequence)
            stream = kind in ("request", "warm-up")
            event = vm.Event(
                version=1,
                kind=kind,
                plan_id=self._plan_id,
                attempt=self._attempt,
                block=block_id,
                leg=leg,
                arm=arm,
                config=config,
                scenario=scenario,
                sequence=seq,
                utc=datetime.now(UTC).isoformat(),
                monotonic_ns=time.monotonic_ns(),
                request_instance=f"{run.n}:{seq}" if stream else None,
                mode=payload.get("mode") if stream else None,
                payload={"run": run.n, **payload},
            )
            path = self.out / "events.jsonl"
            with _private_output(path, append=True) as events:
                events.write((event.to_json() + "\n").encode())

        tree = self.tree(arm)
        cache = self._leg_cache(run)
        extra = CONFIGS[config][1]
        env = (
            self._gpu_env(one_card=config == "one-card")
            | extra
            | {"ENGINE_LIBRARY": str(tree / "build/core/libengine.so"), "C0VEN_TOKEN_TIMING": "1"}
        )
        seed_before: Rec = {}
        if self._seed_files is not None:
            if cache is not None:
                env["ENGINE_CACHE_DIR"] = str(cache)
            else:
                env.pop("ENGINE_CACHE_DIR", None)
                env.pop("ENGINE_MTP_CACHE_DIR", None)
            initial = _files(cache, experts_from=self._seed) if cache is not None else {}
            if initial != self._seed_files:
                raise Blocked("seed changed")
            seed_before["seed_before"] = _files_digest(initial)
        cmd = self.command(arm, config)
        log = self.out / f"server-{self._attempt}-{run.n:02d}-{arm}-{config}.log"
        emit(
            "start",
            "server",
            {
                "command": cmd,
                "log": log.name,
                "scenarios": list(scenarios),
                "requested_drafter": self._requested,
                "affinity_mask": env.get("ZE_AFFINITY_MASK", "unset"),
                **seed_before,
                **({"build_s": self.build_seconds[arm]} if arm in self.build_seconds else {}),
                **self._configured.get(tree, {}),
                "host": self.host,
            },
        )
        say(f"run {run.n}: {arm} {config}: {', '.join(scenarios)}")
        swap0 = self._pages_out()
        low = [self._available_gib()]
        done = threading.Event()
        with _private_output(log, append=False) as f:
            # A separate supervisor stops the server tree even if only the worker is killed.
            try:
                proc = check_child.launch(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=tree)
            except OSError as exc:
                emit("failure", "server", {"error": str(exc)})
                raise

        def watch() -> None:
            # Below the floor the server is stopped and the run fails, so the check reports it and goes on.
            while not done.wait(1):
                low[0] = min(low[0], self._available_gib())
                if low[0] < self.args.mem_floor:
                    run.failures.append(f"MemAvailable {low[0]:.1f} GiB, under {self.args.mem_floor} GiB")
                    proc.terminate()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()

        def save_metrics(name: str, before: Rec, after: Rec) -> None:
            path = self.out / f"metrics-{run.n:02d}-{name}.json"
            with _private_output(path, append=False) as stream:
                stream.write((json.dumps({"before": before, "after": after}) + "\n").encode())

        client = Client(self.args.port, run, self.write, emit, save_metrics)
        loaded: Rec = {}
        initial_engine: Rec = {}
        active = "server"
        t0 = time.monotonic()
        try:
            while client_ready(client, proc) is False:
                if time.monotonic() - t0 > 1500:
                    run.failures.append("not ready after 1,500 s")
                    break
                time.sleep(1)
            if proc.poll() is None and not run.failures:
                run.load_s = time.monotonic() - t0
                say(f"  loaded in {run.load_s:.1f} s")
                try:
                    status, metrics = client.get("/metrics")
                    cards = metrics["engine"]["cards"] if status == 200 else None
                except PortBusy:
                    raise
                except (OSError, http.client.HTTPException, KeyError, TypeError) as exc:
                    raise Blocked(f"cannot verify server card count: {exc}") from exc
                expected = "0" if self.mock_backend else env["ENGINE_EXPECT_GPUS"]
                self.write(
                    {
                        "note": "cards",
                        "event": "cards",
                        "v": 1,
                        "run": run.n,
                        "expected_cards": int(expected),
                        "cards": cards,
                    }
                )
                if str(cards) != expected:
                    raise Blocked(f"server expected {expected} cards, observed {cards}")
                loaded = {"engine": metrics["engine"]}
                initial_engine = metrics.get("engine") if isinstance(metrics.get("engine"), dict) else {}
                active = "warm-up"
                client.send("warm-up", "alone", "warm-up", warmup_body())
                client.flush()
                for s in scenarios:
                    if run.failures:
                        break
                    active = s
                    run_scenario(s, client, self.messages, self.ref_dir, limit=self.quick_limit)
            elif proc.poll() is not None and not run.failures:
                require_free_port(self.args.port)
                run.failures.append(f"server exited with {proc.returncode} while loading")
        except Exception as exc:
            emit("failure", active, {"error": str(exc)})
            raise
        finally:
            last_engine = client.last_raw.get("engine") if isinstance(client.last_raw, dict) else None
            if not isinstance(last_engine, dict):
                last_engine = initial_engine
            host_path = self.out / f"host-{run.n:02d}.json"
            with _private_output(host_path, append=False) as stream:
                stream.write(
                    (
                        json.dumps(
                            {
                                **({"backend": "mock"} if self.mock_backend else {}),
                                "requested": "auto",
                                "requested_count": int(env["ENGINE_EXPECT_GPUS"]),
                                "affinity_mask": self.mask,
                                "before": initial_engine,
                                "after": last_engine,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    ).encode()
                )
            done.set()
            watcher.join()
            stop_tree(proc)
            if low[0] < self.args.mem_floor:
                emit("guard", active, {"mem_low_gib": low[0], "floor_gib": self.args.mem_floor})
        server_log = log.read_text(errors="replace")
        errors = [x for x in server_log.splitlines() if ERROR.search(x)]
        if errors:
            run.failures.append(f"{len(errors)} error lines in {log.name}, first: {errors[0][:160]}")
        run.swapped_pages = self._pages_out() - swap0
        run.discarded = retry_fixed(run, baseline, retry=retry)
        run.mem_low_gib = low[0]
        if run.failures:
            emit("failure", active, {"failures": run.failures})
        seed_after: Rec = {}
        if self._seed_files is not None:
            final = _files(cache, experts_from=self._seed) if cache is not None else {}
            seed_after["seed_after"] = _files_digest(final)
        drafting = _runtime_drafting(server_log)
        run.drafter = "off" if self.mock_backend else drafting["actual_drafter"]
        run.configured = "off" if self.mock_backend else self._configured.get(tree, {}).get("configured_drafter")
        emit(
            "end",
            "server",
            {
                **loaded,
                **drafting,
                "load_s": run.load_s or None,
                "mem_low_gib": run.mem_low_gib,
                "swapped_pages": run.swapped_pages,
                "discarded": run.discarded,
                **seed_after,
                "failures": run.failures,
            },
        )
        self.write(
            {
                "run": run.n,
                "arm": arm,
                "config": config,
                "scenario": "end",
                "discarded": run.discarded,
                "start": run.start,
                "load_s": run.load_s,
                "swapped_pages": run.swapped_pages,
                "mem_low_gib": run.mem_low_gib,
                "failures": run.failures,
            }
        )
        say(
            f"  swapped out {run.swapped_pages} pages, MemAvailable low {run.mem_low_gib:.1f} GiB"
            + (f"; FAIL {'; '.join(run.failures)}" if run.failures else "")
        )
        if self.pieces and low[0] < self.args.mem_floor:
            raise Blocked(f"MemAvailable {low[0]:.1f} GiB, under {self.args.mem_floor} GiB")
        if not self.pieces:
            self.summary()
        time.sleep(self.args.pause)
        return run

    def round(
        self,
        config: str,
        scenarios: Sequence[str],
        *,
        after_leg: Callable[[Run], None] | None = None,
    ) -> list[Run]:
        """Run a fresh ABBA round, checking guards and run failures after each settled leg."""
        out: list[Run] = []
        block = next(self._blocks)
        retry = False
        while len(out) < 4:
            leg, arm = len(out) + 1, "ABBA"[len(out)]
            if config == "fixed":
                run = self.served(
                    arm, config, scenarios, block=block, leg=leg, retry=retry, baseline=out[0] if arm == "B" else None
                )
            else:
                run = self.served(arm, config, scenarios, block=block, leg=leg)
            if after_leg:
                after_leg(run)
            if arm == "B":
                a = out[0]
                bad = run.failures + (against_a(a, run) if not a.failures else [])
                if bad:
                    raise CandidateStop(f"run {run.n} (B): {'; '.join(bad)}")
            elif run.failures:
                raise BaselineStop(f"run {run.n} (A, main): {'; '.join(run.failures)}")
            retry = run.discarded
            if retry:
                say(f"  host swapped during run {run.n}; retry leg {leg} once")
            else:
                out.append(run)
        return out

    def gpu_suite(self, name: str) -> str:
        """Run one required CTest suite. Return its summary or raise Stop on failure, ValueError for other names."""
        if name == "gpu":
            args = ["-R", QWEN4_GPU_TESTS] if self.qwen4 else ["-E", NON_FLASH_GPU_TESTS]
            return self.ctest("gpu", ["-L", "gpu", *args])
        if self.qwen4 and name == "matvec":
            # The other shared tests keep their fixtures; matvec can read rows from the Qwen4 shard.
            return self.ctest(
                "matvec", ["-L", "gpu", "-R", "^matvec_test$"], extra_env={"FLASH_MODEL": str(self.args.model)}
            )
        raise ValueError(f"unknown GPU suite: {name}")

    def step2(self) -> Step:
        gpu = self._piece("gpu", lambda: self.gpu_suite("gpu"))
        if self.qwen4:
            matvec = self._piece("matvec", lambda: self.gpu_suite("matvec"))
            return Step(
                "2. GPU tests", "Qwen4 and shared GPU tests; matvec with Qwen4 rows", f"{gpu}; matvec: {matvec}"
            )
        return Step(
            "2. GPU tests",
            f"`ctest -L gpu -E '{NON_FLASH_GPU_TESTS}'`",
            gpu,
        )

    def b_against(self, run: Run, stored: Sequence[Run]) -> Run:
        """A B run measured against main's stored runs: it fails as it would against the best of them."""
        bad = run.failures or min((against_a(a, run) for a in stored), key=len)
        if bad:
            raise Stop(f"run {run.n} (B): {'; '.join(bad)}")
        return run

    def _first_quick(self) -> list[Run]:
        # The host is read here, after the GPU tests and with no server up, so the check's own work does not count.
        self.host = self.fingerprint()
        self.base = self.load_base()
        if (
            self.impact in verify_judge.UNCHANGED
            and not self.args.claim
            and (
                stored := [
                    r
                    for r in self.base
                    if r.scenarios == QUICK
                    and r.drafter
                    and r.drafter == r.configured
                    and r.drafter == self._configured.get(self.a, {}).get("configured_drafter")
                ]
            )
        ):
            return [self.b_against(self.served("B", "deployed", QUICK), stored) for _ in range(2)]
        return self.round("deployed", QUICK)

    def _decide(self, name: str, runs: list[Run], claim: str | None) -> verify_judge.Decision:
        history = self.base.copy()

        def review() -> verify_judge.Decision:
            return verify_judge.judge(
                runs, self.impact, claim=claim, gain=self.args.min_gain, margin=self.args.margin, stored=history
            )

        decision = review()
        if decision.repeat:
            self.decisions.append(decision)
            runs.extend(self._piece(f"{name}-2", lambda: self.round(runs[0].config, runs[0].scenarios)))
            self.decisions.pop()
            decision = review()
        self.decisions.append(decision)
        if name != "quick-fixed":
            self.save_base(runs)
        if decision.code == 1:
            raise Regression(f"{name}: {decision.regression}, benefit {decision.benefit}; review the group in pr.md")
        return decision

    def step3(self) -> tuple[Step, list[Run]]:
        runs = self._piece("quick", self._first_quick)
        if runs[0].arm == "B":
            if any(not r.drafter or r.drafter != r.configured for r in runs):
                raise Stop("quick: missing or different drafter")
            self.decisions.append(verify_judge.Decision(QUICK, self.impact, 0, regression="not compared"))
            return Step("3. Quick round", "B B, deployed: short, four, mixed; stored main", "pass"), []
        decision = self._decide("quick", runs, "decode" if self.args.claim == "decode" else None)
        rounds = "1 ABBA round" if len(runs) == 4 else f"{len(runs) // 4} ABBA rounds"
        return Step(
            "3. Quick round",
            f"{rounds}, deployed: short, four, mixed",
            decision.regression if decision.code else "pass",
        ), runs

    def step4(self, quick: list[Run]) -> Iterator[Step]:
        claim = self.args.claim
        if claim == "decode":
            deployed = next(d for d in self.decisions if d.cases == QUICK)
            yield Step("4. Claim", f"decode, {len(quick) // 4} quick rounds", deployed.benefit)
        elif claim in ("prompt", "near-full"):
            yield Step("4. Claim", claim, self._boundary(claim).benefit)
        if self.args.rounding:
            yield self._piece("kl", self.kl_ab)
            if claim == "prompt":
                yield self._piece("kl-prompt-512", lambda: self.kl_ab(prompt=512))

    def _boundary(self, name: str) -> verify_judge.Decision:
        config, case = ("one-slot", "long") if name == "prompt" else ("deployed", "long-two")
        runs = self._piece(name, lambda: self.round(config, [case]))
        return self._decide(name, runs, name if self.args.claim == name else None)

    def kl_ab(self, prompt: int = 0) -> Step:
        mode = f"prompt={prompt}" if prompt else "decode only"
        prefix = f"kl-prompt-{prompt}" if prompt else "kl"
        model_var = "QWEN4_35B_GGUF" if self.qwen4 else "FLASH_MODEL"
        env = self._gpu_env() | {model_var: str(self.args.model)}
        test = "qwen4_kl_test" if self.qwen4 else "kl_test"
        spec = check_cases.profile_for(self.args.test_profile)
        base = (self.b / "reference" if spec.bundled else self.ref_dir) / spec.kl_base
        root = self.out.parent if self.pieces else self.out
        dumps = {arm: root / f"{prefix}-{arm}.bin" for arm in "AB"}
        for arm, dump in dumps.items():
            say(f"{test} dump, {mode}, {arm}")
            log = self.out / f"{prefix}-{arm}.log"
            with log.open("wb") as f:
                cmd = [
                    str(self.tree(arm) / f"build/core/tests/{test}"),
                    str(self.b / "reference/kl-set.jsonl"),
                    str(base),
                    str(self.devices),
                    str(prompt),
                    str(dump),
                ]
                run = check_child.run if check_child.worker_lock.get() is not None else subprocess.run
                rc = run(
                    cmd, check=False, cwd=self.tree(arm) / "build", env=env, stdout=f, stderr=subprocess.STDOUT
                ).returncode
            if rc == 77:
                raise Blocked(f"{test} {mode} skipped on {arm} ({log})")
            if rc:
                raise Stop(f"{test} {mode} on {arm} rc {rc} ({log})")
            cards = check_ctest.kl_cards(log.read_text(errors="replace"))
            if cards != self.devices:
                raise Blocked(f"{test} on {arm}: expected {self.devices} cards, observed {cards} ({log})")
        out = subprocess.run(
            [str(self.b / f"build/core/tests/{test}"), "--ab", str(base), str(dumps["A"]), str(dumps["B"])],
            check=False,
            capture_output=True,
            text=True,
        )
        log = self.out / f"{prefix}-ab.log"
        log.write_text(out.stdout + out.stderr)
        last = (out.stdout.strip().splitlines() or [f"rc {out.returncode}"])[-1]
        say(f"  {mode}: {last}")
        if out.returncode:
            raise Stop(f"{test} --ab {mode}: {last} ({log})")
        return Step("4. Rounding", f"`{test} --ab` against main's dump, {mode}", last)

    def _edges(self) -> str:
        if self.qwen4:
            say("edges: qwen4_api_test, qwen4_encoder_test")
            return self.ctest("edges", ["-R", QWEN4_EDGE_TESTS])
        say("edges: api_test, vision_test, encoder_test")
        return self.ctest("edges", ["-R", EDGE_TESTS])

    def _edge(self, scenario: str, config: str) -> str:
        run = self.served("B", config, [scenario])
        if run.failures:
            raise Stop(f"{scenario}: {'; '.join(run.failures)}")
        return self.long_against_main(run) if scenario == "long" else f"{scenario} pass"

    def step5(self, ran: set[str]) -> Step:
        results = ["tests " + self._piece("edges", self._edges)]
        not_run: list[str] = []
        # One-card last: its load is the one most likely to take the host's memory.
        for scenario, config in (
            ("same-tokens", "same-tokens"),
            ("long", "one-slot"),
            ("long-two", "deployed"),
            ("one-card", "one-card"),
        ):
            if scenario in ran:
                continue
            why = self.skip.get(scenario)
            if why:
                not_run.append(f"{scenario} ({why})")
                say(f"edges: {scenario} not run: {why}")
                continue
            if scenario in self.paired:
                decision = self._boundary("prompt" if scenario == "long" else "near-full")
                results.append(f"{scenario}: {decision.regression}")
            else:
                results.append(self._piece(scenario, lambda s=scenario, c=config: self._edge(s, c)))
        verdict = "pass" + (f"; not run: {', '.join(not_run)}" if not_run else "")
        return Step("5. Edges", ", ".join(results), verdict)

    def long_against_main(self, b: Run) -> str:
        """Long's first token against main's: a stored run when B is not later than it, else a fresh A run."""
        late = b.first_token("long")
        if stored := [r.first_token("long") for r in self.base if "long" in r.scenarios]:
            if late <= max(stored) * (1 + LONG_SLOWER):
                return f"long pass, first token {late:.1f} s against main's stored {max(stored):.1f} s"
            say(f"long's first token {late:.1f} s, later than main's stored {max(stored):.1f} s: a fresh A run decides")
        a = self.served("A", "one-slot", ["long"])
        if a.failures:
            raise Stop(f"long on main: {'; '.join(a.failures)}")
        self.save_base([a])
        if late > a.first_token("long") * (1 + LONG_SLOWER):
            raise Stop(f"long: first token {late:.1f} s against main's {a.first_token('long'):.1f} s")
        return f"long pass, first token {late:.1f} s against main's {a.first_token('long'):.1f} s"

    def sequence(self) -> None:
        """Run the preflighted steps in order. A Stop or a suspended piece ends the sequence immediately."""
        self.steps.append(self.step2())
        if not self.args.no_served:
            step, quick = self.step3()
            self.steps.append(step)
            if why := self.skip.get("fixed"):
                self.steps.append(Step("3. Fixed work", "gpqa-1", f"not run: {why}"))
            else:
                fixed = self._piece("quick-fixed", lambda: self.round("fixed", ("fixed",)))
                verdict = self._decide("quick-fixed", fixed, None)
                status = verdict.regression if verdict.code else "pass"
                if verdict.differences:
                    status = "Baseline work varied" if "Baseline work varied" in verdict.notes else "Work changed"
                self.steps.append(Step("3. Fixed work", f"{verdict.rounds} ABBA round(s), gpqa-1", status))
            ran: set[str] = set()
            if self.args.claim or self.args.rounding:
                self.steps.extend(self.step4(quick))
                ran = {"prompt": {"long"}, "near-full": {"long-two"}}.get(self.args.claim or "", set())
            self.steps.append(self.step5(ran))
        not_run = any("not run" in s.verdict for s in self.steps)
        unresolved = any(d.code for d in self.decisions) or (self.args.claim and self.args.no_served)
        self.verdict = "needs a decision" if unresolved else "pass"
        if not_run or self.args.no_served:
            self.verdict += ", with edges not run"

    def _control(self, source: str) -> int:
        # Diagnostic only: no stored baseline, automatic repeat or release verdict.
        if any(self.out.iterdir()):
            raise Blocked("use an empty output directory for the control")
        try:
            pid, body = _control_request(source, self.b / "reference")
            _model("--model", self.args.model, self.args.test_profile, fixtures.Digests(self.args.identities))
        except (OSError, ValueError) as exc:
            raise Blocked(f"control preflight: {exc}") from exc
        self.messages[CONTROL] = {"id": pid, "body": body}
        self._plan_id = hashlib.sha256(self._plan_id.encode() + request_bytes(body)).hexdigest()
        self._requested = "off"
        self._configured = {tree: {"configured_drafter": "off"} for tree in (self.a, self.b)}
        self._seed_files = {}
        if self.args.preflight_only:
            say(f"control preflight passed: {pid}")
            return 0

        expected: Rec = {}

        def match(run: Run) -> None:
            if run.failures:
                return  # round reports the failed arm
            observed = _control_pattern(run)
            if not expected:
                expected.update(observed)
            elif observed != expected:
                changed = ", ".join(k for k in expected if expected[k] != observed[k])
                raise Blocked(f"run {run.n}, work changed: {changed}")

        self.verdict = f"diagnostic only: {pid}, running"
        runs = self.round("one-slot", (CONTROL,), after_leg=match)
        self.steps.extend(_control_times(runs))
        self.verdict = f"diagnostic only: {pid}, matching work"
        pages = [r.work[CONTROL]["deltas"].get("swapped_out_pages") for r in runs]
        if any(type(n) is not int or not 0 <= n < verify_judge.SWAP_RETRY for n in pages):
            self.verdict += "; timing inconclusive: host paging or missing readings"
            return verify_judge.NEEDS_DECISION
        return 0

    def main(self) -> int:
        say(f"check of {head(self.b)} against {head(self.a)}")
        if (source := getattr(self.args, "controlled_long", None)) is not None:
            try:
                status = self._control(source)
            except (Stop, PortBusy) as exc:
                say(f"control not compared: {exc}")
                if not self.runs:
                    return 1
                self.verdict = f"diagnostic only: not compared: {exc}"
                status = 1
            if not self.args.preflight_only:
                say(self.verdict)
                self.summary()
            return status
        try:
            try:
                self.preflight()
            except Stop as exc:
                raise Blocked(f"preflight: {exc}") from exc
            if self.args.preflight_only:
                say("preflight passed")
                return 0
            self.sequence()
        except (Blocked, PortBusy) as e:
            self.verdict = f"blocked: {e}"
        except Stop as e:
            self.verdict = f"fail: {e}"
        say(self.verdict)
        self.summary()
        if not self.args.preflight_only:
            from tools import verify_report  # noqa: PLC0415

            verify_report.write_check(self)
        if self.verdict.startswith("needs a decision"):
            return verify_judge.NEEDS_DECISION
        return 0 if self.verdict.startswith("pass") else 1

    def summary(self) -> None:
        """summary.md: the tables a record and a pull request take, rewritten after every run."""
        lines = [
            f"# Check of `{head(self.b)}` against `{head(self.a)}`: {self.verdict.split(':')[0]}",
            "",
            f"{self.started} to {utc()}. Verdict: **{self.verdict}**.",
            "",
            "| Metric | A median (range) | B median (range) |"
            if getattr(self.args, "controlled_long", None) is not None
            else "| Step | What ran | Verdict |",
            "| --- | --- | --- |",
        ]
        for step in self.steps:
            ran = step.ran.replace("|", r"\|")
            lines.append(f"| {step.name} | {ran} | {step.verdict} |")
        lines += [
            "",
            "| Run | Arm | Config | Start (UTC) | Scenario | Time, s | First token, s | Decode, tokens/s | "
            "Swapped pages | Failures |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.runs:
            for s in r.scenarios:
                if not r.ran(s):
                    lines.append(
                        f"| {r.n} | {r.arm} | {r.config} | {r.start} | {s} | | | | {r.swapped_pages} | "
                        f"{'; '.join(r.failures)} |"
                    )
                    continue
                rate = r.decode(s)
                decode = f"{rate:.1f}" if rate is not None else "-"
                lines.append(
                    f"| {r.n} | {r.arm} | {r.config} | {r.start} | {s} | {r.seconds(s):.2f} | "
                    f"{r.first_token(s):.2f} | {decode} | {r.swapped_pages} | "
                    f"{'; '.join(r.failures)} |"
                )
        lines += ["", "Time is the scenario's slowest request, first token its latest, decode its requests' mean."]
        if self.mock_backend:
            lines.insert(0, "**Mock run. No hardware results.**\n")
        (self.out / "summary.md").write_text("\n".join(lines) + "\n")


def client_ready(client: Client, proc: subprocess.Popen[bytes]) -> bool | None:
    """True once /health answers 200; None when the server has exited; False while it loads."""
    if proc.poll() is not None or client.run.failures:
        return None
    client.supervisor = proc.pid
    try:
        return client.get("/health", 5)[0] == 200
    except PortBusy:
        raise
    except OSError:
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--a", type=Path, required=True, help="main's checkout, built, the A arm")
    p.add_argument(
        "--devices",
        type=int,
        choices=(1, 2),
        default=2,
        help="required visible GPU count (default: 2); select devices with ZE_AFFINITY_MASK",
    )
    p.add_argument("--model", type=Path, help="the first shard (defaults to the profile's model variable)")
    p.add_argument(
        "--controlled-long",
        metavar="REQUESTS_OR_255K",
        help="only one no-draft ABBA diagnostic: restored requests.jsonl or the literal long-255k",
    )
    p.add_argument("--preflight-only", action="store_true", help="check inputs without running tests or servers")
    p.add_argument("--fixture-manifest", type=Path, help="trusted cases for this check")
    p.add_argument("--fixture-root", type=Path, help="bundle root (defaults to FLASH_REF_DIR)")
    p.add_argument("--fixture-case", action="append", help="case to verify; repeat for more (default: all)")
    p.add_argument("--identities", type=Path, help="trusted cache from tools.check_fetch or tools.fixtures verify")
    p.add_argument("--out", type=Path, required=True, help="directory for results.jsonl, summary.md and the logs")
    p.add_argument(
        "--test-profile", choices=tuple(check_cases.PROFILES), default="flash-next", help="which model tests to run"
    )
    p.add_argument("--qwen4-dflash-dir", type=Path, help="DFlash directory for Qwen4 CTests (QWEN4_DFLASH_DIR)")
    p.add_argument("--qwen4-mtp-dir", type=Path, help="flat MTP directory for Qwen4 CTests (QWEN4_MTP_DIR)")
    p.add_argument("--engine-arg", action="append", default=[], help="engine flag for both arms; use --engine-arg=FLAG")
    p.add_argument("--claim", choices=("decode", "prompt", "near-full"), help="the speed-up the change claims")
    p.add_argument("--min-gain", type=float, default=0, help="minimum useful improvement, percent")
    p.add_argument("--margin", type=float, default=verify_judge.DEFAULT_MARGIN, help="material group loss, percent")
    p.add_argument("--rounding", action="store_true", help="the change moves rounding: add kl_test --ab")
    p.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="EDGE=REASON",
        help="leave out fixed work or an edge case and say why; the verdict says it did not run",
    )
    p.add_argument("--no-served", action="store_true", help="step 2 only")
    p.add_argument("--baselines", type=Path, help="directory of main's stored runs, one file per main commit")
    p.add_argument("--baseline-key", default="", help="more inputs the stored runs depend on, such as the image id")
    p.add_argument("--vram-cmd", help="a command that prints `card N: X GiB free` lines, for the host's state")
    p.add_argument("--port", type=int, default=8455)
    p.add_argument("--pause", type=float, default=10, help="seconds between runs, for the cards to settle")
    p.add_argument("--mem-floor", type=float, default=22, help="GiB of MemAvailable under which a run is stopped")
    a = p.parse_args()
    if a.controlled_long is not None:
        if a.claim or a.rounding or a.skip or a.no_served or a.baselines or a.engine_arg or a.fixture_manifest:
            p.error("--controlled-long is a standalone diagnostic with fixed engine flags")
        a.engine_arg = ["--no-draft", "--fixed-work", "--deterministic", "--checkpoints=0", "--no-vision"]
    if not 0 <= a.min_gain < 100 or (a.min_gain and not a.claim):
        p.error("--min-gain needs a claim and a percentage from 0 to below 100")
    if not 0 < a.margin < 100:
        p.error("--margin must be between 0 and 100 percent")
    if (a.fixture_root or a.fixture_case) and not a.fixture_manifest:
        p.error("--fixture-manifest is needed for bundle options")
    if a.model is None:
        key = "QWEN4_35B_GGUF" if a.test_profile == "qwen4" else "FLASH_MODEL"
        model = os.environ.get(key) or (os.environ.get("CHECK_MODEL") if key == "FLASH_MODEL" else None)
        if not model:
            p.error(f"--model or {key} is needed")
        a.model = Path(model)
    # Snapshots name the other shards and locate the drafter relative to the link, not its blob.
    a.model = a.model.absolute()
    if a.test_profile == "qwen4":
        for name in ("qwen4_dflash_dir", "qwen4_mtp_dir"):
            if (path := getattr(a, name)) is not None:
                setattr(a, name, path.resolve())
    # The standalone entry point also runs under an isolated system Python. Only the GGUF checks need the venv.
    if __name__ == "__main__":
        venv = Path(__file__).resolve().parents[1] / ".venv"
        python = venv / "bin/python"
        if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
            os.execv(python, [str(python), "-I", __file__, *sys.argv[1:]])
        if sys.version_info < (3, 14):
            p.error("GGUF preflight needs Python 3.14 and the project dependencies; run uv sync --locked")
    raise SystemExit(Check(a).main())


if __name__ == "__main__":
    main()

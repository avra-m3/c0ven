"""Describe a replay example without assigning a performance verdict to it."""

from itertools import pairwise
from statistics import mean

from tools.workloads.extract import Row


def review(events: list[Row]) -> Row:
    """Summarize ordered starts, ends (ms), session IDs and histories. Keep unknown checks and rates separate.

    Each event has messages, session, start_ms, end_ms and class. Optional fields are expected_call and
    observed_call (normalized name and arguments), reused_tokens, and rates a and b in tokens per second.
    """
    histories = [e["messages"] for e in events]
    nested = all(len(a) < len(b) and b[: len(a)] == a for a, b in pairwise(histories))
    sessions = len({e["session"] for e in events})
    shape = "mixed"
    if len(events) > 1 and max(e["start_ms"] for e in events) < min(e["end_ms"] for e in events):
        if nested:
            shape = "concurrent snapshots"
        elif sessions == len(events):
            shape = "concurrent sessions"
    elif (
        sessions == 1 and len(events) > 1 and nested and all(a["end_ms"] <= b["start_ms"] for a, b in pairwise(events))
    ):
        shape = "sequential session"
    checks: list[Row] = []
    seen: set[str] = set()
    for e in events:
        call = e.get("expected_call")
        reuse = e.get("reused_tokens")
        checks.append(
            {
                "call_ok": None if call is None or "observed_call" not in e else e["observed_call"] == call,
                "followup_hit": None if e["session"] not in seen or reuse is None else reuse > 0,
            }
        )
        seen.add(e["session"])
    changes: Row = {}
    for kind in sorted({e["class"] for e in events}):
        group = [e for e in events if e["class"] == kind]
        changes[kind] = (
            mean(e["b"] - e["a"] for e in group)
            if all(e.get("a") is not None and e.get("b") is not None for e in group)
            else None
        )
    return {"shape": shape, "sessions": sessions, "checks": checks, "rate_delta_tok_s": changes}

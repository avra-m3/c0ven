"""Replay coding histories: fixed-history timing and closed-loop tool tasks.

The state machine owns ordering, preserved sampling, timing separation and tool-call checks. A caller supplies
the stream sender, so the same code runs offline against fake streams and online against a server.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from tools.workloads.oracle import Call, Fixture, check_call, parse_call, replay

type Row = dict[str, Any]
type Status = Literal["completed", "passed", "incorrect", "unsupported", "truncated", "error"]
type Mode = Literal["fixed-history", "closed-loop"]


@dataclass(frozen=True)
class Reply:
    """One streamed reply: delta objects, finish reason, usage and optional source timings in ns."""

    chunks: tuple[Row, ...] = ()
    finish: str | None = None
    usage: Row | None = None
    ttft_ns: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class Assistant:
    """Normalized assistant output assembled from streamed deltas."""

    content: str = ""
    reasoning: str = ""
    calls: tuple[Call, ...] = ()

    def message(self) -> Row:
        out: Row = {"role": "assistant", "content": self.content}
        if self.reasoning:
            out["reasoning_content"] = self.reasoning
        if self.calls:
            out["tool_calls"] = [
                {"function": {"name": call.name, "arguments": json.dumps(call.arguments, sort_keys=True)}}
                for call in self.calls
            ]
        return out


@dataclass(frozen=True)
class TurnRecord:
    """One request's measured timing, usage and observed prefix continuity."""

    index: int
    cold: bool | None
    engine_ns: int | None
    ttft_ns: int | None
    decode_tps: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    injected_wait_ns: int
    finish: str | None
    prefix_break: bool | None
    assistant: Assistant
    error: str | None = None


@dataclass(frozen=True)
class Replay:
    """Ordered turn records and the outcome of one fixed-history or closed-loop replay."""

    mode: Mode
    status: Status
    reason: str | None
    turns: tuple[TurnRecord, ...]

    @property
    def cold(self) -> tuple[TurnRecord, ...]:
        """Turns observed with no cached prompt tokens."""
        return tuple(turn for turn in self.turns if turn.cold is True)

    @property
    def follow_ups(self) -> tuple[TurnRecord, ...]:
        """Turns observed with reused prompt tokens."""
        return tuple(turn for turn in self.turns if turn.cold is False)

    @property
    def unknown_cache(self) -> tuple[TurnRecord, ...]:
        """Turns whose cached token count was unavailable, so cold or follow-up stays unknown."""
        return tuple(turn for turn in self.turns if turn.cold is None)

    @property
    def injected_wait_ns(self) -> int:
        """Total injected delay or tool wait, kept separate from engine response time."""
        return sum(turn.injected_wait_ns for turn in self.turns)

    @property
    def engine_ns(self) -> int | None:
        """Total engine response time, or None when any turn lacked a clock."""
        values = [turn.engine_ns for turn in self.turns]
        return None if any(value is None for value in values) else sum(cast(list[int], values))

    @property
    def prefix_breaks(self) -> tuple[int, ...]:
        """Indices where the generated answer did not match the recorded next history."""
        return tuple(turn.index for turn in self.turns if turn.prefix_break is True)


@dataclass(frozen=True)
class HistoryTurn:
    """One recorded fixed-history request body and the delay before sending it."""

    body: Row
    delay_s: float = 0.0


def _int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage(reply: Reply) -> tuple[int | None, int | None, int | None]:
    usage = reply.usage or {}
    prompt = _int(usage.get("prompt_tokens"))
    completion = _int(usage.get("completion_tokens"))
    details = usage.get("prompt_tokens_details")
    cached = _int(cast(Row, details).get("cached_tokens")) if isinstance(details, dict) else None
    if cached is not None and prompt is not None and cached > prompt:
        cached = None
    return prompt, completion, cached


def assemble_reply(reply: Reply) -> Assistant:
    """Normalize streamed deltas: content, reasoning and tool calls assembled by index."""
    content: list[str] = []
    reasoning: list[str] = []
    tool_deltas: list[Row] = []
    for chunk in reply.chunks:
        if isinstance(chunk.get("content"), str):
            content.append(cast(str, chunk["content"]))
        if isinstance(chunk.get("reasoning_content"), str):
            reasoning.append(cast(str, chunk["reasoning_content"]))
        raw = chunk.get("tool_calls")
        if isinstance(raw, list):
            tool_deltas.extend(cast(list[Row], raw))
    calls: list[Call] = []
    if tool_deltas:
        # Assemble deltas without running any tool; malformed arguments raise ValueError to the caller.
        from tools.workloads.oracle import assemble  # noqa: PLC0415

        assembled: list[Call] = assemble([{"tool_calls": tool_deltas}])
        calls = assembled
    return Assistant("".join(content), "".join(reasoning), tuple(calls))


def _assistant_key(message: Row) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    content = message.get("content")
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    raw_calls = message.get("tool_calls")
    calls: list[object] = cast(list[object], raw_calls) if isinstance(raw_calls, list) else []
    normalized: list[tuple[str, str]] = []
    for raw in calls:
        try:
            call = parse_call(raw)
        except ValueError:
            return ("", "", ())
        normalized.append((call.name, json.dumps(call.arguments, sort_keys=True, separators=(",", ":"))))
    return (
        content if isinstance(content, str) else "",
        reasoning if isinstance(reasoning, str) else "",
        tuple(normalized),
    )


def _assistant_matches(message: Row, assistant: Assistant) -> bool:
    expected = _assistant_key(assistant.message())
    recorded = _assistant_key(message)
    # A recorded answer can omit reasoning when the template does not keep it; compare calls and content then.
    content_and_calls = (recorded[0], recorded[2]) == (expected[0], expected[2])
    return content_and_calls and (not recorded[1] or recorded[1] == expected[1])


def _next_recorded_answer(previous: Row, following: Row) -> Row | None:
    previous_messages = previous.get("messages")
    following_messages = following.get("messages")
    if not isinstance(previous_messages, list) or not isinstance(following_messages, list):
        return None
    before = [cast(Row, item) for item in cast(list[object], previous_messages) if isinstance(item, dict)]
    after = [cast(Row, item) for item in cast(list[object], following_messages) if isinstance(item, dict)]
    if len(after) <= len(before) or after[: len(before)] != before:
        return None
    for row in after[len(before) :]:
        if row.get("role") == "assistant":
            return row
    return None


def _next_history_matches(previous: Row, following: Row, assistant: Assistant) -> bool | None:
    recorded = _next_recorded_answer(previous, following)
    return None if recorded is None else _assistant_matches(recorded, assistant)


def _decode_rate(completion: int | None, engine_ns: int | None, ttft_ns: int | None) -> float | None:
    if completion is None or completion < 2 or engine_ns is None or ttft_ns is None:
        return None
    span = engine_ns - ttft_ns
    return (completion - 1) * 1e9 / span if span > 0 else None


def _turn(
    index: int,
    assistant: Assistant,
    reply: Reply,
    *,
    engine_ns: int | None,
    injected_wait_ns: int,
    prefix_break: bool | None,
) -> TurnRecord:
    prompt, completion, cached = _usage(reply)
    return TurnRecord(
        index,
        None if cached is None else cached == 0,
        engine_ns,
        reply.ttft_ns,
        _decode_rate(completion, engine_ns, reply.ttft_ns),
        prompt,
        completion,
        cached,
        injected_wait_ns,
        reply.finish,
        prefix_break,
        assistant,
        reply.error,
    )


def _wait_ns(wait: Callable[[float], None] | None, seconds: float, clock: Callable[[], int]) -> int:
    if seconds <= 0:
        return 0
    before = clock()
    if wait is not None:
        wait(seconds)
    else:
        time.sleep(seconds)
    return max(0, clock() - before)


def run_fixed_history(
    turns: Sequence[HistoryTurn],
    send: Callable[[Row], Reply],
    *,
    clock: Callable[[], int] = time.monotonic_ns,
    wait: Callable[[float], None] | None = None,
) -> Replay:
    """Send each recorded body unchanged and time its new answer, never launching dependent turns together."""
    records: list[TurnRecord] = []
    for index, turn in enumerate(turns):
        wait_ns = _wait_ns(wait, turn.delay_s, clock)
        before = clock()
        reply = send(copy.deepcopy(turn.body))
        after = clock()
        try:
            assistant = assemble_reply(reply)
        except ValueError as exc:
            record = _turn(
                index, Assistant(), reply, engine_ns=after - before, injected_wait_ns=wait_ns, prefix_break=None
            )
            records.append(replace(record, error=str(exc)))
            return Replay("fixed-history", "error", str(exc), tuple(records))
        prefix_break = None
        if index + 1 < len(turns):
            matched = _next_history_matches(turn.body, turns[index + 1].body, assistant)
            prefix_break = None if matched is None else not matched
        records.append(
            _turn(
                index, assistant, reply, engine_ns=after - before, injected_wait_ns=wait_ns, prefix_break=prefix_break
            )
        )
        if reply.error is not None:
            return Replay("fixed-history", "error", reply.error, tuple(records))
    return Replay("fixed-history", "completed", None, tuple(records))


def _finish_problem(reply: Reply, *, expects_calls: bool) -> tuple[Status, str] | None:
    if reply.error is not None:
        return "error", reply.error
    finish = reply.finish
    if finish is None:
        return "error", "missing finish reason"
    if finish == "length":
        return "truncated", "truncated at the token limit"
    if finish == "content_filter":
        return "error", "finish reason content_filter"
    if expects_calls and finish != "tool_calls":
        return "incorrect", f"tool call turn finished with {finish!r}"
    if not expects_calls and finish != "stop":
        return "incorrect", f"final answer finished with {finish!r}"
    return None


def _tool_messages(fixture: Fixture, assistant: Assistant, messages: list[Row], calls: list[Call]) -> list[Row]:
    base = len(messages)
    ids = [f"call-{base}-{i}" for i in range(len(calls))]
    tool_calls = [
        {
            "id": ids[i],
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments, sort_keys=True)},
        }
        for i, call in enumerate(calls)
    ]
    messages.append(
        {"role": "assistant", "content": assistant.content, "tool_calls": tool_calls}
        | ({"reasoning_content": assistant.reasoning} if assistant.reasoning else {})
    )
    for i, call in enumerate(calls):
        key = json.dumps(
            {"name": call.name, "arguments": call.arguments},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        messages.append({"role": "tool", "tool_call_id": ids[i], "content": fixture.saved_results[key]})
    return messages


def run_closed_loop(
    fixture: Fixture,
    base_body: Row,
    send: Callable[[Row], Reply],
    *,
    max_turns: int = 8,
    clock: Callable[[], int] = time.monotonic_ns,
    wait: Callable[[float], None] | None = None,
    tool_delay_s: float = 0.0,
) -> Replay:
    """Follow model-generated history against saved results only; never run a tool or force the planned path."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    messages: list[Row] = [{"role": "user", "content": fixture.prompt}]
    oracle_turns: list[Row] = []
    records: list[TurnRecord] = []
    for index in range(max_turns):
        body = copy.deepcopy(base_body)
        body["messages"] = copy.deepcopy(messages)
        body["tools"] = copy.deepcopy(list(fixture.tools))
        before = clock()
        reply = send(body)
        after = clock()
        try:
            assistant = assemble_reply(reply)
        except ValueError as exc:
            record = _turn(index, Assistant(), reply, engine_ns=after - before, injected_wait_ns=0, prefix_break=None)
            records.append(replace(record, error=str(exc)))
            return Replay("closed-loop", "incorrect", str(exc), tuple(records))
        wait_ns = 0
        if assistant.calls:
            failure: Literal["incorrect", "unsupported"] | None = None
            reason: str | None = None
            for call in assistant.calls:
                failure, reason = check_call(fixture, call)
                if failure is not None:
                    break
            records.append(
                _turn(index, assistant, reply, engine_ns=after - before, injected_wait_ns=wait_ns, prefix_break=None)
            )
            finish_problem = _finish_problem(reply, expects_calls=True)
            if finish_problem is not None:
                return Replay("closed-loop", finish_problem[0], finish_problem[1], tuple(records))
            if failure is not None:
                return Replay("closed-loop", failure, reason, tuple(records))
            _tool_messages(fixture, assistant, messages, list(assistant.calls))
            oracle_turns.append(
                {
                    "content": assistant.content,
                    "tool_calls": [
                        {"function": {"name": call.name, "arguments": json.dumps(call.arguments, sort_keys=True)}}
                        for call in assistant.calls
                    ],
                }
            )
            wait_ns = _wait_ns(wait, tool_delay_s, clock)
            if wait_ns:
                last = records[-1]
                records[-1] = TurnRecord(
                    last.index,
                    last.cold,
                    last.engine_ns,
                    last.ttft_ns,
                    last.decode_tps,
                    last.prompt_tokens,
                    last.completion_tokens,
                    last.cached_tokens,
                    wait_ns,
                    last.finish,
                    last.prefix_break,
                    last.assistant,
                    last.error,
                )
            continue
        oracle_turns.append({"content": assistant.content})
        records.append(
            _turn(index, assistant, reply, engine_ns=after - before, injected_wait_ns=wait_ns, prefix_break=None)
        )
        finish_problem = _finish_problem(reply, expects_calls=False)
        if finish_problem is not None:
            return Replay("closed-loop", finish_problem[0], finish_problem[1], tuple(records))
        outcome = replay(fixture, oracle_turns)
        return Replay("closed-loop", cast(Status, outcome.status), outcome.reason, tuple(records))
    return Replay("closed-loop", "truncated", "turn limit reached before a final answer", tuple(records))

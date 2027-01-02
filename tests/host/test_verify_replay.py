"""Fixed-history and closed-loop replay against fake streams and a deterministic tool fixture."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tools.verify_replay import HistoryTurn, Reply, assemble_reply, run_closed_loop, run_fixed_history
from tools.workloads.oracle import load_fixture

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "reference/workloads/tool_fixture.json"
BASE = {
    "temperature": 0.7,
    "top_p": 0.9,
    "seed": 11,
    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
}


def _call_deltas(name: str, arguments: dict[str, Any], index: int = 0) -> list[dict[str, Any]]:
    text = json.dumps(arguments)
    cut = len(text) // 2
    return [
        {"tool_calls": [{"index": index, "function": {"name": name[:2], "arguments": text[:cut]}}]},
        {"tool_calls": [{"index": index, "function": {"name": name[2:], "arguments": text[cut:]}}]},
    ]


def _reply(chunks: list[dict[str, Any]], *, finish: str | None = "stop", tokens: int = 3, cached: int = 0) -> Reply:
    return Reply(
        tuple(chunks),
        finish,
        {
            "prompt_tokens": 20,
            "completion_tokens": tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        5_000_000,
    )


def test_fixed_history_preserves_sampling_and_keeps_cold_and_follow_up_apart():
    seen: list[dict[str, Any]] = []
    replies = [
        _reply([{"content": "one"}], tokens=4, cached=0),
        _reply([{"content": "two"}], tokens=2, cached=12),
    ]

    def send(body: dict[str, Any]) -> Reply:
        seen.append(copy.deepcopy(body))
        return replies[len(seen) - 1]

    first = {
        "messages": [{"role": "user", "content": "a"}],
        "temperature": 0.7,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    second = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "one"},
            {"role": "user", "content": "b"},
        ],
        "temperature": 0.7,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    ticks = iter(range(0, 10_000_000_000, 100_000_000))

    delays: list[float] = []
    result = run_fixed_history(
        [HistoryTurn(first), HistoryTurn(second, delay_s=0.25)], send, clock=ticks.__next__, wait=delays.append
    )
    assert delays == [0.25]
    assert seen == [first, second]
    assert result.mode == "fixed-history"
    assert result.status == "completed"
    assert result.prefix_breaks == ()
    cold, follow_up = result.turns
    assert (cold.cold, cold.cached_tokens) == (True, 0)
    assert (follow_up.cold, follow_up.cached_tokens) == (False, 12)
    assert cold.engine_ns == follow_up.engine_ns == 100_000_000
    assert (cold.injected_wait_ns, follow_up.injected_wait_ns) == (0, 100_000_000)
    assert follow_up.decode_tps == pytest.approx((2 - 1) * 1e9 / 95_000_000)


def test_fixed_history_records_a_break_when_generated_answer_differs_from_next_history():
    first = {"messages": [{"role": "user", "content": "a"}], **BASE}
    second = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "recorded"},
            {"role": "user", "content": "b"},
        ],
        **BASE,
    }
    result = run_fixed_history(
        [HistoryTurn(first), HistoryTurn(second)], lambda body: _reply([{"content": "generated"}])
    )
    assert result.status == "completed"
    assert result.prefix_breaks == (0,)


def test_fixed_history_matches_only_the_recorded_next_answer():
    u1 = {"role": "user", "content": "q1"}
    a1 = {"role": "assistant", "content": "Looking."}
    u2 = {"role": "user", "content": "q2"}
    a2 = {"role": "assistant", "content": "The answer is 42."}
    u3 = {"role": "user", "content": "q3"}
    turns = [
        HistoryTurn({"messages": [u1, a1, u2]}),
        HistoryTurn({"messages": [u1, a1, u2, a2, u3]}),
    ]
    result = run_fixed_history(
        turns, lambda body: _reply([{"content": "Looking."}]), clock=iter(range(0, 1000, 7)).__next__
    )
    assert result.prefix_breaks == (0,)
    matching = run_fixed_history(
        turns, lambda body: _reply([{"content": "The answer is 42."}]), clock=iter(range(0, 1000, 7)).__next__
    )
    assert matching.prefix_breaks == ()


def test_fixed_history_splits_cold_and_follow_up_by_observed_cache_use():
    replies = iter([_reply([{"content": "x"}], cached=10), _reply([{"content": "y"}], cached=0)])
    turns = [
        HistoryTurn({"messages": [{"role": "user", "content": "q1"}]}),
        HistoryTurn(
            {
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "x"},
                    {"role": "user", "content": "q2"},
                ]
            }
        ),
    ]
    result = run_fixed_history(turns, lambda body: next(replies), clock=iter(range(0, 1000, 7)).__next__)
    assert [turn.cold for turn in result.turns] == [False, True]
    assert [turn.cached_tokens for turn in result.turns] == [10, 0]


def test_fixed_history_accepts_recorded_answer_without_reasoning():
    first = {"messages": [{"role": "user", "content": "q"}]}
    second = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": "q2"},
        ]
    }
    reply = Reply(chunks=({"reasoning_content": "think"}, {"content": "x"}), finish="stop")
    result = run_fixed_history([HistoryTurn(first), HistoryTurn(second)], lambda body: reply)
    assert result.turns[0].prefix_break is False
    assert result.prefix_breaks == ()
    recorded = copy.deepcopy(second)
    recorded["messages"][1]["reasoning_content"] = "other"
    mismatch = run_fixed_history([HistoryTurn(first), HistoryTurn(recorded)], lambda body: reply)
    assert mismatch.turns[0].prefix_break is True


def test_fixed_history_assembles_streamed_content_and_reasoning():
    reply = _reply(
        [
            {"reasoning_content": "think"},
            {"content": "hel"},
            {"content": "lo"},
        ]
    )
    assistant = assemble_reply(reply)
    assert (assistant.content, assistant.reasoning) == ("hello", "think")
    assert assistant.calls == ()


def test_closed_loop_uses_saved_results_and_model_generated_history():
    fixture = load_fixture(FIXTURE)
    seen: list[dict[str, Any]] = []
    script = [
        _reply(_call_deltas("read_file", {"path": "src/value.txt"}), finish="tool_calls", tokens=5, cached=0),
        _reply(
            _call_deltas("write_file", {"path": "out/result.txt", "content": "42"}),
            finish="tool_calls",
            tokens=5,
            cached=9,
        ),
        _reply([{"content": "42"}], tokens=2, cached=14),
    ]

    def send(body: dict[str, Any]) -> Reply:
        seen.append(copy.deepcopy(body))
        return script[len(seen) - 1]

    ticks = iter(range(0, 10_000_000_000, 100_000_000))
    delays: list[float] = []
    result = run_closed_loop(
        fixture,
        {"temperature": 0.7, "top_p": 0.9, "chat_template_kwargs": {"enable_thinking": True}},
        send,
        clock=ticks.__next__,
        wait=delays.append,
        tool_delay_s=0.3,
    )
    assert result.status == "passed"
    assert len(seen) == 3
    assert delays == [0.3, 0.3]
    assert all(body["temperature"] == 0.7 and body["top_p"] == 0.9 for body in seen)
    assert all(body["chat_template_kwargs"] == {"enable_thinking": True} for body in seen)
    assert seen[0]["messages"] == [{"role": "user", "content": fixture.prompt}]
    # The second request follows the model-generated assistant call and its matching saved result, not a fixture path.
    second = seen[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "tool"]
    assert second[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert second[2]["content"] == "header\nvalue=42\nfooter\n"
    third = seen[2]["messages"]
    assert [m["role"] for m in third] == ["user", "assistant", "tool", "assistant", "tool"]
    assert third[4]["content"] == "wrote 1 line"
    assert [turn.injected_wait_ns for turn in result.turns] == [100_000_000, 100_000_000, 0]
    assert [turn.engine_ns for turn in result.turns] == [100_000_000] * 3
    assert [turn.cached_tokens for turn in result.turns] == [0, 9, 14]
    assert result.turns[0].cold
    assert not result.turns[1].cold


@pytest.mark.parametrize(
    ("name", "arguments", "status"),
    [
        ("shell", {"command": "ls"}, "unsupported"),
        ("read_file", {"path": 3}, "incorrect"),
        ("read_file", {"path": "src/other.txt"}, "unsupported"),
    ],
)
def test_closed_loop_rejects_wrong_calls(name: str, arguments: dict[str, Any], status: str):
    fixture = load_fixture(FIXTURE)
    calls = 0

    def send(body: dict[str, Any]) -> Reply:
        nonlocal calls
        calls += 1
        return _reply(_call_deltas(name, arguments), finish="tool_calls", tokens=2)

    result = run_closed_loop(fixture, BASE, send)
    assert result.status == status
    assert calls == 1
    assert len(result.turns) == 1
    assert result.reason


def test_closed_loop_rejects_answer_before_required_calls():
    fixture = load_fixture(FIXTURE)
    result = run_closed_loop(fixture, BASE, lambda body: _reply([{"content": "42"}], tokens=1))
    assert result.status == "incorrect"
    assert result.reason == "final answer before the required tool calls"


def test_closed_loop_stops_at_turn_limit():
    fixture = load_fixture(FIXTURE)
    result = run_closed_loop(
        fixture,
        BASE,
        lambda body: _reply(_call_deltas("read_file", {"path": "src/value.txt"}), finish="tool_calls", tokens=2),
        max_turns=1,
    )
    assert result.status == "truncated"
    assert result.reason == "turn limit reached before a final answer"


@pytest.mark.parametrize(
    ("finish", "status", "reason"),
    [
        (None, "error", "missing finish reason"),
        ("content_filter", "error", "finish reason content_filter"),
        ("length", "truncated", "truncated at the token limit"),
        ("stop", "incorrect", "tool call turn finished with 'stop'"),
    ],
)
def test_closed_loop_rejects_invalid_tool_call_finish(finish: str | None, status: str, reason: str):
    fixture = load_fixture(FIXTURE)
    bad_tool = _reply(_call_deltas("read_file", {"path": "src/value.txt"}), finish=finish, tokens=2)
    result = run_closed_loop(fixture, BASE, lambda body: bad_tool)
    assert result.status == status
    assert result.reason == reason
    assert len(result.turns) == 1


@pytest.mark.parametrize(
    ("content", "finish", "reason"),
    [
        ("42", "tool_calls", "final answer finished with 'tool_calls'"),
        ("partial", "stop", "final answer does not match the fixture"),
    ],
)
def test_closed_loop_rejects_invalid_final_answer(content: str, finish: str, reason: str):
    fixture = load_fixture(FIXTURE)
    script = iter(
        [
            _reply(_call_deltas("read_file", {"path": "src/value.txt"}), finish="tool_calls", tokens=2),
            _reply(
                _call_deltas("write_file", {"path": "out/result.txt", "content": "42"}),
                finish="tool_calls",
                tokens=2,
            ),
            _reply([{"content": content}], finish=finish, tokens=1),
        ]
    )
    result = run_closed_loop(fixture, BASE, lambda body: next(script))
    assert len(result.turns) == 3
    assert result.status == "incorrect"
    assert result.reason == reason

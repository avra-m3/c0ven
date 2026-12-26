"""Deterministic tool fixture: matching calls, saved results, wrong calls and unsupported branches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.workloads.oracle import assemble, load_fixture, replay

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "reference/workloads/tool_fixture.json"


def test_fixture_replays_only_matching_calls() -> None:
    fixture = load_fixture(FIXTURE)
    turns = [
        {"tool_calls": [{"name": "read_file", "arguments": json.dumps({"path": "src/value.txt"})}]},
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "out/result.txt", "content": "42"}}]},
        {"content": "42"},
    ]
    result = replay(fixture, turns)
    assert result.status == "passed"
    assert [m["role"] for m in result.messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert result.messages[2]["content"] == "header\nvalue=42\nfooter\n"
    assert result.messages[4]["content"] == "wrote 1 line"


def test_final_answer_without_required_calls_fails() -> None:
    fixture = load_fixture(FIXTURE)
    guessed = replay(fixture, [{"content": "42"}])
    assert guessed.status == "incorrect"
    assert "required tool calls" in (guessed.reason or "")
    read_only = replay(
        fixture,
        [
            {"tool_calls": [{"name": "read_file", "arguments": {"path": "src/value.txt"}}]},
            {"content": "42"},
        ],
    )
    assert read_only.status == "incorrect"
    reversed_calls = replay(
        fixture,
        [
            {"tool_calls": [{"name": "write_file", "arguments": {"path": "out/result.txt", "content": "42"}}]},
            {"tool_calls": [{"name": "read_file", "arguments": {"path": "src/value.txt"}}]},
            {"content": "42"},
        ],
    )
    assert reversed_calls.status == "incorrect"


def test_wrong_call_unsupported_branch_and_truncation() -> None:
    fixture = load_fixture(FIXTURE)
    wrong = replay(fixture, [{"tool_calls": [{"name": "read_file", "arguments": {"path": "src/other.txt"}}]}])
    assert wrong.status == "unsupported"
    assert "no saved result" in (wrong.reason or "")
    invalid = replay(fixture, [{"tool_calls": [{"name": "read_file", "arguments": {"path": 3}}]}])
    assert invalid.status == "incorrect"
    unknown = replay(fixture, [{"tool_calls": [{"name": "shell", "arguments": {"command": "ls"}}]}])
    assert unknown.status == "unsupported"
    bad_final = replay(
        fixture,
        [
            {"tool_calls": [{"name": "read_file", "arguments": {"path": "src/value.txt"}}]},
            {"tool_calls": [{"name": "write_file", "arguments": {"path": "out/result.txt", "content": "42"}}]},
            {"content": "43"},
        ],
    )
    assert bad_final.status == "incorrect"
    truncated = replay(fixture, [{"tool_calls": [{"name": "read_file", "arguments": {"path": "src/value.txt"}}]}])
    assert truncated.status == "truncated"


def test_streamed_call_assembly() -> None:
    calls = assemble(
        [
            {"tool_calls": [{"index": 0, "function": {"name": "read_", "arguments": '{"path":"src/'}}]},
            {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": 'value.txt"}'}}]},
        ]
    )
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "src/value.txt"}
    with pytest.raises(ValueError, match="index"):
        assemble([{"tool_calls": [{"function": {"name": "x"}}]}])
    with pytest.raises(ValueError, match="JSON"):
        assemble([{"tool_calls": [{"index": 0, "function": {"name": "x", "arguments": "{"}}]}])

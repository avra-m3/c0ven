"""Deterministic coding-task fixture and independent call/final assertions.

The fixture holds the tool schemas, the only saved results a tool call may receive and the expected final answer.
Nothing executes a live tool. A wrong call is incorrect; a well-formed call outside the saved fixture is an
unsupported branch. Both block credit for an unverified success.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

type Row = dict[str, Any]


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Fixture:
    prompt: str
    tools: tuple[Row, ...]
    saved_results: dict[str, str]
    required_calls: tuple[Call, ...]
    expected_final: str


@dataclass(frozen=True)
class Outcome:
    status: Literal["passed", "incorrect", "unsupported", "truncated"]
    messages: tuple[Row, ...]
    reason: str | None = None


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what}: expected an object")
    return cast(dict[str, Any], value)


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _key(call: Call) -> str:
    return _canonical({"name": call.name, "arguments": call.arguments})


def load_fixture(path: Path) -> Fixture:
    """Read a version 1 deterministic tool fixture. Raise ValueError on malformed or duplicate entries."""
    raw = _object(json.loads(path.read_text()), str(path))
    if raw.get("version") != 1:
        raise ValueError(f"{path}: expected version 1")
    prompt = raw.get("prompt")
    expected_final = raw.get("expected_final")
    if not isinstance(prompt, str) or not isinstance(expected_final, str):
        raise ValueError(f"{path}: prompt and expected_final must be strings")
    tools = raw.get("tools")
    saved = raw.get("saved_results")
    if not isinstance(tools, list) or not isinstance(saved, list):
        raise ValueError(f"{path}: tools and saved_results must be arrays")
    tool_rows = tuple(_object(tool, f"{path}: tool") for tool in cast(list[object], tools))
    names: set[str] = set()
    for tool in tool_rows:
        function = _object(tool.get("function"), f"{path}: tool function")
        name = function.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"{path}: missing or duplicate tool name {name!r}")
        names.add(name)
    results: dict[str, str] = {}
    for index, entry in enumerate(cast(list[object], saved)):
        row = _object(entry, f"{path}: saved_results[{index}]")
        call = parse_call(_object(row.get("call"), f"{path}: saved call"))
        result = row.get("result")
        if not isinstance(result, str):
            raise ValueError(f"{path}: saved result {index} must be a string")
        key = _key(call)
        if key in results:
            raise ValueError(f"{path}: duplicate saved call {key}")
        results[key] = result
    raw_required = raw.get("required_calls")
    if not isinstance(raw_required, list):
        raise ValueError(f"{path}: required_calls must be an array")
    required = tuple(parse_call(entry) for entry in cast(list[object], raw_required))
    if len({_key(call) for call in required}) != len(required):
        raise ValueError(f"{path}: duplicate required call")
    for call in required:
        if _key(call) not in results:
            raise ValueError(f"{path}: required call has no saved result: {call.name}")
    return Fixture(prompt, tool_rows, results, required, expected_final)


def parse_call(raw: object) -> Call:
    """Normalize an OpenAI function call object. Arguments may be a JSON object or its string form."""
    row = _object(raw, "tool call")
    function = row.get("function")
    if function is None:
        function = row
    function = _object(function, "tool call function")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool call has no function name")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError as exc:
            raise ValueError(f"tool call arguments are not JSON: {exc}") from exc
    return Call(name, _object(arguments, "tool call arguments"))


def assemble(chunks: list[Row]) -> list[Call]:
    """Assemble streamed OpenAI tool-call deltas by index, then parse their arguments."""
    calls: dict[int, dict[str, Any]] = {}
    for chunk in chunks:
        for delta in cast(list[Row], chunk.get("tool_calls") or []):
            index = delta.get("index")
            if type(index) is not int or index < 0:
                raise ValueError("streamed tool call needs a nonnegative index")
            current = calls.setdefault(index, {"name": "", "arguments": ""})
            function = _object(delta.get("function"), "streamed function")
            if isinstance(function.get("name"), str):
                current["name"] += cast(str, function["name"])
            if isinstance(function.get("arguments"), str):
                current["arguments"] += cast(str, function["arguments"])
    return [parse_call({"function": calls[index]}) for index in sorted(calls)]


def _validate(value: object, schema: object, where: str) -> bool:
    rule = _object(schema, f"{where} schema")
    expected = rule.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return False
        row = cast(dict[str, object], value)
        raw_properties = rule.get("properties")
        properties = cast(dict[str, object], raw_properties) if isinstance(raw_properties, dict) else {}
        raw_required = rule.get("required")
        required = cast(list[object], raw_required) if isinstance(raw_required, list) else []
        if any(key not in row for key in required if isinstance(key, str)):
            return False
        if rule.get("additionalProperties") is False and any(key not in properties for key in row):
            return False
        return all(_validate(item, properties[key], f"{where}.{key}") for key, item in row.items() if key in properties)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float)
    if expected == "boolean":
        return type(value) is bool
    if expected == "array":
        return isinstance(value, list) and all(
            _validate(item, rule.get("items"), f"{where}[]") for item in cast(list[object], value)
        )
    return True


def _schema(fixture: Fixture, name: str) -> dict[str, Any] | None:
    for tool in fixture.tools:
        function = _object(tool.get("function"), "tool function")
        if function.get("name") == name:
            return _object(function.get("parameters"), f"{name} parameters")
    return None


def _required_done(required: tuple[Call, ...], executed: list[str]) -> bool:
    """Whether the required calls happened in order before the final answer."""
    pending = iter(executed)
    return all(any(key == _key(call) for key in pending) for call in required)


def check_call(fixture: Fixture, call: Call) -> tuple[Literal["incorrect", "unsupported"] | None, str | None]:
    """Whether a normalized call may use the fixture: None when it matches a saved result, else its failure."""
    schema = _schema(fixture, call.name)
    if schema is None:
        return "unsupported", f"unknown tool {call.name}"
    if not _validate(call.arguments, schema, call.name):
        return "incorrect", f"invalid arguments for {call.name}"
    if _key(call) not in fixture.saved_results:
        return "unsupported", f"no saved result for {call.name}"
    return None, None


def replay(fixture: Fixture, turns: list[Row]) -> Outcome:
    """Run model turns against saved results only and check the required calls and independent final answer.

    Each turn is an assistant message with either `tool_calls` or final `content`. The first wrong call or
    unsupported branch stops the replay; a missing required call or final answer fails the task.
    """
    messages: list[Row] = [{"role": "user", "content": fixture.prompt}]
    executed: list[str] = []
    for turn in turns:
        calls = turn.get("tool_calls")
        if calls:
            if not isinstance(calls, list) or not calls:
                return Outcome("incorrect", tuple(messages), "tool_calls must be a nonempty array")
            parsed: list[Call] = []
            for raw in cast(list[object], calls):
                try:
                    call = parse_call(raw)
                except ValueError as exc:
                    return Outcome("incorrect", tuple(messages), str(exc))
                failure, reason = check_call(fixture, call)
                if failure is not None:
                    return Outcome(failure, tuple(messages), reason)
                parsed.append(call)
            base = len(messages)
            assistant_calls = [
                {
                    "id": f"call-{base}-{i}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": _canonical(call.arguments)},
                }
                for i, call in enumerate(parsed)
            ]
            messages.append({"role": "assistant", "content": turn.get("content") or "", "tool_calls": assistant_calls})
            for i, call in enumerate(parsed):
                key = _key(call)
                executed.append(key)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call-{base}-{i}",
                        "content": fixture.saved_results[key],
                    }
                )
            continue
        content = turn.get("content")
        if not isinstance(content, str):
            return Outcome("incorrect", tuple(messages), "assistant turn has no text or tool calls")
        if content.strip() == fixture.expected_final.strip():
            if not _required_done(fixture.required_calls, executed):
                return Outcome("incorrect", tuple(messages), "final answer before the required tool calls")
            messages.append({"role": "assistant", "content": content})
            return Outcome("passed", tuple(messages))
        return Outcome("incorrect", tuple(messages), "final answer does not match the fixture")
    return Outcome("truncated", tuple(messages), "the model stopped before a final answer")

"""Tool definitions, calls and results in the template's OpenAI-shaped conversation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from frontend.body import obj
from frontend.generate import BadRequest

type JSONObject = dict[str, Any]


def _name(name: object, what: str) -> str:
    if not isinstance(name, str) or not name:
        raise BadRequest(f"{what}: function name must be a non-empty string")
    return name


def schemas(tools: list[JSONObject]) -> dict[str, JSONObject] | None:
    """Index nested function tools by name for output parsing. No tools disables parsing. Bad tools raise BadRequest."""
    result: dict[str, JSONObject] = {}
    for tool in tools:
        if tool.get("type", "function") != "function":
            raise BadRequest("only function tools are supported")
        fn = obj(tool.get("function"), "tools[].function")
        result[_name(fn.get("name"), "tools[].function")] = obj(fn.get("parameters") or {}, "parameters")
    return result or None


def call(name: object, arguments: object, call_id: object, what: str) -> JSONObject:
    """Normalize a historical call. Bad names, empty or invalid IDs and non-object arguments raise
    BadRequest with the source field in what. An absent call_id is allowed for ID-less replay."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            raise BadRequest(f"{what}: arguments are not JSON") from None
    data = {} if arguments is None else obj(arguments, f"{what}: arguments")
    result: JSONObject = {"function": {"name": _name(name, what), "arguments": data}}
    if call_id is not None:
        if not isinstance(call_id, str) or not call_id:
            raise BadRequest(f"{what}: id must be a non-empty string")
        result["id"] = call_id
    return result


def ordered_results(
    call_ids: Iterable[str], results: Iterable[tuple[str, JSONObject]], call_kind: str, result_kind: str
) -> list[JSONObject]:
    """Pair (ID, result) entries with call IDs before rendering or extracting media.
    Missing, unknown or duplicate IDs raise BadRequest using the API's call and result names."""
    order = list(call_ids)
    if not all(order):
        raise BadRequest(f"missing {call_kind} id")
    expected = set(order)
    if len(expected) != len(order):
        raise BadRequest(f"duplicate {call_kind} id")
    by_id: dict[str, JSONObject] = {}
    for key, result in results:
        if key not in expected:
            raise BadRequest(f"no {call_kind} for {result_kind} {key!r}")
        if key in by_id:
            raise BadRequest(f"duplicate {result_kind} for {key!r}")
        by_id[key] = result
    for key in order:
        if key not in by_id:
            raise BadRequest(f"missing {result_kind} for {key!r}")
    return [by_id[key] for key in order]

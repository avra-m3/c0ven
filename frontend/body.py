"""Reading a request's JSON body: checks shared by the HTTP APIs. A wrong body is a BadRequest (400)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import protocol
from frontend.generate import BadRequest
from frontend.template import Conversation, Efforts

type JSONObject = dict[str, Any]


def obj(value: object, what: str) -> JSONObject:
    if not isinstance(value, dict):
        raise BadRequest(f"{what} must be an object")
    return cast(JSONObject, value)


def array(value: object, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise BadRequest(f"{what} must be an array")
    return cast(list[Any], value)


def boolean(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def number(body: JSONObject, key: str, kind: type[int] | type[float]) -> int | float | None:
    """Read an optional finite number. Integer fields accept only JSON integers, never booleans."""
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{key} must be a number")
    if kind is int and not isinstance(value, int):
        raise BadRequest(f"{key} must be an integer")
    if isinstance(value, float) and not math.isfinite(value):
        raise BadRequest(f"{key} must be a finite number")
    try:
        return kind(value)
    except OverflowError, ValueError:
        raise BadRequest(f"{key} must be a finite number") from None


THINKING_OFF = ("none", "off")
EFFORTS = (*THINKING_OFF, "minimal", "low", "medium", "high", "xhigh")


def requested_effort(value: object, efforts: Efforts, key: str = "reasoning_effort") -> str | None:
    """Check an optional OpenAI effort, including model-specific names. Invalid values raise BadRequest."""
    accepted = EFFORTS + efforts.openai_extra
    if value is not None and (not isinstance(value, str) or value not in accepted):
        raise BadRequest(f"{key} {value!r} is not one of {list(accepted)}")
    return value


def template_conversation(
    body: JSONObject,
    messages: list[JSONObject],
    tools: list[JSONObject],
    efforts: Efforts,
    effort: str | None,
    *,
    enable: bool | None = None,
) -> Conversation:
    """Apply chat_template_kwargs to the API's messages, tools, validated effort and thinking switch.
    Direct template levels take precedence and bypass nearest-level mapping. A non-object raises BadRequest."""
    raw = body.get("chat_template_kwargs")
    kwargs = obj(raw, "chat_template_kwargs") if raw is not None else {}
    direct = kwargs.get("reasoning_effort")
    asked = direct if direct is not None else effort
    if asked in THINKING_OFF:
        level = None
        if enable is None:
            enable = False
    elif direct is not None:
        level = efforts.given(direct)
    else:
        level = efforts.nearest(effort) if effort is not None else None
    return Conversation(
        messages,
        tools or None,
        enable_thinking=boolean(kwargs.get("enable_thinking", enable)),
        reasoning_effort=level,
        preserve_thinking=boolean(kwargs.get("preserve_thinking")),
    )


def streaming(body: JSONObject) -> bool:
    """Read the optional stream flag. Non-booleans raise BadRequest."""
    value = body.get("stream", False)
    if not isinstance(value, bool):
        raise BadRequest("stream must be a boolean")
    return value


def stop_strings(body: JSONObject, key: str = "stop") -> tuple[str, ...]:
    """Read an optional array of stops. Only stop accepts a single string. Other types raise BadRequest."""
    value = body.get(key)
    if value is None:
        return ()
    if key == "stop" and isinstance(value, str):
        return (value,)
    stops = tuple(array(value, key))
    if not all(isinstance(s, str) for s in stops):
        raise BadRequest(f"{key} must contain only strings")
    return stops


_SAMPLING = (("temperature", "temperature", float), ("top_p", "top_p", float), ("top_k", "top_k", int))
_OPENAI_SAMPLING = (
    *_SAMPLING,
    ("min_p", "min_p", float),
    ("presence_penalty", "penalty_present", float),
    ("frequency_penalty", "penalty_freq", float),
    ("repetition_penalty", "penalty_repeat", float),
    ("seed", "seed", int),
)


def settings(body: JSONObject, defaults: protocol.Settings, *, messages: bool = False) -> protocol.Settings:
    """Apply the request's sampling overrides. Messages takes only temperature, top_p and top_k.
    An invalid value raises BadRequest."""
    values: dict[str, int | float] = {}
    for key, name, kind in _SAMPLING if messages else _OPENAI_SAMPLING:
        if (value := number(body, key, kind)) is not None:
            values[name] = value
    if "seed" in values:
        values["seed"] = int(values["seed"]) % 2**64
    try:
        return replace(defaults, **values)
    except protocol.ProtocolError as exc:
        raise BadRequest(str(exc)) from None

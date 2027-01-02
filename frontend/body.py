"""Reading a request's JSON body: checks shared by the HTTP APIs. A wrong body is a BadRequest (400)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import protocol
from frontend.generate import BadRequest
from frontend.images import ImageError
from frontend.template import Conversation, Efforts, TextParts

type JSONObject = dict[str, Any]


def obj(value: object, what: str) -> JSONObject:
    if not isinstance(value, dict):
        raise BadRequest(f"{what} must be an object")
    return cast(JSONObject, value)


def array(value: object, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise BadRequest(f"{what} must be an array")
    return cast(list[Any], value)


def content_blocks(value: object, what: str) -> list[JSONObject]:
    """Normalize a string to one text block. Otherwise require a list of objects or raise BadRequest."""
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    return [obj(part, what) for part in array(value, what)]


def text_content(value: object, what: str, kinds: tuple[str, ...] = ("text",)) -> str:
    """Read nullable text or text blocks of the supplied kinds. Reject media with BadRequest."""
    if value is None or isinstance(value, str):
        return value or ""
    parts: list[str] = []
    for block in content_blocks(value, what):
        if block.get("type") not in kinds:
            raise BadRequest(f"{what}: only text parts are supported here, not {block.get('type')!r}")
        parts.append(str(block.get("text", "")))
    return TextParts(parts)


def mixed_content(
    blocks: list[JSONObject],
    what: str,
    media: Callable[[JSONObject], str],
    kinds: tuple[str, ...] = ("text",),
) -> str | list[JSONObject]:
    """Keep text boundaries and media order. For each non-text block, media stores the bytes and
    returns the template kind. Report unsupported or malformed parts as BadRequest."""
    items: list[JSONObject] = []
    only_text = True
    for block in blocks:
        if block.get("type") in kinds:
            items.append({"type": "text", "text": str(block.get("text", ""))})
        elif block.get("type") == "input_audio":
            raise BadRequest(f"{what}: input_audio is unavailable; this model has no audio encoder weights")
        else:
            only_text = False
            try:
                items.append({"type": media(block)})
            except ImageError as exc:
                raise BadRequest(f"{what}: {exc}") from None
    return TextParts(item["text"] for item in items) if only_text else items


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

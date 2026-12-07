"""OpenAI Responses: `POST /v1/responses` and `/v1/responses/input_tokens`, streamed and not.

The server keeps no responses, so `store` must be false and `previous_response_id`, `conversation`, `background` and
`prompt` are refused. Input items become the template's messages; output items carry the model's reasoning, text and
function calls. Only function tools are supported.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import protocol
from frontend.body import array, boolean, number, obj, settings
from frontend.generate import BadRequest, End, Finish, Request, Result
from frontend.images import ImageError, from_data_url
from frontend.openai_api import EFFORTS as OPENAI_EFFORTS
from frontend.openai_api import with_json_instruction
from frontend.output import Content, Piece, Reasoning, ToolCall, ToolCallStart
from frontend.template import Conversation, Efforts

type JSONObject = dict[str, Any]

log = logging.getLogger("frontend.responses")

_SUMMARIES = ("auto", "concise", "detailed")
_TEXT_PARTS = ("input_text", "output_text", "text")
_UNSUPPORTED = (
    "previous_response_id",
    "conversation",
    "background",
    "background_options",
    "prompt",
    "context_management",
    "max_tool_calls",
    "moderation",
)
_ENCRYPTED = "reasoning.encrypted_content"
"""Clients that keep reasoning themselves ask for this; c0ven returns the reasoning as text instead."""


@dataclass(frozen=True, slots=True)
class Meta:
    """The request fields a response echoes, and what its output is checked against."""

    instructions: str | None
    max_output_tokens: int | None
    temperature: float | None
    top_p: float | None
    tools: list[JSONObject]
    tool_choice: str | None
    parallel_tool_calls: bool
    effort: str | None
    summary: str | None
    format: JSONObject
    metadata: JSONObject | None
    user: str | None
    check_json: bool


def _parts_text(content: object, what: str) -> str:
    """A message's content as text: a string, or the text parts of a list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in array(content, what):
        p = obj(part, what)
        if p.get("type") not in _TEXT_PARTS:
            raise BadRequest(f"{what}: only text parts are supported here, not {p.get('type')!r}")
        parts.append(str(p.get("text", "")))
    return "".join(parts)


def _user_content(content: object, what: str, images: list[bytes]) -> str | list[JSONObject]:
    """A user message's content: text, or the template's items with each image's bytes added to `images`."""
    if content is None or isinstance(content, str):
        return _parts_text(content, what)
    parts = [obj(part, what) for part in array(content, what)]
    if all(p.get("type") in _TEXT_PARTS for p in parts):
        return "".join(str(p.get("text", "")) for p in parts)
    items: list[JSONObject] = []
    for p in parts:
        match p.get("type"):
            case "input_text" | "output_text" | "text":
                items.append({"type": "text", "text": str(p.get("text", ""))})
            case "input_image":
                url = p.get("image_url")
                if not isinstance(url, str):
                    raise BadRequest(f"{what}: an input_image needs image_url; file ids are not supported")
                try:
                    images.append(from_data_url(url))
                except ImageError as exc:
                    raise BadRequest(f"{what}: {exc}") from None
                items.append({"type": "image"})
            case kind:
                raise BadRequest(f"{what}: only text and input_image parts are supported, not {kind!r}")
    return items


def _reasoning_text(item: JSONObject, what: str) -> str:
    """A replayed reasoning item's text: its content, or its summary when the content is empty."""
    for key in ("content", "summary"):
        text: list[str] = []
        for part in array(item.get(key) or [], f"{what}.{key}"):
            p = obj(part, f"{what}.{key}")
            if isinstance(p.get("text"), str):
                text.append(str(p["text"]))
        if text:
            return "".join(text)
    return ""


def _arguments(value: object, what: str) -> JSONObject:
    if isinstance(value, dict):
        return obj(cast(JSONObject, value), what)
    try:
        return obj(json.loads(str(value or "{}")), what)
    except json.JSONDecodeError:
        raise BadRequest(f"{what}: arguments are not JSON") from None


def _messages(raw: object, instructions: str | None, images: list[bytes]) -> list[JSONObject]:
    if raw is None:
        raise BadRequest("input is required")
    out: list[JSONObject] = []
    pending = ""
    if instructions:
        out.append({"role": "system", "content": instructions})

    def assistant() -> JSONObject:
        nonlocal pending
        if out and out[-1]["role"] == "assistant":
            msg = out[-1]
        else:
            msg = {"role": "assistant", "content": ""}
            out.append(msg)
        if pending:
            msg["reasoning_content"] = str(msg.get("reasoning_content", "")) + pending
            pending = ""
        return msg

    def flush() -> None:
        if pending:
            assistant()

    if isinstance(raw, str):
        out.append({"role": "user", "content": raw})
        return out
    items = array(raw, "input")
    if not items:
        raise BadRequest("input is empty")
    for i, item in enumerate(items):
        item = obj(item, f"input[{i}]")
        what = f"input[{i}]"
        kind = item.get("type")
        if kind in (None, "message"):
            match item.get("role"):
                case "system" | "developer":
                    flush()
                    text = _parts_text(item.get("content"), what)
                    if not out:
                        out.append({"role": "system", "content": text})
                    elif out[0]["role"] == "system":
                        first = str(out[0]["content"])
                        out[0]["content"] = f"{first}\n\n{text}" if first and text else first + text
                    else:
                        out.insert(0, {"role": "system", "content": text})
                case "user":
                    flush()
                    out.append({"role": "user", "content": _user_content(item.get("content"), what, images)})
                case "assistant":
                    msg = assistant()
                    msg["content"] = str(msg["content"]) + _parts_text(item.get("content"), what)
                case role:
                    raise BadRequest(f"{what}: unknown role {role!r}")
        elif kind == "reasoning":
            pending += _reasoning_text(item, what)
        elif kind == "function_call":
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise BadRequest(f"{what}: a function_call needs a name")
            call: JSONObject = {"function": {"name": name, "arguments": _arguments(item.get("arguments"), what)}}
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                call["id"] = call_id
            assistant().setdefault("tool_calls", []).append(call)
        elif kind == "function_call_output":
            flush()
            output = item.get("output")
            if not isinstance(output, str):
                output = _user_content(output, f"{what}.output", images)
            message: JSONObject = {"role": "tool", "content": output}
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                message["tool_call_id"] = call_id
            out.append(message)
        else:
            raise BadRequest(f"{what}: item type {kind!r} is not supported")
    flush()
    if not out or (len(out) == 1 and out[0]["role"] == "system"):
        raise BadRequest("input is empty")
    return out


def _tools(raw: object) -> tuple[list[JSONObject], list[JSONObject]]:
    """The template's tools, and the flat ones a response echoes."""
    nested: list[JSONObject] = []
    flat: list[JSONObject] = []
    for i, tool in enumerate(array(raw or [], "tools")):
        tool = obj(tool, f"tools[{i}]")
        if tool.get("type") != "function":
            log.warning("tools[%d]: the server runs no %r tool; skipped", i, tool.get("type"))
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise BadRequest(f"tools[{i}]: a function tool needs a name")
        parameters = obj(tool.get("parameters") or {}, f"tools[{i}].parameters")
        function: JSONObject = {"name": name, "description": tool.get("description", ""), "parameters": parameters}
        echoed: JSONObject = {"type": "function", "name": name, "parameters": parameters}
        if "description" in tool:
            echoed["description"] = tool["description"]
        if "strict" in tool:
            function["strict"] = tool["strict"]
            echoed["strict"] = tool["strict"]
        nested.append({"type": "function", "function": function})
        flat.append(echoed)
    return nested, flat


def _tool_choice(value: object) -> str | None:
    if value is None:
        return None
    if value in ("auto", "none"):
        return str(value)
    raise BadRequest("tool_choice must be 'auto' or 'none': the engine cannot force a call")


def _text_format(text: JSONObject) -> tuple[JSONObject, bool]:
    fmt = obj(text.get("format") or {"type": "text"}, "text.format")
    kind = fmt.get("type")
    if kind == "text":
        return {"type": "text"}, False
    if kind == "json_object":
        return {"type": "json_object"}, True
    if kind == "json_schema":
        if not isinstance(fmt.get("name"), str) or not isinstance(fmt.get("schema"), dict):
            raise BadRequest("text.format needs a name and a schema")
        return fmt, True
    raise BadRequest(f"text.format type {kind!r} is not supported")


def _reasoning(body: JSONObject) -> tuple[str | None, str | None]:
    reasoning = obj(body.get("reasoning") or {}, "reasoning")
    effort = reasoning.get("effort")
    if effort is not None and (not isinstance(effort, str) or effort not in OPENAI_EFFORTS):
        raise BadRequest(f"reasoning.effort {effort!r} is not one of {list(OPENAI_EFFORTS)}")
    summary = reasoning.get("summary")
    if summary is not None and (not isinstance(summary, str) or summary not in _SUMMARIES):
        raise BadRequest(f"reasoning.summary {summary!r} is not one of {list(_SUMMARIES)}")
    return effort, summary


def _include(value: object) -> None:
    for i, item in enumerate(array(value or [], "include")):
        if item != _ENCRYPTED:
            raise BadRequest(f"include[{i}]: only {_ENCRYPTED!r} is accepted")


def parse(body: JSONObject, defaults: protocol.Settings, efforts: Efforts) -> tuple[Request, bool, Meta]:
    """The request, whether it streams, and the fields a response echoes."""
    if body.get("store") not in (None, False):
        raise BadRequest("this server stores no responses; send store false or leave it out")
    for key in _UNSUPPORTED:
        if body.get(key) not in (None, False, [], {}):
            raise BadRequest(f"{key} is not supported: this server stores no responses")
    _include(body.get("include"))
    truncation = body.get("truncation")
    if truncation not in (None, "auto", "disabled"):
        raise BadRequest("truncation must be 'auto' or 'disabled'")
    if truncation == "auto":
        raise BadRequest("truncation 'auto' is not supported: a prompt that fills the context is refused")

    images: list[bytes] = []
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise BadRequest("instructions must be a string")
    messages = _messages(body.get("input"), instructions, images)

    nested, flat = _tools(body.get("tools"))
    choice = _tool_choice(body.get("tool_choice"))
    if choice == "none":
        nested, flat = [], []

    effort, summary = _reasoning(body)
    text = obj(body.get("text") or {}, "text")
    fmt, check_json = _text_format(text)
    if check_json:
        schema = fmt.get("schema") if fmt.get("type") == "json_schema" else None
        instruction = (
            {"type": "json_schema", "json_schema": {"schema": schema}}
            if schema is not None
            else {"type": "json_object"}
        )
        messages = with_json_instruction(messages, instruction)

    conversation = Conversation(
        messages,
        nested or None,
        enable_thinking=False if effort == "none" else None,
        reasoning_effort=efforts.nearest(effort) if effort is not None and effort != "none" else None,
    )
    max_tokens = number(body, "max_output_tokens", int)
    user = body.get("user")
    if user is not None and not isinstance(user, str):
        raise BadRequest("user must be a string")
    metadata = body.get("metadata")
    meta = Meta(
        instructions=instructions,
        max_output_tokens=int(max_tokens) if max_tokens is not None else None,
        temperature=number(body, "temperature", float),
        top_p=number(body, "top_p", float),
        tools=flat,
        tool_choice=choice,
        parallel_tool_calls=boolean(body.get("parallel_tool_calls")) is not False,
        effort=effort,
        summary=summary,
        format=fmt,
        metadata=obj(metadata, "metadata") if metadata is not None else None,
        user=user,
        check_json=check_json,
    )
    values: dict[str, int | float] = {}
    if meta.temperature is not None:
        values["temperature"] = meta.temperature
    if meta.top_p is not None:
        values["top_p"] = meta.top_p
    request = Request(
        conversation,
        settings(defaults, values),
        meta.max_output_tokens,
        (),
        {str(t["name"]): obj(t["parameters"], "parameters") for t in flat} if flat else None,
        tuple(images),
    )
    return request, boolean(body.get("stream")) is True, meta


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _usage(end: End) -> JSONObject:
    return {
        "input_tokens": end.prompt_tokens,
        "input_tokens_details": {"cached_tokens": end.cached_tokens, "cache_write_tokens": 0},
        "output_tokens": end.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": end.prompt_tokens + end.completion_tokens,
        **end.speeds(),
    }


def _reasoning_item(text: str) -> JSONObject:
    return {
        "id": _id("rs"),
        "type": "reasoning",
        "status": "completed",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}] if text else [],
    }


def _text_part(text: str) -> JSONObject:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _message_item(text: str, status: str) -> JSONObject:
    return {
        "id": _id("msg"),
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [_text_part(text)],
    }


def _status(end: End) -> str:
    if end.error is not None or end.finish is Finish.ERROR:
        return "failed"
    if end.finish is Finish.LENGTH:
        return "incomplete"
    if end.finish is Finish.CANCEL:
        return "cancelled"
    return "completed"


def _document(
    rid: str, created: int, status: str, output: list[JSONObject], *, meta: Meta, model: str, end: End | None
) -> JSONObject:
    incomplete = {"reason": "max_output_tokens"} if end is not None and end.finish is Finish.LENGTH else None
    error = None if end is None or end.error is None else {"code": "server_error", "message": end.error}
    return {
        "id": rid,
        "object": "response",
        "created_at": created,
        "completed_at": None if status == "in_progress" else int(time.time()),
        "status": status,
        "background": False,
        "error": error,
        "incomplete_details": incomplete,
        "instructions": meta.instructions,
        "max_output_tokens": meta.max_output_tokens,
        "model": model,
        "output": output,
        "parallel_tool_calls": meta.parallel_tool_calls,
        "previous_response_id": None,
        "reasoning": {"effort": meta.effort, "summary": meta.summary},
        "store": False,
        "temperature": meta.temperature,
        "text": {"format": meta.format},
        "tool_choice": meta.tool_choice or "auto",
        "tools": meta.tools,
        "top_p": meta.top_p,
        "truncation": "disabled",
        "usage": _usage(end) if end is not None else None,
        "user": meta.user,
        "metadata": meta.metadata,
    }


def response(result: Result, model: str, meta: Meta) -> JSONObject:
    """The JSON response, built in the model's item order with the same item objects the stream closes."""
    end = result.end
    assert end is not None
    content = "".join(result.content)
    if meta.check_json and end.finish in (Finish.STOP, Finish.STOP_STRING):
        try:
            json.loads(content)
        except json.JSONDecodeError:
            raise BadRequest("the model's output is not valid JSON") from None
    stream = _Stream(model, meta)
    for piece in result.items:
        stream.piece(piece)
    return stream.document(end)


type SSE = tuple[str, JSONObject]


class _Stream:
    """The typed events of one response, in order, with the output items they build."""

    def __init__(self, model: str, meta: Meta) -> None:
        self.model = model
        self.meta = meta
        self.rid = _id("resp")
        self.created = int(time.time())
        self.sequence = 0
        self.output: list[JSONObject] = []
        self.open: str | None = None
        self.index = -1
        self.item_id = ""
        self.text = ""
        self.call_id = ""
        self.call_name = ""

    def event(self, kind: str, **fields: object) -> SSE:
        data: JSONObject = {"type": kind, "sequence_number": self.sequence, **fields}
        self.sequence += 1
        return kind, data

    def start(self) -> SSE:
        return self.event(
            "response.created",
            response=_document(self.rid, self.created, "in_progress", [], meta=self.meta, model=self.model, end=None),
        )

    def in_progress(self) -> SSE:
        return self.event(
            "response.in_progress",
            response=_document(self.rid, self.created, "in_progress", [], meta=self.meta, model=self.model, end=None),
        )

    def document(self, end: End) -> JSONObject:
        """The final response, closing an open item first so JSON and SSE hold the same output."""
        status = _status(end)
        self._close("completed" if status == "completed" else "incomplete")
        return _document(self.rid, self.created, status, self.output, meta=self.meta, model=self.model, end=end)

    def _close_reasoning(self, status: str) -> list[SSE]:
        item = _reasoning_item(self.text)
        item.update(id=self.item_id, status=status)
        self.output.append(item)
        return [
            self.event(
                "response.reasoning_text.done",
                item_id=self.item_id,
                output_index=self.index,
                content_index=0,
                text=self.text,
            ),
            self.event("response.output_item.done", output_index=self.index, item=item),
        ]

    def _close_message(self, status: str) -> list[SSE]:
        item = _message_item(self.text, status)
        item.update(id=self.item_id)
        self.output.append(item)
        part = _text_part(self.text)
        return [
            self.event(
                "response.output_text.done",
                item_id=self.item_id,
                output_index=self.index,
                content_index=0,
                text=self.text,
                logprobs=[],
            ),
            self.event(
                "response.content_part.done", item_id=self.item_id, output_index=self.index, content_index=0, part=part
            ),
            self.event("response.output_item.done", output_index=self.index, item=item),
        ]

    def _close_call(self, status: str) -> list[SSE]:
        item: JSONObject = {
            "id": self.item_id,
            "type": "function_call",
            "status": status,
            "call_id": self.call_id,
            "name": self.call_name,
            "arguments": self.text,
        }
        self.output.append(item)
        return [
            self.event(
                "response.function_call_arguments.done",
                item_id=self.item_id,
                output_index=self.index,
                arguments=self.text,
            ),
            self.event("response.output_item.done", output_index=self.index, item=item),
        ]

    def _close(self, status: str) -> list[SSE]:
        item_status = "completed" if status == "completed" else "incomplete"
        if self.open == "reasoning":
            out = self._close_reasoning(item_status)
        elif self.open == "message":
            out = self._close_message(item_status)
        elif self.open == "call":
            out = self._close_call(item_status)
        else:
            out = []
        self.open = None
        return out

    def _open_reasoning(self) -> list[SSE]:
        self.index = len(self.output)
        self.item_id = _id("rs")
        self.text = ""
        self.open = "reasoning"
        item: JSONObject = {
            "id": self.item_id,
            "type": "reasoning",
            "status": "in_progress",
            "summary": [],
            "content": [],
        }
        return [self.event("response.output_item.added", output_index=self.index, item=item)]

    def _open_message(self) -> list[SSE]:
        self.index = len(self.output)
        self.item_id = _id("msg")
        self.text = ""
        self.open = "message"
        item: JSONObject = {
            "id": self.item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        part = _text_part("")
        return [
            self.event("response.output_item.added", output_index=self.index, item=item),
            self.event(
                "response.content_part.added", item_id=self.item_id, output_index=self.index, content_index=0, part=part
            ),
        ]

    def _open_call(self, name: str) -> list[SSE]:
        self.index = len(self.output)
        self.item_id = _id("fc")
        self.call_id = _id("call")
        self.call_name = name
        self.text = ""
        self.open = "call"
        item = {
            "id": self.item_id,
            "type": "function_call",
            "status": "in_progress",
            "call_id": self.call_id,
            "name": name,
            "arguments": "",
        }
        return [self.event("response.output_item.added", output_index=self.index, item=item)]

    def piece(self, piece: Piece) -> list[SSE]:
        match piece:
            case Reasoning(text=t):
                out = [] if self.open == "reasoning" else [*self._close("completed"), *self._open_reasoning()]
                self.text += t
                return [
                    *out,
                    self.event(
                        "response.reasoning_text.delta",
                        item_id=self.item_id,
                        output_index=self.index,
                        content_index=0,
                        delta=t,
                    ),
                ]
            case Content(text=t):
                out = [] if self.open == "message" else [*self._close("completed"), *self._open_message()]
                self.text += t
                return [
                    *out,
                    self.event(
                        "response.output_text.delta",
                        item_id=self.item_id,
                        output_index=self.index,
                        content_index=0,
                        delta=t,
                        logprobs=[],
                    ),
                ]
            case ToolCallStart(name=name):
                return [*self._close("completed"), *self._open_call(name)]
            case ToolCall(arguments=arguments):
                out = [] if self.open == "call" else [*self._close("completed"), *self._open_call(piece.name)]
                text = json.dumps(arguments, ensure_ascii=False)
                self.text += text
                return [
                    *out,
                    self.event(
                        "response.function_call_arguments.delta",
                        item_id=self.item_id,
                        output_index=self.index,
                        delta=text,
                    ),
                    *self._close("completed"),
                ]
            case _:  # pyright: ignore[reportUnnecessaryComparison]  # a new Piece must not break a stream
                return []

    def end(self, end: End) -> list[SSE]:
        status = _status(end)
        out = self._close("completed" if status == "completed" else "incomplete")
        if end.error is not None:
            out.append(self.event("error", code="server_error", message=end.error, param=None))
            out.append(self.event("response.failed", response=self.document(end)))
            return out
        kind = "response.incomplete" if status in ("incomplete", "cancelled") else "response.completed"
        out.append(self.event(kind, response=self.document(end)))
        return out


async def stream_events(pieces: AsyncIterator[Piece | End], model: str, meta: Meta) -> AsyncIterator[SSE]:
    """(event type, data) pairs for server-sent events."""
    stream = _Stream(model, meta)
    yield stream.start()
    yield stream.in_progress()
    async for piece in pieces:
        if isinstance(piece, End):
            for event in stream.end(piece):
                yield event
            return
        for event in stream.piece(piece):
            yield event
    for event in stream.end(End(Finish.ERROR, 0, 0, 0, error="the stream ended without an end")):
        yield event

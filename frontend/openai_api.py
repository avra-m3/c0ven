"""OpenAI text and chat completions, streamed and not. Chat supports tools and JSON output.

Beside OpenAI's own fields it takes the ones llama.cpp's and vLLM's servers take: `top_k`, `min_p`,
`repetition_penalty`, `reasoning_content` on assistant messages, and `chat_template_kwargs` (`enable_thinking`,
`reasoning_effort`, `preserve_thinking`). OpenAI's `reasoning_effort` maps onto the nearest level the template
accepts; `none` and `off` turn thinking off. A user message's `image_url` parts are read when they are `data:` URLs
(frontend/images.py), and so are its `video_url` parts (frontend/video.py), as vLLM's server names them.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import protocol
from frontend import tool_calls, video
from frontend.body import array, boolean, number, obj, settings
from frontend.generate import BadRequest, End, Finish, Request, Result
from frontend.images import ImageError, from_data_url
from frontend.output import Content, Piece, Reasoning, ToolCall, ToolCallStart
from frontend.template import Conversation, Efforts, TextParts

type JSONObject = dict[str, Any]

THINKING_OFF = ("none", "off")
EFFORTS = (*THINKING_OFF, "minimal", "low", "medium", "high", "xhigh")
JSON_INSTRUCTION = "Answer with a single JSON value only, with no other text."

_FINISH = {
    Finish.STOP: "stop",
    Finish.STOP_STRING: "stop",
    Finish.LENGTH: "length",
    Finish.TOOL_CALLS: "tool_calls",
    Finish.CANCEL: "stop",
    Finish.ERROR: "error",
}


def _text(content: object, what: str) -> str:
    """A message's content: a string, or text parts. Pictures are refused here: only user messages carry them."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in array(content, what):
        p = obj(part, what)
        if p.get("type") != "text":
            raise BadRequest(f"{what}: only text parts are supported, not {p.get('type')!r}")
        parts.append(str(p.get("text", "")))
    return TextParts(parts)


def _url(part: JSONObject, key: str, what: str) -> str:
    ref = part.get(key)
    url = ref if isinstance(ref, str) else obj(ref, f"{what}.{key}").get("url")
    if not isinstance(url, str):
        raise BadRequest(f"{what}: {key} needs a url")
    return url


def _user_content(content: object, what: str, images: list[bytes], videos: list[bytes]) -> str | list[JSONObject]:
    """A user message's content: text as `_text` reads it, or, with images or videos, the template's list of text,
    image and video items; each image's bytes go to `images`, each video's to `videos`."""
    if content is None or isinstance(content, str):
        return _text(content, what)
    parts = [obj(part, what) for part in array(content, what)]
    if all(p.get("type") == "text" for p in parts):
        return _text(content, what)
    items: list[JSONObject] = []
    for p in parts:
        match p.get("type"):
            case "text":
                items.append({"type": "text", "text": str(p.get("text", ""))})
            case "image_url":
                try:
                    images.append(from_data_url(_url(p, "image_url", what)))
                except ImageError as exc:
                    raise BadRequest(f"{what}: {exc}") from None
                items.append({"type": "image"})
            case "video_url":
                try:
                    videos.append(video.from_data_url(_url(p, "video_url", what)))
                except ImageError as exc:
                    raise BadRequest(f"{what}: {exc}") from None
                items.append({"type": "video"})
            case "input_audio":
                raise BadRequest(f"{what}: input_audio is unavailable; this model has no audio encoder weights")
            case kind:
                raise BadRequest(f"{what}: only text, image_url and video_url parts are supported, not {kind!r}")
    return items


def settings_from(body: JSONObject, defaults: protocol.Settings) -> protocol.Settings:
    values: dict[str, int | float] = {}
    for key, name, kind in (
        ("temperature", "temperature", float),
        ("top_p", "top_p", float),
        ("top_k", "top_k", int),
        ("min_p", "min_p", float),
        ("presence_penalty", "penalty_present", float),
        ("frequency_penalty", "penalty_freq", float),
        ("repetition_penalty", "penalty_repeat", float),
        ("seed", "seed", int),
    ):
        value = number(body, key, kind)
        if value is not None:
            values[name] = value
    if "seed" in values:
        values["seed"] = int(values["seed"]) % 2**64
    return settings(defaults, values)


def _messages(raw: list[Any], images: list[bytes], videos: list[bytes]) -> list[JSONObject]:
    out: list[JSONObject] = []
    pending: list[JSONObject] = []

    def flush() -> None:
        if not pending:
            return
        calls: list[JSONObject] = out[-1].get("tool_calls", []) if out else []
        if any("tool_call_id" in msg for msg in pending):
            results = ((msg.get("tool_call_id", ""), msg) for msg in pending)
            out.extend(tool_calls.ordered_results((c.get("id", "") for c in calls), results, "tool_call", "tool"))
        else:
            # Legacy clients send results in call order without IDs.
            out.extend(pending)
        pending.clear()

    for i, m in enumerate(raw):
        m = obj(m, f"messages[{i}]")
        role = m.get("role")
        what = f"messages[{i}]"
        if role != "tool":
            flush()
        match role:
            case "system" | "developer":
                out.append({"role": "system", "content": _text(m.get("content"), what)})
            case "user":
                out.append({"role": "user", "content": _user_content(m.get("content"), what, images, videos)})
            case "assistant":
                msg: JSONObject = {"role": "assistant", "content": _text(m.get("content"), what)}
                reasoning = m.get("reasoning_content", m.get("reasoning"))
                if isinstance(reasoning, str):
                    msg["reasoning_content"] = reasoning
                calls: list[JSONObject] = []
                for j, c in enumerate(array(m.get("tool_calls") or [], f"{what}.tool_calls")):
                    c = obj(c, f"{what}.tool_calls[{j}]")
                    fn = obj(c.get("function"), f"{what}.tool_calls[{j}].function")
                    calls.append(
                        tool_calls.call(fn.get("name"), fn.get("arguments"), c.get("id"), f"{what}.tool_calls[{j}]")
                    )
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            case "tool":
                msg = {"role": "tool", "content": _text(m.get("content"), what)}
                if "tool_call_id" in m:
                    call_id = m["tool_call_id"]
                    if not isinstance(call_id, str) or not call_id:
                        raise BadRequest(f"{what}: tool_call_id must be a non-empty string")
                    msg["tool_call_id"] = call_id
                pending.append(msg)
            case _:
                raise BadRequest(f"{what}: unknown role {role!r}")
    flush()
    return out


def parse(body: JSONObject, defaults: protocol.Settings, efforts: Efforts) -> tuple[Request, bool]:
    """The request, and whether it streams. `efforts`: the reasoning efforts the model's template accepts."""
    images: list[bytes] = []
    videos: list[bytes] = []
    messages = _messages(array(body.get("messages"), "messages"), images, videos)
    if not messages:
        raise BadRequest("messages is empty")
    tools = [obj(t, "tools[]") for t in array(body.get("tools") or [], "tools")]
    if body.get("tool_choice") == "none":
        tools = []
    kwargs = obj(body.get("chat_template_kwargs") or {}, "chat_template_kwargs")
    effort = kwargs.get("reasoning_effort")
    asked = body.get("reasoning_effort")
    enable = None
    if effort is not None:
        if isinstance(effort, str) and effort in THINKING_OFF:
            effort = None
            enable = False
    elif isinstance(asked, str):
        accepted = EFFORTS + efforts.openai_extra
        if asked not in accepted:
            raise BadRequest(f"reasoning_effort {asked!r} is not one of {sorted(accepted)}")
        if asked in THINKING_OFF:
            enable = False
        else:
            effort = efforts.nearest(asked)
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and cast(JSONObject, fmt).get("type") in ("json_object", "json_schema"):
        json_schema = cast(JSONObject, fmt).get("json_schema")
        schema = cast(JSONObject, json_schema).get("schema") if isinstance(json_schema, dict) else None
        messages = with_json_instruction(messages, schema)
    conversation = Conversation(
        messages,
        tools or None,
        enable_thinking=boolean(kwargs.get("enable_thinking", enable)),
        reasoning_effort=efforts.given(effort),
        preserve_thinking=boolean(kwargs.get("preserve_thinking")),
    )
    stop = body.get("stop")
    stops = (stop,) if isinstance(stop, str) else tuple(str(s) for s in array(stop or [], "stop"))
    max_tokens = number(body, "max_completion_tokens", int)
    if max_tokens is None:
        max_tokens = number(body, "max_tokens", int)
    request = Request(
        conversation,
        settings_from(body, defaults),
        int(max_tokens) if max_tokens is not None else None,
        stops,
        tool_calls.schemas(tools),
        tuple(images),
        tuple(videos),
    )
    return request, bool(body.get("stream"))


def parse_completion(body: JSONObject, defaults: protocol.Settings) -> tuple[Request, bool, bool]:
    """Return one text request, whether to stream and whether to include usage in the stream.
    Use defaults for unset sampling options.
    Invalid prompts and unsupported completion modes raise BadRequest."""
    prefix, suffix = body.get("prompt"), body.get("suffix")
    if not isinstance(prefix, str):
        raise BadRequest("prompt must be a string")
    if suffix is not None and not isinstance(suffix, str):
        raise BadRequest("suffix must be a string")
    for key in ("n", "best_of"):
        if body.get(key) is not None and (type(body[key]) is not int or body[key] != 1):
            raise BadRequest(f"only {key}=1 is supported")
    if body.get("echo") or body.get("logprobs") is not None:
        raise BadRequest("echo and logprobs are not supported")
    streaming = body.get("stream", False)
    if not isinstance(streaming, bool):
        raise BadRequest("stream must be a boolean")
    options = body.get("stream_options")
    usage = False if options is None else obj(options, "stream_options").get("include_usage", False)
    if not isinstance(usage, bool):
        raise BadRequest("stream_options.include_usage must be a boolean")
    limit = body.get("max_tokens")
    if limit is not None and type(limit) is not int:
        raise BadRequest("max_tokens must be an integer")
    stop = body.get("stop")
    stops = (stop,) if isinstance(stop, str) else tuple(array(stop, "stop")) if stop is not None else ()
    if not all(isinstance(s, str) for s in stops):
        raise BadRequest("stop must be a string or an array of strings")
    try:
        for text in (prefix, suffix, *stops):
            if text is not None:
                text.encode("utf-8")
    except UnicodeEncodeError:
        raise BadRequest("prompt, suffix and stop must be valid UTF-8") from None
    request = Request(Conversation([]), settings_from(body, defaults), limit, stops, raw_prompt=(prefix, suffix))
    return request, streaming, usage


def with_json_instruction(messages: list[JSONObject], schema: object = None) -> list[JSONObject]:
    """JSON output is prompted, then checked (as Strata's server does): the instruction goes in the system
    message."""
    instruction = JSON_INSTRUCTION
    if schema is not None:
        instruction += " It must follow this JSON schema: " + json.dumps(schema)
    if messages[0]["role"] == "system":
        content = messages[0]["content"]
        if isinstance(content, TextParts):
            parts = [*content.parts, "\n\n" + instruction]
            for i, part in enumerate(parts):
                parts[i] = part.lstrip()
                if parts[i]:
                    break
            content = TextParts(parts)
        else:
            content = f"{content}\n\n{instruction}".strip()
        first = {**messages[0], "content": content}
        return [first, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def check_json_output(content: str, end: End) -> None:
    """Validate that a completed response's text is valid JSON."""
    if end.finish in (Finish.STOP, Finish.STOP_STRING):
        try:
            json.loads(content)
        except json.JSONDecodeError:
            raise BadRequest("the model's output is not valid JSON") from None


def wants_json(body: JSONObject) -> bool:
    fmt = body.get("response_format")
    return isinstance(fmt, dict) and cast(JSONObject, fmt).get("type") in ("json_object", "json_schema")


def _call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def _call_json(call: ToolCall, index: int) -> JSONObject:
    return {
        "index": index,
        "id": _call_id(),
        "type": "function",
        "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
    }


def _usage(end: End) -> JSONObject:
    return {
        "prompt_tokens": end.prompt_tokens,
        "completion_tokens": end.completion_tokens,
        "total_tokens": end.prompt_tokens + end.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": end.cached_tokens},
        **end.speeds(),
    }


def _completion(model: str) -> JSONObject:
    return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()), "model": model}


def _text_choice(text: str, end: End | None = None) -> JSONObject:
    return {"index": 0, "text": text, "logprobs": None, "finish_reason": _FINISH[end.finish] if end else None}


def completion_response(result: Result, model: str) -> JSONObject:
    """Return the completed text, finish reason and usage for a successful result from model."""
    end = result.end
    assert end is not None
    choice = _text_choice("".join(result.content), end)
    return {**_completion(model), "choices": [choice], "usage": _usage(end)}


async def completion_stream_events(
    pieces: AsyncIterator[Piece | End], model: str, include_usage: bool
) -> AsyncIterator[JSONObject | None]:
    """Yield text chunks for model's pieces, a finish or error and optional usage. None ends the SSE stream."""
    header = _completion(model)
    async for piece in pieces:
        if isinstance(piece, Content):
            yield {**header, "choices": [_text_choice(piece.text)]}
        elif isinstance(piece, End):
            if piece.error is not None:
                yield {"error": {"message": piece.error, "type": "server_error"}}
            yield {**header, "choices": [_text_choice("", piece)]}
            if include_usage:
                yield {**header, "choices": [], "usage": _usage(piece)}
    yield None


def response(result: Result, model: str, check_json: bool) -> JSONObject:
    end = result.end
    assert end is not None
    content = "".join(result.content)
    if check_json:
        check_json_output(content, end)
    message: JSONObject = {"role": "assistant", "content": content or None}
    if result.reasoning:
        message["reasoning_content"] = "".join(result.reasoning)
    if result.calls:
        message["tool_calls"] = [_call_json(c, i) for i, c in enumerate(result.calls)]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": _FINISH[end.finish]}],
        "usage": _usage(end),
    }


async def stream_events(
    pieces: AsyncIterator[Piece | End], model: str, include_usage: bool
) -> AsyncIterator[JSONObject | None]:
    """Chunks for server-sent events; None marks the end (`data: [DONE]`)."""
    rid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def chunk(delta: JSONObject, finish: str | None = None) -> JSONObject:
        return {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    async for piece in pieces:
        match piece:
            case Reasoning(text=t):
                yield chunk({"reasoning_content": t})
            case Content(text=t):
                yield chunk({"content": t})
            case ToolCallStart(name=name):
                call = {
                    "index": calls,
                    "id": _call_id(),
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }
                yield chunk({"tool_calls": [call]})
            case ToolCall(arguments=arguments):
                arguments = json.dumps(arguments, ensure_ascii=False)
                yield chunk({"tool_calls": [{"index": calls, "function": {"arguments": arguments}}]})
                calls += 1
            case End():
                if piece.error is not None:
                    yield {"error": {"message": piece.error, "type": "server_error"}}
                yield chunk({}, _FINISH[piece.finish])
                if include_usage:
                    yield {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": _usage(piece),
                    }
    yield None

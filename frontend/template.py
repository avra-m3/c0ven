"""The chat template (ADR-0004: `jinja2`, with the model's own template). Nano inserts Tekken controls by ID.

The template is the GGUF's `tokenizer.chat_template` or the model's `chat_template.jinja`, rendered as Hugging Face's
`apply_chat_template` renders it: a sandbox, `trim_blocks` and `lstrip_blocks`, a `tojson` that keeps non-ASCII text
and does not escape HTML, and `raise_exception`. What the template does is in spec/MODEL_IO.md, section 4.2. The
reasoning efforts it accepts are found by rendering one message with each.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, NoReturn, cast

from jinja2 import TemplateError, meta, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from frontend.output import ToolCallFormat, call_format
from frontend.prompt_segments import PromptSegments, mark_qwen4_data
from frontend.tokenizer import decode, encode

type JSON = Any

LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
"""The reasoning-effort levels a template is tried with, lowest first."""
_PROBE: list[dict[str, JSON]] = [{"role": "user", "content": "Hi"}]


class TemplateFailed(ValueError):
    """The template refused the conversation (its own `raise_exception`, or a render error)."""


class _Generation(Extension):
    """Render the marked assistant text. Inference does not need its training mask."""

    tags = {"generation"}  # noqa: RUF012 -- Jinja extensions declare their tags on the class.

    def parse(self, parser: Parser) -> nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller: Callable[[], str]) -> str:
        return caller()


def _raise(message: str) -> NoReturn:
    raise TemplateFailed(message)


def _tojson(value: JSON, indent: int | None = None, ensure_ascii: bool = False, sort_keys: bool = False) -> str:
    return json.dumps(value, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys)


class TextParts(str):
    """Joined text with the original blocks for separate encoding. String operations drop the block boundaries."""

    parts: tuple[str, ...]

    def __new__(cls, parts: Iterable[str]) -> TextParts:
        blocks = tuple(parts)
        result = super().__new__(cls, "".join(blocks))
        result.parts = blocks
        return result


@dataclass(frozen=True, slots=True)
class Conversation:
    """What the template is given. `messages` and `tools` are in the OpenAI shape the template expects."""

    messages: list[dict[str, JSON]]
    tools: list[dict[str, JSON]] | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | int | None = None
    preserve_thinking: bool | None = None
    add_generation_prompt: bool = True


@dataclass(frozen=True, slots=True)
class Efforts:
    """The reasoning efforts a template accepts: `levels`, some of `LEVELS` in their order, and `integers`, whether it
    accepts an integer."""

    levels: tuple[str, ...]
    integers: bool
    openai_extra: tuple[str, ...] = ()
    """Additional top-level OpenAI request values accepted by this model."""

    def nearest(self, level: str) -> str | None:
        """The accepted level nearest to `level`, one of `LEVELS`; of two as near, the higher. None when the template
        accepts no level."""
        at = LEVELS.index(level)
        return max(self.levels, key=lambda a: (-abs(LEVELS.index(a) - at), LEVELS.index(a)), default=None)

    def given(self, value: object) -> str | int | None:
        """A client's own `chat_template_kwargs.reasoning_effort`: a string as it is, an integer only when the template
        accepts integers, anything else left out."""
        if isinstance(value, str):
            return value
        if isinstance(value, int) and not isinstance(value, bool) and self.integers:
            return value
        return None


class TekkenTemplate:
    """Nano's text chat. Insert controls by id so a message cannot supply a delimiter."""

    source = "Tekken v15"
    efforts = Efforts(("low", "high", "max"), integers=False, openai_extra=("max",))

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.eos = self._id("</s>")
        self.think = self._id("[THINK]")
        self.end_think = self._id("[/THINK]")

    def _id(self, spelling: str) -> int:
        token = self.tokenizer.token_to_id(spelling)
        if token is None:
            raise TemplateFailed(f"missing Tekken control {spelling}")
        return token

    def ids(self, c: Conversation) -> list[int]:
        """Encode text turns with model settings. Unsupported efforts, tools and roles raise TemplateFailed."""
        if c.tools or any(m.get("tool_calls") or m["role"] == "tool" for m in c.messages):
            raise TemplateFailed("Nano supports text chat without tools")
        effort = "low" if c.enable_thinking is False else c.reasoning_effort or "high"
        if effort not in self.efforts.levels:
            raise TemplateFailed("Nano reasoning_effort must be low, high or max")
        ids = [self._id("<s>")]

        def text_of(content: object) -> str:
            if content is None:
                return ""
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for part in cast(list[object], content):
                    if isinstance(part, str):
                        parts.append(part)
                        continue
                    if isinstance(part, dict):
                        block = cast(dict[object, object], part)
                        text = block.get("text")
                        if block.get("type") == "text" and isinstance(text, str):
                            parts.append(text)
                            continue
                    raise TemplateFailed("Nano supports text content only")
                return "".join(parts)
            raise TemplateFailed("Nano supports text content only")

        def block(tag: str, text: str) -> None:
            ids.append(self._id(f"[{tag}]"))
            ids.extend(encode(self.tokenizer, text))
            ids.append(self._id(f"[/{tag}]"))

        messages = c.messages
        if messages and messages[0]["role"] == "system":
            block("SYSTEM_PROMPT", text_of(messages[0].get("content")))
            messages = messages[1:]
        block("MODEL_SETTINGS", json.dumps({"reasoning_effort": effort}))
        for m in messages:
            if m["role"] == "user":
                block("INST", text_of(m.get("content")))
            elif m["role"] == "assistant":
                if c.preserve_thinking and m.get("reasoning_content"):
                    block("THINK", text_of(m["reasoning_content"]))
                ids.extend(encode(self.tokenizer, text_of(m.get("content"))))
                ids.append(self.eos)
            else:
                raise TemplateFailed("Nano accepts a system message only at the start")
        return ids

    def render(self, c: Conversation) -> str:
        """Return the prompt with its controls visible. See ids for validation errors."""
        return decode(self.tokenizer, self.ids(c))


class ChatTemplate:
    def __init__(self, source: str, *, qwen4: bool = True) -> None:
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _Generation]
        )
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise  # pyright: ignore[reportArgumentType]
        self.source = source
        self.tool_calls: ToolCallFormat = call_format(source)
        """The format the template teaches the model to write tool calls in."""
        parsed = env.parse(source)
        self._variables = meta.find_undeclared_variables(parsed)
        self.segmented = qwen4 and mark_qwen4_data(parsed)
        self._template = env.from_string(parsed)
        self.efforts = self._efforts()
        """The reasoning efforts the template accepts."""

    def _accepts(self, effort: str | int | None) -> bool:
        try:
            self.render(Conversation(_PROBE, enable_thinking=True, reasoning_effort=effort))
        except Exception:  # Any failure means not accepted, so the probe never stops a load.
            return False
        return True

    def _efforts(self) -> Efforts:
        if not self._accepts(None):
            # The template refuses the probe's message itself, so the probe tells nothing: each request's effort goes
            # to the template as asked.
            return Efforts(LEVELS, integers=True)
        return Efforts(tuple(level for level in LEVELS if self._accepts(level)), self._accepts(1))

    def render(self, c: Conversation) -> str:
        variables: dict[str, JSON] = {"messages": c.messages, "add_generation_prompt": c.add_generation_prompt}
        if c.tools:
            variables["tools"] = c.tools
        # Undefined and false differ to the template ("enable_thinking is undefined or enable_thinking is true"),
        # so a setting the client did not give is left out.
        for key in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
            value = getattr(c, key)
            if value is not None:
                variables[key] = value
        # A template with `drop_thinking` (default true) drops earlier turns' reasoning unless told not to.
        if c.preserve_thinking is not None and "drop_thinking" in self._variables:
            variables["drop_thinking"] = not c.preserve_thinking
        try:
            if self.segmented:
                segments = PromptSegments()
                variables["messages"] = [
                    {**m, "content": list(content.parts)} if isinstance(content := m.get("content"), TextParts) else m
                    for m in c.messages
                ]
                return segments.finish(self._template.render(**variables, prompt_segments=segments))
            return self._template.render(**variables)
        except TemplateFailed:
            raise
        except TemplateError as exc:
            raise TemplateFailed(str(exc)) from None

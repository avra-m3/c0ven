"""The chat template (ADR-0004: `jinja2`, with the model's own template). Nano inserts Tekken controls by ID.

The template is the GGUF's `tokenizer.chat_template` or the model's `chat_template.jinja`, rendered as Hugging Face's
`apply_chat_template` renders it: a sandbox, `trim_blocks` and `lstrip_blocks`, a `tojson` that keeps non-ASCII text
and does not escape HTML, and `raise_exception`. What the template does is in spec/MODEL_IO.md, section 4.2. The
reasoning efforts it accepts are found by rendering one message with each.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NoReturn, cast

from jinja2 import TemplateError, meta, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from frontend.output import Control, OutputParser, ToolCallFormat, call_format
from frontend.prompt_segments import PromptSegments, mark_qwen4_data
from frontend.tokenizer import decode, encode, think_end_control

type JSON = Any
type Schemas = Mapping[str, Mapping[str, JSON]] | None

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


class _Boundary(str):
    """A BOS or EOS variable remains a string in template expressions until direct output."""


class _ControlLiterals:
    """Mark controls in template text without changing the strings used in expressions."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._ids = {t.content: i for i, t in tokenizer.get_added_tokens_decoder().items() if t.special and t.content}
        self._spellings = {i: s for s, i in self._ids.items()}
        nonce = secrets.token_hex(16)
        self._prefix = f"\0{nonce}:"
        self._delimiter = re.compile(self._prefix + r"(\d+)\x00")
        self._json_delimiter = re.compile(r"\\u0000" + nonce + r":(\d+)\\u0000")
        spellings = sorted(self._ids, key=len, reverse=True)
        self._tokens = re.compile("|".join(map(re.escape, spellings)) or r"(?!)")

    def finalize(self, value: object) -> object:
        return self.mark(value) if isinstance(value, _Boundary) else value

    def mark(self, text: str) -> str:
        return self._tokens.sub(lambda m: f"{self._prefix}{self._ids[m[0]]}\0", text)

    def tojson(
        self, value: JSON, indent: int | None = None, ensure_ascii: bool = False, sort_keys: bool = False
    ) -> str:
        # A captured template block can contain markers. Inside JSON these are text, not control IDs.
        return self._json_delimiter.sub(
            lambda m: _tojson(self._spellings[int(m[1])], ensure_ascii=ensure_ascii)[1:-1],
            _tojson(value, indent, ensure_ascii, sort_keys),
        )

    def ids(self, tokenizer: Tokenizer, rendered: str) -> tuple[list[int], int | None]:
        ids: list[int] = []
        last: int | None = None
        for index, part in enumerate(self._delimiter.split(rendered)):
            if index % 2:
                last = int(part)
                ids.append(last)
            elif part:
                ids.extend(encode(tokenizer, part))
                if last is not None and not part.isspace():
                    last = None
        return ids, last


class TekkenTemplate:
    """Render v15 prompts by ID or with an optional Jinja source. The tokenizer must treat control
    spellings in data as ordinary text. Missing controls raise TemplateFailed."""

    efforts = Efforts(("low", "high", "max"), integers=False, openai_extra=("max",))

    def __init__(self, tokenizer: Tokenizer, source: str | None = None) -> None:
        self.tokenizer = tokenizer
        self.eos = self._id("</s>")
        self.think = self._id("[THINK]")
        self.end_think = self._id("[/THINK]")
        self._call = self._id("[TOOL_CALLS]")
        self._arguments = self._id("[ARGS]")
        self.source = source if source is not None else "Tekken v15"
        self._custom: ChatTemplate | None = None
        if source is not None:
            self._literals = _ControlLiterals(tokenizer)
            self._custom = ChatTemplate(source, qwen4=False, literals=self._literals)
            self.efforts = replace(self._custom.efforts, openai_extra=("max",))

    def _id(self, spelling: str) -> int:
        token = self.tokenizer.token_to_id(spelling)
        if token is None:
            raise TemplateFailed(f"missing Tekken control {spelling}")
        return token

    def parser(self, tokenizer: Tokenizer, thinking: bool, schemas: Schemas) -> OutputParser:
        """Build a parser for a prompt ending inside reasoning if thinking. With schemas, read JSON calls by ID."""
        controls = {self.think: Control.THINK, self.end_think: Control.END_THINK}
        if schemas is not None:
            controls[self._call] = Control.CALL
            controls[self._arguments] = Control.ARGUMENTS
        return OutputParser(thinking, schemas, tools=False, reasoning_by_id=True, controls=controls)

    def ids(self, c: Conversation) -> list[int]:
        """Encode a conversation. Invalid efforts, content, roles or a template refusal raise TemplateFailed."""
        return self.prompt(c)[0]

    def fim_ids(self, prefix: str, suffix: str | None = None) -> list[int]:
        """Encode raw prefix text after BOS. A suffix, even empty, selects Tekken infilling.
        Missing or misplaced controls raise TemplateFailed. Both strings are ordinary text."""
        ids = [self._id("<s>")]
        if suffix is not None:
            before, after = self._id("[PREFIX]"), self._id("[SUFFIX]")
            if (before, after) != (14, 16):
                raise TemplateFailed("unexpected Tekken infilling controls")
            # mistral-common v15 puts the suffix first. The model continues the prefix directly.
            ids.extend((after, *encode(self.tokenizer, suffix), before))
        ids.extend(encode(self.tokenizer, prefix))
        return ids

    def prompt(self, c: Conversation) -> tuple[list[int], bool]:
        """Return the conversation IDs and whether the last non-whitespace output opens reasoning.
        Preserve trailing whitespace. Invalid inputs raise TemplateFailed as in ids."""
        if self._custom is None:
            ids = self._native(c)
            last = ids[-1]
        else:
            ids, last = self._literals.ids(self.tokenizer, self._custom.render(c))
        if c.enable_thinking is False and c.add_generation_prompt:
            # Close the reasoning block unless the template already does.
            if last != self.end_think:
                if last != self.think:
                    ids.append(self.think)
                ids.append(self.end_think)
            return ids, False
        return ids, last == self.think

    def _native(self, c: Conversation) -> list[int]:
        effort = None if c.enable_thinking is False else c.reasoning_effort or "high"
        if effort == "medium":
            effort = self.efforts.nearest("medium")
        if effort is not None and effort not in self.efforts.levels:
            raise TemplateFailed("Nano reasoning_effort must be low, medium, high or max")
        ids = [self._id("<s>")]

        def content(value: object, media: bool = False) -> None:
            parts: list[object] = cast(list[object], value) if isinstance(value, list) else [value]
            for part in parts:
                if part is None:
                    continue
                if isinstance(part, str):
                    ids.extend(encode(self.tokenizer, part))
                    continue
                if isinstance(part, dict):
                    item = cast(dict[str, object], part)
                    if item.get("type") == "text" and isinstance(text := item.get("text"), str):
                        ids.extend(encode(self.tokenizer, text))
                        continue
                    if media and item.get("type") == "image":
                        ids.append(self._id("[IMG]"))
                        continue
                raise TemplateFailed("unsupported message content")

        def block(tag: str, value: object) -> None:
            ids.append(self._id(f"[{tag}]"))
            content(value, tag in ("INST", "TOOL_RESULTS"))
            ids.append(self._id(f"[/{tag}]"))

        def settings() -> None:
            definitions: list[dict[str, JSON]] = []
            for tool in c.tools or ():
                fn = tool["function"]
                spec: dict[str, JSON] = {
                    "name": fn["name"],
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or {},
                }
                definitions.append({"type": "function", "function": spec})
            if definitions:
                block("AVAILABLE_TOOLS", _tojson(definitions))
            block("MODEL_SETTINGS", _tojson({"reasoning_effort": effort}))

        settings_pending = True
        for m in c.messages:
            if m["role"] == "system":
                block("SYSTEM_PROMPT", m.get("content"))
                continue
            if settings_pending:
                settings()
                settings_pending = False
            if m["role"] == "user":
                block("INST", m.get("content"))
            elif m["role"] == "assistant":
                if c.preserve_thinking and m.get("reasoning_content"):
                    block("THINK", m["reasoning_content"])
                content(m.get("content"))
                for call in m.get("tool_calls", []):
                    fn = call["function"]
                    ids.append(self._call)
                    content(fn["name"])
                    ids.append(self._arguments)
                    content(_tojson(fn["arguments"]))
                ids.append(self.eos)
            elif m["role"] == "tool":
                block("TOOL_RESULTS", m.get("content"))
            else:
                raise TemplateFailed(f"unsupported Tekken message role {m['role']!r}")
        if settings_pending:
            settings()
        return ids

    def render(self, c: Conversation) -> str:
        """Return the prompt with its controls visible. See ids for validation errors."""
        return decode(self.tokenizer, self.ids(c))


class ChatTemplate:
    """Compile a sandboxed Jinja source. With qwen4, recognize its segmented macros. Optional literals mark
    control tokens in template text. Jinja parse errors propagate at load."""

    def __init__(self, source: str, *, qwen4: bool = True, literals: _ControlLiterals | None = None) -> None:
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _Generation]
        )
        env.filters["tojson"] = _tojson if literals is None else literals.tojson
        env.globals["raise_exception"] = _raise  # pyright: ignore[reportArgumentType]
        self.source = source
        self.tool_calls: ToolCallFormat = call_format(source)
        """The format the template teaches the model to write tool calls in."""
        parsed = env.parse(source)
        if literals is not None:
            variables = cast(dict[str, JSON], env.globals)
            variables["bos_token"] = _Boundary("<s>")
            variables["eos_token"] = _Boundary("</s>")
            env.finalize = literals.finalize
            for data in parsed.find_all(nodes.TemplateData):
                data.data = literals.mark(data.data)
        self._variables = meta.find_undeclared_variables(parsed)
        self.segmented = qwen4 and mark_qwen4_data(parsed)
        self._template = env.from_string(parsed)
        self.efforts = self._efforts()
        """The reasoning efforts the template accepts."""

    def parser(self, tokenizer: Tokenizer, thinking: bool, schemas: Schemas) -> OutputParser:
        """Read the template's text call format when schemas are supplied. Use a special close ID for
        prompts ending in reasoning when the tokenizer has one."""
        close = think_end_control(tokenizer) if thinking else None
        return OutputParser(
            thinking,
            schemas,
            tools=schemas is not None,
            call_format=self.tool_calls,
            reasoning_by_id=close is not None,
            controls={close: Control.END_THINK} if close is not None else {},
        )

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

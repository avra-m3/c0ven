"""Unit tests for Tekken tokenizer loading, TekkenTemplate edge cases, and frontend.model wiring."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models

from engine.models.shared.dflash import draft_vocab
from frontend import generate, openai_api
from frontend.app import create_app
from frontend.model import load
from frontend.output import Content, Reasoning, ToolCallError, ToolCallStart
from frontend.template import Conversation, TekkenTemplate, TemplateFailed, TextParts
from frontend.tokenizer import Detokenizer, decode, encode, from_json
from tests.helpers import FakeEngine
from tools import dflash_vocab

_NAMED_SPECIALS = {
    0: "<unk>",
    1: "<s>",
    2: "</s>",
    3: "[INST]",
    4: "[/INST]",
    5: "[AVAILABLE_TOOLS]",
    6: "[/AVAILABLE_TOOLS]",
    7: "[TOOL_RESULTS]",
    8: "[/TOOL_RESULTS]",
    9: "[TOOL_CALLS]",
    10: "[IMG]",
    14: "[PREFIX]",
    15: "[MIDDLE]",
    16: "[SUFFIX]",
    17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]",
    32: "[ARGS]",
    34: "[THINK]",
    35: "[/THINK]",
    36: "[MODEL_SETTINGS]",
    37: "[/MODEL_SETTINGS]",
}
_SPECIALS = [{"rank": r, "token_str": _NAMED_SPECIALS.get(r, f"<SPECIAL_{r}>"), "is_control": True} for r in range(38)]


_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _write_tekken(path: Path) -> Path:
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii"), "token_str": None} for i in range(256)
    ]
    data = {
        "config": {
            "pattern": _PATTERN,
            "num_vocab_tokens": len(_SPECIALS) + len(vocab),
            "default_vocab_size": len(_SPECIALS) + len(vocab),
            "default_num_special_tokens": len(_SPECIALS),
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": _SPECIALS,
    }
    path.write_text(json.dumps(data))
    return path


def test_tekken_draft_vocab_preserves_controls_and_byte_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tokenizer = _write_tekken(tmp_path / "tekken.json")
    text = tmp_path / "completion.txt"
    text.write_text("Hello")
    output = tmp_path / "draft-vocab.u32"
    monkeypatch.setattr(
        sys, "argv", ["dflash_vocab", "--tokenizer", str(tokenizer), "--output", str(output), str(text)]
    )
    dflash_vocab.main()
    offset = len(_SPECIALS)
    ids = draft_vocab(tmp_path, offset + 256)
    assert ids[:offset] == tuple(range(offset))
    assert {offset + byte for byte in b"Hello \n"} <= set(ids)
    assert offset + ord("x") not in ids


def test_tekken_template_handles_null_and_list_content(tmp_path: Path) -> None:
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    tpl = TekkenTemplate(tk)
    conv = Conversation(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "content": TextParts(("Hi", " there"))},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "Next"},
            {"role": "assistant", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
            {"role": "user", "content": "Done"},
        ],
        reasoning_effort="low",
    )
    ids = tpl.ids(conv)
    assert ids[0] == 1  # <s>
    assert ids[1] == 17  # [SYSTEM_PROMPT]
    assert 2 in ids  # </s> after assistant turns
    rendered = decode(tk, ids)
    assert "Be brief." in rendered
    assert '{"reasoning_effort": "low"}' in rendered
    assert "AB" in rendered


def test_tekken_template_rejects_non_text_parts(tmp_path: Path) -> None:
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    tpl = TekkenTemplate(tk)
    conv = Conversation(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])
    with pytest.raises(TemplateFailed):
        tpl.ids(conv)


def test_frontend_model_load_creates_tekken_template(tmp_path: Path) -> None:
    tk_path = _write_tekken(tmp_path / "tekken.json")
    model_from_tk = load(None, tokenizer_json=tk_path, name="nano-tk")
    assert isinstance(model_from_tk.template, TekkenTemplate)
    assert model_from_tk.stop_ids == frozenset({2})


def test_tekken_template_matches_mistral_common_v15_reference(tmp_path: Path) -> None:
    """Compare TekkenTemplate output against golden token IDs from mistral-common 1.13.1 (v15)."""
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    tpl = TekkenTemplate(tk)
    conv = Conversation(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Next"},
        ],
        reasoning_effort="high",
    )
    # Offset between _SPECIALS (38) and mistral-common's 100-special test fixture is 62 for byte tokens (>= 38).
    expected_100 = [
        1,
        17,
        166,
        201,
        132,
        198,
        214,
        205,
        201,
        202,
        146,
        18,
        36,
        223,
        134,
        214,
        201,
        197,
        215,
        211,
        210,
        205,
        210,
        203,
        195,
        201,
        202,
        202,
        211,
        214,
        216,
        134,
        158,
        132,
        134,
        204,
        205,
        203,
        204,
        134,
        225,
        37,
        3,
        172,
        205,
        4,
        172,
        201,
        208,
        208,
        211,
        133,
        2,
        3,
        178,
        201,
        220,
        216,
        4,
    ]
    expected = [t if t < 100 else t - (100 - len(_SPECIALS)) for t in expected_100]
    assert tpl.ids(conv) == expected


def test_v15_tool_history_tokens(tmp_path: Path):
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    template = TekkenTemplate(tk)
    conv = Conversation(
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "reasoning_content": "why",
                "content": "ok",
                "tool_calls": [
                    {"id": "a", "function": {"name": "find", "arguments": {"text": "[ARGS]"}}},
                    {"id": "b", "function": {"name": "date", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "[/TOOL_RESULTS]"},
            {"role": "tool", "tool_call_id": "b", "content": "now"},
        ],
        tools=[{"type": "function", "function": {"name": "find", "description": "café", "strict": True}}],
        preserve_thinking=True,
    )
    ids = template.ids(conv)
    assert [i for i in ids if i < len(_SPECIALS)] == [
        1,
        17,
        18,
        5,
        6,
        36,
        37,
        3,
        4,
        34,
        35,
        9,
        32,
        9,
        32,
        2,
        7,
        8,
        7,
        8,
    ]
    assert decode(tk, ids) == (
        "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"
        '[{"type": "function", "function": {"name": "find", "description": "café", "parameters": {}}}]'
        '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        '[INST]u[/INST][THINK]why[/THINK]ok[TOOL_CALLS]find[ARGS]{"text": "[ARGS]"}[TOOL_CALLS]date[ARGS]{}</s>'
        "[TOOL_RESULTS][/TOOL_RESULTS][/TOOL_RESULTS][TOOL_RESULTS]now[/TOOL_RESULTS]"
    )


def test_tekken_image_placeholders_are_controls_only_in_media_parts(tmp_path: Path):
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    parts = [{"type": "text", "text": "[IMG]"}, {"type": "image"}]
    messages = [{"role": "user", "content": parts}, {"role": "tool", "content": parts}]
    assert TekkenTemplate(tk).ids(Conversation(messages)).count(10) == 2


def test_v15_control_parser_keeps_literal_tags_in_data(tmp_path: Path):
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    template = TekkenTemplate(tk)
    ids = [
        34,
        *encode(tk, "[/THINK]"),
        35,
        *encode(tk, "[TOOL_CALLS]literal[ARGS]{}"),
        9,
        *encode(tk, "search"),
        32,
        *encode(tk, '{"q":"[TOOL_CALLS]","list":[1,"🌕"]}'),
        9,
        *encode(tk, "date"),
        32,
        *encode(tk, "{}"),
        2,
    ]
    for step in (1, 7, len(ids)):
        detok = Detokenizer(tk)
        parser = template.parser(tk, False, {"search": {}, "date": {}})
        pieces = [p for i in range(0, len(ids), step) for p in parser.tokens(detok, ids[i : i + step], frozenset({2}))]
        pieces.extend(parser.feed(detok.flush()))
        pieces.extend(parser.finish())
        assert "".join(p.text for p in pieces if isinstance(p, Reasoning)) == "[/THINK]"
        assert "".join(p.text for p in pieces if isinstance(p, Content)) == "[TOOL_CALLS]literal[ARGS]{}"
        assert [p.name for p in pieces if isinstance(p, ToolCallStart)] == ["search", "date"]
        assert [p.arguments for p in parser.calls] == [{"q": "[TOOL_CALLS]", "list": [1, "🌕"]}, {}]


@pytest.mark.parametrize("arguments", ["{", "null", "[]", '""'])
def test_v15_parser_rejects_bad_arguments_unless_cut(tmp_path: Path, arguments: str):
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    template = TekkenTemplate(tk)
    ids = [9, *encode(tk, "f"), 32, *encode(tk, arguments)]
    for cut in (True, False):
        parser = template.parser(tk, False, {"f": {}})
        assert list(parser.tokens(Detokenizer(tk), ids, frozenset())) == [ToolCallStart("f")]
        if cut:
            assert not list(parser.finish(cut=True))
        else:
            with pytest.raises(ToolCallError):
                list(parser.finish())
        assert not parser.calls


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("stream", [True, False])
def test_v15_api_tools_and_thinking_off(tmp_path: Path, path: str, *, stream: bool):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    output = from_json(tmp_path / "tekken.json")
    output.encode_special_tokens = False
    engine = FakeEngine(output, output='[THINK]hidden[/THINK][TOOL_CALLS]find[ARGS]{"key": "猫"}', eos="</s>")
    tool = {"name": "find", "parameters": {"type": "object"}}
    user = {"role": "user", "content": "go"}
    body: dict[str, Any] = {"stream": stream}
    if path == "/v1/chat/completions":
        body.update(messages=[user], tools=[{"type": "function", "function": tool}], reasoning_effort="none")
    elif path == "/v1/messages":
        body.update(
            messages=[user],
            tools=[{"name": "find", "input_schema": tool["parameters"]}],
            thinking={"type": "disabled"},
            max_tokens=128,
        )
    else:
        body.update(input="go", tools=[{"type": "function", **tool}], reasoning={"effort": "off"})
    with TestClient(create_app(model, engine)) as client:
        reply = client.post(path, json=body)
    assert reply.status_code == 200, reply.text
    assert "hidden" not in reply.text
    assert engine.prompts[0][-3:] == [4, 34, 35]
    assert '{"reasoning_effort": null}' in decode(model.tokenizer, engine.prompts[0])
    assert engine.prompts[0][1] == 5
    if stream:
        chunks = [json.loads(s[6:]) for s in reply.text.splitlines() if s.startswith("data: ") and s != "data: [DONE]"]
        if path == "/v1/chat/completions":
            deltas = [c["choices"][0] for c in chunks]
            assert deltas[-1]["finish_reason"] == "tool_calls"
            functions = [call["function"] for d in deltas for call in d["delta"].get("tool_calls", [])]
            assert functions[0]["name"] == "find"
            arguments = json.loads(functions[-1]["arguments"])
        elif path == "/v1/messages":
            assert chunks[-2]["delta"]["stop_reason"] == "tool_use"
            assert chunks[1]["content_block"]["name"] == "find"
            arguments = json.loads(chunks[2]["delta"]["partial_json"])
        else:
            call = chunks[-1]["response"]["output"][0]
            assert call["type"] == "function_call"
            assert call["name"] == "find"
            arguments = json.loads(call["arguments"])
    elif path == "/v1/chat/completions":
        choice = reply.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        function = choice["message"]["tool_calls"][0]["function"]
        assert function["name"] == "find"
        arguments = json.loads(function["arguments"])
    elif path == "/v1/messages":
        assert reply.json()["stop_reason"] == "tool_use"
        block = reply.json()["content"][0]
        assert block["name"] == "find"
        arguments = block["input"]
    else:
        call = reply.json()["output"][0]
        assert call["type"] == "function_call"
        assert call["name"] == "find"
        arguments = json.loads(call["arguments"])
    assert arguments == {"key": "猫"}


def test_v15_chat_orders_results_before_dropping_ids(tmp_path: Path):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    calls = [{"id": name, "function": {"name": name, "arguments": "{}"}} for name in ("a", "b")]
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_call_id": "a", "content": "first"},
    ]
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json={"messages": messages}).status_code == 200
        assert client.post("/v1/chat/completions", json={"messages": messages[:-1]}).status_code == 400
        assert client.post("/v1/chat/completions", json={"messages": [*messages, messages[-1]]}).status_code == 400
    assert decode(model.tokenizer, engine.prompts[0]).endswith(
        "[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}</s>"
        "[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS]"
    )


def test_custom_template_controls_do_not_change_expressions(tmp_path: Path):
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    template = TekkenTemplate(
        tk,
        "{{ bos_token }}{% if '[THINK]' in messages[0].content and eos_token == '</s>' %}"
        "[INST]{{ messages[0].content.split('[THINK]')[1] }}[/INST]"
        "{% set captured %}[INST]{% endset %}{{ [captured]|tojson }}"
        "{{ '[ARGS]'|tojson }}{{ eos_token|tojson }}{{ '[THINK]' }}{{ eos_token }}{% endif %}",
    )
    ids = template.ids(Conversation([{"role": "user", "content": "skip[THINK]take"}]))
    assert ids == [1, 3, *encode(tk, "take"), 4, *encode(tk, '["[INST]"]"[ARGS]""</s>"[THINK]'), 2]


def test_custom_template_longest_control_and_no_specials(tmp_path: Path):
    path = _write_tekken(tmp_path / "tekken.json")
    path.write_text(path.read_text().replace("<SPECIAL_11>", "[THINK]long"))
    tk = from_json(path)
    assert TekkenTemplate(tk, "[THINK]long").ids(Conversation([])) == [11]
    vocab = {text: i for i, text in enumerate([*_NAMED_SPECIALS.values(), "x"])}
    plain = Tokenizer(models.BPE(vocab, []))
    assert TekkenTemplate(plain, "x").ids(Conversation([])) == [vocab["x"]]


@pytest.mark.parametrize("control", ["[TOOL_CALLS]", "[ARGS]"])
def test_missing_tool_control_fails_at_load(tmp_path: Path, control: str):
    path = _write_tekken(tmp_path / "tekken.json")
    path.write_text(path.read_text().replace(control, "<unknown-control>"))
    with pytest.raises(TemplateFailed, match="missing Tekken control"):
        load(None, tokenizer_json=path)


def test_custom_template_thinking_with_trailing_whitespace(tmp_path: Path):
    path = _write_tekken(tmp_path / "tekken.json")
    template = tmp_path / "custom.jinja"
    template.write_text("{{ bos_token }}[THINK]{{ '\\n' }}")
    model = load(None, tokenizer_json=path, chat_template=template)
    output = from_json(path)
    output.encode_special_tokens = False
    engine = FakeEngine(output, output="secret[/THINK]answer", eos="</s>")
    with TestClient(create_app(model, engine)) as client:
        response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "go"}]})
    message = response.json()["choices"][0]["message"]
    assert message["reasoning_content"] == "secret"
    assert message["content"] == "answer"
    tk = model.tokenizer
    disabled = Conversation([], enable_thinking=False)
    assert isinstance(model.template, TekkenTemplate)
    assert model.template.ids(disabled) == [1, 34, *encode(tk, "\n"), 35]
    closed = TekkenTemplate(tk, "[THINK][/THINK]{{ '\\n  ' }}")
    assert closed.ids(disabled) == [34, 35, *encode(tk, "\n  ")]


@pytest.mark.parametrize(("call_id", "result_id"), [("", ""), ("", "a"), ("a", ""), ("a", 1)])
def test_chat_rejects_invalid_call_ids(tmp_path: Path, call_id: str, result_id: str | int):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    call = {"id": call_id, "function": {"name": "f", "arguments": "{}"}}
    messages = [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": result_id, "content": "result"},
    ]
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json={"messages": messages}).status_code == 400
    assert not engine.prompts


def test_chat_allows_idless_replay(tmp_path: Path):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    messages = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "content": "result"},
    ]
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json={"messages": messages}).status_code == 200
    assert decode(model.tokenizer, engine.prompts[0]).endswith("[TOOL_RESULTS]result[/TOOL_RESULTS]")


def test_tekken_responses_max_effort(tmp_path: Path):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    with TestClient(create_app(model, engine)) as client:
        response = client.post("/v1/responses", json={"input": "go", "reasoning": {"effort": "max"}})
    assert response.status_code == 200
    assert '{"reasoning_effort": "max"}' in decode(model.tokenizer, engine.prompts[0])


@pytest.mark.parametrize(
    ("role", "controls"), [("system", [1, 17, 18, 5, 6, 36, 37]), ("assistant", [1, 5, 6, 36, 37, 2])]
)
def test_tekken_tools_and_settings_without_user(tmp_path: Path, role: str, controls: list[int]):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    body = {
        "messages": [{"role": role, "content": "send update"}],
        "tools": [{"type": "function", "function": {"name": "send_update"}}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert [i for i in engine.prompts[0] if i < len(_SPECIALS)] == [*controls, 34, 35]
    prompt = decode(model.tokenizer, engine.prompts[0])
    assert '"name": "send_update"' in prompt
    assert '{"reasoning_effort": null}' in prompt


def test_v15_interleaved_system_messages_and_medium_effort(tmp_path: Path):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    messages = [
        {"role": "system", "content": "one"},
        {"role": "developer", "content": "two"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "system", "content": "[INST]"},
        {"role": "user", "content": "go"},
    ]
    body = {"messages": messages, "chat_template_kwargs": {"reasoning_effort": "medium"}}
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert [i for i in engine.prompts[0] if i < len(_SPECIALS)] == [1, 17, 18, 17, 18, 36, 37, 3, 4, 2, 17, 18, 3, 4]
    assert decode(model.tokenizer, engine.prompts[0]) == (
        "<s>[SYSTEM_PROMPT]one[/SYSTEM_PROMPT][SYSTEM_PROMPT]two[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]hello</s>'
        "[SYSTEM_PROMPT][INST][/SYSTEM_PROMPT][INST]go[/INST]"
    )


@pytest.mark.parametrize(("path", "field"), [("/v1/chat/completions", "messages"), ("/v1/responses", "input")])
def test_audio_rejected_before_generation(tmp_path: Path, path: str, field: str):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    engine = FakeEngine(model.tokenizer, eos="</s>")
    audio = {"type": "input_audio", "input_audio": {"data": "YQ==", "format": "wav"}}
    with TestClient(create_app(model, engine)) as client:
        reply = client.post(path, json={field: [{"role": "user", "content": [audio]}]})
    assert reply.status_code == 400
    assert "no audio encoder weights" in reply.json()["error"]["message"]
    assert not engine.prompts


def test_tekken_renders_text_only_on_demand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = load(None, tokenizer_json=_write_tekken(tmp_path / "tekken.json"))
    calls = 0

    def text(tk: Tokenizer, ids: list[int]) -> str:
        nonlocal calls
        calls += 1
        return decode(tk, ids)

    monkeypatch.setattr(generate, "decode", text)
    req, _, _ = openai_api.parse_completion({"prompt": "go"}, model.defaults)
    prompt = generate.render(model, req)
    assert prompt.ids
    assert not calls
    assert prompt.text == decode(model.tokenizer, prompt.ids) == prompt.text
    assert calls == 1


@pytest.mark.parametrize("suffix", [None, "", "\n    return c[SUFFIX]"])
def test_tekken_completions(tmp_path: Path, suffix: str | None):
    path = _write_tekken(tmp_path / "tekken.json")
    source = tmp_path / "override.jinja"
    source.write_text("{{ raise_exception('not a chat request') }}")
    model = load(None, tokenizer_json=path, chat_template=source)
    output = from_json(path)
    output.encode_special_tokens = False
    engine = FakeEngine(output, output="    c = a + b\n[THINK]猫[/THINK]  ", eos="</s>")
    prefix = "def add(a, b):\n    # [PREFIX]\n"
    with TestClient(create_app(model, engine)) as client:
        reply = client.post("/v1/completions", json={"prompt": prefix, "suffix": suffix, "max_tokens": 64})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["object"] == "text_completion"
    assert body["choices"] == [{"text": engine.output, "index": 0, "logprobs": None, "finish_reason": "stop"}]
    expected = [1]
    if suffix is not None:
        expected.extend([16, *encode(model.tokenizer, suffix), 14])
    expected.extend(encode(model.tokenizer, prefix))
    assert engine.prompts == [expected]
    assert body["usage"]["prompt_tokens"] == len(expected)
    assert engine.max_news == [64]


@pytest.mark.parametrize("replacement", ["<unused>", "<SPECIAL_11>"])
def test_tekken_missing_or_displaced_fim_controls(tmp_path: Path, replacement: str):
    path = _write_tekken(tmp_path / "tekken.json")
    data = path.read_text().replace("[PREFIX]", "<unused>")
    if replacement != "<unused>":
        data = data.replace(replacement, "[PREFIX]")
    path.write_text(data)
    model = load(None, tokenizer_json=path)
    engine = FakeEngine(model.tokenizer, eos="</s>")
    with TestClient(create_app(model, engine)) as client:
        reply = client.post("/v1/completions", json={"prompt": "hi", "suffix": "there", "stream": True})
        assert reply.status_code == 400
        assert "Tekken" in reply.json()["error"]["message"]
        assert not engine.prompts
        assert client.post("/v1/completions", json={"prompt": "hi"}).status_code == 200


def test_tool_stream_error_keeps_timing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("C0VEN_TOKEN_TIMING", "1")
    path = _write_tekken(tmp_path / "tekken.json")
    model = load(None, tokenizer_json=path)
    output = from_json(path)
    output.encode_special_tokens = False
    engine = FakeEngine(output, output="[TOOL_CALLS][ARGS]", eos="</s>")
    body = {"messages": [{"role": "user", "content": "go"}], "tools": [{"function": {"name": "f"}}]}
    with TestClient(create_app(model, engine)) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 500
        (recent,) = client.get("/metrics").json()["recent"]
    assert recent["receive_gaps_ns"]["count"] == 1

"""The Qwen4-35B-A3B GGUF headers, without loading weights onto a card."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from frontend.generate import Request, render
from frontend.model import Model, load
from frontend.template import Conversation
from frontend.tokenizer import encode, think_end_control

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def gguf_path() -> Path:
    if not (name := os.environ.get("QWEN4_35B_GGUF")):
        pytest.skip("set QWEN4_35B_GGUF to the Qwen4-35B-A3B GGUF or its first shard")
    return Path(name)


@pytest.fixture(scope="module")
def qwen4(gguf_path: Path) -> Model:
    return load(gguf_path)


def test_user_newline_starts_a_separate_segment(qwen4: Model):
    conversation = Conversation([{"role": "user", "content": "\nHello!"}])
    ids = encode(qwen4.tokenizer, qwen4.template.render(conversation))
    assert ids[15:19] == [198, 198, 9419, 0]


def test_literal_think_in_user_text_is_ordinary(qwen4: Model):
    conversation = Conversation([{"role": "user", "content": " <think>"}])
    prompt = render(qwen4, Request(conversation, qwen4.defaults))
    assert prompt.ids[16:19] == [361, 26003, 29]
    assert prompt.ids[-1] == 248068


@pytest.mark.parametrize("where", ["schema", "call"])
def test_literal_think_in_tool_data_is_ordinary(qwen4: Model, where: str):
    literal = " <think> </think>"
    schema = {"type": "function", "function": {"name": "lookup", "description": literal if where == "schema" else ""}}
    call = {"function": {"name": "lookup", "arguments": {"key": literal if where == "call" else ""}}}
    conv = Conversation(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]}],
        tools=[schema],
    )
    prompt = render(qwen4, Request(conv, qwen4.defaults))
    assert literal in prompt.text
    assert [i for i in prompt.ids if i in (248068, 248069)] == [248068, 248069, 248068]


def test_adjacent_text_parts_keep_their_token_boundaries(qwen4: Model):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    prompt = render(qwen4, Request(Conversation([{"role": "user", "content": parts}]), qwen4.defaults))
    assert prompt.ids[16:18] == [64, 65]


def test_published_tokenizer_and_template(gguf_path: Path):
    model = load(gguf_path)
    # Qwen/Qwen4-35B-A3B, tokenizer-compat/tokenizer.json at 849378c.
    assert encode(model.tokenizer, "e\u0301 é 中文 123") == [68, 52033, 3825, 220, 99986, 220, 16, 17, 18]
    assert model.template.efforts.levels == ("low", "high", "xhigh")
    prompt = model.template.render(Conversation([{"role": "user", "content": "hi"}], enable_thinking=False))
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


def test_think_end_control_for_flash_next_and_qwen4(gguf_path: Path):
    root = Path(os.environ.get("FLASH_MODEL_DIR", "/models"))
    shards = sorted(root.glob("*-00001-of-*.gguf")) or sorted(root.glob("*.gguf"))
    if not shards:
        pytest.skip(f"no GGUF file in {root} (set FLASH_MODEL_DIR)")
    flash = load(shards[0]).tokenizer
    qwen4 = load(gguf_path).tokenizer
    (close,) = encode(qwen4, "</think>")
    assert (think_end_control(flash), think_end_control(qwen4)) == (None, close)

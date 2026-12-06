"""The Qwen4-35B-A3B GGUF headers, without loading weights onto a card."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from frontend.model import load
from frontend.template import Conversation
from frontend.tokenizer import encode, think_end_control

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def gguf_path() -> Path:
    if not (name := os.environ.get("QWEN4_35B_GGUF")):
        pytest.skip("set QWEN4_35B_GGUF to the Qwen4-35B-A3B GGUF or its first shard")
    return Path(name)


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

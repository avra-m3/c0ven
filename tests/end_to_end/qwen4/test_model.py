"""The Qwen4-35B-A3B GGUF headers, without loading weights onto a card."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from engine.process import architecture, model_module
from frontend.model import load
from frontend.template import Conversation
from frontend.tokenizer import encode
from tests.helpers import plan_options

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def gguf_path() -> Path:
    if not (name := os.environ.get("QWEN4_35B_GGUF")):
        pytest.skip("set QWEN4_35B_GGUF to the Qwen4-35B-A3B GGUF or its first shard")
    return Path(name)


@pytest.mark.parametrize("cards", [1, 2])
def test_backbone_without_a_drafter(gguf_path: Path, cards: int):
    arch = architecture(gguf_path)
    assert arch == "qwen4"
    cfg, plan = model_module(arch).open_config(gguf_path, plan_options(cards=cards, context=4096, slots=1))
    assert (plan.cards, plan.layers, plan.experts_total) == (cards, 40, 40 * 256)
    assert max(t.layer for t in cfg.tensors) == 39
    assert not cfg.draft_dir
    assert plan.draft_per_card == 0


def test_published_tokenizer_and_template(gguf_path: Path):
    model = load(gguf_path)
    # Qwen/Qwen4-35B-A3B, tokenizer-compat/tokenizer.json at 849378c.
    assert encode(model.tokenizer, "e\u0301 é 中文 123") == [68, 52033, 3825, 220, 99986, 220, 16, 17, 18]
    assert model.template.efforts.levels == ("low", "high", "xhigh")
    prompt = model.template.render(Conversation([{"role": "user", "content": "hi"}], enable_thinking=False))
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")

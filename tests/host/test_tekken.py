"""Unit tests for Tekken tokenizer loading, TekkenTemplate edge cases, and frontend.model wiring."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from frontend.model import load
from frontend.template import Conversation, TekkenTemplate, TemplateFailed, TextParts
from frontend.tokenizer import decode, from_json

_SPECIALS = [
    {"rank": 0, "token_str": "<unk>", "is_control": True},
    {"rank": 1, "token_str": "<s>", "is_control": True},
    {"rank": 2, "token_str": "</s>", "is_control": True},
    {"rank": 3, "token_str": "[INST]", "is_control": True},
    {"rank": 4, "token_str": "[/INST]", "is_control": True},
    {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
    {"rank": 34, "token_str": "[THINK]", "is_control": True},
    {"rank": 35, "token_str": "[/THINK]", "is_control": True},
    {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
    {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
]


def _write_tekken(path: Path) -> Path:
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii"), "token_str": None}
        for i in range(256)
    ]
    data = {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": 1000 + len(vocab),
            "default_vocab_size": 1000 + len(vocab),
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": _SPECIALS,
    }
    path.write_text(json.dumps(data))
    return path


def test_tekken_template_handles_null_and_list_content(tmp_path: Path) -> None:
    tk = from_json(_write_tekken(tmp_path / "tekken.json"))
    tpl = TekkenTemplate(tk)
    conv = Conversation(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "content": TextParts(({"type": "text", "text": "Hi"},))},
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

    model_from_dir = load(tmp_path, name="nano-dir")
    assert isinstance(model_from_dir.template, TekkenTemplate)
    assert model_from_dir.arch == "nemochonk"
    assert model_from_dir.stop_ids == frozenset({2})

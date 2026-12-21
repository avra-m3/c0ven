"""Unit tests for Tekken tokenizer loading, TekkenTemplate edge cases, and frontend.model wiring."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from frontend.model import load
from frontend.template import Conversation, TekkenTemplate, TemplateFailed, TextParts
from frontend.tokenizer import decode, from_json

_NAMED_SPECIALS = {
    0: "<unk>",
    1: "<s>",
    2: "</s>",
    3: "[INST]",
    4: "[/INST]",
    17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]",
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

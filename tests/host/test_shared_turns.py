"""Tests for shared chat-boundary checkpoint rules (engine/models/shared/turns.py)."""

from __future__ import annotations

import json
from pathlib import Path

from engine.models.nemochonk import setup as nemo_setup
from engine.models.qwen4exp.turns import ChatTokens
from engine.models.qwen4exp.turns import checkpoint_rule as qwen_rule
from engine.models.shared.turns import LONG_SYSTEM, boundary_checkpoint_rule


def test_qwen_turn_and_long_system_boundaries() -> None:
    chat = ChatTokens(im_start=10, im_end=11, system=12, assistant=13, newline=14)
    rule = qwen_rule(chat)
    prompt = (10, 12, *([99] * LONG_SYSTEM), 11, 14, 10, 50, 11, 10, 13, 7)
    marks = dict(rule(prompt))
    sys_end = 2 + LONG_SYSTEM + 2
    assert marks[sys_end] is True
    assert marks[len(prompt) - 3] is False


def test_nano_tekken_turn_and_long_system_boundaries(tmp_path: Path) -> None:
    tk = tmp_path / "tekken.json"
    tk.write_text(
        json.dumps(
            {
                "special_tokens": [
                    {"rank": 1, "token_str": "<s>"},
                    {"rank": 4, "token_str": "[/INST]"},
                    {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
                    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
                    {"rank": 37, "token_str": "[/MODEL_SETTINGS]"},
                ]
            }
        )
    )
    rule = nemo_setup.checkpoint_rule(tmp_path)
    prompt = (1, 17, *([42] * LONG_SYSTEM), 18, 36, 77, 37, 3, 9, 4, 88, 2)
    marks = dict(rule(prompt))
    settings_end = 2 + LONG_SYSTEM + 4
    assert marks[settings_end] is True
    assert marks[prompt.index(4)] is False


def test_overlapping_markers_and_incomplete_tails() -> None:
    rule = boundary_checkpoint_rule(turn_markers=((), (7, 7), (4, 5), (8,), (7, 7, 7, 7)))
    assert rule((1, 7, 7, 7, 8, 4)) == [(1, False), (2, False), (4, False)]
    assert rule((7,)) == []


def test_boundary_rule_ignores_short_system_and_edges() -> None:
    rule = boundary_checkpoint_rule(
        turn_markers=((4,),),
        mark_after=True,
        system_prefixes=((1, 17),),
        system_end=(18,),
        long_system=100,
    )
    prompt = (1, 17, 5, 18, 3, 9, 4)
    assert rule(prompt) == []

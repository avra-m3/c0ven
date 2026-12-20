"""Typed audit-pick events parsed from the core's ENGINE_AUDIT_PICKS=1 log lines.

The core writes one line at each sampling point in `produce()`: the slot, the slot's generated-token index, the
sampled token and its candidate token:logit scores. It is off by default and diagnostics only. The parser keeps the
caller-supplied request identity so picks from different requests never mix, and rejects malformed or nonfinite
scores instead of inventing them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from tools.verify_tape import Score

_INT = re.compile(r"-?[0-9]{1,10}")
_UINT = re.compile(r"[0-9]{1,10}")


@dataclass(frozen=True)
class Pick:
    """One sampled token's unforced candidate scores, tied to a request identity."""

    request_id: str
    slot: int
    generated: int
    token: int
    scores: tuple[Score, ...]

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("pick request_id must be a nonempty string")
        if not (0 <= self.slot < 2**32) or not (0 <= self.generated < 2**32):
            raise ValueError("pick slot and generated index must be nonnegative uint32")
        if not (-(2**31) <= self.token < 2**31):
            raise ValueError("pick token must be int32")
        if not self.scores:
            raise ValueError("pick has no candidate scores")
        for score in self.scores:
            if not (-(2**31) <= score.token < 2**31):
                raise ValueError("pick candidate token must be int32")
            if not math.isfinite(score.logit):
                raise ValueError("pick candidate logit must be finite")


def _int_token(text: str, *, unsigned: bool) -> int | None:
    if not (re.fullmatch(_UINT, text) if unsigned else re.fullmatch(_INT, text)):
        return None
    return int(text)


def parse_pick_line(line: str, *, request_id: str) -> Pick | None:
    """Parse one PICK log line for request_id. Return None for unrelated or malformed lines."""
    if not request_id.strip():
        raise ValueError("request_id must be a nonempty string")
    row = line.rstrip("\r\n")
    if not row.startswith("PICK "):
        return None
    parts = row.split(" ")
    if len(parts) < 5 or parts[0] != "PICK" or any(part == "" for part in parts[1:]):
        return None
    slot = _int_token(parts[1], unsigned=True)
    generated = _int_token(parts[2], unsigned=True)
    token = _int_token(parts[3], unsigned=False)
    if slot is None or generated is None or token is None:
        return None
    scores: list[Score] = []
    for field in parts[4:]:
        candidate, sep, logit = field.partition(":")
        if not sep or not candidate or not logit:
            return None
        candidate_token = _int_token(candidate, unsigned=False)
        if candidate_token is None:
            return None
        try:
            value = float(logit)
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        scores.append(Score(candidate_token, value))
    if not scores:
        return None
    try:
        return Pick(request_id, slot, generated, token, tuple(scores))
    except ValueError:
        return None


def parse_pick_lines(text: str, *, request_id: str) -> tuple[Pick, ...]:
    """Parse all PICK lines in captured stderr/log text, preserving order. Other lines are ignored."""
    picks: list[Pick] = []
    for line in text.splitlines():
        pick = parse_pick_line(line, request_id=request_id)
        if pick is not None:
            picks.append(pick)
    return tuple(picks)

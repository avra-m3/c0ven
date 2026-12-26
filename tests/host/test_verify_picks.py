"""Typed audit-pick parser, keeping request identity and rejecting malformed scores."""

from __future__ import annotations

import pytest

from tools.verify_picks import Pick, parse_pick_line, parse_pick_lines
from tools.verify_tape import Score


def test_parse_pick_line_keeps_request_identity_and_candidates():
    pick = parse_pick_line("PICK 2 17 -4 -4:1.5 9:-2.25e-1", request_id="1:short:gpqa-1:alone:2")
    assert pick == Pick(
        "1:short:gpqa-1:alone:2",
        2,
        17,
        -4,
        (Score(-4, 1.5), Score(9, -0.225)),
    )
    assert parse_pick_line("PICK 0 0 7 7:1", request_id="req") == Pick("req", 0, 0, 7, (Score(7, 1.0),))
    assert parse_pick_lines("noise\nPICK 0 0 7 7:1 8:0.5\nPICK 0 1 8 8:0.75 7:0.25\n", request_id="req") == (
        Pick("req", 0, 0, 7, (Score(7, 1.0), Score(8, 0.5))),
        Pick("req", 0, 1, 8, (Score(8, 0.75), Score(7, 0.25))),
    )


@pytest.mark.parametrize(
    "line",
    [
        "VERIFY 0 1 layer 1 target 1",
        "PICK",
        "PICK 0 0 7",
        "PICK -1 0 7 7:1",
        "PICK 0 0 7 7:nan",
        "PICK 0 0 7 7:inf",
        "PICK 0 0 7 7:1 8:",
        "PICK 0 0 7 x:1",
        "PICK 0 0 7 7:1 extra",
    ],
)
def test_malformed_or_unrelated_lines_stay_unknown(line: str):
    assert parse_pick_line(line, request_id="req") is None


def test_request_identity_is_required():
    with pytest.raises(ValueError, match="nonempty"):
        parse_pick_line("PICK 0 0 7 7:1", request_id=" ")
    with pytest.raises(ValueError, match="nonempty"):
        Pick(" ", 0, 0, 7, (Score(7, 1.0),))
    with pytest.raises(ValueError, match="finite"):
        Pick("req", 0, 0, 7, (Score(7, float("nan")),))

"""Long-position reference validation, calibration and corruption detection on synthetic dumps."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from tools import check_long
from tools.check_long import Dump, Position, ReferenceError, Row, Segment

SET_SHA = "a" * 64
REF_SHA = "b" * 64
MAIN_SHA = "c" * 64


def _position(token: int, lp: float = -0.1, second: float = -0.2) -> Position:
    others = [i for i in range(check_long.K) if i != token][: check_long.K - 1]
    ids = (token, *others)
    lps = (lp, second, *(second - 0.001 * i for i in range(1, check_long.K - 1)))
    return Position(token, lp, ids, lps)


def _row(prefix_len: int = 4096, windows: tuple[tuple[int, int], ...] = ((0, 1),)) -> Row:
    tokens = tuple(range(prefix_len + check_long.CONTINUATION))
    return Row("case", "flash-next", "source", prefix_len, tokens, windows)


def _dump(segments: list[Segment], family: str = "flash-next") -> Dump:
    return Dump(family, tuple(segments))


def _write_dump(
    path: Path, segments: list[tuple[int, int, list[Position]]], *, version: int = 1, revision: str = ""
) -> None:
    data = bytearray(check_long.MAGIC)
    data += struct.pack("<III", version, len(segments), check_long.K)
    if version == 2:
        data += revision.encode("ascii")
    for first, n, positions in segments:
        data += struct.pack("<II", first, n)
        for position in positions:
            if len(position.ids) != check_long.K or len(position.lps) != check_long.K:
                raise ValueError("synthetic positions must already have K entries")
            data += struct.pack("<if", position.target, position.logp)
            data += struct.pack(f"<{check_long.K}i", *position.ids)
            data += struct.pack(f"<{check_long.K}f", *position.lps)
    path.write_bytes(bytes(data))


def test_expected_windows_and_suffix() -> None:
    assert check_long.expected_windows(4096) == (
        (3840, 256),
        (4096, 256),
        (4480, 256),
        (4864, 255),
    )
    windows = check_long.expected_windows(32768)
    assert windows == ((32512, 256), (16256, 256), (32768, 256), (33152, 256), (33536, 255))
    with pytest.raises(ReferenceError, match="no room"):
        check_long.expected_windows(262000)


def test_read_set_coverage_and_wrong_family(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for family in check_long.FAMILIES:
        for prefix in (4096, 32768, 131072, 200000, 210000):
            source = "prompt-a" if prefix != 210000 else "prompt-b"
            tokens = [1 if source == "prompt-a" else 2] * (prefix + check_long.CONTINUATION)
            rows.append(
                {
                    "id": f"{family}-{prefix}",
                    "family": family,
                    "source": source,
                    "prefix_len": prefix,
                    "tokens": tokens,
                    "windows": [list(w) for w in check_long.expected_windows(prefix)],
                }
            )
    path = tmp_path / "long-set.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = check_long.read_set(path)
    assert len(loaded) == 10
    bad = [dict(row) for row in rows]
    bad[0]["family"] = "other"
    path.write_text("".join(json.dumps(row) + "\n" for row in bad))
    with pytest.raises(ReferenceError, match="unknown family"):
        check_long.read_set(path)
    bad = [dict(row) for row in rows]
    bad[0]["windows"] = [list(w) for w in check_long.expected_windows(4096)[:-1]]
    path.write_text("".join(json.dumps(row) + "\n" for row in bad))
    with pytest.raises(ReferenceError, match="windows do not match"):
        check_long.read_set(path)


def test_dump_format_family_revision_and_order(tmp_path: Path) -> None:
    path = tmp_path / "dump.bin"
    pos = _position(7)
    _write_dump(path, [(0, 1, [pos])])
    dump = check_long.read_dump(path, "flash-next")
    assert dump.segments[0].positions[0].target == 7
    with pytest.raises(ReferenceError, match="expected version 2"):
        check_long.read_dump(path, "qwen4")
    _write_dump(path, [(0, 1, [pos])], version=2, revision=check_long.REVISIONS["qwen4"])
    assert check_long.read_dump(path, "qwen4").segments[0].first == 0
    _write_dump(path, [(0, 1, [pos])], version=2, revision="0" * 40)
    with pytest.raises(ReferenceError, match="wrong checkpoint revision"):
        check_long.read_dump(path, "qwen4")
    bad_ids = (7, *(_position(7).ids[1:-1]), 7)
    bad = Position(7, -0.1, bad_ids, _position(7).lps)
    _write_dump(path, [(0, 1, [bad])])
    with pytest.raises(ReferenceError, match="invalid top-1024"):
        check_long.read_dump(path, "flash-next")


def test_reference_binding_requires_greedy_continuation_and_targets() -> None:
    row = Row(
        "r",
        "flash-next",
        "source",
        4096,
        tuple(range(5120)),
        ((4095, 1),),
    )
    good = _dump([Segment(4095, 1, (_position(4096),))])
    check_long.bind(good, [row], "flash-next", greedy_targets=True)
    wrong_target = _dump([Segment(4095, 1, (Position(4095, -0.1, (4096, 1), (-0.1, -0.2)),))])
    with pytest.raises(ReferenceError, match="target token differs"):
        check_long.bind(wrong_target, [row], "flash-next", greedy_targets=True)
    wrong_top = _dump([Segment(4095, 1, (Position(4096, -0.1, (999, 1), (-0.1, -0.2)),))])
    with pytest.raises(ReferenceError, match="greedy continuation"):
        check_long.bind(wrong_top, [row], "flash-next", greedy_targets=True)


def test_calibration_and_stable_or_near_tie_corruption() -> None:
    row = _row(windows=((0, 3),))
    ref = _dump(
        [
            Segment(
                0,
                3,
                (
                    Position(1, -0.1, (1, 2), (-0.1, -5.0)),  # stable, large margin
                    Position(2, -0.1, (2, 1), (-0.1, -0.11)),  # near tie
                    Position(3, -0.1, (3, 1), (-0.1, -0.105)),  # near tie
                ),
            )
        ]
    )
    main = _dump(
        [
            Segment(
                0,
                3,
                (
                    Position(1, -0.1, (1, 2), (-0.1, -5.0)),
                    Position(2, -0.1, (1, 2), (-0.1, -0.11)),  # main flips the near tie
                    Position(3, -0.1, (3, 1), (-0.1, -0.105)),
                ),
            )
        ]
    )
    bars = check_long.calibrate(
        [row],
        ref,
        main,
        family="flash-next",
        quantization="IQ3_S",
        reference_sha256=REF_SHA,
        set_sha256=SET_SHA,
        main_sha256=MAIN_SHA,
    )
    assert bars.stable_margin == pytest.approx(0.01)
    assert bars.near_tie_count == 2
    passed = check_long.evaluate(
        [row], ref, main, bars, family="flash-next", set_sha256=SET_SHA, reference_sha256=REF_SHA
    )
    assert passed.passed
    assert passed.stable_mismatches == 0
    changed = _dump(
        [
            Segment(
                0,
                3,
                (
                    Position(1, -0.1, (99, 2), (-0.1, -5.0)),  # changed stable deep output
                    Position(2, -0.1, (1, 2), (-0.1, -0.11)),
                    Position(3, -0.1, (3, 1), (-0.1, -0.12)),
                ),
            )
        ]
    )
    result = check_long.evaluate(
        [row], ref, changed, bars, family="flash-next", set_sha256=SET_SHA, reference_sha256=REF_SHA
    )
    assert not result.passed
    assert result.stable_mismatches == 1
    assert any("stable position" in error for error in result.errors)
    bad_restore = _dump(
        [
            Segment(
                0,
                3,
                (
                    Position(1, -0.1, (1, 2), (-0.1, -5.0)),
                    Position(2, -0.1, (1, 2), (-5.0, -5.1)),  # a restore that lost the state
                    Position(3, -0.1, (3, 1), (-0.1, -0.105)),
                ),
            )
        ]
    )
    restored = check_long.evaluate(
        [row], ref, bad_restore, bars, family="flash-next", set_sha256=SET_SHA, reference_sha256=REF_SHA
    )
    assert not restored.passed
    assert any("near-tie" in error for error in restored.errors)


def test_evaluate_rejects_stale_bars_and_near_tie_count() -> None:
    row = _row(windows=((0, 2),))
    ref = _dump(
        [
            Segment(
                0,
                2,
                (
                    Position(1, -0.1, (1, 2), (-0.1, -5.0)),
                    Position(2, -0.1, (2, 1), (-0.1, -0.11)),
                ),
            )
        ]
    )
    bars = check_long.calibrate(
        [row],
        ref,
        ref,
        family="flash-next",
        quantization="IQ3_S",
        reference_sha256=REF_SHA,
        set_sha256=SET_SHA,
        main_sha256=MAIN_SHA,
    )
    for set_sha, ref_sha in (("d" * 64, REF_SHA), (SET_SHA, "d" * 64)):
        with pytest.raises(ReferenceError, match="different"):
            check_long.evaluate(
                [row],
                ref,
                ref,
                bars,
                family="flash-next",
                set_sha256=set_sha,
                reference_sha256=ref_sha,
            )
    with pytest.raises(ReferenceError, match="near-tie positions"):
        check_long.evaluate(
            [row],
            ref,
            ref,
            replace(bars, near_tie_count=5),
            family="flash-next",
            set_sha256=SET_SHA,
            reference_sha256=REF_SHA,
        )


def test_missing_or_unknown_bars_are_blocked(tmp_path: Path) -> None:
    with pytest.raises(ReferenceError, match="missing long-position reference"):
        check_long.load_reference(tmp_path, "flash-next")
    path = tmp_path / "bars.json"
    check_long.write_bars(
        path,
        [
            check_long.Bars("flash-next", "IQ3_S", 0.1, 0, 0.0, 1.0, REF_SHA, SET_SHA, MAIN_SHA),
        ],
    )
    assert check_long.read_bars(path)["flash-next:IQ3_S"].quantization == "IQ3_S"
    path.write_text('{"bars": [{"family": "flash-next"}]}')
    with pytest.raises((ReferenceError, KeyError)):
        check_long.read_bars(path)

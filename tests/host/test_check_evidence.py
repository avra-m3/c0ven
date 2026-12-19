"""Saved check evidence, with run numbers local to each directory."""

import json
from pathlib import Path

from tools.check_evidence import Diagnostic, Key, Leg, read_evidence

PROCESS = {"run": 1, "arm": "B", "config": "deployed"}
REQUEST = PROCESS | {"scenario": "short", "id": "p", "mode": "alone", "status": 200}
END = PROCESS | {"scenario": "end", "failures": list[str]()}


def write(directory: Path, *rows: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def block(root: Path, legs: str = "ABBA") -> Path:
    group = root / "series" / "first" / "quick"
    for i, arm in enumerate(legs, 1):
        write(group / f"{i}-{arm}", REQUEST | {"arm": arm, "seconds": i}, END | {"arm": arm})
    return group


def test_root_and_complete_block(tmp_path: Path):
    write(
        tmp_path,
        {"step": "gpu", "rc": 0},
        REQUEST | {"scenario": "warm-up"},
        REQUEST,
        REQUEST | {"mode": "at once"},
        PROCESS | {"scenario": "short", "draft_acceptance": None},
        {"note": "same-tokens", "id": "p"},
        END,
    )
    (tmp_path / "summary.md").touch()
    (tmp_path / "ctest-gpu.log").touch()
    group = block(tmp_path)
    leaf = group / "2-B"
    (leaf / "host.json").write_text("{}")
    (leaf / "metrics-short.json").write_text("{}")
    evidence = read_evidence(tmp_path)
    root = evidence.sources[0]
    assert root.files == (tmp_path / "ctest-gpu.log", tmp_path / "results.jsonl", tmp_path / "summary.md")
    assert [r.kind for r in root.rows] == ["command", "warm-up", "request", "request", "aggregate", "note", "end"]
    assert root.rows[4].data["draft_acceptance"] is None
    assert root.rows[5].key.run is None
    assert not root.diagnostics
    (paired,) = evidence.blocks
    assert not paired.excluded
    assert [s.directory.name for s in paired.legs] == ["1-A", "2-B", "3-B", "4-A"]
    assert paired.legs[1].files == (leaf / "host.json", leaf / "metrics-short.json", leaf / "results.jsonl")
    row = paired.legs[1].rows[0]
    assert row.key == Key(leaf, Leg(Path("series/first"), "quick", 2, "B"), 1, "B", "deployed", "short", "alone", "p")
    assert (row.file, row.line) == (leaf / "results.jsonl", 1)
    # Four legs with two rows each, plus seven root rows: 4 * 2 + 7 = 15.
    assert sum(len(s.rows) for s in evidence.sources) == 15
    assert read_evidence(tmp_path) == evidence


def test_conflict_keeps_both_lines_and_partial_tail(tmp_path: Path):
    leaf = block(tmp_path) / "3-B"
    path = write(leaf, REQUEST | {"tokens": 0}, REQUEST | {"tokens": None}, END)
    with path.open("ab") as stream:
        stream.write(b'{"run":')
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert [s.directory for s in paired.legs if s.diagnostics] == [leaf]
    source = paired.legs[2]
    assert Diagnostic("invalid JSON", 4) in source.diagnostics
    assert Diagnostic("conflicting duplicate", 2, 1) in source.diagnostics
    assert [r.data["tokens"] for r in source.rows if r.kind == "request"] == [0, None]
    assert path.read_bytes().endswith(b'{"run":')


def test_repeats_count_once_without_excluding_block(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST, REQUEST, END, END)
    (paired,) = read_evidence(tmp_path).blocks
    assert not paired.excluded
    source = paired.legs[1]
    assert [row.line for row in source.rows] == [1, 3]
    assert source.diagnostics == [Diagnostic("repeated row", 2, 1), Diagnostic("repeated row", 4, 3)]


def test_end_without_failures_is_unknown(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST, PROCESS | {"scenario": "end"})
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("missing failures", 2)]


def test_end_with_null_failures_is_unknown(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST, END | {"failures": None})
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("missing failures", 2)]


def test_invalid_run(tmp_path: Path):
    write(tmp_path, REQUEST | {"run": True}, END | {"run": "1"})
    (source,) = read_evidence(tmp_path).sources
    assert source.diagnostics == [Diagnostic("invalid run", 1), Diagnostic("invalid run", 2)]


def test_missing_end_in_one_leg(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST)
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("missing end", 1)]
    assert paired.legs[1].rows[0].data == REQUEST


def test_missing_leg(tmp_path: Path):
    block(tmp_path, "ABB")
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.problems == ["missing leg 4-A"]


def test_missing_arm_field(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST | {"arm": None}, END | {"arm": None})
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[1].rows[0].key.arm is None
    assert Diagnostic("missing arm", 1) in paired.legs[1].diagnostics


def test_command_conflicts_are_local_to_one_step(tmp_path: Path):
    write(tmp_path, {"step": "gpu", "rc": 0}, {"step": "edges", "rc": 1}, {"step": "gpu", "rc": 1})
    assert read_evidence(tmp_path).sources[0].diagnostics == [Diagnostic("conflicting duplicate", 3, 1)]


def test_claim_without_return_code(tmp_path: Path):
    claim = {"step": "claim", "claim": "prompt", "signs": {"long": -1}, "runs": [1, 2, 3, 4]}
    write(tmp_path, claim)
    (root,) = read_evidence(tmp_path).sources
    assert not root.diagnostics
    assert root.rows[0].kind == "claim"
    assert root.rows[0].data == claim


def test_failed_process_is_an_outcome(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST, END | {"failures": ["server error"]})
    (paired,) = read_evidence(tmp_path).blocks
    assert not paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("failed process", 2)]
    assert paired.legs[1].rows[1].data["failures"] == ["server error"]


def test_failed_requests_are_outcomes(tmp_path: Path):
    write(
        block(tmp_path) / "2-B",
        REQUEST | {"bad": ["finish None"]},
        REQUEST | {"id": "q", "error": "timeout"},
        REQUEST | {"id": "r", "status": 503},
        END,
    )
    (paired,) = read_evidence(tmp_path).blocks
    assert not paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("failed request", i) for i in (1, 2, 3)]


def test_arm_differs_from_directory(tmp_path: Path):
    write(block(tmp_path) / "1-A", REQUEST, END)
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[0].diagnostics == [Diagnostic("arm differs from directory", i) for i in (1, 2)]


def test_multiple_processes_in_one_leg(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST, END, REQUEST | {"run": 2}, END | {"run": 2})
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.legs[1].diagnostics == [Diagnostic("multiple processes in one leg")]


def test_mixed_configurations(tmp_path: Path):
    write(block(tmp_path) / "2-B", REQUEST | {"config": "one-slot"}, END | {"config": "one-slot"})
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.problems == ["different configurations"]


def test_extra_leg(tmp_path: Path):
    write(block(tmp_path) / "1-B", REQUEST, END)
    (paired,) = read_evidence(tmp_path).blocks
    assert paired.excluded
    assert paired.problems == ["extra legs"]
    assert len(paired.legs) == 5


def test_unclassified_source_and_explicit_mapping(tmp_path: Path):
    leaf = tmp_path / "other"
    write(leaf, REQUEST | {"bad": ["finish None"]}, {"unknown": 1}, END | {"run": 2})
    root, source = read_evidence(tmp_path).sources
    assert not root.files
    assert source.leg is None
    assert source.rows[1].kind == "unexpected"
    assert source.rows[1].data == {"unknown": 1}
    assert source.diagnostics == [
        Diagnostic("failed request", 1),
        Diagnostic("unexpected shape", 2),
        Diagnostic("missing end", 1),
    ]
    mapping = {Path("other"): Leg(Path("first"), "quick", 2, "B")}
    (paired,) = read_evidence(tmp_path, mapping.get).blocks
    assert paired.legs[0].directory == leaf
    assert paired.excluded

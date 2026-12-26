"""Offline replay from synthetic check directories."""

import json
from pathlib import Path

import pytest

from tools.check_evidence import Record
from tools.check_report import main


def _run(directory: Path, arm: str | None, seconds: float, *, failed: bool = False, run: int = 1):
    directory.mkdir(parents=True, exist_ok=True)
    base: Record = {"run": run, "arm": arm, "config": "test"}
    scenario = base | {"scenario": "sample"}
    request = scenario | {
        "id": "repeat",
        "mode": "alone",
        "seconds": seconds,
        "ttft": 1,
        "decode_tps": 60 / seconds,
        "sha": "0123456789abcdef",
    }
    aggregate = scenario | {
        "draft_acceptance": {
            "layer": {"verified": 4, "accepted": 3, "rate": 0.75},
            "lookup": {"verified": 0, "accepted": 0, "rate": 0},
            "other": None,
        }
    }
    end = base | {"scenario": "end", "failures": ["stalled"] if failed else []}
    with (directory / "results.jsonl").open("a") as stream:
        for row in (request, aggregate, end):
            stream.write(json.dumps(row) + "\n")


def _block(root: Path, *, failed: bool = False):
    for i, (arm, seconds) in enumerate(zip("ABBA", (2, 6, 4, 2), strict=True), 1):
        _run(root / f"blocks/1/batch/{i}-{arm}", arm, seconds, failed=failed and i == 2)


def _report(out: Path) -> Record:
    return json.loads((out / "report.json").read_bytes())


@pytest.mark.parametrize("complete", [False, True])
def test_new_decode_rates_in_offline_reports(tmp_path: Path, *, complete: bool):
    root, out = tmp_path / "check", tmp_path / "report"
    root.mkdir()
    # Base legs both average 10. Candidate legs average 20 and 30 only with the second rate present.
    with (root / "results.jsonl").open("w") as stream:
        for n, (arm, x, y) in enumerate(
            [("A", 8, 12), ("B", 15, 25 if complete else None), ("B", 25, 35), ("A", 6, 14)], 1
        ):
            base = {"run": n, "arm": arm, "config": "deployed"}
            for pid, speed in (("x", x), ("y", y)):
                row = dict(
                    base,
                    scenario="four",
                    mode="at once",
                    id=pid,
                    seconds=6,
                    ttft=1,
                    decode_tps=speed,
                    decode_policy="complete",
                    sha="a" * 16,
                    tokens=100,
                    prompt_tokens=50,
                )
                print(json.dumps(row), file=stream)
            print(json.dumps(dict(base, scenario="end", failures=[])), file=stream)
    main([str(root), "--out", str(out)])
    (group,) = _report(out)["sources"][0]["populations"]
    assert group["population"] == "check rounds"
    for comparison in (group["all_legs"], group["matching"][0]):
        a, b = comparison["arms"]
        assert a["decode"]["median"] == 10
        assert b["legs"][0]["decode_count"] == (2 if complete else 1)
        assert b["legs"][0]["decode"] == (20 if complete else None)
        assert b["legs"][1]["decode"] == 30
        assert b["decode"]["median"] == (25 if complete else None)
        assert comparison["deltas"]["decode"]["percent"] == (150 if complete else None)
    for subset in ("requests", "shared"):
        y = next(r for r in group[subset] if r["id"] == "y")
        assert y["arms"][1]["decode"]["median"] == (30 if complete else None)
    private = (out / "summary.md").read_text()
    public = (out / "pr.md").read_text()
    assert ("decode 10.000 [10.000, 10.000] → " + ("25.000" if complete else "— (not compared)")) in private
    assert ("| decode speed (tok/s) | 10.000 | " + ("25.000 | +150.00%" if complete else "— | not compared")) in public


def test_replay(tmp_path: Path):
    root, other = tmp_path / "check", tmp_path / "other"
    for index, directory in enumerate((root, other), 1):
        _run(directory, "B", index)
        (directory / "summary.md").write_text("Check\nVerdict: **pass**.\n")
        (directory / "ctest-gpu.log").write_text("1/1 Test #1: smoke ... Passed 0.01 sec\n")
        (directory / "ctest-edges.log").write_text("1/1 Test #2: edge ... Passed 0.02 sec\n")
    _block(root)
    leaf = root / "blocks/1/batch/1-A"
    (leaf / "host.json").write_text('{"devices":[{"ordinal":3}]}')
    (leaf / "summary.md").write_text("Verdict: **pass**.")
    inventory = tmp_path / "inventory.json"
    inventory.write_text('{"gpu":["smoke"],"edges":["edge"]}')
    outputs = (tmp_path / "first", tmp_path / "second")
    for out in outputs:
        main([str(root), "--also", str(other), "--inventory", str(inventory), "--out", str(out)])
    for filename in ("report.json", "summary.md"):
        assert (outputs[0] / filename).read_bytes() == (outputs[1] / filename).read_bytes()
    report = _report(outputs[0])
    assert report["schema_version"] == 1
    assert "no new statistical or merge verdict" in report["status"]
    first, second = report["sources"]
    assert first["fresh_leg_directories"] == 4
    assert first["groups"] == {"batch": 4}
    assert second["fresh_leg_directories"] == 0
    assert first["coverage"]["legacy_verdict"] == "Verdict: **pass**."
    assert first["coverage"]["verdict_line"] == 2
    assert first["coverage"]["suites"]["gpu"]["status"] == "passed"
    assert first["coverage"]["suites"]["edges"]["tests"]["edge"]["lines"] == [1]
    assert first["sources"][1]["devices"][0]["devices"]["observed"][0]["ordinal"] == 3
    candidate, paired = first["populations"]
    assert candidate["population"] == "candidate"
    assert candidate["all_legs"]["arms"][0]["seconds"]["median"] == 1
    assert candidate["all_legs"]["deltas"]["decode"]["reason"] == "missing arm A"
    assert second["populations"][0]["all_legs"]["arms"][0]["seconds"]["median"] == 2
    assert paired["population"] == "paired"
    a, b = paired["all_legs"]["arms"]
    assert a["count"] == b["count"] == 2
    assert a["legs"][0]["file"] == "blocks/1/batch/1-A/results.jsonl"
    assert a["legs"][0]["legacy_verdict"] == "Verdict: **pass**."
    assert a["legs"][0]["lines"] == [1, 2, 3]
    assert b["seconds"] == {"count": 2, "minimum": 4, "maximum": 6, "median": 5}
    assert b["decode"]["median"] == 12.5
    assert b["acceptance"]["layer"]["median"] == 0.75
    assert b["acceptance"]["lookup"]["count"] == 0
    assert b["acceptance"]["lookup"]["median"] is None
    assert b["legs"][0]["rates"]["other"] is None
    assert paired["requests"][0]["deltas"]["seconds"]["percent"] == 150
    assert paired["matching"][0]["deltas"]["seconds"] == {"percent": 150, "better": "lower", "reason": None}
    assert paired["shared"][0]["arms"][1]["count"] == 2
    assert paired["outputs"][0]["counts"] == [{"arm": "A", "count": 2}, {"arm": "B", "count": 2}]
    assert "fresh ABBA" in report["next_comparisons"][0]
    summary = (outputs[0] / "summary.md").read_text()
    assert summary.index("## All legs") < summary.index("## Matching subsets")
    assert summary.index("## Legacy verdicts") < summary.index("## Findings") < summary.index("## Coverage gaps")
    findings = summary.split("## Findings")[1].split("## Coverage gaps")[0]
    assert "decode -58.33%; all 2 B below all 2 A" in findings
    assert "total +150.00%; all 2 B above all 2 A" in findings
    assert "TTFT" not in findings
    assert "Coverage gaps: 0" in findings
    assert "total 2.000 [2.000, 2.000] → 5.000 [4.000, 6.000] (+150.00%)" in summary
    assert "1 shared full signatures, 1 shared request hashes" in summary


def test_failed_leg_and_summary_only_failure(tmp_path: Path):
    root, out = tmp_path / "check", tmp_path / "out"
    _run(root, "A", 1)
    _run(root, "B", 2, run=2)
    verdict = "Verdict: **fail: run 2 (B): different output**."
    (root / "summary.md").write_text(verdict)
    _block(root, failed=True)
    main([str(root), "--out", str(out)])
    check = _report(out)["sources"][0]
    interrupted, paired = check["populations"]
    assert interrupted["population"] == "diagnostic"
    assert interrupted["all_legs"]["arms"][1]["legs"][0]["legacy_verdict"] == verdict
    assert paired["all_legs"]["arms"][1]["failed"] == 1
    assert paired["all_legs"]["arms"][1]["seconds"]["median"] == 5
    assert paired["all_legs"]["deltas"]["seconds"]["reason"] == "failed leg in B"
    text = (out / "summary.md").read_text()
    assert f"sample run 2: {verdict}" in text
    assert "failed leg in B" in text


def test_missing_and_partial_evidence(tmp_path: Path):
    root, out = tmp_path / "check", tmp_path / "out"
    _run(root / "stray", None, 5)
    _run(root / "blocks/1/batch/1-A", "A", 3)
    (root / "blocks/1/batch/4-A").mkdir()
    with (root / "stray/results.jsonl").open("a") as stream:
        stream.write('{"run":')
    (root / "ctest-gpu.log").write_text("100% tests passed\n1/1 Test #1: smoke ... ***Skipped 0.01 sec\n")
    (root / "results.jsonl").write_text('{"note":"extra not run: no capacity"}\n')
    main([str(root), "--out", str(out)])
    check = _report(out)["sources"][0]
    assert check["coverage"]["suites"]["edges"]["log_missing"]
    assert check["coverage"]["suites"]["gpu"]["tests"]["smoke"]["status"] == "skipped"
    assert check["coverage"]["omitted"]["extra"]["reason"] == "no capacity"
    assert check["unclassified"] == ["stray"]
    assert check["fresh_leg_directories"] == 2
    assert check["blocks"][0]["excluded"]
    assert check["populations"][0]["all_legs"]["deltas"]["seconds"]["reason"] == "missing arm B"
    assert check["populations"][1]["all_legs"]["arms"][0]["arm"] is None
    text = (out / "summary.md").read_text()
    assert "stray/results.jsonl:4: invalid JSON" in text
    assert "stray/results.jsonl:1: missing arm" in text
    assert "coverage incomplete" in text
    assert "Coverage gaps: 4" in text


def test_comparisons_first_across_roots(tmp_path: Path):
    screen, rounds, out = tmp_path / "screen", tmp_path / "rounds", tmp_path / "out"
    _run(screen, "B", 3)
    _run(screen / "stray", "B", 2)
    _block(rounds)
    for i, (arm, seconds) in enumerate(zip("ABBA", (2, 2, 6, 2), strict=True), 1):
        _run(rounds, arm, seconds, run=i)
    main([str(screen), "--also", str(rounds), "--out", str(out)])
    text = (out / "summary.md").read_text()
    assert "#2 check rounds test/sample: total +100.00%; ranges overlap" in text
    for section in ("All legs", "Draft acceptance by source"):
        lines = text.split(f"## {section}")[1].split("## ")[0]
        assert lines.index("#2 paired") < lines.index("#2 check rounds") < lines.index("#1 candidate")
        assert lines.index("#2 check rounds") < lines.index("#1 diagnostic")


@pytest.mark.parametrize("also", [False, True])
def test_reject_directory_without_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str], *, also: bool):
    empty, valid, out = tmp_path / "empty", tmp_path / "check", tmp_path / "out"
    empty.mkdir()
    _run(valid, "B", 3)
    if also:
        (empty / "README.md").write_text("unrelated")
    args = [str(valid), "--also"] if also else []
    with pytest.raises(SystemExit) as exc:
        main([*args, str(empty), "--out", str(out)])
    assert exc.value.code == 2
    assert f"no recognized check evidence in {empty}" in capsys.readouterr().err
    assert not out.exists()


def test_unmatched_slow_leg_stays_in_all_legs(tmp_path: Path):
    root, out = tmp_path / "check", tmp_path / "out"
    _block(root)
    path = root / "blocks/1/batch/2-B/results.jsonl"
    path.write_text(path.read_text().replace("0123456789abcdef", "ffffffffffffffff"))
    main([str(root), "--out", str(out)])
    paired = _report(out)["sources"][0]["populations"][0]
    assert paired["all_legs"]["arms"][1]["seconds"]["median"] == 5
    assert paired["requests"][0]["arms"][1]["seconds"]["count"] == 2
    assert paired["shared"][0]["arms"][1]["seconds"]["median"] == 4
    assert paired["matching"][0]["arms"][1]["count"] == 1


def test_cannot_overwrite_archive(tmp_path: Path):
    (tmp_path / "summary.md").write_text("original")
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--out", str(tmp_path)])
    assert exc.value.code == 2
    assert (tmp_path / "summary.md").read_text() == "original"

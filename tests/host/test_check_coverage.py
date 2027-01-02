"""Coverage from hand-written check output."""

import json
from pathlib import Path

import pytest

from tools import check_ctest
from tools.check_coverage import Outcome, Status, read_coverage, read_ctest
from tools.check_evidence import Record, read_evidence


def test_inventory_and_unknown_selection(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text(
        "    Start 7: small\n"
        "1/2 Test #7: small ....   Passed   0.12 sec\n"
        "2/2 Test #9: large ....   Passed   0.34 sec\n"
        "100% tests passed, 0 tests failed out of 2\n"
    )
    known = read_ctest(log, ["small", "large"])
    assert known.status == "passed"
    assert known.tests == {"small": Outcome("passed", (2,)), "large": Outcome("passed", (3,))}
    unknown = read_ctest(log)
    assert unknown.required is None
    assert unknown.status == "unknown_selection"
    extra = read_ctest(log, ["small", "large", "absent"])
    assert extra.status == "missing_evidence"
    assert extra.tests["absent"] == Outcome("missing_evidence")


def test_skip_despite_headline(tmp_path: Path):
    log = tmp_path / "ctest-edges.log"
    log.write_text(
        "1/2 Test #6: first ........   Passed   0.12 sec\n"
        "2/2 Test #8: second .......***Skipped   0.03 sec\n"
        "100% tests passed, 0 tests failed out of 2\n\n"
        "The following tests did not run:\n"
        "\t 8 - second (Skipped)\n"
    )
    suite = read_ctest(log, ["first", "second"])
    assert suite.status == "skipped"
    assert suite.tests == {"first": Outcome("passed", (1,)), "second": Outcome("skipped", (2, 6), "Skipped")}


def test_failure_and_list_only_skip(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text(
        "1/3 Test #1: missing ....***Not Run   0.00 sec\n"
        "2/3 Test #2: broken .....***Failed    0.01 sec\n"
        "The following tests did not run:\n"
        "  3 - optional (Disabled)\n"
        "The following tests FAILED:\n"
        "  2 - broken (Failed)\n"
    )
    suite = read_ctest(log, ["missing", "broken", "optional"])
    assert suite.status == "failed"
    assert suite.tests == {
        "missing": Outcome("failed", (1,), "Not Run"),
        "broken": Outcome("failed", (2, 6), "Failed"),
        "optional": Outcome("skipped", (4,), "Disabled"),
    }


def test_list_only_outcomes(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text(
        "The following tests did not run:\n"
        "\t 3 - optional (Skipped)\n"
        "\t 4 - missing (Not Run)\n\n"
        "The following tests FAILED:\n"
        "\t 5 - slow (Timeout)\n"
        "\t 6 - broken (Failed)\n"
    )
    suite = read_ctest(log)
    assert suite.status == "failed"
    assert suite.tests == {
        "optional": Outcome("skipped", (2,), "Skipped"),
        "missing": Outcome("failed", (3,), "Not Run"),
        "slow": Outcome("failed", (6,), "Timeout"),
        "broken": Outcome("failed", (7,), "Failed"),
    }


def test_labelled_failures_and_exception_without_time_separator(tmp_path: Path):
    log = tmp_path / "ctest-edges.log"
    log.write_text(
        "3/3 Test #41: api_test .........................***Exception: SegFault184.06 sec\n"
        "The following tests FAILED:\n"
        "\t 41 - api_test (SEGFAULT)                               gpu\n"
        "\t 15 - qgemm_test (Failed)                               gpu\n"
        "\t 27 - dflash_test (Subprocess aborted)                  gpu\n"
    )
    suite = read_ctest(log)
    assert suite.tests == {
        "api_test": Outcome("failed", (1, 3), "Exception: SegFault"),
        "qgemm_test": Outcome("failed", (4,), "Failed"),
        "dflash_test": Outcome("failed", (5,), "Subprocess aborted"),
    }


def test_failure_results_without_summary(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text(
        "1/7 Test #1: killed ....Subprocess killed***Exception:   0.57 sec\n"
        "2/7 Test #2: illegal ...***Exception: Illegal  0.10 sec\n"
        "3/7 Test #3: timed .....***Timeout (SIGTERM)  3.00 sec\n"
        "4/7 Test #4: pattern ...***Failed  Required regular expression not found. Regex=[ok\n"
        "]  0.12 sec\n"
        "5/7 Test #5: unknown ...Unexpected result  0.50 sec\n"
        "6/7 Test #6: signal ....Subprocess killed***Exception:"
    )
    suite = read_ctest(log)
    assert suite.status == "failed"
    assert suite.tests == {
        "killed": Outcome("failed", (1,), "Subprocess killed***Exception:"),
        "illegal": Outcome("failed", (2,), "Exception: Illegal"),
        "timed": Outcome("failed", (3,), "Timeout (SIGTERM)"),
        "pattern": Outcome("failed", (4,), "Failed  Required regular expression not found. Regex=[ok"),
        "unknown": Outcome("failed", (6,), "Unexpected result"),
        "signal": Outcome("failed", (7,), "Subprocess killed***Exception:"),
    }


def test_interrupted_run(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text("1/3 Test #7: first .... Passed 0.12 sec\n    Start 9: second\n2/3 Test #9: sec")
    suite = read_ctest(log, ["first", "second", "last"])
    assert suite.tests == {
        "first": Outcome("passed", (1,)),
        "second": Outcome("missing_evidence", (2,), "started but unfinished"),
        "last": Outcome("not_reached"),
    }
    unknown = read_ctest(log)
    assert unknown.status == "unknown_selection"
    assert unknown.tests == {
        "first": Outcome("passed", (1,)),
        "second": Outcome("missing_evidence", (2,), "started but unfinished"),
    }


def test_start_without_result_or_inventory(tmp_path: Path):
    log = tmp_path / "ctest-edges.log"
    log.write_text("    Start 41: api_test\n")
    suite = read_ctest(log)
    assert suite.status == "unknown_selection"
    assert suite.tests == {"api_test": Outcome("missing_evidence", (1,), "started but unfinished")}


def test_disabled_without_time_and_truncated_pass(tmp_path: Path):
    log = tmp_path / "ctest-gpu.log"
    log.write_text("1/2 Test #1: optional ....***Not Run (Disabled)\n    Start 2: next\n2/2 Test #2: next .... Passed")
    suite = read_ctest(log, ["optional", "next"])
    assert suite.tests == {
        "optional": Outcome("skipped", (1,), "Disabled"),
        "next": Outcome("missing_evidence", (3,), "incomplete result"),
    }


def test_missing_log_and_explicit_empty_inventory(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text('{"step":"gpu","rc":0,"summary":"100% tests passed"}\n')
    (source,) = read_evidence(tmp_path).sources
    report = read_coverage(source, {"gpu": ["required"], "edges": []})
    assert report.legacy_verdict is None
    assert report.suites["gpu"].status == "missing_evidence"
    assert report.suites["gpu"].tests == {"required": Outcome("missing_evidence")}
    assert report.suites["edges"].status == "not_applicable"


def test_absent_edges_after_gpu_failure(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text('{"step":"gpu","rc":8,"summary":"rc 8"}\n')
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["edges"].status == "not_reached"
    edges = read_coverage(source, {"edges": ["api_test"]}).suites["edges"]
    assert edges.status == "not_reached"
    assert edges.tests == {"api_test": Outcome("not_reached")}


def test_custom_finished_verdict(tmp_path: Path):
    (tmp_path / "summary.md").write_text("Verdict: **control pair complete**.\n")
    source = read_evidence(tmp_path).sources[0]
    assert read_coverage(source, {"edges": ["api_test"]}).suites["edges"].status == "missing_evidence"


def test_absent_edges_on_stopped_or_running_check(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text('{"step":"gpu","rc":0,"summary":"100% tests passed"}\n')
    for verdict in ("fail: no gain: long level", "running"):
        (tmp_path / "summary.md").write_text(f"start to finish. Verdict: **{verdict}**.\n")
        (source,) = read_evidence(tmp_path).sources
        report = read_coverage(source)
        assert report.suites["gpu"].status == "missing_evidence"
        assert report.suites["edges"].status == "not_reached"


@pytest.mark.parametrize(
    "row",
    [
        '{"step":"edges","rc":8}',
        '{"step":"claim","claim":"prompt","signs":{"long":0},"runs":[1]}',
        '{"run":1,"arm":"B","config":"deployed","scenario":"end","failures":["stopped"]}',
    ],
)
def test_later_rows_prove_gpu_stage_reached(tmp_path: Path, row: str):
    (tmp_path / "summary.md").write_text("start to finish. Verdict: **fail: stopped**.\n")
    (tmp_path / "results.jsonl").write_text(row + "\n")
    (source,) = read_evidence(tmp_path).sources
    report = read_coverage(source, {"matvec": ["matvec_test"]})
    assert report.suites["gpu"].status == "unknown_selection"
    assert report.suites["matvec"].status == "missing_evidence"
    assert report.suites["matvec"].tests == {"matvec_test": Outcome("missing_evidence")}


def test_later_log_proves_gpu_stage_reached(tmp_path: Path):
    (tmp_path / "summary.md").write_text("start to finish. Verdict: **fail: long: first token late**.\n")
    (tmp_path / "ctest-edges.log").write_text("1/1 Test #41: api_test .... Passed 1.00 sec\n")
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["gpu"].status == "unknown_selection"
    assert read_coverage(source, {"gpu": ["sample"]}).suites["gpu"].status == "missing_evidence"


def test_served_edge_proves_edges_reached(tmp_path: Path):
    (tmp_path / "summary.md").write_text("start to finish. Verdict: **fail: one-card: stopped**.\n")
    (tmp_path / "results.jsonl").write_text(
        '{"run":1,"arm":"B","config":"one-card","scenario":"end","failures":["stopped"]}\n'
    )
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["edges"].status == "unknown_selection"


def test_absent_step_without_stop_evidence(tmp_path: Path):
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["gpu"].status == "unknown_selection"
    (tmp_path / "summary.md").write_text("start to finish. Verdict: **pass**.\n")
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["edges"].status == "unknown_selection"
    edges = read_coverage(source, {"edges": ["api_test"]}).suites["edges"]
    assert edges.status == "missing_evidence"
    assert edges.tests == {"api_test": Outcome("missing_evidence")}


def test_command_failure_without_log(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text('{"step":"gpu","rc":8,"summary":"rc 8"}\n')
    (source,) = read_evidence(tmp_path).sources
    suite = read_coverage(source, {"gpu": ["required"]}).suites["gpu"]
    assert suite.status == "failed"
    assert suite.log_missing
    assert suite.tests == {"required": Outcome("missing_evidence")}
    unknown = read_coverage(source).suites["gpu"]
    assert unknown.status == "failed"
    assert unknown.log_missing
    assert unknown.tests == {}


def test_nonstandard_ctest_step_failure(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text('{"step":"extra","rc":8,"summary":"rc 8"}\n')
    (tmp_path / "ctest-extra.log").write_text("1/1 Test #7: small ....   Passed   0.12 sec\n")
    (source,) = read_evidence(tmp_path).sources
    suite = read_coverage(source, {"extra": ["small"]}).suites["extra"]
    assert suite.status == "failed"
    assert suite.tests == {"small": Outcome("passed", (1,))}


def test_command_failure_and_omissions(tmp_path: Path):
    verdict = "start to finish. Verdict: **pass, with edges not run**."
    (tmp_path / "summary.md").write_text(
        f"# Check\n\n{verdict}\n\n"
        "| 5. Edges | tests 100% tests passed | pass; not run: long (input missing), one-card (memory limit) |\n"
    )
    (tmp_path / "results.jsonl").write_text(
        '{"step":"matvec","rc":1,"summary":"100% tests passed"}\n'
        '{"note":"same-tokens","id":"a","text":["a","b"]}\n'
        '{"note":"edges: long-two not run: no fixture"}\n'
    )
    (tmp_path / "ctest-matvec.log").write_text("1/1 Test #1: sample ... Passed 0.02 sec\n")
    (source,) = read_evidence(tmp_path).sources
    report = read_coverage(source, {"matvec": ["sample"]})
    assert report.legacy_verdict == verdict
    assert report.suites["matvec"].status == "failed"
    assert report.omitted == {
        "long": Outcome("omitted", (5,), "input missing", tmp_path / "summary.md"),
        "one-card": Outcome("omitted", (5,), "memory limit", tmp_path / "summary.md"),
        "long-two": Outcome("omitted", (3,), "no fixture", tmp_path / "results.jsonl"),
    }


def _invocation(step: str) -> Record:
    root = Path(__file__).parent / "fixtures/checks/suites"
    rows = read_evidence(root).sources[0].rows
    return next(row.data for row in rows if row.kind == "note" and row.data["suite"] == step)


def _save(path: Path, *rows: Record) -> None:
    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_saved_ctest_blocks_pass_on_wrong_card_count(tmp_path: Path):
    saved = _invocation("gpu")
    summary = "ze_smoke_test: expected 2 cards, observed 1"
    saved["results"]["ze_smoke_test"]["cards"] = 1
    saved.update(verdict="blocked", summary=summary)
    _save(tmp_path, saved, {"step": "gpu", "rc": 0, "summary": summary})
    (tmp_path / "ctest-gpu.log").write_text("1/1 Test #7: ze_smoke_test .... Passed 0.12 sec\n")
    (source,) = read_evidence(tmp_path).sources
    coverage = read_coverage(source, {"edges": ["api_test"]})
    assert coverage.suites["gpu"].status == "blocked"
    assert coverage.suites["gpu"].tests["ze_smoke_test"] == Outcome(
        "blocked", (1,), summary, tmp_path / "results.jsonl"
    )
    assert coverage.suites["edges"].status == "not_reached"


@pytest.mark.parametrize(
    ("change", "legacy_rc", "status"),
    [
        ({"required": []}, 0, "missing_evidence"),
        ({"selected": ["ze_smoke_test"]}, 0, "missing_evidence"),
        ({"returncode": 8}, 0, "missing_evidence"),
        ({}, 8, "failed"),
        ({"returncode": 8, "verdict": "blocked"}, 8, "blocked"),
    ],
)
def test_saved_ctest_pass_needs_complete_evidence(tmp_path: Path, change: Record, legacy_rc: int, status: str):
    saved = _invocation("gpu") | change
    _save(tmp_path, saved, {"step": "gpu", "rc": legacy_rc, "summary": saved["summary"]})
    (source,) = read_evidence(tmp_path).sources
    assert read_coverage(source).suites["gpu"].status == status


@pytest.mark.parametrize(("output", "status"), [("SUBCASES END", "blocked"), ("SUBCASE img8 failed 0.9 0.9", "failed")])
def test_saved_encoder_overrides_passing_ctest(tmp_path: Path, output: str, status: Status):
    ctest = _invocation("edges")
    ctest["results"]["api_test"] = {"status": "passed"}
    ctest.update(verdict="pass", returncode=0, summary="3 required tests passed")
    encoder = check_ctest.encoder("flash-next", ["img8"], f"SUBCASE img8 run\n{output}")
    _save(tmp_path, encoder, ctest, {"step": "edges", "rc": 0, "summary": ctest["summary"]})
    (tmp_path / "ctest-edges.log").write_text("1/1 Test #7: encoder_test .... Passed 0.12 sec\n")
    (source,) = read_evidence(tmp_path).sources
    suite = read_coverage(source, {"edges": ["encoder_test"]}).suites["edges"]
    assert suite.status == status
    assert suite.tests["encoder_test"] == Outcome(status, (1,), encoder["summary"], tmp_path / "results.jsonl")

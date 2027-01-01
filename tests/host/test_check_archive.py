"""Replay saved checks through the live quick judge and the offline archive readers."""

import itertools
import json
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tools import check, check_ctest, check_evidence, check_report, verify_history

ROOT = Path(__file__).parent / "fixtures/checks"


def archive(name: str, out: Path) -> tuple[dict[str, Any], str]:
    root = ROOT / name
    check_report.main([str(root), "--out", str(out)])
    report = json.loads((out / "report.json").read_bytes())
    return report["sources"][0], (out / "summary.md").read_text()


class Replay(check.Check):
    """Supply recorded legs instead of launching servers. Exhaustion means there is no next leg."""

    def __init__(self, name: str):
        self.args = Namespace(claim=None, min_gain=0, margin=check.verify_judge.DEFAULT_MARGIN)
        self.decisions = []
        self.store = None
        self._blocks = itertools.count(1)
        self.rows = iter(check_evidence.read_evidence(ROOT / name).sources[0].rows)
        self.runs = []

    def fingerprint(self) -> check.Rec:
        return {}

    def served(
        self,
        arm: str,
        config: str,
        scenarios: Sequence[str],
        *,
        block: int | None = None,
        leg: int = 1,
        retry: bool = False,
        baseline: check.Run | None = None,
    ) -> check.Run:
        run = check.Run(len(self.runs) + 1, arm, config, tuple(scenarios))
        run.drafter = run.configured = "off"
        while True:
            row = next(self.rows)
            if row.kind == "note":
                continue
            assert (row.key.run, row.key.arm, row.key.config) == (run.n, arm, config)
            if row.kind == "request":
                run.requests.append(row.data)
            if row.kind == "end":
                run.swapped_pages = row.data["swapped_pages"]
                run.failures = row.data["failures"]
                self.runs.append(run)
                return run


def test_saved_first_pair(tmp_path: Path):
    replay = Replay("pair")
    # The live judge asks for B2. The old check never recorded it.
    with pytest.raises(StopIteration):
        replay.step3()
    a, b = replay.runs
    assert (a.seconds("four"), b.seconds("four")) == (9.606310552, 11.972629186)
    assert 100 * (b.seconds("four") / a.seconds("four") - 1) == pytest.approx(24.6, abs=0.05)
    data, text = archive("pair", tmp_path / "report")
    four = next(p for p in data["populations"] if p["scenario"] == "four")
    assert four["population"] == "diagnostic"
    assert four["all_legs"]["deltas"]["seconds"]["percent"] is None
    assert "9.606" in text
    assert "11.973" in text
    assert "B1 slower than A1" in text


def test_saved_quick_rounds(tmp_path: Path):
    replay = Replay("rounds")
    assert replay.step3()[0].verdict == "pass"
    assert len(replay.runs) == 4
    replay.round("deployed", check.QUICK)
    runs = replay.runs
    assert "".join(r.arm for r in runs) == "ABBAABBA"
    data, text = archive("rounds", tmp_path / "report")
    quick = {p["scenario"]: p["all_legs"] for p in data["populations"] if p["population"] == "check rounds"}
    assert set(quick) == set(check.QUICK)
    assert quick["four"]["deltas"]["seconds"]["percent"] == pytest.approx(2.56, abs=0.005)
    assert "+2.56%" in text
    for name, comparison in quick.items():
        for arm in comparison["arms"]:
            times = [run.seconds(name) for run in runs if run.arm == arm["arm"]]
            assert [leg["seconds"] for leg in arm["legs"]] == times


@pytest.mark.parametrize(("name", "number", "arm", "case"), [("lost", 7, "A", "long"), ("rounds", 12, "B", "long-two")])
def test_saved_interruption(tmp_path: Path, name: str, number: int, arm: str, case: str):
    root = ROOT / name
    data, text = archive(name, tmp_path / "report")
    assert data["public"]["verdict"] == "incomplete"
    assert not data["public"]["saved_failures"]
    source = data["sources"][0]
    last = source["rows"][-1]
    assert last["kind"] == "warm-up"
    assert (last["data"]["run"], last["data"]["arm"]) == (number, arm)
    assert f"run {number}: {arm} {last['data']['config']}: {case}" in (root / "check.log").read_text()
    assert source["diagnostics"][-1]["reason"] == "missing end"
    assert "missing end" in text
    assert "Verdict: **running**" in text
    with pytest.raises(ValueError, match=r"missing regular file: plan\.json"):
        verify_history.read(root)


def test_saved_ctest_and_junit(tmp_path: Path):
    root = ROOT / "suites"
    data, text = archive("suites", tmp_path / "report")
    assert data["public"]["verdict"] == "failed"
    assert "gpu: passed (1 not_applicable, 21 passed)" in text
    assert "not_applicable hugetlb_kv_ckpt_test" not in text
    assert "edges: failed api_test" in text
    for row in check_evidence.read_evidence(root).sources[0].rows:
        if row.kind != "note":
            continue
        invocation = row.data
        suite = invocation["suite"]
        assert data["coverage"]["suites"][suite]["required"] == invocation["required"]
        xml = root / f"ctest-{suite}.xml"
        results: dict[str, check.Rec] = {}
        check_ctest._reconcile(xml, dict.fromkeys(invocation["selected"], False), results)  # pyright: ignore[reportPrivateUsage]
        assert list(results) == invocation["selected"]
        for name, result in results.items():
            status = result["status"]
            assert status == invocation["results"][name]["status"]
            assert status == data["coverage"]["suites"][suite]["tests"][name]["status"]
        if suite == "gpu":
            assert results["ze_smoke_test"]["cards"] == results["kl_test"]["cards"] == 2
            assert all(results[t]["status"] == "passed" for t in invocation["required"])
        else:
            assert results["api_test"]["status"] == "failed"
            timeout = "FAIL [removed]/api_test.c:296: no event within 60 s"
            assert timeout in xml.read_text()
            assert timeout in (root / "ctest-edges.log").read_text()


def test_saved_exclusion_can_be_required_by_report_inventory(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    inventory = tmp_path / "inventory.json"
    inventory.write_text('{"gpu":["hugetlb_kv_ckpt_test"]}')
    check_report.main([str(ROOT / "suites"), "--inventory", str(inventory), "--format", "pr"])
    public = capsys.readouterr().out
    assert "coverage incomplete" in public
    assert "`hugetlb_kv_ckpt_test` missing evidence" in public

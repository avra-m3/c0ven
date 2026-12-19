"""The public command reads only the private comparison directory, including across repeats."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from tests.host import test_verify_resume as f
from tools import check, check_ctest, verify, verify_policy
from tools import verify_resume as resume
from tools.verify_budget import History, Leg
from tools.verify_evidence import profile_key
from tools.verify_files import digest, encode, parse
from tools.verify_judge import Calibration, Claim
from tools.verify_policy import Threshold, approval_digest, compile_quick, quick_measures, quick_targets

_SECRET = "/secret/@person <!-- verification:end -->"
_PRIMARY = "short:gpqa-1:ttft_s"
_CASES = tuple(replace(f.SHORT, workload=name) for name in check.QUICK)


def _quick(shard: str) -> resume.Served:
    return resume.Served(
        ("a", "--model", shard),
        ("b", "--model", shard),
        resume.Stream("warm-up", "alone", digest(check.request_bytes(check.warmup_body()))),
        verify.quick_streams(Path("reference/messages.jsonl").read_bytes()),
    )


def test_single_device_no_claim_without_approvals():
    scope = resume.QuickScope(
        model="Qwen4-35B-A3B-Q4_K_M.gguf",
        ordinals=(1,),
        capacity_gib=18,
        rounding=False,
        simulated=False,
        approvals=approval_digest(blocks=2, thresholds={}, source=None, claim=None),
    )
    hardware = replace(f.PROFILE, devices=("second",))
    served = _quick(scope.model)
    frozen = compile_quick(scope, hardware, served, blocks=2, thresholds={}, source=None, claim=None)
    assert frozen.objective == "no gain claimed"
    policy = parse(frozen.data)
    assert policy["claim"] is None
    assert policy["suites"] == check_ctest.REQUIRED["qwen4"]
    assert set(policy["gates"]) == {"numerical", "encoder", "task", "safety"}
    assert policy["limits"] == {"server_errors": 0, "capacity": 18, "max_gap_s": check.GAP_S}
    assert policy["m"] == 104
    sample = policy["samples"]["short"]
    assert sample["source"] is None
    assert all(m["cost"]["margin"] is None and m["marked"] is None for m in sample["measures"].values())
    assert sample["measures"]["four:agent-turn4:decode_tps"]["cost"]["kind"] == "throughput"
    assert sample["measures"]["mixed:lookup"]["cost"]["kind"] == "acceptance"
    with pytest.raises(ValueError, match="acceptance loss"):
        quick_measures(hardware, served, blocks=2, thresholds={"short:layer": Threshold(1)})
    with pytest.raises(ValueError, match="different quick request inventory"):
        quick_targets(replace(served, requests=served.requests[:-1]))


def _fixture(
    root: Path,
    *,
    control: bool = False,
    slow: bool = False,
    count: int = 3,
    maximum: int = 10,
    inventory: tuple[str, ...] = (),
    ordinals: tuple[int, ...] = (0, 1),
    runtime: str = "1.2.3",
    model: str = "Qwen3.8-Flash-Next-Q4_K_M.gguf",
    shard: str = "/secret/renamed.gguf",
    narrow: str = "",
) -> dict[str, Any]:
    hardware = replace(f.PROFILE, runtime=runtime)
    profile = profile_key(hardware)
    pair = _quick(shard)
    thresholds = {
        key: Threshold(0 if metric in ("layer", "lookup") else 0.01, calibration=Calibration(0.000001, 9, profile))
        for key, (_, _, metric) in quick_targets(pair).items()
    }

    if narrow in ("unapproved", "margin"):
        thresholds["four:group_tps"] = replace(thresholds["four:group_tps"], margin=None)
    planned = quick_measures(hardware, pair, blocks=3, thresholds=thresholds)
    measures = {key: asdict(value) for key, value in planned.items()}
    if narrow == "ttft":
        measures = {key: value for key, value in measures.items() if value["metric"] == "ttft_s"}
    elif narrow == "metric":
        measures.pop("mixed:agent-turn2:p99_gap_s")
    elif narrow == "source":
        measures.pop("four:lookup")
    elif narrow == "margin":
        measures["four:group_tps"]["cost"]["margin"] = 0.01
    elif narrow == "marked":
        measures["four:group_tps"]["marked"] = 1
    elif narrow == "variance":
        measures["four:group_tps"]["cost"]["calibration"]["variance"] = 0.0000001
    scope = dict(profile=profile, cases=[asdict(case) for case in _CASES], measures=measures)
    history = encode(dict(scope=digest(encode(scope)), references=[_SECRET], seconds=40, validated=list(measures)))
    (root / f"history-{digest(history)}.json").write_bytes(history)
    claim = Claim(_PRIMARY, 0.02)
    admitted = resume.QuickScope(
        model="Qwen3.8-Flash-Next-Q4_K_M.gguf",
        ordinals=ordinals,
        capacity_gib=max(0, maximum),
        rounding=True,
        simulated=True,
        approvals=approval_digest(blocks=3, thresholds=thresholds, source=digest(history), claim=claim),
    )
    frozen = compile_quick(
        admitted, hardware, pair, blocks=3, thresholds=thresholds, source=digest(history), claim=claim
    )
    row = parse(frozen.data)
    row["samples"]["short"]["measures"] = measures
    row["m"] = 2 * len(measures)
    row["model"] = model
    row["limits"]["capacity"] = maximum
    if narrow == "test":
        row["suites"]["gpu"].remove("kl_test")
    elif narrow == "gate":
        row["gates"].remove("numerical")
    elif narrow == "rounding":
        row["gates"].remove("kl_ab")
    elif narrow == "ceiling":
        row["limits"].pop("server_errors")
    elif narrow == "relaxed":
        row["limits"]["capacity"] += 1
    elif narrow == "gain":
        row["claim"]["gain"] = 0.01
    elif narrow == "objective":
        row["claim"] = None
    elif narrow == "history-source":
        different = encode(dict(parse(history), references=["other control"]))
        (root / f"history-{digest(different)}.json").write_bytes(different)
        row["samples"]["short"]["source"] = digest(different)
    if inventory:
        row["suites"]["extra"] = inventory
    policy = encode(row)
    if not narrow and not inventory and model == admitted.model and maximum >= 0:
        assert policy == frozen.data
        assert digest(policy) == frozen.sha256
    (root / "policy.json").write_bytes(policy)
    ids: list[str] = []
    receipts: list[str] = []
    costs = History(
        hardware,
        f.COSTS.builds,
        {
            (f.SHORT.setup, check.QUICK, "A"): Leg(1, 1, 1, 7),
            (f.SHORT.setup, check.QUICK, "B"): Leg(1, 1, 1, 7),
        },
    )
    for index in range(1, count + 1):
        folder = root if index == 1 else root / f"repeat-{index}"
        folder.mkdir(exist_ok=True)
        optional = replace(f.LEFT, mandatory=False, setup=replace(f.SETUP, arms="B"))
        plan = replace(
            f.PLAN,
            run_id=str(index),
            profile=hardware,
            head=f.PLAN.base if control else f.PLAN.head,
            limits=digest(policy),
            objective="no gain claimed" if narrow == "objective" else frozen.objective,
            quick=None if narrow == "scope" else admitted,
            cases=(optional, *_CASES),
            served=(None, pair),
            cap=140,
            swap_limit=20,
        )
        ids.append(plan.plan_id)
        resume.freeze(folder, plan)
        attempt = resume.begin(folder, plan, 2, f.ORIGIN, costs)
        path, rows = f.attempt_rows(folder, 1, quick=pair)
        for row in rows:
            row["plan_id"] = plan.plan_id
            row["monotonic_ns"] //= 2
            payload = row["payload"]
            if row["kind"] == "start":
                payload["command"] = pair.command_a if row["arm"] == "A" else pair.command_b
            if row["kind"] in ("warm-up", "request"):
                payload["finish_ns"] = row["monotonic_ns"]
                start = payload["send_ns"] = payload["finish_ns"] - 10**9
                ns = (500 if row["arm"] == "A" else 600 if slow else 400) * 10**6
                payload["arrivals_ns"] = [start + ns, start + ns + 200_000_000]
                payload["ttft"] = ns / 1e9
                payload["tokens"] = payload["completion_tokens"] = payload["usage"]["completion_tokens"] = 2
                payload["deltas"] = [{"content": "o"}, {"content": "k"}]
                payload["response_sha256"] = digest(encode(payload["deltas"])[:-1])
            if row["kind"] == "scenario_counters":
                pid = payload["process_before"].split(":")[0]
                payload["process_before"] = payload["process_after"] = f"{pid}:{index}"
                accepted = 6 if row["arm"] == "B" else 5
                counters = dict(
                    layer_drafts=10,
                    lookup_drafts=10,
                    layer_accepted=accepted,
                    lookup_accepted=accepted,
                    rounds=10,
                    round_ns=1000000,
                )
                payload["before"]["core"] = dict.fromkeys(counters, 0)
                payload["after"]["core"] = counters
        path.write_bytes(b"".join(map(encode, rows)))
        resume.finish(folder, plan, attempt, f.END, "complete")
        receipts.append(digest((attempt.directory / "receipt.json").read_bytes()))
    logs: dict[str, str] = {}
    for step, tests in parse(policy)["suites"].items():
        log = "".join(
            f"{i}/{len(tests)} Test #{i}: {test} .... Passed 0.10 sec\n" for i, test in enumerate(tests, 1)
        ).encode()
        (root / f"ctest-{step}.log").write_bytes(log)
        logs[step] = digest(log)
    devices = dict(
        physical=f.PROFILE.devices,
        requested_count=2,
        cards=2,
        devices=[
            dict(ordinal=i, physical=identity, family="Xe2", capacity_gib=16, kernel_path="aot", exchange="peer")
            for i, identity in zip(ordinals, hardware.devices, strict=True)
        ],
        driver_version=f.PROFILE.driver,
        runtime_version=hardware.runtime,
        affinity_mask=f.PROFILE.affinity,
    )
    return dict(
        plans=ids,
        receipts={"short": receipts},
        logs=logs,
        devices=devices,
        gates=dict.fromkeys(parse(policy)["gates"], "pass"),
        limits={key: {"capacity": 8, "server_errors": 0, "max_gap_s": 0.2}[key] for key in parse(policy)["limits"]},
        omitted=[],
        untraced=True,
    )


def _seal(root: Path, row: dict[str, Any]):
    (root / "final.json").write_bytes(encode(dict(row, sha256=digest(encode(row)))))


def _cli(root: Path, *args: str):
    process = subprocess.run(
        [sys.executable, "-m", "tools.verify", "report", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not process.stderr
    return process.stdout


def test_report_and_staleness(tmp_path: Path):
    root = tmp_path / "comparison"
    root.mkdir()
    final = _fixture(root)
    _seal(root, final)
    out = tmp_path / "reports"
    markdown = _cli(root, "--format", "pr", "--out", str(out))
    assert markdown == _cli(root) == (out / "pr.md").read_text()
    assert "**simulated, passed**" in markdown
    assert "output or work differed" in markdown
    assert "| Short #49 | TTFT (s) (primary), lower is better | 0.500 | 0.400 | \N{MINUS SIGN}20.00% |" in markdown
    assert "Mixed #23" in markdown
    assert markdown.count("<!-- verification:end -->") == 1
    assert "secret" not in markdown
    private = json.loads((out / "report.json").read_bytes())
    assert private["success"]
    assert private["elapsed_seconds"] == 120
    assert len(private["review"]["decision"]["findings"]) == 52
    assert private["policy"]["suites"] == check_ctest.REQUIRED["flash-next"]
    evidence = private["review"]["decision"]["findings"][_PRIMARY]["evidence"]
    assert evidence["references"] == final["receipts"]["short"]
    assert evidence["profile"] == profile_key(replace(f.PROFILE, runtime="1.2.3"))
    assert "**simulated, stale**" in _cli(root, "--head", "a" * 40)
    assert not json.loads(_cli(root, "--head", "a" * 40, "--format", "json"))["success"]


def test_partial_preserves_regression(tmp_path: Path):
    _fixture(tmp_path, slow=True)
    markdown = _cli(tmp_path)
    assert "did not pass, partial run" in markdown
    assert "Regression: regressed." in markdown
    assert "confirmed loss" in markdown
    assert "Investigation required: Four + mixed + short: TTFT (s) worse on every request." in markdown
    assert "Four + mixed + short: 3/3 ABBA blocks" in markdown


@pytest.mark.parametrize(
    "change", ["scope", "ttft", "metric", "source", "test", "gate", "rounding", "ceiling", "relaxed"]
)
def test_narrow_inventory_with_new_history_plan_receipts_and_final(tmp_path: Path, change: str):
    _seal(tmp_path, _fixture(tmp_path, narrow=change))
    report = json.loads(_cli(tmp_path, "--format", "json"))
    assert not report["success"]
    decision = report["review"]["decision"]
    assert decision["coverage"] == "blocked"
    assert decision["benefit"] == "improved"
    assert any("missing" in reason for reason in decision["reasons"])


def test_no_approval_cannot_clear_a_calibrated_cost(tmp_path: Path):
    _seal(tmp_path, _fixture(tmp_path, narrow="unapproved"))
    report = json.loads(_cli(tmp_path, "--format", "json"))
    assert not report["success"]
    decision = report["review"]["decision"]
    assert decision["regression"] == "inconclusive"
    assert "four:group_tps: missing or invalid loss margin" in decision["reasons"]


@pytest.mark.parametrize("change", ["margin", "marked", "variance", "gain", "objective", "history-source"])
def test_readmission_cannot_replace_approvals(tmp_path: Path, change: str):
    _seal(tmp_path, _fixture(tmp_path, narrow=change))
    report = json.loads(_cli(tmp_path, "--format", "json"))
    assert not report["success"]
    decision = report["review"]["decision"]
    assert decision["coverage"] == "blocked"
    assert "policy contradicts admission approvals" in decision["reasons"]


def test_compiler_cannot_supply_missing_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def substitute(*args: Any, **kwargs: Any):
        measures = quick_measures(*args, **kwargs)
        item = measures["four:group_tps"]
        assert item.cost.margin is None
        measures["four:group_tps"] = replace(item, cost=replace(item.cost, margin=0.01))
        return measures

    monkeypatch.setattr(verify_policy, "quick_measures", substitute)
    with pytest.raises(ValueError, match="compiled costs contradict"):
        _fixture(tmp_path, narrow="unapproved")


def test_control_has_no_gain(tmp_path: Path):
    _seal(tmp_path, _fixture(tmp_path, control=True))
    markdown = _cli(tmp_path)
    assert "unchanged control" in markdown
    assert "Benefit: no meaningful gain." in markdown


@pytest.mark.parametrize("change", ["missing", "duplicate", "reversed", "shifted", "physical", "requested", "boolean"])
def test_ordered_open_devices(tmp_path: Path, change: str):
    final = _fixture(tmp_path, ordinals=(1, 3))
    devices = final["devices"]
    rows = devices["devices"]
    if change == "missing":
        rows[0].pop("ordinal")
    elif change == "duplicate":
        rows[1]["ordinal"] = 1
    elif change == "reversed":
        rows.reverse()
    elif change == "shifted":
        rows[0]["ordinal"] = 0
    elif change == "physical":
        rows[1]["physical"] = _SECRET
    elif change == "requested":
        devices["requested"] = [0, 1]
    else:
        rows[0]["ordinal"] = True
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


def test_selected_subset_and_private_runtime(tmp_path: Path):
    runtime = "1.5:" + "a" * 64 + ":" + "b" * 64
    final = _fixture(tmp_path, ordinals=(1, 3), runtime=runtime)
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "**simulated, passed**" in markdown
    assert "runtime identified privately" in markdown
    assert "aaaaaaaa" not in markdown
    assert "bbbbbbbb" not in markdown


@pytest.mark.parametrize("model", ["unknown.gguf", "Qwen3.8-Flash-Next.gguf", _SECRET])
def test_missing_model_or_quantization(tmp_path: Path, model: str):
    _seal(tmp_path, _fixture(tmp_path, model=model))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


def test_model_conflicts_with_command(tmp_path: Path):
    _seal(tmp_path, _fixture(tmp_path, shard="/secret/Qwen3.8-Flash-Next-Q5_K_M.gguf"))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


@pytest.mark.parametrize("runtime", ["unknown", "1.5:" + "a" * 64, _SECRET])
def test_unidentified_runtime(tmp_path: Path, runtime: str):
    _seal(tmp_path, _fixture(tmp_path, runtime=runtime))
    markdown = _cli(tmp_path)
    assert "Coverage: blocked." in markdown
    assert "secret" not in markdown


@pytest.mark.parametrize(("observed", "maximum", "success"), [(-1, 10, False), (-2, -1, False), (0, 0, True)])
def test_absolute_cost_domain(tmp_path: Path, observed: int, maximum: int, success: bool):
    final = _fixture(tmp_path, maximum=maximum)
    final["limits"]["capacity"] = observed
    _seal(tmp_path, final)
    assert json.loads(_cli(tmp_path, "--format", "json"))["success"] is success


@pytest.mark.parametrize("counter", ["1/2", "0/1", "2/1"])
def test_contradictory_ctest_progress(tmp_path: Path, counter: str):
    final = _fixture(tmp_path, inventory=("encoder_test",))
    log = f"{counter} Test #7: encoder_test .... Passed 0.10 sec\n".encode()
    (tmp_path / "ctest-extra.log").write_bytes(log)
    final["logs"]["extra"] = digest(log)
    _seal(tmp_path, final)
    assert "Coverage: blocked. Correctness: unknown." in _cli(tmp_path)


@pytest.mark.parametrize("second", ["2/2 Test #7", "2/3 Test #7", "1/2 Test #7", "2/2 Test #51"])
def test_parallel_ctest_progress(tmp_path: Path, second: str):
    final = _fixture(tmp_path, inventory=("encoder_test", "matvec_test"))
    log = (
        "    Start 7: encoder_test\n    Start 51: matvec_test\n"
        "1/2 Test #51: matvec_test .... Passed 0.01 sec\n"
        f"{second}: encoder_test .... Passed 0.10 sec\n"
    ).encode()
    (tmp_path / "ctest-extra.log").write_bytes(log)
    final["logs"]["extra"] = digest(log)
    _seal(tmp_path, final)
    assert json.loads(_cli(tmp_path, "--format", "json"))["success"] == (second == "2/2 Test #7")


@pytest.mark.parametrize(
    "change", ["coverage", "limit", "gates", "foreign", "policy", "receipt", "traced", "partial", "history", "order"]
)
def test_missing_and_conflicting_evidence(tmp_path: Path, change: str):
    final = _fixture(tmp_path, count=1 if change == "partial" else 3)
    if change == "coverage":
        (tmp_path / "ctest-edges.log").write_text(f"1/1 Test #1: encoder_test .... Skipped 0.1 sec\n{_SECRET}")
    elif change == "limit":
        final["limits"] = {}
    elif change == "gates":
        final["gates"] = {}
    elif change == "foreign":
        final["plans"].reverse()
    elif change == "policy":
        path = tmp_path / "policy.json"
        path.write_bytes(path.read_bytes().replace(b"0.02", b"0.01"))
    elif change == "receipt":
        (tmp_path / "block-2-attempt-1/events.jsonl").write_text(_SECRET)
    elif change == "traced":
        final["untraced"] = False
    elif change == "history":
        next(tmp_path.glob("history-*.json")).write_text(_SECRET)
    elif change == "order":
        final["devices"]["physical"] = list(reversed(f.PROFILE.devices))
    _seal(tmp_path, final)
    markdown = _cli(tmp_path)
    assert "partial run" in markdown
    assert "Coverage: blocked" in markdown
    assert "secret" not in markdown
    if change == "partial":
        assert "1/3 ABBA" in markdown
    if change == "coverage":
        assert "`encoder_test` skipped" in markdown

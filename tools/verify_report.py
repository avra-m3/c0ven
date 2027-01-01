"""Render a private verification run directory as report.json and summary.md, offline."""

import os
import re
import statistics
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from tools import (
    check,
    check_pr,
    verify_budget,
    verify_final,
    verify_history,
    verify_judge,
    verify_pieces,
    verify_resume,
)
from tools.verify_files import check_policy, digest, encode, interrupted_attempts, parse, raw, require

Rec = dict[str, Any]


def _reason(text: str) -> str:
    # A filename can contain spaces. Keep the diagnosis before the path, not the rest of the line.
    return re.sub(r"""(?<![\w.])['"]?(?:[A-Za-z]:[\\/]|/)[^\n]*""", "[path]", text)


def _sealed(path: Path, required: tuple[str, ...]) -> Rec:
    data = raw(path)
    row = parse(data)
    require(all(key in row for key in required), f"incomplete record: {path.name}")
    body = {key: value for key, value in row.items() if key != "sha256"}
    require(row.get("sha256") == digest(encode(body)), f"changed record: {path.name}")
    return row


def _attempts(root: Path, plan_id: str | None, journal: verify_pieces.Journal | None) -> list[Rec]:
    rows: list[Rec] = []
    interrupted = interrupted_attempts(root)
    for directory in sorted(root.iterdir(), key=lambda path: path.name):
        if not directory.name.startswith("block-"):
            continue
        require(directory.is_dir() and not directory.is_symlink(), "unexpected attempt entry")
        start = _sealed(directory / "start.json", ("version", "plan_id", "block", "attempt", "start", "sha256"))
        require(plan_id is not None and start["plan_id"] == plan_id, "foreign block attempt")
        row: Rec = {
            "block": start["block"],
            "attempt": start["attempt"],
            "start": start["start"],
            "status": "pending",
            "end": None,
            "reason": "",
            "slower": [],
            "candidate_failures": [],
            "artifacts": {},
        }
        outcome_path = directory / "outcome.json"
        if outcome_path.exists():
            outcome = _sealed(
                outcome_path,
                ("version", "plan_id", "block", "attempt", "start", "kind", "reason", "end", "sha256"),
            )
            require(outcome["plan_id"] == plan_id, "foreign block outcome")
            row.update(status=outcome["kind"], end=outcome["end"], reason=_reason(outcome["reason"]))
            receipt_path = directory / "receipt.json"
            sealed = directory / "sealed"
            if receipt_path.exists():
                receipt = _sealed(
                    receipt_path,
                    (
                        "version",
                        "plan_id",
                        "block",
                        "attempt",
                        "end",
                        "artifacts",
                        "slower",
                        "candidate_failures",
                        "sha256",
                    ),
                )
                require(receipt["plan_id"] == plan_id, "foreign block receipt")
                row.update(
                    slower=receipt["slower"],
                    candidate_failures=[_reason(reason) for reason in receipt["candidate_failures"]],
                    artifacts=receipt["artifacts"],
                )
                if "receipt_sha256" in outcome:
                    require(digest(raw(receipt_path)) == outcome["receipt_sha256"], "changed receipt")
            if outcome["kind"] == "complete":
                if not receipt_path.exists() or not sealed.exists(follow_symlinks=False):
                    row.update(status="incomplete", reason="receipt not published")
                else:
                    require(raw(sealed) == raw(outcome_path), "changed completion seal")
                    if directory.name in interrupted:
                        row.update(status="interrupted", reason=_reason(interrupted[directory.name]))
                    elif journal and directory.name not in journal.attempts:
                        row.update(status="interrupted", reason="piece not sealed")
        rows.append(row)
    rows.sort(key=lambda row: (row["attempt"], row["block"]))
    return rows


def _request_rows(events: Path, attempt: Rec, plan_id: str | None, runs: list[check.Run]) -> list[Rec]:
    data = raw(events)
    require(digest(data) == attempt["artifacts"].get("events.jsonl"), "changed event evidence")
    rows: list[Rec] = []
    for line in data.splitlines():
        if not line:
            continue
        row = parse(line)
        if plan_id:
            require(
                (row["plan_id"], row["block"], row["attempt"]) == (plan_id, attempt["block"], attempt["attempt"]),
                "foreign request evidence",
            )
        payload = row.get("payload", {})
        if row["kind"] == "start":
            runs.append(
                check.Run(
                    payload["run"],
                    row["arm"],
                    row["config"],
                    tuple(payload["scenarios"]),
                    configured=payload.get("configured_drafter"),
                )
            )
        elif row["kind"] == "scenario_counters":
            runs[-1].work[row["scenario"]] = payload.get("work", {})
        elif row["kind"] == "end":
            runs[-1].drafter = payload.get("actual_drafter")
            if payload.get("discarded"):
                runs[-1].discarded = True
                if count := len(runs[-1].requests):
                    del rows[-count:]
        if row["kind"] != "request":
            continue
        runs[-1].requests.append(payload)
        rows.append(
            {
                "arm": row.get("arm"),
                "leg": row["leg"],
                "config": row.get("config"),
                "scenario": row.get("scenario"),
                "id": payload.get("id"),
                "mode": payload.get("mode"),
                "seconds": payload.get("seconds"),
                "duration_ns": payload["finish_ns"] - payload["send_ns"],
                "ttft": payload.get("ttft"),
                "decode_tps": payload.get("decode_tps"),
                "tokens": payload.get("tokens"),
                "finish": payload.get("finish"),
                "bad": payload.get("bad", []),
            }
        )
    return rows


def _fixed_group(runs: list[check.Run], inputs: Rec, policy: Rec) -> verify_judge.Decision:
    runs = [r for r in runs if not r.discarded]
    if inputs.get("mock_port") is not None:
        for run in runs:
            run.configured = run.drafter = "off"
    claim = inputs.get("claim")
    primary = verify_judge.PRIMARY.get(claim or "", ("", ""))[0]
    return verify_judge.judge(
        runs,
        policy.get("impact", verify_judge.UNKNOWN),
        claim=claim if runs and primary in runs[0].scenarios else None,
        gain=inputs.get("min_gain", 0),
        margin=inputs.get("margin", verify_judge.DEFAULT_MARGIN),
    )


def fixed_code(root: Path, plan_id: str, journal: verify_pieces.Journal) -> int:
    """Read sealed block timings for the last fixed worker. Leave report publication outside the hold."""
    offline = parse(raw(root / "offline.json"))
    policy = parse(raw(root / "policy.json"))
    control = offline.get("grouping_control")
    code = 0
    for row in _attempts(root, plan_id, journal):
        if row["status"] != "complete" or (control and row["block"] == control["isolated"]):
            continue
        runs: list[check.Run] = []
        directory = root / f"block-{row['block']}-attempt-{row['attempt']}"
        _request_rows(directory / "events.jsonl", row, plan_id, runs)
        decision = _fixed_group(runs, offline["inputs"], policy)
        if decision.code == 1:
            return 1
        code = decision.code or code
    return code


def _grouping(control: Rec, blocks: list[Rec], requests: dict[int, list[Rec]]) -> Rec:
    grouped: int = control["grouped"]
    isolated: int = control["isolated"]
    for number in (grouped, isolated):
        if number not in requests:
            block = blocks[number - 1]
            reason = block["reason"] or block["planned_reason"] or block["status"]
            if block["status"] == "complete":
                reason = "candidate failure"
            return dict(control, status="unknown", reason=f"block {number}: {reason}")

    # Run.seconds uses the slowest request in each leg. Pair ABBA positions so opposite effects
    # on A and B (or on the two repeats) cannot cancel one another.
    arms: dict[str, Rec] = {}
    for arm, legs in (("A", (1, 4)), ("B", (2, 3))):
        samples: list[Rec] = []
        for leg in legs:
            times: list[int] = []
            for number in (grouped, isolated):
                values = [
                    r["duration_ns"]
                    for r in requests[number]
                    if r["scenario"] == control["case"] and r["arm"] == arm and r["leg"] == leg
                ]
                if not values or not all(type(ns) is int and ns > 0 for ns in values):
                    return dict(control, status="unknown", reason=f"missing time for block {number}, leg {leg}")
                times.append(max(values))
            shared, alone = times
            samples.append(
                dict(leg=leg, grouped_s=shared / 1e9, isolated_s=alone / 1e9, delta=(shared - alone) / alone)
            )
        differs = any(abs(sample["delta"]) > control["tolerance"] for sample in samples)
        arms[arm] = dict(status="different" if differs else "equal", samples=samples)
    flagged = any(row["status"] == "different" for row in arms.values())
    blocks[grouped - 1]["grouping_flagged"] = flagged
    return dict(control, status="different" if flagged else "equal", arms=arms)


def _metrics(rows: list[Rec]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Rec]] = {}
    for row in rows:
        grouped.setdefault((str(row["arm"]), str(row["scenario"])), []).append(row)
    result: dict[str, Any] = {}
    for (arm, scenario), items in sorted(grouped.items()):
        entry: Rec = result.setdefault(arm, {}).setdefault(scenario, {})
        entry["requests"] = len(items)
        for key in ("seconds", "ttft", "decode_tps", "tokens"):
            values: list[float] = []
            for item in items:
                value = item.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values.append(float(value))
            entry[key] = {
                "count": len(values),
                "median": statistics.median(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        entry["finishes"] = sorted({str(item.get("finish")) for item in items})
    return result


def _write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        name = tmp.name
    Path(name).chmod(0o600)
    Path(name).replace(path)


def _show(row: Rec, key: str) -> str:
    value = row[key]["median"]
    return "-" if value is None else f"{float(value):.3f}"


def _deferred(item: verify_budget.Deferral, decision: verify_budget.Decision) -> Rec:
    reason = {
        "hard cap": "deferred by the time cap",
        "unknown cost under hard cap": "deferred by the time cap: no estimate available",
        "not reached after mandatory block": "deferred by the time cap after an earlier required block",
    }.get(item.reason, item.reason)
    return dict(
        status="deferred",
        reason=reason,
        estimate_s=item.estimate_s,
        used_s=decision.used_s,
        remaining_s=decision.remaining_s,
        cap_s=decision.cap,
    )


def _final_tests(
    root: Path, latest: verify_budget.Decision | None, plan_id: str | None, journal: verify_pieces.Journal | None
) -> Rec:
    """The latest outcome of the required final tests and every attempt, however later ones ended."""
    attempts = verify_final.read(root, plan_id) if plan_id else []
    for index, entry in enumerate(attempts):
        require((entry.suite is not None) == (journal is not None), "different final test mode")
        if journal and entry.status in ("passed", "complete") and f"final-{entry.number}" not in journal.attempts:
            attempts[index] = replace(entry, status="interrupted", reason="piece not sealed")
    row: Rec = dict(status="not run", reason="")
    if attempts:
        last = attempts[-1]
        row.update(
            status=last.status if last.status in ("passed", "failed") else "not run", reason=_reason(last.reason)
        )
    item = next((entry for entry in latest.deferred if entry.block is None), None) if latest else None
    if row["status"] != "passed" and latest and item and (not attempts or latest.used_s >= attempts[-1].start_s):
        deferral = _deferred(item, latest)
        del deferral["status"]
        if row["status"] == "failed":
            deferral["reason"] = f"{row['reason']}; retry {deferral['reason']}"
        row.update(deferral)
    row["attempts"] = [
        dict(
            attempt=entry.number,
            status=entry.status,
            reason=_reason(entry.reason),
            seconds=entry.seconds,
            suite=entry.suite,
            logs=entry.logs,
        )
        for entry in attempts
    ]
    return row


def _closing_guard(directory: Path, swap_limit: int | None) -> Rec | None:
    end = directory / "end.json"
    if not end.exists(follow_symlinks=False):
        return dict(status="incomplete", reason="missing reservation end.json")
    boundary, recovered = verify_resume.read_standalone_end(end)
    try:
        boundary.check_totals(swap_limit, None)
    except verify_resume.GuardStop as exc:
        return dict(status="failed", reason=str(exc))
    if boundary.eligible:
        return None
    # Older recovered totals lack a marker, but may have the observer's stop timestamp.
    if recovered or (directory / "detected.json").exists(follow_symlinks=False):
        return dict(status="incomplete", reason="reservation interrupted")
    return dict(status="failed", reason="ineligible host boundary")


def _reservations(
    root: Path, offline_id: str, swap_limit: int | None
) -> tuple[verify_pieces.Journal | None, Rec, Rec | None]:
    count = len(list(root.glob("reservation-*")))
    journal = None
    row = None
    guard = None
    for number in range(1, count + 1):
        directory = root / f"reservation-{number}"
        require(directory.is_dir() and not directory.is_symlink(), "invalid reservation directory")
        start = raw(directory / "start.json")
        header = parse(start)
        if "piece" in header:
            require(number == 1, "mixed reservation modes")
            journal = verify_pieces.for_report(root, header["piece"]["preparation"])
            row = journal.gpu
            break
        require(not any(directory.glob("piece.*")), "missing piece header")
        path = directory / "gpu-tests.json"
        if path.exists(follow_symlinks=False):
            row = parse(raw(path))
            require(
                row.pop("sha256", None) == digest(encode(row))
                and row.get("start") == digest(start)
                and row.get("offline") == offline_id
                and row.get("status") in ("passed", "failed"),
                "changed GPU test result",
            )
        elif row and row["status"] == "passed":
            # Each standalone reservation must earn its own pass.
            row = None
        if number == count:
            guard = _closing_guard(directory, swap_limit)
    if row is None:
        return journal, dict(status="not run", reason=""), guard
    require(row.get("status") in ("passed", "failed"), "unknown GPU test outcome")
    return journal, dict(status=row["status"], reason=_reason(row["reason"])), guard


def _admission(root: Path, offline_id: str, *, mock: bool) -> tuple[str | None, int | None]:
    admission = root / "admission.json"
    comparison = root / "plan.json"
    frozen = comparison.exists(follow_symlinks=False)
    if not frozen:
        require(not any(root.glob("final-*")), "missing final tests plan")
        if not admission.exists(follow_symlinks=False):
            return None, None
    envelope = parse(raw(admission))
    manifest = envelope["manifest"]
    require(manifest["offline_sha256"] == offline_id, "offline plan changed")
    if not frozen:
        return None, None
    data = raw(comparison)
    plan = parse(data)
    plan_id = digest(data)
    require(
        digest(encode(manifest)) == plan["fixtures"] and envelope["comparison_sha256"] == plan_id,
        "changed comparison or admission",
    )
    check_policy(root, plan["limits"], plan["profile"]["build"], mock=mock)
    comparison_plan = verify_history.comparison(root)
    verify_resume.check_replay(root, comparison_plan)
    return plan_id, comparison_plan.swap_limit


def _budget(row: Rec) -> str:
    estimate = "estimate unknown" if row["estimate_s"] is None else f"{row['estimate_s']:.2f} s estimated"
    text = f"{row['reason']}: {estimate}, {row['used_s']:.2f} s used"
    return text if row["remaining_s"] is None else f"{text}, {row['remaining_s']:.2f} s remaining"


def _assessment(
    inputs: Rec,
    decisions: list[Rec],
    runs: list[check.Run],
    logs: list[Path],
    *,
    failed: bool,
    complete: bool,
    gaps: list[str],
    root: Path | None = None,
) -> Rec:
    retries = sum(r.discarded for r in runs)
    runs = [r for r in runs if not r.discarded]
    statuses = {d["regression"] for d in decisions}
    order = ("hard stop", "regression", "unfinished", "inconclusive", "no regression shown", "not compared")
    regression = next((s for s in order if s in statuses), "not assessed")
    failed = failed or regression in order[:2]
    benefit = next(
        (d["benefit"] for d in decisions if d["benefit"] != "not claimed"),
        "inconclusive" if inputs.get("claim") else "not claimed",
    )
    repeat = [d["cases"] for d in decisions if d["repeat"]] if not failed else []
    tests: Rec = {}
    for log in logs:
        if not log.is_file():
            continue
        for line in log.read_bytes().splitlines():
            row = parse(line)
            if row.get("event") == "ctest":
                tests[row["suite"]] = {k: v["status"] for k, v in row["results"].items()}
    done = sorted({s for run in runs if not run.failures for s in run.scenarios if run.ran(s)})
    missing = sorted(set(gaps) | (set(inputs.get("skips", {})) - set(done)))
    skipped = any(state not in ("passed", "not_applicable") for suite in tests.values() for state in suite.values())
    test_failure = any("failed" in suite.values() for suite in tests.values()) or any(r.failures for r in runs)
    hardware = None
    if root and (root / "plan.json").is_file():
        target = parse(raw(root / "admission.json"))["manifest"]["target"]
        inventory = target["inventory"]
        hardware = dict(
            cards=[inventory["visible"][i] for i in target["ordinals"]], runtime=inventory["runtime"].split(":")[0]
        )
    observed = [
        dict(
            scenario=r["scenario"],
            arm=run.arm,
            ttft=r.get("ttft"),
            decode=r.get("decode_tps"),
            seconds=r.get("seconds"),
        )
        for run in runs
        for r in run.requests
        if r["scenario"] in done and not any(d["metrics"] and r["scenario"] in d["cases"] for d in decisions)
    ]
    return dict(
        exit_code=1 if failed else verify_judge.exit_code(regression, benefit),
        coverage="complete" if complete and not missing and not repeat and not skipped else "partial",
        failed=failed,
        correctness="failed" if test_failure else "passed" if complete else "unknown",
        regression=regression,
        benefit=benefit,
        repeat=repeat,
        observations=observed,
        swap_retries=retries,
        decisions=decisions,
        tested=done,
        missing=missing,
        tests=tests,
        hardware=hardware,
        drafters=sorted({r.drafter for r in runs if r.drafter}),
        min_gain=inputs.get("min_gain", 0),
        margin=inputs.get("margin", verify_judge.DEFAULT_MARGIN),
    )


def _adaptive(root: Path, inputs: Rec, journal: verify_pieces.Journal | None) -> tuple[Rec, str]:
    suites, failure = verify_pieces.check_suites(root, journal) if journal else ([], None)
    rows = [parse(raw(s / "check.json")) for s in suites if (s / "check.json").is_file()]
    runs = [check.Run.from_stored(leg) for row in rows for leg in row["runs"]]
    latest = rows[-1] if rows else {}
    complete = bool(
        latest.get("verdict", "").startswith(("pass", "needs a decision"))
        and journal
        and len(rows) == len(journal.passed)
        and not journal.unresolved
        and not failure
    )
    gaps = [name for name in inputs["cases"] if not any(r.ran(name) and not r.failures for r in runs)]
    done = journal.done if journal else frozenset[str]()
    required = ["gpu", "edges"]
    if inputs.get("rounding"):
        required += ["kl", "kl-prompt-512"] if inputs.get("claim") == "prompt" else ["kl"]
    gaps.extend(name for name in required if name not in done)
    plan = {key: inputs.get(key) for key in ("base", "head", "runner", "claim", "profile", "cases")}
    plan.update(check=True, model=Path(inputs["model"]).name)
    report: Rec = dict(version=1, plan=plan, simulated=inputs.get("mock_port") is not None)
    report["verification"] = _assessment(
        inputs,
        latest.get("decisions", []),
        runs,
        [s / "results.jsonl" for s in suites],
        failed=bool(failure),
        complete=complete,
        gaps=gaps,
        root=root,
    )
    return report, check_pr.verification(report)


def write_check(runner: check.Check) -> None:
    """Publish report.json and pr.md for a direct check, including an early stop."""
    plan: Rec = dict(
        base=runner.key["a"],
        head=runner.candidate,
        claim=runner.args.claim,
        model=runner.args.model.name,
        min_gain=runner.args.min_gain,
        margin=runner.args.margin,
        skips=runner.skip,
    )
    complete = runner.verdict.startswith(("pass", "needs a decision"))
    gaps = [
        s
        for s in (*check.STANDARD, "long", "long-two", "one-card", "same-tokens")
        if not any(r.ran(s) and not r.failures for r in runner.runs)
    ]
    result = _assessment(
        plan,
        [asdict(d) for d in runner.decisions],
        runner.runs,
        [runner.out / "results.jsonl"],
        failed=runner.verdict.startswith(("fail:", "blocked:")),
        complete=complete,
        gaps=gaps,
    )
    report: Rec = dict(version=1, plan=plan, verification=result, simulated=runner.mock_backend)
    _write(runner.out / "report.json", encode(report))
    _write(runner.out / "pr.md", check_pr.verification(report).encode())


def build(root: Path) -> tuple[Rec, str]:
    """Read a run offline. Return portable data and Markdown. Invalid evidence raises ValueError or OSError."""
    try:
        return _build(root)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid verification evidence") from exc


def _build(root: Path) -> tuple[Rec, str]:
    require(root.is_dir() and not root.is_symlink(), "expected a run directory")
    offline_data = raw(root / "offline.json")
    offline_id = digest(offline_data)
    offline = parse(offline_data)
    inputs = offline["inputs"]
    plan_id, swap_limit = _admission(root, offline_id, mock=inputs.get("mock_port") is not None)
    journal, gpu, guard = _reservations(root, offline_id, swap_limit)
    if inputs.get("check"):
        return _adaptive(root, inputs, journal)
    attempts = _attempts(root, plan_id, journal)
    decisions = verify_budget.decisions(root)
    cap = decisions[-1].cap if decisions else inputs["cap"]
    latest = next((row for row in reversed(decisions) if row.deferred), None)
    control = offline.get("grouping_control")
    blocks: list[Rec] = []
    for index, block in enumerate(offline["budget"]["blocks"], 1):
        cases = [case["workload"] for case in block["cases"]]
        matching = [row for row in attempts if row["block"] == index]
        done = [row for row in matching if row["status"] == "complete"]
        blocks.append(
            {
                "block": index,
                "config": block["cases"][0]["setup"]["config"],
                "cases": cases,
                "planned": block["deferred"] is None,
                "planned_reason": block["deferred"] or "",
                "status": "complete" if done else matching[-1]["status"] if matching else "not run",
                "reason": matching[-1]["reason"] if matching else "",
                "attempts": len(matching),
                "end": done[-1]["end"] if done else None,
            }
        )
        if latest and (not matching or matching[-1]["attempt"] <= latest.attempts) and not done:
            item = next((entry for entry in latest.deferred if entry.block == index), None)
            if item:
                blocks[-1].update(_deferred(item, latest))
    metrics: dict[str, Any] = {}
    samples: dict[int, list[Rec]] = {}
    judgments: list[Rec] = []
    measured: list[check.Run] = []
    policy = parse(raw(root / "policy.json")) if plan_id else {}
    for row in attempts:
        if row["status"] != "complete":
            continue
        directory = next(
            (path for path in root.iterdir() if path.name == f"block-{row['block']}-attempt-{row['attempt']}"),
            None,
        )
        if directory is None:
            continue
        runs: list[check.Run] = []
        requests = _request_rows(directory / "events.jsonl", row, plan_id, runs)
        if control and row["block"] in (control["grouped"], control["isolated"]):
            if not row["candidate_failures"]:
                samples[row["block"]] = requests
            if row["block"] == control["isolated"]:
                continue
        measured.extend(runs)
        decision = _fixed_group(runs, inputs, policy)
        judgments.append(parse(encode(asdict(decision))))
        block_metrics = _metrics(requests)
        for arm, scenarios in block_metrics.items():
            for scenario, values in scenarios.items():
                metrics.setdefault(arm, {}).setdefault(scenario, values)
    uncovered = [case for block in blocks if block["status"] != "complete" for case in block["cases"]]
    if gpu["status"] != "passed" and (root / "reservation-1").exists():
        uncovered.append("GPU tests")
    final = _final_tests(root, latest, plan_id, journal)
    if final["status"] != "passed":
        uncovered.append("final tests")
    report: Rec = {
        "version": 1,
        "plan": {
            "base": inputs["base"],
            "head": inputs["head"],
            "runner": inputs["runner"],
            "suite": inputs.get("suite", "standard"),
            "claim": inputs.get("claim"),
            "objective": inputs.get("objective", "no gain claimed"),
            "model": Path(inputs["model"]).name,
            "devices": len(offline["selection"]["ordinals"] or []) or "pending",
            "target": inputs["target"],
            "cap": cap,
            "original_cap": inputs["cap"],
            "cases": inputs["cases"],
            "skipped": {case: _reason(reason) for case, reason in inputs.get("skips", {}).items()},
        },
        "coverage": {
            "blocks": blocks,
            "attempts": attempts,
            "gpu_tests": gpu,
            "final_tests": final,
            "uncovered": uncovered,
        },
        "metrics": metrics,
    }
    failed = (
        (guard is not None and guard["status"] == "failed")
        or gpu["status"] == "failed"
        or final["status"] == "failed"
        or any(row["candidate_failures"] or row["status"] in ("candidate", "baseline") for row in attempts)
    )
    logs = (
        [d / "results.jsonl" for d in verify_pieces.check_suites(root, journal)[0]]
        if journal
        else [p / "results.jsonl" for pattern in ("reservation-*", "final-*") for p in sorted(root.glob(pattern))]
    )
    report["verification"] = _assessment(
        inputs,
        judgments,
        measured,
        logs,
        failed=failed,
        complete=guard is None
        and not uncovered
        and not failed
        and inputs.get("suite") != "screen"
        and gpu["status"] == "passed",
        gaps=uncovered,
        root=root,
    )
    if guard:
        report["coverage"]["host_guard"] = guard
        if not report["verification"]["exit_code"]:
            report["verification"]["exit_code"] = verify_judge.NEEDS_DECISION
    detail = _budget(final) if "used_s" in final else final["reason"]
    status = check_pr.status_line(report)
    lines = [
        f"# Verification of `{inputs['head'][:12]}` against `{inputs['base'][:12]}`: {status}",
        "",
        f"Suite: {report['plan']['suite']}. Objective: {report['plan']['objective']}.",
        f"Runner: `{inputs['runner'][:12]}`. Model: {Path(inputs['model']).name}. "
        f"Devices requested: {report['plan']['devices']}.",
        f"Target: {inputs['target']:g} s. Cap: {cap if cap is not None else 'none'} s.",
        f"Uncovered ({len(uncovered)}): {', '.join(uncovered) or 'none'}",
        *([f"Host guard: {guard['reason']}."] if guard else []),
        f"GPU tests: {gpu['status']}{f' ({gpu["reason"]})' if gpu['reason'] else ''}.",
        f"Final tests: {final['status']}{f' ({detail})' if detail else ''}.",
        *(
            f"Earlier final tests, attempt {row['attempt']}: {row['status']}"
            + (f" ({row['reason']})" if row["reason"] else "")
            + "."
            for row in final["attempts"][:-1]
        ),
        *(
            f"Final suite {row['suite']}, attempt {row['attempt']}: {row['status']}. Logs: `{row['logs']}`."
            for row in final["attempts"]
            if row["suite"]
        ),
        "",
    ]
    if inputs.get("mock_port") is not None:
        report["simulated"] = True
        lines.insert(0, "**Mock run. No hardware results.**\n")
    if control:
        result = _grouping(control, blocks, samples)
        report["grouping_control"] = result
        label = f"Grouping control for {control['case']} (tolerance {control['tolerance']:.1%})"
        if result["status"] == "unknown":
            message = f"unknown: {result['reason']}"
        else:
            message = "order/cache effect; grouping flagged" if result["status"] == "different" else "within tolerance"
            for arm, item in result["arms"].items():
                message += f"; {arm} " + ", ".join(f"{sample['delta']:+.2%}" for sample in item["samples"])
        lines += [f"{label}: {message}.", ""]
    lines += [
        "| Block | Config | Cases | Status | Attempts | Slower | Candidate failures |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in blocks:
        detail = next((item for item in reversed(attempts) if item["block"] == row["block"]), None)
        slower = ", ".join(detail["slower"]) if detail and detail["slower"] else "-"
        failures = "; ".join(detail["candidate_failures"]) if detail and detail["candidate_failures"] else "-"
        status = str(row["status"])
        if status == "deferred":
            status = _budget(row)
        elif detail and detail["status"] != "complete" and detail["reason"]:
            status += f" ({detail['reason']})"
        lines.append(
            f"| {row['block']} | {row['config']} | {', '.join(row['cases'])} | {status} | "
            f"{row['attempts']} | {slower} | {failures} |"
        )
    if inputs.get("skips"):
        lines += ["", "Skipped cases:", ""]
        lines += [f"- {name}: {reason}" for name, reason in sorted(report["plan"]["skipped"].items())]
    if metrics:
        lines += [
            "",
            "| Arm | Scenario | Requests | Time median, s | First token median, s | Decode median, tokens/s |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for arm in sorted(metrics):
            for scenario in sorted(metrics[arm]):
                row = metrics[arm][scenario]
                lines.append(
                    f"| {arm} | {scenario} | {row['requests']} | {_show(row, 'seconds')} | {_show(row, 'ttft')} | "
                    f"{_show(row, 'decode_tps')} |"
                )
        lines += ["", "Values are medians over request rows in complete blocks."]
    else:
        lines += ["", "No complete block has measured request rows yet."]
    return report, "\n".join(lines) + "\n\n" + check_pr.verification(report)


def write(root: Path, *, head: str | None = None) -> Rec:
    """Write private reports and pr.md. Mark pr.md stale if the supplied full PR head differs."""
    report, summary = build(root)
    _write(root / "report.json", encode(report))
    if not report["plan"].get("check"):
        _write(root / "summary.md", summary.encode())
    _write(root / "pr.md", check_pr.verification(report, head).encode())
    return report

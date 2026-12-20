"""Render a private verification run directory as report.json and summary.md, offline."""

import os
import statistics
import tempfile
from pathlib import Path
from typing import Any

from tools.verify_files import digest, encode, parse, raw, require

Rec = dict[str, Any]


def _sealed(path: Path, required: tuple[str, ...]) -> Rec:
    data = raw(path)
    row = parse(data)
    require(all(key in row for key in required), f"incomplete record: {path.name}")
    body = {key: value for key, value in row.items() if key != "sha256"}
    require(row.get("sha256") == digest(encode(body)), f"changed record: {path.name}")
    return row


def _attempts(root: Path) -> list[Rec]:
    rows: list[Rec] = []
    for directory in sorted(root.iterdir(), key=lambda path: path.name):
        if not directory.name.startswith("block-"):
            continue
        require(directory.is_dir() and not directory.is_symlink(), "unexpected attempt entry")
        start = _sealed(directory / "start.json", ("version", "plan_id", "block", "attempt", "start", "sha256"))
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
            row.update(status=outcome["kind"], end=outcome["end"], reason=outcome["reason"])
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
                row.update(
                    slower=receipt["slower"],
                    candidate_failures=receipt["candidate_failures"],
                    artifacts=receipt["artifacts"],
                )
                if "receipt_sha256" in outcome:
                    require(digest(raw(receipt_path)) == outcome["receipt_sha256"], "changed receipt")
            if outcome["kind"] == "complete":
                if not receipt_path.exists() or not sealed.exists(follow_symlinks=False):
                    row.update(status="incomplete", reason="receipt not published")
                else:
                    require(raw(sealed) == raw(outcome_path), "changed completion seal")
        rows.append(row)
    rows.sort(key=lambda row: (row["attempt"], row["block"]))
    return rows


def _request_rows(events: Path) -> list[Rec]:
    if not events.exists():
        return []
    rows: list[Rec] = []
    for line in events.read_bytes().splitlines():
        if not line:
            continue
        row = parse(line)
        if row.get("kind") != "request":
            continue
        payload = row.get("payload", {})
        rows.append(
            {
                "arm": row.get("arm"),
                "config": row.get("config"),
                "scenario": row.get("scenario"),
                "id": payload.get("id"),
                "mode": payload.get("mode"),
                "seconds": payload.get("seconds"),
                "ttft": payload.get("ttft"),
                "decode_tps": payload.get("decode_tps"),
                "tokens": payload.get("tokens"),
                "finish": payload.get("finish"),
                "bad": payload.get("bad", []),
            }
        )
    return rows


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


def build(root: Path) -> tuple[Rec, str]:
    """Read a run directory and return its portable report object and Markdown summary."""
    require(root.is_dir() and not root.is_symlink(), "expected a run directory")
    offline = parse(raw(root / "offline.json"))
    inputs = offline["inputs"]
    attempts = _attempts(root)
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
    metrics: dict[str, Any] = {}
    for row in attempts:
        if row["status"] != "complete":
            continue
        directory = next(
            (path for path in root.iterdir() if path.name == f"block-{row['block']}-attempt-{row['attempt']}"),
            None,
        )
        if directory is None:
            continue
        block_metrics = _metrics(_request_rows(directory / "events.jsonl"))
        for arm, scenarios in block_metrics.items():
            for scenario, values in scenarios.items():
                metrics.setdefault(arm, {}).setdefault(scenario, values)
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
            "cap": inputs["cap"],
            "cases": [case["workload"] for block in offline["budget"]["blocks"] for case in block["cases"]],
            "skipped": inputs.get("skips", {}),
        },
        "coverage": {"blocks": blocks, "attempts": attempts},
        "metrics": metrics,
    }
    lines = [
        f"# Verification of `{inputs['head'][:12]}` against `{inputs['base'][:12]}`",
        "",
        f"Suite: {report['plan']['suite']}. Objective: {report['plan']['objective']}.",
        f"Runner: `{inputs['runner'][:12]}`. Model: {Path(inputs['model']).name}. "
        f"Devices requested: {report['plan']['devices']}.",
        f"Target: {inputs['target']:g} s. Cap: {inputs['cap'] if inputs['cap'] is not None else 'none'} s.",
        "",
        "| Block | Config | Cases | Status | Attempts | Slower | Candidate failures |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in blocks:
        detail = next((item for item in reversed(attempts) if item["block"] == row["block"]), None)
        slower = ", ".join(detail["slower"]) if detail and detail["slower"] else "-"
        failures = "; ".join(detail["candidate_failures"]) if detail and detail["candidate_failures"] else "-"
        status = str(row["status"])
        if detail and detail["status"] != "complete" and detail["reason"]:
            status += f" ({detail['reason']})"
        lines.append(
            f"| {row['block']} | {row['config']} | {', '.join(row['cases'])} | {status} | "
            f"{row['attempts']} | {slower} | {failures} |"
        )
    if inputs.get("skips"):
        lines += ["", "Skipped cases:", ""]
        lines += [f"- {name}: {reason}" for name, reason in sorted(inputs["skips"].items())]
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
        lines += ["", "Values are medians over request rows in complete blocks; this report does not judge a claim."]
    else:
        lines += ["", "No complete block has measured request rows yet."]
    return report, "\n".join(lines) + "\n"


def write(root: Path) -> Rec:
    """Write report.json and summary.md in `root`, replacing earlier renders with identical data."""
    report, summary = build(root)
    _write(root / "report.json", encode(report))
    _write(root / "summary.md", summary.encode())
    return report

"""Offline review of one private served comparison and its ordered repeats.

The trusted runner freezes the policy before sampling and publishes the final inventory
after all attempts. Digests detect drift, not a dishonest runner. Read under exclusive access.
"""

import argparse
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools import verify_budget
from tools.check_coverage import Coverage, Outcome, Suite, read_ctest
from tools.check_devices import Devices, device_evidence
from tools.check_pr import ReviewedCheck, render_reviews
from tools.check_public import public_hardware, public_model
from tools.verify_budget import Case, Profile, Setup
from tools.verify_evidence import Measure, Sample, observations, profile_key
from tools.verify_files import digest, encode, parse, publish, raw, require
from tools.verify_judge import Calibration, Claim, Correctness, Cost, Family, HardLimit
from tools.verify_repeat import Group, review
from tools.verify_resume import CandidateFailure, Comparison, Served, Stream

type Row = dict[str, Any]


def _comparison(path: Path) -> Comparison:
    data = raw(path / "plan.json")
    row = parse(data)
    require(row.pop("version") == 1, "expected admitted comparison")
    profile = row["profile"]
    profile["devices"] = tuple(profile["devices"])
    row["profile"] = Profile(**profile)
    row["argv"] = tuple(row["argv"])
    for case in row["cases"]:
        require(type(case["mandatory"]) is bool and type(case["share"]) is bool, "invalid case")
        case["setup"] = Setup(**case["setup"])
    row["cases"] = tuple(Case(**case) for case in row["cases"])
    row["served"] = tuple(
        Served(
            tuple(item["command_a"]),
            tuple(item["command_b"]),
            Stream(**item["warmup"]),
            tuple(tuple(Stream(**stream) for stream in streams) for streams in item["requests"]),
        )
        if item is not None
        else None
        for item in row["served"]
    )
    plan = Comparison(**row)
    require(plan.plan_id == digest(data), "changed comparison")
    return plan


def _names(values: list[str]) -> tuple[str, ...]:
    require(type(values) is list and len(set(values)) == len(values) and all(v.strip() for v in values), "bad names")
    return tuple(values)


def _number(value: object) -> bool:
    return type(value) in (int, float)


def _measure(item: Row) -> Measure:
    cost = item["cost"].copy()
    calibration = cost["calibration"]
    if calibration is not None:
        require(_number(calibration["variance"]) and type(calibration["df"]) is int, "invalid calibration")
        cost["calibration"] = Calibration(**calibration)
    require(type(cost["control"]) is bool and type(item["fixed_work"]) is bool, "invalid comparison mode")
    require(all(v is None or _number(v) for v in (cost["margin"], item["marked"])), "invalid threshold")
    stream = Stream(**item["stream"]) if item["stream"] is not None else None
    measure = Measure(item["workload"], item["metric"], Cost(**cost), stream, item["marked"], item["fixed_work"])
    require(asdict(measure) == item, "incomplete measure")
    return measure


def _samples(root: Path, policy: Row, plan: Comparison) -> dict[str, Sample]:
    profile = profile_key(plan.profile)
    require(policy["profile"] == profile, "foreign timing policy")
    blocks = {cases[0].workload: cases for cases in verify_budget.groups(plan.cases)}
    samples: dict[str, Sample] = {}
    for name, item in policy["samples"].items():
        require(set(item) == {"measures", "source"}, "invalid sample")
        measures = {k: _measure(m) for k, m in item["measures"].items()}
        source = item["source"]
        if source is None:
            samples[name] = Sample(measures, None)
            continue
        require(bool(re.fullmatch("[0-9a-f]{64}", source)), "invalid local history reference")
        data = raw(root / f"history-{source}.json")
        require(digest(data) == source, "changed history")
        history = parse(data)
        scope = dict(profile=profile, cases=[asdict(c) for c in blocks[name]], measures=item["measures"])
        require(history["scope"] == digest(encode(scope)), "foreign cost or calibration")
        require(bool(_names(history["references"])), "missing validation references")
        seconds = history["seconds"]
        require(seconds is None or _number(seconds), "invalid cost")
        validated = frozenset(_names(history["validated"]))
        for key, measure in measures.items():
            calibration = measure.cost.calibration
            if calibration:
                require(key in validated and calibration.profile == profile, "foreign calibration")
        samples[name] = Sample(measures, seconds, validated)
    return samples


def _runs(root: Path) -> tuple[tuple[Path, Comparison], ...]:
    repeats = {p for p in root.iterdir() if p.name.startswith("repeat-")}
    paths = [root, *(root / f"repeat-{i}" for i in range(2, len(repeats) + 2))]
    require(set(paths[1:]) == repeats and not any(p.is_symlink() for p in paths), "unexpected repeat")
    return tuple((p, _comparison(p)) for p in paths)


def _inventory(root: Path, policy: Row, final: Row, gaps: list[str]) -> Coverage:
    suites: dict[str, Suite] = {}
    logs = final.get("logs", {})
    require(not logs.keys() - policy["suites"].keys(), "unexpected suite")
    expected = {f"ctest-{step}.log" for step in policy["suites"]}
    if any(path.name not in expected for path in root.glob("ctest-*.log")):
        gaps.append("unplanned test evidence")
    for step, inventory in policy["suites"].items():
        require(bool(re.fullmatch("[a-z0-9_-]+", step)), "invalid suite name")
        required = _names(inventory)
        path = root / f"ctest-{step}.log"
        sealed = False
        if path.exists(follow_symlinks=False):
            checksum = digest(raw(path))
            sealed = logs.get(step) == checksum
            if not sealed:
                gaps.append(f"{step}: unsealed CTest log")
        suite = suites[step] = read_ctest(path, required, strict_counts=True)
        if not sealed and suite.status == "passed":
            suite.status = "missing_evidence"
        if (
            not required
            or suite.status == "missing_evidence"
            or suite.tests.keys() != set(required)
            or any(test.status not in ("passed", "failed") for test in suite.tests.values())
        ):
            gaps.append(f"{step}: incomplete CTest inventory")
    if not suites:
        gaps.append("no test inventory")
    return Coverage(suites, {}, None)


def _final(root: Path, ids: list[str], groups: dict[str, Group], gaps: list[str]) -> Row:
    path = root / "final.json"
    if not path.exists(follow_symlinks=False):
        gaps.append("not finalized")
        return {}
    row = parse(raw(path))
    require(row.pop("sha256") == digest(encode(row)), "damaged final record")
    require(
        set(row) == {"plans", "receipts", "logs", "devices", "gates", "limits", "omitted", "untraced"},
        "invalid final record",
    )
    receipts = {name: [r.receipt for r in group.history] for name, group in groups.items()}
    require(row["plans"] == ids and row["receipts"] == receipts and row["untraced"] is True, "foreign final record")
    return row


def _hardware(data: Row, profile: Profile, ordinals: list[int], gaps: list[str]) -> Devices:
    n = len(profile.devices)
    if not data:
        gaps.append("missing hardware")
        return Devices(requested_count=n)
    devices = device_evidence(data)
    public = public_hardware(devices)
    # The effective mask filters devices. Its text order is not the original visible order.
    rows: list[Row] = data.get("devices", [])
    if (
        type(ordinals) is not list
        or not all(type(i) is int and 0 <= i <= 65535 for i in ordinals)
        or ordinals != sorted(set(ordinals))
        or len(ordinals) != n
        or [card.ordinal for card in devices.observed or ()] != ordinals
        or ("requested" in data and devices.requested != tuple(ordinals))
        or type(data.get("requested_count")) is not int
        or data["requested_count"] != n
        or data.get("physical") != list(profile.devices)
        or [row.get("physical") for row in rows] != list(profile.devices)
        or devices.opened_count != n
        or devices.observed_count != n
        or devices.requested_count != n
        or devices.driver_version != profile.driver
        or devices.runtime_version != profile.runtime
        or not (public.runtime or devices.runtime_fingerprinted)
        or devices.affinity_mask != profile.affinity
        or any(not all(card[:3]) for card in public.cards)
        or (n > 1 and any(card[3] != profile.transport for card in public.cards))
    ):
        gaps.append("incomplete or conflicting hardware")
        return Devices(requested_count=n)
    return devices


def _model(plan: Comparison, descriptor: str, gaps: list[str]) -> str:
    # The runner supplies a canonical family/quantization even for a renamed first shard.
    label = public_model(descriptor)
    paths: set[str] = set()
    for served in plan.served:
        if served is None:
            continue
        for command in (served.command_a, served.command_b):
            if command.count("--model") != 1 or any(arg.startswith("--model=") for arg in command):
                gaps.append("missing or ambiguous served model")
                return ""
            path = command[command.index("--model") + 1]
            paths.add(path)
            if not path.endswith(".gguf") or public_model(Path(path).name) not in ("unknown", label):
                gaps.append("model conflicts with the served command")
                return ""
    if label == "unknown" or len(paths) != 1:
        gaps.append("missing or conflicting model family or quantization")
        return ""
    return descriptor


def _review(root: Path) -> tuple[ReviewedCheck, Row]:
    runs = _runs(root)
    plan = runs[0][1]
    data = raw(root / "policy.json")
    require(plan.limits == digest(data), "changed policy")
    policy = parse(data)
    require(
        set(policy)
        == {
            "version",
            "profile",
            "ordinals",
            "samples",
            "m",
            "claim",
            "gates",
            "limits",
            "suites",
            "model",
            "simulated",
        }
        and type(policy["version"]) is int
        and policy["version"] == 1
        and bool(policy["model"].strip())
        and type(policy["simulated"]) is bool
        and type(policy["m"]) is int,
        "invalid policy",
    )
    profile = profile_key(plan.profile)
    samples = _samples(root, policy, plan)
    claim = Claim(**policy["claim"]) if policy["claim"] is not None else None
    require(claim is None or claim.gain is None or _number(claim.gain), "invalid gain")
    require(plan.objective == (f"gain:{claim.primary}" if claim else "no gain claimed"), "changed objective")
    groups = observations(runs, samples)
    gaps: list[str] = []
    ids = [p.plan_id for _, p in runs]
    final = _final(root, ids, groups, gaps)
    coverage = _inventory(root, policy, final, gaps)
    devices = _hardware(final.get("devices", {}), plan.profile, policy["ordinals"], gaps)
    model = _model(plan, policy["model"], gaps)
    workloads = {key: m.workload for sample in samples.values() for key, m in sample.measures.items()}
    measured = {(m.workload, m.stream) for s in samples.values() for m in s.measures.values()}
    for cases, served in zip(verify_budget.groups(plan.cases), plan.served, strict=True):
        if served is not None:
            for case, streams in zip(cases, served.requests, strict=True):
                if case.mandatory and any((case.workload, stream) not in measured for stream in streams):
                    gaps.append(f"{case.workload}: missing request costs")
    omitted = set(_names(final.get("omitted", [])))
    omitted.update(c.workload for c in plan.cases if c.mandatory and c.workload not in workloads.values())
    for name in sorted(omitted):
        coverage.omitted[name] = Outcome("omitted")
        gaps.append(f"{name}: omitted")

    required = _names(policy["gates"])
    supplied = final.get("gates", {})
    require(not supplied.keys() - set(required), "foreign gate")
    gates: dict[str, Correctness] = {}
    if not required:
        gaps.append("missing gate inventory")
        gates["missing gate inventory"] = "unknown"
    for key in required:
        status = supplied.get(key, "unknown")
        require(status in ("pass", "fail", "unknown"), "invalid gate")
        if status == "unknown":
            gaps.append(f"{key}: gate unknown")
        gates[key] = status
    for step, suite in coverage.suites.items():
        require(f"ctest:{step}" not in gates, "duplicate gate")
        gates[f"ctest:{step}"] = (
            "pass" if suite.status == "passed" else "fail" if suite.status == "failed" else "unknown"
        )
    maxima = policy["limits"]
    if not maxima:
        gaps.append("no hard limit inventory")
    values = final.get("limits", {})
    require(not values.keys() - maxima.keys(), "foreign limit")
    limits: dict[str, HardLimit] = {}
    for key, maximum in maxima.items():
        observed = values.get(key)
        require(_number(maximum) and (observed is None or _number(observed)), "invalid limit")
        # These are absolute costs, not signed block effects. Zero is a valid ceiling.
        if maximum < 0 or (observed is not None and observed < 0):
            gaps.append(f"{key}: negative hard limit or reading")
            continue
        limits[key] = HardLimit(observed, maximum)

    elapsed = pages = 0
    for path, _ in runs:
        attempts = sorted(path.glob("block-*"), key=lambda p: int(p.name.split("-")[-1]))
        if attempts:
            end = parse(raw(attempts[-1] / "outcome.json"))["end"]
            elapsed += end["elapsed"]
            pages += end["pages"]
    if (plan.cap is not None and elapsed > plan.cap) or pages > plan.swap_limit:
        gaps.append("cumulative reservation limit exceeded")
    result = review(
        groups,
        Family(policy["m"]),
        claim,
        profile=profile,
        remaining_seconds=max(0, plan.cap - elapsed) if plan.cap is not None else 0,
        coverage_errors=tuple(gaps),
        gates=gates,
        required_limits=tuple(maxima),
        limits=limits,
    )
    check = ReviewedCheck(
        result, groups, plan.base, plan.head, coverage, devices, model, policy["simulated"], limits, workloads
    )
    private: Row = dict(
        plans=ids,
        base=plan.base,
        head=plan.head,
        policy_sha256=plan.limits,
        estimates={name: sample.seconds for name, sample in samples.items()},
        policy=policy,
        final=final,
        elapsed_seconds=elapsed,
        swapped_pages=pages,
        review=asdict(result),
        gates=gates,
        coverage=asdict(coverage),
    )
    for suite in private["coverage"]["suites"].values():
        suite["log"] = str(suite["log"])
    return check, private


def _run(args: argparse.Namespace) -> None:
    if args.head is not None and not re.fullmatch("[0-9a-fA-F]{7,40}", args.head):
        raise SystemExit("expected a PR head commit ID")
    if args.out and args.out.resolve().is_relative_to(args.directory.resolve()):
        raise SystemExit("write the report outside the evidence directory")
    try:
        check, private = _review(args.directory)
        markdown = render_reviews([check], pr_head=args.head)
        stale = bool(args.head and check.head and not check.head.startswith(args.head.lower()))
        data = encode(dict(private, stale=stale, success=check.review.success and not stale))
        summary = (
            f"Policy: `{private['policy_sha256']}`. Reservation: {private['elapsed_seconds']} s. "
            f"Swapped out: {private['swapped_pages']} pages.\n\n"
            + "\n".join(f"- Plan: `{identity}`" for identity in private["plans"])
        )
    except (
        OSError,
        ValueError,
        ArithmeticError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RecursionError,
        CandidateFailure,
    ) as exc:
        failure = isinstance(exc, CandidateFailure)
        reason = "Candidate failed." if failure else "Missing, unsealed or conflicting evidence."
        markdown = (
            "<!-- verification:start -->\n## Verification\n\n"
            f"**Did not pass, partial run.** {reason} Check the private run records.\n\n"
            f"Coverage: blocked. Correctness: {'fail' if failure else 'unknown'}. "
            "Regression: inconclusive. Benefit: inconclusive.\n<!-- verification:end -->\n"
        )
        decision = dict(
            coverage="blocked",
            correctness="fail" if failure else "unknown",
            regression="inconclusive",
            benefit="inconclusive",
        )
        data = encode(dict(success=False, error=reason, detail=str(exc), review=dict(decision=decision)))
        summary = "Check the error in `report.json`."
    if args.out:
        try:
            args.out.mkdir(mode=0o700)
            publish(args.out / "report.json", data)
            publish(args.out / "summary.md", f"{markdown}\n## Private evidence\n\n{summary}\n".encode())
            publish(args.out / "pr.md", markdown.encode())
        except OSError as exc:
            raise SystemExit("cannot publish report in a new private directory") from exc
    print(data.decode() if args.format == "json" else markdown, end="")


def register(parser: argparse.ArgumentParser) -> None:
    """Add offline report options to the module CLI. Rendering success is independent of the verdict."""
    parser.add_argument("directory", type=Path, help="private comparison directory, held exclusively")
    parser.add_argument("--format", choices=("pr", "json"), default="pr", help="public Markdown or private JSON")
    parser.add_argument("--head", help="expected PR commit for stale detection")
    parser.add_argument(
        "--out", type=Path, help="also save report.json, summary.md and pr.md in a new private directory"
    )
    parser.set_defaults(report=_run)

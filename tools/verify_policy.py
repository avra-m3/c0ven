"""Compile quick served comparisons before sampling. Reconstruct their minimum scope at review."""

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools import check, check_ctest, verify
from tools.check_public import public_model
from tools.verify_budget import Profile, groups
from tools.verify_evidence import Measure, Metric, Sample, metric_kind, profile_key
from tools.verify_files import digest, encode, require
from tools.verify_judge import Calibration, Claim, Cost
from tools.verify_resume import Comparison, Drafters, QuickScope, Served, Stream, quick_drafting

_CLIENT: tuple[Metric, ...] = ("ttft_s", "total_s", "decode_tps", "p99_gap_s")
_DRAFT: tuple[Metric, ...] = ("layer", "lookup", "accepted_per_window", "ms_per_window")
_CONCURRENT: tuple[Metric, ...] = ("group_tps", "makespan_s")


@dataclass(frozen=True)
class Threshold:
    """Approved loss margin and optional marked-loss screen in effect units, plus independent
    calibration for this target. None leaves the corresponding input unknown.
    """

    margin: float | None
    marked: float | None = None
    calibration: Calibration | None = None


@dataclass(frozen=True)
class FrozenPolicy:
    """Private policy.json bytes and Comparison.objective. Pass sha256 as Comparison.limits."""

    data: bytes
    objective: str

    @property
    def sha256(self) -> str:
        """Digest of the exact bytes to publish before the first attempt."""
        return digest(self.data)


def _approved(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def approval_digest(
    *, blocks: int, thresholds: Mapping[str, Threshold], source: str | None, claim: Claim | None
) -> str:
    """Bind trusted decisions before compilation: ABBA count, approvals by target, local history
    SHA-256 and primary claim including gain. An absent threshold means all its fields are unknown.
    Nonfinite values raise ValueError. This digest detects drift, not replacement of the whole run.
    """
    rules = {key: asdict(rule) for key, rule in thresholds.items() if rule != Threshold(None)}
    return digest(encode(dict(blocks=blocks, thresholds=rules, source=source, claim=claim)))


def _matches(scope: QuickScope, measures: Mapping[str, Measure], source: str | None, claim: Claim | None) -> bool:
    # Reconstruct decisions from the costs actually judged, independently of quick_measures.
    counts = {m.cost.blocks for m in measures.values()}
    if len(counts) != 1 or any(m.fixed_work or m.cost.control for m in measures.values()):
        return False
    rules = {key: Threshold(m.cost.margin, m.marked, m.cost.calibration) for key, m in measures.items()}
    return scope.approvals == approval_digest(blocks=counts.pop(), thresholds=rules, source=source, claim=claim)


def _inventory(scope: QuickScope, profile: Profile) -> tuple[dict[str, list[str]], tuple[str, ...], dict[str, float]]:
    family = public_model(scope.model).split()[0]
    require(family in ("Flash-Next", "Qwen4-35B-A3B"), "unknown quick model or quantization")
    require(type(scope.simulated) is bool and type(scope.rounding) is bool, "invalid quick mode")
    require(
        len(scope.ordinals) == len(profile.devices)
        and len(scope.ordinals) in (1, 2)
        and all(type(i) is int and 0 <= i <= 65535 for i in scope.ordinals)
        and scope.ordinals == tuple(sorted(set(scope.ordinals))),
        "invalid quick selection",
    )
    require(_approved(scope.capacity_gib), "missing memory ceiling")
    suites = check_ctest.REQUIRED["flash-next" if family == "Flash-Next" else "qwen4"]
    gates = ("numerical", "encoder", "task", "safety")
    if scope.rounding:
        gates += ("kl_ab",)
    return suites, gates, {"capacity": scope.capacity_gib, "server_errors": 0, "max_gap_s": check.GAP_S}


def quick_targets(served: Served, drafters: Drafters) -> dict[str, tuple[str, Stream | None, Metric]]:
    """Map the quick contract and A/B preflight drafters to keyed workload, request
    (None for shared costs) and metric. Invalid inventory or drafters raise ValueError.
    Runner reference read errors propagate.
    """
    draft = _DRAFT if quick_drafting(served, drafters) else ()
    reference = Path(__file__).resolve().parents[1] / "reference/messages.jsonl"
    warmup = Stream("warm-up", "alone", digest(check.request_bytes(check.warmup_body())))
    require(served.warmup == warmup, "different quick warm-up")
    require(served.requests == verify.quick_streams(reference.read_bytes()), "different quick request inventory")
    targets: dict[str, tuple[str, Stream | None, Metric]] = {}
    for name, streams in zip(check.QUICK, served.requests, strict=True):
        for stream in streams:
            for metric in _CLIENT:
                targets[f"{name}:{stream.name}:{metric}"] = name, stream, metric
        for metric in draft + (_CONCURRENT if len(streams) > 1 else ()):
            targets[f"{name}:{metric}"] = name, None, metric
    return targets


def quick_measures(
    profile: Profile,
    served: Served,
    *,
    drafters: Drafters,
    blocks: int,
    thresholds: Mapping[str, Threshold],
) -> dict[str, Measure]:
    """Build the measure inventory for local history from the timing profile, quick contract,
    A/B preflight drafters, fixed ABBA count and approvals by quick_targets key. Missing margins stay unapproved.
    Invalid inputs raise ValueError. Runner reference read errors propagate.
    """
    targets = quick_targets(served, drafters)
    require(type(blocks) is int and blocks > 0, "invalid block count")
    require(not thresholds.keys() - targets.keys(), "unknown quick threshold")
    identity = profile_key(profile)
    measures: dict[str, Measure] = {}
    for key, (name, stream, metric) in targets.items():
        rule = thresholds.get(key, Threshold(None))
        require(all(v is None or _approved(v) for v in (rule.margin, rule.marked)), "invalid threshold")
        kind = metric_kind(metric)
        require(kind != "acceptance" or rule.margin in (0, None), "acceptance loss is not allowed")
        cal = rule.calibration
        if cal:
            require(
                cal.profile == identity
                and type(cal.df) is int
                and cal.df > 0
                and _approved(cal.variance)
                and cal.variance > 0,
                "invalid calibration",
            )
        cost = Cost(kind, blocks, rule.margin, calibration=cal)
        measures[key] = Measure(name, metric, cost, stream, rule.marked)
    return measures


def compile_quick(
    scope: QuickScope,
    profile: Profile,
    served: Served,
    *,
    blocks: int,
    thresholds: Mapping[str, Threshold],
    source: str | None,
    claim: Claim | None,
) -> FrozenPolicy:
    """Freeze one deployed quick group from the same scope, profile and contract as admission.

    Supply a fixed ABBA count, approvals by quick_targets key, the matching private history
    SHA-256 and an optional primary gain claim. Missing approvals or history cannot clear
    a comparison. Invalid inputs raise ValueError. Runner reference read errors propagate.
    """
    suites, gates, limits = _inventory(scope, profile)
    require(
        scope.approvals == approval_digest(blocks=blocks, thresholds=thresholds, source=source, claim=claim),
        "changed admission approvals",
    )
    measures = quick_measures(profile, served, drafters=scope.drafters, blocks=blocks, thresholds=thresholds)
    require(_matches(scope, measures, source, claim), "compiled costs contradict admission approvals")
    require(source is None or bool(re.fullmatch("[0-9a-f]{64}", source)), "invalid history digest")
    if source is None:
        require(all(m.cost.calibration is None for m in measures.values()), "calibration without history")
    if claim:
        require(claim.primary in measures and (claim.gain is None or _approved(claim.gain)), "invalid claim")
    sample = dict(source=source, measures={key: asdict(m) for key, m in measures.items()})
    data = encode(
        dict(
            version=1,
            profile=profile_key(profile),
            model=scope.model,
            simulated=scope.simulated,
            ordinals=scope.ordinals,
            suites=suites,
            gates=gates,
            limits=limits,
            m=2 * len(measures),
            samples={check.QUICK[0]: sample},
            claim=claim._asdict() if claim else None,
        )
    )
    return FrozenPolicy(data, f"gain:{claim.primary}" if claim else "no gain claimed")


def inventory_gaps(plan: Comparison, policy: dict[str, Any], samples: Mapping[str, Sample]) -> list[str]:
    """Check decoded policy and samples against the independent admitted plan and runner requirements.
    Return coverage blockers without suppressing measured regressions. Invalid scope raises ValueError.
    """
    scope = plan.quick
    if scope is None:
        return ["missing admitted quick scope"]
    suites, gates, limits = _inventory(scope, plan.profile)
    gaps: list[str] = []
    if (policy["model"], policy["simulated"], policy["ordinals"]) != (
        scope.model,
        scope.simulated,
        list(scope.ordinals),
    ):
        gaps.append("different admitted model, simulation or device selection")
    for step, names in suites.items():
        if set(names) - set(policy["suites"].get(step, ())):
            gaps.append(f"{step}: missing mandatory tests")
    if set(gates) - set(policy["gates"]):
        gaps.append("missing mandatory correctness gates")
    for key, maximum in limits.items():
        if policy["limits"].get(key) != maximum:
            gaps.append(f"{key}: missing or changed ceiling")
    blocks = [(cases, s) for cases, s in zip(groups(plan.cases), plan.served, strict=True) if s is not None]
    if len(blocks) != 1:
        return [*gaps, "expected one quick served group"]
    cases, served = blocks[0]
    if tuple(c.workload for c in cases if c.mandatory and c.setup.config == "deployed") != check.QUICK:
        return [*gaps, "different quick workloads"]
    measures = samples[check.QUICK[0]].measures
    claim = Claim(**policy["claim"]) if policy["claim"] is not None else None
    if not _matches(scope, measures, policy["samples"][check.QUICK[0]]["source"], claim):
        gaps.append("policy contradicts admission approvals")
    actual = {key: (m.workload, m.stream, m.metric) for key, m in measures.items()}
    targets = quick_targets(served, scope.drafters)
    if actual.keys() - targets.keys():
        gaps.append("unexpected quick metric")
    for key, target in targets.items():
        if actual.get(key) != target:
            gaps.append(f"{key}: missing protected metric")
    if any(m.cost.kind == "acceptance" and m.cost.margin not in (None, 0) for m in measures.values()):
        gaps.append("acceptance loss is not allowed")
    return gaps

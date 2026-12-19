"""Project private check evidence onto public fields. Never copy arbitrary keys or prose."""

import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from tools.check_coverage import Coverage, Status
from tools.check_devices import Device, Devices, Snapshot
from tools.check_evidence import Diagnostic, Evidence, EvidenceProblem, OutcomeFailure, Record
from tools.check_metrics import Arm, Group, Metrics, Population, Range
from tools.model_fetch import MODELS

_REASONS = (
    *get_args(EvidenceProblem.__value__),
    *get_args(OutcomeFailure.__value__),
    "missing arm A",
    "missing arm B",
    "missing median",
    "zero baseline",
    "unpaired evidence",
    "failed leg in A",
    "failed leg in B",
    "started but unfinished",
    "incomplete result",
)


def _reason(value: object) -> str:
    if isinstance(value, Diagnostic):
        value = value.reason
    if isinstance(value, str) and value in _REASONS:
        return value.lower().replace(" ", "_")
    return "other"


def _device(card: Device) -> Record:
    size = card.capacity_gib
    bucket = next((limit for limit in (8, 12, 16, 24, 32, 48) if size is not None and 0 < size <= limit), None)
    return {
        "family": card.family if card.family in ("Xe2", "Xe-HPG", "Battlemage", "Alchemist") else None,
        "memory_class_gib": bucket,
        "kernel_path": card.kernel_path if card.kernel_path in ("aot", "spirv", "jit") else None,
        "exchange": card.exchange if card.exchange in ("peer", "host-staged") else None,
    }


def public_view(
    devices: Devices,
    coverage: Coverage | None = None,
    metrics: Metrics | None = None,
    diagnostics: Iterable[object] = (),
) -> Record:
    """Return new JSON data for one snapshot and optional coverage and scenario.
    Include generic device fields, status counts, all-leg deltas in percent and diagnostic codes.
    Positive reported capacity rounds up to 8, 12, 16, 24, 32 or 48 GiB; other sizes yield null.
    Unknown text in reasons becomes `other`; unknown device values become null.
    """
    runtime = devices.runtime_version
    result: Record = {
        "observed_count": devices.observed_count,
        "requested_count": devices.requested_count,
        "opened_count": devices.opened_count,
        "devices": None if devices.observed is None else [_device(card) for card in devices.observed],
        "runtime_version": runtime
        if runtime and re.fullmatch(r"[0-9]{1,2}\.[0-9]{1,2}(?:\.[0-9]{1,6}|\.[1-9][0-9]{3,5}\.[0-9]{1,3})?", runtime)
        else None,
        "diagnostics": [_reason(d) for d in diagnostics],
    }
    if coverage is not None:
        statuses = get_args(Status.__value__)
        tests = [test for suite in coverage.suites.values() for test in suite.tests.values()]
        tests.extend(coverage.omitted.values())
        result["coverage"] = {
            "suites": dict(Counter(s.status if s.status in statuses else "other" for s in coverage.suites.values())),
            "outcomes": dict(Counter(t.status if t.status in statuses else "other" for t in tests)),
            "reasons": [_reason(t.reason) for t in tests if t.reason is not None],
        }
    if metrics is not None:
        deltas: Record = {}
        for name in ("seconds", "first_token", "decode"):
            if delta := metrics.all_legs.deltas.get(name):
                value = delta.percent
                deltas[name] = {
                    "percent": value if value is not None and math.isfinite(value) else None,
                    "reason": _reason(delta.reason) if delta.reason is not None else None,
                }
        result["deltas"] = deltas
    return result


_TESTS = frozenset(
    [
        "ze_smoke_test",
        "matvec_test",
        "moe_test",
        "step_rows_test",
        "topk_test",
        "gemm_test",
        "qgemm_test",
        "swiglu_limit_test",
        "qwen4_gdn_test",
        "qwen4_prompt_p2p_test",
        "gdn_chunk_test",
        "qwen4_features_test",
        "qwen4_hc_test",
        "qwen4_gdn_chunk_test",
        "dflash_attn_test",
        "attn_test",
        "qwen4_qsa_selection_test",
        "kv16_test",
        "hugetlb_kv_ckpt_test",
        "qwen4exp_hugetlb_kv_ckpt_test",
        "yarn_kernel_test",
        "vision_test",
        "encoder_test",
        "qwen4_encoder_test",
        "batch_test",
        "pack_test",
        "mtp_provider_gpu_test",
        "qwen4_mtp_provider_gpu_test",
        "dflash_provider_gpu_test",
        "qwen4_dflash_provider_gpu_test",
        "qwen4_terminal_fork_test",
        "dflash_test",
        "qwen4_dflash_test",
        "kl_test",
        "qwen4_kl_test",
        "api_test",
        "qwen4_api_test",
    ]
)
_SCENARIOS = ("long", "long-two", "short", "four", "mixed", "same-tokens", "one-card")
_FAMILIES = {"Qwen3.8-Flash-Next": "Flash-Next", "Qwen4-35B-A3B": "Qwen4-35B-A3B"}
_QUANTS = frozenset(MODELS) | {"Q4_K_M", "Q5_K_M", "Q6_K", "Q4_0", "Q4_K_S", "Q5_K_S"}
type SavedFailure = Literal["slowdown", "no gain", "test", "other"]


def _model(filename: str) -> str | None:
    stem = re.sub(r"(?:-[0-9]{5}-of-[0-9]{5})?\.gguf$", "", filename)
    for prefix, family in _FAMILIES.items():
        if filename.endswith(".gguf") and stem.startswith(prefix + "-"):
            quant = stem[len(prefix) + 1 :].removeprefix("GSQ-RCO-")
            if quant in _QUANTS:
                return f"{family} {quant}"
    return None


def _failure(text: str) -> list[SavedFailure]:
    """Classify Check's Stop messages without publishing their arguments."""
    if text.startswith("fail: no gain: "):
        return ["no gain", "slowdown"] if re.search(r" slower(?:, |$)", text) else ["no gain"]
    if text.startswith(
        (
            "fail: needs work: B1 slower than A1 by more than twice the spread",
            "fail: slower than main after 2 rounds in ",
        )
    ) or re.match(
        r"fail: (?:long: first token [0-9.]+ s against main's |run [0-9]+ \(B\): \S+: [0-9.]+ s against A's )", text
    ):
        return ["slowdown"]
    if re.match(r"fail: run [0-9]+ \(B\): swapped out ", text):
        return ["other"]
    if re.match(
        r"fail: (?:(?:qwen4_)?kl_test (?:--ab |decode only |prompt=)|run [0-9]+ \((?:B|A, main)\): |"
        r"(?:long(?: on main|-two)?|same-tokens|one-card): |(?:rc [0-9]+|[0-9]+% tests passed.*) \(.*ctest-)",
        text,
    ):
        return ["test"]
    return ["other"]


_EMPTY = Range(0, None, None, None)


@dataclass(frozen=True)
class PublicSuite:
    """Public suite name, overall result and unique (public name, outcome, reason code) entries."""

    name: str
    status: Status
    tests: tuple[tuple[str, Status, str], ...]
    missing_log: bool


@dataclass(frozen=True)
class Hardware:
    """Requested, visible and opened counts; ordered family, memory class in GiB, kernel and exchange."""

    requested: int | None
    visible: int | None
    opened: int | None
    cards: tuple[tuple[str | None, int | None, str | None, str | None], ...]
    runtime: str | None


@dataclass(frozen=True)
class Measure:
    """All-run ranges in native units; change in percent, or percentage points for fractions."""

    name: str
    base: Range
    candidate: Range
    change: float | None
    lower: bool

    @property
    def worse(self) -> bool:
        """Whether the observed change goes against the preferred direction."""
        return self.change is not None and (self.change > 0 if self.lower else self.change < 0)


@dataclass
class Workload:
    """One scenario and population, with run and failure counts by side and shared output counts."""

    name: str
    population: Population
    runs: tuple[int, int]
    failures: tuple[int, int]
    measures: list[Measure]
    shared: int
    matching: int
    unmatched: bool
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    capped: int
    incomplete: bool
    settings: tuple[tuple[int | None, int | None], ...]


@dataclass
class PublicCheck:
    """One independent archive. Only public identifiers, enumerated results and measured numbers."""

    base: str | None
    head: str | None
    stale: bool
    verdict: str
    saved_failures: list[SavedFailure]
    suites: list[PublicSuite]
    omitted: list[tuple[str, str]]
    hardware: list[Hardware]
    models: list[str]
    workloads: list[Workload]
    problems: list[str]
    notes: list[str]
    blocks: int
    excluded: int


def public_hardware(devices: Devices) -> Hardware:
    """Return counts, public card properties and a recognized runtime version for one observation."""
    view = public_view(devices)
    cards = tuple((c["family"], c["memory_class_gib"], c["kernel_path"], c["exchange"]) for c in view["devices"] or ())
    return Hardware(
        view["requested_count"], view["observed_count"], view["opened_count"], cards, view["runtime_version"]
    )


def public_scenario(name: str | None) -> str:
    """Return the known scenario name or a generic workload label."""
    return name if name is not None and name in _SCENARIOS else "other workload"


def public_model(filename: str) -> str:
    """Return family and quantization for a recognized model filename, otherwise unknown."""
    return _model(filename) or "unknown"


def _work(pair: list[Snapshot]) -> tuple[int, float, float] | None:
    phases = {s.phase: s.core for s in pair}
    before, after = phases.get("before"), phases.get("after")
    if not before or not after:
        return None
    delta: dict[str, int] = {}
    for name in ("rounds", "round_ns", "layer_accepted", "lookup_accepted"):
        a, b = before.get(name), after.get(name)
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < 2**64:
            return None
        delta[name] = b - a
    count = delta["rounds"]
    accepted = delta["layer_accepted"] + delta["lookup_accepted"]
    return (count, accepted / count, delta["round_ns"] / count / 1e6) if count else None


def _range(values: list[float]) -> Range:
    return Range(len(values), statistics.median(values), min(values), max(values)) if values else _EMPTY


def _lengths(rows: list[Record], key: str) -> tuple[int, ...]:
    return tuple(sorted({n for row in rows if type(n := row.get(key)) is int and 0 <= n < 10**9}))


def _workload(group: Group, metrics: Metrics, snapshots: dict[Path, list[Snapshot]], *, comparable: bool) -> Workload:
    data = metrics.all_legs
    empty = Arm([], 0, _EMPTY, _EMPTY, _EMPTY, {})
    a, b = (data.arms.get(key, empty) for key in ("A", "B"))
    runs = len(a.legs), len(b.legs)
    name = public_scenario(group.scenario)
    rows = [row for arm in (a, b) for leg in arm.legs for row in leg.requests]
    measured = [leg for arm in (a, b) for leg in arm.legs]
    incomplete = any(leg.ttft_count != len(leg.requests) or leg.decode_count != len(leg.requests) for leg in measured)
    incomplete |= any(type(row.get(key)) is not int for row in rows for key in ("prompt_tokens", "tokens"))
    incomplete |= any(key not in ("A", "B") for key in data.arms)
    incomplete |= any(source not in ("layer", "lookup") for arm in (a, b) for source in arm.rates)
    measures: list[Measure] = []
    for key in ("decode", "first_token", "seconds"):
        delta = data.deltas[key]
        measures.append(
            Measure(
                key, getattr(a, key), getattr(b, key), delta.percent if comparable else None, delta.better == "lower"
            )
        )
    for source in ("layer", "lookup"):
        if source not in a.rates and source not in b.rates:
            continue
        left, right = a.rates.get(source, _EMPTY), b.rates.get(source, _EMPTY)
        change = None
        if comparable and left.median is not None and right.median is not None:
            change = 100 * (right.median - left.median)
        measures.append(Measure(source, left, right, change, False))
    # Only a single-process leg binds these cumulative snapshots to one scenario.
    settings: dict[tuple[int | None, int | None], None] = {}
    if group.population == "paired":
        work: list[list[tuple[int, float, float]]] = []
        for arm in (a, b):
            samples: list[tuple[int, float, float]] = []
            for leg in arm.legs:
                pair = [s for s in snapshots[leg.rows[0].key.directory] if s.file.name == f"metrics-{name}.json"]
                for s in pair:
                    if s.slots or s.context:
                        settings[s.slots, s.context] = None
                if result := _work(pair):
                    samples.append(result)
                elif pair:
                    incomplete = True
            work.append(samples)
        if any(work):
            for i, key in enumerate(("windows", "accepted", "ms")):
                left, right = (_range([sample[i] for sample in side]) for side in work)
                change = None
                if comparable and left.median and right.median is not None:
                    change = 100 * (right.median / left.median - 1)
                measures.append(Measure(key, left, right, change, key != "accepted"))
    return Workload(
        name,
        group.population,
        runs,
        (a.failed, b.failed),
        measures,
        len(metrics.shared),
        len(metrics.matching),
        sum(len(arm.legs) for comparison in metrics.matching.values() for arm in comparison.arms.values()) < sum(runs),
        _lengths(rows, "prompt_tokens"),
        _lengths(rows, "tokens"),
        sum(r.get("finish") == "length" for r in rows),
        incomplete,
        tuple(settings),
    )


def _commits(heading: str | None) -> tuple[str | None, str | None]:
    def sha(value: str) -> str | None:
        token = value.partition(" ")[0]
        return token.lower() if re.fullmatch("[0-9a-fA-F]{7,40}", token) else None

    match = re.fullmatch(r"# Check of `([^`]+)` against `([^`]+)`", heading or "")
    return (sha(match[2]), sha(match[1])) if match else (None, None)


def public_check(
    evidence: Evidence,
    coverage: Coverage,
    snapshots: dict[Path, list[Snapshot]],
    comparisons: dict[Group, Metrics],
    *,
    headings: list[str],
    verdicts: Iterable[str],
    head: str | None,
) -> PublicCheck:
    """Project an archive and its already-read comparisons, snapshots and summaries. A supplied hex head
    checks freshness only; it never supplies a missing commit. Suppress changes across conflicting profiles.
    """
    problems = dict.fromkeys(_reason(d) for s in evidence.sources for d in s.diagnostics)
    notes: dict[str, None] = {}
    for source in evidence.sources:
        for row in source.rows:
            if row.kind == "note":
                if row.data["note"] == "same-tokens":
                    notes["gpqa-1" if row.key.request_id == "gpqa-1" else "same-tokens"] = None
                elif not re.fullmatch(r"(?:edges: )?(\S+) not run: (.+)", str(row.data["note"])):
                    notes["other"] = None
    commits = {_commits(h) for h in headings}
    base, tested = next(iter(commits)) if len(commits) == 1 else (None, None)
    if len(commits) > 1:
        problems["different_commits"] = None
    stale = bool(head and tested and not (head.lower().startswith(tested) or tested.startswith(head.lower())))
    outcomes: set[str] = set()
    failures: dict[SavedFailure, None] = {}
    for line in verdicts:
        text, closed, _ = line.partition("Verdict: **")[2].partition("**")
        if text.startswith("fail"):
            outcomes.add("failed")
            failures.update(dict.fromkeys(_failure(text)))
        elif text.startswith("blocked"):
            outcomes.add("blocked")
        elif closed and text in ("pass", "pass, with edges not run"):
            outcomes.add("pass" if text == "pass" else "pass with gaps")
        else:
            outcomes.add("incomplete")
    if not coverage.legacy_verdict:
        outcomes.add("incomplete")
    verdict = next(v for v in ("failed", "blocked", "incomplete", "pass with gaps", "pass") if v in outcomes)
    if any(s.leg is None for s in evidence.sources[1:]):
        problems["unclassified_run"] = None
    suites, omitted = public_coverage(coverage)
    all_snapshots = [s for group in snapshots.values() for s in group]
    if any(s.problem for s in all_snapshots):
        problems["unreadable_device_data"] = None
    hardware = list(dict.fromkeys(public_hardware(s.devices) for s in all_snapshots))
    hardware = [h for h in hardware if h != Hardware(None, None, None, (), None)]
    hardware = [
        h
        for h in hardware
        if h.requested is not None
        or h.runtime
        or h.opened is not None
        or any(any(card) for card in h.cards)
        or not any(other.visible == h.visible and other.opened is not None for other in hardware)
    ]
    models = list(dict.fromkeys(public_model(s.model) for s in all_snapshots if s.model is not None))
    if len(models) > 1:
        problems["different_models"] = None
    profiles = {tuple((c[0], c[1]) for c in h.cards) for h in hardware if any(c[0] for c in h.cards)}
    paths = {tuple(c[2:] for c in h.cards) for h in hardware if any(c[2] or c[3] for c in h.cards)}
    if len(paths) > 1:
        problems["different_execution_paths"] = None
    if len(profiles) > 1 or any(
        len({v for h in hardware if (v := getattr(h, k)) is not None}) > 1 for k in ("runtime", "opened", "visible")
    ):
        problems["different_hardware"] = None
    compatible = not {"different_hardware", "different_commits", "different_models"}.intersection(problems)
    workloads = [
        _workload(g, m, snapshots, comparable=compatible and g.population in ("paired", "check rounds"))
        for g, m in comparisons.items()
    ]
    workloads.sort(
        key=lambda w: ("paired", "check rounds", "candidate", "historical", "diagnostic").index(w.population)
    )
    return PublicCheck(
        base,
        tested,
        stale,
        verdict,
        list(failures),
        suites,
        omitted,
        hardware,
        models,
        workloads,
        list(problems),
        list(notes),
        len(evidence.blocks),
        sum(b.excluded for b in evidence.blocks),
    )


def public_coverage(coverage: Coverage) -> tuple[list[PublicSuite], list[tuple[str, str]]]:
    """Project suite outcomes and omitted scenarios without log paths or private reasons."""
    suites: list[PublicSuite] = []
    for step, suite in coverage.suites.items():
        name = {"gpu": "GPU", "edges": "Edges", "matvec": "Matvec"}.get(step, "Other suite")
        tests: tuple[tuple[str, Status, str], ...] = tuple(
            (t if t in _TESTS else "other test", o.status, _reason(o.reason)) for t, o in suite.tests.items()
        )
        suites.append(PublicSuite(name, suite.status, tests, suite.log_missing))
    omitted = [
        (
            public_scenario(n),
            "memory limit" if o.reason == "its load takes the host under the memory floor on main too" else "other",
        )
        for n, o in coverage.omitted.items()
    ]
    return suites, omitted

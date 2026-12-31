"""Decide one ordered group of fresh comparisons. Positive effects mean worse for the candidate."""

from __future__ import annotations

import hashlib
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from tools.check import Rec, Run

SAME = "Matching serving sources, build settings, dependencies and options"
IDENTICAL = "Byte-identical serving libraries and kernels with matching runtime inputs"
UNCHANGED = (SAME, IDENTICAL)
UNKNOWN = "Serving inputs could not be compared"
DRAFT = "Missing or different drafter"
_UNAVAILABLE = (OSError, ValueError, subprocess.CalledProcessError)
_RATES = {"decode_tps", "accepted_per_window"}
_ACCEPTANCE = {"layer", "lookup"}
PRIMARY = {"prompt": ("long", "ttft"), "decode": ("short", "decode_tps"), "near-full": ("long-two", "ttft")}
LONG_SLOWER = 0.01
DEFAULT_MARGIN = 5.0  # percent
FIXED_MARGIN = 1.0
SWAP_RETRY = 4096  # pages out during the request, excluding load
WORK_COUNTERS = (
    "plans",
    "steps",
    "step_rows",
    "step_misses",
    "step_layers_missed",
    "undrafted_steps",
    "rounds",
    "round_rows",
    "round_misses",
    "round_layers_missed",
    "layer_runs",
    "layer_drafts",
    "layer_accepted",
    "lookup_runs",
    "lookup_drafts",
    "lookup_accepted",
    "swap_rounds",
    "swap_rounds_skipped",
    "swaps",
    "idle_rounds",
    "draft_passes",
    "ngram_rows",
    "prompt_chunks",
    "prompt_rows",
    "window_pieces",
    "window_rows",
    "checkpoints_taken",
    "restores",
)
WORK_FIELDS = (*WORK_COUNTERS, "plan_hash", "experts_cached", "sha", "tokens", "finish")
NEEDS_DECISION = 4
_LARGE_LOSS = 25.0  # percent; never clear a scenario whose upper estimate reaches this
# Unknown tools may feed the build or server. Exempt only the named offline modules.
_OFFLINE_TOOLS = {
    "tools/benchmark.py",
    "tools/check.py",
    "tools/check_cases.py",
    "tools/check_child.py",
    "tools/check_coverage.py",
    "tools/check_ctest.py",
    "tools/check_devices.py",
    "tools/check_evidence.py",
    "tools/check_fetch.py",
    "tools/check_long.py",
    "tools/check_metrics.py",
    "tools/check_pr.py",
    "tools/check_public.py",
    "tools/check_report.py",
    "tools/docs_links.py",
    "tools/fixtures.py",
    "tools/kl_set.py",
    "tools/reference_prompts.py",
    "tools/verify.py",
    "tools/verify_budget.py",
    "tools/verify_costs.py",
    "tools/verify_execution.py",
    "tools/verify_files.py",
    "tools/verify_final.py",
    "tools/verify_hardware.py",
    "tools/verify_history.py",
    "tools/verify_judge.py",
    "tools/verify_live.py",
    "tools/verify_metrics.py",
    "tools/verify_mock.py",
    "tools/verify_picks.py",
    "tools/verify_pieces.py",
    "tools/verify_probe.py",
    "tools/verify_replay.py",
    "tools/verify_report.py",
    "tools/verify_resume.py",
    "tools/verify_tape.py",
    "tools/verify_worker.py",
}


def exit_code(regression: str, benefit: str) -> int:
    """Return 1 for a stop, 4 for unresolved timing or benefit, otherwise 0."""
    if regression in ("regression", "hard stop"):
        return 1
    if regression in ("inconclusive", "unfinished") or benefit not in ("improved", "not claimed"):
        return NEEDS_DECISION
    return 0


def _sources(tree: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(tree), *args], text=True, stderr=subprocess.PIPE)

    if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != tree or git(
        "status", "--porcelain", "--untracked-files=normal"
    ):
        raise ValueError("dirty checkout")
    # Compare the trees themselves: a baseline checkout need not contain the candidate commit.
    files: dict[str, str] = {}
    for entry in git("ls-tree", "-rz", "HEAD").split("\0"):
        if not entry:
            continue
        obj, name = entry.split("\t", 1)
        if name in {"VERSION", "README.md", "AGENTS.md", "CLAUDE.md", "LICENSE"} or name.startswith(
            ("tests/", "core/tests/", ".github/", "reference/")
        ):
            continue
        if name.startswith("docs/") and not name.startswith("docs/model/"):
            continue
        if name in _OFFLINE_TOOLS:
            continue
        files[name] = obj
    return files


def _settings(tree: Path) -> set[str]:
    build = tree / "build"
    lines = (build / "CMakeCache.txt").read_text().splitlines()
    flags = {
        line.replace(str(tree), "<root>")
        for line in lines
        if line and line[0] not in "#/" and not line.startswith(("CMAKE_PROJECT_VERSION", "c0ven_VERSION"))
    }
    for path in build.glob("CMakeFiles/*/CMake*Compiler.cmake"):
        flags.add(str(path.relative_to(build)) + path.read_text().replace(str(tree), "<root>"))
    if not any(line.startswith("CMAKE_BUILD_TYPE:") for line in flags):
        raise ValueError("missing build configuration")
    return flags


def _binaries(tree: Path) -> dict[Path, bytes]:
    build = tree / "build"
    libraries = list((build / "core").glob("libengine*.so"))
    kernels = [p for p in (build / "kernels").rglob("*") if p.suffix in {".bin", ".spv", ".options"}]
    result: dict[Path, bytes] = {}
    for path in libraries + kernels:
        with path.open("rb") as stream:
            result[path.relative_to(build)] = hashlib.file_digest(stream, "sha256").digest()
    return result


def impact(a: Path, b: Path, *, mock: bool = False) -> tuple[str, list[str]]:
    """Return a public reason and additional paired boundaries for two clean trees using common options.
    Pair both long scenarios unless the changed inputs are known not to serve. Mock servers have no native build.
    """
    paired = ["long", "long-two"]
    try:
        left, right = _sources(a), _sources(b)
        changed = {p for p in left.keys() | right.keys() if left.get(p) != right.get(p)}
        if changed.intersection({"uv.lock", "pyproject.toml"}):
            return "Different dependencies", paired
        if not mock:
            old, new = _binaries(a), _binaries(b)
            if old != new:
                return "Different serving binaries", paired
            if Path("core/libengine.so") in old and all(
                p == "CMakeLists.txt"
                or (
                    p.startswith(("core/", "kernels/", "include/", "cmake/"))
                    and p.endswith((".cpp", ".c", ".h", ".hpp", ".cl", ".inc", ".cmake", "/CMakeLists.txt"))
                )
                for p in changed
            ):
                try:
                    same_build = not changed and _settings(a) == _settings(b)
                except _UNAVAILABLE:
                    same_build = False
                return IDENTICAL, [] if same_build else paired
            if _settings(a) != _settings(b):
                return "Different build settings", paired
        if not changed:
            return SAME, []
        if all(p.startswith("frontend/") for p in changed):
            return "Different request handling", paired
        return "Different serving or build inputs", paired
    except _UNAVAILABLE:
        return UNKNOWN, paired


@dataclass
class Comparison:
    """Descriptive medians, ranges and paired log changes or acceptance point losses."""

    scenario: str
    request: str
    metric: str
    a: float
    b: float
    ranges: list[tuple[float, float]]
    losses: list[float]


@dataclass
class Decision:
    """One group, its complete round count, findings and the only permitted follow-up."""

    cases: tuple[str, ...]
    reason: str
    rounds: int
    regression: str = "no regression shown"
    benefit: str = "not claimed"
    repeat: bool = False
    notes: list[str] = field(default_factory=list[str])
    metrics: list[Comparison] = field(default_factory=list[Comparison])
    overall: dict[str, tuple[float, float]] = field(default_factory=dict)  # signed loss and possible loss, %
    scenarios: dict[str, dict[str, tuple[float, float, str]]] = field(default_factory=dict)
    unrepeated: dict[str, dict[str, float]] = field(default_factory=dict)  # first-round scenario loss, %
    differences: list[str] = field(default_factory=list[str])

    @property
    def code(self) -> int:
        """Exit status if no more evidence arrives for this group."""
        return exit_code(self.regression, self.benefit)


def _cost(key: str, value: float) -> float:
    if key in _ACCEPTANCE:
        return -100 * value
    return -math.log(value) if key in _RATES else math.log(value)


def _compare(scenario: str, request: str, key: str, values: list[float]) -> Comparison:
    a = [v for i, v in enumerate(values) if i % 4 in (0, 3)]
    b = [v for i, v in enumerate(values) if i % 4 in (1, 2)]
    costs = [_cost(key, v) for v in values]
    losses = [(b1 - a1 + (b2 - a2)) / 2 for a1, b1, b2, a2 in zip(*[iter(costs)] * 4, strict=True)]
    return Comparison(scenario, request, key, median(a), median(b), [(min(x), max(x)) for x in (a, b)], losses)


def _valid(key: str, x: object) -> bool:
    return (
        type(x) in (float, int)
        and isinstance(x, int | float)
        and math.isfinite(x)
        and (0 <= x <= 1 if key in _ACCEPTANCE else x > 0)
    )


def _guard(effects: list[float], limit: float, width: float, measured: float, possible: float) -> str:
    loss = mean(effects)
    strong = loss >= max(limit, width)
    large = loss >= 2 * limit or measured >= _LARGE_LOSS
    if len(effects) == 1 and (strong or large):
        return "unfinished"
    if len(effects) == 2 and min(effects) > 0 and strong:
        return "regression"
    return "inconclusive" if large or possible >= _LARGE_LOSS else ""


def work_pattern(run: Run, scenario: str) -> Rec | None:
    """Return the counters and output for one single-request leg, or None if evidence is missing."""
    if len(run.requests) != 1:
        return None
    work = run.work.get(scenario, {})
    counts = work.get("deltas", {})
    row = run.requests[0]
    pattern = {k: counts.get(k) for k in WORK_COUNTERS}
    pattern.update(
        plan_hash=work.get("plan_hash"),
        experts_cached=work.get("experts_cached"),
        sha=row.get("sha"),
        tokens=row.get("tokens"),
        finish=row.get("finish"),
    )
    numbers = [pattern[k] for k in WORK_FIELDS if k not in ("sha", "finish")]
    if (
        any(type(v) is not int or v < 0 for v in numbers)
        or not pattern["plan_hash"]
        or not pattern["sha"]
        or not pattern["finish"]
    ):
        return None
    return pattern


def _matching_work(runs: Sequence[Run], result: Decision) -> bool:
    patterns: list[Rec] = []
    for run in runs:
        pattern = work_pattern(run, "fixed")
        if pattern is None:
            result.regression = "inconclusive"
            result.notes.append("Missing work evidence")
            return False
        if pattern["swap_rounds_skipped"]:
            result.regression = "inconclusive"
            result.notes.append("Fixed work deferred an exchange")
            return False
        patterns.append(pattern)
    base = patterns[0]
    result.differences = [k for k in WORK_FIELDS if any(p[k] != base[k] for p in patterns)]
    if any(p != base for p, r in zip(patterns, runs, strict=True) if r.arm == "A"):
        result.regression = "not compared"
        result.notes.append("Baseline work varied")
        return False
    if result.differences:
        result.regression = "not compared"
        result.notes.append("Work changed")
        if result.reason in UNCHANGED:
            return False
        # Compare exact fractions, including a candidate that stopped drafting altogether.
        kept = base["layer_accepted"] + base["lookup_accepted"]
        for p in patterns:
            now = p["layer_accepted"] + p["lookup_accepted"]
            if kept and (not p["rounds"] or now * base["rounds"] < kept * p["rounds"]):
                result.regression = "hard stop"
                result.notes.append("Fewer drafts kept per window")
                break
            if now * (base["layer_drafts"] + base["lookup_drafts"]) < kept * (p["layer_drafts"] + p["lookup_drafts"]):
                result.regression = "hard stop"
                result.notes.append("Lower draft acceptance")
                break
        return False
    pages = [r.work["fixed"]["deltas"].get("swapped_out_pages") for r in runs]
    if any(type(n) is not int or n < 0 for n in pages):
        result.regression = "inconclusive"
        result.notes.append("Host swap readings unavailable")
        return False
    if any(n >= SWAP_RETRY for n in pages):
        result.regression = "inconclusive"
        result.notes.append("Host still swapping")
        return False
    return True


def judge(
    runs: Sequence[Run],
    reason: str,
    *,
    claim: str | None = None,
    gain: float = 0,
    margin: float = DEFAULT_MARGIN,
    stored: Sequence[Run] = (),
) -> Decision:
    """Compare one or two fresh ABBA rounds for the serving impact `reason`. `claim` selects a group measure.
    `gain` and `margin` are the planned minimum gain and material loss in percent. `stored` supplies matching
    earlier main runs for noise. Incomplete or mismatched rounds cannot earn a verdict.
    """
    if not 0 < margin < 100:
        raise ValueError("margin must be between 0 and 100 percent")
    cases = runs[0].scenarios if runs else ()
    fixed = cases == ("fixed",)
    if fixed:
        margin, stored = FIXED_MARGIN, ()
    result = Decision(cases, reason, len(runs) // 4, benefit="inconclusive" if claim else "not claimed")
    if (
        not cases
        or "".join(r.arm for r in runs) not in ("ABBA", "ABBAABBA")
        or any(r.failures or r.scenarios != cases or r.config != runs[0].config for r in runs)
    ):
        result.regression = "inconclusive"
        result.notes.append("Need complete, matching rounds")
        return result
    draft = {r.drafter for r in runs}
    if len(draft) != 1 or not draft <= {"off", "dflash", "mtp"} or any(r.drafter != r.configured for r in runs):
        result.reason = DRAFT
        result.notes.append(result.reason)
    history = [
        r
        for r in stored
        if r.arm == "A"
        and r.config == runs[0].config
        and r.scenarios == cases
        and r.drafter == runs[0].drafter
        and r.drafter == r.configured
        and not any(r.start and r.start == x.start and r.n == x.n for x in runs)
        and not r.failures
    ]
    legs = [
        {(x["scenario"], x.get("id"), x.get("mode"), x.get("prompt_tokens")): x for x in r.requests}
        for r in [*runs, *history]
    ]
    ids = legs[0].keys()
    if {i[0] for i in ids} != set(cases) or any(
        leg.keys() != ids or len(leg) != len(r.requests) for leg, r in zip(legs, runs, strict=False)
    ):
        result.regression = "inconclusive"
        result.notes.append("Unmatched requests or inputs")
        return result
    for identity in ids:
        scenario, name, mode, _ = identity
        requests = [leg[identity] for leg in legs[: len(runs)]]
        for key, note in (
            ("tokens", "different lengths"),
            ("finish", "different finish reasons"),
            ("sha", "output text varied"),
        ):
            if len({r.get(key) for r in requests}) > 1:
                result.notes.append(f"{scenario}: {note}")
        for key in ("ttft", "decode_tps", "seconds", "max_gap", "tokens", "prompt_tokens"):
            values = [r.get(key) for r in requests]
            if all(_valid(key, v) for v in values):
                result.metrics.append(
                    _compare(scenario, f"{name or ''} {mode or ''}".strip(), key, cast(list[float], values))
                )
    for scenario in cases:
        if scenario == "long-two" and all(_valid("seconds", x.get("seconds")) for r in runs for x in r.requests):
            result.metrics.append(_compare(scenario, "", "last", [r.seconds(scenario) for r in runs]))
        if draft != {"off"}:
            work = [r.work.get(scenario, {}) for r in runs]
            for key in ("layer", "lookup", "accepted_per_window", "wall_ms_per_window"):
                samples = [w.get(key) for w in work]
                if key in _ACCEPTANCE:
                    if any(s and s.get("verified") == 0 for s in samples) and all(
                        s and (s.get("verified") == 0 or _valid(key, s.get("rate"))) for s in samples
                    ):
                        result.notes.append(f"{scenario}: {key} had no opportunities in some runs")
                        continue
                    samples = [s.get("rate") if s else None for s in samples]
                if all(_valid(key, v) for v in samples):
                    result.metrics.append(_compare(scenario, "", key, cast(list[float], samples)))
                else:
                    result.notes.append(f"{scenario}: unavailable {key}")
    result.notes = list(dict.fromkeys(result.notes))
    if fixed:
        if result.reason == DRAFT:
            result.regression = "inconclusive"
            return result
        if not _matching_work(runs, result):
            return result
    hard = "long" in cases and any(
        row.scenario == "long" and row.metric == "ttft" and row.b > row.a * (1 + LONG_SLOWER) for row in result.metrics
    )
    if hard:
        result.regression = "hard stop"
        result.notes.append("Long first token over 1% later")
    elif result.reason in UNCHANGED:
        result.regression = "not compared"
    elif result.reason == DRAFT:
        result.regression = "inconclusive"
    for key, sign in (("seconds", 1),) if fixed else (("decode_tps", -1), ("ttft", 1)):
        rows = [row for row in result.metrics if row.metric == key]
        if len(rows) != len(ids):
            result.notes.append(f"Missing {key}")
            if not hard:
                result.regression = "inconclusive"
            result.benefit = "inconclusive" if claim else "not claimed"
            result.repeat = False
            return result
        limit = sign * math.log1p(sign * margin / 100)
        # Two independent legs contribute twice the variance of one. Requests share the same server.
        past = [
            leg for leg in legs[len(runs) :] if leg.keys() == ids and all(_valid(key, x.get(key)) for x in leg.values())
        ]
        pairs = [(legs[i], legs[i + 3]) for i in range(0, len(runs), 4)] + [
            (legs[i + 1], legs[i + 2]) for i in range(0, len(runs), 4)
        ]
        pairs.extend(zip(past[::2], past[1::2], strict=False))
        compare = not hard and result.reason not in (*UNCHANGED, DRAFT)
        for scope in (None,) if fixed else (None, *cases):
            selected = [row for row in rows if scope is None or row.scenario == scope]
            requests = [i for i in ids if scope is None or i[0] == scope]
            effects = [median(values) for values in zip(*(row.losses for row in selected), strict=True)]
            loss = mean(effects)
            noise = math.sqrt(
                mean(median(math.log(a[i][key] / b[i][key]) for i in requests) ** 2 for a, b in pairs) / 2
            )
            pooled = max(noise, limit / 2) / math.sqrt(result.rounds)
            width = max(pooled, (max(effects) - min(effects)) / 2)
            if scope is not None:
                # Several scenarios can raise an alarm. Use the same wider allowance on both sides.
                width *= 2
            measured = 100 * sign * math.expm1(sign * loss)
            possible = 100 * sign * math.expm1(sign * max(0, loss + width))
            status = ""
            if scope is not None:
                if compare:
                    status = _guard(effects, limit, width, measured, possible)
                    if result.rounds == 2 and status != "regression":
                        first, second = (100 * sign * math.expm1(sign * value) for value in effects)
                        if first >= min(margin, _LARGE_LOSS) > second:
                            result.unrepeated.setdefault(scope, {})[key] = first
                result.scenarios.setdefault(scope, {})[key] = measured, possible, status
            else:
                result.overall[key] = measured, possible
                if not compare:
                    continue
                if all(min(row.losses) > 0 for row in rows):
                    result.notes.append(f"Review {key}: worse on every request")
                if result.rounds == 1 and loss >= limit / 2:
                    status = "unfinished"
                # With both losses positive, their mean already exceeds half their difference.
                elif result.rounds == 2 and min(effects) > 0 and loss > pooled and loss >= limit / 2:
                    status = "regression"
                elif loss + width >= limit:
                    status = "inconclusive"
                if claim and PRIMARY[claim][0] in cases and PRIMARY[claim][1] == key:
                    threshold = -sign * math.log1p(-sign * gain / 100)
                    if loss + width < -threshold:
                        result.benefit = "improved"
                    elif loss - width >= -threshold:
                        result.benefit = "no meaningful gain"
            if status in ("regression", "unfinished") or (status and result.regression == "no regression shown"):
                result.regression = status
    result.repeat = result.regression == "unfinished"
    if result.repeat and claim:
        result.benefit = "inconclusive"
    return result

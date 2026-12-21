"""Decide one ordered group of fresh comparisons. Positive effects mean worse for the candidate."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from tools.check import Run

SAME = "Matching serving sources, build settings, dependencies and options"
UNKNOWN = "Serving inputs could not be compared"
DRAFT = "Missing or different drafter"
_LONG = {"long", "long-two"}
_UNAVAILABLE = (OSError, ValueError, subprocess.CalledProcessError)
_RATES = {"decode_tps", "accepted_per_window"}
_ACCEPTANCE = {"layer", "lookup"}
PRIMARY = {"prompt": ("long", "ttft"), "decode": ("short", "decode_tps"), "near-full": ("long-two", "last")}
LONG_SLOWER = 0.01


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
        if name in {"VERSION", "README.md", "AGENTS.md", "CLAUDE.md"} or name.startswith(("tests/", "core/tests/")):
            continue
        if name.startswith("docs/") and not name.startswith("docs/model/"):
            continue
        if name.startswith(("tools/check", "tools/verify")) and name.endswith(".py"):
            continue
        files[name] = obj
    return files


def _settings(tree: Path) -> set[str]:
    lines = (tree / "build/CMakeCache.txt").read_text().splitlines()
    flags = {
        line.replace(str(tree), "<root>") for line in lines if line and line[0] not in "#/" and ":INTERNAL=" not in line
    }
    if not any(line.startswith("CMAKE_BUILD_TYPE:") for line in flags):
        raise ValueError("missing build configuration")
    return flags


def impact(a: Path, b: Path, *, mock: bool = False) -> tuple[str, list[str]]:
    """Return a public reason and additional paired boundaries for two clean trees using common options.
    Unknown changes need both boundaries. Mock servers have no native build.
    """
    try:
        left, right = _sources(a), _sources(b)
        changed = {p for p in left.keys() | right.keys() if left.get(p) != right.get(p)}
        if not mock and _settings(a) != _settings(b):
            return "Different build settings", sorted(_LONG)
        if not changed:
            return SAME, []
        if changed.intersection({"uv.lock", "pyproject.toml"}):
            return "Different dependencies", sorted(_LONG)
        if all(p.startswith("frontend/") for p in changed):
            return "Different request handling", []
        if all(p.startswith(("engine/scheduler", "engine/seqstate/", "engine/memory_plan")) for p in changed):
            return "Different scheduling or memory use", ["long-two"]
        return "Different serving or build inputs", sorted(_LONG)
    except _UNAVAILABLE:
        return UNKNOWN, sorted(_LONG)


@dataclass
class Comparison:
    """Native medians and ranges, per-round effects and baseline spread in log costs or percentage points."""

    scenario: str
    request: str
    metric: str
    a: float
    b: float
    ranges: list[tuple[float, float]]
    losses: list[float]
    spread: float
    samples: int
    status: str = ""

    @property
    def possible_loss(self) -> float:
        """Observed loss plus baseline spread, in percent or acceptance points. Not a confidence bound."""
        value = max(0.0, mean(self.losses) + self.spread)
        if self.metric in _ACCEPTANCE:
            return value
        return -100 * math.expm1(-value) if self.metric in _RATES else 100 * math.expm1(value)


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

    @property
    def stop(self) -> bool:
        """A disputed first round may continue. An unresolved final decision cannot certify a change."""
        return not self.repeat and (
            self.regression not in ("no regression shown", "not compared")
            or self.benefit not in ("improved", "not claimed")
        )


def _cost(key: str, value: float) -> float:
    if key in _ACCEPTANCE:
        return -100 * value
    return -math.log(value) if key in _RATES else math.log(value)


def _compare(scenario: str, request: str, key: str, values: list[float], stored: list[float]) -> Comparison:
    a = [v for i, v in enumerate(values) if i % 4 in (0, 3)]
    b = [v for i, v in enumerate(values) if i % 4 in (1, 2)]
    baseline = [_cost(key, v) for v in a + stored]
    spread = max(baseline) - min(baseline)
    first = baseline[:2] + baseline[len(a) :]
    costs = [_cost(key, v) for v in values]
    losses = [(b1 - a1 + (b2 - a2)) / 2 for a1, b1, b2, a2 in zip(*[iter(costs)] * 4, strict=True)]
    row = Comparison(
        scenario, request, key, median(a), median(b), [(min(x), max(x)) for x in (a, b)], losses, spread, len(baseline)
    )
    if min(losses) > spread and min(_cost(key, x) for x in b) > max(baseline[: len(a)]):
        row.status = "regression" if len(losses) == 2 else "repeat"
    elif min(losses) > 0 and (max(losses) > spread or losses[0] > max(first) - min(first)):
        row.status = "inconclusive" if len(losses) == 2 else "repeat"
    return row


def _valid(key: str, x: object) -> bool:
    return (
        type(x) in (float, int)
        and isinstance(x, int | float)
        and math.isfinite(x)
        and (0 <= x <= 1 if key in _ACCEPTANCE else x > 0)
    )


def judge(
    runs: Sequence[Run], reason: str, *, claim: str | None = None, gain: float = 0, stored: Sequence[Run] = ()
) -> Decision:
    """Compare one or two fresh ABBA rounds with the same setup. `gain` is the requested improvement in percent.
    Supply only matching earlier main runs for noise. An incomplete or mismatched sample cannot earn a verdict.
    """
    cases = runs[0].scenarios if runs else ()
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
    unchanged = result.reason == SAME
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
    missing = bool(result.notes)
    for scenario in cases:

        def index(run: Run, name: str = scenario) -> dict[tuple[str, str], dict[str, Any]]:
            return {(r.get("id", ""), r.get("mode", "")): r for r in run.requests if r["scenario"] == name}

        legs = [index(r) for r in runs]
        if not legs[0] or any(
            x.keys() != legs[0].keys() or len(x) != sum(r["scenario"] == scenario for r in run.requests)
            for x, run in zip(legs, runs, strict=True)
        ):
            result.notes.append(f"{scenario}: unmatched requests")
            missing = True
            continue
        rows: list[Comparison] = []
        equal_work = True
        for identity in sorted(legs[0]):
            requests = [x[identity] for x in legs]
            label = " ".join(identity).strip()
            if len({r.get("prompt_tokens") for r in requests}) > 1:
                missing = True
                result.notes.append(f"{scenario}: different inputs")
                continue
            tokens = [r.get("tokens") for r in requests]
            same = len(set(tokens)) == 1 and _valid("tokens", tokens[0])
            if not same:
                equal_work = False
                result.notes.append(f"{scenario}: different lengths; compare first token and decode separately")
            if len({r.get("finish") for r in requests}) > 1:
                result.notes.append(f"{scenario}: different finish reasons")
            if len({r.get("sha") for r in requests}) > 1:
                result.notes.append(f"{scenario}: output text varied")
            for key in ("ttft", "decode_tps", "seconds", "max_gap", "tokens", "prompt_tokens"):
                values = [r.get(key) for r in requests]
                if not all(_valid(key, v) for v in values):
                    if key in ("decode_tps", "ttft", "seconds"):
                        missing = True
                        result.notes.append(f"{scenario}: missing {key}")
                    continue
                old = [index(r).get(identity, {}) for r in history]
                past = [
                    r[key]
                    for r in old
                    if r.get("prompt_tokens") == requests[0].get("prompt_tokens")
                    and _valid(key, r.get(key))
                    and (key != "seconds" or r.get("tokens") == tokens[0])
                ]
                row = _compare(scenario, label, key, cast(list[float], values), past)
                if key in ("tokens", "prompt_tokens") or (not same and key in ("seconds", "max_gap")):
                    row.status = "descriptive"
                rows.append(row)
        if scenario == "long-two" and equal_work:
            rows.append(_compare(scenario, "", "last", [r.seconds(scenario) for r in runs], []))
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
                    prior = [r.work.get(scenario, {}).get(key) for r in history]
                    if key in _ACCEPTANCE:
                        prior = [s.get("rate") for s in prior if s]
                    past = [float(s) for s in prior if s is not None and _valid(key, s)]
                    row = _compare(scenario, "", key, cast(list[float], samples), past)
                    if key in _ACCEPTANCE and min(row.losses) > 0 and not row.status:
                        row.status = "repeat" if result.rounds == 1 else "inconclusive"
                    rows.append(row)
                else:
                    result.notes.append(f"{scenario}: unavailable {key}")
                    missing = True
        for key in ("ttft", "decode_tps", "seconds", "max_gap"):
            costs = [r for r in rows if r.metric == key and r.status != "descriptive"]
            if len(costs) == len(legs[0]) and all(min(r.losses) > 0 for r in costs):
                for row in costs:
                    if row.status != "regression":
                        row.status = "repeat" if result.rounds == 1 else "likely regression"
        result.metrics.extend(rows)
    result.notes = list(dict.fromkeys(result.notes))
    if "long" in cases and any(
        row.scenario == "long" and row.metric == "ttft" and row.b > row.a * (1 + LONG_SLOWER) for row in result.metrics
    ):
        result.regression = "hard stop"
        result.notes.append("Long first token over 1% later")
        return result
    if unchanged:
        result.regression = "not compared"
        for row in result.metrics:
            row.status = "descriptive"
        return result
    statuses = {r.status for r in result.metrics}
    if "regression" in statuses:
        result.regression = "regression"
    elif "likely regression" in statuses:
        result.regression = "likely regression"
    elif missing or statuses.intersection({"repeat", "inconclusive"}):
        result.regression = "inconclusive"
    if claim:
        primary = [r for r in result.metrics if (r.scenario, r.metric) == PRIMARY[claim]]
        changed_work = any(note.startswith(PRIMARY[claim][0] + ": different") for note in result.notes)
        if len(primary) == 1 and not missing and not changed_work:
            row = primary[0]
            threshold = math.log1p(gain / 100) if row.metric in _RATES else -math.log1p(-gain / 100)
            if result.rounds == 2 and max(row.losses) + row.spread < -threshold:
                result.benefit = "improved"
            elif min(row.losses) - row.spread >= -threshold:
                result.benefit = "no meaningful gain"
    result.repeat = result.rounds == 1 and ("repeat" in statuses or bool(claim))
    return result

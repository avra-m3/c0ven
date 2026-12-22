"""Read local timing estimates from sealed verification attempts without recovering or changing the old run."""

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from tools import verify_budget as budget
from tools import verify_final, verify_pieces
from tools import verify_resume as resume
from tools.verify_files import check_policy, digest, encode, interrupted_attempts, parse, raw, require

type Row = dict[str, Any]


def _profile(row: Row) -> budget.Profile:
    row["devices"] = tuple(row["devices"])
    return budget.Profile(**row)


def served(row: Row) -> resume.Served:
    """Decode one trusted served contract. Malformed fields raise KeyError or TypeError."""
    return resume.Served(
        tuple(row["command_a"]),
        tuple(row["command_b"]),
        resume.Stream(**row["warmup"]),
        tuple(tuple(resume.Stream(**request) for request in group) for group in row["requests"]),
    )


def comparison(root: Path) -> resume.Comparison:
    """Decode the saved comparison and current cap. Replay progress before trusting the evidence."""
    row = parse(raw(root / "plan.json"))
    require(row.pop("version") == 1, "unknown history format")
    row["profile"] = _profile(row["profile"])
    row["profiles"] = tuple(_profile(p) for p in row["profiles"])
    row["cases"] = tuple(budget.Case(**(c | {"setup": budget.Setup(**c["setup"])})) for c in row["cases"])
    row["served"] = tuple(served(s) if s else None for s in row["served"])
    row["argv"] = tuple(row["argv"])
    row["final"] = tuple(row["final"])
    row["seed_files"] = tuple(tuple(entry) for entry in row["seed_files"])
    return resume.Comparison(**row).with_budget(root)


@dataclass(frozen=True)
class Calibration:
    """Verified local timing source, private target and draft identity, setup seconds and served costs.

    `setup` excludes the two separately charged build checks. It includes probing and required GPU tests.
    """

    comparison: resume.Comparison
    target: bytes
    draft: str | None
    setup: float
    history: budget.History

    def snapshot(self) -> Row:
        """Private timing inputs for a trusted handoff. No live observation is reusable."""
        costs = self.history
        return dict(
            target=parse(self.target),
            draft=self.draft,
            setup=self.setup,
            profile=asdict(costs.profile),
            builds=costs.builds,
            final=costs.final,
            suites=costs.suites,
            legs=[(asdict(setup), names, arm, asdict(leg)) for (setup, names, arm), leg in costs.legs.items()],
        )

    @classmethod
    def restore(cls, root: Path, snapshot: Row) -> Calibration:
        """Read a verified snapshot after checking the source run's identity. Errors as for comparison()."""
        costs = budget.History(
            _profile(snapshot["profile"]),
            snapshot["builds"],
            {
                (budget.Setup(**setup), tuple(names), arm): budget.Leg(**leg)
                for setup, names, arm, leg in snapshot["legs"]
            },
            snapshot["final"],
            tuple(snapshot.get("suites", ())),
        )
        return cls(comparison(root), encode(snapshot["target"]), snapshot["draft"], snapshot["setup"], costs)

    def matching(self, cases: tuple[budget.Case, ...], contracts: tuple[resume.Served, ...]) -> Calibration | None:
        """Keep only groups with identical setup, ordered requests and commands. Bind to the first group's devices."""
        previous = budget.groups(self.comparison.cases)
        groups = budget.groups(cases)
        profile = None
        legs: dict[tuple[budget.Setup, tuple[str, ...], budget.Arm], budget.Leg] = {}
        for group, contract in zip(groups, contracts, strict=True):
            names = tuple(c.workload for c in group)
            for index, old in enumerate(previous):
                if self.comparison.served[index] != contract or tuple(c.workload for c in old) != names:
                    continue
                if group == groups[0]:
                    profile = self.comparison.block_profile(index + 1)
                for key, leg in self.history.legs.items():
                    if key[:2] == (group[0].setup, names):
                        legs[key] = leg
        if not legs:
            return None
        return replace(self, history=replace(self.history, profile=profile or self.history.profile, legs=legs))


def _timings(directory: Path, elapsed: float) -> tuple[dict[budget.Arm, budget.Seconds], dict[budget.Arm, budget.Leg]]:
    receipt = raw(directory / "receipt.json")
    require(digest(receipt) == parse(raw(directory / "sealed"))["receipt_sha256"], "unpinned receipt")
    events = raw(directory / "events.jsonl")
    require(digest(events) == parse(receipt)["artifacts"]["events.jsonl"], "changed historical events")
    rows = [parse(line) for line in events.splitlines()]
    discarded = {r["payload"]["run"] for r in rows if r["kind"] == "end" and r["payload"].get("discarded")}
    if discarded:
        rows = [r for r in rows if r["payload"]["run"] not in discarded]
    starts = [r for r in rows if r["kind"] == "start"]
    warmups = [r["payload"] for r in rows if r["kind"] == "warm-up"]
    ends = [r for r in rows if r["kind"] == "end"]
    require(len(starts) == len(warmups) == len(ends) == 4, "incomplete historical block")
    # The start-to-start intervals include the pause after each leg. The boundary also covers the
    # last pause and setup outside the event stream. Never sum concurrent request durations.
    origin = starts[0]["monotonic_ns"]
    samples: dict[budget.Arm, list[tuple[float, float, float, float]]] = {"A": [], "B": []}
    builds: dict[budget.Arm, budget.Seconds] = {}
    for i, start in enumerate(starts):
        arm: budget.Arm = start["arm"]
        built = start["payload"].get("build_s")
        if built is not None:
            require(type(built) in (float, int) and built >= 0, "invalid build seconds")
            require(builds.setdefault(arm, built) == built, "inconsistent build seconds")
        begin = start["monotonic_ns"]
        sent, finished = warmups[i]["send_ns"], warmups[i]["finish_ns"]
        end = ends[i]["monotonic_ns"]
        stop = starts[i + 1]["monotonic_ns"] if i < 3 else origin + round(elapsed * 1e9)
        require(begin <= sent <= finished <= end <= stop, "inconsistent historical clock")
        requests = [r["payload"] for r in rows if r["leg"] == i + 1 and r["kind"] == "request"]
        first = min(r["send_ns"] for r in requests)
        last = max(r["finish_ns"] for r in requests)
        require(finished <= first <= last <= end, "inconsistent historical requests")
        settle = stop - last + first - finished
        samples[arm].append(((sent - begin) / 1e9, settle / 1e9, (finished - sent) / 1e9, (last - first) / 1e9))
    legs: dict[budget.Arm, budget.Leg] = {}
    for arm, pair in samples.items():
        left, right = pair
        legs[arm] = budget.Leg(*((a + b) / 2 for a, b in zip(left, right, strict=True)))
    return builds, legs


def read(root: Path, *, mock: bool = False) -> Calibration | None:
    """Read verified hardware timing history, or mock history only with explicit opt-in.
    Return None without completed work. Mixed modes or corrupt evidence raise ValueError or OSError.
    """
    try:
        plan = comparison(root)
        state = resume.progress(root, plan, publish=False)
        simulated = parse(raw(root / "offline.json"))["inputs"].get("mock_port") is not None
        check_policy(root, plan.limits, plan.profile.build, mock=simulated)
        require(simulated == mock, "cannot mix mock and hardware history")
        if state.pending is not None or not state.completed:
            return None
        first_hold = root / "reservation-1/start.json"
        journal = None
        if first_hold.exists(follow_symlinks=False) and (piece := parse(raw(first_hold)).get("piece")):
            journal = verify_pieces.read(root, piece["preparation"])
        manifest = parse(raw(root / "admission.json"))["manifest"]
        ordered = budget.groups(plan.cases)
        attempts = verify_final.read(root, plan.plan_id)
        history = budget.History(plan.profile, {}, {})
        if attempts and attempts[-1].status == "passed":
            last = attempts[-1]
            if last.suite is None:
                history = replace(history, final=last.seconds)
            else:
                successful = [a for a in attempts if a.status in ("complete", "passed")]
                require(tuple(a.suite for a in successful) == plan.final, "incomplete final suite history")
                require(journal is not None and journal.done.issuperset(plan.final), "missing successful final pieces")
                costs: list[float] = []
                for attempt in successful:
                    seconds = attempt.seconds
                    if seconds is None or not math.isfinite(seconds) or seconds < 0:
                        raise ValueError("invalid suite time")
                    costs.append(seconds)
                history = replace(history, final=sum(costs), suites=tuple(costs))
        first = next(root.glob("block-*-attempt-1/start.json"))
        setup = float(parse(raw(first))["start"]["elapsed"])
        interrupted = interrupted_attempts(root)
        for seal in sorted(root.glob("block-*-attempt-*/sealed")):
            if seal.parent.name in interrupted:
                continue
            outcome = parse(raw(seal))
            elapsed = outcome["end"]["elapsed"] - outcome["start"]["elapsed"]
            builds, legs = _timings(seal.parent, elapsed)
            if not history.legs:
                history.builds.update(builds)
                setup -= sum(s for s in builds.values() if s is not None)
            block: int = outcome["block"]
            cases = ordered[block - 1]
            for arm, leg in legs.items():
                history.legs[cases[0].setup, tuple(case.workload for case in cases), arm] = leg
        require(setup >= 0, "invalid initial setup timing")
        return Calibration(plan, encode(manifest["target"]), manifest["draft_sha256"], setup, history)
    except (
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        ValueError,
        resume.BaselineFailure,
        resume.CandidateFailure,
    ) as exc:
        raise ValueError(f"invalid verification history: {exc}") from exc

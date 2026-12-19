"""Read sealed served comparisons into the offline repeat judge."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from tools import verify_metrics as vm
from tools.verify_budget import Profile, groups
from tools.verify_files import digest, encode, parse, raw, require
from tools.verify_judge import Block, Cost, Kind, Ratio, Reading
from tools.verify_repeat import Group, Observation, Request, Round
from tools.verify_resume import Attempt, Comparison, Stream, completed_attempts

type Metric = Literal[
    "ttft_s",
    "total_s",
    "decode_tps",
    "p99_gap_s",
    "group_tps",
    "makespan_s",
    "layer",
    "lookup",
    "accepted_per_window",
    "ms_per_window",
]
_PER_STREAM = {"ttft_s", "total_s", "decode_tps", "p99_gap_s"}
_KINDS: dict[Metric, Kind] = {
    "ttft_s": "duration",
    "total_s": "duration",
    "decode_tps": "throughput",
    "p99_gap_s": "duration",
    "group_tps": "throughput",
    "makespan_s": "duration",
    "layer": "acceptance",
    "lookup": "acceptance",
    "accepted_per_window": "throughput",
    "ms_per_window": "duration",
}


def metric_kind(metric: Metric) -> Kind:
    """Return the cost direction and units for a served metric. Unknown names raise KeyError."""
    return _KINDS[metric]


@dataclass(frozen=True)
class Measure:
    """Bind a planned cost to one workload and metric. Supply the exact frozen stream for
    client times, decode and chunk gaps; omit it for shared counters and group timing.
    Marked is a screening threshold in effect units. Fixed work requires equal outputs and work.
    """

    workload: str
    metric: Metric
    cost: Cost
    stream: Stream | None = None
    marked: float | None = None
    fixed_work: bool = False


@dataclass(frozen=True)
class Sample:
    """Costs keyed for review, estimated block seconds and independently validated cost keys."""

    measures: Mapping[str, Measure]
    seconds: float | None
    validated: frozenset[str] = frozenset()


def profile_key(profile: Profile) -> str:
    """Return the private timing identity for calibration and review of this full profile."""
    return digest(encode(asdict(profile)))


@dataclass
class _Scenario:
    clients: dict[Stream, vm.ClientStream]
    outputs: dict[Stream, tuple[str, str]]
    prompts: dict[Stream, int | None]
    work: vm.Work

    def reading(self, measure: Measure) -> Reading:
        metric = measure.metric
        if measure.stream is not None:
            client = self.clients[measure.stream]
            timing = vm.stream_timing(client)
            if metric == "decode_tps":
                return timing.decode_tokens_per_s
            if metric == "total_s":
                return (client.finish_ns - client.send_ns) / 1e9
            if metric == "ttft_s":
                return None if timing.ttft_ns is None else timing.ttft_ns / 1e9
            gaps = timing.chunk_gaps_ns
            return None if gaps is None or gaps.p99 is None else gaps.p99 / 1e9
        if metric in ("layer", "lookup"):
            source = self.work.layer if metric == "layer" else self.work.lookup
            return Ratio(source.accepted, source.verified)
        if metric == "accepted_per_window":
            return self.work.accepted_per_window
        if metric == "ms_per_window":
            return self.work.wall_ms_per_window
        group = vm.group_timing(tuple(self.clients.values()))
        if metric == "group_tps":
            return group.tokens_per_s
        return None if group.makespan_ns is None else group.makespan_ns / 1e9

    def differences(self, original: _Scenario) -> tuple[str, ...]:
        changed: list[str] = []
        for stream, client in self.clients.items():
            identity = f"{stream.name} ({stream.mode}, {stream.input_sha256})"
            if self.outputs[stream] != original.outputs[stream]:
                changed.append(f"output: {identity}")
            if client.completion_tokens != original.clients[stream].completion_tokens:
                changed.append(f"completion tokens: {identity}")
            if self.prompts[stream] != original.prompts[stream]:
                changed.append(f"prompt tokens: {identity}")
        changed.extend(
            name
            for name, value in self.work.deltas.items()
            if not name.endswith("_ns") and value != original.work.deltas[name]
        )
        return tuple(changed)


def _scenarios(attempt: Attempt, seen: set[str]) -> tuple[str, dict[str, list[_Scenario]]]:
    path = attempt.directory
    receipt = raw(path / "receipt.json")
    data = raw(path / "events.jsonl")
    require(digest(data) == parse(receipt)["artifacts"]["events.jsonl"], "changed events")
    scenarios: dict[str, list[_Scenario]] = {}
    clients: dict[Stream, vm.ClientStream] = {}
    outputs: dict[Stream, tuple[str, str]] = {}
    prompts: dict[Stream, int | None] = {}
    processes: set[str] = set()
    for line in data.splitlines():
        row = parse(line)
        payload = row["payload"]
        if row["kind"] == "request":
            stream = Stream(payload["id"], row["mode"], payload["input_sha256"])
            clients[stream] = vm.ClientStream(
                payload["send_ns"], payload["arrivals_ns"], payload["finish_ns"], payload["completion_tokens"]
            )
            outputs[stream] = payload["response_sha256"], payload["finish"]
            count = payload["usage"].get("prompt_tokens")
            prompts[stream] = count if type(count) is int and count >= 0 else None
        elif row["kind"] == "scenario_counters":
            pid = payload["process_before"]
            # A server may cover multiple scenarios, but never two legs or attempts.
            require(pid not in seen, "reused server process")
            processes.add(pid)
            work = vm.scenario_work(
                vm.Snapshot(pid, payload["before"]["core"]), vm.Snapshot(pid, payload["after"]["core"])
            )
            scenarios.setdefault(row["scenario"], []).append(_Scenario(clients, outputs, prompts, work))
            clients, outputs, prompts = {}, {}, {}
    seen.update(processes)
    return digest(receipt), scenarios


def _round(attempt: Attempt, sample: Sample, profile: str, seen: set[str], originals: dict[str, _Scenario]) -> Round:
    receipt, scenarios = _scenarios(attempt, seen)
    readings: dict[str, Observation] = {}
    for key, measure in sample.measures.items():
        legs = scenarios[measure.workload]
        original = originals.setdefault(measure.workload, legs[0])
        differences = tuple(
            f"{receipt}: {name}: {change}"
            for name, leg in zip(Block._fields, legs, strict=True)
            for change in leg.differences(original)
        )
        errors: tuple[str, ...] = ()
        if measure.fixed_work and any(
            None in leg.prompts.values() or any(not name.endswith("_ns") for name in leg.work.reasons) for leg in legs
        ):
            errors = (f"{receipt}: incomplete work counts",)
        readings[key] = Observation(Block(*(leg.reading(measure) for leg in legs)), errors, differences)
    return Round(receipt, readings, profile=profile)


def observations(runs: tuple[tuple[Path, Comparison], ...], samples: Mapping[str, Sample]) -> dict[str, Group]:
    """Read exclusively held run directories and their verified plans in original execution order.

    Plans must match except for run ID. Key each served sample by its first workload.
    Return groups in plan order, including unstarted groups. Only sealed attempts count.
    Compare each scenario's concurrent outputs and work counts to its first A leg across
    all runs. Supply untraced runs and external validation independently. Invalid or
    duplicate inputs raise ValueError; hard failures and file errors propagate from resume.
    """
    require(bool(runs), "missing run")
    plan = runs[0][1]
    profile = profile_key(plan.profile)
    result: dict[str, Group] = {}
    names: dict[int, str] = {}
    keys: set[str] = set()
    for block, cases in enumerate(groups(plan.cases), 1):
        contract = plan.served[block - 1]
        if contract is None:
            continue
        name = names[block] = cases[0].workload
        require(name in samples and bool(samples[name].measures), "missing served sample")
        inventory = {c.workload: streams for c, streams in zip(cases, contract.requests, strict=True)}
        require(all(len(set(s)) == len(s) for s in inventory.values()), "ambiguous stream identity")
        sample = samples[name]
        requests: dict[str, Request] = {}
        targets: set[tuple[str, Stream | None, Metric]] = set()
        for key, m in sample.measures.items():
            target = (m.workload, m.stream, m.metric)
            require(key not in keys and target not in targets, "duplicate measurement")
            keys.add(key)
            targets.add(target)
            require(m.workload in inventory, "foreign workload")
            require(m.metric in _KINDS and m.cost.kind == _KINDS[m.metric], "wrong metric kind")
            require((m.stream is not None) == (m.metric in _PER_STREAM), "wrong metric scope")
            require(m.stream is None or m.stream in inventory[m.workload], "foreign stream")
            control = plan.base == plan.head or plan.build_a == plan.build_b
            cost = replace(m.cost, control=True) if control else m.cost
            requests[key] = Request(m.metric, cost, m.marked, m.fixed_work)
        result[name] = Group(requests, sample.seconds, (), sample.validated)
    require(result.keys() == samples.keys(), "unexpected sample")
    seen: set[str] = set()
    ids: set[str] = set()
    originals: dict[str, _Scenario] = {}
    for root, current in runs:
        require(current == replace(plan, run_id=current.run_id), "different comparison or profile")
        require(current.run_id not in ids, "duplicate run")
        ids.add(current.run_id)
        for attempt in completed_attempts(root, current):
            name = names[attempt.block]
            row = _round(attempt, samples[name], profile, seen, originals)
            group = result[name]
            result[name] = replace(group, history=(*group.history, row))
    return result

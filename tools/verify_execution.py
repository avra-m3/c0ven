"""Private observations from one saved engine log, metrics snapshot or verification event.

Keep visibility, load decisions and execution separate. None means unknown.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, cast

from engine.host import Card
from tools.check_devices import Device, Devices, Exchange, device_evidence
from tools.verify_metrics import Event, Gaps, Kind


@dataclass(frozen=True)
class Visible:
    """One native inventory in enumeration order, with private PCI identities and byte capacities."""

    source: str
    cards: tuple[Card, ...]


def inventory(source: str, cards: Sequence[Card]) -> Visible:
    """Copy a labelled native.cards() result. Visibility alone never binds an opened card to a PCI address."""
    return Visible(source, tuple(cards))


@dataclass(frozen=True)
class Load:
    """Native open line, opened count, experts per layer, prompt row limit and drafting bit."""

    line: int
    cards: int
    experts: int
    prompt_limit: int
    drafting: bool

    @property
    def drafter(self) -> Literal["off"] | None:
        """The core does not identify the enabled provider."""
        return None if self.drafting else "off"


@dataclass(frozen=True)
class Route:
    """Runtime selection at a log line. Cards are engine indices, None for a global exchange policy.

    Layer ranges are inclusive. A selection does not prove a kernel launch or transfer.
    """

    line: int
    cards: tuple[int, ...] | None
    kernel_target: Literal["spirv"] | None = None
    exchange: Exchange | None = None
    layers: tuple[int, int] | None = None


@dataclass(frozen=True)
class Placement:
    """KV page counts and cached experts per layer: range, floor and mean printed to tenths."""

    line: int
    backed: int
    in_use: int
    minimum: int
    maximum: int
    floor: int
    mean: float


@dataclass(frozen=True)
class FitCard:
    """Visible card at a fit report line. A label is not a unique identity."""

    line: int
    label: str
    device: Device


@dataclass(frozen=True)
class Backing:
    """Core fit column at a log line, with the reported units."""

    line: int
    kind: str
    value: str


@dataclass(frozen=True)
class ServerLog:
    """Source label and ordered observations with one-based lines. Multiple loads stay separate."""

    source: str
    loads: tuple[Load, ...]
    visible: tuple[FitCard, ...]
    routes: tuple[Route, ...]
    placements: tuple[Placement, ...]
    backing: tuple[Backing, ...]


_OPEN = re.compile(
    r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} engine\.native core open: (\d{1,5}) card\(s\), "
    r"(\d{1,10}) experts per layer, prompt chunk (\d{1,10}), drafting ([01]), images up to \d+ tokens, "
    r"swaps [01], \d+\.\d s"
)
_PLACEMENT = re.compile(
    r"engine: [^:]+: KV pages (\d{1,10}) backed, (\d{1,10}) in use"
    r"(?:; resident ring \d+ of \d+ pages, \d+ wanted)?; experts cached a layer (\d{1,10}\.\d) "
    r"\((\d{1,10})-(\d{1,10}), at least (\d{1,10})\); \d+ blocks spare"
)
_SPIRV = re.compile(
    r"engine: card (\d{1,5})(?:: ENGINE_KERNEL_TARGET=spirv, its kernels are compiled at load|"
    r" \(.+, IP [^)]+\): no kernels are built for this chip, which is untested; "
    r"its kernels are compiled from SPIR-V at load)"
)
_GROUP = re.compile(r"g(\d)\[(\d(?:,\d)?)\] layers (\d{1,5})-(\d{1,5})(?: \((p2p|host)\))?")


def _routes(line: int, text: str) -> list[Route]:
    if match := _SPIRV.fullmatch(text):
        return [Route(line, (int(match[1]),), kernel_target="spirv")]
    if text == "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory":
        return [Route(line, None, exchange="host-staged")]
    if re.fullmatch(r"engine: no peer access between cards 0 and 1 \(.+\); exchanges go through host memory", text):
        return [Route(line, (0, 1), exchange="host-staged")]
    header = re.fullmatch(r"engine: ([2-8]) cards in ([2-8]) groups: (.+)", text)
    if not header:
        return []
    routes: list[Route] = []
    seen: list[int] = []
    next_layer = 0
    # plan_groups assigns sorted pairs and sorted singles independently, in the chosen width order.
    previous = {1: -1, 2: -1}
    for i, group in enumerate(header[3].split(", ")):
        match = _GROUP.fullmatch(group)
        if not match or int(match[1]) != i or int(match[3]) != next_layer or int(match[4]) < next_layer:
            return []
        next_layer = int(match[4]) + 1
        cards = tuple(map(int, match[2].split(",")))
        if (len(cards) == 2) != bool(match[5]) or cards[0] > cards[-1] or cards[0] <= previous[len(cards)]:
            return []
        previous[len(cards)] = cards[0]
        seen.extend(cards)
        mode: Exchange | None = None
        if match[5]:
            mode = "peer" if match[5] == "p2p" else "host-staged"
        routes.append(Route(line, cards, exchange=mode, layers=(int(match[3]), int(match[4]))))
    if len(routes) != int(header[2]) or sorted(seen) != list(range(int(header[1]))):
        return []
    return routes


def server_log(source: str, text: str) -> ServerLog:
    """Read labelled server log text. Ignore unrelated or incomplete lines, including command echoes."""
    loads: list[Load] = []
    visible: list[FitCard] = []
    routes: list[Route] = []
    placements: list[Placement] = []
    backing: list[Backing] = []
    for line, row in enumerate(text.splitlines(), 1):
        if match := _OPEN.fullmatch(row):
            loads.append(Load(line, int(match[1]), int(match[2]), int(match[3]), match[4] == "1"))
        elif match := re.fullmatch(r"engine: +card (\d{1,5}) +(.+,IP_.+)", row):
            cards = device_evidence({f"fit_card{match[1]}": match[2]}).observed
            if cards:
                visible.append(FitCard(line, match[2].partition(",")[0], replace(cards[0], usable_gib=None)))
        elif match := _PLACEMENT.fullmatch(row):
            backed, used = int(match[1]), int(match[2])
            mean = float(match[3])
            low, high, floor = map(int, match.groups()[3:])
            # A nonconstant layer count can still round to either endpoint.
            if used <= backed and floor <= low <= mean <= high:
                placements.append(Placement(line, backed, used, low, high, floor, mean))
        elif match := re.fullmatch(r"engine: +(reserved huge pages|n-gram table) +\S+ / \S+ / (\S+)", row):
            if match[2] != "-":
                backing.append(Backing(line, match[1], match[2]))
        else:
            routes.extend(_routes(line, row))
    return ServerLog(source, tuple(loads), tuple(visible), tuple(routes), tuple(placements), tuple(backing))


def _object(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value) if isinstance(value, dict) else {}


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _core(value: object) -> str | None:
    # fit.info: host / plan / core. The middle column can differ even after a successful open.
    parts = value.split("/") if isinstance(value, str) else []
    return parts[2] if len(parts) == 3 and parts[2] not in ("", "-") else None


@dataclass(frozen=True)
class Runtime:
    """One labelled /metrics snapshot with the engine PID. Fit cards are visible; opened_count is independent.

    Experts per layer: at load, last plan mean and guaranteed floor. Backing retains the core's units.
    Cached tokens, prompt pieces read as windows and major faults are cumulative across requests.
    """

    source: str
    pid: int | None
    devices: Devices
    loaded_experts: int | None
    experts_cached: int | None
    experts_floor: int | None
    huge_pages: str | None
    ngram: str | None
    cached_tokens: int | None
    window_pieces: int | None
    major_faults: int | None


def metrics(source: str, snapshot: Mapping[str, object]) -> Runtime:
    """Decode a labelled raw snapshot, preserving missing counters and excluding plan limits and requests."""
    engine = _object(snapshot.get("engine"))
    pid = engine.get("pid")
    if isinstance(pid, str) and re.fullmatch(r"[0-9]{1,10}", pid):
        pid = int(pid)
    devices = device_evidence(dict(engine))
    observed = devices.observed
    if observed is not None and not isinstance(engine.get("devices"), list):
        observed = tuple(replace(card, usable_gib=None) for card in observed)
    experts = engine.get("experts_cached")
    core = _object(snapshot.get("core"))
    return Runtime(
        source,
        pid if type(pid) is int and 0 < pid < 2**31 else None,
        replace(devices, observed=observed, requested=None, requested_count=None),
        int(experts) if isinstance(experts, str) and re.fullmatch(r"[0-9]{1,10}", experts) else _count(experts),
        _count(core.get("experts_cached")),
        _count(core.get("experts_floor")),
        _core(engine.get("fit_hugetlb")),
        _core(engine.get("fit_ngram")),
        _count(_object(snapshot.get("totals")).get("cached_tokens")),
        _count(core.get("window_pieces")),
        _count(core.get("major_faults")),
    )


def _counts(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, list):
        return None
    items = cast(list[object], value)
    return tuple(cast(list[int], items)) if all(_count(x) is not None for x in items) else None


@dataclass(frozen=True)
class Observation:
    """Source and private Event envelope, usage cache tokens, legacy source emission times and front-end receive-gap
    percentiles in ns.

    Scenario events carry ordered prompt piece sizes in rows, snapshots and process lifetime IDs.
    End events carry the load snapshot and native drafting bit. Fields outside their scope stay unknown.
    """

    source: str
    kind: Kind
    plan_id: str
    attempt: int
    block: int
    leg: int
    arm: str
    config: str
    scenario: str
    sequence: int
    utc: str
    monotonic_ns: int
    request_instance: str | None
    mode: str | None
    process_before: str | None = None
    process_after: str | None = None
    same_process: bool | None = None
    """False for conflicting identities, None without lifetime evidence. Equal PIDs alone do not suffice."""
    cached_tokens: int | None = None
    emissions_ns: tuple[int, ...] | None = None
    receive_gaps_ns: Gaps | None = None
    prompt_pieces: tuple[int, ...] | None = None
    snapshots: tuple[Runtime, ...] = ()
    drafting_enabled: bool | None = None
    actual_drafter: Literal["off", "mtp", "dflash"] | None = None


def _process(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _continuity(first: str | None, last: str | None, before: Runtime, after: Runtime) -> bool | None:
    if before.pid is not None and after.pid is not None and before.pid != after.pid:
        return False
    for identity, snapshot in ((first, before), (last, after)):
        # check._snapshot uses PID:start ticks. Other lifetime IDs are opaque.
        match = re.fullmatch(r"([0-9]{1,10}):[0-9]+", identity or "")
        if match and snapshot.pid is not None and int(match[1]) != snapshot.pid:
            return False
    return first == last if first and last else None


def _receive_gaps(value: object) -> Gaps | None:
    if not isinstance(value, dict):
        return None
    row = cast(dict[str, object], value)
    count = _count(row.get("count"))
    if count is None:
        return None
    names = ("p50_ns", "p95_ns", "p99_ns", "max_ns")
    raw = [row.get(name) for name in names]
    if count == 0:
        return Gaps(0, None, None, None, None) if all(item is None for item in raw) else None
    values = [_count(item) for item in raw]
    if any(item is None for item in values):
        return None
    p50, p95, p99, maximum = cast(list[int], values)
    if not p50 <= p95 <= p99 <= maximum:
        return None
    return Gaps(count, p50, p95, p99, maximum)


def observe(source: str, event: Event) -> Observation:
    """Read one event. Retain both snapshots for diagnosis; only same_process=True permits counter deltas."""
    result = Observation(
        source=source,
        kind=event.kind,
        plan_id=event.plan_id,
        attempt=event.attempt,
        block=event.block,
        leg=event.leg,
        arm=event.arm,
        config=event.config,
        scenario=event.scenario,
        sequence=event.sequence,
        utc=event.utc,
        monotonic_ns=event.monotonic_ns,
        request_instance=event.request_instance,
        mode=event.mode,
    )
    data = event.payload
    ref = f"{source}#{event.sequence}"
    if event.kind in ("request", "warm-up"):
        usage = _object(data.get("usage"))
        cached = _count(_object(usage.get("prompt_tokens_details")).get("cached_tokens"))
        prompt = _count(usage.get("prompt_tokens"))
        if cached is not None and prompt is not None and cached > prompt:
            cached = None
        times = _counts(data.get("emissions_ns"))
        if times is not None and (
            len(times) != _count(data.get("completion_tokens")) or any(a > b for a, b in pairwise(times))
        ):
            times = None
        gaps = _receive_gaps(data.get("receive_gaps_ns"))
        return replace(result, cached_tokens=cached, emissions_ns=times, receive_gaps_ns=gaps)
    if event.kind == "scenario_counters":
        pieces = _counts(data.get("prompt_pieces"))
        before = metrics(f"{ref}.before", _object(data.get("before")))
        after = metrics(f"{ref}.after", _object(data.get("after")))
        first = _process(data.get("process_before"))
        last = _process(data.get("process_after"))
        same = _continuity(first, last, before, after)
        if same is False or (pieces is not None and 0 in pieces):
            pieces = None
        return replace(
            result,
            prompt_pieces=pieces,
            snapshots=(before, after),
            process_before=first,
            process_after=last,
            same_process=same,
        )
    if event.kind == "end":
        enabled = data.get("drafting_enabled")
        provider = data.get("actual_drafter")
        actual: Literal["off", "mtp", "dflash"] | None = None
        if enabled is False and provider in (None, "off"):
            actual = "off"
        elif enabled is True and provider in ("mtp", "dflash"):
            actual = provider
        return replace(
            result,
            snapshots=(metrics(f"{ref}.end", data),),
            drafting_enabled=enabled if type(enabled) is bool else None,
            actual_drafter=actual,
        )
    return result

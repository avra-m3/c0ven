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
from tools.verify_metrics import Event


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
    """One log line's KV page counts and range of experts cached per layer, including the guaranteed floor."""

    line: int
    backed: int
    in_use: int
    minimum: int
    maximum: int
    floor: int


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
    r"(?:; resident ring \d+ of \d+ pages, \d+ wanted)?; experts cached a layer \d+\.\d "
    r"\((\d{1,10})-(\d{1,10}), at least (\d{1,10})\); \d+ blocks spare"
)
_SPIRV = re.compile(
    r"engine: card (\d{1,5})(?:: ENGINE_KERNEL_TARGET=spirv, its kernels are compiled at load|"
    r" \(.+, IP [^)]+\): no kernels are built for this chip, which is untested; "
    r"its kernels are compiled from SPIR-V at load)"
)
_GROUP = re.compile(r"g(\d{1,5})\[(\d{1,5}(?:,\d{1,5})*)\] layers (\d{1,5})-(\d{1,5})(?: \((p2p|host)\))?")


def _routes(line: int, text: str) -> list[Route]:
    if match := _SPIRV.fullmatch(text):
        return [Route(line, (int(match[1]),), kernel_target="spirv")]
    if text == "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory":
        return [Route(line, None, exchange="host-staged")]
    if re.fullmatch(r"engine: no peer access between cards 0 and 1 \(.+\); exchanges go through host memory", text):
        return [Route(line, (0, 1), exchange="host-staged")]
    header = re.fullmatch(r"engine: (\d{1,5}) cards in (\d{1,5}) groups: (.+)", text)
    if not header:
        return []
    routes: list[Route] = []
    seen: list[int] = []
    for i, group in enumerate(header[3].split(", ")):
        match = _GROUP.fullmatch(group)
        if not match or int(match[1]) != i or int(match[3]) > int(match[4]):
            return []
        cards = tuple(map(int, match[2].split(",")))
        if (len(cards) > 1) != bool(match[5]):
            return []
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
            backed, used, low, high, floor = map(int, match.groups())
            if floor <= low <= high:
                placements.append(Placement(line, backed, used, low, high, floor))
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
    """One labelled /metrics snapshot. Fit cards are visible; opened_count is independent.

    Experts per layer: at load, last plan mean and guaranteed floor. Backing retains the core's units.
    Cached tokens, prompt pieces read as windows and major faults are cumulative across requests.
    """

    source: str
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
    devices = device_evidence(dict(engine))
    observed = devices.observed
    if observed is not None and not isinstance(engine.get("devices"), list):
        observed = tuple(replace(card, usable_gib=None) for card in observed)
    experts = engine.get("experts_cached")
    core = _object(snapshot.get("core"))
    return Runtime(
        source,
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
    """Event source and sequence, request instance, usage cache tokens and source emission times in ns.

    Scenario events carry ordered prompt piece sizes in rows and before/after snapshots.
    End events carry the load snapshot and native drafting bit. Fields outside their scope stay unknown.
    """

    source: str
    sequence: int
    request_instance: str | None
    cached_tokens: int | None = None
    emissions_ns: tuple[int, ...] | None = None
    prompt_pieces: tuple[int, ...] | None = None
    snapshots: tuple[Runtime, ...] = ()
    drafting_enabled: bool | None = None
    actual_drafter: Literal["off", "mtp", "dflash"] | None = None


def observe(source: str, event: Event) -> Observation:
    """Read one event from a labelled stream. Ignore unsupported, incomplete or inconsistent samples."""
    result = Observation(source, event.sequence, event.request_instance)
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
        return replace(result, cached_tokens=cached, emissions_ns=times)
    if event.kind == "scenario_counters":
        pieces = _counts(data.get("prompt_pieces"))
        snapshots = tuple(metrics(f"{ref}.{phase}", _object(data.get(phase))) for phase in ("before", "after"))
        if pieces is not None and 0 in pieces:
            pieces = None
        return replace(result, prompt_pieces=pieces, snapshots=snapshots)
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

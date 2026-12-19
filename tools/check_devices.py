"""Read private device snapshots. Host probes, startup and metrics can see different devices."""

import json
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal, cast

from tools.check_evidence import Record, Source

type Exchange = Literal["peer", "host-staged"]


@dataclass(frozen=True)
class Device:
    """Visible ordinal, family and dotted IP, reported capacity, plan limit and free space in GiB,
    kernel target and executed path, and exchange mode. None means unknown.
    """

    ordinal: int | None = None
    family: str | None = None
    ip: str | None = None
    capacity_gib: float | None = None
    usable_gib: float | None = None
    free_gib: float | None = None
    kernel_target: str | None = None
    kernel_path: str | None = None
    exchange: Exchange | None = None


@dataclass(frozen=True)
class Devices:
    """One observation in source order. Requested ordinals refer to the visible set. Opened count is the
    engine's own count, independent of the observed rows. Versions and effective affinity are private strings.
    """

    observed: tuple[Device, ...] | None = None
    requested: tuple[int, ...] | Literal["auto"] | None = None
    requested_count: int | None = None
    opened_count: int | None = None
    driver_version: str | None = None
    runtime_version: str | None = None
    affinity_mask: str | None = None

    @property
    def observed_count(self) -> int | None:
        """Number of individual observations, or None without an inventory."""
        return len(self.observed) if self.observed is not None else None

    @property
    def runtime_fingerprinted(self) -> bool:
        """Whether the private runtime identity has a Level Zero API version and loader and driver hashes."""
        return bool(re.fullmatch(r"[0-9]+\.[0-9]+(?::[0-9a-f]{64}){2}", self.runtime_version or ""))

    @property
    def unreadable_rows(self) -> tuple[int, ...]:
        """Zero-based positions of device rows with no readable fields."""
        return tuple(i for i, card in enumerate(self.observed or ()) if card == Device())

    @property
    def missing(self) -> tuple[str, ...]:
        """Unknown fields by list position, including requested devices without a corresponding observation."""
        names = [f.name for f in fields(self) if getattr(self, f.name) is None]
        for i, card in enumerate(self.observed or ()):
            names.extend(f"observed[{i}].{f.name}" for f in fields(card) if getattr(card, f.name) is None)
        if self.requested_count is not None:
            names.extend(f"observed[{i}]" for i in range(len(self.observed or ()), self.requested_count))
        return tuple(names)


@dataclass(frozen=True)
class Snapshot:
    """Private file, phase, device evidence, read problem, counters, run settings and optional model filename."""

    file: Path
    phase: str
    devices: Devices
    problem: str | None = None
    core: Record | None = None
    slots: int | None = None
    context: int | None = None
    model: str | None = None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 65535 else None


def _gib(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value < 2**32:
        return float(value)
    return None


def _device(row: Record) -> Device:
    ip = _text(row.get("ip"))
    family = _text(row.get("family"))
    if not family and ip:
        if ip in ("20.1.0", "20.2.0"):
            family = "Xe2"
        elif ip in ("12.55.8", "12.56.5", "12.57.0"):
            family = "Xe-HPG"
    exchange = row.get("exchange")
    return Device(
        _count(row.get("ordinal")),
        family,
        ip,
        _gib(row.get("capacity_gib")),
        _gib(row.get("usable_gib")),
        _gib(row.get("free_gib")),
        _text(row.get("kernel_target")),
        _text(row.get("kernel_path")),
        exchange if exchange in ("peer", "host-staged") else None,
    )


def _fit(value: object) -> Record:
    # engine.fit writes host / plan / core. A visible card can be unused by the plan.
    match = re.fullmatch(
        r"[^,]+,([0-9]+(?:\.[0-9]+)?)GiB,IP_([0-9]+\.[0-9]+\.[0-9]+),[^/]+/"
        r"\s*(?:([0-9]+(?:\.[0-9]+)?)GiB|unused|-)\s*/\s*-",
        _text(value) or "",
    )
    if not match:
        return {}
    return {"capacity_gib": float(match[1]), "ip": match[2], "usable_gib": float(match[3]) if match[3] else None}


def _legacy(data: Record) -> tuple[Device, ...] | None:
    rows: dict[int, Record] = {}
    for key, value in data.items():
        if match := re.fullmatch(r"card([0-9]{1,5})_free_gib", key):
            if (free := _gib(value)) is not None:
                rows.setdefault(int(match[1]), {})["free_gib"] = free
        elif (match := re.fullmatch(r"fit_card([0-9]{1,5})", key)) and (fit := _fit(value)):
            rows.setdefault(int(match[1]), {}).update(fit)
    return tuple(_device(dict(rows[i], ordinal=i)) for i in sorted(rows)) if rows else None


def device_evidence(data: Record) -> Devices:
    """Decode one host or engine object. `devices` holds Device fields in observed order.
    `requested` is auto or an ordered JSON list. Invalid fields stay unknown; every list entry keeps its place.
    """
    selection = data.get("requested")
    requested: tuple[int, ...] | Literal["auto"] | None = "auto" if selection == "auto" else None
    if isinstance(selection, list) and all(_count(i) is not None for i in cast(list[object], selection)):
        requested = tuple(cast(list[int], selection))
    count = len(requested) if isinstance(requested, tuple) else _count(data.get("requested_count"))
    cards = data.get("cards")
    if isinstance(cards, str) and re.fullmatch("[0-9]{1,5}", cards):
        cards = int(cards)
    rows = data.get("devices")
    if isinstance(rows, list):
        observed = tuple(
            _device(cast(Record, row)) if isinstance(row, dict) else Device() for row in cast(list[object], rows)
        )
    else:
        observed = _legacy(data)
    return Devices(
        observed,
        requested,
        count,
        _count(cards),
        _text(data.get("driver_version")),
        _text(data.get("runtime_version")),
        _text(data.get("affinity_mask")),
    )


def _setting(value: object) -> int | None:
    if isinstance(value, str) and re.fullmatch("[0-9]{1,9}", value):
        value = int(value)
    return value if type(value) is int and 0 < value < 10**9 else None


def _startup(path: Path) -> Snapshot:
    data: Record = {}
    staged = False
    model = None
    with path.open(errors="replace") as log:
        for line in log:
            if "frontend.engine starting the engine:" in line and (arg := re.search(r" --model(?:=|\s+)(\S+)", line)):
                model = Path(arg[1]).name
            if line.startswith(("engine: no peer access between cards ", "engine: peer access disabled by ")) and (
                line.rstrip().endswith("; exchanges go through host memory")
            ):
                staged = True
            elif match := re.search(r"engine\.native core open: ([0-9]+) card\(s\),", line):
                data["cards"] = match[1]
            elif match := re.fullmatch(r"engine:\s+card ([0-9]+)\s+(.+,IP_.+)", line.rstrip()):
                data[f"fit_card{match[1]}"] = match[2]
    devices = device_evidence(data)
    if staged and devices.opened_count == devices.observed_count == 2 and devices.observed:
        devices = replace(devices, observed=tuple(replace(card, exchange="host-staged") for card in devices.observed))
    return Snapshot(path, "startup", devices, model=model)


def read_devices(source: Source) -> list[Snapshot]:
    """Read inventoried host, metrics and startup files once. Keep before and after separate.
    Bad JSON or shape gives a problem; file access errors propagate.
    """
    result: list[Snapshot] = []
    for path in source.files:
        if path.match("server-*.log"):
            result.append(_startup(path))
            continue
        if path.name != "host.json" and not path.match("metrics-*.json"):
            continue
        try:
            raw: object = json.loads(path.read_bytes())
        except ValueError:
            result.append(Snapshot(path, "file", Devices(), "invalid JSON"))
            continue
        data = cast(Record, raw) if isinstance(raw, dict) else {}
        phases = {k: data[k] for k in ("before", "after") if k in data}
        for phase, value in (phases or {"file": raw}).items():
            core = None
            if path.match("metrics-*.json") and isinstance(value, dict):
                counters = cast(Record, value).get("core")
                if isinstance(counters, dict):
                    core = cast(Record, counters)
                value = cast(Record, value).get("engine")
                if value is None and core is not None:
                    value = {}
            if isinstance(value, dict):
                row = cast(Record, value)
                if phases and path.name == "host.json":
                    metadata = ("requested", "requested_count", "driver_version", "runtime_version", "affinity_mask")
                    row = {k: data[k] for k in metadata if k in data} | row
                devices = device_evidence(row)
                problem = "unreadable device row" if devices.unreadable_rows else None
                result.append(
                    Snapshot(
                        path,
                        phase,
                        devices,
                        problem,
                        core,
                        _setting(row.get("slots")),
                        _setting(row.get("max_context")),
                    )
                )
            else:
                result.append(Snapshot(path, phase, Devices(), "unexpected shape"))
    return result

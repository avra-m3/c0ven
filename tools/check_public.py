"""Project private check evidence onto public fields. Never copy arbitrary keys or prose."""

import math
import re
from collections import Counter
from collections.abc import Iterable
from typing import get_args

from tools.check_coverage import Coverage, Status
from tools.check_devices import Device, Devices
from tools.check_evidence import Diagnostic, EvidenceProblem, OutcomeFailure, Record
from tools.check_metrics import Metrics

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

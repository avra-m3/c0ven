"""Paired image costs and instrumentation overhead definitions and comparisons.

Image cases pair a text-only request with the same request carrying an image, under default card-to-card
transfers and transfers staged through host memory, and separate first image encoding, repeated encoding and
cached prompt reuse. Overhead comparisons require identical binaries and report missing metrics as unknown rather
than zero.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

type Backing = Literal["default", "staged"]
type Kind = Literal["text", "multimodal"]
type Phase = Literal["cold-encode", "repeat-encode", "cache-hit"]
PHASES: tuple[Phase, ...] = ("cold-encode", "repeat-encode", "cache-hit")
BACKINGS: tuple[Backing, ...] = ("default", "staged")


@dataclass(frozen=True)
class ImageCase:
    """One paired image-cost definition. `paired` names the other side of the text/multimodal pair."""

    key: str
    backing: Backing
    kind: Kind
    phase: Phase
    image: str | None
    paired: str


def image_cases(images: Sequence[str] = ("img64", "img192")) -> tuple[ImageCase, ...]:
    """Paired case definitions for each image, backing and encode phase."""
    out: list[ImageCase] = []
    for image in images:
        for backing in BACKINGS:
            for phase in PHASES:
                text = f"{image}:{backing}:{phase}:text"
                picture = f"{image}:{backing}:{phase}:multimodal"
                out.append(ImageCase(text, backing, "text", phase, None, picture))
                out.append(ImageCase(picture, backing, "multimodal", phase, image, text))
    return tuple(out)


@dataclass(frozen=True)
class ImageSample:
    """Measured cost for one image case. None means unavailable, not zero.

    Transfer mode and phase are observed from the run, never copied from the case label. Encoder and load times
    stay separate.
    """

    key: str
    binary_sha256: str
    backing: Backing | None = None
    phase: Phase | None = None
    encoder_ns: int | None = None
    request_ns: int | None = None
    load_ns: int | None = None
    cached_tokens: int | None = None
    finish: str | None = None
    samples: int = 1


@dataclass(frozen=True)
class ImageComparison:
    """Text-only versus multimodal for one paired case that passed every check, with encoder and load time reported
    separately. backing and phase are the observed values, which matched the case."""

    key: str
    paired: str
    backing: Backing
    phase: Phase
    encoder_ns: int | None
    request_delta_ns: int | None
    load_delta_ns: int | None
    cached_tokens: int | None


@dataclass(frozen=True)
class ImageMatrix:
    """Comparisons for pairs that passed, and every problem that blocked a pair, each prefixed by its case key.

    A blocked pair has no comparison, so it shows neither its labels nor a time difference.
    """

    comparisons: tuple[ImageComparison, ...]
    issues: tuple[str, ...]


def _difference(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a - b


def _hash(value: str | None) -> bool:
    return bool(value and re.fullmatch(r"[0-9a-f]{64}", value))


def compare_image_matrix(
    cases: Sequence[ImageCase],
    samples: Sequence[ImageSample],
    *,
    binary_sha256: str | None = None,
) -> ImageMatrix:
    """Pair text-only and multimodal samples by case key.

    Reject missing partners, duplicate samples, mixed binaries and any unobserved or mismatched transfer mode, phase
    or cache use. The engine reports no encode phase or encoder time, so only a cache hit, seen from cached tokens,
    can be observed live; first and repeated encoding pairs stay blocked until something observes their phase.
    """
    by_key: dict[str, ImageSample] = {}
    issues: list[str] = []
    for sample in samples:
        if sample.key in by_key:
            issues.append(f"{sample.key}: duplicate sample")
        else:
            by_key[sample.key] = sample
    if binary_sha256 is not None and not _hash(binary_sha256):
        issues.append("invalid binary hash")
    for sample in samples:
        if not _hash(sample.binary_sha256):
            issues.append(f"{sample.key}: missing or invalid binary hash")
        if sample.samples < 1:
            issues.append(f"{sample.key}: invalid sample count")
    valid_binaries = {sample.binary_sha256 for sample in samples if _hash(sample.binary_sha256)}
    if binary_sha256 is not None and _hash(binary_sha256):
        valid_binaries.add(binary_sha256)
    if len(valid_binaries) > 1:
        issues.append("different binaries in one image comparison")
    known = {case.key: case for case in cases}
    for key in sorted(by_key.keys() - known.keys()):
        issues.append(f"{key}: unknown case")
    comparisons: list[ImageComparison] = []
    seen: set[str] = set()
    for case in cases:
        if case.kind != "text" or case.key in seen:
            continue
        seen.add(case.key)
        partner = known.get(case.paired)
        if partner is None:
            issues.append(f"{case.key}: missing paired case definition")
            continue
        left, right = by_key.get(case.key), by_key.get(partner.key)
        if left is None or right is None:
            issues.append(f"{case.key}: missing paired sample")
            continue
        local: list[str] = []
        if not _hash(left.binary_sha256) or not _hash(right.binary_sha256):
            local.append("missing or invalid binary hash")
        elif left.binary_sha256 != right.binary_sha256:
            local.append("different binaries")
        if partner.kind != "multimodal" or partner.backing != case.backing or partner.phase != case.phase:
            local.append("mismatched pair definition")
        for name, sample in (("text", left), ("multimodal", right)):
            if sample.backing is None:
                local.append(f"{name}: backing not observed")
            elif sample.backing != case.backing:
                local.append(f"{name}: observed backing {sample.backing!r} differs from case {case.backing!r}")
            if sample.phase is None:
                local.append(f"{name}: phase not observed")
            elif sample.phase != case.phase:
                local.append(f"{name}: observed phase {sample.phase!r} differs from case {case.phase!r}")
        if left.samples != right.samples:
            local.append(f"sample counts differ ({left.samples} != {right.samples})")
        for name, sample in (("text", left), ("multimodal", right)):
            if sample.cached_tokens is None:
                local.append(f"{name}: cache use unknown")
            elif partner.phase == "cache-hit":
                if sample.cached_tokens <= 0:
                    local.append(f"{name}: cache hit reported no cached tokens")
            elif sample.cached_tokens != 0:
                local.append(f"{name}: {partner.phase} reported cached tokens")
        if right.encoder_ns is not None:
            if partner.phase == "cache-hit" and right.encoder_ns != 0:
                local.append("cache hit ran the encoder")
            if partner.phase != "cache-hit" and right.encoder_ns <= 0:
                local.append(f"{partner.phase} reported no encoder time")
        if right.finish is not None and right.finish not in ("stop", "length", "tool_calls"):
            local.append(f"unexpected finish {right.finish!r}")
        if left.encoder_ns is not None:
            local.append("text-only sample reported encoder time")
        if local:
            issues.extend(f"{case.key}: {reason}" for reason in local)
            continue
        if right.backing is None or right.phase is None:  # unreachable: both are checked above
            continue
        comparisons.append(
            ImageComparison(
                case.key,
                partner.key,
                right.backing,
                right.phase,
                right.encoder_ns,
                _difference(right.request_ns, left.request_ns),
                _difference(right.load_ns, left.load_ns),
                right.cached_tokens,
            )
        )
    return ImageMatrix(tuple(comparisons), tuple(issues))


@dataclass(frozen=True)
class OverheadSample:
    """Timings from one binary with instrumentation collection enabled or disabled, by metric name in ns."""

    name: str
    binary_sha256: str
    collection: bool
    metrics: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class OverheadDelta:
    """Median and range for each side and percent change from off to on; None where data is missing."""

    metric: str
    off_median: float | None
    on_median: float | None
    off_range: tuple[int, int] | None
    on_range: tuple[int, int] | None
    change_percent: float | None


@dataclass(frozen=True)
class InstrumentationComparison:
    """One identical-binary comparison, with issues that make it invalid."""

    name: str
    same_binary: bool
    deltas: tuple[OverheadDelta, ...]
    issues: tuple[str, ...]


def _summary(values: Sequence[int]) -> tuple[float | None, tuple[int, int] | None]:
    if not values:
        return None, None
    return statistics.median(values), (min(values), max(values))


def compare_instrumentation(off: OverheadSample, on: OverheadSample) -> InstrumentationComparison:
    """Compare collection disabled with enabled. Reject different workloads, binaries or collection states."""
    issues: list[str] = []
    valid_off, valid_on = _hash(off.binary_sha256), _hash(on.binary_sha256)
    same = valid_off and valid_on and off.binary_sha256 == on.binary_sha256
    if not valid_off or not valid_on:
        issues.append("missing or invalid binary hash")
    elif not same:
        issues.append("different binaries")
    if off.name != on.name:
        issues.append("different workloads")
    if off.collection:
        issues.append("off sample has collection enabled")
    if not on.collection:
        issues.append("on sample has collection disabled")
    metrics = sorted(set(off.metrics) | set(on.metrics))
    deltas: list[OverheadDelta] = []
    for metric in metrics:
        a = off.metrics.get(metric, ())
        b = on.metrics.get(metric, ())
        if not a or not b:
            issues.append(f"{metric}: missing samples")
            deltas.append(OverheadDelta(metric, None, None, None, None, None))
            continue
        if len(a) != len(b):
            issues.append(f"{metric}: sample counts differ ({len(a)} != {len(b)})")
            am, ar = _summary(a)
            bm, br = _summary(b)
            deltas.append(OverheadDelta(metric, am, bm, ar, br, None))
            continue
        am, ar = _summary(a)
        bm, br = _summary(b)
        change = 100 * (bm / am - 1) if am not in (None, 0) and bm is not None else None
        deltas.append(OverheadDelta(metric, am, bm, ar, br, change))
    return InstrumentationComparison(off.name, same, tuple(deltas), tuple(issues))

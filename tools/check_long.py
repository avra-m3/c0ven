"""Validate independent long-position references and judge engine dumps against them.

The reference set is `reference/long/long-set.jsonl`; each family has one C0KLDUMP file holding top-1024
log-probabilities at the selected windows. The engine produces dumps in the same format, uninterrupted and after a
checkpoint restore. This module checks the files, derives acceptance bars from a main dump and judges a candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, cast

MAGIC = b"C0KLDUMP"
K = 1024
CONTINUATION = 1024
PREFIXES = (4096, 32768, 131072)
FAMILIES = ("flash-next", "qwen4")
VERSIONS = {"flash-next": 1, "qwen4": 2}
REVISIONS = {"flash-next": "", "qwen4": "849378c8db0d4537b7c6731738147378729d8920"}
FILES = {"flash-next": "flash-next-long-bf16.bin", "qwen4": "qwen4-long-bf16.bin"}


class ReferenceError(ValueError):
    """The reference set or dump is missing, malformed or does not cover the requested family."""


@dataclass(frozen=True)
class Row:
    id: str
    family: str
    source: str
    prefix_len: int
    tokens: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Position:
    target: int
    logp: float
    ids: tuple[int, ...]
    lps: tuple[float, ...]


@dataclass(frozen=True)
class Segment:
    first: int
    n: int
    positions: tuple[Position, ...]


@dataclass(frozen=True)
class Dump:
    family: str
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class Bars:
    family: str
    quantization: str
    stable_margin: float
    near_tie_count: int
    max_near_kl: float
    min_near_top1: float
    reference_sha256: str
    set_sha256: str
    main_sha256: str


@dataclass(frozen=True)
class Result:
    passed: bool
    stable_positions: int
    stable_mismatches: int
    near_positions: int
    near_mean_kl: float
    near_top1: float
    errors: tuple[str, ...]


def expected_windows(prefix_len: int) -> tuple[tuple[int, int], ...]:
    """The windows named by the long-reference recipe, in the order the dump stores them."""
    if prefix_len < 4096 or prefix_len > 262144 - CONTINUATION:
        raise ReferenceError(f"prefix length {prefix_len} leaves no room in the 262,144-token context")
    windows: list[tuple[int, int]] = [(prefix_len - 256, 256)]
    if prefix_len != PREFIXES[0]:
        boundary = ((prefix_len - 1) // 16384) * 16384
        if boundary > 0:
            windows.append((boundary - 128, 256))
    windows += [(prefix_len, 256), (prefix_len + 384, 256), (prefix_len + 768, 255)]
    if any(first < 0 or n < 1 or first + n > prefix_len + CONTINUATION - 1 for first, n in windows):
        raise ReferenceError(f"prefix length {prefix_len}: a window lies outside the row")
    return tuple(windows)


def _int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ReferenceError(f"{name}: expected an integer")
    return value


def _row(value: object, position: int) -> Row:
    if not isinstance(value, dict):
        raise ReferenceError(f"row {position}: expected an object")
    row = cast(dict[str, object], value)
    for key in ("id", "family", "source", "prefix_len", "tokens", "windows"):
        if key not in row:
            raise ReferenceError(f"row {position}: missing {key}")
    identifier, family, source = row["id"], row["family"], row["source"]
    if not isinstance(identifier, str) or not identifier.strip() or identifier != identifier.strip():
        raise ReferenceError(f"row {position}: invalid id")
    if not isinstance(family, str) or family not in FAMILIES:
        raise ReferenceError(f"{identifier}: unknown family {family!r}")
    if not isinstance(source, str) or not source.strip():
        raise ReferenceError(f"{identifier}: empty source")
    prefix_len = _int(row["prefix_len"], f"{identifier}: prefix_len")
    tokens = row["tokens"]
    if not isinstance(tokens, list):
        raise ReferenceError(f"{identifier}: tokens must be an array")
    token_ids = tuple(_int(t, f"{identifier}: token") for t in cast(list[object], tokens))
    if len(token_ids) != prefix_len + CONTINUATION or any(t < 0 for t in token_ids):
        raise ReferenceError(f"{identifier}: expected {prefix_len + CONTINUATION} nonnegative token ids")
    windows = row["windows"]
    if not isinstance(windows, list):
        raise ReferenceError(f"{identifier}: windows must be an array")
    parsed: list[tuple[int, int]] = []
    for window in cast(list[object], windows):
        if not isinstance(window, list):
            raise ReferenceError(f"{identifier}: a window is [first, n]")
        pair = cast(list[object], window)
        if len(pair) != 2:
            raise ReferenceError(f"{identifier}: a window is [first, n]")
        first = _int(pair[0], f"{identifier}: window first")
        n = _int(pair[1], f"{identifier}: window n")
        if first < 0 or n < 1 or first + n > len(token_ids) - 1:
            raise ReferenceError(f"{identifier}: window {first}+{n} has no target token")
        parsed.append((first, n))
    expected = expected_windows(prefix_len)
    if len(set(parsed)) != len(parsed) or set(parsed) != set(expected):
        raise ReferenceError(f"{identifier}: windows do not match the long-reference recipe")
    return Row(identifier, family, source, prefix_len, token_ids, tuple(parsed))


def read_set(path: Path) -> list[Row]:
    """Read and validate the whole long set, including the five prefixes for each family."""
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except OSError as exc:
        raise ReferenceError(f"{path}: {exc}") from exc
    rows = [_row(json.loads(line), i) for i, line in enumerate(lines)]
    if not rows:
        raise ReferenceError(f"{path}: empty set")
    ids = [row.id for row in rows]
    if len(set(ids)) != len(ids):
        raise ReferenceError(f"{path}: duplicate row id")
    for family in FAMILIES:
        selected = [row for row in rows if row.family == family]
        by_len = {row.prefix_len: row for row in selected}
        if len(selected) != 5 or any(n not in by_len for n in PREFIXES):
            raise ReferenceError(f"{family}: expected the 4k, 32k, 131k and two full prefixes")
        partial = [by_len[n] for n in PREFIXES]
        full = [row for row in selected if row.prefix_len not in PREFIXES]
        if len(full) != 2 or len({row.source for row in full}) != 2:
            raise ReferenceError(f"{family}: expected the two full prompts")
        matched = [
            row
            for row in full
            if all(row.tokens[: part.prefix_len] == part.tokens[: part.prefix_len] for part in partial)
        ]
        if len(matched) != 1:
            raise ReferenceError(f"{family}: partial prefixes do not extend one full prompt")
        longest = matched[0]
        if any(row.prefix_len > longest.prefix_len for row in partial):
            raise ReferenceError(f"{family}: partial prefix is longer than its full prompt")
    return rows


def _positions(data: bytes, offset: int, count: int, where: str) -> tuple[tuple[Position, ...], int]:
    positions: list[Position] = []
    for index in range(count):
        if offset + 8 + K * 8 > len(data):
            raise ReferenceError(f"{where}: truncated position {index}")
        target, logp = struct.unpack_from("<if", data, offset)
        offset += 8
        ids = struct.unpack_from(f"<{K}i", data, offset)
        offset += K * 4
        lps = struct.unpack_from(f"<{K}f", data, offset)
        offset += K * 4
        if target < 0 or not math.isfinite(logp):
            raise ReferenceError(f"{where}: invalid target or log-probability")
        if any(not math.isfinite(v) or v > 0 for v in lps) or any(i < 0 for i in ids) or len(set(ids)) != K:
            raise ReferenceError(f"{where}: invalid top-1024 values")
        for j in range(1, K):
            if lps[j] > lps[j - 1] or (lps[j] == lps[j - 1] and ids[j] <= ids[j - 1]):
                raise ReferenceError(f"{where}: top-1024 values are not ordered")
        if target in ids:
            at = ids.index(target)
            if abs(lps[at] - logp) > 1e-5:
                raise ReferenceError(f"{where}: target log-probability disagrees with its top-1024 entry")
        positions.append(Position(target, logp, ids, lps))
    return tuple(positions), offset


def read_dump(path: Path, family: str) -> Dump:
    """Read and validate one C0KLDUMP file for the requested family."""
    if family not in FAMILIES:
        raise ReferenceError(f"unknown family {family!r}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ReferenceError(f"{path}: {exc}") from exc
    if len(data) < 24 or data[:8] != MAGIC:
        raise ReferenceError(f"{path}: not a C0KLDUMP file")
    version, segments, k = struct.unpack_from("<III", data, 8)
    if version != VERSIONS[family] or k != K or segments == 0:
        raise ReferenceError(f"{path}: expected version {VERSIONS[family]} with K={K}")
    offset = 20
    revision = REVISIONS[family]
    if version == 2:
        if len(data) < offset + len(revision):
            raise ReferenceError(f"{path}: missing checkpoint revision")
        found = data[offset : offset + len(revision)].decode("ascii", errors="replace")
        if found != revision:
            raise ReferenceError(f"{path}: wrong checkpoint revision {found!r}")
        offset += len(revision)
    out: list[Segment] = []
    for index in range(segments):
        if offset + 8 > len(data):
            raise ReferenceError(f"{path}: truncated segment {index}")
        first, n = struct.unpack_from("<II", data, offset)
        offset += 8
        if n == 0:
            raise ReferenceError(f"{path}: empty segment {index}")
        positions, offset = _positions(data, offset, n, f"{path}: segment {index}")
        out.append(Segment(first, n, positions))
    if offset != len(data):
        raise ReferenceError(f"{path}: trailing bytes")
    return Dump(family, tuple(out))


def _rows(rows: list[Row], family: str) -> list[Row]:
    selected = [row for row in rows if row.family == family]
    if not selected:
        raise ReferenceError(f"no rows for {family}")
    return selected


def bind(dump: Dump, rows: list[Row], family: str, *, greedy_targets: bool) -> None:
    selected = _rows(rows, family)
    expected = [(row, window) for row in selected for window in row.windows]
    if len(dump.segments) != len(expected):
        raise ReferenceError(f"{family}: dump has {len(dump.segments)} segments, set has {len(expected)} windows")
    for index, ((row, (first, n)), segment) in enumerate(zip(expected, dump.segments, strict=True)):
        if segment.first != first or segment.n != n:
            raise ReferenceError(f"{family}: segment {index} does not match {row.id} window {first}+{n}")
        for j, position in enumerate(segment.positions):
            p = first + j
            if p + 1 >= len(row.tokens) or position.target != row.tokens[p + 1]:
                raise ReferenceError(f"{row.id} position {p}: target token differs from the set")
            if greedy_targets and p >= row.prefix_len - 1 and position.ids[0] != position.target:
                raise ReferenceError(f"{row.id} position {p}: greedy continuation is not the reference top token")


def load_reference(root: Path, family: str) -> tuple[list[Row], Dump, str, str]:
    """Return rows, reference dump and SHA-256 values for the set and dump. Missing files raise ReferenceError."""
    set_path = root / "long-set.jsonl"
    dump_path = root / FILES[family]
    for path in (set_path, dump_path):
        if not path.is_file():
            raise ReferenceError(f"missing long-position reference: {path}")
    rows = read_set(set_path)
    dump = read_dump(dump_path, family)
    bind(dump, rows, family, greedy_targets=True)
    return (
        rows,
        dump,
        hashlib.sha256(set_path.read_bytes()).hexdigest(),
        hashlib.sha256(dump_path.read_bytes()).hexdigest(),
    )


def _kl(ref: Position, test: Position) -> float:
    q = dict(zip(test.ids, test.lps, strict=True))
    total = 0.0
    mass = 0.0
    for token, logp in zip(ref.ids, ref.lps, strict=True):
        lb = logp
        lq = q.get(token, test.lps[-1])
        p = math.exp(lb)
        mass += p
        total += p * (lb - lq)
    rest_p = 1 - mass
    rest_q = max(1 - sum(math.exp(v) for v in test.lps), 1e-12)
    if rest_p > 1e-12:
        total += rest_p * math.log(rest_p / rest_q)
    return max(total, 0.0)


def _metrics(reference: Dump, candidate: Dump) -> list[tuple[float, bool, float]]:
    if len(reference.segments) != len(candidate.segments):
        raise ReferenceError("candidate dump has a different segment count")
    out: list[tuple[float, bool, float]] = []
    for index, (rseg, cseg) in enumerate(zip(reference.segments, candidate.segments, strict=True)):
        if rseg.first != cseg.first or rseg.n != cseg.n:
            raise ReferenceError(f"candidate segment {index} does not match the reference window")
        for r, c in zip(rseg.positions, cseg.positions, strict=True):
            margin = r.lps[0] - r.lps[1] if len(r.lps) > 1 else math.inf
            out.append((margin, r.ids[0] == c.ids[0], _kl(r, c)))
    return out


def calibrate(
    rows: list[Row],
    reference: Dump,
    main: Dump,
    *,
    family: str,
    quantization: str,
    reference_sha256: str,
    set_sha256: str,
    main_sha256: str,
) -> Bars:
    """Derive bars from main's dump alone. Stable positions are those above every main top-1 mismatch margin."""
    bind(reference, rows, family, greedy_targets=True)
    bind(main, rows, family, greedy_targets=False)
    values = _metrics(reference, main)
    mismatches = [margin for margin, match, _ in values if not match]
    stable_margin = max(mismatches) if mismatches else 0.0
    near = [(match, kl) for margin, match, kl in values if margin <= stable_margin]
    if near:
        kls = [kl for _, kl in near]
        mean_kl = fmean(kls)
        se_kl = stdev(kls) / math.sqrt(len(kls)) if len(kls) > 1 else 0.0
        top1 = sum(match for match, _ in near) / len(near)
        se_top1 = math.sqrt(top1 * (1 - top1) / len(near))
        max_near_kl = mean_kl + 3 * se_kl
        min_near_top1 = max(0.0, top1 - 3 * se_top1)
    else:
        max_near_kl = 0.0
        min_near_top1 = 1.0
    return Bars(
        family,
        quantization,
        stable_margin,
        len(near),
        max_near_kl,
        min_near_top1,
        reference_sha256,
        set_sha256,
        main_sha256,
    )


def evaluate(
    rows: list[Row],
    reference: Dump,
    candidate: Dump,
    bars: Bars,
    *,
    family: str,
    set_sha256: str,
    reference_sha256: str,
) -> Result:
    """Judge one candidate dump against the reference and calibrated bars."""
    if bars.family != family:
        raise ReferenceError(f"bars are for {bars.family}, not {family}")
    if bars.set_sha256 != set_sha256:
        raise ReferenceError("bars were calibrated for a different long set")
    if bars.reference_sha256 != reference_sha256:
        raise ReferenceError("bars were calibrated for a different reference dump")
    bind(reference, rows, family, greedy_targets=True)
    bind(candidate, rows, family, greedy_targets=False)
    values = _metrics(reference, candidate)
    stable = [(margin, match) for margin, match, _ in values if margin > bars.stable_margin]
    near = [(match, kl) for margin, match, kl in values if margin <= bars.stable_margin]
    if bars.near_tie_count != len(near):
        raise ReferenceError(f"bars expect {bars.near_tie_count} near-tie positions, reference has {len(near)}")
    mismatches = sum(not match for _, match in stable)
    near_kl = fmean(kl for _, kl in near) if near else 0.0
    near_top1 = sum(match for match, _ in near) / len(near) if near else 1.0
    errors: list[str] = []
    if mismatches:
        errors.append(f"{mismatches} stable position(s) changed their top token")
    if near and near_kl > bars.max_near_kl:
        errors.append(f"near-tie mean KL {near_kl:.6f} exceeds {bars.max_near_kl:.6f}")
    if near and near_top1 < bars.min_near_top1:
        errors.append(f"near-tie top-1 {near_top1:.4f} is below {bars.min_near_top1:.4f}")
    return Result(not errors, len(stable), mismatches, len(near), near_kl, near_top1, tuple(errors))


_HEX = re.compile("[0-9a-f]{64}")


def _bars(row: dict[str, Any]) -> Bars:
    keys = (
        "family",
        "quantization",
        "stable_margin",
        "near_tie_count",
        "max_near_kl",
        "min_near_top1",
        "reference_sha256",
        "set_sha256",
        "main_sha256",
    )
    try:
        values = {key: row[key] for key in keys}
    except KeyError as exc:
        raise ReferenceError(f"invalid bars: missing {exc}") from exc
    family, quantization = values["family"], values["quantization"]
    if not isinstance(family, str) or family not in FAMILIES:
        raise ReferenceError(f"invalid bars family: {family!r}")
    if not isinstance(quantization, str) or not quantization.strip():
        raise ReferenceError("invalid bars quantization")
    for name in ("stable_margin", "max_near_kl", "min_near_top1"):
        value = values[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ReferenceError(f"invalid bars {name}")
    if values["stable_margin"] < 0 or values["max_near_kl"] < 0 or not 0 <= values["min_near_top1"] <= 1:
        raise ReferenceError("bars values are out of range")
    near_tie_count = values["near_tie_count"]
    if type(near_tie_count) is not int or near_tie_count < 0:
        raise ReferenceError("invalid bars near_tie_count")
    for name in ("reference_sha256", "set_sha256", "main_sha256"):
        value = values[name]
        if not isinstance(value, str) or not _HEX.fullmatch(value):
            raise ReferenceError(f"invalid bars {name}")
    return Bars(
        family,
        quantization,
        float(values["stable_margin"]),
        near_tie_count,
        float(values["max_near_kl"]),
        float(values["min_near_top1"]),
        cast(str, values["reference_sha256"]),
        cast(str, values["set_sha256"]),
        cast(str, values["main_sha256"]),
    )


def read_bars(path: Path) -> dict[str, Bars]:
    """Read the calibrated bars keyed by `family:quantization`."""
    try:
        loaded = cast(object, json.loads(path.read_text()))
    except (OSError, ValueError) as exc:
        raise ReferenceError(f"{path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ReferenceError(f"{path}: expected an object with a bars array")
    data = cast(dict[str, object], loaded)
    entries = data.get("bars")
    if not isinstance(entries, list):
        raise ReferenceError(f"{path}: expected an object with a bars array")
    out: dict[str, Bars] = {}
    for item in cast(list[object], entries):
        if not isinstance(item, dict):
            raise ReferenceError(f"{path}: invalid bar")
        bars = _bars(cast(dict[str, Any], item))
        key = f"{bars.family}:{bars.quantization}"
        if key in out:
            raise ReferenceError(f"{path}: duplicate bars for {key}")
        out[key] = bars
    return out


def write_bars(path: Path, bars: list[Bars]) -> None:
    """Write calibrated bars in a stable JSON form."""
    data = {
        "version": 1,
        "bars": [
            {
                "family": bar.family,
                "quantization": bar.quantization,
                "stable_margin": bar.stable_margin,
                "near_tie_count": bar.near_tie_count,
                "max_near_kl": bar.max_near_kl,
                "min_near_top1": bar.min_near_top1,
                "reference_sha256": bar.reference_sha256,
                "set_sha256": bar.set_sha256,
                "main_sha256": bar.main_sha256,
            }
            for bar in bars
        ],
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="validate a long-reference set and dump")
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--profile", choices=FAMILIES, required=True)
    cal = sub.add_parser("calibrate", help="derive bars from a main dump")
    cal.add_argument("--root", type=Path, required=True)
    cal.add_argument("--profile", choices=FAMILIES, required=True)
    cal.add_argument("--quantization", required=True)
    cal.add_argument("--main", type=Path, required=True)
    cal.add_argument("--out", type=Path, required=True)
    judge = sub.add_parser("evaluate", help="judge a candidate dump against the bars")
    judge.add_argument("--root", type=Path, required=True)
    judge.add_argument("--profile", choices=FAMILIES, required=True)
    judge.add_argument("--quantization", required=True)
    judge.add_argument("--candidate", type=Path, required=True)
    judge.add_argument("--bars", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows, reference, set_sha, reference_sha = load_reference(args.root, args.profile)
        if args.command == "verify":
            print(f"{args.profile}: {len(reference.segments)} windows, set {set_sha}, dump {reference_sha}")
            return 0
        if args.command == "calibrate":
            main = read_dump(args.main, args.profile)
            main_sha = hashlib.sha256(args.main.read_bytes()).hexdigest()
            bar = calibrate(
                rows,
                reference,
                main,
                family=args.profile,
                quantization=args.quantization,
                reference_sha256=reference_sha,
                set_sha256=set_sha,
                main_sha256=main_sha,
            )
            write_bars(args.out, [bar])
            print(f"{args.profile} {args.quantization}: stable margin {bar.stable_margin:.6f}")
            return 0
        bars = read_bars(args.bars)
        bar = bars.get(f"{args.profile}:{args.quantization}")
        if bar is None:
            raise ReferenceError(f"no calibrated bars for {args.profile} {args.quantization}")
        candidate = read_dump(args.candidate, args.profile)
        result = evaluate(
            rows,
            reference,
            candidate,
            bar,
            family=args.profile,
            set_sha256=set_sha,
            reference_sha256=reference_sha,
        )
        print(
            f"{args.profile}: stable {result.stable_positions} ({result.stable_mismatches} mismatches), "
            f"near ties {result.near_positions}, KL {result.near_mean_kl:.6f}, top-1 {result.near_top1:.4f}"
        )
        for error in result.errors:
            print(error)
        return 0 if result.passed else 1
    except ReferenceError as exc:
        print(exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())

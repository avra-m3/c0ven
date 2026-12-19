"""Verify a local fixture bundle against a trusted manifest (docs/TESTING.md)."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path, PureWindowsPath
from typing import NamedTuple, TypeGuard, cast

_Record = dict[str, object]

_SOURCES = ("input_provenance", "reference_implementation", "tolerance_source")
_TEXT = (
    *_SOURCES,
    "model_family",
    "quantization",
    "licence",
    "preprocessing",
    "reference_revision",
    "build_flags",
)
_FILES = ("model_shards", "projector", "tokenizer", "template", "drafter", "inputs", "expected_files")

# Size in bytes and SHA-256 for existing data that predates the bundle format.
LONG_FILES = {
    "long": ("check/long-255k.json", 800574, "447e3776e994ed6a8e8dd3ede881ebf290a0cec1db1311e57ab01f6633ee8485"),
    "long-two": (
        "check/prompts-2x240k.json",
        1602938,
        "e9e00097ce7be14f0198a23483584893c89cae34e78777bb3d8929a4100ae35f",
    ),
}
QWEN4_VISION = {
    "img8.emb": (65544, "5c653290ad4134bbe26a0e9afc7551eb049c1b8d3791ae1bf3d060ef398f16ff"),
    "img8.grid": (4, "6877e78528998686d837a16ecd62292512ce15177593d4d21485a0d7a616197b"),
    "img8.u8": (24576, "b3c7fdf016bf6e5543bfc830035ff3e6f8fdd7c2e7272b20ad99fcd3706cd1eb"),
}
# tools/vision_refs uses an explicit flash-attention setting. Keep the checkout's original pin separate.
QWEN4_CPU_IMG8 = (65544, "4ef4090c77a3782d54eb6827f07de3809cc6ab30572b3c6c5357087e4e609fd6")
QWEN4_CPU_PROJECTOR = (902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e")
FLASH_VISION = {
    "img8.emb": (81928, "1f0612438b77ac5f17356fd3b109c2443b0f07aab6111be75203829c1b643dff"),
    "img8.grid": QWEN4_VISION["img8.grid"],
    "img8.u8": QWEN4_VISION["img8.u8"],
    "img64.emb": (655368, "50c58c79456a4cae403faec60a16332668f1bed477b61f751feb398f3621c641"),
    "img64.grid": (8, "1f6b708be08f46e5c4d4ec96da68eeb509630ba3990c13724f81570449f116cb"),
    "img64.u8": (196608, "cc60216f049600303cff5678e3b1b965e9acee893b0531326efdcceb1fa85851"),
    "img252.emb": (2580488, "f071607b4d64b3e0240f6e3ced1d235bdcc8ee141589182b04f6b5f4941398bb"),
    "img252.grid": (8, "4564d40f77008958fdf1fbd997630a44dcd339ca54fbaf3261f1d5195bd4c2f8"),
    "img252.u8": (774144, "c94204e88655d8fd9db698123e5d567064e22eb0717fce846f68f43e2e7b0041"),
    "vid64.emb": (655368, "b74e1e9228500c8e6179b9529bd12f0ae97c8dd065aa8bc8326576964efa6385"),
    "vid64.grid": (8, "eb3a962c57830a997532a56055f16e1b9ea78355666cf60685ca8e3efc11c28c"),
    "vid64.u8": (393216, "9b2305def046ed5d850d302a3e12719b63b195189b89422c359e3e0ae04c4dfc"),
    "vid252.emb": (2580488, "0647fab3294b847abbd66cde22d41365eea85dcd66ebef12f697eb94436a3730"),
    "vid252.grid": (8, "d971c848ce74372161231c4c9d21a02aaf8db0d0cd9f11f7bc398bf9a79c9aa5"),
    "vid252.u8": (1548288, "70effca111f6084a26540fcc25bcf021754d75cb798ad6690dbf3fc1926ce664"),
}


class _File(NamedTuple):
    path: str
    size: int
    digest: str
    expected: bool = False


class _Failure(Exception):
    def __init__(self, code: int, message: str, case: str | None = None, path: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.case = case
        self.path = path


def _record(value: object) -> TypeGuard[_Record]:
    return isinstance(value, dict)


def _unique(pairs: list[tuple[str, object]]) -> _Record:
    row: _Record = {}
    for position, (key, value) in enumerate(pairs, start=1):
        if key in row:
            name, path = row.get("id"), row.get("path")
            raise _Failure(
                2,
                f"duplicate JSON key: {key} at object member {position}",
                name if isinstance(name, str) else None,
                path if isinstance(path, str) else None,
            )
        row[key] = value
    return row


def _keys(row: _Record, fields: tuple[str, ...], name: str | None = None, path: str | None = None) -> None:
    for key in row:
        if key not in fields:
            raise _Failure(2, f"unknown field: {key}", name, path)
    for key in fields:
        if key not in row:
            raise _Failure(2, f"missing {key}", name, path)


def _select(manifest: object, requested: list[str]) -> dict[str, list[_File]]:
    if not _record(manifest):
        raise _Failure(2, "expected a manifest object")
    if "schema_version" not in manifest:
        raise _Failure(2, "missing schema_version")
    version = manifest["schema_version"]
    if type(version) is not int or version != 1:
        raise _Failure(3, f"unknown schema version: {version!r}")
    _keys(manifest, ("schema_version", "cases"))
    if not isinstance(manifest.get("cases"), list):
        raise _Failure(2, "expected a cases array")
    cases: dict[str, list[_File]] = {}
    for index, row in enumerate(cast(list[object], manifest["cases"])):
        if not _record(row) or not isinstance(name := row.get("id"), str) or not name.strip():
            raise _Failure(2, f"cases[{index}]: expected a nonempty case id")
        if name != name.strip():
            raise _Failure(2, f"cases[{index}]: case id has surrounding whitespace", name)
        if name in cases:
            raise _Failure(4, f"cases[{index}]: duplicate case id", name)
        cases[name] = _case_files(name, row)
    for name in requested:
        if name not in cases:
            raise _Failure(5, "unknown case id", name)
    if not cases:
        raise _Failure(5, "empty selection")
    return {name: cases[name] for name in requested} if requested else cases


def _numbers(value: object, minimum: int) -> bool:
    return isinstance(value, list) and all(type(n) is int and n >= minimum for n in cast(list[object], value))


def _parse_file(name: str, entry: object) -> _File:
    if not _record(entry) or not isinstance(path := entry.get("path"), str) or not path:
        raise _Failure(2, "expected a file with a path", name)
    _keys(entry, ("path", "size", "sha256", "dimensions"), name, path)
    if PureWindowsPath(path).anchor or "\\" in path or ".." in Path(path).parts or "\0" in path:
        raise _Failure(6, "unsafe path", name, path)
    size, digest = entry.get("size"), entry.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise _Failure(2, "invalid size or sha256", name, path)
    if entry["dimensions"] is not None and not _numbers(entry["dimensions"], 1):
        raise _Failure(2, "invalid dimensions", name, path)
    return _File(path, size, digest)


def _case_files(name: str, case: _Record) -> list[_File]:
    _keys(case, ("id", *_TEXT, "seed", "positions", *_FILES), name)
    for key in _TEXT:
        value = case[key]
        required = key in _SOURCES or (key == "quantization" and case["model_family"] is not None)
        if value is None and not required:
            continue
        if not isinstance(value, str) or not value.strip():
            raise _Failure(2, f"invalid {key}", name)
    if case["seed"] is not None and type(case["seed"]) is not int:
        raise _Failure(2, "invalid seed", name)
    if case["positions"] is not None and not _numbers(case["positions"], 0):
        raise _Failure(2, "invalid positions", name)
    if not case["expected_files"]:
        raise _Failure(2, "empty expected_files", name)
    if case["model_family"] is None:
        if case["model_shards"]:
            raise _Failure(2, "nonempty model_shards require model_family", name)
        if case["quantization"] is not None:
            raise _Failure(2, "quantization requires model_family", name)
    elif not case["model_shards"]:
        raise _Failure(2, "model_family requires nonempty model_shards", name)
    result: list[_File] = []
    for role in _FILES:
        files = case[role]
        if files is None:
            continue
        if not isinstance(files, list):
            raise _Failure(2, f"invalid {role}", name)
        for index, entry in enumerate(cast(list[object], files)):
            try:
                result.append(_parse_file(name, entry)._replace(expected=role == "expected_files"))
            except _Failure as exc:
                raise _Failure(exc.code, f"{role}[{index}]: {exc}", name, exc.path) from exc
    return result


def _identity(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


class Digests:
    """Reuse SHA-256 results for unchanged local files. Only load a trusted verifier's cache."""

    def __init__(self, cache: Path | None = None) -> None:
        self.entries: dict[str, object] = {}
        if cache is not None:
            data = json.loads(cache.read_text())
            if not _record(data):
                raise ValueError(f"{cache}: expected an identity cache")
            self.entries = data

    def digest(self, target: Path, info: os.stat_result) -> str:
        """Hash an absolute file given its current stat, raising OSError if it changes during the read."""
        key = str(target)
        identity = _identity(info)
        cached = self.entries.get(key)
        if _record(cached) and cached.get("identity") == identity and isinstance(value := cached.get("sha256"), str):
            return value
        with target.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        if _identity(target.stat()) != identity:
            raise OSError(f"{target} changed during verification")
        self.entries[key] = {"identity": identity, "sha256": value}
        return value


def _check_file(root: Path, name: str, entry: _File, digests: Digests) -> None:
    path, size, digest, _ = entry

    try:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise _Failure(6, "path escapes bundle", name, path)
        info = target.stat()
        if not stat.S_ISREG(info.st_mode):
            raise _Failure(7, "not a regular file", name, path)
        if info.st_size != size:
            raise _Failure(8, f"wrong size: expected {size}, got {info.st_size}", name, path)
        actual = digests.digest(target, info)
        if actual != digest:
            raise _Failure(9, f"wrong sha256: expected {digest}, got {actual}", name, path)
    except FileNotFoundError as exc:
        raise _Failure(7, "missing file", name, path) from exc
    except OSError as exc:
        raise _Failure(7, f"cannot read file: {exc}", name, path) from exc


def _verify(root: Path, cases: dict[str, list[_File]], digests: Digests) -> None:
    for name, files in cases.items():
        for entry in files:
            _check_file(root, name, entry, digests)


def _load(manifest: Path, requested: list[str]) -> dict[str, list[_File]]:
    return _select(json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique), requested)


def verify(
    root: Path,
    digests: Digests,
    *,
    manifest: Path | None = None,
    requested: list[str] | None = None,
    pins: dict[str, tuple[int, str]] | None = None,
) -> set[Path]:
    """Verify bundle cases or relative digest pins. Return absolute answer paths or raise ValueError/OSError."""
    root = root.resolve()
    try:
        if manifest is not None:
            cases = _load(manifest, requested or [])
        else:
            cases = {"pinned": [_File(path, size, digest, True) for path, (size, digest) in (pins or {}).items()]}
        _verify(root, cases, digests)
    except _Failure as exc:
        raise ValueError(": ".join(filter(None, (exc.case, str(root / (exc.path or "")), str(exc))))) from exc
    return {root / entry.path for files in cases.values() for entry in files if entry.expected}


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False, allow_abbrev=False)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--write-identities", type=Path)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args()
        cases = _load(args.manifest, args.case)
        digests = Digests()
        _verify(args.root.resolve(), cases, digests)
        if args.write_identities:
            args.write_identities.write_text(json.dumps(digests.entries))
    except _Failure as exc:
        failure = exc
    except (argparse.ArgumentError, OSError, ValueError) as exc:
        failure = _Failure(2, str(exc))
    else:
        print(json.dumps({"code": 0, "cases": list(cases)}) if args.json else "verified: " + ", ".join(cases))
        return 0
    if "--json" in sys.argv[1:]:
        print(json.dumps({"code": failure.code, "case": failure.case, "path": failure.path, "error": str(failure)}))
    else:
        name = "''" if failure.case == "" else failure.case
        print(": ".join(filter(None, (name, failure.path, str(failure)))))
    return failure.code


if __name__ == "__main__":
    raise SystemExit(_main())

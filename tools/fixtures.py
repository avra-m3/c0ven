"""Verify a local fixture bundle against a trusted manifest (docs/TESTING.md)."""

import argparse
import hashlib
import json
import re
import stat
import sys
from pathlib import Path, PureWindowsPath
from typing import NamedTuple, TypeGuard, cast

type _Record = dict[str, object]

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


class _File(NamedTuple):
    path: str
    size: int
    digest: str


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
                result.append(_parse_file(name, entry))
            except _Failure as exc:
                raise _Failure(exc.code, f"{role}[{index}]: {exc}", name, exc.path) from exc
    return result


def _check_file(root: Path, name: str, entry: _File, digests: dict[Path, str]) -> None:
    path, size, digest = entry

    try:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise _Failure(6, "path escapes bundle", name, path)
        info = target.stat()
        if not stat.S_ISREG(info.st_mode):
            raise _Failure(7, "not a regular file", name, path)
        if info.st_size != size:
            raise _Failure(8, f"wrong size: expected {size}, got {info.st_size}", name, path)
        # Several cases can share the same large model shards.
        if target not in digests:
            with target.open("rb") as stream:
                digests[target] = hashlib.file_digest(stream, "sha256").hexdigest()
        if digests[target] != digest:
            raise _Failure(9, f"wrong sha256: expected {digest}, got {digests[target]}", name, path)
    except FileNotFoundError as exc:
        raise _Failure(7, "missing file", name, path) from exc
    except OSError as exc:
        raise _Failure(7, f"cannot read file: {exc.strerror}", name, path) from exc


def _verify(root: Path, cases: dict[str, list[_File]]) -> None:
    digests: dict[Path, str] = {}
    for name, files in cases.items():
        for entry in files:
            _check_file(root, name, entry, digests)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False, allow_abbrev=False)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args()
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        cases = _select(manifest, args.case)
        _verify(args.root.resolve(), cases)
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

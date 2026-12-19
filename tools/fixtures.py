"""Verify a local fixture bundle against a trusted manifest (docs/TESTING.md)."""

import argparse
import hashlib
import json
import re
import stat
from pathlib import Path, PureWindowsPath
from typing import TypeGuard, cast

type _Record = dict[str, object]

_TEXT = (
    "model_family",
    "quantization",
    "input_provenance",
    "licence",
    "preprocessing",
    "reference_implementation",
    "reference_revision",
    "build_flags",
    "tolerance_source",
)
_FILES = ("model_shards", "projector", "tokenizer", "template", "drafter", "inputs", "expected_files")


class _Failure(Exception):
    def __init__(self, code: int, message: str, case: str | None = None, path: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.case = case
        self.path = path


def _record(value: object) -> TypeGuard[_Record]:
    return isinstance(value, dict)


def _select(manifest: object, requested: list[str]) -> dict[str, _Record]:
    if not _record(manifest):
        raise _Failure(2, "expected a manifest object")
    version = manifest.get("schema_version")
    if type(version) is not int or version != 1:
        raise _Failure(3, f"unknown schema version: {version!r}")
    if not isinstance(manifest.get("cases"), list):
        raise _Failure(2, "expected a cases array")
    cases: dict[str, _Record] = {}
    for row in cast(list[object], manifest["cases"]):
        if not _record(row) or not isinstance(name := row.get("id"), str) or not name.strip():
            raise _Failure(2, "expected a nonempty case id")
        if name in cases:
            raise _Failure(4, "duplicate case id", name)
        cases[name] = row
    for name in requested:
        if name not in cases:
            raise _Failure(5, "unknown case id", name)
    if not cases:
        raise _Failure(5, "empty selection")
    return {name: cases[name] for name in requested} if requested else cases


def _numbers(value: object, minimum: int) -> bool:
    return isinstance(value, list) and all(type(n) is int and n >= minimum for n in cast(list[object], value))


def _check_file(root: Path, name: str, entry: object, digests: dict[Path, str]) -> None:
    if not _record(entry) or not isinstance(path := entry.get("path"), str) or not path:
        raise _Failure(2, "expected a file with a path", name)
    if PureWindowsPath(path).anchor or "\\" in path or ".." in Path(path).parts or "\0" in path:
        raise _Failure(6, "unsafe path", name, path)
    size, digest = entry.get("size"), entry.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise _Failure(2, "invalid size or sha256", name, path)
    if "dimensions" not in entry or (entry["dimensions"] is not None and not _numbers(entry["dimensions"], 1)):
        raise _Failure(2, "missing or invalid dimensions", name, path)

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


def _verify(root: Path, cases: dict[str, _Record]) -> None:
    digests: dict[Path, str] = {}
    for name, case in cases.items():
        for key in (*_TEXT, "seed", "positions", *_FILES):
            if key not in case:
                raise _Failure(2, f"missing {key}", name)
        for key in _TEXT:
            value = case[key]
            if value is not None and not (isinstance(value, str) and value.strip()):
                raise _Failure(2, f"invalid {key}", name)
        if case["seed"] is not None and type(case["seed"]) is not int:
            raise _Failure(2, "invalid seed", name)
        if case["positions"] is not None and not _numbers(case["positions"], 0):
            raise _Failure(2, "invalid positions", name)
        for role in _FILES:
            files = case[role]
            if role == "expected_files" and not files:
                raise _Failure(2, "empty expected_files", name)
            if files is None:
                continue
            if not isinstance(files, list):
                raise _Failure(2, f"invalid {role}", name)
            for entry in cast(list[object], files):
                _check_file(root, name, entry, digests)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        cases = _select(json.loads(args.manifest.read_text(encoding="utf-8")), args.case)
        _verify(args.root.resolve(), cases)
    except _Failure as exc:
        failure = exc
    except (OSError, ValueError) as exc:
        failure = _Failure(2, str(exc))
    else:
        print(json.dumps({"code": 0, "cases": list(cases)}) if args.json else "verified: " + ", ".join(cases))
        return 0
    if args.json:
        print(json.dumps({"code": failure.code, "case": failure.case, "path": failure.path, "error": str(failure)}))
    else:
        print(": ".join(filter(None, (failure.case, failure.path, str(failure)))))
    return failure.code


if __name__ == "__main__":
    raise SystemExit(_main())

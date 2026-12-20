"""Verify a local fixture bundle against a trusted manifest (docs/TESTING.md)."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple, TypeGuard, cast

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
_SOURCE_MODEL = ("repository", "revision", "quantization", "model_shards", "tokenizer", "template")


class _File(NamedTuple):
    path: str
    size: int
    digest: str
    expected: bool = False
    model: bool = False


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


def _source_model(name: str, value: object, quantization: object) -> None:
    if value is None:
        return
    if not _record(value):
        raise _Failure(2, "invalid source_model", name)
    _keys(value, _SOURCE_MODEL, name, "source_model")
    for key in ("repository", "revision", "quantization"):
        text = value[key]
        if not isinstance(text, str) or not text.strip():
            raise _Failure(2, f"invalid source_model.{key}", name)
    if not re.fullmatch("[0-9a-f]{40}", cast(str, value["revision"])):
        raise _Failure(2, "invalid source_model.revision", name)
    if quantization is not None and value["quantization"] != quantization:
        raise _Failure(2, "source_model.quantization differs from case", name)
    for role in ("model_shards", "tokenizer", "template"):
        files = value[role]
        if not isinstance(files, list):
            raise _Failure(2, f"invalid source_model.{role}", name)
        if role == "model_shards" and not files:
            raise _Failure(2, "source_model requires model_shards", name)
        seen: set[str] = set()
        for index, entry in enumerate(cast(list[object], files)):
            try:
                parsed = _parse_file(name, entry)
            except _Failure as exc:
                raise _Failure(exc.code, f"source_model.{role}[{index}]: {exc}", name, exc.path) from exc
            if parsed.path in seen:
                raise _Failure(2, f"duplicate source_model.{role} path", name, parsed.path)
            seen.add(parsed.path)


def _case_files(name: str, case: _Record) -> list[_File]:
    _keys(case, ("id", *_TEXT, "seed", "positions", "source_model", *_FILES), name)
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
        if case["source_model"] is not None:
            raise _Failure(2, "source_model requires model_family", name)
    elif not case["model_shards"] and case["source_model"] is None:
        raise _Failure(2, "model_family requires nonempty model_shards or source_model", name)
    _source_model(name, case["source_model"], case["quantization"])
    result: list[_File] = []
    for role in _FILES:
        files = case[role]
        if files is None:
            continue
        if not isinstance(files, list):
            raise _Failure(2, f"invalid {role}", name)
        for index, entry in enumerate(cast(list[object], files)):
            try:
                result.append(
                    _parse_file(name, entry)._replace(
                        expected=role == "expected_files", model=role not in ("inputs", "expected_files")
                    )
                )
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
    path, size, digest = entry.path, entry.size, entry.digest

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


def _verify(root: Path, cases: dict[str, list[_File]], digests: Digests, model_root: Path | None = None) -> None:
    for name, files in cases.items():
        for entry in files:
            _check_file(model_root if entry.model and model_root else root, name, entry, digests)


def _load(manifest: Path, requested: list[str]) -> dict[str, list[_File]]:
    return _select(json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique), requested)


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
_DOWNLOADS_SHA256 = "f438e49e3571927e5436fa1f6512a3918f146dbf84ab82629161767342e46c1d"


def downloads() -> dict[str, Any]:
    """Read the checkout's pinned download list. Raise ValueError on any change to its bytes."""
    path = REFERENCE / "downloads.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DOWNLOADS_SHA256:
        raise ValueError(f"{path}: wrong download manifest sha256")
    return json.loads(raw)


def mtp_pins(head: dict[str, Any]) -> dict[str, tuple[int, str]]:
    """Return filename to (bytes, SHA-256) for a download list's MTP head, including its flat manifest.
    Read tensor pins only from the authenticated checkout copy. Raise ValueError on a manifest mismatch."""
    path = REFERENCE.parent / head["manifest"]
    raw = path.read_bytes()
    pin = (len(raw), hashlib.sha256(raw).hexdigest())
    if pin != (head["size"], head["sha256"]):
        raise ValueError(f"{path}: wrong MTP manifest size or sha256")
    tensors: dict[str, Any] = json.loads(raw)
    return {"mtp-manifest.json": pin, **{name: (t["bytes"], t["sha256"]) for name, t in tensors.items()}}


def reference_pins() -> dict[str, tuple[int, str]]:
    """Return the runner's trusted relative paths, byte counts and SHA-256 values.
    Raise ValueError if the checkout's reference manifest differs from the pinned bytes."""
    path = REFERENCE / "manifest.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "7e3859447d69ce6cd86dbafe344ee0baa03374013a659d4213d3db1e0c598484":
        raise ValueError(f"{path}: wrong reference manifest sha256")
    cases = _select(json.loads(data, object_pairs_hook=_unique), [])
    return {f.path: (f.size, f.digest) for files in cases.values() for f in files}


def verify(
    root: Path,
    digests: Digests,
    *,
    manifest: Path | None = None,
    requested: list[str] | None = None,
    pins: dict[str, tuple[int, str]] | None = None,
    model_root: Path | None = None,
) -> set[Path]:
    """Check cases or pins under root. Model roles use model_root when given.
    Return absolute answer paths or raise ValueError/OSError."""
    root = root.resolve()
    try:
        if manifest is not None:
            cases = _load(manifest, requested or [])
        else:
            cases = {"pinned": [_File(path, size, digest, True) for path, (size, digest) in (pins or {}).items()]}
        _verify(root, cases, digests, model_root.resolve() if model_root else None)
    except _Failure as exc:
        raise ValueError(": ".join(filter(None, (exc.case, str(root / (exc.path or "")), str(exc))))) from exc
    return {root / entry.path for files in cases.values() for entry in files if entry.expected}


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False, allow_abbrev=False)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--model-root", type=Path, help="separate root for model files including projectors and drafters"
    )
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--write-identities", type=Path)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args()
        cases = _load(args.manifest, args.case)
        digests = Digests()
        _verify(args.root.resolve(), cases, digests, args.model_root.resolve() if args.model_root else None)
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

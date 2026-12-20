"""Canonical JSON and write-once private files for verification plans and receipts."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def encode(value: object) -> bytes:
    """Canonical JSON bytes with a final newline. Reject nonfinite numbers and non-JSON values."""
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data: bytes) -> str:
    """Lowercase SHA-256 hex digest of the exact bytes."""
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    """Raise ValueError with message unless condition holds."""
    if not condition:
        raise ValueError(message)


def publish(path: Path, data: bytes) -> None:
    """Publish private bytes once in an existing directory. I/O errors including an existing path propagate."""
    # A crash can leave a temporary file. Only the final name counts, and never replaces an earlier receipt.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    sync_directory(path.parent)


def sync_directory(directory: Path) -> None:
    """Flush directory entries. I/O errors propagate."""
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def parse(data: bytes) -> dict[str, Any]:
    """Decode one UTF-8 JSON object. Raise ValueError on duplicate keys, nonfinite numbers or invalid JSON."""
    row: dict[str, Any] = json.loads(data.decode(), object_pairs_hook=_unique)
    require(type(row) is dict, "expected JSON object")
    encode(row)  # Reject nonfinite numbers even in nested payloads.
    return row


def raw(path: Path, *, sync: bool = False) -> bytes:
    """Read a regular file and optionally flush it. Empty files and links raise ValueError. I/O errors propagate."""
    require(path.is_file() and not path.is_symlink(), f"missing regular file: {path.name}")
    with path.open("rb") as file:
        data = file.read()
        if sync:
            os.fsync(file.fileno())
    require(bool(data.strip()), f"empty file: {path.name}")
    return data


def files(path: Path) -> dict[str, str]:
    """Digest every regular file under `path` by slash-separated relative name. Links and nonfiles raise ValueError."""
    require(path.is_dir() and not path.is_symlink(), "expected a real directory")
    result: dict[str, str] = {}
    for child in sorted(path.rglob("*")):
        require(not child.is_symlink(), "unexpected symlink")
        if child.is_dir():
            continue
        require(child.is_file(), "unexpected non-file")
        result[child.relative_to(path).as_posix()] = digest(child.read_bytes())
    return result


def files_digest(manifest: dict[str, str]) -> str:
    """Digest a relative-name to SHA-256 manifest in canonical JSON."""
    return digest(encode(manifest))

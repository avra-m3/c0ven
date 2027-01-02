"""Checkout inputs, host counters and private files for checks and verification."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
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


def write_report(path: Path, data: bytes) -> None:
    """Replace one private report atomically without following a link into its evidence. I/O errors propagate."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o600)
        os.fsync(tmp.fileno())
        tmp.close()
        Path(tmp.name).replace(path)


def publish(path: Path, data: bytes) -> None:
    """Publish private bytes once in an existing directory. I/O errors including an existing path propagate."""
    # A crash can leave a temporary file. Only the final name counts, and never replaces an earlier receipt.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    sync_directory(path.parent)


def create(directory: Path, name: str, data: bytes) -> None:
    """Create a private directory that already holds its first record. Reject an existing path with ValueError.
    A kill or failed write leaves at most a hidden temporary directory, never `directory` without the record.
    """
    require(not directory.exists(follow_symlinks=False), f"already exists: {directory.name}")
    with TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent, ignore_cleanup_errors=True) as tmp:
        staged = Path(tmp) / "new"
        staged.mkdir(mode=0o700)
        publish(staged / name, data)
        staged.rename(directory)
    sync_directory(directory.parent)


def sync_directory(directory: Path) -> None:
    """Flush directory entries. I/O errors propagate."""
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def git_output(tree: Path, *args: str, mounted: bool = False) -> str:
    """Return stdout verbatim. Only the check's mounted checkout accepts another owner and missing Git metadata."""
    options = ["-c", f"safe.directory={tree.resolve()}"] if mounted else []
    return subprocess.run(
        ["git", "--no-optional-locks", *options, "-C", str(tree), *args],
        check=not mounted,
        capture_output=True,
        text=True,
    ).stdout


def meminfo() -> dict[str, int]:
    """Read one Linux memory snapshot. Sizes are KiB; page counts have no unit suffix."""
    return {name[:-1]: int(value) for name, value, *_ in map(str.split, Path("/proc/meminfo").read_text().splitlines())}


def swap_pages() -> int | None:
    """Cumulative pages swapped out, or None if the counter is absent. Read and parse errors propagate."""
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.startswith("pswpout "):
            return int(line.split()[1])
    return None


def mock_host() -> tuple[int, int]:
    """Return cumulative pages out and available GiB for a mock worker or its kill observer.
    Tests may atomically replace a two-integer sample. Missing or malformed samples raise OSError or ValueError.
    """
    path = os.getenv("C0VEN_TEST_MOCK_HOST")
    if path is None:
        return 0, 256
    pages, available = map(int, Path(path).read_text().split())
    require(pages >= 0 and available >= 0, "invalid mock host sample")
    return pages, available


if __name__ == "__main__":
    # The writer belongs only to the runner. EOF also wakes this separate session after a process-group kill.
    directory = Path(sys.argv[1])
    sys.stdin.buffer.read(1)
    detected = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    if not (directory / "end.json").exists():
        observation = {"boot_ns": detected}
        if sys.argv[2:] == ["mock-piece"]:
            observation["pswpout"] = mock_host()[0]
        elif sys.argv[2:] == ["piece"] and (pages := swap_pages()) is not None:
            observation["pswpout"] = pages
        publish(directory / "detected.json", encode(observation))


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


def interrupted_attempts(root: Path) -> dict[str, str]:
    """Map attempt directory names to confirmed piece interruptions. Reject changed recovery records.

    An inner outcome can be complete before the worker seals its accounting. Keep that outcome for
    diagnosis but exclude it from replay and pricing after recovery.
    """
    result: dict[str, str] = {}
    for path in root.glob("reservation-*/piece.seal"):
        seal = parse(raw(path))
        if "interruption" not in seal:
            continue
        require(seal.pop("sha256", None) == digest(encode(seal)), "changed interruption seal")
        attempt = seal.get("attempt")
        if attempt is not None:
            require(attempt not in result, "duplicate interrupted attempt")
            result[attempt] = seal["interruption"]
    return result


def raw(path: Path, *, sync: bool = False) -> bytes:
    """Read a regular file and optionally flush it. Empty files and links raise ValueError. I/O errors propagate."""
    require(path.is_file() and not path.is_symlink(), f"missing regular file: {path.name}")
    with path.open("rb") as file:
        data = file.read()
        if sync:
            os.fsync(file.fileno())
    require(bool(data.strip()), f"empty file: {path.name}")
    return data


def check_policy(root: Path, limits: str, build: str, *, mock: bool) -> None:
    """Check the frozen policy against its digest, build and offline mode before crediting evidence."""
    policy = raw(root / "policy.json")
    require(digest(policy) == limits, "policy changed")
    require(parse(policy).get("simulated") is mock and (build == "mock") == mock, "verification mode changed")


def draft_cache(name: str) -> bool:
    """Whether this relative name is a keyed draft expert binary, replaced by rename on a cache miss."""
    return re.fullmatch(r"mtp-experts-[0-9a-f]{16}-card[0-9]+\.bin", name) is not None


def file_digest(path: Path) -> str:
    """SHA-256 hex digest of a file read in blocks. I/O errors propagate."""
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@lru_cache(maxsize=128)
def _draft_digest(path: Path, _identity: tuple[int, ...]) -> str:
    # Replaying each receipt after every leg must not reread gigabytes of unchanged experts.
    return file_digest(path)


_EXPERTS: ContextVar[dict[Path, tuple[tuple[int, ...], str]]] = ContextVar("verified_experts")


@contextmanager
def verified_experts(entries: dict[str, tuple[list[int], str]]) -> Generator[None]:
    """Reuse a trusted, just-checked preparation's expert hashes for this worker only.
    A changed source during replay raises ValueError. Other files keep their normal verification.
    """
    token = _EXPERTS.set({Path(path): (tuple(identity), sha) for path, (identity, sha) in entries.items()})
    try:
        yield
    finally:
        _EXPERTS.reset(token)


def files(path: Path, *, inherited: bool = False, experts_from: Path | None = None) -> dict[str, str]:
    """SHA-256 by relative name. For an inherited cache, select only the engine's top-level cache entries.

    Reject nonfiles and links except leg links to the matching draft binary in `experts_from`.
    Invalid entries raise ValueError. I/O errors propagate.
    """
    require(path.is_dir() and not path.is_symlink(), "expected a real directory")
    result: dict[str, str] = {}
    for child in sorted(path.iterdir() if inherited else path.rglob("*")):
        name = child.relative_to(path).as_posix()
        draft = draft_cache(name)
        if inherited and not draft and not re.fullmatch(r"(cost|working)-.*\.json|loader-.*\.txt", name):
            continue
        if child.is_symlink():
            child = child.readlink()
            require(draft and experts_from is not None and child == experts_from / name, "unexpected symlink")
            require(not child.is_symlink(), "linked draft source")
        if child.is_dir():
            require(not draft, "invalid draft cache")
            continue
        require(child.is_file(), "unexpected non-file")
        if draft:
            st = child.stat()
            identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            cached = _EXPERTS.get({}).get(child)
            if cached:
                require(identity == cached[0], "draft seed changed")
                result[name] = cached[1]
            else:
                result[name] = _draft_digest(child, identity)
        else:
            result[name] = file_digest(child)
    return result


def files_digest(manifest: dict[str, str]) -> str:
    """Digest a relative-name to SHA-256 manifest in canonical JSON."""
    return digest(encode(manifest))

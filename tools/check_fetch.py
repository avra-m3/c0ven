"""Prepare the public check inputs on CPU. See docs/TESTING.md for the layout."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from tools import fixtures, model_fetch, mtp_fetch

_DOWNLOADS_SHA256 = "f438e49e3571927e5436fa1f6512a3918f146dbf84ab82629161767342e46c1d"


def prepare(directory: Path, *, offline: bool = False) -> fixtures.Digests:
    """Install both profiles under directory and verify them and the checkout's references.
    With offline=True only read existing files. Return verified identities. Raise ValueError or OSError on
    mismatches and local I/O failures; the model downloader exits on a failed transfer."""
    root = fixtures.REFERENCE
    raw = (root / "downloads.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DOWNLOADS_SHA256:
        raise ValueError(f"{root}/downloads.json: wrong download manifest sha256")
    data: dict[str, Any] = json.loads(raw)
    digests = fixtures.Digests()
    pins: dict[str, tuple[int, str]] = {}
    for name, item in data["files"].items():
        dest = directory / name
        pins[name] = item["size"], item["sha256"]
        if not offline and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            model_fetch.download(model_fetch.RemoteFile(item["url"], dest.name, *pins[name]), dest.parent)
    fixtures.verify(directory, digests, pins=pins)
    for family, head in data["mtp"].items():
        manifest = root.parent / head["manifest"]
        pin = (head["size"], head["sha256"])
        fixtures.verify(root.parent, digests, pins={head["manifest"]: pin})
        dest = directory / ("qwen4/mtp" if family == "qwen4" else "mtp")
        if not offline:
            mtp_fetch.install(head["base"], manifest, dest)
        tensors: dict[str, Any] = json.loads(manifest.read_text())
        weights = {name: (t["bytes"], t["sha256"]) for name, t in tensors.items()}
        weights["mtp-manifest.json"] = pin
        fixtures.verify(dest, digests, pins=weights)
    fixtures.verify(root, digests, manifest=root / "manifest.json", model_root=directory)
    return digests


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="model directory")
    parser.add_argument("--offline", action="store_true", help="verify only")
    parser.add_argument("--write-identities", type=Path, help="write a trusted cache for check.py --identities")
    args = parser.parse_args()
    try:
        fixtures.reference_pins()
        digests = prepare(args.dir, offline=args.offline)
        if args.write_identities:
            args.write_identities.write_text(json.dumps(digests.entries))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(digests.entries)} files")


if __name__ == "__main__":
    _main()

"""Prepare the public check inputs on CPU. See docs/TESTING.md for the layout."""

import argparse
import json
from pathlib import Path

from tools import fixtures, model_fetch, mtp_fetch


def prepare(directory: Path, *, offline: bool = False) -> fixtures.Digests:
    """Install both profiles under directory and verify them and the checkout's references.
    With offline=True only read existing files. Return verified identities. Raise ValueError or OSError on
    mismatches and local I/O failures; the model downloader exits on a failed transfer."""
    root = fixtures.REFERENCE
    data = fixtures.downloads()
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
        weights = fixtures.mtp_pins(head)
        dest = directory / ("qwen4/mtp" if family == "qwen4" else "mtp")
        if not offline:
            mtp_fetch.install(head["base"], manifest, dest)
        fixtures.verify(dest, digests, pins=weights)
    fixtures.verify(root, digests, manifest=root / "manifest.json", model_root=directory)
    return digests


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="model directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="verify only, without writing any files")
    mode.add_argument("--write-identities", type=Path, help="write a trusted cache for check.py --identities")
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

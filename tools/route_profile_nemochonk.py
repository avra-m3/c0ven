"""Collect Nano routing with a fresh one-slot server and convert the native counts after shutdown.

Start with NANO_ROUTE_COUNTS=/path/routes.tsv. Run `python -m tools.route_profile_nemochonk collect DIR`
against port 8080, stop the server normally, then run `python -m tools.route_profile_nemochonk convert DIR`
with routes.tsv in DIR. See engine/models/nemochonk/routing_profile.md for the producer and settings.
"""

import argparse
import json
import os
from pathlib import Path

from engine.models.nemochonk.tensors import LAYER_PATTERN
from tools.check import Body, Client, Run

_INPUTS = Path(__file__).resolve().parents[1] / "engine/models/nemochonk/routing_inputs.json"


def _cases() -> dict[str, Body]:
    return json.loads(_INPUTS.read_bytes())


def collect(directory: Path) -> None:
    """Save requests and usage in an existing directory. Raise on failed requests or prefix reuse."""
    cases = _cases()
    os.environ["CHECK_STREAM_TIMING"] = "1"
    run = Run(0, "B", "calibrate", ("routes",))
    with (directory / "calibration.jsonl").open("x") as log:
        client = Client(8080, run, lambda rec: print(json.dumps(rec), file=log, flush=True))
        for name, body in cases.items():
            rec = client.send("routes", "text", name, body)
            if rec["bad"] or rec["tokens"] < 2 or rec["usage"]["prompt_tokens_details"]["cached_tokens"]:
                raise RuntimeError(f"invalid calibration request: {name}")
            client.flush()
    (directory / "inputs.json").write_text(json.dumps(cases, indent=2))


def convert(directory: Path) -> None:
    """Validate all layer totals against served usage and write a weighted profile. Raise on incomplete counts."""
    records = [json.loads(line) for line in (directory / "calibration.jsonl").read_text().splitlines()]
    cases = _cases()
    if [r["id"] for r in records] != list(cases):
        raise ValueError("incomplete calibration set")
    if json.loads((directory / "inputs.json").read_bytes()) != cases:
        raise ValueError("calibration inputs differ from the pinned requests")
    prompt = sum(r["prompt_tokens"] for r in records)
    decode = sum(r["tokens"] - 1 for r in records)
    layers = [i - 1 for i, tag in enumerate(LAYER_PATTERN) if tag == "E"]
    counts: dict[int, dict[int, tuple[int, int]]] = {layer: {} for layer in layers}
    for line in (directory / "routes.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        layer, expert, p, d = map(int, line.split())
        if layer not in counts or not 0 <= expert < 512 or expert in counts[layer] or min(p, d) < 0:
            raise ValueError(line)
        counts[layer][expert] = (p, d)
    lines = [
        f"# {prompt} prompt and {decode} decode rows. tools/route_profile_nemochonk.py",
        "# checkpoint layer, expert ID, prompt + 20 * decode (core/load/routing.h)",
    ]
    for layer, row in counts.items():
        if sum(x for x, _ in row.values()) != 10 * prompt or sum(y for _, y in row.values()) != 10 * decode:
            raise ValueError(f"routing totals disagree with usage at layer {layer}")
        for expert in range(512):
            p, d = row.get(expert, (0, 0))
            lines.append(f"{layer}\t{expert}\t{p + 20 * d}")
    (directory / "nemochonk-routing_profile.tsv").write_text("\n".join(lines) + "\n")
    print(lines[0], "layers", len(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "convert"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.directory)
    else:
        convert(args.directory)

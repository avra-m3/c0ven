"""Collect Nano routing with a fresh one-slot server and convert the native counts after shutdown.

Start with NANO_ROUTE_COUNTS=/path/routes.tsv. Run `python -m tools.route_profile_nemochonk collect DIR`
against port 8080, stop the server normally, then run `python -m tools.route_profile_nemochonk convert DIR`
with routes.tsv in DIR. Use the profile at a41d242 for the original calibration run.
"""

import argparse
import json
import os
from pathlib import Path

from engine.models.nemochonk.tensors import LAYER_PATTERN
from tools.check import Body, Client, Run

_EXCERPT = """It is a truth universally acknowledged, that a single man in possession of a good fortune,
must be in want of a wife.

However little known the feelings or views of such a man may be on his first entering a neighbourhood,
this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful
property of some one or other of their daughters.

“My dear Mr. Bennet,” said his lady to him one day, “have you heard that Netherfield Park is let at last?”

Mr. Bennet replied that he had not.

“But it is,” returned she; “for Mrs. Long has just been here, and she told me all about it.”

Mr. Bennet made no answer."""


def _cases() -> dict[str, Body]:
    docs = {
        "docs/CACHING.md": "Explain how prefix reuse works, with an example conversation and its edge cases.",
        "docs/TESTING.md": "Create a QA checklist with reasons for each check and examples of misleading results.",
        "docs/OPTIONS.md": "Write a troubleshooting guide for a new user, grouped by symptom.",
        "engine/timing.py": "Review this Python code. Explain the formulas and propose tests for numerical edge cases.",
        "core/api/sampling.cpp": "Explain the C++ algorithm and translate its central loop to readable Python.",
    }
    texts = {path: question + "\n\n" + Path(path).read_text() for path, question in docs.items()}
    texts["austen"] = "Analyse irony and dialogue in this opening of Pride and Prejudice.\n\n" + _EXCERPT
    turns = {
        "garden": ("How can I grow herbs indoors?", "Start with basil by a bright window.", "Give me a month plan."),
        "rail": ("Plan a rail trip in Italy.", "Try Bologna and Florence.", "Give a three-day itinerary in Italian."),
        "math": ("What is a median?", "The middle value in sorted order.", "Compare it with the mean using examples."),
        "story": ("Invent a character.", "A lighthouse keeper who fears fog.", "Write her first diary page in French."),
    }
    cases: dict[str, Body] = {}
    for name, text in texts.items():
        cases[name] = {"messages": [{"role": "user", "content": text}]}
    for name, (first, reply, last) in turns.items():
        cases[name] = {
            "messages": [
                {"role": "user", "content": first},
                {"role": "assistant", "content": reply},
                {"role": "user", "content": last},
            ]
        }
    return cases


def collect(directory: Path) -> None:
    """Save requests and usage in an existing directory. Raise on failed requests or prefix reuse."""
    cases = _cases()
    os.environ["CHECK_STREAM_TIMING"] = "1"
    run = Run(0, "B", "calibrate", ("routes",))
    with (directory / "calibration.jsonl").open("x") as log:
        client = Client(8080, run, lambda rec: print(json.dumps(rec), file=log, flush=True))
        for name, body in cases.items():
            body.update(model="nano", max_tokens=257, reasoning_effort="low")
            rec = client.send("routes", "text", name, body)
            if rec["bad"] or rec["tokens"] < 2 or rec["usage"]["prompt_tokens_details"]["cached_tokens"]:
                raise RuntimeError(f"invalid calibration request: {name}")
    (directory / "inputs.json").write_text(json.dumps(cases, indent=2))


def convert(directory: Path) -> None:
    """Validate all layer totals against served usage and write a weighted profile. Raise on incomplete counts."""
    records = [json.loads(line) for line in (directory / "calibration.jsonl").read_text().splitlines()]
    if [r["id"] for r in records] != list(_cases()):
        raise ValueError("incomplete calibration set")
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

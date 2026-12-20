"""Render the long-reference prompts for one family, as the server renders them (REFERENCE_OUTPUTS.md).

    uv run --locked python tools/long_refs/render.py --family qwen4 --tokenizer-json <tokenizer.json> \
        --chat-template <chat_template.jinja> --check-dir reference/check --out qwen4-prompts.json

The output lists the family's five rows with their prompt token ids, the input `generate.py` reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from frontend.generate import render
from frontend.model import load
from frontend.openai_api import parse
from tools.check_long import CONTINUATION, PREFIXES

CONTEXT = 262144


def body(row: dict[str, Any]) -> dict[str, Any]:
    """The request `tools/check.py` sends for a long prompt, less its `max_tokens`."""
    out: dict[str, Any] = {"messages": row["messages"]}
    if row.get("tools"):
        out["tools"] = row["tools"]
    if row.get("kwargs"):
        out["chat_template_kwargs"] = row["kwargs"]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("flash-next", "qwen4"), required=True)
    p.add_argument("--tokenizer-json", type=Path, required=True)
    p.add_argument("--chat-template", type=Path, required=True)
    p.add_argument("--check-dir", type=Path, required=True, help="the directory holding long-255k.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = load(None, args.tokenizer_json, args.chat_template)
    first = json.loads((args.check_dir / "long-255k.json").read_text())
    second = next(r for r in json.loads((args.check_dir / "prompts-2x240k.json").read_text()) if r["id"] == "long-1")
    prompts: dict[str, list[int]] = {}
    for source, row in (("long-255k", first), ("long-1", second)):
        request, _ = parse(body(row), model.defaults, model.template.efforts)
        prompts[source] = render(model, request).ids
    rows = [(f"{args.family}-{n}", "long-255k", prompts["long-255k"][:n]) for n in PREFIXES]
    rows += [(f"{args.family}-{source}", source, prompts[source]) for source in ("long-255k", "long-1")]
    for identifier, _, tokens in rows:
        if len(tokens) + CONTINUATION > CONTEXT:
            raise SystemExit(f"{identifier}: {len(tokens)} prompt tokens leave no room for the continuation")
    out = [
        {"id": identifier, "family": args.family, "source": source, "prefix_len": len(tokens), "prompt": tokens}
        for identifier, source, tokens in rows
    ]
    args.out.write_text(json.dumps(out) + "\n")
    for row in out:
        print(f"{row['id']}: {row['prefix_len']} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

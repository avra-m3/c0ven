"""Build NemoChonk Nano's KL set, reference/nemochonk-kl-set.jsonl (REFERENCE_OUTPUTS.md, "The Nemochonk base").

    uv run --no-project --prerelease allow --with 'mistral-common==2.0.0rc1' \
        python tools/kl_refs/nemochonk_set.py --tekken tekken.json reference/nemochonk-kl-set.jsonl

The five segments of tools/kl_set.py from the same sources, in Nano's own tokens and chat format. Each is `<s>` and
999 tokens. The code and docs sources are read at SOURCE_COMMIT, as the files have changed since.
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parents[2]
N = 1000
SOURCE_COMMIT = "54d4170"
LANGUAGES = ("german", "french", "japanese", "chinese")


def at_commit(path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{SOURCE_COMMIT}:{path}"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def agent_tokens(tokenizer: MistralTokenizer) -> list[int]:
    """The `agent-turn4` conversation as mistral-common renders it, with call ids made from the call's position."""
    rows = map(json.loads, (ROOT / "reference/messages.jsonl").read_text().splitlines())
    row = next(r for r in rows if r["id"] == "agent-turn4")
    messages: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []
    made = 0
    for m in row["messages"]:
        out: dict[str, Any] = {"role": m["role"], "content": m["content"]}
        if m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                call = call.get("function", call)
                identifier, made = f"call{made:05d}", made + 1
                pending.append((identifier, call["name"]))
                arguments = json.dumps(call["arguments"], ensure_ascii=False)
                calls.append({"id": identifier, "function": {"name": call["name"], "arguments": arguments}})
            out["tool_calls"] = calls
        elif m["role"] == "tool":
            out["tool_call_id"], out["name"] = pending.pop(0)
        messages.append(out)
    tools = [t if "function" in t else {"type": "function", "function": t} for t in row["tools"]]
    request = ChatCompletionRequest.from_openai(messages=messages, tools=tools, reasoning_effort="high")
    return tokenizer.encode_chat_completion(request).tokens


def build(tokenizer: MistralTokenizer) -> list[dict[str, Any]]:
    raw = tokenizer.instruct_tokenizer.tokenizer
    bos = raw.bos_id

    def head(text: str, n: int) -> list[int]:
        tokens = raw.encode(text, bos=False, eos=False)
        if len(tokens) < n:
            raise ValueError(f"{len(tokens)} tokens, fewer than {n}")
        return tokens[:n]

    code, docs = "core/models/qwen4exp/swap.cpp", "docs/CACHING.md"
    texts = {name: (ROOT / f"reference/kl-text/{name}.txt").read_text() for name in ("english", *LANGUAGES)}
    # The languages share 999 tokens: 250 each, and 249 of the last.
    languages = [t for i, name in enumerate(LANGUAGES) for t in head(texts[name], 249 if i == 3 else 250)]
    agent = agent_tokens(tokenizer)
    first = agent.index(raw.get_special_token("[INST]"))
    segments = [
        ("code", f"{code} at {SOURCE_COMMIT}", head(at_commit(code), N - 1)),
        ("docs", f"{docs} at {SOURCE_COMMIT}", head(at_commit(docs), N - 1)),
        ("english", "reference/kl-text/english.txt", head(texts["english"], N - 1)),
        ("languages", ", ".join(f"reference/kl-text/{name}.txt" for name in LANGUAGES), languages),
        (
            "agent",
            f"reference/messages.jsonl, agent-turn4, tokens {first} to {first + N - 2}",
            agent[first : first + N - 1],
        ),
    ]
    rows = []
    for identifier, source, body in segments:
        tokens = [bos, *body]
        if len(tokens) != N:
            raise ValueError(f"{identifier}: {len(tokens)} tokens")
        text = raw.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)
        rows.append({"id": identifier, "source": source, "n_tokens": N, "tokens": tokens, "text": text})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tekken", type=Path, required=True, help="the checkpoint's tekken.json")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = build(MistralTokenizer.from_file(str(args.tekken)))
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"{row['id']:<10} {row['n_tokens']} tokens  {row['source']}")


if __name__ == "__main__":
    main()

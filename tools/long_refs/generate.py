"""Make one family's long-position reference with vLLM: greedy continuations and top-1024 log-probabilities.

    python generate.py --family qwen4 --checkpoint <dir> --prompts qwen4-prompts.json --out <dir>

Runs in vLLM's own environment, not the repository's (REFERENCE_OUTPUTS.md, "The long-position references"). All
rows go to one `generate` call, greedy, 1,024 new tokens each, with `prompt_logprobs=1024` and `logprobs=1024`. A
position inside the prompt takes the prompt pass's log-probabilities; the last prompt position and the continuation
take those of the decode step that chose the next token, so each greedy token is its position's top token. The
windows `tools/check_long.py` names are written in its C0KLDUMP format.
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.v1.engine import logprobs

K = 1024
CONTINUATION = 1024
CONTEXT = 262144
FIRST = 4096
CHUNK = 4096  # prompt tokens a step (max_num_batched_tokens); the reference depends on it
VERSIONS = {"flash-next": 1, "qwen4": 2}
REVISIONS = {"flash-next": "", "qwen4": "849378c8db0d4537b7c6731738147378729d8920"}
FILES = {"flash-next": "flash-next-long-bf16.bin", "qwen4": "qwen4-long-bf16.bin"}

_index: dict[int, int] = {}
_kept: dict[int, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}


def windows(prefix_len: int) -> list[tuple[int, int]]:
    """The windows of tools/check_long.py's recipe, in dump order."""
    out = [(prefix_len - 256, 256)]
    if prefix_len != FIRST:
        boundary = ((prefix_len - 1) // 16384) * 16384
        if boundary > 0:
            out.append((boundary - 128, 256))
    return [*out, (prefix_len, 256), (prefix_len + 384, 256), (prefix_len + 768, 255)]


def _capture() -> None:
    """Keep vLLM's log-probability arrays per request, in the order requests are added, instead of turning hundreds
    of millions of values into objects."""
    cls = logprobs.LogprobsProcessor
    make = cls.from_new_request.__func__

    def from_new_request(klass: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- vLLM's own types
        made = make(klass, *args, **kwargs)
        _index[id(made)] = len(_kept)
        _kept[len(_kept)] = {"prompt": [], "sample": []}
        return made

    def keep(kind: str) -> Any:  # noqa: ANN401
        def update(self: Any, values: Any) -> None:  # noqa: ANN401
            ids, lps = values[0], values[1]
            _kept[_index[id(self)]][kind].append((np.asarray(ids, dtype=np.int64), np.asarray(lps, dtype=np.float32)))

        return update

    cls.from_new_request = classmethod(from_new_request)
    cls._update_prompt_logprobs = keep("prompt")
    cls._update_sample_logprobs = keep("sample")


def joined(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def top(ids: np.ndarray, lps: np.ndarray, p: int) -> tuple[list[int], list[float]]:
    """Row p's 1,024 tokens after the actual one in column 0, highest first, ties to the lower id."""
    order = np.lexsort((ids[p, 1:], -lps[p, 1:].astype(np.float64)))
    return ids[p, 1:][order].tolist(), lps[p, 1:][order].tolist()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=tuple(VERSIONS), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True, help="render.py's output for the family")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=CONTEXT, help="smaller only to try the script on a small model")
    args = p.parse_args()
    rows = json.loads(args.prompts.read_text())
    _capture()
    t0 = time.time()
    llm = LLM(
        model=str(args.checkpoint),
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_logprobs=K,
        max_num_batched_tokens=CHUNK,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        seed=0,
    )
    log: dict[str, Any] = {"load_s": round(time.time() - t0, 1)}
    t = time.time()
    params = SamplingParams(
        max_tokens=CONTINUATION,
        temperature=0.0,
        ignore_eos=True,
        logprobs=K,
        prompt_logprobs=K,
        detokenize=False,
    )
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt"]) for r in rows], params, use_tqdm=False)
    log["generate_s"] = round(time.time() - t, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    segments = sum(len(windows(r["prefix_len"])) for r in rows)
    header = b"C0KLDUMP" + struct.pack("<III", VERSIONS[args.family], segments, K)
    body = [header + REVISIONS[args.family].encode("ascii")]
    set_rows = []
    for index, (row, out) in enumerate(zip(rows, outs, strict=True)):
        prompt, n = row["prompt"], row["prefix_len"]
        tokens = prompt + list(out.outputs[0].token_ids)
        # Prompt rows 0..n-2 predict tokens 1..n-1; decode rows 0..1023 predict tokens n..n+1023.
        prompt_ids, prompt_lps = joined(_kept[index]["prompt"])
        decode_ids, decode_lps = joined(_kept[index]["sample"])
        ids, lps = np.concatenate((prompt_ids, decode_ids)), np.concatenate((prompt_lps, decode_lps))
        if len(tokens) != n + CONTINUATION or ids.shape != (len(tokens) - 1, K + 1):
            raise RuntimeError(f"{row['id']}: {len(tokens)} tokens, log-probabilities {ids.shape}")
        if not np.array_equal(ids[:, 0], np.asarray(tokens[1:])):
            raise RuntimeError(f"{row['id']}: log-probabilities are not of the row's tokens")
        for q in range(n - 1, len(tokens) - 1):
            if top(ids, lps, q)[0][0] != tokens[q + 1]:
                raise RuntimeError(f"{row['id']} position {q}: the greedy token is not the top token")
        for first, count in windows(n):
            body.append(struct.pack("<II", first, count))
            for q in range(first, first + count):
                top_ids, top_lps = top(ids, lps, q)
                body.append(struct.pack("<if", tokens[q + 1], float(lps[q, 0])))
                body.append(struct.pack(f"<{K}i", *top_ids) + struct.pack(f"<{K}f", *top_lps))
        fields = {k: row[k] for k in ("id", "family", "source", "prefix_len")}
        set_rows.append(fields | {"tokens": tokens, "windows": [list(w) for w in windows(n)]})
        print(row["id"], "written", flush=True)
    (args.out / FILES[args.family]).write_bytes(b"".join(body))
    (args.out / f"{args.family}-rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in set_rows))
    log["total_s"] = round(time.time() - t0, 1)
    (args.out / f"{args.family}-log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps(log), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

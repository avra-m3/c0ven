"""Make a KL base with vLLM: the top-1024 log-probabilities at every position of a KL set.

    python generate.py --checkpoint <dir> --revision <40 hex digits> --set <kl-set.jsonl> --out <base.bin>

Runs in vLLM's own environment (modal_app.py). Each segment is one `generate` call. The set is read twice; the first
pass is the base, and a second that differs is written beside it. The dump is version 2 (REFERENCE_OUTPUTS.md, "The
dump format").
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path

from vllm import LLM, SamplingParams, TokensPrompt

K = 1024


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mistral", action="store_true", help="Mistral's config, tokenizer and weight formats")
    args = p.parse_args()
    if len(args.revision) != 40:
        raise SystemExit("--revision: expected 40 hex digits")
    rows = [json.loads(line) for line in args.set.read_text().splitlines()]
    formats = {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}
    t0 = time.time()
    llm = LLM(
        model=str(args.checkpoint),
        dtype="bfloat16",
        max_model_len=4096,
        max_logprobs=K,
        limit_mm_per_prompt={"image": 0} if args.mistral else {"image": 0, "video": 0},
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        seed=0,
        **(formats if args.mistral else {}),
    )
    print(f"load {time.time() - t0:.1f} s", flush=True)
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=K, detokenize=False)

    def read() -> bytes:
        body = [b"C0KLDUMP", struct.pack("<III", 2, len(rows), K), args.revision.encode("ascii")]
        for row in rows:
            tokens = row["tokens"]
            out = llm.generate([TokensPrompt(prompt_token_ids=tokens)], params, use_tqdm=False)[0]
            if len(out.prompt_logprobs) != len(tokens):
                raise RuntimeError(f"{row['id']}: {len(out.prompt_logprobs)} positions for {len(tokens)} tokens")
            body.append(struct.pack("<II", 0, len(tokens) - 1))
            nll = 0.0
            for target, entry in zip(tokens[1:], out.prompt_logprobs[1:], strict=True):
                top = sorted(((v.logprob, i) for i, v in entry.items()), key=lambda x: (-x[0], x[1]))[:K]
                if len(top) != K:
                    raise RuntimeError(f"{row['id']}: {len(top)} log-probabilities")
                nll -= entry[target].logprob
                body.append(struct.pack("<if", target, entry[target].logprob))
                body.append(struct.pack(f"<{K}i", *(i for _, i in top)))
                body.append(struct.pack(f"<{K}f", *(lp for lp, _ in top)))
            print(f"{row['id']}: perplexity {math.exp(nll / (len(tokens) - 1)):.4f}", flush=True)
        return b"".join(body)

    first, second = read(), read()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(first)
    print(f"{len(first)} bytes, sha256 {hashlib.sha256(first).hexdigest()}", flush=True)
    if first != second:
        args.out.with_suffix(".second.bin").write_bytes(second)
        print("the two passes differ", flush=True)
    else:
        print("the two passes gave the same bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

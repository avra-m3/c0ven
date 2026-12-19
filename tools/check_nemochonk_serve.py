"""Greedy text throughput scenarios for tools.check.Client on a running Nano server."""

import json
import os
from pathlib import Path

from frontend.template import Conversation, TekkenTemplate
from frontend.tokenizer import decode, encode, from_json
from tools.check import Client, Run, meminfo_gib
from tools.check_nemochonk_load import swap_pages


def prompts(model: Path, size: int, slots: int) -> list[tuple[str, dict[str, object]]]:
    """Build one text request per slot using the checkpoint tokenizer. Raise if the exact size cannot be met."""
    tk = from_json(model / "tekken.json")
    template = TekkenTemplate(tk)
    source = Path("docs/DESIGN.md").read_text()
    requests: list[tuple[str, dict[str, object]]] = []
    audiences = ("engineers", "students", "teachers", "designers", "scientists", "managers", "analysts", "developers")
    if not 1 <= slots <= len(audiences):
        raise ValueError("expected 1 to 8 writers")
    for i, audience in enumerate(audiences[:slots]):
        instruction = (
            f"Write a detailed 2000-word tutorial for {audience} on building an inference server. "
            "Use the following excerpt as a starting point. Include ten numbered sections with worked examples, "
            "pseudocode and practical exercises. Explain each concept from first principles.\n\n"
        )
        ids = encode(tk, source[source.index("## 1. The parts") :])
        for n in range(size - 1, 0, -1):
            text = instruction + decode(tk, ids[i * 500 : i * 500 + n])
            messages = [{"role": "user", "content": text}]
            if len(template.ids(Conversation(messages, reasoning_effort="low"))) == size:
                break
        else:
            raise ValueError(f"cannot construct {size}-token request")
        requests.append((audience, dict(model="nano", messages=messages, reasoning_effort="low", max_tokens=257)))
    return requests


def measure(out: Path, cases: dict[int, list[tuple[str, dict[str, object]]]], repeats: int, floor: int) -> None:
    """Measure served cases on port 8080. Write raw records to out. Reject short responses, reuse or low free GiB."""
    os.environ["CHECK_STREAM_TIMING"] = "1"
    with (out / "requests.jsonl").open("x") as log:
        for rep in range(repeats):
            for size, bodies in cases.items():
                if meminfo_gib() < floor:
                    raise RuntimeError("host memory floor")
                run = Run(rep, "B", str(len(bodies)), (str(size),))
                client = Client(8080, run, lambda rec: print(json.dumps(rec), file=log, flush=True))
                start = client.get("/metrics")[1]["core"]
                before = swap_pages()
                results = client.together(str(size), "text", bodies)
                after = swap_pages()
                end = client.get("/metrics")[1]["core"]
                delta = {k: end[k] - start[k] for k in ("steps", "step_rows", "prompt_rows", "window_rows")}
                stats = dict(core=delta, swap=[y - x for x, y in zip(before, after, strict=True)], results=results)
                (out / f"{size}-{rep}.json").write_text(json.dumps(stats))
                print(size, rep, delta, stats["swap"])
                if run.failures or any(
                    not r
                    or r["prompt_tokens"] != size
                    or r["tokens"] != 257
                    or r["finish"] != "length"
                    or r["usage"]["prompt_tokens_details"]["cached_tokens"]
                    for r in results
                ):
                    raise RuntimeError(f"invalid served sample: {run.failures}")

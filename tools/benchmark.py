"""Time one running C0ven server before a pull request. See docs/BENCHMARKS.md."""

import argparse
import hashlib
import http.client
import json
import signal
import statistics
from pathlib import Path
from types import FrameType
from typing import cast

from tools import check
from tools.check import Rec

_STORY = Path(__file__).resolve().parents[1] / "reference/kl-text/english.txt"
_LIMIT = 128
_ROUNDS = 3


def _cases() -> dict[str, check.Body]:
    def chat(*turns: str) -> check.Body:
        return {
            "messages": [{"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(turns)],
            "max_tokens": _LIMIT,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    return {
        "follow-up": chat(
            "I'm running a repair café at the library on Saturday. How can we avoid a long queue?",
            "Give visitors a numbered ticket at the door. A volunteer can sort repairs by type while people wait.",
            "We only have two volunteers and one workbench. Write a friendly sign for the door explaining "
            "how to join the queue, what to bring and what happens if we run out of time. We close at 4 pm.",
        ),
        "code": chat(
            """Our calendar shows overlapping meetings as separate busy periods. This Python function
takes (start, end) pairs in minutes after midnight. They can arrive in any order.

def busy_periods(meetings):
    result = []
    for start, end in sorted(meetings):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result

For [(540, 660), (555, 570), (600, 690)] I expect [(540, 690)].
Explain the bug, show the smallest fix and write a regression test. Keep touching meetings merged."""
        ),
        "summary": chat(
            "Write a paragraph for a book club newsletter summarizing this story. Explain how Maren discovers "
            "what happened at Hessel and why the last scene matters. Use only details from the story.\n\n"
            + _STORY.read_text(encoding="utf-8")
        ),
    }


def _get(client: check.Client, path: str) -> Rec:
    status, data = client.get(path, timeout=5)
    if status != 200 or not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON from a ready C0ven server (HTTP {status})")
    return cast(Rec, data)


def _sample(name: str, response: check.Response, limit: int) -> Rec:
    row, stream = response.row, response.stream
    if row["bad"]:
        raise ValueError(f"{name}: {'; '.join(row['bad'])}")
    if not response.done or row["finish"] not in ("length", "stop"):
        raise ValueError(f"{name}: incomplete or unexpected stream")
    details = (response.usage or {}).get("prompt_tokens_details")
    cached = cast(Rec, details).get("cached_tokens") if isinstance(details, dict) else None
    if type(cached) is not int or cached != 0:
        raise ValueError(f"{name}: expected zero cached tokens, got {cached!r}")
    prompt, tokens = row["prompt_tokens"], stream.completion_tokens
    if type(prompt) is not int or prompt <= 0 or tokens is None or not 1 <= tokens <= limit:
        raise ValueError(f"{name}: invalid token counts")
    if row["finish"] == "length" and tokens != limit:
        raise ValueError(f"{name}: output cut short; check the server context")
    if not stream.arrivals_ns:
        raise ValueError(f"{name}: empty response")
    if name == "warm-up":
        return {}
    rate = row["decode_tps"]
    if tokens < 2 or not rate:
        raise ValueError(f"{name}: need at least two tokens and a positive first-to-last output interval")
    return {
        "case": name,
        "input_sha256": hashlib.sha256(response.request).hexdigest(),
        "output_sha256_16": row["sha"],
        "prompt_tokens": prompt,
        "output_tokens": tokens,
        "finish": row["finish"],
        "ttft_ms": row["ttft"] * 1000,
        "tpot_ms": 1000 / rate,
        "e2e_ms": (stream.arrivals_ns[-1] - stream.send_ns) / 1e6,
        "decode_tps": rate,
    }


def _run(port: int) -> Rec:
    cases = _cases()
    client = check.Client(port, check.Run(1, "B", "benchmark", tuple(cases)), lambda _: None)
    props = _get(client, "/props")
    engine = props["engine"]
    if engine.get("checkpoints") != "0":
        raise ValueError("start a dedicated server with --engine-arg=--checkpoints=0")
    before = _get(client, "/metrics")
    if before["busy"] or before["engine"]["pid"] != engine["pid"]:
        raise ValueError("need one idle server")

    warm = check.warmup_body()
    _sample("warm-up", client.exchange("warm-up", "alone", "warm-up", warm), warm["max_tokens"])
    samples: list[Rec] = []
    names = list(cases)
    start = end = 0
    for _ in range(_ROUNDS):
        for name in names:
            response = client.exchange(name, "alone", name, cases[name])
            if not samples:
                start = response.stream.send_ns
            samples.append(_sample(name, response, _LIMIT))
            end = response.stream.arrivals_ns[-1]
        names = names[1:] + names[:1]

    after = _get(client, "/metrics")
    requests = after["totals"]["requests"] - before["totals"]["requests"]
    if after["busy"] or after["engine"]["pid"] != engine["pid"] or requests != len(samples) + 1:
        raise ValueError("the server changed or handled other traffic during the benchmark")
    seconds = (end - start) / 1e9
    return {
        "model": Path(props["model_path"]).name,
        "backend": engine["backend"],
        "arch": engine["arch"],
        "cards": int(engine["cards"]),
        "context": props["context"],
        "slots": int(engine["slots"]),
        "concurrency": 1,
        "checkpoints": 0,
        "rounds": _ROUNDS,
        "max_tokens": _LIMIT,
        "seconds": seconds,
        "output_tps": sum(s["output_tokens"] for s in samples) / seconds,
        "samples": samples,
    }


def _table(report: Rec) -> str:
    samples: list[Rec] = report["samples"]
    lines = [
        f"{report['model'] or report['arch']} ({report['backend']}), {report['cards']} card(s), "
        f"{report['slots']} slot(s), context {report['context']}. One request at a time.",
        f"{report['rounds']} rounds, up to {report['max_tokens']} tokens per reply, median (min-max).",
        "",
        "| Task | In | Out | TTFT (ms) | TPOT (ms) | End to end (ms) | Decode (tok/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def span(values: list[float], digits: int) -> str:
        middle = f"{statistics.median(values):.{digits}f}"
        if min(values) == max(values):
            return middle
        return f"{middle} ({min(values):.{digits}f}-{max(values):.{digits}f})"

    fields = {"prompt_tokens": 0, "output_tokens": 0, "ttft_ms": 1, "tpot_ms": 2, "e2e_ms": 1, "decode_tps": 1}
    for name in dict.fromkeys(s["case"] for s in samples):
        rows = [s for s in samples if s["case"] == name]
        cells = [span([s[key] for s in rows], digits) for key, digits in fields.items()]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend(
        ["", f"{len(samples)} requests in {report['seconds']:.2f} s, {report['output_tps']:.1f} output tok/s."]
    )
    return "\n".join(lines)


def main() -> None:
    """Print a completed local run or exit nonzero on timeout, server or sample errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="localhost port (default 8080)")
    parser.add_argument("--timeout", type=int, default=120, help="whole run in seconds (default 120)")
    parser.add_argument("--json", action="store_true", help="print individual samples as JSON instead of Markdown")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 86400:
        parser.error("expected port 1-65535 and timeout 1-86400 seconds")

    def expired(signum: int, frame: FrameType | None) -> None:
        raise RuntimeError(f"benchmark exceeded {args.timeout} seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.timeout)
    try:
        report = _run(args.port)
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"benchmark: {exc}\n")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    print(json.dumps(report, indent=2) if args.json else _table(report))


if __name__ == "__main__":
    main()

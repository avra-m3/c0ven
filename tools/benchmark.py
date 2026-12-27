"""Time one running C0ven server before a pull request. See docs/BENCHMARKS.md."""

import argparse
import hashlib
import http.client
import json
import math
import signal
import statistics
from pathlib import Path
from types import FrameType
from typing import cast

from tools import check
from tools.check import Rec

_DATA = Path(__file__).resolve().parents[1] / "reference/benchmark"
_PREFIXES = {
    "writing": "",
    "math": "Explain how to solve this problem, then give the answer.\n\n",
    "code": "Complete this Python function to match its docstring. Explain your approach.\n\n",
    "summary": "Summarize this bill in plain English. Who would be affected, and what would change?\n\n",
}
_LIMIT = 128
_PER_TASK = 5
# Two-sided 95% Student t critical values, indexed by pass count (df = count - 1).
_CRITICAL = {5: 2.776445, 10: 2.262157, 20: 2.093024}


def _cases() -> dict[str, list[tuple[str, check.Body]]]:
    cases: dict[str, list[tuple[str, check.Body]]] = {}
    for task, prefix in _PREFIXES.items():
        path = _DATA / f"{task}.jsonl"
        rows: list[Rec] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if (
            len(rows) != _PER_TASK + 1
            or len({row["id"] for row in rows}) != len(rows)
            or len({row["text"] for row in rows if row["text"].strip()}) != len(rows)
        ):
            raise ValueError(f"{path.name}: expected {_PER_TASK} distinct prompts and a separate warm-up")
        cases[task] = [
            (
                str(row["id"]),
                {
                    "messages": [{"role": "user", "content": prefix + row["text"]}],
                    "max_tokens": 16 if i == _PER_TASK else _LIMIT,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            for i, row in enumerate(rows)
        ]
    return cases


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

    def engine_rate(key: str) -> float | None:
        value = (response.usage or {}).get(key)
        if value is None:
            return None
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}: invalid {key}")
        return value

    return {
        "case": name,
        "engine_prompt_tps": engine_rate("prompt_tokens_per_sec"),
        "engine_decode_tps": engine_rate("completion_tokens_per_sec"),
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


def _estimate(passes: list[float]) -> Rec:
    mean = statistics.fmean(passes)
    if len(passes) == 1:
        return dict(mean=mean, sd=None, ci95=None)
    sd = statistics.stdev(passes)
    half = _CRITICAL[len(passes)] * sd / math.sqrt(len(passes))
    return dict(mean=mean, sd=sd, ci95=[mean - half, mean + half])


_FIELDS = ("ttft_ms", "tpot_ms", "e2e_ms", "decode_tps", "engine_prompt_tps", "engine_decode_tps")


def _summarize(samples: list[Rec], repetitions: int) -> Rec:
    # The sampling unit is a pass over the fixed prompts, not a request or token.
    tasks: Rec = {}
    for task in _PREFIXES:
        rows = [s for s in samples if s["case"] == task]
        groups = [[s for s in rows if s["pass"] == n] for n in range(1, repetitions + 1)]
        metrics: Rec = {}
        for key in _FIELDS:
            if any(s[key] is None for s in rows):
                metrics[key] = None
            else:
                metrics[key] = _estimate([statistics.fmean(s[key] for s in group) for group in groups])
        for key in ("prompt_tokens", "output_tokens"):
            lengths = [s[key] for s in rows]
            metrics[key] = [min(lengths), max(lengths)]
        tasks[task] = metrics
    return tasks


def _run(port: int, repetitions: int) -> Rec:
    cases = _cases()
    client = check.Client(port, check.Run(1, "B", "benchmark", tuple(cases)), lambda _: None)
    props = _get(client, "/props")
    engine = props["engine"]
    if engine.get("checkpoints") != "0":
        raise ValueError("start a dedicated server with --engine-arg=--checkpoints=0")
    before = _get(client, "/metrics")
    if before["busy"] or before["engine"]["pid"] != engine["pid"]:
        raise ValueError("need one idle server")

    for task, prompts in cases.items():
        _, body = prompts[-1]
        _sample("warm-up", client.exchange("warm-up", "alone", task, body), body["max_tokens"])

    samples: list[Rec] = []
    rates: list[float] = []
    start = end = 0
    for rep in range(repetitions):
        pass_start = tokens = 0
        # Different strides vary the neighbouring prompts. Each prompt visits all five groups in five passes.
        order = list(enumerate(cases, 1))
        for i in range(_PER_TASK):
            for stride, task in order:
                pid, body = cases[task][(i + rep * stride) % _PER_TASK]
                # HumanEval IDs contain a slash, which the request ID header does not allow.
                response = client.exchange(task, "alone", pid.replace("/", "-"), body)
                sample = _sample(task, response, _LIMIT)
                if not samples:
                    start = response.stream.send_ns
                if not tokens:
                    pass_start = response.stream.send_ns
                samples.append({**sample, "id": pid, "pass": rep + 1})
                tokens += sample["output_tokens"]
                end = response.stream.arrivals_ns[-1]
            order = order[1:] + order[:1]
        rates.append(tokens * 1e9 / (end - pass_start))

    after = _get(client, "/metrics")
    requests = after["totals"]["requests"] - before["totals"]["requests"]
    if after["busy"] or after["engine"]["pid"] != engine["pid"] or requests != len(samples) + len(cases):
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
        "repetitions": repetitions,
        "max_tokens": _LIMIT,
        "seconds": seconds,
        "output_tps": sum(s["output_tokens"] for s in samples) / seconds,
        "pass_output_tps": rates,
        "throughput": _estimate(rates),
        "tasks": _summarize(samples, repetitions),
        "samples": samples,
    }


def _table(report: Rec) -> str:
    def estimate(stat: Rec | None, digits: int = 1) -> str:
        if stat is None:
            return "-"
        mean = stat["mean"]
        value = f"{mean:.{digits}f}"
        if stat["ci95"] is not None:
            half = stat["ci95"][1] - mean
            value += f" ± {half:.2g}" if 0 < half < 1 else f" ± {half:.{digits}f}"
        return value

    def span(bounds: list[int]) -> str:
        lo, hi = bounds
        return str(lo) if lo == hi else f"{lo}-{hi}"

    reps = report["repetitions"]
    lines = [
        f"{report['model'] or report['arch']} ({report['backend']}), {report['cards']} card(s), "
        f"{report['slots']} slot(s), context {report['context']}. One request at a time.",
        f"Mean ± approximate 95% CI half-width across {reps} passes of the same prompts."
        if reps > 1
        else "One pass, means only. No confidence intervals.",
        "",
        "| Task | In | Out | TTFT (ms) | TPOT (ms) | End to end (ms) | Engine prompt (tok/s) | Engine decode (tok/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, m in report["tasks"].items():
        lines.append(
            f"| {task} | {span(m['prompt_tokens'])} | {span(m['output_tokens'])} | {estimate(m['ttft_ms'])} "
            f"| {estimate(m['tpot_ms'], 2)} | {estimate(m['e2e_ms'])} | {estimate(m['engine_prompt_tps'])} "
            f"| {estimate(m['engine_decode_tps'])} |"
        )
    throughput = report["throughput"]
    summary = (
        f"{len(report['samples'])} requests in {report['seconds']:.2f} s. "
        f"Mean pass throughput: {estimate(throughput)} output tok/s."
    )
    if throughput["ci95"] is not None:
        relative = (throughput["ci95"][1] - throughput["mean"]) / throughput["mean"]
        summary += f" CI half-width: {relative * 100:.2g}% of the mean."
    lines.extend(["", summary])
    return "\n".join(lines)


def main() -> None:
    """Print a completed local run or exit nonzero on timeout, server or sample errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="localhost port (default 8080)")
    parser.add_argument(
        "-r", "--repetitions", type=int, choices=(1, *_CRITICAL), default=5, help="complete passes (default 5)"
    )
    parser.add_argument("--timeout", type=int, help="whole run in seconds (default 120 times the number of passes)")
    parser.add_argument("--json", action="store_true", help="print individual samples as JSON instead of Markdown")
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 120 * args.repetitions
    if not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 86400:
        parser.error("expected port 1-65535 and timeout 1-86400 seconds")

    def expired(signum: int, frame: FrameType | None) -> None:
        raise RuntimeError(f"benchmark exceeded {args.timeout} seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.timeout)
    try:
        report = _run(args.port, args.repetitions)
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"benchmark: {exc}\n")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    print(json.dumps(report, indent=2) if args.json else _table(report))


if __name__ == "__main__":
    main()

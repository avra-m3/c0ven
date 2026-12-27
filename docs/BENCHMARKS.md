# Benchmarks

Use the [benchmark client](../tools/benchmark.py) to time a single user on an idle C0ven server. It is optional
before a pull request. It needs no second build, reference outputs or data download.

## Run it

Before a pull request, start the server from the [built checkout](DEVELOPING.md#build) you want to test.
Set `MODEL` to the first GGUF shard or the checkpoint directory. Use IQ3_S for the default run.

```bash
uv run --locked python -m frontend --model "$MODEL" --slots 1 --engine-arg=--checkpoints=0
```

For Docker, use [your local image](../README.md#building-from-source) in the quick start and append
`--engine-arg=--checkpoints=0`. This makes the server read each prompt in full. Leave drafting and expert
placement at their usual settings. Wait for `/health` to return 200.

In a second shell, run the client from the checkout on the same machine with the
[Python tools](DEVELOPING.md#tools) installed:

```bash
uv run --locked python -m tools.benchmark
```

The client connects to `127.0.0.1:8080`. Set `--port` for a different port. The Markdown table fits in a pull
request. For individual samples, use `--json` instead:

```bash
uv run --locked python -m tools.benchmark --json > /tmp/benchmark.json
```

The time limit is 120 seconds for the whole client run, including warm-up. Set `--timeout` in seconds to change
it. The client checks the server's request count before and after the run. A timeout, extra traffic, a cache hit
or an invalid stream gives a nonzero exit and no report. The client does not retry or restart the server.

## Workload

One warm-up request, capped at 16 output tokens, does not count. The client then sends these requests one at a
time for three rounds. It rotates the order so each task runs first once.

| Task | Request |
| --- | --- |
| `follow-up` | Turn queueing advice from a previous reply into a sign for a repair café with limited staff. |
| `code` | Fix a Python function that merges overlapping meetings and write a regression test. |
| `summary` | Summarize [The Lighthouse Keeper's Ledger](../reference/kl-text/english.txt) for a book club. |

Every request streams through `/v1/chat/completions` at temperature zero with `enable_thinking` set to false
([Nano interprets this as low effort](MODEL_FILES.md#nemochonk-nano)). Each measured reply can end naturally
or at 128 tokens. The table shows actual input and output token counts from the server. JSON includes the
finish reason, the request body's SHA-256 and the first 16 hex digits of the reply text's SHA-256. These let
you spot different replies of the same length without storing prompt or reply text.

## Read the results

Each row gives the median and range of the three samples for that task. The client uses a monotonic clock and
the [streaming latency definitions](https://docs.nvidia.com/nim/benchmarking/llm/metrics). An output is a
nonempty text or reasoning delta. Empty role chunks, usage and the end marker do not count as output.

| Column | What it measures |
| --- | --- |
| TTFT | Milliseconds from sending the request to the first output. This includes queuing and prompt processing. |
| TPOT | Milliseconds from first to last output divided by the output token count minus one. A chunk can carry several tokens. |
| End to end | Milliseconds from sending the request to the last output. |
| Decode | Output tokens per second after the first token: `1000 / TPOT` for each sample. |

The rate below the table counts all nine replies' tokens over the time from the first measured send to the
last output. It includes time spent reading prompts. A reply needs at least two tokens and a positive interval
between the first and last output to give a decode rate.

Keep the commit, model file, drafter, hardware and server flags with the table. Check lengths before comparing
rows. Short replies say little about long generations or concurrent load. For a speed claim, use
[the before-and-after checks](TESTING.md#checking-a-change) on fresh processes.

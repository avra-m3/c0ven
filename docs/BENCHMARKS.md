# Benchmarks

The [whole-answer tests](#whole-answers) time two everyday requests.
The [benchmark client](../tools/benchmark.py) runs a separate [short test](#short-replies)
on one idle C0ven server. Its prompts come with the checkout. The test is optional before a pull request.

## One or two B60s

The tests use one or two Intel Arc Pro B60s in [the same PC](measurements/MEASUREMENTS.md#the-test-machine).
Each model runs with drafting off, with multi-token prediction (MTP) and with DFlash 2.
The [README](../README.md#benchmarks) shows DFlash 2, the drafter included in the
[model download](MODEL_FILES.md#getting-the-files).

### Whole answers

The [weekend plan](measurements/MEASUREMENTS.md#2027-01-02-b60-kyoto) starts with a short question.
The [book summary](measurements/MEASUREMENTS.md#2027-01-02-b60-book) includes the entire novel in each request.
The tables give the wait for the first text, total time and actual answer length. A model can
finish sooner by writing less. The tests do not grade the answers.

In the README, both charts use the same time scale. Each bar changes color at the median wait
for first text and ends at the median total time.

The [engine](#read-the-results) measures reading and writing separately. The chart below shows
the writing rate after the first token. Models can split the same words into different numbers of tokens.

[![Median output tokens per second and range for the plan and book summary, on one and two B60s with drafting off, MTP and DFlash 2.](images/benchmark-writing.svg)](measurements/MEASUREMENTS.md#2027-01-02-b60-kyoto)

#### Repeat the requests

To repeat the examples, use the [server settings below](#compare-drafting-settings) with
`--context 49152` in place of `--context 8192`. The measurements use the
[streaming client in `tools/check.py`](../tools/check.py) on the same machine as the server.

Send one user message per request to `/v1/chat/completions` with no chat history.
Set `temperature` to 0, `stream` and `stream_options.include_usage` to true, and
`chat_template_kwargs.enable_thinking` to false ([low effort on Nano](MODEL_FILES.md#nemochonk-nano)).
Warm up once with “What is the capital of France?” and a limit of 16 tokens. Then set
`max_tokens` to 4096 and send the following pair five times, one request at a time.

For the weekend plan, send:

> Plan a two-day weekend in Kyoto for two first-time visitors who like gardens, local food and
> walking. Give a practical morning, afternoon and evening plan for each day. Include how to get
> around and one rainy-day alternative. Write about 500 words in plain English, without tables.

For the book summary, send:

> Here is the text of Alice’s Adventures in Wonderland by Lewis Carroll.
>
> [Book text]
>
> Write a summary of about 300 words in plain English for a book club. Cover the beginning, middle and
> ending of the story. Explain how Alice changes along the way.

Replace `[Book text]` with [Project Gutenberg’s plain text](https://www.gutenberg.org/files/11/11-0.txt)
of Lewis Carroll’s *Alice’s Adventures in Wonderland*. Use UTF-8 with LF line breaks.
Start at the line equal to `CHAPTER I.` after the contents. Stop before `THE END`.
Trim outer whitespace and keep the line breaks inside the book. Leave one blank line on either side
of the book. The inserted text has SHA-256
`cc405b17285cfd208b77b40e98a4e4b1f7a2572ed9346493df27297145ab8bd1`.

Start the clock just before sending each request. First text is when the client receives the first
`delta.content` chunk with a letter or digit. A Markdown heading marker or a reasoning chunk does
not start the answer. Total time ends when the client reads `[DONE]`. Both times include reading the prompt.

Check for `finish_reason: stop` and zero cached prompt tokens in each stream.
Read `completion_tokens_per_sec` and `prompt_tokens_per_sec` from `usage` for the writing and
reading rates.
Count words in the joined answer text. A word is a run of letters or numbers, including internal
apostrophes and hyphens. Report the median of each measure and the range over the five replies.

### Short replies

The client limits output to 128 tokens. On the B60s,
[1,703 of 1,800 replies](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines) stop because of that limit.
Use these results to compare output rates on a fixed set of prompts.

[![Output tokens per second, including prompt time, with a 128-token limit. One and two B60s with drafting off, MTP and DFlash 2.](images/benchmarks.svg)](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines)

The next chart shows mean time from sending a request to the last output, even when the client
cuts the answer short. On [one B60 with Nano](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines-nano),
DFlash 2 gives an earlier first token than drafting off, but the last token arrives later.
In the build used for these charts, Nano verifies one row at a time on one card.
The [verification comparison](measurements/MEASUREMENTS.md#2027-01-02-nano-verification)
measures the effect of grouping those rows with the same drafter on both builds.

[![Mean seconds to the last output by model, card count, drafting setting and task, with a 128-token limit.](images/benchmark-latency.svg)](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines-tasks)

### Compare drafting settings

Use the [measured build and model files](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines).
Set `MODEL` to the first GGUF shard or Nano's indexed checkpoint directory. Set `DFLASH` to the
directory with `config.json` and `model.safetensors` for that model:
[Qwen4](MODEL_FILES.md#qwen4-35b-a3b), [Flash-Next](MODEL_FILES.md#the-dflash-2-drafter)
or [Nano](MODEL_FILES.md#nemochonk-nano). Use the full vocabulary, without a
[`draft-vocab.u32` map](MODEL_FILES.md#a-smaller-dflash-output-vocabulary).

Set `ENGINE_CACHE_DIR` to a new empty directory for each server. This example uses one card,
[reserved huge pages](OPTIONS.md#reserved-huge-pages) and DFlash 2:

```bash
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZE_AFFINITY_MASK=0 uv run --locked python -m frontend \
  --model "$MODEL" --context 8192 --slots 1 --engine-arg=--checkpoints=0 \
  --engine-arg=--hugepages --metrics-log 3600 --engine-arg=--draft-dir="$DFLASH"
```

For the other settings, replace the last argument:

| Setting | Argument |
| --- | --- |
| Drafting off | `--no-draft` |
| Qwen4 or Flash-Next MTP | `--engine-arg=--draft-dir="$MTP"`, where `MTP` is the model's [raw BF16 directory](MODEL_FILES.md#the-mtp-layer) |
| Nano MTP | `--engine-arg=--draft-dir="$MODEL"`, with the DFlash files in a separate directory |

For two cards, set `ZE_AFFINITY_MASK=0,1`. For all three two-card Nano runs, also set
`ENGINE_NO_P2P=1` so the cards [exchange data through host memory](adr/0080-peer-exchanges-fall-back-to-host-memory.md).

For the [short test](#short-replies), wait for `/health` to return 200. Run the client in a second
terminal. The timeout below is for Nano.
Use `--timeout 1200` for the Qwen models.

```bash
uv run --locked python -m tools.benchmark -r 5 --timeout 2400 --json
```

Check the card count in the report. In [`/metrics`](API.md), `totals.drafts` counts verified draft
tokens, including warm-ups. It should be positive with drafting and zero with `--no-draft`.
The [engine results](measurements/MEASUREMENTS.md#2027-01-01-b60-baselines-engine) exclude warm-ups.
They count proposals from MTP or DFlash 2 separately from copies of earlier text.

## Run it

Start the server from the [built checkout](DEVELOPING.md#build) you want to test. Set `MODEL` to the first
GGUF shard or the checkpoint directory. Use IQ3_S for the default run.

```bash
uv run --locked python -m frontend --model "$MODEL" --slots 1 --engine-arg=--checkpoints=0
```

For Docker, use [your local image](../README.md#building-from-source) in the quick start and append
`--engine-arg=--checkpoints=0`. This makes the server read each prompt in full. Leave drafting and expert
placement at their usual settings. Wait for `/health` to return 200.

From the checkout on the same machine, with the [Python tools](DEVELOPING.md#tools) installed:

```bash
uv run --locked python -m tools.benchmark -r 1  # quick check, 20 requests
uv run --locked python -m tools.benchmark       # five passes, 100 requests
```

Choose one command. The client prints a Markdown table. Add `--json` for the full report instead, or
`--port` to change the port from `127.0.0.1:8080`. For a longer run, choose 10 or 20 passes:

```bash
uv run --locked python -m tools.benchmark -r 10 --json > /tmp/benchmark.json
```

The deadline for the whole run, including warm-up, is 120 seconds times the pass count. Override it with
`--timeout` in seconds. A timeout, other requests on the server, a cache hit or an invalid stream gives a
nonzero exit and no report. The client does not retry.

## Workload

Each pass sends five prompts from each of four open datasets. The [sample and licences](../reference/benchmark/)
give the source revisions, row IDs and selection rule.

| Task | Source | Request |
| --- | --- | --- |
| `writing` | MT-Bench | Answer the first turn of a writing request. |
| `math` | GSM8K | Explain and solve a word problem. |
| `code` | HumanEval | Complete a Python function from its docstring and explain the approach. |
| `summary` | BillSum | Summarize a US bill and say who it affects. |

The client warms up once per task with a separate prompt capped at 16 output tokens. These four requests
do not count. Each pass then sends the same 20 prompts, one at a time, in five groups. Each group contains
all four tasks in rotating order. Over five passes each prompt visits each group once.

Requests stream through `/v1/chat/completions` at temperature zero with `enable_thinking` set to false
([Nano interprets this as low effort](MODEL_FILES.md#nemochonk-nano)). Replies end naturally or at 128 tokens.
The benchmark times replies. It does not grade answers or execute generated code.

## Read the results

The client uses a monotonic clock and the [streaming latency definitions](https://docs.nvidia.com/nim/benchmarking/llm/metrics).
Output starts and ends with the first and last nonempty text or reasoning chunks. Empty role chunks, usage
and the end marker do not count as output.

| Column | What it measures |
| --- | --- |
| In, Out | Ranges of prompt and output token counts from the server. |
| TTFT | Milliseconds from sending the request to the first output, including queueing and prompt processing. |
| TPOT | Milliseconds from first to last output divided by the output token count minus one. A chunk can carry several tokens. |
| End to end | Milliseconds from sending the request to the last output. |
| Engine prompt | Prompt tokens per second from admission to the first token, timed by the engine. |
| Engine decode | Output tokens after the first per second from the first token to completion, timed by the engine. |

A timed reply needs at least two tokens and a positive interval between the first and last output. A dash means
the server omitted the rate for at least one request in that row. Pass throughput counts all output tokens
over the time from the first send to the last output of the pass. It includes prompt processing.

JSON includes the individual samples, client decode rate (`1000 / TPOT`), pass throughputs and whole-run
throughput (`output_tps`). Check token counts, finish reasons and hashes before comparing results. Each sample
identifies the source row and pass. It stores the request body's SHA-256 and the first 16 hex digits of the
reply text's SHA-256 without the text.

## How much to trust a number

Like [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md#syntax),
the client warms up and defaults to five repetitions. Its unit of work is a pass over chat requests.
The synthetic prompt and generation tests in llama-bench exclude tokenization and sampling. Their rates
are not comparable to served requests.

For each metric the client averages the five requests per task within each pass. It reports the mean of
those pass averages and an approximate [95% confidence interval](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).
Throughput uses one rate per pass. The number after ± is the [Student t critical value](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm)
for `n - 1` degrees of freedom times the sample standard deviation divided by `sqrt(n)`, where `n` is the
number of passes. JSON gives the standard deviation and both interval bounds. One pass gives means only.

The interval describes repeatability on these prompts and this server. It assumes independent, roughly
normal pass results. Drift or correlation between passes can make it too narrow. Use a pilot run to choose
the pass count before measuring. If the throughput half-width as a percentage of the mean is as large as
the change you care about, the estimate is too imprecise to resolve it.

Keep the commit, model file, drafter, hardware and server flags with the report. More passes do not test
other prompts or concurrent users. A single build cannot establish a speedup. Compare builds with the
[fresh-process checks in ABBA order](TESTING.md#checking-a-change).

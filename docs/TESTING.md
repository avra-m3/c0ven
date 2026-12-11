# Testing

How each part of the engine is checked, against what, where, and in how long.

End to end, the reference is Qwen's BF16 checkpoint read by vLLM on the KL set
([ADR-0054](adr/0054-the-bf16-checkpoint-is-the-end-to-end-reference.md)); for layers and kernels it is llama.cpp's CPU
backend at `3cf0325` and ggml ([ADR-0012](adr/0012-correctness-reference.md)). Both are described in the
[reference outputs](measurements/REFERENCE_OUTPUTS.md). Tests use `pytest`, `numpy` to compare tensors, and plain
executables under `ctest` for the core's unit tests ([ADR-0004](adr/0004-write-or-reuse.md)).

Level Zero has no CPU device, so every kernel test needs a GPU card: a Battlemage, B60 or
[B65](measurements/MEASUREMENTS.md#2026-11-12-arc-pro-b65), or an Alchemist, Arc A770
([ADR-0001](adr/0001-level-zero-from-scratch.md), [ADR-0082](adr/0082-intel-arc-alchemist-support.md)).
"The machine" means [the test machine](measurements/MEASUREMENTS.md#the-test-machine).

## The levels

The full-model core tests (`batch_test`, `pack_test`, `dflash_test`, `kl_test`, `encoder_test` and `api_test`)
request reserved huge pages for the expert arena, as the served configurations of `tools/check.py` do. They need
enough free reserved pages for the whole arena. CTest fails a run if the allocator reports falling back to ordinary
memory, even when its numerical comparisons pass. Run these tests through CTest so this check applies. With `ctest
-V`, each load reports how many arena pieces use reserved huge pages; every piece must use them. Missing model or
reference files still skip a test.

| Level | Checks | Against | Runs on | Time limit |
| --- | --- | --- | --- | --- |
| 1. Host | Python: the scheduler, admission, sequence state, the memory plan, the tensor table, the protocol, the front end on the mock engine ([ADR-0022](adr/0022-two-processes-python-and-cpp.md)). C++: layouts shared across the C ABI, ring buffers, the arena's free list | values written in the test; the C ABI's struct sizes and offsets, from both sides; ggml, for the quantised types' tables and CPU dot products | anywhere, no card | 30 s |
| 2. Wrapper | each Intel builtin in [ADR-0003](adr/0003-kernel-language.md)'s header (block reads, DPAS, sub-group shuffles) | results written in the test ([record](measurements/MEASUREMENTS.md#2026-10-11-kernel-spike)) | the machine | 1 min |
| 3. Kernel | each kernel on fixed inputs: every expert type's decode, the dense products, DeltaNet, attention, the indexer, norms, sampling | ggml's CPU code for the same operation, through the pinned ggml, or a double-precision reference in the test | the machine | 5 min |
| 4. Layer | one whole block of the model on fixed inputs. Only the image encoder has one | llama.cpp's rows for the same images ([record](measurements/MEASUREMENTS.md#2026-10-17-encoder-reference)) | the machine | 10 min |
| 5. End to end | the tokenizer; top-1 agreement, mean and p99 KL and perplexity on the KL set, teacher-forced | the reference prompts and the BF16 base dump ([REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-kl-set)) | the machine | 30 min |
| 6. Determinism | a request gives the same tokens alone, in a window, batched and packed with other prompts, with [ADR-0016](adr/0016-how-a-change-is-judged.md)'s switches set (no PCIe share of the misses, no adaptive swaps, no prefetching, no prompt cache). Also two runs of one request, and the CPU's misses on 8 and 16 workers | the same request run alone | the machine | 30 min |
| 7. Performance | accepted tokens and wall time per window ([ADR-0016](adr/0016-how-a-change-is-judged.md)); decode and prompt tokens/s at 4K against [ADR-0019](adr/0019-performance-target.md)'s target | the latest [measurements](measurements/MEASUREMENTS.md), before and after alternating (ABBA) on fresh processes, 1 to 3 rounds as [checking a change](#checking-a-change) says, medians and ranges ([method](measurements/MEASUREMENTS.md#how-the-numbers-were-taken)) | the machine, set up as the method's step 1 says | about 30 min |

Levels 1-3 run on every change. Levels 4-6 run on every change to a kernel, the decode loop, the memory system or the
scheduler. Level 7 runs on every change that claims to be faster.

Level 7 counts only once level 6 passes, because a faster run that changes the tokens computes something else. A
change fails level 7 if its median wall time per window is worse than before by more than the spread of the "before"
runs, or if accepted tokens per window drop at all with the switches set. Its record says which.

The tests that exist ([DEVELOPING.md](DEVELOPING.md#tests) describes each):

| Level | Tests | Missing |
| --- | --- | --- |
| 1 | `tests/host/`, `gguf_test`, `direct_test`, `mrope_test`, `yarn_test`, `experts_test`, `quant_test`, `cpu_experts_test`, `row_cache_test`, `step_fits_test` | ring buffers, the free list |
| 2 | `ze_smoke_test`, `topk_test`, `gemm_test`'s DPAS layout check | some builtins |
| 3 | `matvec_test`, `moe_test`, `step_rows_test`, `gemm_test`, `qgemm_test`, `swiglu_limit_test`, `attn_test`, `vision_test` | |
| 4 | `encoder_test` | a text layer |
| 5 | `kl_test`, `api_test`, the tokenizer check in `tests/end_to_end/` | free-running |
| 6 | `batch_test`, `pack_test`, `api_test`'s drafting and swap cases | two runs, worker counts |

## Tolerances

A tensor's error is its largest absolute difference divided by the largest absolute reference value, unless a row
says otherwise.

| Path | Tolerance | Why |
| --- | --- | --- |
| Integer work: decoding a quantised block, int8 dot products before scaling | exact | integers have one right answer |
| FP32 results from quantised or BF16 weights (the decode kernels, given the reference's activations) | 1e-5 | only the order of float sums differs. Measured: 1.0e-7 to 1.4e-7 for all eight types ([record](measurements/MEASUREMENTS.md#2026-10-11-kernel-spike)) |
| FP16 products on the XMX units (the prompt path) | 2e-3 | fp16 has 11 bits, a rounding of 4.9e-4 per value. Measured: 1e-7 to 3e-4 ([record, part 8](measurements/MEASUREMENTS.md#2026-10-13-design-inputs)) |
| ggml's CPU dot product against the sum over its own dequantisation (`quant_test`), as a share of the sum of \|w x\| | 1e-4 | the sum is in single precision, and q8_1 keeps its own sum of the activations in f16, which rounds Q5_1's minimum term |
| BF16 outputs (the image encoder's kernels that write a product's next input, [MODEL_VISION.md](spec/MODEL_VISION.md)) | 1e-2 | bf16 has 8 bits, a rounding of 3.9e-3 per value, plus the fp16 error where inputs are fp16 |
| The DeltaNet recurrence over 2,048 tokens, FP32 state | 1e-5 | checked against double precision in the same record; the state does not grow, as its gate is below 1 |
| End to end, the KL set against the BF16 checkpoint | mean KL at most 0.170, top-1 agreement at least 83.5% | the IQ3_S file read by the engine gives 0.158 and 84.7% ([record](measurements/MEASUREMENTS.md#2026-10-29-kl-bf16)); the gate catches breakage. A change that moves the distribution is judged by `kl_test --ab`, the change in mean KL with its 95% interval ([ADR-0054](adr/0054-the-bf16-checkpoint-is-the-end-to-end-reference.md)) |

## Test data

| Data | Where | Found by |
| --- | --- | --- |
| Small vectors (a few KB): wrapper results, hand-made kernel inputs | committed, beside the tests | relative path |
| The reference prompts and greedy tokens | committed, `reference/` | relative path |
| The BF16 base dump, `kl-base-bf16.bin` (41 MB) | not in Git; [REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-kl-set) says how to make it and gives its sha256 | `FLASH_REF_DIR` |
| The Qwen4 BF16 base dump, `qwen4-kl-base-bf16.bin` (41 MB) | committed, `reference/` ([REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-qwen4-base)) | absolute path from CMake |
| llama.cpp's KL base (8.1 GB) | not distributed, and read by no check; [REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md) says how to make it | `FLASH_REF_DIR` |
| The check's long prompts, `check/long-255k.json` and `check/prompts-2x240k.json` (0.8 and 1.6 MB) | not in Git; `tools/check.py` holds their sha256 | `FLASH_REF_DIR` |
| The encoder's reference rows | the machine, `$FLASH_REF_DIR/vision` ([record](measurements/MEASUREMENTS.md#2026-10-17-encoder-reference)) | `FLASH_REF_DIR` |
| The model | the machine, `/models` in the container ([MODEL_FILES.md](MODEL_FILES.md)) | `FLASH_MODEL_DIR`, default `/models` |
| DeepSeek-V4.1-Flash's first GGUF shard, for `tests/end_to_end/deepseek41/` | the machine | `DEEPSEEK41_MODEL_DIR`, no default |

**A test whose data is missing, or fails its sha256 check, skips and names the file. It never passes**
([ADR-0012](adr/0012-correctness-reference.md), decision 5). A run reports how many tests it skipped.

## Where tests run

Level 1 runs anywhere, without a card. With the container, every kernel can also be compiled with `ocloc`.

Levels 2-7 run on a machine with two B60s, in the engine image ([ADR-0025](adr/0025-the-engine-image.md)). GPU tests
have the ctest label `gpu`. A GPU test skips when Level Zero finds no GPU, and fails instead when `ENGINE_EXPECT_GPUS`
is set. Runs on the cards set it.

CI runs on GitHub's hosted runners on every push ([ADR-0028](adr/0028-ci-without-a-card.md)). It builds the image,
the engine and every kernel, runs the Python checks and level 1, and checks that each GPU test of the core skips
without a card, and fails when `ENGINE_EXPECT_GPUS` is set. No runner has the cards, so levels 2-6 run by hand.

## The rule for every kernel change

A change that adds or changes a kernel:

1. adds a level-3 test against ggml or a scalar reference, at the model's shapes, with its type's tolerance;
2. runs the existing level 4-6 tests and says they passed;
3. if it claims to be faster, runs level 7 and links its row in [MEASUREMENTS.md](measurements/MEASUREMENTS.md);
4. lists in its commit message the commands run, the counts passed and skipped, and the largest error per test.

## Checking a change

Use two clean checkouts. A stays at the exact main commit under test. B is the PR as it would land on A; record
main, the PR head and the tested commit. Build each in its own `build/` with the same image ID and build options.
Keep the image ID, commit and a SHA-256 manifest of the engine libraries and AOT kernel files from each build.
Before reusing A, check its HEAD, clean sources and the file names and hashes against that build's manifest.
A missing file, extra file, changed hash or unverifiable build calls for a fresh build before timing. Neither
checkout changes commit or rebuilds between legs.

Before taking the cards, list the required test levels, tests the PR adds or names, served cases and modes.
Give the dependency reason for each omission. Check claims the named tests do not cover. For a Qwen4 change,
include the shared kernels it affects on Flash-Next; a Qwen4-only change does not need a second model's full suite.
Finish builds and host tests (including `ngram_test`) before card work. Run the plan from one foreground script:
log each phase's UTC start and end, exit status and artifact path. Keep the shared card lock and memory guards
for every GPU phase. Both arms run serially on the same cards, including one-card comparisons.

Run each gate once. Stop on a guard fault or unexplained failure. To classify a failure as pre-existing,
reproduce the failing case on A with the same fixture, error and tolerance. Keep the failure and any skips in
the verdict. Independent served checks can then run directly; they do not close a failed or missing native gate.

[`tools/check.py`](../tools/check.py) runs the native and served checks from B. It stops at the first failure.
Each served run starts a fresh server and sends greedy requests through `/v1/chat/completions`.

```bash
python3 tools/check.py --a <main checkout> --model <first shard> --out <dir> [--claim decode|prompt|near-full] [--rounding]
```

For Qwen4, pass `--test-profile qwen4` and the Qwen4 first shard to `--model`. The profile runs the shared
kernel tests, the Qwen4 feature, drafter and `qwen4_kl_test` checks, and the Qwen4 API and encoder edges. It uses
Qwen4 rows in `matvec_test`, and `--rounding` runs `qwen4_kl_test --ab` against `reference/qwen4-kl-base-bf16.bin`. Set
`--qwen4-dflash-dir` and `--qwen4-mtp-dir` for the drafter CTests, or set `QWEN4_DFLASH_DIR` and `QWEN4_MTP_DIR`. The
default Flash-Next profile omits the `qwen4_*` CTests from step 2 and step 5.

Repeat `--engine-arg=FLAG` to pass engine flags to both servers, for example `--engine-arg=--no-draft` or
`--engine-arg=--draft-dir=<dir>`. The CTest directories and the served drafter are independent. Leave out
`--baselines` to run a fresh A arm and neither read nor write stored runs.

Use `--served-only` if the native GPU tests and native edge CTests have separate results. It runs the quick
round, any requested claim or paired KL comparison, and the served edges, without either set of CTests. Use a
new `--out` directory and report this partial verdict alongside the native results. `--no-served` runs only step 2;
it does not cover the step 5 CTests.

| Step | What runs | Stops the change when |
| --- | --- | --- |
| 2. GPU tests | `ctest -L gpu` without `api_test`, `vision_test` and `encoder_test` | any fails |
| 3. Quick round | one ABBA round, deployed: short, four, mixed, and a second when every B run of a scenario is slower than every A run. With a matching [stored screen](#reusing-mains-screens), up to two B runs instead, except for a decode claim, which needs the fresh round | a B run fails; B1 is slower than A1 by more than twice the scenario's spread (short 1.5%, four 10%, mixed 4%); or every B run of a scenario is slower than every A run after two rounds |
| 4. Claim | `--claim decode`: a second round of the quick round's scenarios, and a third if some scenario's arms overlap. `prompt`: one round of long at one slot, judged on the first token. `near-full`: one round of long-two. `--rounding` adds `kl_test --ab` between both arms' dumps | no scenario is faster, or one is slower |
| 5. Edges | `api_test`, `vision_test`, `encoder_test`; then same-tokens, long, long-two, one-card on B. Long also runs on main, or is compared with main's stored run. Step 4's long runs stand for step 5's | any fails; long's first token is over 1% later than main's |

A run fails when its server exits or logs an error, a request ends with an error or without a finish, no token comes
for 60 s while a request is open, a scenario takes over twice its A run's time, the host swaps out over 1 GiB more
than the A run did, or `MemAvailable` falls under `--mem-floor` (22 GiB by default; the server is then stopped).
`--skip EDGE=REASON` leaves an edge out; the verdict then says "pass, with edges not run". Long-two runs on B alone:
its decode rate moves too much between runs for one main run to judge it.

### Reusing main's screens

Reuse successful A samples only with the same main commit, image ID, harness, model and drafter files, prompt
bodies and order, output budgets, flags and card topology. For `tools/check.py`, put the inputs its key does not
cover in `--baseline-key`, including the image ID, model and drafter hashes, and topology.

`--baselines DIR` keeps those samples in `DIR/<main commit>.json` with the idle host state for each run
([ADR-0058](adr/0058-main-runs-are-stored-fresh-abba-decides.md)). Compare the current state with the original
sample: within 6 GiB of `MemAvailable`, 2 GiB of swap in use and 1 GiB of each card's free memory (`--vram-cmd`).
The governor must match and less than a quarter of the CPU must be busy at both readings. Take fresh A samples
when the inputs differ or either fingerprint is missing or outside those limits.

In the quick round, two B runs inside the stored range, or past it by no more than the scenario's spread, pass
the screen. Two slower runs lead to fresh ABBA rounds. A single B run outside the relative time or swap limits
against all stored samples starts those rounds immediately. A server error or memory guard fault still stops
the check. Only fresh rounds decide a timing regression or a claim.

### Judging served times

A scenario's time is its slowest request's, from the first request sent. After two or three rounds, a scenario is
faster when every B time beats every A time: with no real difference, the chance of that in a given direction is 1
in 70 after two rounds and 1 in 924 after three. After one round, the arms must differ by more than ten times the
larger arm's range, which suits only scenarios that repeat closely, such as a 255k prompt's first token.

| Configuration | Flags |
| --- | --- |
| deployed | `--slots 4 --context 262144 --kv-tokens 524288 --default-max-tokens 32768 --engine-arg=--hugepages` |
| one-slot | `--slots 1 --context 262144 --engine-arg=--hugepages` |
| one-card | one-slot, with `ZE_AFFINITY_MASK=0` |
| same-tokens | deployed, with `--engine-arg=--deterministic --engine-arg=--checkpoints=0` |

Every configuration puts the expert arena in the host's reserved huge pages (`--hugepages`, [OPTIONS.md](OPTIONS.md#reserved-huge-pages)), so the memory plan counts the free ones as room for it. Without them, a one-card load's arena does not fit beside the rest of the host's memory and the plan refuses it. A host with no reserved huge pages keeps the arena in ordinary memory.

| Scenario | Configuration | Requests, 512 tokens out each unless named |
| --- | --- | --- |
| short | deployed | gpqa-1 alone, 2,048 tokens out |
| four | deployed | agent-turn1 to agent-turn4 at once |
| mixed | deployed | gpqa-2 to gpqa-4 at once; agent-turn2 once all three have their first token |
| long | one-slot | one 255k-token prompt alone, 256 tokens out |
| long-two | deployed | two prompts of about 255k tokens at once |
| one-card | one-card | gpqa-1 alone, then gpqa-1 and edit-py at once |
| same-tokens | same-tokens | gpqa-1 and edit-py alone, then edit-py once gpqa-1 has its first token, then both at once; a prompt's text that differs between them is noted, not failed (below) |

Same-tokens' texts may differ for now, and the check notes the difference instead of failing. Which experts the
cards hold depends on the request running beside a prompt. An expert run on a card and one run on the CPU round
differently, so a greedy answer can take another token once the two runs hold different experts, and the rest of
the answer follows from it. A change that moves rounding is judged by `kl_test --ab` (step 4) instead.

The prompts are from `reference/messages.jsonl`, each first message tagged with its scenario's name so no scenario
shares a prefix with another. Long and long-two read `$FLASH_REF_DIR/check/long-255k.json` and
`$FLASH_REF_DIR/check/prompts-2x240k.json`, agent transcripts over this repository whose sha256 the tool holds. A
scenario whose file is missing does not run, and the check cannot pass.

After warm-up, `results.jsonl` records the draft layer's and lookup's accepted and verified token counts for each
scenario, from `/metrics` before and after its requests; the rate is null if no drafts were verified.

The check writes each request and each run's swap and lowest `MemAvailable` to `results.jsonl`, and `summary.md`:
the steps with their verdicts and a table of every run (arm, configuration, start time, each scenario's time, first
token and decode rate), for the change's record and its pull request. The host tests check the verdicts
(`tests/host/test_check.py`).

### Qwen4 throughput ladder

For a Qwen4 PR with performance implications, time one request at a time, one slot at 262,144 context, with
reserved huge pages and checkpoints off. Use both the default drafter (verify which one loaded) and `--no-draft`.
Keep a provider or workload named by the PR as its own comparison. In each fresh process, warm up with a distinct
untimed request, then run `doc-4k-qa` and `doc-32k` in that order from A's `reference/prompts.jsonl`, 512 output
tokens each. Add `check/long-255k.json`, 256 out, in a separate warmed process if the diff affects prompt attention,
the indexer, KV storage or memory sizing, or if the PR names near-full context. This selection is for the throughput
ladder; a required long-context correctness or served edge still runs.

Keep actual prompt and output counts, finish, output hash, time to first token, decode rate and draft counters.
Exclude failed runs, cached prompts and unusable timings; fewer than 64 output tokens do not establish a decode rate.
Keep natural-stop lengths separate when they affect speed. Never shorten the output budget to fit another run.
When counters from a timed leg identify the path it took, use them instead of a separate trace. For example, in an
undrafted run with eight slots, eight decoded rows per step on average proves every step used all eight slots.

For each metric, mode and context, set the timing band from at least three usable A processes. Matching
[stored A samples](#reusing-mains-screens) can supply the band. With `m` the A mean and `s` its sample standard
deviation, the relative timing band is `max(0.01, 2*s/m, (max(A)-min(A))/m)`.

Go straight to ABBA for rows that need a decision on a re-test or a gain the PR claims. Screen the other rows:
if the first B sample is already far outside the band, start ABBA for that row at once. Otherwise compare the
mean of at least three usable B processes with the A mean. A delta outside the band needs ABBA; a delta inside
or on the band needs no timing follow-up. Report the samples, mean, SD, median and range.

Run fresh A, B, B, A on the affected modes and cases, one new warmed process per leg, with the same inputs and
ten seconds between legs. Neither screen contributes a leg. For two variants tested against the same main with
the same settings and cases, run `A B1 B1 A B2 B2 A`. The middle A closes the first round and opens the second;
it counts once in each comparison.

Use the [one-round separation rule](#judging-served-times); if it does not separate the arms, run a second round.
Judge the pooled samples by their medians and ranges: the median delta must exceed the band and every sample
of one arm must beat every sample of the other. Otherwise report within noise or inconclusive. Published
measurement rows follow [their own run count](measurements/MEASUREMENTS.md#how-the-numbers-were-taken).

The timing screen does not replace [ADR-0016](adr/0016-how-a-change-is-judged.md)'s comparison for a kernel
or decode-loop change. Record accepted tokens and whole decode wall time per window for each prompt in fresh
ABBA, including undrafted windows. Use the determinism switches and capture raw output token IDs in the timed
legs. Compare the full sequences for each matching request across arms and repeats; no separate replay is needed.
A change that lowers acceptance per window fails even if the output matches and tokens/s improves.

With DFlash and lookup both on, lookup selection depends on measured window time
([ADR-0041](adr/0041-drafts-from-the-slots-own-tokens.md)). Lookup counts can vary even when greedy IDs match.
For each prompt and deterministic leg, compare DFlash layer accepts divided by layer runs and report lookup
accepts separately. A drop in layer accepts per layer run rejects the change; extra lookup accepts cannot offset it.

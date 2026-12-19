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
| 3 | `matvec_test`, `moe_test`, `step_rows_test`, `gemm_test`, `qgemm_test`, `swiglu_limit_test`, `attn_test`, `kv16_test`, `vision_test` | |
| 4 | `encoder_test` | a text layer |
| 5 | `kl_test`, `api_test`, the tokenizer check in `tests/end_to_end/` | free-running |
| 6 | `batch_test`, `pack_test`, `hugetlb_kv_ckpt_test`, `qwen4exp_hugetlb_kv_ckpt_test`, `api_test`'s drafting and swap cases | two runs, worker counts |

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

From a clean checkout, choose a model directory on a filesystem that supports direct reads
([MODEL_FILES.md](MODEL_FILES.md)). These commands need no GPU. The download includes both Qwen4
quants, the Flash-Next IQ3_S shards, both projectors and both sets of DFlash and MTP weights.

```bash
models=$HOME/c0ven-models
uv run --locked python -m tools.check_fetch --dir "$models" --write-identities "$HOME/check-identities.json"
uv run --locked python -m tools.check_fetch --dir "$models" --offline
export FLASH_MODEL_DIR="$models"
export FLASH_MODEL="$models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
uv run --locked python -I tools/check.py --a . --preflight-only --out /tmp/check-flash \
  --identities "$HOME/check-identities.json"
uv run --locked python -I tools/check.py --a . --preflight-only --out /tmp/check-qwen4 \
  --identities "$HOME/check-identities.json" \
  --test-profile qwen4 --model "$models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --qwen4-dflash-dir "$models/qwen4/dflash" --qwen4-mtp-dir "$models/qwen4/mtp"
```

Use `--a .` only to check inputs. For a comparison give `--a` the baseline checkout.
`--offline` repeats the full file check without writing files. It cannot be combined with `--write-identities`. The
[download list](../reference/downloads.json) pins Hub revisions, byte counts and SHA-256 values.
The tokenizer and template are in each model's GGUF metadata. Whole files need no conversion.
For MTP, `tools.mtp_fetch` requests the exact bytes of each tensor and copies the repository's flat
manifest beside them ([commands and ranges](MODEL_FILES.md#the-mtp-layer)). The Hub publishes hashes for
whole shards; the flat manifests give each range's hash. No full BF16 checkpoint is needed.

The [reference manifest](../reference/manifest.json) covers the checkout's inputs and answers.
`tools.fixtures verify --manifest reference/manifest.json --root reference --model-root "$models"`
checks them and the two projectors. `--model-root` moves only model roles (including drafters,
tokenizers and templates) out of the bundle root. Omit it for a self-contained bundle.
The [encoder recipe](../tools/vision_refs/README.md) gives the synthetic inputs, NASA photograph
credit and preprocessing. The transcripts use this repository's MIT-licensed source, tests and docs
([prompt sources](measurements/REFERENCE_OUTPUTS.md)). The KL dumps and encoder rows are numeric
outputs. The model terms are [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE)
and [Apache 2.0 for Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920).

| Data | Where | Found by |
| --- | --- | --- |
| Small vectors (a few KB): wrapper results, hand-made kernel inputs | committed, beside the tests | relative path |
| The reference prompts and greedy tokens | committed, `reference/` | relative path |
| The BF16 base dump, `kl-base-bf16.bin` (41 MB) | committed, `reference/` ([REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-kl-set)) | `FLASH_REF_DIR`, default `reference/` |
| The Qwen4 BF16 base dump, `qwen4-kl-base-bf16.bin` (41 MB) | committed, `reference/` ([REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-qwen4-base)) | absolute path from CMake |
| llama.cpp's KL base (8.1 GB) | not distributed, and read by no check; [REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md) says how to make it | `FLASH_REF_DIR` |
| The check's long prompts, `check/long-255k.json` and `check/prompts-2x240k.json` (0.8 and 1.6 MB) | committed, `reference/check/` | `FLASH_REF_DIR`, default `reference/` |
| Flash-Next encoder rows | `reference/vision` | CMake; the runner accepts `FLASH_REF_DIR/vision` after checking the pins |
| Qwen4 encoder rows | `reference/qwen4/vision` in the checkout | absolute path from CMake |
| The model | the machine, `/models` in the container ([MODEL_FILES.md](MODEL_FILES.md)) | `FLASH_MODEL_DIR`, default `/models` |
| DeepSeek-V4.1-Flash's first GGUF shard, for `tests/end_to_end/deepseek41/` | the machine | `DEEPSEEK41_MODEL_DIR`, no default |

**A test whose data is missing, or fails its sha256 check, skips and names the file. It never passes**
([ADR-0012](adr/0012-correctness-reference.md), decision 5). A run reports how many tests it skipped.

### Verify a fixture bundle

See [Generate encoder references](../tools/vision_refs/README.md) for the CPU recipe for both projectors.

With a local bundle and its trusted JSON manifest, run on CPU, offline:

```bash
uv run --locked python -m tools.fixtures verify --manifest manifest.json --root bundle
```

The verifier validates the whole manifest before reading any bundle files. It rejects duplicate and unknown keys.
Repeat `--case ID` to check files for selected cases. The default is all cases. `--json` prints one object with the exit
`code` and either the verified `cases` or the first `error` with `case` and `path` (null when unavailable).
Exit codes: 0 verified, 2 invalid manifest or arguments, 3 unknown schema version, 4 duplicate ID, 5 empty
selection or unknown ID, 6 unsafe path, 7 missing or unreadable file, 8 wrong size, 9 wrong SHA-256.

The manifest has `schema_version` (integer `1`) and `cases` (array). Each case requires all these fields:

- A unique nonempty string `id` without surrounding whitespace. Text fields: `model_family`, `quantization`,
  `input_provenance`, `licence`, `preprocessing`, `reference_implementation`, `reference_revision`, `build_flags`
  and `tolerance_source`.
- Integer `seed` and an array of zero-based token `positions`.
- Arrays of files: `model_shards`, `projector`, `tokenizer`, `template`, `drafter`, `inputs` and `expected_files`.
  List each shard and each drafter file separately. A tokenizer embedded in a shard can name the same file.
  For an encoder case, `.grid` and `.u8` are inputs and `.emb` holds the expected rows.

Every case names the input source (`input_provenance`), the independent implementation that produced the answers
(`reference_implementation`) and the rule that sets the tolerance (`tolerance_source`). These fields, `id` and
`expected_files` cannot be null or empty. Never use answers from the candidate. A non-null `model_family` also
requires a nonempty `quantization` and at least one file in `model_shards`. When `model_family` is null,
`quantization` must be null and `model_shards` must be empty or null. For a model-free case such as a
prompt preprocessing check, set `model_family` and `quantization` to `null` and `model_shards` to `[]`.

Use `[]` for an unused file role and `null` for other unknown or inapplicable metadata. For example, the input
licence may be unknown, and hand calculations have no `reference_revision` or `build_flags`.

Every file requires `path`, `size` in bytes, `sha256` (64 lowercase hex digits) and `dimensions` (positive integers
in axis order, `[]` for unshaped data or `null` if unknown). Only `dimensions` may be null in a file record.
Use slash-separated paths relative to the bundle root. No path may contain `..` or a link that resolves outside it.

The verifier checks only listed files' sizes and hashes. It does not infer provenance or decode tensor shapes.
For large immutable files, add `--write-identities identities.json` at import. Keep this local file with the
trusted manifest, outside the candidate's control. It contains absolute paths. At admission, `tools/check.py`
reuses a digest only when the file's device, inode, size, modification time and change time still match. It
rehashes changed files before the first test. Without the cache it hashes every selected file.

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

## Planning a quick comparison offline

Run the reviewed checkout's planner from the candidate checkout (B). The baseline (A) is the default runner.
For a separate reviewed runner, use its interpreter and script and pass the same checkout as `--runner`:

```bash
runner=../reviewed
"$runner/.venv/bin/python" -I "$runner/tools/verify.py" plan \
  --a ../main --runner "$runner" --model /path/to/first.gguf --devices auto --out ./verify-run
```

`-I` keeps B and `PYTHONPATH` off the import path. Start with a trusted interpreter, environment and reviewed
script. Before importing local packages, the standalone script checks that its sources, including both package
initializers, and its reference inputs are regular tracked files in the clean runner checkout. The runner supplies
the quick prompts, request definitions and dependency lock. All three checkouts must be clean. `--b` overrides
the current directory.

Use the package form only in an already trusted checkout. Python runs `tools/__init__.py` before `-m tools.verify`
or `import tools.verify` can check it. Creating and loading a plan both reject linked sources, but those checks
cannot prevent code from running during an earlier import. To use B itself as the reviewed runner, run this in B:

```bash
uv run --locked python -m tools.verify plan --a ../main --runner . \
  --model /path/to/first.gguf --devices auto --out ./verify-run
```

`--devices 1,0` requests the second visible device, then the first. Ordinals start at zero **after** applying
`ZE_AFFINITY_MASK`. They are not entries to write into that variable. The planner prints the enclosing mask and
the requested order. It neither changes the mask nor assumes that its text proves physical device order.
`--description host.json` takes a saved inventory in visible order, for example:

```json
{"affinity_mask":"2,4","devices":[{"ordinal":0,"family":"Xe2"},{"ordinal":1,"family":"Xe2"}]}
```

The saved mask must match an inherited mask. If none is inherited, the saved mask constrains the plan.
`auto` selects the full inventory of one or two devices. For more, choose a subset. Without an inventory,
`auto` stays unresolved. Both arms still need a live check of device order, effective affinity and capacity.

The new private directory holds `plan.json`. Keep its printed SHA-256 separately. In the same clean runner,
`tools.verify.load(path, expected_id)` reads the plan using a `pathlib.Path` and that digest. It checks the runner
revision and reconstructs the quick ABBA requests. The plan hashes all model shards but does not validate model
compatibility or start a server. `--target` is a soft target in seconds (default 900). `--cap` is a hard limit
in seconds. Costs are unknown without a verified timing profile, so a hard cap defers the block. The plan lists
the checks still required before execution.

## Checking a change

[`tools/check.py`](../tools/check.py) runs levels 2 to 7 for one change, from its checkout (B) against main's
checkout (A), and stops at the first failure. Both trees are built first. Each run is a fresh server through
`/v1/chat/completions`, greedy, and the A arm runs inside the check, so nothing waits on stored results from main.

```bash
python3 -I tools/check.py --a <main checkout> --model <first shard> --out <dir> [--claim decode|prompt|near-full] [--rounding]
```

The command accepts system Python 3.11 or later. `--help` needs only the standard library. GGUF checks use
the runner checkout's `.venv` when present (`uv sync --locked`), otherwise the current project environment.
Before queuing work, run the same command with `--preflight-only`. It needs no GPU. A normal check repeats
preflight before step 2. `--no-served` omits the server and edge inputs. A claim still needs its long prompt
even if `--skip` excludes that edge.

`--devices` is the required visible GPU count (1 or 2, default 2). Set `ZE_AFFINITY_MASK` to select a subset.
The one-card edge uses the first entry of that mask, or device 0 without a mask. Use a fresh output directory.
For each step the runner compares CTest discovery and JUnit results with the required names in `tools/check_ctest.py`.
A missing, disabled or skipped required test blocks the check. `results.jsonl` records the selection and each
outcome, including extra tests. A failure in any test stops the check. The step's log and JUnit file are
`ctest-<step>.log` and `ctest-<step>.xml`.

Pass `--fixture-manifest manifest.json --fixture-root bundle --identities identities.json` for a verified bundle.
The default inputs also accept `--identities` alone. Preflight checks the CTest drafters and each server's
selected drafter against the download pins. A loose MTP head needs the exact flat manifest and every tensor.
An embedded head needs the pinned model shards. DFlash needs the pinned config and weights; the optional
Qwen4 `draft-vocab.u32` has no pinned calibration and blocks the check.
Repeat `--fixture-case ID` to select cases (default: all). The root defaults to `FLASH_REF_DIR` or `reference/`.
Both profiles require `.grid`, `.u8` and `.emb` files for `img8`, `img64`, `img192`, `img252`, `img4096`,
`vid64` and `vid252`. The runner pins the reference manifest, including both projector hashes.
Any additional `.emb` in the selected directory must be an `expected_files` entry.
Select `.emb` answers in one directory per run. The runner sets
`ENGINE_ENCODER_REF_DIR` to that directory for both builds. Without bundle answers it uses the defaults in the
table above. The `encoder` row in `results.jsonl` requires every pinned and selected embedding by file stem.
A missing, skipped, extra or incomplete subcase blocks the check. Each comparison needs a mean row cosine of
at least 0.999 and a minimum of at least 0.95.
The Flash-Next encoder reads `mmproj-Qwen3.8-Flash-Next-BF16.gguf` in `FLASH_MODEL_DIR`.
The runner defaults that directory to the Flash-Next shard's parent. It checks both `dflash/` and `mtp/`
there for the Flash-Next CTests. Set `FLASH_DFLASH_DIR` or `FLASH_MTP_DIR` to override their paths.
The Qwen4 encoder reads `mmproj-BF16.gguf` beside `QWEN4_35B_GGUF`.

For Qwen4, pass `--test-profile qwen4` and the Qwen4 first shard to `--model` or `QWEN4_35B_GGUF`.
Keep `FLASH_MODEL` (or its fallback `CHECK_MODEL`) on Flash-Next for `qgemm_test`. The profile runs the shared
kernel tests, the Qwen4 feature, drafter and `qwen4_kl_test` checks, and the Qwen4 API and encoder edges. It uses
Qwen4 rows in `matvec_test`, and `--rounding` runs `qwen4_kl_test --ab` against `reference/qwen4-kl-base-bf16.bin`. Set
`--qwen4-dflash-dir` and `--qwen4-mtp-dir` for the drafter CTests, or set `QWEN4_DFLASH_DIR` and `QWEN4_MTP_DIR`. The
default Flash-Next profile omits the `qwen4_*` CTests from step 2 and step 5. Qwen4 runs `hugetlb_kv_ckpt_test`;
Flash-Next runs `qwen4exp_hugetlb_kv_ckpt_test`.

Repeat `--engine-arg=FLAG` to pass engine flags to both servers, for example `--engine-arg=--no-draft` or
`--engine-arg=--draft-dir=<dir>`. Preflight reads the GGUF architecture and embedding length for each model.
It uses the engine's argument parser and drafter search beside the served model. The CTest directories and the
served drafter are independent. DFlash needs
`config.json` and `model.safetensors`. Flat MTP needs `mtp-manifest.json` and a file per tensor. Leave out
`--baselines` to run a fresh A arm and neither read nor write stored runs.

| Step | What runs | Stops the change when |
| --- | --- | --- |
| 2. GPU tests | `ctest -L gpu` without `api_test`, `vision_test` and `encoder_test` | any fails |
| 3. Quick round | one ABBA round, deployed: short, four, mixed, and a second when every B run of a scenario is slower than every A run. With main's stored runs, two B runs instead | a B run fails; B1 is slower than A1 by more than twice the scenario's spread (short 1.5%, four 10%, mixed 4%); or every B run of a scenario is slower than every A run after two rounds |
| 4. Claim | `--claim decode`: a second round of the quick round's scenarios, and a third if some scenario's arms overlap. `prompt`: one round of long at one slot, judged on the first token. `near-full`: one round of long-two. `--rounding` adds `kl_test --ab` between both arms' dumps | no scenario is faster, or one is slower |
| 5. Edges | `api_test`, `vision_test`, `encoder_test`; then same-tokens, long, long-two, one-card on B. Long also runs on main, or is compared with main's stored run. Step 4's long runs stand for step 5's | any fails; long's first token is over 1% later than main's |

With `--rounding`, both arms decode the KL set one token at a time. For `--claim prompt` the check also compares
a second pair of dumps with `prompt=512`. Each arm reads the first 511 tokens of each segment on the prompt path
and scores the rest from position 511 (zero-based). The two comparisons have separate rows in `summary.md`.
The IQ3_S threshold applies to the full set. A prompt suffix dump must have finite scores. `kl_test --ab`
requires matching positions in each segment and reports the paired change on that suffix.

A run fails when its server exits or logs an error, a request ends with an error or without a finish, no token comes
for 60 s while a request is open, a scenario takes over twice its A run's time, the host swaps out over 1 GiB more
than the A run did, or `MemAvailable` falls under `--mem-floor` (22 GiB by default; the server is then stopped).
`--skip EDGE=REASON` leaves an edge out; the verdict then says "pass, with edges not run". Long-two runs on B alone:
its decode rate moves too much between runs for one main run to judge it.

With `--baselines DIR`, main's runs that pass are kept in `DIR/<main commit>.json`, with the host's state at the
time: `MemAvailable`, swap in use, the CPU governor, and each card's free memory from `--vram-cmd`
([ADR-0058](adr/0058-main-runs-are-stored-fresh-abba-decides.md)). A later check against the same commit, model,
prompts, scenarios and `--baseline-key` uses them in place of main's runs, while the host is within 6 GiB of
`MemAvailable`, 2 GiB of swap and 1 GiB of each card's free memory, the governor is the same, and under a quarter of
the CPU is busy while the check runs nothing. Two B runs inside the stored runs' range, or past it by no more than the scenario's spread, pass. Two B
runs slower than that lead to fresh ABBA rounds, and only those fail a change. A claim is always judged by fresh rounds.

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
`$FLASH_REF_DIR/check/prompts-2x240k.json`, agent transcripts over this repository. A missing or changed selected
prompt stops preflight.

After warm-up, `results.jsonl` records the draft layer's and lookup's accepted and verified token counts for each
scenario, from `/metrics` before and after its requests; the rate is null if no drafts were verified.

The check opens `events.jsonl` and server logs for the owner only (0600). Existing files must be regular files
owned by the caller, with one link. The check refuses symbolic links. It appends version 1 events under a plan
hash and a new attempt number per invocation. Each fresh server is one leg. A standalone leg has its own block.
The start event records the requested drafter and the kind and path verified for that arm, separate from the CTest inputs.
The end event reads the drafting flag from the native core's load log. A single load with drafting disabled
establishes `actual_drafter: "off"`. An enabled flag does not identify the provider. Missing or ambiguous
observations leave the flag and provider unknown. The engine's fit rows give placement and memory use where available.

Request events include the SHA-256 of the posted bytes, the output deltas (including tool calls), their SHA-256
as compact JSON with sorted keys, and the server's usage object. Missing usage leaves the token count and rates
unknown. The client times output chunks, which can contain several tokens. Gap percentiles use nearest rank
(round the percentile times the sample count up). The stream supplies no token emission times.

The check writes the buffered requests after the second `/metrics` read. One `scenario_counters` event holds
both snapshots, including page faults, and the shared work. Counter differences require the same engine PID
and process start time. Expert swap time is separate from host swap-out. The group rate divides all completion
tokens by the time from earliest send to latest finish. The summary keeps the slowest request time.

The check writes each request and each run's swap and lowest `MemAvailable` to `results.jsonl`, and `summary.md`:
the steps with their verdicts and a table of every run (arm, configuration, start time, each scenario's time, first
token and decode rate), for the change's record. The host tests check the verdicts
(`tests/host/test_check.py`).

### Review saved checks offline

[`python -m tools.check_report`](../tools/check_report.py) reads saved check directories and reports slowdowns,
failures and missing tests. It never starts a server, runs tests or decides whether to merge a change.

Request rows and stored baselines marked `decode_policy: "complete"` require a rate for every request in
the scenario. If a leg lacks a rate, the report keeps the measured values but leaves the arm's decode median
and the comparison blank. Unmarked archives reproduce the mean of the available nonzero rates.

```bash
python -m tools.check_report check-one --also check-two --inventory tests.json --out report
python -m tools.check_report check-one --format pr --head abc1234
```

Repeat `--also` to include more checks. Each keeps its own results. The optional `--inventory` file lists the
expected tests in order for each CTest step, for example `{"gpu":["ze_smoke_test"],"edges":["encoder_test"]}`.
It applies to all directories. Without it, the report marks the test selection as unknown.

Choose an `--out` directory outside the saved checks. Keep `report.json` and `summary.md` private. Only `pr.md`
is for publication. `--format pr` prints that same Markdown and needs no output directory. Pass the pull request's
commit ID to `--head` to flag a report that tested a different commit.

Exit code 0 means the report was produced, even if the saved check failed or stopped early. Invalid arguments,
an invalid inventory, a directory with no recognized evidence or a file read or write error give exit code 2.

### Review a sealed served comparison

In a trusted checkout, give the reader exclusive access to a private comparison directory:

```bash
uv run --locked python -m tools.verify report ./verify-run --format pr --head abc1234
uv run --locked python -m tools.verify report ./verify-run --out ./review
```

Both print the public section. `--out` also writes `pr.md` and the private `report.json` and `summary.md`
in a new directory outside the evidence. `--format json` prints private data. Exit zero means the reader
produced a report. Check `success` in the JSON. Missing evidence, a stale head or an open investigation
prevents success. A plan awaiting admission has no results. Use `tools.check_report` for legacy archives.

The runner writes a `verify_resume.Comparison` in the root, then one in each `repeat-2`, `repeat-3`, …
in execution order. Only `run_id` changes. Each directory counts its own elapsed seconds and swapped pages
from zero; the report sums them against the original limits. Keep traces outside these directories.
The reader rechecks sealed attempts and never completes an interrupted publication.

#### Private producer contract

Use `tools.verify_files.encode` for canonical JSON with a final newline, `digest` for lowercase SHA-256 of
exact bytes and `dataclasses.asdict` for dataclasses. Write the following files in the first run directory.
Set `Comparison.limits` to the digest of `policy.json` before the first attempt. Set `Comparison.objective`
to `gain:<primary key>` or `no gain claimed`. `policy.json` has exactly these keys:

- `version` (integer 1), `simulated` (boolean), `profile` (`verify_evidence.profile_key(plan.profile)`)
  and `ordinals` (selected indices in the original visible inventory, in execution order).
- `model`: canonical first-shard filename identifying family and quantization, recognized by
  `check_public.public_model`. Both served commands in every block take the same `--model <shard.gguf>`.
  The private path can name a renamed shard. The runner verifies its identity; a recognized filename
  must agree with the descriptor.
- `m`: number of planned one-sided bounds, at least twice the cost count. `claim`: null or
  `{"primary": "<cost key>", "gain": <minimum useful gain or null>}` in the judge's effect units.
- `gates`: required names. `limits`: hard ceilings by name, in the same nonnegative absolute units as
  the observations. `suites`: step to ordered list of required test names. Each inventory must be nonempty
  for success. Step names use lowercase ASCII letters, digits, hyphens and underscores.
- `samples`: one entry per served group from `verify_budget.groups(plan.cases)`, keyed by its first workload,
  including unstarted groups. Each entry has exactly `measures` and `source`. Map globally unique cost keys
  to `asdict(verify_evidence.Measure)` in `measures`. Cover every mandatory stream, with additional shared
  costs as needed. Use null `source` for unknown time and unvalidated variability.

Otherwise `source` is the digest of `history-<digest>.json`. This local record contains `seconds` per block
or null, a list of `validated` cost keys, a nonempty list of source `references` and `scope`. For that group:

```python
scope = digest(encode({"profile": policy["profile"], "cases": [asdict(c) for c in cases],
                       "measures": policy["samples"][cases[0].workload]["measures"]}))
```

Use all cases in plan order. A calibration also needs its cost key in `validated` and the same profile.
The runner verifies independence and variance. The reader checks the binding to that record.

Publish `final.json` once, with exactly these keys:

- `plans`: comparison IDs in execution order, first run then repeats. `receipts`: same keys as `samples`.
  For **each** group, list the digests of its sealed `receipt.json` files in run and attempt order.
  Skip interrupted attempts. Use `[]` for a group without a completed block.
- `logs`: step to digest of `ctest-<step>.log`. A complete suite has one result per required name,
  distinct positive test IDs and all completion positions from 1 through the inventory size, each with
  that total. Concurrent tests may finish in any order.
- `gates`: gate name to `pass`, `fail` or `unknown`. `limits`: ceiling name to observed value or null.
  Use the keys from `policy.json` for logs, gates and limits. Missing evidence blocks success.
- `omitted`: list of omitted workload names. `untraced`: true. `devices`: the observation below.
- `sha256`: `digest(encode(record))` before adding `sha256`.

The `devices` object uses `check_devices.device_evidence`. Set `cards` and `requested_count` to the number
of selected devices. Supply `driver_version`, `runtime_version`, `affinity_mask` and `physical` from the
profile's driver, runtime, effective affinity and ordered physical IDs. Runtime is a recognized dotted version
or `major.minor:<loader SHA-256>:<driver SHA-256>`; hashes stay private. The nested `devices` array lists
the opened cards in that same order. Each row includes its `physical` ID, `ordinal`, `family`, `capacity_gib`,
`kernel_path` and, for multiple cards, `exchange` matching the profile transport. Use the original visible
ordinals, strictly increasing integers in 0…65535, even for a subset such as `[1, 3]`. If supplied,
`requested` must equal `ordinals`. The mask text does not determine enumeration order.

These hashes detect changes within a trusted archive. See the
[synthetic example](../tests/host/test_verify_report.py) for a complete directory.

### Compare test suites offline

[`tools.verify_suite.select`](../tools/verify_suite.py) takes case templates, setup costs, the original test
names, required routine classes and past evidence for one hardware profile. Mark every required correctness,
boundary and scope-specific test `required`. Give each batch of compatible cases a setup key. Charge its loads
and fresh processes once. Use measured totals across both arms and all repeats, excluding setup from case time.
Use separate keys for different process lifetimes. Leave unavailable costs `None`.

List the original cases in execution order. For a different schedule, pass `planned_order` with every pool
name once. The proposal skips unselected cases. The default keeps the original order and appends new cases
alphabetically. First loss is the end of the first detecting case in that order, with each setup charged on
first use. Case selection order does not set the clock.

Give each incident a target per metric and the expected direction (`loss`, `gain` or `clear` for a control).
Use recorded decisions with source references. Leave missing cells out of `Evidence.flags`; the table shows
them as unknown. A noisy control may be inconclusive. Prefer cases with clear training controls for their
detections and no opposing flags. Within each group, add detections and routine classes per extra second,
then remove redundant cases one at a time. A class counts only when a case in it detects an effect or clears
a control in the partition being scored. This is a greedy estimate, not a minimum-cost proof.

Freeze the proposal before testing another change. Call `Selection.validate` on untouched incidents and,
for routine excerpts, separate repositories. If either partition names repositories, both must name them.
Only held-out rows for selected cases count as held-out detections.
Each detecting case needs a clear control for the same metric in either partition. A missed regression,
unresolved target, false control flag or untested class keeps the original suite. Once inspected, that
evidence cannot be a fresh holdout again. An opposite direction blocks replacement even if another case
detects the effect. A case finding no effect does not contradict another case's detection.
`before` and `after` simulate serial lock time to decision using the same costs. They do not measure savings
or change the required checks. See [the host examples](../tests/host/test_verify_suite.py).

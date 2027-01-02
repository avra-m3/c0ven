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
| 7. Performance | accepted tokens and wall time per window ([ADR-0016](adr/0016-how-a-change-is-judged.md)); decode and prompt tokens/s at 4K against [ADR-0019](adr/0019-performance-target.md)'s target | the latest [measurements](measurements/MEASUREMENTS.md), before and after alternating (ABBA) on fresh processes, 1 or 2 rounds as [checking a change](#checking-a-change) says, medians and ranges ([method](measurements/MEASUREMENTS.md#how-the-numbers-were-taken)) | the machine, set up as the method's step 1 says | about 30 min |

Levels 1-3 run on every change. Levels 4-6 run on every change to a kernel, the decode loop, the memory system or the
scheduler. Level 7 runs on every change that claims to be faster.

Level 7 counts only once level 6 passes, because a faster run that changes the tokens computes something else. A
change fails level 7 if its median wall time per window is worse than before by more than the spread of the "before"
runs, or if accepted tokens per window drop at all with the switches set. Its record says which.

The tests that exist ([DEVELOPING.md](DEVELOPING.md#tests) describes each):

| Level | Tests | Missing |
| --- | --- | --- |
| 1 | `tests/host/`, `gguf_test`, `open_model_test`, `direct_test`, `mrope_test`, `yarn_test`, `experts_test`, `quant_test`, `parallel_test`, `multirow_test`, `cpu_experts_test`, `kv_share_vm_test`, `ngram_test`, `row_cache_test`, `step_fits_test`, `nemochonk_test`, `nemochonk_head_test`, `engine_thread_test`, `reshard_test`, `drain_test` | ring buffers, the free list |
| 2 | `ze_smoke_test`, `topk_test`, `gemm_test`'s DPAS layout check | some builtins |
| 3 | `matvec_test`, `moe_test`, `step_rows_test`, `qwen4_hc_test`, `gdn_chunk_test`, `qwen4_gdn_chunk_test`, `qwen4_qsa_selection_test`, `qwen_router_test`, `mxfp4_test`, `gemm_test`, `qgemm_test`, `swiglu_limit_test`, `attn_test`, `kv16_test`, `vision_test`, `pixtral_gpu_test`, `nemochonk_kernels_test` | |
| 4 | `encoder_test` | a text layer |
| 5 | `kl_test`, `api_test`, the tokenizer check in `tests/end_to_end/`, [Nano checks](#nano-checks) | free-running |
| 6 | `batch_test`, `pack_test`, `hugetlb_kv_ckpt_test`, `qwen4exp_hugetlb_kv_ckpt_test`, `api_test`'s drafting and swap cases | two runs, worker counts |

### Live placement

`tests/host/test_reshard.py` exercises the control protocol and page references without a device.
`drain_test` checks the transfer paths with two device orders and overwrites retired buffers
to test recovery under RAM and device memory pressure.
For a native round trip, set `ENGINE_RESHARD_MODEL` to a supported model path and `ENGINE_GPUS` to
two PCI addresses. Run `pytest tests/end_to_end/test_live_placement.py` with both cards reserved.
The model must fit on either card alone, with host spill and enough free huge pages for the arena.
The test takes each card out and puts it back with two slots and three requests. It checks the final
event counts and the process lifetime. To exercise different budgets, set
[`ENGINE_GPU_LIMITS`](OPTIONS.md). Set `ENGINE_NO_P2P=1` to exercise host staging between cards.

Set `ENGINE_RESHARD_MIXED_MODEL` to run the capacity test in the same file. Choose two unequal
budgets that leave experts in RAM with equal cuts and let the larger rank hold more with unequal
cuts. Both configurations must fit without disk spill. The test compares useful expert bytes at
load, checks the corresponding drop in RAM, reverses the pair twice and decodes in each order.
It does not require the model to fit on a single card.

### Nano checks

`tools.check_nano` verifies the [pinned files](MODEL_FILES.md#nemochonk-nano) and plans a placement on the
selected cards. Run one case at a time. The default is one card. To hash the files outside a card reservation,
write an identity cache and reuse it only on the same trusted machine:

```sh
python -m tools.check_nano --offline --model "$FLASH_NANO_DIR" --write-identities checked.json
python -m tools.check_nano --model "$FLASH_NANO_DIR" --identities checked.json --dump before.bin
python -m tools.check_nano --model "$FLASH_NANO_DIR" --identities checked.json --before before.bin --dump after.bin
```

The default case scores the target alone, from the indexed checkpoint or the MXFP4 GGUF. It reports each
segment and the four text segments together. The [Nano reference](measurements/REFERENCE_OUTPUTS.md)
has no absolute gate. `--before` compares matched positions and requires an identical dump, including
the agent segment. `--prefix N` consumes the first N tokens through the prompt path and scores the suffix.
Use the same prefix and placement on both runs.

For indexed checkpoints, `--case slots` checks replay, checkpoints and page reuse. `--case mtp` exercises
the embedded NextN head. It checks that an untraced model refuses replay without changing any cells.
`--case history` uses the first 2,056 tokens from the pinned set to cross the sparse attention boundary.
It compares committed NextN K/V, index keys and full logits with independent replay from the target's
final residuals. With a reserved arena, the native checks keep every arena piece in huge pages and
place excess experts on disk.

`--case share` fills the KV pool, lends the released blocks to experts and checks the cache after
sleep and wake. It needs a whole KV pool and enough host experts to lend blocks.
`--case dflash --dflash DIR` accepts zero or three of seven proposals and checks
the committed recurrent state and KV against serial replay, including after sleep and wake. With a
[vocabulary map](MODEL_FILES.md#a-smaller-dflash-output-vocabulary) it also checks the draft IDs.
`--streamed` keeps eight KV cells per slot for slots, MTP or DFlash. Pass `--cards N` for a
[larger group](OPTIONS.md#card-groups).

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
| End to end, the KL set against the BF16 checkpoint, Flash-Next | mean KL at most 0.170, top-1 agreement at least 83.5% | the IQ3_S file read by the engine gives 0.158 and 84.7% ([record](measurements/MEASUREMENTS.md#2026-10-29-kl-bf16)); the gate catches breakage. A change that moves the distribution is judged by `kl_test --ab`, the change in mean KL with its 95% interval ([ADR-0054](adr/0054-the-bf16-checkpoint-is-the-end-to-end-reference.md)) |
| The same for Qwen4 (`qwen4_kl_test`) | mean KL at most 0.120, top-1 agreement at least 88.5% | set for UD-Q4_K_XL, which gives 0.106 and 89.7% in the engine and 0.108 and 89.2% in llama.cpp ([record](measurements/MEASUREMENTS.md#2026-12-24-kl-qwen4-llamacpp)). UD-Q6_K_XL is held to the same gate |

## Test data

`qwen4_api_test` selects its greedy tokens from GGUF metadata and the first routed gate's encoding.
The check runner verifies the shards and passes the expected quant as `QWEN4_API_QUANT`.
A mismatch fails before the first device load.

The token IDs in `core/tests/api_test.c` use llama.cpp
[b13597](https://github.com/ggml-org/llama.cpp/commit/cbaade73f34790b5c1df0127cb878bc1bc81e974),
CPU greedy sampling on each pinned UD-Q4_K_XL and UD-Q6_K_XL file. Use the rendered prompt IDs
there, a fresh 512-token context for each prompt, no extra BOS, and no eager mmap prefetch.
The code prompt checks the common 13-token prefix. At the next token the reference branches
differ. Feed each quant's first 14 tokens to check its remaining 18, both whole and in windows.
The arithmetic prompt checks all 16 reference tokens. Replays compare all 32 code tokens from
the same placement.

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
The [encoder recipe](#generate-encoder-references) gives the synthetic inputs, NASA photograph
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
| Long-position references: `long-set.jsonl`, `flash-next-long-bf16.bin` and `qwen4-long-bf16.bin` | committed, `reference/long/` ([REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md#the-long-position-references)) | `tools.check_long`, `kl_test --long` |
| Flash-Next encoder rows | `reference/vision` | CMake; the runner accepts `FLASH_REF_DIR/vision` after checking the pins |
| Qwen4 encoder rows | `reference/qwen4/vision` in the checkout | absolute path from CMake |
| The model | the machine, `/models` in the container ([MODEL_FILES.md](MODEL_FILES.md)) | `FLASH_MODEL_DIR`, default `/models`. Set `NGRAM_TEST_HUGE=1` for `ngram_test` to require reserved huge pages for the whole table, rounded up to GiB |
| [Nano image projector](MODEL_FILES.md#nemochonk-nano) | indexed checkpoint or ggml-org mmproj; headers only | `FLASH_NANO_DIR` or `FLASH_NANO_MMPROJ` for `nemochonk_projector_test` |
| NemoChonk Nano's checkpoint | the machine ([what it holds](model/nemochonk_inventory.md)) | `FLASH_NANO_DIR`; without it the tests that need it skip |
| DeepSeek-V4.1-Flash's first GGUF shard, for `tests/end_to_end/deepseek41/` | the machine | `DEEPSEEK41_MODEL_DIR`, no default |

**A test whose data is missing, or fails its sha256 check, skips and names the file. It never passes**
([ADR-0012](adr/0012-correctness-reference.md), decision 5). A run reports how many tests it skipped.

### Generate encoder references

Run from the c0ven root on little-endian Linux with Git, CMake, Ninja, GCC with OpenMP, curl and uv.
Use a clean llama.cpp checkout and a fresh build directory outside both repositories. Keep the checkout
in place: the generator checks its revision and uses its private mtmd headers.

```sh
work=$(mktemp -d)
git init "$work/llama"
git -C "$work/llama" fetch --depth=1 https://github.com/ggml-org/llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
git -C "$work/llama" checkout --detach FETCH_HEAD
cmake -S "$work/llama" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_SYCL=OFF -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DMTMD_VIDEO=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$work/build" --target mtmd -j4
curl -fLsS https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png \
  -o "$work/astronaut.png"
```

Set `projector` to `mmproj-Qwen3.8-Flash-Next-BF16.gguf` or Qwen4-35B-A3B's `mmproj-BF16.gguf`.
Use a new output directory per projector. The generator copies the GGUF into it. This is the only
model file used, so it appears under both `model_shards` and `projector` in each case.

```sh
out="$work/bundle"
uvx --from uv==0.12.22 uv run --locked python tools/vision_refs/generate.py \
  "$work/build" "$projector" "$work/astronaut.png" "$out"
uvx --from uv==0.12.22 uv run --locked python -m tools.fixtures verify \
  --manifest "$out/manifest.json" --root "$out"
```

`img8` is a colour ramp. `img64`, `img252` and `img4096` use seeded random bytes, as do the
two-frame pairs `vid64` and `vid252`. The synthetic inputs use the repository's MIT licence.
`img192` is a 512 by 384 crop of NASA's public-domain photograph of Eileen Collins
([source and terms](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/_fetchers.py#L380-L391)).
The generator checks the original PNG's SHA-256 before cropping. These terms cover the inputs only.

Each `vision/*.grid` gives patch height and width, then frame count (default one). `*.u8` stores four
16 by 16 patches per token, in reading order within each 2 by 2 group. Within a patch the axes are
frame, RGB channel, row and column. `encode.cpp` reconstructs each frame, normalizes the bytes and
passes the batch to the CPU projector with flash attention disabled. A pair produces the same row count
as a single frame. `*.emb` starts with two little-endian int32 values, row count and projection width,
followed by float32 rows. The generator checks the width against the GGUF and the count against the grid.

Native CPU builds can differ in rounding. Compare regenerated answers for identical inputs with the
[encoder cosine gates](#tolerances), and keep the trusted manifest separate from the files
it verifies. A new manifest alone does not replace the runner's pinned hashes.

### Verify a fixture bundle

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
- `source_model`: either `null` or the identity of the public checkpoint that produced the expected answers when
  its shards are not shipped in the bundle. It has `repository`, a 40-digit lowercase `revision`, `quantization`,
  and nonempty `model_shards` plus `tokenizer` and `template` file lists with the same `path`, `size`, `sha256` and
  `dimensions` fields. Its quantization must match the case's.

Every case names the input source (`input_provenance`), the independent implementation that produced the answers
(`reference_implementation`) and the rule that sets the tolerance (`tolerance_source`). These fields, `id` and
`expected_files` cannot be null or empty. Never use answers from the candidate. A non-null `model_family` also
requires a nonempty `quantization` and either at least one file in `model_shards` or a non-null `source_model`.
When `model_family` is null, `quantization` must be null, `model_shards` must be empty or null and `source_model`
must be null. For a model-free case such as a prompt preprocessing check, set `model_family` and `quantization`
to `null`, `model_shards` to `[]` and `source_model` to `null`. The KL cases use `source_model` for the BF16
checkpoint that produced their dumps; its shards are identified by digest but are not required in the bundle.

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

### Long-position references

The long-position bundle stores one independent BF16 reference dump for each family. Its rows name the prefix
length, token IDs and scored windows; positions score the next token. `tools.check_long verify` validates the set,
dump headers, checkpoint revision, window order, targets and greedy continuations. A missing, malformed or
incomplete bundle blocks the long-position comparison instead of passing it.

`kl_test --long <set> <base dump> [cards] [dump] [restored dump]` runs the engine over the set. It reads the prompt
prefix through the prompt path and scores each window one token a step. When a restored path is requested, it saves
the slot state at the largest 16,384-token boundary below each full prefix, resets and restores it, then continues.
Both dumps are judged against the independent reference, not only against each other:

```bash
build/core/tests/kl_test --long reference/long/long-set.jsonl \
  reference/long/flash-next-long-bf16.bin 2 /tmp/long.bin /tmp/long-restored.bin
uv run --locked python -m tools.check_long evaluate --root reference/long \
  --profile flash-next --quantization IQ3_S --candidate /tmp/long.bin --bars bars.json
```

Bars come from main's dump before any candidate is compared. `tools.check_long calibrate` records the stable margin
above every main top-1 mismatch; stable positions require the candidate's top token to match the reference exactly.
Near-tie positions compare mean KL and top-1 agreement against three standard errors around main's values. Bars are
stored per model family and quantization; no IQ3_S threshold is used for Qwen4, and missing bars block the
comparison. `--candidate` may be the uninterrupted or restored dump.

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
3. if it claims to be faster, runs level 7, reports the results in the pull request and links any
   [published results](adr/0129-which-measurements-to-publish.md) to their rows in
   [MEASUREMENTS.md](measurements/MEASUREMENTS.md);
4. lists in its commit message the commands run, the counts passed and skipped, and the largest error per test.

## Testing the comparison without cards

Run `uv run --locked pytest -m verify_process` on Linux with Git and CTest on `PATH`.
The host tests run the planner, workers, CTest, HTTP servers and offline reports in a temporary
checkout. Both arms serve the same code. The tests send signals to real processes. A separate
test copies a run up to the last file before the reservation seal to exercise that publication boundary.

The test substitutes these inputs:

- The built-in mock engine uses the committed tensor table, a generated vocabulary and a small
  chat template instead of weights. It uses a 4,096-token context and four slots.
  It skips the model and reference input checks and allows a missing engine library.
  Quick requests ask for 32 tokens. The mock sleeps for its
  steps. There is no pause to let cards settle between servers.
- The device probe supplies the mock planner's two virtual cards. The server reports zero physical
  cards. The test checks that value in the live response and the saved evidence.
- Mock workers use zero pages swapped out and 256 GiB available. Guard tests can supply changing
  samples through `C0VEN_TEST_MOCK_HOST`, a file containing cumulative pages out and available GiB.
  Reservations, server legs and recovery use the same source. Hardware runs read the host counters.
- Executables under CTest print excerpts from successful runs instead of loading kernels or models.
  The encoder fixture exercises one image case. A test can delay or fail the smoke executable.

The test port must match in the plan and worker environment. Mock runs have a separate build
profile and timing history. Their policy, result rows and reports mark them as simulated.
`tools.verify_report` and `tools.verify_history` reject changes to the saved mock policy or
offline mode. `tools.check_report` labels unedited mock files, including individual test logs,
test results and metrics, and refuses PR output for them. It does not verify edited copies.

## Planning a comparison offline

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
the prompts, request definitions, long inputs and dependency lock. All three checkouts must be clean. `--b`
overrides the current directory.

[`tools/verify_inputs.json`](../tools/verify_inputs.json) lists the comparison tools by module name.
The runner checks `import` and `shared` modules before importing them and tracks the separate `worker`
script. The serving comparison ignores `import`, `worker` and other `offline` tools. It counts changes
to `shared` modules and unlisted tools.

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
The engine uses Level Zero enumeration order. Admission can narrow the visible set but blocks requests
that would require reordering it.
`--description host.json` takes a saved inventory in visible order, for example:

```json
{"affinity_mask":"2,4","devices":[{"ordinal":0,"family":"Xe2"},{"ordinal":1,"family":"Xe2"}]}
```

The saved mask must match an inherited mask. If none is inherited, the saved mask constrains the plan.
`auto` selects the full inventory of one or two devices. For more, choose a subset. Without an inventory,
`auto` stays unresolved. Both arms still need a live check of device order, effective affinity and capacity.
Saved `capacity_gib` may be exact or rounded to two decimal places as in the fit report. Live capacities
must match in bytes.

### Suites, scenarios and the time budget

`--suite` selects the planned scenarios. `screen` runs the short quick scenario for developer feedback and cannot
certify a change. `standard` runs the three deployed quick scenarios and a separate fixed-work comparison.
`extended` adds the same-tokens, long, long-two and
one-card boundaries. `investigation` takes an explicit `--cases` list and requires `--target`.

`affected` starts with `standard` and adds paired `long` and `long-two`. Unknown inputs need both.
This includes changes to the scheduler, model code, kernels, build flags and dependencies.
Omit the pairs only when the builds match and all changed files are on this list:

- `VERSION`, `README.md`, `AGENTS.md`, `CLAUDE.md` and `LICENSE`.
- `tests/`, `core/tests/`, `.github/`, `reference/` and `docs/` except `docs/model/`.
- The offline tools named in [`_OFFLINE_TOOLS`](../tools/verify_judge.py). A new tool needs both pairs.

A prompt or near-full claim always adds its named group. The plan fixes the selection before testing.
Use `plan --check` for the full check with automatic confirmation. It keeps the required edges, even
when the change does not need paired timings for them.

| Scenario | Configuration | Work per leg |
| --- | --- | --- |
| `short` | deployed | one warm-up, then gpqa-1 alone with 2048 tokens out |
| `four` | deployed | one warm-up, then four simultaneous agent turns |
| `mixed` | deployed | one warm-up, then gpqa-2 to gpqa-4 and agent-turn2 after their first tokens |
| `fixed` | `--engine-arg=--fixed-work` | the same warm-up and request as `short`, on a fresh server |
| `same-tokens` | same-tokens | gpqa-1 and edit-py alone, staggered, then concurrent; checkpoints off |
| `long` | one-slot | one 255017-token prompt, 256 tokens out |
| `long-two` | deployed | two near-full prompts at once, 512 tokens out each |
| `one-card` | one-card | gpqa-1 alone, then gpqa-1 and edit-py at once on the first selected device |

The `fixed` scenario disables [adaptive DFlash verification](DESIGN.md#one-writer) and
[early lookup](DESIGN.md#lookup). Judge changes to these policies in a deployed comparison.

`--claim decode`, `prompt` or `near-full` records the objective and makes the scenario that judges it mandatory.
`--rounding` records that paired KL is required. `--skip SCENARIO=REASON` leaves a scenario out and records the
reason in the plan and report. `--engine-arg=FLAG` passes engine flags to both arms.

Adjacent cases with the same configuration, requirement and fixed order share one ABBA block, so the quick
scenarios run in one server per leg with one warm-up. Cold or state-changing cases stand alone. Each block is four
fresh servers in order A, B, B, A. The report compares speeds after all four runs finish.
A slow first pair alone does not fail the block. The [per-run limits](#checking-a-change)
and the time cap still apply after each run.

`--isolate four` adds a final ABBA block with just `four`. Choose `short`, `four` or `mixed` from a group of
at least two selected cases. The control uses the same commands, warm-up, initial cache and request bodies.
It has its own cost estimate and follows the same cap as other requested blocks.

The report pairs corresponding legs and compares the slowest request time for that case in each. It shows
the grouped time's change relative to isolation. A change in either direction beyond the case's
[quick-round spread](#checking-a-change) on any leg flags a possible order/cache effect.
A missing or deferred control gives `unknown`. Control samples stay
out of the main metrics and do not count as additional coverage.

The planner prints each block's estimate, cumulative time, mandatory or optional cases, reasons and the uncovered
work. Estimates without matching history show as `unknown`. `--target` is a
soft limit in seconds (screen 240, standard 900, extended 1800 by default). `--cap` is a hard limit in seconds:
a block that cannot fit is deferred, never started partly, and remains listed as uncovered work. Mandatory work
past the soft target shows the overrun. If the first block has no estimate or exceeds `--cap`, planning stops
before the reservation.

The final tests run after all blocks: paired KL with `--rounding`, then the CTest edges (`api_test`, `vision_test`
and `encoder_test`, or `qwen4_api_test` and `qwen4_encoder_test`). They are always mandatory and count towards the
target and the cap. The planner prints their estimate last. Optional blocks cannot use the time they need.

Pass `--history /path/to/previous-run` to `plan` to estimate from a completed local run. Keep that directory
available through resume. The planner checks the sealed receipts and event files. It matches the host boot and
CPU affinity, device selection, builds, toolchain, image, model, cache contents, commands and ordered requests.
The reservation checks the actual devices, driver, runtime, transport and draft against that run before GPU tests.

Each arm's estimate averages its two legs. Load runs from server start to the warm-up request. Requests span
the first send to the last response, so concurrent requests count once. The remaining leg time includes teardown
and settling. The final tests use the measured time of the previous run's last pass, if it ran the same final
tests. The cumulative estimate charges admission and GPU tests once, plus one build check per arm.
Both checkouts are prebuilt, so the build cost is the time to verify their artifacts. Before each block the
runner replaces estimates for work already done with actual elapsed reservation time.

`--seed DIR` freezes a cache directory at planning time. Otherwise admission freezes the server cache from
`ENGINE_CACHE_DIR` or, if unset, `ENGINE_MTP_CACHE_DIR`. Each leg starts with private writable copies of the
scheduler costs, working memory and loader settings. Links to the keyed draft expert files avoid copying the
weights. Keep the source files in place through resume. An empty source blocks the comparison. With no cache
configured the server runs without one.

The run directory holds `offline.json` (version 2). Keep its printed SHA-256 separately. In the same clean
runner, `tools.verify.load(path, expected_id)` reads the plan using a `pathlib.Path` and that digest. It checks the
runner revision, model shards, long inputs, seed files and scenarios, and reconstructs every ABBA request contract.
The plan does not validate model compatibility or start a server.

### Run, resume and report

Both checkouts must already be built by the documented build, with their `.venv` environments. Run from the
candidate checkout (B):

```bash
uv run --locked python -m tools.verify run --plan ./verify-run/plan.json
uv run --locked python -m tools.verify report ./verify-run
uv run --locked python -m tools.verify report ./verify-run --format pr
```

`run` takes the run directory, its `offline.json` or its `plan.json`. It holds an exclusive lock on the run
directory, reads the portable host guard (22 GiB `MemAvailable` floor and a cumulative swap-page limit; override
with `--mem-floor` and `--swap-limit`) and checks the model, test inputs, builds and cache on the CPU.
It then probes the devices, checks both memory plans, runs the required GPU tests and compiles `policy.json`.
It records build-tree, toolchain and image digests, then executes the scheduled ABBA blocks in order and the
final tests. Each reservation keeps its GPU test logs and
their outcome in its own `reservation-N` directory. If they fail, the report says so and the command exits with code 2.
`resume` takes the run directory. It keeps completed blocks and restarts an interrupted
block or one stopped by the memory guard or time cap from its first A leg, in a new attempt directory. All attempts
count towards the same swap and time limits. A breached swap limit, changed identity or policy, broken baseline or
failed candidate stops recovery.

When a required block or the final tests no longer fit, `run` and `resume` print a notice to standard error and
exit with code **3**. `report.json` and `summary.md` list the uncovered work, its estimated time, the time
already used and the time left at the decision. An unknown estimate stays unknown and cannot run under a cap.
The same happens when admission and the GPU tests use up the cap, or when a block runs longer than its estimate. The
overrun block's partial attempt stays for diagnosis and its legs do not count. If one of its legs also failed, the
failure stands and a larger cap cannot retry it. Once the cap is used up, `resume` without `--cap` starts nothing and
exits with code 3 again. If the cap runs out while the first GPU tests fail or are interrupted, no comparison exists to
continue. Make a new plan with a larger cap.

For `run` and `resume`, each try of the final tests has its own `final-N` directory with its logs,
`start.json` and `outcome.json`. The report shows them as `passed`, `failed` or `not run`.
Unless they passed they are listed as uncovered, even when
every block is complete. A failure exits with code 2. `resume` tries again, and the report keeps
every earlier outcome. If the tests overrun the cap, the attempt does not count and they are deferred.

After a deferral, `resume ./verify-run --cap 1500` raises the total allowance to 1500 seconds if the old
cap was lower. Time already spent still counts. The runner records deferrals and increases in numbered
`budget-N.json` files. Keep these with the original plan, policy and receipts. Later resumes use the
new cap. The runner saves an explicit increase before checking the hardware. If those checks fail or
use up the available time before the deferred work starts, you can raise the cap again. Once a deferred
block has started, the cap is fixed until another deferral. Choose a total that covers all earlier attempts,
the checks and the remaining work. An increase cannot reset swap accounting, change the memory floor or supply
a missing estimate.

If a process was killed before it saved the outcome or reservation totals, use `resume ./verify-run
--reconcile "confirmed process kill"` after confirming the interruption. The runner keeps the partial attempt
for diagnosis. A separate process records when it detects the runner's exit. When `end.json` is missing,
the time charge runs through that detection, excluding any later wait. Without a detection record the
runner charges time through the next reservation. In this mode it always charges swap through the next reservation.
Recovery requires the original host and boot, a recorded starting point and continuous counters.
The last reservation's closing host check must pass even when all tests passed. Missing or reconstructed
totals leave the report incomplete. A failed host check or a breached swap limit fails verification.

Each `block-<block>-attempt-<attempt>` directory holds `start.json`, append-only `events.jsonl`, server logs,
per-leg cache directories and the attempt's `outcome.json`. Only complete blocks get `receipt.json` and a
`sealed` link. Receipts pin the event and log digests and record the starting and ending cache
digests. The report reads the run directory offline and writes `report.json` and `summary.md` with block status,
attempts, candidate failures and per-scenario request medians. `pr.md` contains only the public verification
section. `--format pr` prints it alone. Supply `--head` with the full PR commit to mark a stale comparison.
Rendering succeeds even for a failed check. Read the first line for the result. Fixed suites collect one
round per group. A group that needs a repeat remains unfinished in a fixed suite.

Before admission the report can show the plan and an early GPU test failure. Once `admission.json`
exists, the report checks the saved offline plan against it. It also checks the frozen comparison
when present. Standalone GPU results bind the plan and reservation start. In piece mode the report
checks the reservation seals, results and suite logs, including failed tests. If the worker saved the
failure and pinned its logs before it stopped, the report shows the failure and marks the reservation
incomplete. A GPU result alone cannot establish a failure. An unfinished worker cannot earn a pass.
If evidence fails validation, `report` exits with code 2 and leaves the previous
report files in place.

A local wrapper supplies its own lock, paths, admission, history and guards by calling the same library functions:
`plan.admit_reserved(guard)`, `plan.comparison(...)`, `verify_resume.freeze(...)`,
`verify_resume.progress(...)` and `verify.execute_plan(root, expected_id, run_id, reserve)`. The reservation
callback yields a `verify.Reservation` with the compiled policy, preflighted runner, GPU test result, identity
digests, floor, swap limit, guard sampler, optional local timing history, reconciliation callback and
final test callback. Without the last one the final tests stay `not run`.

To prepare inputs before reserving devices, call `prepared = verify.prepare(plan, directory, floor_gib)`
from B with a freshly loaded plan and a private output directory. A worker can reopen the plan with
`verify.Prepared(data, trusted_sha256).restore(offline_path)`. Pass `prepared.data` privately and retain
`prepared.sha256` separately. The worker checks file metadata and the environment before reuse. Under each
reservation call `plan.admit_reserved(guard, prepared=prepared)` and pass the same preparation to
`Reservation`. Device identity, available memory and both memory plans must pass again every time.

### One reservation per piece

Use a new run directory for this mode. Your script schedules each piece. From B, outside the device
reservation, read the offline plan by its retained digest and prepare the inputs once:

```python
from tools import verify
from tools.verify_files import publish

plan = verify.load(root / "offline.json", offline_sha256)
prepared = verify.prepare(plan, root / "cpu", 22)
publish(root / "prepared", prepared.data)
pin = prepared.sha256
name = verify.next_piece(root, prepared)
```

Use absolute paths. Keep `pin` separately from the private file. To restart your script, use
`verify.Prepared(raw(root / "prepared"), pin)` with `raw` from `tools.verify_files`.
For each name, reserve the devices, run this worker from B and release them when it exits:

```bash
python -I tools/verify.py piece "$root" "$name" --prepared "$root/prepared" --prepared-id "$pin"
```

Exit 0 means the worker passed or skipped optional work under the budget. Call `verify.next_piece(root,
prepared)` outside the reservation before queuing again. `None` means finished. Exit 3 means required
work is deferred. A later worker may raise the cumulative cap with `--cap SECONDS`. Stop on every other
nonzero exit. Render `report` separately. Keep `--run-id`, `--mem-floor` (GiB) and `--swap-limit` (pages)
the same across workers. Their defaults are the offline digest, 22 and 262144.

Names in order are `gpu`, `matvec` for Qwen4 only, `block:1` through the last planned block, any required
`kl` and `kl-prompt-512` pairs, then `edges`. Each block runs A, B, B, A in one worker. The worker checks
the next name, earlier receipts, input identities and live admission. It saves suite logs under
`reservation-N/suite` and seals each result with its cumulative totals. The first hold charges preparation
once. Later holds add active time and swap deltas from their own starts.

Each final suite gets a fresh `final-N` record pointing to its reservation's logs. `complete` means that
suite passed but another is due. Only the last pass closes the sequence. A suite that overruns the cap
stays `stopped`. Raise the cap explicitly to retry that suite with new logs. Earlier passes still count.

After admission, each final worker checks that the remaining suites fit. A completed piece run prices
them by adding only their successful durations. Admission time counts against the cap but not towards
suite estimates. If the source run timed the final tests together, each worker conservatively checks
the full estimate because the individual costs are unknown.

Only a sealed reservation counts. After confirming a kill, pass `reconcile_reason=reason` to `next_piece`
and `--reconcile "$reason"` to the worker. If the last `piece.seal` is missing, repeat that piece in a
new reservation even if `piece.json`, `end.json` or a block receipt already says it finished. An incomplete
block restarts at A. The old logs and outcomes stay available for diagnosis. The recovery seal records
the interruption and charges the earlier work without counting it as a pass.

On Linux, a separate process stops the server or test command and its children if the worker
dies. The next worker waits for cleanup. If another server owns the port, free it and retry the
same piece. A port conflict does not count as a failure of either build.

If `end.json` is missing, recovery uses the stop time and swap counter from a separate observer and
the saved samples. If the observer left no record, charge all swap through reacquisition. This can
include other jobs. If that exceeds the limit, start a new check. A broken seal, changed
evidence or a breached swap limit stops recovery. Time already used counts against the cap.

### Freeze a comparison

The reservation owner has exclusive access to the run directory. Load `offline.json` with the retained
digest and obtain fresh eligibility from `plan.admit_reserved(guard)`. For synthetic observations use
`plan.admit(inventory, a, b)`. Neither result authorizes execution. Once the builds and policy are verified:

```python
comparison, manifest = plan.comparison(
    eligibility, run_id=run_id, build_a=build_a, build_b=build_b, toolchain=toolchain,
    image=image, transport=transport, build=recipe, limits=digest(raw(root / "policy.json")),
    floor_gib=floor_gib, swap_limit=swap_limit,
)
verify_resume.freeze(root, comparison, manifest, policy=raw(root / "policy.json"))
```

Use `digest`, `raw` and `publish` from `tools.verify_files`. Supply SHA-256 digests for both build trees,
the toolchain and the image. The policy records the primary profile digest, model name, selected ordinals,
claim, objective, cases, gates, limits and sample counts; its claim and objective must match the plan. The
profile uses the selected physical IDs in order, the effective mask (`unset` for no mask), transport and
build recipe. One-card blocks use their single selected device and its narrowed mask.

`freeze` publishes `admission.json`, then `policy.json`, then `plan.json` (version 1) in the same directory.
All are write-once. The admission file has two keys: `comparison_sha256` hashes the exact intended `plan.json`
bytes, and `manifest` holds the fixture object. If publication stops between files, retry `freeze` with the
identical comparison and policy. The saved manifest suffices when the caller omits it.

`Comparison.fixtures` hashes only the canonical JSON bytes of `manifest`. Its keys are `version` 1,
`offline_sha256` equal to the retained digest, `target` from `dataclasses.asdict(eligibility.target)` and
`draft_sha256` equal to the lowercase SHA-256 of the drafter or null when absent. `Comparison.argv` preserves
the planning arguments, starting with `plan`, which requires both files on recovery. Receipts use the
digest of `plan.json`.

On resume, reload the offline plan, repeat admission and rebuild the comparison with the original run ID.
Pass it to `verify_resume.progress(root, comparison)` under the guard. A changed admission, policy or offline
file blocks recovery. Free memory is checked afresh and stays outside the comparison identity.

## Checking a change

Before a pull request, the [optional benchmark](BENCHMARKS.md) times one idle server. Use `-r 1` for a quick
check or the default five passes to see how much the results vary. Neither replaces a test level.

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

### Checking in separate reservations

From B, use the reviewed runner and two clean, built checkouts as for [a comparison](#planning-a-comparison-offline).
Prepare once without devices. Keep the last line of output, the preparation digest, separately.

```bash
root=$HOME/check-run
runner=../main
python=$runner/.venv/bin/python
script=$runner/tools/verify.py
"$python" -I "$script" plan --check --a "$runner" --model /path/to/first.gguf --out "$root"
```

Pass the claim, rounding, edge skips, engine arguments, test profile, Qwen4 paths and baseline options at
preparation. Use `--runner .` and B's interpreter and script to test a reviewed candidate runner.
The plan lists the configurations for admission. The check decides how often to run each one.
With `pin` set to the saved digest, ask for the next operation outside each reservation:

```bash
"$python" -I "$script" next "$root" --prepared "$root/prepared" --prepared-id "$pin"
```

Stop on any error or `done`. Otherwise set `name` to the printed name and run the
[piece worker](#one-reservation-per-piece) once under a new reservation:

```bash
"$python" -I "$script" piece "$root" "$name" --prepared "$root/prepared" --prepared-id "$pin"
```

Release the devices before calling `next` again. It rebuilds `results.jsonl`, `events.jsonl`, `summary.md`,
`report.json` and `pr.md`
from the saved checks. Each `reservation-N/suite` holds that operation's evidence. On failure call `next`
for the failure report. After an interruption, start at `next`; a missing seal requires the same `--reconcile`
reason on both commands. The check keeps each ABBA round, stored two-run screen and long comparison whole.
Each round has both arms. If the host moves before `long` can use a stored result, the judge runs A again
in the same reservation as B. A blocked check can resume on the same boot once the cause clears. A failed
comparison or test stands.

### Inputs and verdicts

`--devices` is the required visible GPU count (1 or 2, default 2). Set `ZE_AFFINITY_MASK` to select a subset.
The one-card edge uses the first entry of that mask, or device 0 without a mask. Use a fresh output directory.
For each step the runner compares CTest discovery and JUnit results with the required names in `tools/check_ctest.py`.
A missing, disabled or skipped required test blocks the check. `results.jsonl` records the selection and each
outcome, including extra tests. A failure in any test stops the check. The step's log and JUnit file are
`ctest-<step>.log` and `ctest-<step>.xml`.

Pass `--fixture-manifest manifest.json --fixture-root bundle --identities identities.json` for a verified bundle.
The default inputs also accept `--identities` alone. Pass the first GGUF shard under its published name.
Preflight checks every model shard and selected drafter for CTest and both servers against the download pins.
This covers the embedded tokenizer, template and any embedded MTP head even with `--no-draft`.
A loose MTP head needs the exact flat manifest and every tensor. DFlash needs the pinned config and weights.
For both Flash-Next and Qwen4, `draft-vocab.u32` has no pinned calibration and blocks the check.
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
Preflight also checks each server's selected projector, including a separate `--engine-arg=--vision=PATH`.
The runner defaults `FLASH_MODEL_DIR` to the Flash-Next shard's parent. It checks both `dflash/` and `mtp/`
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
| 3. Quick round | short, four and mixed in one deployed ABBA group; [repeat once if needed](#reading-a-comparison) | a run fails or the group shows a regression |
| 3. Fixed work | `quick-fixed`, a fresh ABBA group, and `quick-fixed-2` if needed | a run fails, draft acceptance drops or matching work shows a regression |
| 4. Claim | `--claim decode` uses quick's group decode speed. `prompt` and `near-full` use group time to first token for long and long-two respectively. `--rounding` adds `kl_test --ab` between both arms' dumps | a regression or a failed test |
| 5. Edges | `api_test`, `vision_test`, `encoder_test`; then same-tokens, long, long-two, one-card on B. Pair affected long groups as for `affected`. Reuse step 4's groups | any fails; long's first token is over 1% later than main's |

With `--rounding`, both arms decode the KL set one token at a time. For `--claim prompt` the check also compares
a second pair of dumps with `prompt=512`. Each arm reads the first 511 tokens of each segment on the prompt path
and scores the rest from position 511 (zero-based). The two comparisons have separate rows in `summary.md`.
Each model's KL gate ([Tolerances](#tolerances)) applies to the full set. A prompt suffix dump must have finite scores. `kl_test --ab`
requires matching positions in each segment and reports the paired change on that suffix.

A run fails when its server exits or logs an error, a request ends with an error or without a finish, no token comes
for 60 s while a request is open, a scenario takes over twice its A run's time, the host swaps out over 1 GiB more
than the A run did, or `MemAvailable` falls under `--mem-floor` (22 GiB by default; the server is then stopped).
`--skip EDGE=REASON` leaves an edge out; the verdict then says "pass, with edges not run" and `pr.md`
marks the check partial. When long is unpaired, compare B's first token with stored main and run a
fresh A if no stored time clears it.

With `--baselines DIR`, main's runs that pass are kept in `DIR/<main commit>.json`, with the host's state at the
time: `MemAvailable`, swap in use, the CPU governor, and each card's free memory from `--vram-cmd`
([ADR-0058](adr/0058-main-runs-are-stored-fresh-abba-decides.md)). A later check against the same commit, model,
prompts, scenarios and `--baseline-key` can use them while the host is within 6 GiB of
`MemAvailable`, 2 GiB of swap and 1 GiB of each card's free memory, the governor is the same, and under a quarter of
the CPU is busy while the check runs nothing. With matching serving inputs and no claim, two B runs
against stored main suffice for the quick checks. The grouping control uses the historical spread
(short 1.5%, four 10%, mixed 4%) only to flag an order or cache effect.

### Long-context control without drafting

Use `--controlled-long` separately when the adaptive runs did different work. It adds no server starts to
the usual check. Before reserving the cards,
[restore the coding histories](https://github.com/avra-m3/c0ven/blob/main/tools/workloads/README.md) on CPU.
The control checks the file and request hashes against the [frozen selection](../reference/workloads/selection.json).
It sends only the first `reasoning-edit` history from Open-SWE-Traces. It never executes tool calls.

```bash
python3 -I tools/check.py --a ../main --model "$model" --out ../control --controlled-long ../bundle/requests.jsonl
```

For a near-full context, replace the last argument with `long-255k` to use the checked-in prompt instead.
Use an empty output directory. Add `--preflight-only` to check the prompt and model shards without a GPU.

One ABBA round starts four fresh one-slot servers. Each runs the usual warm-up and one greedy request for
128 output tokens. There are no other suites, stored runs or retries. Both arms run without a saved engine
cache and use `--no-draft`, `--fixed-work`, `--deterministic`, `--checkpoints=0` and `--no-vision`.
Deterministic mode disables adaptive expert swaps. This control cannot measure their benefit or replace
the adaptive check.

The runner stops on early completion, unverified or active drafting, or different output hashes, prompt pieces,
work counters, plan hashes or expert counts. For matching work, `summary.md` gives the median and range on
each arm for time to first token, engine prompt time, decode rate and total request time. Exit 0 means the
comparison completed, not that B passed a speed threshold. Missing page counts or at least 4,096 pages swapped
out during any measured request make timing inconclusive (exit 4). A failed comparison exits 1.

### Reading a comparison

The direct check and the piece workers use the same rule. The runner compares the two clean Git trees,
including the dependency lock. Tests, licence, CI, reference files and docs outside `docs/model/` do
not change serving. Build settings include compiler records, tool versions and the ggml path.
Byte-identical engine libraries and kernels can settle the native comparison even when build settings
differ. The core finds the kernels and the default routing profile relative to the loaded library. The
[case selection](#suites-scenarios-and-the-time-budget) still accounts for changed files and build settings.
The servers get the same engine flags. The loaded
drafter must match the selected one on both sides. Matching serving inputs get observations without a speed
verdict or repeat. Unknown inputs count as changed. A missing drafter observation cannot prove a gain.

The `fixed` group uses a 1% margin on total request time. Each leg starts a new server. Window prices
are seven units plus the row count. Expert swaps run at prompt end and every four plans when eligible,
never in idle time. A [deferred exchange](adr/0108-skip-busy-exchanges.md) makes the timing
inconclusive even if both arms skip the same number of rounds.
The scheduler keeps its initial costs and ignores saved prices and measured times.
The engine can still evict idle slots from the resident KV cache by age.
The swap ring can return spare memory after it has held more than it needs for 300 seconds.
This check misses self-tuning, parallel requests, long prompts, one-card operation and memory pressure.
For a base without the option, use `--skip fixed=unsupported`. The report marks the check partial.

Compare the output hash, length and finish, the change in work counters, the expert cache size and
a running hash of plan numbers, kinds, rows and misses since load. If main varies, report observations
only. If the candidate differs, list the changed fields and withhold the time verdict. A lower share
of drafts kept or fewer drafts kept per verification window fails against a stable main only when serving
inputs differ or are unknown. Missing evidence, including host swap readings, leaves the timing inconclusive.
A leg with at least 4096 host pages swapped out during the request gets
one fresh try. Both attempts count towards the limits. A second such reading rules out a timing verdict.

For the other groups set `--margin PERCENT` before the run (default 5, one part in twenty of throughput or waiting time).
The plan fixes the margin. A clean result means the group showed no loss of that size and no scenario
crossed its guard in the final comparison. Noise can hide a slowdown of 5% or even 10%. A median can
hide a much larger loss on a single request. Two noisy rounds can report a regression on identical code.

These groups have two measures: decode speed and time to first token. Match requests by scenario, ID, mode
and input length. For each request average the two paired log ratios in ABBA order, A/B for speed and B/A
for time. Take the median across requests, then the mean across rounds. Positive means worse. Requests
share a server and do not count as independent samples.

Estimate noise from the two A legs and the two B legs of each round, plus pairs of matching stored A runs.
For each pair take the median log ratio across requests. Divide the root mean square of these values by
√2. Use at least half the log margin, then divide by the square root of the round count. Allow at least
half the difference between rounds. The report converts the measured change and the loss plus this
allowance back to percentages. The possible loss is an estimate, not a confidence limit.

Repeat the group once if either loss reaches half its log margin. A missing repeat leaves the result
unfinished. A regression needs a loss in both rounds on the same measure, with the average above the
allowance and at least half the log margin. Otherwise the result is inconclusive if either possible
loss reaches the margin.

Each scenario also has a guard on both measures. Use the same calculation on just its requests, with
twice the allowance because several scenarios can raise an alarm. A loss reaching both the margin
and this wider allowance asks for the group's one repeat. It is a scenario regression if both rounds
are worse on that measure and their average still reaches both thresholds. The group result can
stop the check even when no scenario does.

Even with noisy timings, repeat on a measured scenario loss of twice the log margin or 25%, whichever
comes first. After the repeat, apply these thresholds to the average log loss across both rounds.
Unless a regression takes precedence, reaching either threshold or a possible scenario loss of 25%
leaves the result inconclusive. A first-round loss alone need not prevent a clean result.

If a scenario loses at least the margin or 25%, whichever is smaller, in round one but falls below
that mark on the repeat, the report lists the first loss as “seen once, not repeated” unless the
two rounds confirm a regression on that measure. The result line points to those losses.
Variation may mask the underlying change, and no verdict covers skipped workloads.
The [hard limits](#checking-a-change) still apply.

`--min-gain PERCENT` sets the minimum useful improvement for a named claim (default zero). The group
gain must beat it after subtracting the same allowance. A claim alone never triggers a repeat.
Review a measure worse on every request, even by a little. Individual changes, total time, gaps and
drafting counters provide context. The single request in `short` is also its scenario median.
The report names requests whose observed main range spans a 10% drop in speed or rise in waiting time.

A regression stops the check and exits 1. An inconclusive result, an unfinished repeat in a fixed
suite or an unconfirmed claim lets the remaining work run. The last worker, `run`, `resume` or
the direct check then exits 4 (**needs a decision**). Clean or unchanged serving inputs exit 0
if the tests pass and any claim is confirmed. A skipped test or missing repeat leaves coverage partial.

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
The end event reads the drafting flag from the native core's load log and the drafter provider from the core's
`engine: drafter:` line. A single load with drafting disabled establishes `actual_drafter: "off"`; a single load
whose log names DFlash or MTP establishes that provider. Missing or ambiguous observations leave the flag and
provider unknown. The engine's fit rows give placement and memory use where available.

Request events include the SHA-256 of the posted bytes, the output deltas (including tool calls), their SHA-256
as compact JSON with sorted keys, and the server's usage object. Missing usage leaves the token count and rates
unknown. The client times output chunks, which can contain several tokens. Gap percentiles use nearest rank
(round the percentile times the sample count up). When `C0VEN_TOKEN_TIMING=1` (the check sets it; the front end
leaves it off by default), the front end records nearest-rank percentiles of the gaps between token chunks it
receives, labelled as front-end receive gaps rather than emission times. The prompt piece sizes the engine
reports are recorded whether or not the variable is set. The check sends a bounded request id
header, reads them back from `/metrics`'s recent entries and writes them on the request event. Missing or
malformed values stay null, and a concurrent scenario leaves its aggregate prompt piece order unknown.

The check writes the buffered requests after the second `/metrics` read. One `scenario_counters` event holds
both snapshots, including page faults, and the shared work. Counter differences require the same engine PID
and process start time. Expert swap time is separate from host swap-out. The group rate divides all completion
tokens by the time from earliest send to latest finish. The summary keeps the slowest request time.

The check also writes `host-<run>.json` for each leg with the requested device count, affinity mask and observed
engine card rows, and `metrics-<run>-<scenario>.json` with the raw before and after snapshots, so later legs do
not overwrite earlier ones. The offline readers still accept the older `host.json` and `metrics-<scenario>.json`
names. Server logs keep the startup fit rows, placement, backing, peer or host-staged exchange, SPIR-V fallback
and drafter lines. `tools.verify_execution` reads these files and the events; unknown fields stay unknown.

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
It applies to all directories and adds to the tests required by each saved check. The report uses the saved
CTest and encoder results, including blocked tests. For older checks with only text logs, the selection is
unknown unless you supply an inventory.

Choose an `--out` directory outside the saved checks. Keep `report.json` and `summary.md` private. Only `pr.md`
is for publication. `--format pr` prints that same Markdown and needs no output directory. Pass the pull request's
commit ID to `--head` to flag a report that tested a different commit.

Exit code 0 means the report was produced, even if the saved check failed or stopped early. Invalid arguments,
an invalid inventory, a directory with no recognized evidence or a file read or write error give exit code 2.

### Replay, controlled tape and paired costs

[`tools.verify_replay`](../tools/verify_replay.py) is the replay state machine. Fixed-history mode sends each
recorded request body unchanged, keeps the injected delay separate from engine response time and records a break
when the generated answer differs from the next recorded history. Closed-loop mode follows the model's own tool
calls against a deterministic saved fixture, validates each call, returns only its matching saved result and
stops on wrong or unsupported calls. Wrong calls, unsupported branches and truncation stop credit separately.
Sampling flags are copied from the supplied body unchanged. The host tests drive both modes with fake streams.

[`tools.verify_tape`](../tools/verify_tape.py) checks a controlled continuation and saved-state restore experiment.
Each step records the scores the model gave candidate next tokens before choosing one (and, when observed, the
guessed tokens proposed before it). Comparisons are exact. They reject observed differences in positions, tokens,
scores, guessed-token state and proposals, work, placement, prompt pieces and memory backing. A restored run must
show the engine's restore counter move and must not recompute the whole prefix. The experiment needs a second
uninterrupted X and a second uninterrupted Y, the controls, from the same process. If either control differs from
its first uninterrupted run, exact comparisons cannot tell a bad restore from ordinary run-to-run variation, and the
outcome is `unknown`. Fresh Y is the first run after the model loads, so its control also catches a first run that
differs from later ones. The engine is only reproducible with
[ADR-0016](adr/0016-how-a-change-is-judged.md)'s switches (`--deterministic`), so a run without them will usually
end there. Fresh Y and its control run on clean pages before X leaves its tail in the pages. Y is then
restored from X's checkpoint and compared with fresh Y, X is restored after Y and compared with fresh X, and a
second X restore is checked too. Missing scores or other unobserved evidence also give `unknown`, which is distinct
from `different`, and neither gives a break-even number. Identities bind the arm, binary, model, tokenizer, prefix,
settings and device layout, so cross-arm reuse is rejected. The cost profile pays the model load once per arm, the
checkpoint save once on the reuse arm from the saving run, and the remaining costs per continuation; it reports the
break-even continuation count when the outcome is equivalent. Saved-state reuse stays diagnostic only and is
disabled for acceptance: restore resets drafting and omits the last row's scores.

[`tools.verify_costs`](../tools/verify_costs.py) defines paired text-only and image cases under default card-to-card
transfers and transfers staged through host memory, separating first image encoding, repeated encoding and cached
prompt reuse. A sample's transfer mode, phase, encoder time and cache use must be observed from the run; case labels
are never copied into samples. A pair with any missing or mismatched observation is blocked: it gets no comparison,
so it shows neither labels nor a time difference, and its problems are listed with the matrix's issues. The engine
reports no encode phase and no encoder time, so a live run can observe only cache hits, from cached tokens; first
and repeated encoding stay blocked. Timing collection enabled and disabled is compared only on identical builds.

[`tools.verify_picks`](../tools/verify_picks.py) parses the core's diagnostic `ENGINE_AUDIT_PICKS=1` `PICK` lines
into typed `Pick` events carrying the caller's request identity. The flag is off by default and diagnostics only;
when off, the core checks one cached boolean per sample and formats nothing. At each token-sampling point in the
core's sampling routine (`produce()`), the core writes the candidate token scores (logits) before the sampled token
advances. It does not log scores for forced input rows or for guessed tokens emitted outside `produce()`, and the
Engine interface cannot force a token other than the model's sample. For a lone writer the same flag logs
`DEPTH` followed by the slot, the number of tokens already generated and the draft length requested before
the probability cutoff. For a lone DFlash decode block, `VERIFY` gives the slot, tokens already
generated, drafts verified, drafts accepted and the sampler probabilities of the drafts before any
verification cut. This includes the first below-floor pick if the verifier checked it. A plain step
can report zero verified with probabilities still present. The line has no token IDs or match estimates.
`OUTCOME` gives the same slot and generation count, the number of tokens emitted and whether the first
draft omitted by the verifier matched (1 for a match, 0 for a mismatch, -1 if unknown). A pick withheld
by the probability floor is not an omitted draft. An emitted bonus can reveal the outcome even when it
ends the request. Use the emitted count to bound acceptance: the target may score past a stop token.
Match records by slot and generation count. A `DEPTH` need not have a `VERIFY`: lookup can replace
the proposal, for example, or another writer can join before verification.

To check the whole DFlash proposal for a lone writer, set `engine_config.draft_max` to seven.
This disables adaptive verification and early lookup. Probability stops and ordinary lookup still
apply. Time runs with diagnostics off.

[`tools.verify_live`](../tools/verify_live.py) records a live `Engine` tape as `RunEvidence` and converts measured
image requests to `ImageSample`. Pass timing samples and the binary hash to `verify_costs.OverheadSample` directly.
`EngineTape` requires drafting off. It refuses a configuration with a drafter, and it also raises if
the engine's draft counters move during a run, so an engine opened elsewhere with drafting cannot pass. With drafting
off there is no guessed-token state or proposal, so those fields are recorded as observed empty. Processed and
prefill rows come from the engine's prompt-row counters, prompt pieces from the row counts of the engine's
prompt-pass timing records for the continuation (unobserved when it kept none), and placement from end-of-run engine
counters. The engine has no reset counter, so resets are recorded as unobserved and do not block a result. The
diagnostic score log is enabled only in scored runs; each run's `PICK` lines are captured separately, other stderr
is forwarded, and matching scores are attached to sampled token steps under that run's request identity. A step
without a matching `PICK` line keeps `scores=None` and comparisons give an unknown outcome. Because `PICK` formatting
runs under the engine lock, timed runs use `audit_picks=False`; a separate scored run with `audit_picks=True`
supplies steps and scores, merged by `merge_scored`, which raises when the two runs did not observe the same state
and tokens. The image adapter never reads transfer mode, phase or encoder time from result labels; callers pass them
only when observed.

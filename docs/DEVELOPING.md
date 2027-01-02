# Developing

This page covers building the C++ core and its kernels and running its tests. From
[the Python half](#the-python-half) on, it covers the front end, the control plane and the tools.
[Releases](#releases) says how a version is made.
[ADR-0024](adr/0024-repository-layout.md) says where code goes, and [TESTING.md](TESTING.md) says how a change is
checked.

## Build

The core builds in the image that the [`Dockerfile`](../Dockerfile) defines
([ADR-0025](adr/0025-the-engine-image.md)). It needs the Level Zero headers, `ocloc` and the llama.cpp tree at
`/opt/llama.cpp`, and the image provides all three. Build the image with
`docker build --target engine -t c0ven/engine:<tag> .`; CI does not publish it
([ADR-0043](adr/0043-publish-only-the-serving-image.md)). Then start a container with the cards, the model and the checkout. The
render group's id is the group of `/dev/dri/renderD128` on the host (`stat -c %g /dev/dri/renderD128`):

```bash
docker run -d --name engine-dev --label project=c0ven --device /dev/dri --group-add <render gid> --ulimit memlock=-1:-1 \
  -v <model dir>:/models:ro -v c0ven-cache:/home/ubuntu/.cache -v <checkout>:/src -w /src \
  c0ven/engine:<tag> sleep infinity
docker exec engine-dev bash -c 'cmake -S /src -B /src/build -G Ninja -DENGINE_WERROR=ON && ninja -C /src/build'
```

The development build includes tests. The serving image sets `-DBUILD_TESTING=OFF` to omit test executables
and reference kernels. Use the same setting when reusing prebuilt kernels.

The build makes:

| Output | What it is |
| --- | --- |
| `build/kernels/<ip>/*.bin` | `ocloc` compiles each [kernel module](../kernels/CMakeLists.txt) for the chips in `ENGINE_AOT_DEVICES`: `bmg-g21`, `bmg-g31`, `acm-g10`, `acm-g11` and `acm-g12` by default. The loader selects binaries by IP directory. Use a fresh build directory when removing a chip from this list. |
| `build/kernels/families.txt`, `build/kernels/spirv/<family>/*.{spv,options}` | The [build rule](../cmake/kernels.cmake) produces SPIR-V and build options once per chip family. The manifest maps each family to its directory. A card without matching binaries compiles its family's SPIR-V at load. `-DENGINE_PREBUILT_KERNELS=ON` reuses the manifest and compiled modules in `build/kernels`. |
| `build/core/libengine-<level>.so`, `build/core/libengine.so`, `build/core/cpu_levels.tsv` | the C ABI of [`include/engine_api.h`](../include/engine_api.h), one library for each CPU level, each with ggml built for that level. They export only the `engine_` symbols. `libengine.so` links to the first level's; given it, the control plane loads the first level in `cpu_levels.tsv` whose features the CPU has ([ADR-0059](adr/0059-a-library-for-each-cpu-level.md)). `ENGINE_LIBRARY` set to a `libengine-<level>.so` loads that level |
| `build/core/libengine_core.a` | the core itself, which the tests link |
| `build/core/tests/*` | the core's tests |
| `build/tools/route_profile` | builds the routing profile the expert cache starts from, by running the reference prompts through the prompt path |

ggml's CPU backend uses nine x86-64 builds for `ENGINE_CPU_LEVELS`: `zen4` (the reference build's CPU flags),
`icelake`, `cascadelake`, `skylakex`, `alderlake`, `haswell`, `sandybridge`, `sse42` and `x64` by default, with
ggml's own flags for each ([cmake/ggml.cmake](../cmake/ggml.cmake)). The `engine` image prebuilds `/opt/ggml` for the
pinned `/opt/llama.cpp` commit; `-DENGINE_GGML_DIR=` (pointing at another tree at the same commit) or
`-DENGINE_GGML_PREBUILT_DIR=` builds those levels from source in a serialized Ninja `ggml` pool. The tests and tools
link the first level's. `-DENGINE_CPU_LEVELS=zen4` builds one level, for a faster build. `-DENGINE_CHECK_LISTS=ON`
makes a release build throw when two threads call one command list at once, as a build without `NDEBUG` always does
([ADR-0077](adr/0077-one-thread-uses-the-cards.md)).

## Tests

To check a change to routed experts, use a configured build in the engine image. Neither command
needs a checkpoint or a card.

```bash
cmake --build build --target check_moe
uv run --locked pytest -q tests/host/test_expert_banks.py tests/host/test_memory_tiers.py \
  tests/host/nemochonk/test_placement.py tests/host/nemochonk/test_route_profile.py
```

`check_moe` builds the executables with the `moe` CTest label and runs them. It leaves kernel modules
and serving libraries out of the build. Register a host test with `engine_test(name MOE SOURCES …)`
in [core/tests/CMakeLists.txt](../core/tests/CMakeLists.txt). Check the skips: the CPU products need
the first ggml level's instruction set and the disk tests need direct reads. For the full checks see
[TESTING.md](TESTING.md).

```bash
docker exec engine-dev bash -c 'cd /src/build && ctest -LE gpu'                       # no card needed
docker exec engine-dev bash -c 'cd /src/build && ENGINE_EXPECT_GPUS=2 ctest -L gpu'   # on the cards
```

| Test | Level ([TESTING.md](TESTING.md)) | What it checks |
| --- | --- | --- |
| `gguf_test` | 1 | the GGUF reader against the census of the IQ3_S file |
| `open_model_test` | 1 | model selection, invalid alignment and tensor ranges that overflow |
| `direct_test` | 1 | the loader's thread probe reads the largest shard, and gives 8 threads without reading a file under 1 GiB; no card, no model |
| `expert_banks_test` | 1 | the [same schedule](../core/tests/expert_banks.tsv) as the Python planner, including two banks in a block and a separate draft |
| `reshard_test` | 1 | quantised block and expert round trips, page intersections and recovery of overwritten host slots |
| `parallel_test` | 1 | the caller receives a failed task's exception after every helper stops using the job; the pool accepts the next job |
| `engine_thread_test` | 1 | plan and slot bounds, queued events, failed wake and retry, page copies and private prefix tails |
| `kv_share_vm_test` | 1 | KV growth, eviction and refill with different slot sizes on each rank, including deficits in different layers |
| `expert_movement_test` | 1 | routing, placement, compaction and publication after every rank finishes |
| `expert_misses_test` | 1 | duplicate reads, cancellation and errors with single and overlapping batches |
| `nemochonk_misses_test`, `nemochonk_moe_test` | 1 | whole and split CPU products, output ranks, shortcut submission and tier changes with simulated cards |
| `qwen4_expert_read_test` | 1 | unaligned spans, per-rank staging and cache refill with a failed transfer |
| `mrope_test` | 1 | the M-RoPE positions an image gives a prompt's cells, against transformers' rule; no card |
| `yarn_test` | 1 | YaRN's angles and magnitude, against [MODEL_LAYER.md, section 3.3](spec/MODEL_LAYER.md#33-rope-821-832); no card |
| `yarn_kernel_test` | 3 | the rotation at position 1,000,000 in `idx_prep` and `p_idx_prep`, with and without YaRN, against a scalar reference |
| `experts_test` | 1 | the CPU's expert products with and without the SwiGLU limit, on both of `compute_many`'s paths, against the formula on ggml's dot products, 1e-5; no card |
| `quant_test` | 1 | every quantised type's block size and fields against ggml's, the runs layout on random blocks, those blocks' values within the size of the files' weights, and ggml's CPU dot product against its dequantisation; no card |
| `multirow_test` | 1 | unpacked rows and multi-row products against ggml bit for bit, including odd counts of IQ4_NL blocks |
| `cpu_experts_test` | 1 | single tokens, batches and split down weights against ggml dots bit for bit; the number of pool jobs for whole and partial tiles, strided tails and scatter destinations |
| `ngram_test` | 1 | the resident and file-backed IQ3_S tables return identical rows for random tokens and predecessors; `NGRAM_TEST_HUGE=1` requires reserved pages |
| `row_cache_test` | 1 | the n-gram table's row cache: a row put is found byte for byte, a row in the same slot replaces it, ids past 2^32, and the rows 17 GiB holds at 90 B a row and an 8-byte tag; no card, no model |
| `ze_smoke_test` | 2 | a kernel runs on every card, and one card waits on another's event |
| `matvec_test` | 3 | the weight products of every quantised type on random blocks, and of every type the file holds on its rows, against ggml's dequantisation, 1e-5 |
| `moe_test` | 3 | the decode step's grouped expert products of `moe.cl` equal `matvec.cl`'s bit for bit, for every type `moe.cl` takes on random blocks and every one the file holds on its experts, and every group size |
| `qwen4_hc_test` | 3 | split prompt activations, single and paired mirrors, router decisions and rank-ordered expert sums. Qwen4Exp's fused RMS scales and BF16 rows match the separate normalisation bit for bit |
| `gdn_chunk_test` | 3 | Qwen4Exp's chunked DeltaNet against the scalar delta rule and sequential recurrence. Packed runs match single runs exactly. Two rows near an FP16 midpoint check which square rounds first in the output norm |
| `qwen4_gdn_chunk_test` | 3 | Qwen4's prompt DeltaNet against the scalar delta rule across chunk boundaries |
| `qwen4_qsa_selection_test` | 3 | both Qwen index policies against a global block sort for one or two ranks, prompt and decode |
| `qwen_router_test` | 3 | both Qwen routers against host ranks and weights at full and partial widths, prompt scans across tile boundaries and route sums |
| `nemochonk_kernels_test` | 3 | Nano attention, packing, connections, projections, GDP state and padding, routing and MXFP4 products against scalar references; on Xe-HPG, at most 32 KiB of local memory and no spills for prompt attention |
| `mxfp4_test` | 3 | MXFP4 expert products against a scalar reference, with mixed scales and with only scales too small for FP16; no model |
| `step_rows_test` | 3 | grouped slots and BF16 products across narrow and wide steps, batched NextN projections and tails, Q8 bytes and scales, streamed KV epoch wrap and recovery after miss overflow or a full ring |
| `topk_test` | 2 | `topk_rows` against the host: the k largest of rows of up to 248,320 values, ties to the lower indices, both of its paths |
| `gemm_test` | 2, 3 | the prompt path's fp16 and bf16 products on the XMX units, including the bf16 4-token, 1- and 2-row-tile and 9- and 11-sub-group variants, and the DPAS register layout, 2e-3. On Xe-HPG, packed products match the plain products bit for bit across prompt replays |
| `swiglu_limit_test` | 3 | the experts' gate and up kernels built with and without `-DSWIGLU_LIMIT`, against double precision on random IQ4_XS weights: 1e-5 for the decode kernels, which also agree bit for bit, 2e-3 for the prompt path's; no model needed |
| `qgemm_test` | 3 | the prompt path's quantised products, on random blocks of every type and on the file's weights: dense weights dequantised to fp16 (also in packed order on Xe-HPG), the experts decoded on the fly in both layouts, 2e-3 |
| `kl_test` | 5 | the engine's distribution against the BF16 checkpoint's on the KL set, teacher-forced one token a step: mean KL at most 0.170, top-1 agreement at least 83.5%. Reads `reference/kl-base-bf16.bin` by default |
| `qwen4_features_test` | 3 | BF16 features from the Qwen4 attention input, including packed prompt suffixes; no model file |
| `dflash_attn_test` | 3 | DFlash 2 attention for all models against a direct softmax, plus Nano embedding, feature placement and context KV without exchange buffers; no model file |
| `ngram_single_test` | 1 | 128-value BF16 n-gram rows from a single GGUF, including a row across a page boundary; no model download |
| `attn_test` | 3 | the prompt path's attention kernel, on both Xe2 and Xe-HPG, against double precision: dense and sparse rows, rows past 12,288 positions, keys that grow along the positions, both cards' head layouts, and cells past each row's count that must go unread; 2e-3 |
| `vision_test` | 3 | the `qwen4exp` and `qwen4` image encoder kernels (Xe2 and Xe-HPG attention) against double precision: 1e-5 for f32 outputs, 2e-3 for fp16, 1e-2 for bf16 |
| `encoder_test` | 4 | the image encoder against llama.cpp's rows for the same images and video frame pairs ([images](measurements/MEASUREMENTS.md#2026-10-17-encoder-reference), [pairs](measurements/MEASUREMENTS.md#2026-10-17-video-pair-reference)): mean cosine at least 0.999, least at least 0.95. Needs `reference/vision` and the `mmproj` file |
| `batch_test` | 6 | a decode step of several rows (several sequences, a window of one, or windows of several in one step, each committed alone) gives each row exactly its single-row result |
| `pack_test` | 6 | a prompt chunk of several sequences' runs, one of them from the middle of its prompt, gives each sequence exactly the candidates and the greedy tokens of its prompt read alone, with the CPU's part in a short chunk off; so do runs after a chunk's first that hold an image's block or start past the indexer's 2,051 cells and past 12,288 positions |
| `api_test` | 5 | the C ABI from C: 32 greedy tokens, the first 19 equal to llama.cpp's (token 19 is a near tie), release and admit again, a stop token, short prompt pieces read as decode windows, a 108-token prompt by the prompt path, two requests in one step, a checkpoint restored into another slot that shares the first slot's pages and copies the page the checkpoint ends inside, one token read after a restore, the timing records; with the draft layer's tensors (`FLASH_MTP_DIR`, by default `/models/mtp`), drafting gives the same tokens alone and with two slots drafting in one window; with adaptive swaps, three requests keep their first 16 tokens, and an explicit expert cap holds even with KV sharing enabled |

A test whose model is missing skips (exit code 77), except `matvec_test`, `qgemm_test` and `moe_test`, which then
check random blocks only. Tests find the model at `FLASH_MODEL_DIR`, by default `/models`; ctest gives `api_test` the
path `/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. `FLASH_MODEL` names another file's first shard
instead: `matvec_test`, `qgemm_test` and `moe_test` then also check the kernels of every quantised type that file has
on its weights (`gguf_test` and `kl_test` hold the IQ3_S file's own numbers). A type the IQ3_S file lacks needs a file
that has it, such as UD-IQ4_XS for the Q8_0 down experts ([MODEL_FILES.md](MODEL_FILES.md#unsloths-other-files) lists
the expert types of Unsloth's files).
A GPU test also skips when Level Zero lists no GPU, unless `ENGINE_EXPECT_GPUS` is set; then it fails. `api_test`
checks only for the model, since the C ABI does not say why `engine_open` failed.

For Qwen4, set `QWEN4_35B_GGUF` to a GGUF or its first shard and run
`python -m pytest tests/end_to_end/qwen4/test_model.py` to check the tokenizer, template and memory plan
without a card. With [the matching projector](MODEL_FILES.md#qwen4-35b-a3b) beside the first shard, run
`ctest --test-dir build -R '^qwen4_encoder_test$' --output-on-failure` to compare the image encoder on two cards
with [the reference rows](../reference/qwen4/vision/).
`qwen4_encoder_test <reference-dir> <cards> <projector.gguf>` overrides these defaults.
The reference image is 128 by 64 pixels. Its RGB bytes at column `x`, row `y` are `2*x`, `4*y` and
`(x + 3*y) % 256`. The [CPU recipe](TESTING.md#generate-encoder-references) generates the rows with llama.cpp/mtmd
at `3cf03257f219afbe7334045ff7c6a06ac68c627d`. It uses GCC 12.2, a static Release build with `GGML_NATIVE`
and `GGML_OPENMP` on and `GGML_BLAS`, `GGML_CUDA`, `GGML_SYCL` and `MTMD_VIDEO` off. The projector runs
on four CPU threads with flash attention disabled. It takes the pixels as `v / 127.5f - 1.0f` without resizing.
For the DFlash 2 CPU comparison, also set `QWEN4_DFLASH_DIR` and run `ctest -R ^qwen4_dflash_test$`.
With the same model and draft directory, `qwen4_dflash_provider_gpu_test` compares the bound provider with the
model's recorded passes. For the raw MTP equivalent, set `QWEN4_MTP_DIR` and run `qwen4_mtp_provider_gpu_test`.
With those directories set, `ctest --test-dir build -R '^qwen4_api_test$' --output-on-failure` checks greedy
tokens, concurrent slots, checkpoints, sleep and wake, and drafting on the UD-Q4_K_XL shards.
For quality against the original weights, use [the Qwen4 BF16 reference](measurements/REFERENCE_OUTPUTS.md#the-qwen4-base).

`kl_test <set> <base dump> [cards] [prompt tokens] [dump to write]` also runs by hand. Given a number of prompt
tokens, it reads each segment's first ones through the prompt path, in chunks of up to 512, and scores the positions
after them. Given a path, it writes the engine's dump there. `kl_test --long <set> <base dump> [cards] [dump] [restored dump]`
reads a long-position set, scores its windows through the prompt and decode paths, and optionally repeats the rows
with a slot-state restore at each 16,384-token checkpoint boundary. `kl_test --compare <base dump> <dump> [set]` compares two
dumps without a card and without the gate. `kl_test --ab <base dump> <before> <after> [set]` compares a change's two
dumps with the base and gives the change in mean KL with its 95% interval, the figure a change is judged by
([ADR-0054](adr/0054-the-bf16-checkpoint-is-the-end-to-end-reference.md)). A dump named without a directory is read
from `FLASH_REF_DIR` when set. Otherwise `kl-base-bf16.bin` comes from `reference/`.

`ENGINE_CACHE_DIR` keeps the draft layer's quantised experts between loads. When it is set, a load reads them
from that directory instead of quantising the BF16 tensors again (about 43 s for both cards,
[record](measurements/MEASUREMENTS.md#2026-10-16-load-phases)). If the file is missing or does not match, the load quantises and
writes it there. There is one file per card, named by a key built from the MTP directory's manifest, the expert type
and the card split. Point the variable at a volume, such as the dev container's cache volume
(`/home/ubuntu/.cache/c0ven/mtp`), since the models are mounted read-only. When it is unset, every load
quantises. `ENGINE_MTP_CACHE_DIR`, its old name, is read while it is unset. The same directory keeps the loader's
thread count and each card's working memory from the last load with the same options, which the next start plans
with.

A load locks the arena in memory and stops if it cannot, so the container needs `--ulimit memlock=-1:-1`. A Docker
daemon that cannot raise the limit, such as one inside another container, refuses that flag. There, set
`ENGINE_UNLOCKED_ARENA=1` to load with the arena unlocked. The kernel may then swap out or move arena pages the copy
engines read, and under the host's reclaim a copy can reset a card's copy engine
([ADR-0035](adr/0035-the-arena-in-the-engines-own-memory.md)). Do not time runs that way. Arena pieces in reserved
huge pages (`--hugepages`, [server options](OPTIONS.md#reserved-huge-pages)) are not locked.

`ZE_AFFINITY_MASK=0` limits a run to card 0. The model then runs whole on one card, with fewer experts cached.

`ENGINE_NO_P2P=1` disables card-to-card peer access on a two-card host and routes every cross-card exchange through
pinned host memory ([ADR-0080](adr/0080-peer-exchanges-fall-back-to-host-memory.md)).

`ENGINE_NO_HOST_POLL`, `ENGINE_STAGE_FLUSH` and `ENGINE_1D_STAGE_COPY` (`1` or `0`) override the per-card Alchemist
runtime flags for host-event decode splits, cache-line staging flushes and CPU-mapped prompt staging without 2D arena
copies ([ADR-0082](adr/0082-intel-arc-alchemist-support.md)).


## Model setup

The server and [offline planner](#the-memory-plan) call the same
[`ModelSetup`](../engine/models/__init__.py). Each `engine/models/<arch>/setup.py` supplies
`draft_dir` and `vision_file`. [`component_paths`](../engine/process.py) applies disable flags first,
then explicit paths, then these lookups. `open_config` sizes the selected components, including any
host encoder scratch. Use [`build_open_config`](../engine/models/shared/open_config.py) for the common
allocations. The model sets its own image layout and budget for spare huge pages.

A loader can bind a source layout directly or return an [open-time adapter](adr/0115-prepare-model-files-at-open.md).
The latter must preserve the planned shapes, types and splits. Test the plan with headers alone, then
check the materialized layout against the core's reader. See [model files](MODEL_FILES.md) for the
accepted formats and conversions.

The native model chooses how to execute the [shared policies](adr/0107-shared-model-abstractions.md).
All three targets share the [DFlash 2 recorder](adr/0131-dflash-window.md). The target chooses which
activations to capture. A drafter whose last prefix cell depends on
the next token needs [private tails](adr/0112-disk-block-successor.md) in both the planner and the core.

The front end chooses a [renderer and output parser](adr/0114-chat-controls.md) when it loads the
tokenizer. Test tool calls in both directions: streamed output and a new request with the call and its
result. The protocol's image layout determines which prompt positions hold image patches or delimiters.

### Binding routed experts

Source recognition lives in [select.py](../engine/models/select.py) and the [native factory
table](../core/models/open.cpp). A model supplies a [bank layout](adr/0136-expert-banks.md) to
the planner and builds the same layout from the weights at open. Use the bank's position for
placement, its checkpoint layer for tensor names and its local IDs for routing. For example,
the flat count for expert `e` in target bank `i` is at `offsets[i] + e`. In C++,
`layout.range(i).row(counts)` bounds that lookup to the bank.

Give [ModelMemory](../engine/memory_plan.py) the whole expert sizes in bank order. Use
`rank_slot_bytes` when ranks store different byte counts. The [budget](measurements/MEMORY_BUDGET.md)
distinguishes cache bytes from the host copies and draft weights.

Bind the [CPU product](../core/cpu/experts.h) where the model validates its weight planes. Check
the [route capacity](../core/models/shared/kernel_layout.h) against the compiled kernel and the
miss packet before recording lists. Qwen sums weighted products on the CPU. Nano scatters them
by routing rank and leaves the sum to the card. Keep the model's routing and reduction order
when using the [shared movement and read lifetimes](adr/0137-expert-lifetimes.md).

## How a step runs

[DESIGN.md](DESIGN.md) is the architecture. In the code:

- [`core/api/engine_api.cpp`](../core/api/engine_api.cpp), the C ABI, drives the model through `engine::Model`
  ([`core/api/model.h`](../core/api/model.h)). [`engine::open_model`](../core/models/open.cpp) dispatches
  GGUF files by architecture and, for Qwen, embedding width. It recognizes indexed Nano weights by
  `params.json`. The Qwen safetensors adapter supplies a prepared GGUF.
- The [Qwen runtime](adr/0138-qwen-runtime.md) [loads each card's weights](../core/models/shared/qwen-family/weights.cpp).
  Each decoder chooses its variants and launch geometry. The [list recorder](../core/models/shared/qwen-family/record.cpp)
  builds a command list for each card, variant and width (1, 2, 3, 4, 6, 8, 12 or 16 rows).
  The [decode loop](../core/models/shared/qwen-family/decode.h) submits the list.
  Its first command copies the step plan
  ([`shared/step.h`](../shared/step.h)) from host memory to the card, and the kernels read that copy, so the same list
  runs every step. The host computes the rows' embeddings and resets the step's events before it submits.
- The cards exchange partial sums twice per layer. A one-row step goes through host memory; a window of two rows or
  more writes into the other card's memory ([ADR-0030](adr/0030-exchanges-into-the-other-card.md)). Each card
  signals an event when its partial sum is written and waits on the other's. Regular lists are used because an
  immediate list blocks the host when it waits on an event whose signal is not yet appended.
- Card 0 publishes each layer's routed experts and misses in host memory (`MissJob`). On Battlemage the host thread
  spins on them, computes the layer's misses with ggml ([`core/cpu/experts.cpp`](../core/cpu/experts.cpp)), writes the
  sum and raises a flag in host memory while card 0's `cpu_wait` kernel spins on it ([ADR-0011](adr/0011-cpu-gpu-signalling.md)).
  On Alchemist each list splits around miss layers and waits on a Level Zero host event instead
  ([ADR-0082](adr/0082-intel-arc-alchemist-support.md)).
- Each card returns its share of the vocabulary's 64 largest logits; the host merges them and samples.

## How a prompt chunk runs

[Qwen prompt execution](../core/models/shared/qwen-family/prompt.cpp) reads up to `prompt_chunk`
(4,352 by default) tokens in one pass, as runs of consecutive tokens of up to four sequences
(`Runtime::prompt_runs`):

- Each card records a list per chunk size (powers of two from 64, and `prompt_chunk`) for a single run at load, and
  one for several runs from 256 rows; a smaller list for several runs is recorded when first used. The kernels read
  the chunk's plan and its runs' (`PromptPlan` in [`shared/step.h`](../shared/step.h)) from host memory, so a list
  serves any chunk up to its size. The row-wise kernels take all the chunk's rows at once. The kernels that follow a
  sequence (the convolutions, the DeltaNet recurrence, attention and its indexer, the PLE history, the rows the head
  reads) also run once for all the runs: each work-group finds its run from its row, or takes the run of its group
  index. The fp16 copy of a sequence's K and V (`p_kv16`) and the attention that reads it run once per run, as the
  copy's buffer holds one sequence.
- A run of up to 8 rows (`PROMPT_SHORT_RUN`) attends as the decode step does, from the 8-bit cache over the cells the
  indexer chose (`p_attn_rows`), with no fp16 copy. The core adds writing slots' next tokens to a chunk with runs to
  spare, as runs of one row ([ADR-0053](adr/0053-writers-rows-ride-in-a-prompt-chunk.md)): they get a token from the
  chunk instead of waiting for it, and their experts come with the chunk's.
- Products run on the XMX units: BF16 weights directly, quantised dense weights dequantised to fp16 just before
  their product ([Xe2](../kernels/arch/xe2/gemm.cl), [Xe-HPG](../kernels/arch/xe_hpg/gemm.cl),
  [quantised products](../kernels/quant/qgemm.cl)).
  The experts' assignments are grouped by expert on the card, and each expert's tile of up to 64 rows is computed
  with its weights decoded on the fly.
- Each card stages the experts it does not cache into a staging buffer on the card, two layers' worth in turn. For a
  chunk of more than 1,024 rows a list recorded at load on the card's
  copy engine copies every uncached expert from the arena. For a chunk of 1,024 rows or fewer a thread per card
  writes them through the CPU's mapping of the buffer (`fetch_experts`): each layer's uncached experts, hottest first
  by the swap counts, until the layer's router has run, then the rest the router picked. The chunk's list waits for
  them after the cached experts' and the shared expert's products
  ([ADR-0046](adr/0046-a-short-chunk-fetches-the-experts-its-router-picks.md),
  [ADR-0065](adr/0065-a-short-chunk-writes-through-a-mapping.md)). A load where the system will not export or map
  the buffer fails. The log gives each card's touch of the buffer at load and, after a chunk, any page faults its
  writes took.
- On one card, in those chunks, an uncached expert that three rows or fewer picked is not staged (`kCpuRows`):
  `p_moe_scan` gives it no tiles and `rare_experts`, on the engine thread and the workers, computes it. The chunk's list
  copies each layer's `xg` to host memory, and waits before the staged products until the CPU has written its rows of
  `yg` through its mapping of the region
  ([ADR-0072](adr/0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md)).
- The cards exchange fp16 partial sums. The kernel that makes a card's partial sum also writes it into the other
  card's memory while it computes, 64 bytes per store. Stores of 32 bytes or less cross at a tenth of the rate
  ([the record](measurements/MEASUREMENTS.md#2026-10-15-prompt-exchange-stores)).
- `Options::trace` times every kernel of the chunk's lists; `Model::prompt_trace` sums them per kernel.

The C ABI reads a prompt piece of up to the plan's `window_rows` tokens (64 when it says 0) with no image in it as
decode windows instead: up to 8
forced rows a window, each committed whole, with the draft layer reading every row (`prompt_windows` in
[`core/api/engine_api.cpp`](../core/api/engine_api.cpp)). Such a piece is faster as windows than as a chunk that
stages every uncached expert ([the record](measurements/MEASUREMENTS.md#2026-10-17-prompt-windows)); against a chunk that fetches
its experts, as above, it is not measured. The other pieces of a plan, of different slots, go as one chunk, up to
four of them and `prompt_chunk` rows (`prompt_pieces`).

## The Python half

The front end, the engine's control plane, the tools and their tests. How the parts fit is
[DESIGN.md](DESIGN.md).

### Tools

[uv](https://docs.astral.sh/uv/) installs Python and the packages. The project pins uv itself
(`required-version` in [`pyproject.toml`](../pyproject.toml)), Python in [`.python-version`](../.python-version),
and every package in [`uv.lock`](../uv.lock). The library versions are [ADR-0004](adr/0004-write-or-reuse.md)'s.

```bash
uv sync
```

`uv sync` makes `.venv/` with the runtime and development packages. A uv older than the pin refuses to run, but any
installed uv can run the pinned one:

```bash
uv tool run --from uv==0.12.22 uv sync
```

`gguf` comes from llama.cpp's repository at the reference commit, not from PyPI ([ADR-0026](adr/0026-python-tooling.md)).

### Checks

Every change passes all four:

```bash
uv run ruff format
```

```bash
uv run ruff check
```

```bash
uv run basedpyright
```

```bash
uv run pytest
```

[ruff](https://docs.astral.sh/ruff/) formats and lints. Its rules are in `pyproject.toml`; `ruff check --fix`
applies the safe fixes.

[basedpyright](https://docs.basedpyright.com/) checks types in strict mode, over the code and the tests
([ADR-0026](adr/0026-python-tooling.md) has the choice and its reasons). Strict mode refuses values of unknown type,
so annotate every function's parameters and returns. A line that must break a rule carries
`# pyright: ignore[rule]`, naming the rule.

<a id="tests-1"></a>

### Tests

`uv run pytest` runs every level that the computer at hand can run ([TESTING.md](TESTING.md)). A test whose data is
missing skips, with a message that names what is missing: the core library (`build/core/libengine.so`, or
`ENGINE_LIBRARY`) or the model (`FLASH_MODEL_DIR`, default `/models`; `DEEPSEEK41_MODEL_DIR` for DeepSeek-V4.1-Flash's
tokenizer check). `-m "not model"` leaves out the tests that need the model.

The host tests need nothing but the repository. They run:

- the scheduler against the mock engine, which checks every plan's page tables and checkpoints as it runs them;
- the native backend's adapter against a fake of the core ([ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md));
- the front end's APIs against a fake engine;
- the engine process and its client over the line protocol.

The check of the ABI against the core loads `build/core/libengine.so`, so it runs where the core was built: in the
engine image.

### Running without the cards

The engine runs with three backends ([DESIGN.md, section 3](DESIGN.md#3-the-c-abi-between-python-and-c)): `native` (the
core, on the cards), `mock` (made-up tokens, real plans) and `reference` (replays the greedy tokens of the reference
prompts, [measurements/REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md)). The last two need no core and no model file, so the front end
runs against them anywhere, given the model's `tokenizer.json` and `chat_template.jinja`:

```bash
uv run python -m frontend --engine-backend mock --tokenizer tokenizer.json --chat-template chat_template.jinja --context 8192 --slots 2
```

It serves the OpenAI and Anthropic APIs on `127.0.0.1:8080`. `--engine-arg` passes a flag to the engine as is,
for example `--engine-arg=--realtime`, with which the mock takes as long per step as it reports.

The engine runs alone too, speaking the line protocol ([`protocol.py`](../protocol.py)) on stdin and stdout:

```bash
uv run python -m engine --backend mock --arch qwen4exp --context 4096
```

`GEN 1 8 1,2,3` asks for 8 tokens after the prompt 1, 2, 3, and the engine answers with `T` lines and a `DONE`.
`QUIT` ends it at once, with any request unfinished.

### The memory plan

`tools/plan.py` prints the plan for a context and a number of sequences, from the committed tensor table, with no
model at hand. With `--model`, it reads the [checkpoint](MODEL_FILES.md) and finds the same optional
components as the server. Use `--vision` or `--draft-dir` to select paths, `--no-vision` or `--no-draft`
to leave them out. Planning does not prepare files or open the devices:

```bash
uv run python -m tools.plan --context 262144 --slots 1
```

### Nano routing profiles

Write one record per line in `prompts/prompts.jsonl`, for example `{"id": "sample", "tokens": [1, 42]}`.
Encode the inputs with the target's Tekken tokenizer. Give the profiler a target-only placement for
the same checkpoint, visible cards and `ENGINE_GROUPS` as the planner. With `nano` set to the
checkpoint path and one card visible:

```bash
uv run python -m tools.plan --model "$nano" --cards 1 --slots 1 --context 1024 \
  --no-draft --no-vision --kv-resident 0 --experts 96 --placement nano.plan
build/tools/route_profile prompts nemochonk-routing_profile.tsv 1024 "$nano" nano.plan
```

The limit applies to each input. The output counts prompt rows by checkpoint layer and expert ID.
Put `nemochonk-routing_profile.tsv` in `ENGINE_CACHE_DIR` to override the shipped profile. If neither
file has counts for every routed layer, placement breaks ties by expert ID.
Set `ENGINE_TRACE=1` for per-kernel prompt timings. Native callers set `Options::trace` and read
`prompt_trace`, `step_trace` or `df_trace` with the card ordinal.

## Releases

The version is in [`VERSION`](../VERSION), and nowhere else ([ADR-0042](adr/0042-version-numbers.md)). Each pull
request raises it, and its author picks which number: the minor number for a change to the server's options, its
API or the model files it accepts, the patch number for anything else. The `version` workflow fails a pull request
whose `VERSION` is not above its base's.

Each merge to `main` is a release: CI pushes the serving image tagged with the version beside `main` and
`sha-<commit>`. It fails instead if that version is already published from another commit, as when two pull requests
raised `VERSION` to the same number.

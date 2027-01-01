# Design

How the engine is built, as the code runs it now: its parts, what each part owns, how a request and a token move
through them, and the rules each part keeps. Why each choice was made is in the [ADRs](adr/README.md).
[DEVELOPING.md](DEVELOPING.md) walks through the code, [measurements/MEMORY_BUDGET.md](measurements/MEMORY_BUDGET.md) gives the sizes, and
[docs/spec/](spec/) says what the model computes. [ADR-0024](adr/0024-repository-layout.md) says where code goes.
Measured numbers link their row in [measurements/MEASUREMENTS.md](measurements/MEASUREMENTS.md), which also describes
[the test machine](measurements/MEASUREMENTS.md#the-test-machine). Words used throughout are in [Terms](#10-terms).

## Contents

1. [The parts](#1-the-parts)
2. [A request, end to end](#2-a-request-end-to-end)
3. [The C ABI between Python and C++](#3-the-c-abi-between-python-and-c)
4. [Sequence state: the KV cache and the rest](#4-sequence-state-the-kv-cache-and-the-rest)
5. [Two cards: every layer split across both](#5-two-cards-every-layer-split-across-both)
6. [Memory](#6-memory)
7. [Timing and debugging](#7-timing-and-debugging)
8. [Compared with other engines](#8-compared-with-other-engines)
9. [One decode step, and the CPU side](#9-one-decode-step-and-the-cpu-side)
10. [Terms](#10-terms)

<a id="1-the-shape-two-processes-two-planes"></a>

## 1. The parts

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "lineColor": "#8b5cf6", "textColor": "#ffffff", "titleColor": "#8b5cf6", "clusterBkg": "transparent", "clusterBorder": "#8b5cf6", "edgeLabelBackground": "#6d28d9"}, "flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 44, "padding": 16}}}%%
flowchart TB
    client(["CLIENTS · LLAMA-SWAP"])

    subgraph fe["FRONT END PROCESS · Python"]
        direction LR
        http["HTTP server<br/>OpenAI + Anthropic APIs"] --- text["chat template · tokenizer<br/>images · video"]
    end

    subgraph eng["ENGINE PROCESS"]
        direction TB
        sched["Python · main loop<br/>scheduler · page table · checkpoints"]
        abi[/"engine_api.h · C ABI"\]
        et["C++ · engine thread<br/>runs plans · samples · drafts · swaps"]
        workers{{"15 expert workers"}}
        readers{{"127 n-gram readers"}}
        sched --> abi --> et
        et --- workers
        et --- readers
    end

    subgraph gpus["ARC PRO B60 × 2"]
        direction LR
        card0["CARD 0<br/>its share of each layer"]
        card1["CARD 1<br/>its share of each layer"]
        card0 <-. " exchanges " .-> card1
    end

    client <-- " HTTP · streaming " --> fe
    fe <-- " token ids · pipe " --> eng
    eng == " recorded command lists " ==> gpus

    classDef ext fill:#1a1530,stroke:#a78bfa,stroke-width:2px,color:#ede9fe
    classDef py fill:#2e1065,stroke:#8b5cf6,stroke-width:1.5px,color:#ede9fe
    classDef abi fill:#0b1020,stroke:#22d3ee,stroke-width:2px,stroke-dasharray:4 3,color:#a5f3fc
    classDef cpp fill:#062a4d,stroke:#38bdf8,stroke-width:1.5px,color:#e0f2fe
    classDef gpu fill:#0071c5,stroke:#7dd3fc,stroke-width:2.5px,color:#ffffff
    classDef cpu fill:#3b1d0b,stroke:#f59e0b,stroke-width:1.5px,color:#fde68a

    class client ext
    class http,text,sched py
    class abi abi
    class et cpp
    class card0,card1 gpu
    class workers,readers cpu

    style fe fill:transparent,stroke:#8b5cf6,stroke-width:1px,stroke-dasharray:6 4
    style eng fill:transparent,stroke:#8b5cf6,stroke-width:1px,stroke-dasharray:6 4
    style gpus fill:transparent,stroke:#0071c5,stroke-width:2px

    linkStyle default stroke-width:1.5px,color:#ffffff
```

| Part | What it is | What it owns | Code |
| --- | --- | --- | --- |
| Front end | A Python process: the service that clients and llama-swap talk to | The HTTP APIs, the chat template, tokenizing and detokenizing, stop strings, splitting reasoning, content and tool calls, JSON output, turning images and video into patches, sleep and wake | `frontend/` |
| Engine process, Python side | The front end's child process | The scheduler, admission, the page table, checkpoints, the memory plan, the cost model | `engine/` |
| Engine process, C++ core | A library the Python side loads with `ctypes` | Level Zero, every allocation on the cards and in pinned host memory, the recorded command lists, sampling, drafting, swaps, the image encoder | `core/`, `kernels/`, `shared/` |
| The cards | Intel Arc cards (Battlemage or Alchemist) | [Card groups](OPTIONS.md#card-groups) (section 5) | |
| CPU workers | Threads of the core | The experts the cards do not hold (section 9) | `core/cpu/` |

The front end starts the engine process as its child and talks to it in token ids, one line per message over a pipe
([`protocol.py`](../protocol.py)). Every line about a request carries its id. If the engine dies, every request in
flight gets an error and the next request starts it again. An engine that fails sends `ERR -` and exits. A child
that has not exited 10 s after `ERR -` is killed. The engine exits through the driver's teardown, the one step that
stops the copy loop the driver keeps running on each card after a copy: a process that ends with one running can leave
that card's copy engine unable to run new work, and the next start then hangs
([measured](measurements/MEASUREMENTS.md#2026-11-06-copy-engine-stuck-after-exit)). The one exception is a command
list that timed out: its queue never finishes, the teardown and the driver's other calls would wait on it, so the
engine skips them and the kernel frees the cards. A fault on the cards cannot take down the API
([ADR-0022](adr/0022-two-processes-python-and-cpp.md)).

One engine process drives both cards. Host memory that both cards read must come from one Level Zero context that
holds both cards: memory imported into a second context serves only one card
([the host memory record](measurements/MEASUREMENTS.md#2026-10-12-host-memory)).

Inside the engine process, Python decides what runs and the C++ core runs it. They meet only at the C ABI
(section 3).

The front end can put the engine to sleep, so that llama-swap can give the cards to other models. Asleep, the engine
frees its memory on the cards and keeps its RAM, and the front end stays up and answers every request with 503 until a
wake ([ADR-0032](adr/0032-sleep-the-front-end-stays-the-engine-keeps-the-arena.md);
[the guide](guides/share-the-cards.md)).

## 2. A request, end to end

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "textColor": "#8b5cf6", "actorBkg": "#2e1065", "actorBorder": "#8b5cf6", "actorTextColor": "#ede9fe", "actorLineColor": "#8b5cf6", "signalColor": "#8b5cf6", "signalTextColor": "#8b5cf6", "labelBoxBkgColor": "#6d28d9", "labelBoxBorderColor": "#8b5cf6", "labelTextColor": "#ffffff", "loopTextColor": "#8b5cf6", "noteBkgColor": "#1f2433", "noteBorderColor": "#64748b", "noteTextColor": "#e2e8f0"}, "sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client
    box rgba(139,92,246,0.10) FRONT END
        participant F as Front end
    end
    box rgba(139,92,246,0.10) ENGINE PROCESS
        participant S as Scheduler
        participant K as Core
    end
    participant G as Cards

    C->>F: POST /v1/chat/completions
    Note over F: render the chat template, tokenize
    F->>S: GEN rid max_new settings ids
    S->>K: engine_admit(slot, settings, prompt ids)
    loop until the prompt is read
        S->>K: engine_submit(page changes, prompt pieces)
        K->>G: prompt chunk
    end
    K-->>S: first TOKEN event
    loop each later token
        S->>K: engine_submit(decode slots)
        K->>G: decode step
        G-->>K: each card's 64 best candidates
        Note over K: merge, sample
        K-->>S: TOKEN event
        S-->>F: T rid id
        F-->>C: streamed text
    end
    K-->>S: DONE event
    S-->>F: DONE rid
    S->>K: engine_release(slot)
```

1. The front end checks the request, renders it through the chat template
   ([MODEL_IO.md, section 4](spec/MODEL_IO.md#4-the-tokenizer-and-the-chat-template)) and tokenizes it. A prompt
   that fills the context is refused, never truncated. A `max_tokens` past the context's end is cut to the rest of the
   context, and a request that reaches it ends with the finish reason `length`. A request's images and video frame
   pairs go before its `GEN`, one `IMG` line each, with the patches in a memfd that the engine reads.
2. The engine process reads lines on a thread of its own. After a `GEN` reaches an idle engine, it waits 2 ms for more
   lines before it plans, so requests sent together read their prompts in one plan
   ([the record](measurements/MEASUREMENTS.md#2026-10-17-requests-sent-together)).
3. The scheduler admits the request into a free slot, or queues it. When a checkpoint holds the start of the prompt,
   the slot restores it and reads only the rest (section 4). `engine_admit` copies the settings and the prompt ids
   into the core once. From then on the request is a slot number.
4. The scheduler reads the prompt in pieces. While another request is writing, it sizes each piece by time, so that
   decode keeps its share ([ADR-0017](adr/0017-scheduling-several-requests.md)). A piece of up to the plan's `window_rows`
   tokens (64 until the scheduler has measured both costs) with no image runs as decode windows; a longer one goes through the prompt path (section 9).
5. The core runs each plan in order: its page changes, its prompt pieces, then one decode step for every slot that
   is writing. Python keeps two plans queued while any slot decodes, so the core never waits for Python between
   steps.
6. The core samples each token on the host from the cards' candidates, as llama.cpp does: the request's penalties,
   top-k, top-p, min-p, then its temperature and seed ([MODEL_IO.md, 2.4](spec/MODEL_IO.md#24-the-sampler)). A token
   depends only on the seed, its position and the tokens before it, never on how the work was split into steps.
   The penalties reorder those candidates only, so a penalised token never falls below one the cards did not return.
7. The scheduler turns each token event into a `T` line. The front end detokenizes, splits reasoning, content and
   tool calls, and streams.
8. The core ends a request at a stop token, at `max_tokens` or at the end of the context. The front end ends one at
   a stop string by sending `STOP`. Either way the slot is released.

<a id="3-the-boundary-python-above-c-below"></a>

## 3. The C ABI between Python and C++

[`include/engine_api.h`](../include/engine_api.h), version 33, is the one boundary between the Python side and the
core ([ADR-0022](adr/0022-two-processes-python-and-cpp.md)). Python loads the core with `ctypes`
(`engine/api/native.py`). `engine/api/abi.py` mirrors the header by hand, and a test checks every size and offset
against the built library.

| Call | What it does |
| --- | --- |
| `engine_open` | Loads the model and allocates everything. Reports the cards, slots, context, experts cached per layer, pages, checkpoints, and the memory each card and the arena take |
| `engine_admit` | Copies a request's settings and prompt ids into a free slot, once |
| `engine_admit_images` | Gives an admitted slot the images and video frame pairs of its prompt |
| `engine_release` | Frees a slot |
| `engine_submit` | Queues a step plan: page changes, prompt pieces, decode slots. Does not wait |
| `engine_poll`, `engine_wait` | Takes out events: tokens, prompt progress, finished requests and plans, stalls, errors. `wait` blocks until one is ready, without holding Python's GIL |
| `engine_checkpoint`, `engine_restore`, `engine_drop` | Copies a slot's fixed state to or from a checkpoint (section 4) |
| `engine_save_pages`, `engine_load_pages`, `engine_save_checkpoint`, `engine_load_checkpoint` | Writes KV pages or a checkpoint to a file the caller names, or reads one back, for the disk tier ([CACHING.md](CACHING.md#the-disk-tier)) |
| `engine_read_timing` | Takes out timing records (section 7) |
| `engine_reshard` | Drains queued work, changes device and page ownership and returns the placement and migration counters. Leaves the old model active on a recoverable failure |
| `engine_sleep`, `engine_wake` | Frees, then loads again, everything the engine holds on the cards |
| `engine_last_error`, `engine_close`, `engine_abi_layout` | The last error's text; freeing everything; the layout table the ABI test reads |

The rules, from the header:

- C++ never calls Python. There are no callbacks, so no C++ thread waits for Python's GIL.
- Only the header's plain structs and buffers cross. Every call returns an `engine_status`, and no exception crosses.
- The core owns all memory and threads. Python owns every decision. It holds no device pointer, Level Zero handle or
  flag, only slot, page and checkpoint numbers.
- The engine thread runs the plans without holding the core's lock. A call on the caller's thread never uses a command
  list, fence or event while the engine thread may, since Level Zero lets one thread at a time use a list. It waits
  for the queued plans, as `engine_checkpoint`, `engine_restore` and `engine_sleep` do, or hands the work to the engine
  thread, which does it before its next plan, as `engine_admit` does with the slot's reset and `engine_admit_images`
  with the images ([ADR-0077](adr/0077-one-thread-uses-the-cards.md)). A build with `ENGINE_CHECK_LISTS`, or without
  `NDEBUG`, throws from a list called from a second thread while one is inside it.
- Calls are coarse: a few per step. A call through `ctypes` costs 0.3-2.3 µs
  ([the design-inputs record](measurements/MEASUREMENTS.md#2026-10-13-design-inputs)).

The scheduler is written against `engine/api/interface.py`, which differs from the header in several places.
`NativeEngine` in `engine/api/native.py` bridges the two, and
[ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md) lists each difference with what the adapter does. The
interface has three backends: `native` (the core, on the cards), `mock` (made-up tokens and real plans, with every
page table checked) and `reference` (replays llama.cpp's greedy tokens for the reference prompts). The last two run
without a card ([DEVELOPING.md](DEVELOPING.md#running-without-the-cards)).

## 4. Sequence state: the KV cache and the rest

Only 12 of the model's 48 layers keep a KV cache
([MODEL_LAYER.md, 3.7](spec/MODEL_LAYER.md#37-the-kv-layout-and-what-is-stored-per-token)). The other 36 are DeltaNet
layers, whose state has a fixed size.

| State of one sequence | Size | How it is kept |
| --- | ---: | --- |
| K, V and indexer keys of the 12 attention layers, 8-bit ([ADR-0008](adr/0008-kv-cache.md)) | 14,688 B per token ([measurements/MEMORY_BUDGET.md](measurements/MEMORY_BUDGET.md#kv-computed)) | In pages of 4 cells. All in VRAM when the [whole pool fits](adr/0132-streamed-kv.md). Otherwise K and V in host memory with hot pages in VRAM; the indexer keys stay in VRAM. Grows with the context. Can be shared with another request that starts the same way |
| The 36 DeltaNet layers' state and the n-gram embedding's history ([MODEL_LAYER.md, 2.7](spec/MODEL_LAYER.md#27-state-per-sequence)) | 118,038,528 B | Fixed size, overwritten by every token. Copied only into a checkpoint |
| The draft layer's KV | [measurements/MEMORY_BUDGET.md](measurements/MEMORY_BUDGET.md#state-and-the-rest-computed) | Each slot's own run of cells, not paged ([ADR-0033](adr/0033-paged-kv-kept-by-python.md), item 8) |

| Part | What it does | Code |
| --- | --- | --- |
| Bookkeeping, in Python | Slots, the page table, reference counts, reservations, the checkpoint pool, finding a shared prefix. It handles only integers | `engine/seqstate/` |
| Layout, one header | A page is 4 cells (`KV_PAGE_CELLS`, `shared/step.h`), one indexer block. Where each cell's K, V and indexer key sit. The kernels and the C++ code include the same header | [`shared/qwen-family/index_layout.h`](../shared/qwen-family/index_layout.h) |
| Bytes, in the core | Applies a plan's page changes, writes each slot's row of the page table to both cards, copies partial pages, saves and restores the fixed state | `core/models/shared/qwen-family/state.cpp`, `core/api/engine_api.cpp` |

The rules ([ADR-0033](adr/0033-paged-kv-kept-by-python.md)):

- A page id names the same page on both cards. On two cards a slot's logical page `i` maps only to a page `p` with
  `p % 2 == i % 2`, because the indexer keys of page `p` live on card `p % 2` (below).
- A slot reads and writes only through its mapped pages. A slot that reaches a position past them waits, and says so
  once with a `STALLED` event, until a plan maps more. The scheduler maps a writing slot's pages at least 64 cells
  ahead, 256 cells at a time, so that few plans carry page changes.
- An admitted request reserves pages for its prompt and the 320 cells after it (64 + 256). A writing slot reserves
  each later block when it maps it ([ADR-0068](adr/0068-kv-pages-are-reserved-as-a-sequence-grows.md)). When
  the pool cannot give an admission its pages or a slot a block, the checkpoints that hold the last reference to a
  page are evicted, least recently used first. A checkpoint whose pages a slot or a longer checkpoint also holds
  frees nothing and stays, so a conversation that waits loses its end first and a conversation in a slot loses
  nothing ([ADR-0076](adr/0076-an-admission-evicts-only-checkpoints-that-free-pages.md)). If that is not
  enough and a slot stalls, the newest slot of the lowest priority is stopped. Its request waits again with the
  tokens it wrote added to its prompt, and the front end gets no token twice. While a slot waits for a page, no
  request is admitted.
- A shared prefix reuses its full KV pages and copies the partial last one. Its DeltaNet state can be reused only
  through a checkpoint taken where the prefix ends, so a later request with the same prefix waits for the first
  one's checkpoint ([ADR-0017](adr/0017-scheduling-several-requests.md)). Prefixes are matched by token ids, never by
  text.
- The engine process keeps 8 checkpoints by default (`--checkpoints`; 0 keeps none, and every prompt is read whole), in
  pinned host memory allocated at start. Past the count, a checkpoint that a longer one extends goes first, chosen to
  keep each conversation's checkpoints spread back from its end
  ([ADR-0051](adr/0051-checkpoints-stay-spread-back-from-each-conversations-end.md)); otherwise, and to make room, the least recently used. When every checkpoint is unanswered or being restored, there is nothing
  to evict and the new one is not taken: a later prompt reads those tokens again. `engine_checkpoint` and
  `engine_restore` wait for every queued plan to run.
- A window of drafts runs the DeltaNet state forward for every row. The core then keeps the state of the accepted
  rows only. The KV cells of rejected rows are overwritten when those positions come again
  ([MODEL_LAYER.md, 2.8](spec/MODEL_LAYER.md#28-what-must-be-saved-to-roll-back-rejected-draft-tokens)).

### Past the trained context

A context above the file's `context_length`, 262,144 tokens, rotates K, Q and the indexer's queries and pooled keys by YaRN, with
`s = context / context_length` ([MODEL_LAYER.md, section 3.3](spec/MODEL_LAYER.md#33-rope-821-832),
[ADR-0073](adr/0073-past-the-trained-context-the-rotation-is-scaled-by-yarn.md)). The core takes `s` from `max_ctx` and the file at
load, in `shared/qwen-family/rope_scaling.h`, so it is the same for every request on the server. K in the cache is stored
rotated, and so holds for that `s` only. The draft layers do not scale: they attend over a short window of positions.

### The indexer on two cards: split by position

The indexer picks which 2,048 cached positions each query attends to, by scoring one key per position block. Each
card keeps the indexer keys of its own pages and scores them. The two cards then exchange their best 512 blocks
through host memory, and both merge them to the same choice. The keys are never copied to both cards. This costs one
more exchange per attention layer. Copying every key to both cards would cost each card 214 MB at 262,144 tokens, the
room for about 209 experts ([ADR-0033](adr/0033-paged-kv-kept-by-python.md), options not chosen).

## 5. Two cards: every layer split across both

Both cards in a [pair](adr/0118-qwen-card-groups.md) compute each layer the group owns.
Each sharded element has one owner. The [cut](adr/0140-live-card-placement.md) can differ
by tensor. Both Qwen decoders have two KV heads, one per rank, with their associated queries.
Their recurrent key groups move with the matching value groups, convolution history and state.
The vocabulary head can have unequal row ranges. Nano divides the routed projection on hidden
channels, including the matching scale planes. Its multi-query attention shares a KV head.

For the Qwen decoders:

| Tensors | How they are split |
| --- | --- |
| Projections into heads or channels: attention's q, k, v and gate, DeltaNet's, the hyper-connections', the shared expert's gate and up, the vocabulary head | By output rows, keeping each head or channel group together |
| Projections out of them: attention's and DeltaNet's output, the shared expert's down | By input columns. Each card gives a partial sum, and an exchange adds the two |
| Cached experts | Gate and up by output rows; down by the same input columns. Both ranks cache the same expert IDs |
| The router, the norms, the indexer's projections | Whole on both cards |
| The token embedding | In host memory for lookup |
| Experts no card caches | In the host arena or on disk. In RAM the down projection packs each rank's columns together |

[The Qwen placement rules](../engine/models/qwen_family.py) first try to use spare memory for
experts and the vocabulary head while keeping recurrent work even. If that buys no more residency
or leaves KV in host memory, the planner also tries moving recurrent groups.

In a prompt, both Qwen ranks have every routed input. The rank with more channels of each cached
expert takes fewer channels of each uncached one. It stages the other rank's slice from the arena
or disk and uses that slice's offsets and product widths. The two ranks still compute each channel
once. Cached and staged products run in sequence and share scratch sized for the wider slice.
Each staging slot uses its own rank's staged width. With equal widths neither rank switches slices.

For a split residual, the outputs of attention, DeltaNet and the experts write the peer's rows only
to its exchange buffer. Each rank adds the two contributions in rank order. Before the residual
splits or without peer access, both ranks need every row.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "lineColor": "#8b5cf6", "textColor": "#ffffff", "titleColor": "#8b5cf6", "clusterBkg": "transparent", "clusterBorder": "#8b5cf6", "edgeLabelBackground": "#6d28d9"}, "flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 44, "padding": 16}}}%%
flowchart TB
    subgraph gpus["ARC PRO B60 × 2"]
        direction LR
        card0["CARD 0<br/>its share of each layer<br/>posts the misses"]
        card1["CARD 1<br/>its share of each layer"]
        card0 <-- " exchanges · twice a layer " --> card1
    end

    subgraph host["HOST"]
        direction LR
        flags[("pinned RAM<br/>miss jobs · answers")]
        cpu{{"CPU workers<br/>missed experts, whole"}}
        arena[("expert arena<br/>experts no card caches")]
        flags <--> cpu
        arena -- " read in place " --> cpu
    end

    card0 <-- " misses · answers " --> flags
    arena -. " copy engines · prompts · swaps " .-> gpus

    classDef gpu fill:#0071c5,stroke:#7dd3fc,stroke-width:2.5px,color:#ffffff
    classDef ram fill:#1f2433,stroke:#64748b,stroke-width:1.5px,color:#e2e8f0
    classDef cpu fill:#3b1d0b,stroke:#f59e0b,stroke-width:1.5px,color:#fde68a

    class card0,card1 gpu
    class flags,arena ram
    class cpu cpu

    style gpus fill:transparent,stroke:#0071c5,stroke-width:2px
    style host fill:transparent,stroke:#64748b,stroke-width:1px,stroke-dasharray:6 4

    linkStyle default stroke-width:1.5px,color:#ffffff
```

The cards exchange partial sums twice per layer, and each exchange is signalled by an event. The first adds the token
mixer's output, the second the experts'. A one-row step exchanges through pinned host memory. A window of two rows or
more writes each card's partial sums straight into the other card's memory, and so does the prompt path
([ADR-0030](adr/0030-exchanges-into-the-other-card.md)). When the cards lack peer access or `ENGINE_NO_P2P=1` is set,
those exchanges and the image encoder's K and V fall back to pinned host memory, and the prompt path skips
hyper-connection row splitting ([ADR-0080](adr/0080-peer-exchanges-fall-back-to-host-memory.md)). An attention layer
adds a third exchange, for the indexer (section 4).

Both cards route every token in full, so both know its misses. Card 0 alone hands them to the CPU, through flags in
host memory, each with one writer ([ADR-0011](adr/0011-cpu-gpu-signalling.md)). The CPU computes each missed expert
whole, in place in the arena, and card 0 adds the answer to its partial sum. A decode step copies no expert onto the
cards. The prompt path and swaps do, through the copy engines (section 9), and a prompt chunk of 1,024 rows or fewer
through the CPU's writes to a mapping of the staging buffer; a load fails where the system will not map it
([DEVELOPING.md](DEVELOPING.md#how-a-prompt-chunk-runs)).

The weights are the only large data, about 5.1 GB read per decode token, half on each card
([measurements/MEMORY_BUDGET.md](measurements/MEMORY_BUDGET.md#what-one-decode-token-reads-computed)). They never move during decode: each
byte is read where it lives. Everything else that moves per row is kilobytes: the exchanges, a miss's activation and
answer, the step plan, the token ids. What those cost is time spent waiting for each other.

No card is kept busy to hold its clock up. In decode both cards stay at 2,400 MHz in 99.74-100% of samples
([the record](measurements/MEASUREMENTS.md#2026-10-16-gpu-clock-in-decode)).

### Live placement

The [admin request](API.md#change-the-active-cards) names the whole next set of cards.
A worker sizes it while the protocol reader continues to accept requests and cancellations.
The worker runs only for the plan. Only the scheduler can map the current page references
into the new pool. It assigns one destination to each live page, including
shared prefixes, and preserves each slot's unused reservation. Index keys move by physical
page class. A streamed KV ring starts cold on its new owners; the host pages are authoritative.

A change stops submissions while the engine finishes the last plans, draft commits and expert
moves. The engine keeps the sampled token, token history, request queues and pending events.
The [replacement](adr/0140-live-card-placement.md) binds the tensors, lists and page tables
in the new context before the engine publishes it. The new graph starts at the next unfed
position. A failure before publication restores the old graph. There is no warm-up prompt
during a change.

## 6. Memory

| Where | What it holds |
| --- | --- |
| Each card's VRAM (device allocations and mapped physical blocks) | The card's share of its layers' weights and of each cached expert, its KV pages, draft KV and state heads, its buffers and recorded lists |
| Pinned host memory (`zeMemAllocHost`) | Each card's streamed target K and V (or small staging buffers when streamed KV lives in reserved huge pages), checkpoints (or a single bounce buffer when checkpoints live in reserved huge pages), what both cards or the CPU read (step plans, the misses' jobs and answers, one-row exchanges and multi-row/prompt/vision exchanges without peer access, [ADR-0080](adr/0080-peer-exchanges-fall-back-to-host-memory.md), the step's n-gram rows, the cards' candidates), and the Qwen image encoder's weights (two stages with [ADR-0099](adr/0099-vision-in-spare-pages.md)) |
| Reserved huge pages (`HostPool`, `--hugepages`) | Host pools own the `MAP_HUGETLB` slabs, in priority order: the expert arena ([ADR-0066](adr/0066-the-arena-may-take-reserved-huge-pages.md)), the n-gram table or row cache ([ADR-0070](adr/0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md)), target streamed KV, conversation checkpoints ([ADR-0093](adr/0093-hugetlb-host-pool.md)), then optional image weights. KV, checkpoint and image slabs are never imported into Level Zero; they stream through small `zeMemAllocHost` staging and bounce buffers |
| The expert arena: the engine's own memory, from `mmap` in 1 GiB pieces, in huge pages while the host keeps free 2 MiB blocks; with `--hugepages`, in the host's reserved huge pages while they last ([ADR-0066](adr/0066-the-arena-may-take-reserved-huge-pages.md)) | Every expert no card caches, each in one place. The CPU reads it for misses and copies from it for short prompt chunks, and the copy engines read it in place for longer chunks and swaps. The driver cannot move this memory under the host's reclaim, and it counts against the engine's cgroup ([ADR-0035](adr/0035-the-arena-in-the-engines-own-memory.md); [Quick start](../README.md#4-start-the-server)) |
| RAM | The n-gram rows already read, in a cache of 1,048,576 rows; or the whole n-gram table, when the host has room for it ([ADR-0057](adr/0057-the-engine-reads-the-host-it-runs-on.md)). With `--hugepages` and `--ngram-ram auto`, the reserved huge pages the arena leaves at its largest hold the table, its first part when the rest fits the host's memory, or else a cache of as many rows as they hold ([ADR-0070](adr/0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md)) |
| The SSD | The n-gram table, 28.8 GB, read with `O_DIRECT` past the page cache ([ADR-0015](adr/0015-ngram-table-on-the-ssd.md)), unless it is in RAM |

The engine never uses shared memory (`zeMemAllocShared`), because the driver moves its pages without the engine
knowing.

With `--hugepages` and the CMake option `ENGINE_STREAM_VISION_WEIGHTS=ON`, both Qwen models can keep packed
image matrices in up to one spare GiB after all other reservations. Two pinned slots feed all cards.
The default build, or a load without enough spare pages, pins all stages. Both paths pack once at load.

[Nano's encoder](adr/0135-streamed-pixtral.md) streams Pixtral weights from driver memory or, with
the same switches, up to four spare GiB of huge pages. The first group's first card holds two stages
at a time and releases them after each image. The CPU takes the image when staging does not fit.
The plan allows 4 GiB of host memory even
with reserved pages: an *estimate* from the [BF16 tensor inventory](model/nemochonk_inventory.md) plus
one image's intermediate matrices and the pinned prompt rows.

Everything on the cards and in pinned host memory is allocated when the engine loads or wakes. A request takes only a
slot, pages and checkpoints from pools that already exist. Python's memory plan (`engine/memory_plan.py`) checks
before load that the options fit the host, and gives the core its page count. The host's figures come from
`engine/host.py`: the plan's pinned total and a working-set estimate must fit under the smaller of `MemAvailable`, the
cgroup's `memory.max` and `--ram-max`, or the engine refuses to load and prints options that fit
([ADR-0057](adr/0057-the-engine-reads-the-host-it-runs-on.md)). Each load prints a fit report, the values read beside
the plan's figures and the core's, and sends it in INFO as `fit_*` facts. A card's PCIe link there is the slowest
between the card and the CPU, read from sysfs, so a card with a PCIe switch on board shows its slot's link.
The core fits as many experts per layer on each card as its physical memory allows, after setting aside `reserve_bytes`
(1 GiB) for the driver's own use
and some free ([ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md), item 3). It reports the memory it had left for them
(`engine_info.expert_budget`). The plan's working memory per card, everything outside the weights, the draft layer,
the sequences' reserve and the experts, is an estimate from the slots, the context, the KV pool and the drafter until a load shows the core's: with `ENGINE_CACHE_DIR` set, the core's
figure is kept for each model file, version and set of options, and the next start plans with it. Qwen4’s initial
allowance uses [its own one- and two-card loads](measurements/MEASUREMENTS.md#2026-12-06-qwen4-fit).
The plan also takes the prompt path's staging from what the experts have, as the core does, and so gives the count the
core starts from. The core then lends spare KV blocks to the cache, so its final count is higher.

A model with an SSD tier holds its experts in VRAM, the arena and the SSD: its arena takes what the host can spare, and
an arena that does not fit is a normal plan
([MEMORY_BUDGET.md](measurements/MEMORY_BUDGET.md#experts-in-three-tiers)).

With swaps on, the KV pool and the expert cache share that memory ([ADR-0045](adr/0045-the-kv-pool-and-the-expert-cache-share-each-cards-memory.md)). The pool's buffers and
each layer's cache are ranges of addresses that never move, backed by 2 MB blocks of device memory that do. Python
takes the lowest free page first, and each plan tells the core how many pages at the top of the pool hold nothing.
Their blocks cache experts until the pages below them are needed: the core then takes blocks from the layers whose
cached experts are used least, and gives them back to the cache in the swap rounds as pages free. The cards always
keep room for the whole pool, so the cache holds at least about as many experts as a whole pool would leave it.
A change waits on the engine thread only for the copies of the experts that stay and the new maps; the blocks then
move on a thread beside the next steps, since no list reads them
([ADR-0048](adr/0048-the-kv-splits-blocks-move-beside-the-steps.md)).

In an ordinary Qwen cache swap, the expert leaving the cards takes the arena place of the one coming in.
The swap workers read its matrices through the original `O_DIRECT` handles, with at most one staging
slot per worker. These slots last one round. A model with a disk tier uses its own promotion slot instead.
A [change of cards](adr/0140-live-card-placement.md) first joins the workers, then moves resident experts
from their current locations without reading those matrices from the file.

Each prompt staging slot keeps its arena piece, so its copy list, recorded once at load, stays valid
([the record](measurements/MEASUREMENTS.md#2026-10-17-swaps-keep-the-copies)). That copy runs on a thread of its own behind the
next steps, and until it ends the CPU reads the leaving expert from the spare piece the swap thread filled; a prompt
chunk waits for it. When the pool and the cache share the cards, the staged set grows and shrinks with the cache: the
round that changes it records the prompt path's next list behind the steps, and frees the one before behind the next
round. The engine thread chooses those rounds, and a round that refills the cache first ends the moves of the round
before.

The KV cache streams ([ADR-0008](adr/0008-kv-cache.md), item 3). Each card keeps its K and V of every page in pinned
host memory — or, with `--hugepages` when reserved huge pages remain after the arena and n-gram table, in a `HostPool`
`MAP_HUGETLB` slab bridged by small persistent `zeMemAllocHost` staging buffers ([ADR-0093](adr/0093-hugetlb-host-pool.md))
— and a ring of resident pages a layer in VRAM, up to 32,768 cells a slot. The prompt path writes the host
copy and the resident copy where a page has one. Before a decode step's attention, `kvs_claim` gives every page the
rows read a slot in the ring (by CLOCK: a slot read this step is never taken), and `kvs_gather` copies the missed
pages in from host memory (via [host staging](adr/0132-streamed-kv.md) for a huge-page slab). A slot whose pages are claimed through its position skips both, through a second recorded
list. The ring is backed as the slots need it and shares the cards with the expert cache like the pool. A slot no plan
has computed for 5 minutes leaves the ring.

Asleep, the engine frees everything on the cards and the checkpoints, and keeps the arena and the image encoder's
weights in RAM, so a wake reads only the cards' part of the model again
([ADR-0032](adr/0032-sleep-the-front-end-stays-the-engine-keeps-the-arena.md)).

<a id="7-observability-a-little-always-on-the-rest-on-demand"></a>

## 7. Timing and debugging

The core keeps its last 4,096 timing records, one for each prompt piece, decode step or draft round, with its rows
and the experts the CPU computed, and one for the draft pass after a plan's step or round (rows 0). `engine_read_timing` takes them out. The core stores only these small binary
records. Python adds them up and formats them.

The core also keeps counters since open, `engine_stats` in [`include/engine_api.h`](../include/engine_api.h): plans
and the engine thread's time in them; prompt chunks and windowed pieces with their rows and time; decode steps that
verified no drafts, with their rows, time, the experts the CPU computed and the layers that missed; draft rounds the
same; plain steps with drafting on and all rows writing, including steps that decline a proposal; of those and of
the rounds, the ones run while another slot read its prompt; and each slot's run in a round by the source of its
drafts, with drafts verified and accepted and the rounds' time; swap rounds run and skipped, experts swapped and time
in rounds; stalls,
checkpoints and restores; the n-gram table's rows, cache hits and SSD reads; and the experts cached per layer at the
last plan's end, beside the fewest the load keeps room for (ADR-0045). Each counter is one addition where the timing record is already written, so the step pays nothing
that a measurement could see.

Further counters say where the decode time goes ([ADR-0075](adr/0075-counters-for-the-draft-pass-draft-depth-and-checkpoint-evictions.md)).
`draft_passes` and `draft_ns` sum the `ENGINE_TIMING_DRAFT` records: the sampling and the draft layer's pass after a
step or round. For the draft layer's drafts, `layer_drafts_1` to `_7` count the drafts verified at each position of a
slot's run and `layer_accepted_1` to `_7` those accepted there, so `layer_accepted_n / layer_drafts_n` is the share of
runs that verified at least n drafts whose first n were all accepted. These counters reflect what the verifier
checked, including a below-floor pick if verified, and can count matches past the last emitted token.
The `layer_stop_*` counters classify layer runs by what limited verification: the effective `draft_max`,
the slot's share of the window, the probability floor, or a shorter request or verification limit chosen
by the core. An added below-floor pick counts as `layer_stop_max` if it reaches the effective limit and as
`layer_stop_choice` otherwise. A run cut by the context or mapped pages has no stop reason unless sharing
the window shortens it further. Each slot in a shared round counts as a run, even if it verifies no
drafts. Plain steps and lookup runs do not count.
`engine_read_stats` copies the counters out, awake or asleep. `engine_read_slot_stats` gives one admitted slot's
steps, rounds, drafts and accepted drafts, including the part from its own tokens
([ADR-0049](adr/0049-counters-in-the-core-read-by-a-snapshot-call.md)).

The engine process answers `STATS` with the core's counters, the scheduler's (the requests waiting, reading and
writing, the cost model's parts, the checkpoints evicted and the KV pool's pages by holder, below) and `swapped_out_pages`, the pages the host has swapped out since the first load
ended. A thread of its own reads that from `pswpout` in `/proc/vmstat` once a second, and the engine's loop only takes
the value; a host without the file reports no such counter. Each request's `DONE` line carries its wait for a slot,
its steps and its drafts. `/metrics` reports both, and the ratios read from the counters (`frontend/metrics.py`): a step's and a
round's time, misses per decode row, tokens per second of card time in plain steps and in rounds by draft source,
drafts accepted per run, the share of the writers' passes beside a reading slot that ran as rounds, the engine
thread's busy share and the swap rounds' part of it, the miss wait per step, per round and per layer with a miss and
its share of the steps' and rounds' time, the draft pass's mean time and its share of the busy time, the draft
layer's acceptance at each position, and the shares of its runs by where drafting stopped.

The scheduler's checkpoint counters are `checkpoints_evicted_pages`, the checkpoints evicted because the KV pool
could not give the pages an admission or a writing slot's next block wanted, and `checkpoints_evicted_room`, those
evicted because the checkpoint pool was full when a new one was taken. Each eviction also writes an `INFO` line on the
`engine.seqstate` logger with the checkpoint's id, its length in tokens and the cause. `cold_admits` counts the
requests admitted with no checkpoint to restore whose prompt is longer than one chunk (`--chunk-rows`).
`kv_pages_used` is the KV pool's pages in use, `kv_pages_slots` those an admitted slot holds and
`kv_pages_checkpoints` those only checkpoints hold. With `--metrics-log`, the
`frontend.metrics` logger writes each request's record as it ends, and the counters and ratios at that interval and at
shutdown, each as one JSON object on a line with an `event` of `request` or `snapshot`. The counters start from zero
with each process, so a log store is what keeps them.

The scheduler's cost model (`engine/timing.py`) keeps a moving average of a decode step's time. It fits a prompt
chunk's time as a fixed part, the staging of the layers' uncached experts, and a part per row, and sizes prompt pieces
by them ([ADR-0017](adr/0017-scheduling-several-requests.md)). Every piece pays the fixed part, so a short prompt is
read whole, and a longer one in pieces, each holding the writers about as long as a short prompt does
([ADR-0044](adr/0044-a-short-prompt-is-read-whole.md)). The core reports `fetch_rows`, the longest chunk whose
uncached experts are fetched as its router picks them ([ADR-0046](adr/0046-a-short-chunk-fetches-the-experts-its-router-picks.md));
a longer chunk copies every uncached expert, and is slower near that size. The cost model fits a second fixed part
and part per row for such chunks, and prices them on it once it has seen one; until their sizes differ enough to
split the two parts, a row costs what it does on the fetch path. A piece holds at most `fetch_rows` less
the three writers' rows that may ride in its chunk, and at most 1,024 rows: 1,021 on qwen4exp with experts left
uncached (`fetch_rows` 1,024), 1,024 with every expert cached (`fetch_rows` 0). A long prompt's piece aims between the budget and
1.6 times it: past the budget, up to where more time returns little in a score of prompt rows plus decode tokens, each
worth `decode_weight` prompt rows, which the model reports. So a large fixed part fills pieces to that limit and a small
one stays at the budget. A plan's pieces are priced at most 1.6 times the budget. Another prompt joins a chunk only while the chunk stays within the limit, since a longer one holds the
writers longest. These come from chunk times and writers' gaps measured at piece sizes of 256 to 3,072 rows
([the record](measurements/MEASUREMENTS.md#2026-11-01-whole-rows-and-stretch)) and a mixed load
([the record](measurements/MEASUREMENTS.md#2026-11-01-full-prompt-pieces),
[the rule](measurements/MEASUREMENTS.md#2026-11-01-piece-rule-with-a-slow-split)).

Beside writers a whole chunk is `--chunk-rows` less three rows, 4,349, since the core adds the writers' rows only
while a chunk is short of 4,352 rows ([ADR-0053](adr/0053-writers-rows-ride-in-a-prompt-chunk.md)). When such a
chunk, priced on the second line, costs at most 1.6 times the budget, a piece beside writers is a whole chunk
instead, or the rows left before the prompt's end or its next checkpoint, and other prompts may join a chunk up to a
whole one while the plan stays within 1.6 times the budget
([ADR-0069](adr/0069-a-prompt-piece-may-be-a-whole-chunk-when-the-budget-fits-one.md)). Just past the fetch path a
chunk reads fewer rows a second than a 1,021-row piece, so a piece that leaves the fetch path goes to a whole chunk.
The default budget, 500 ms, fits no whole chunk. [OPTIONS.md](OPTIONS.md#long-prompt-pieces-beside-writers) gives
the setting and the writers' gaps that come with it. With `ENGINE_CACHE_DIR` set,
the engine process writes the cost model there at each sleep and at exit, one file for each model file, engine version
and set of options (the key of the working memory's file), and the next start and wake begin from it instead of the
estimates. The protocol's
`PP` and `DONE` lines carry each request's prompt and decode times.

`Options::trace` in the core times every kernel of a prompt chunk's or a decode step's lists, for tests and tools.

`tools/attach.py` reads a shared timing region that no backend provides yet, so it cannot attach to a running engine
([ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md), item 10).

In a container, `gdb` can debug the engine only when it starts it, unless the container has `CAP_SYS_PTRACE` or
`ptrace_scope` is 0. Debugging kernels on the card, with Intel's GDB through Level Zero's debug API, needs the
driver's debug switch on the host.

<a id="8-what-was-taken-from-other-engines-and-what-was-left"></a>

## 8. Compared with other engines

C0ven runs one model on one kind of machine. llama.cpp and vLLM run many models on many kinds of hardware.

| | C0ven | llama.cpp | vLLM |
| --- | --- | --- | --- |
| Made for | One model on two Intel Arc Pro B60 cards | Many models on almost any computer | Many users at once on data-centre GPUs |
| Requests at once | One person, or a few | A few | Many |
| Two cards | One process drives both. Each card does its part of each layer, at the same time | By default each card holds some of the layers, and the cards take turns ([`--split-mode`][l-split]) | One process per card, with the model split between them ([architecture][v-arch]) |
| A model too big for the cards | The experts used most stay on the cards, and the CPU computes the rest. Which experts stay follows what you ask | You choose which layers' experts stay on the CPU when you start it ([`--n-cpu-moe`][l-split]) | Part of the weights can stay in RAM, read over PCIe on every step ([`cpu_offload_gb`][v-offload]) |
| The web server | Its own process. It stays up if the engine crashes, and starts it again | In the same process as the model ([server queue][l-queue]) | Its own process ([architecture][v-arch]) |
| How it reaches the GPU | Level Zero, Intel's lowest-level GPU interface | SYCL, on Intel cards | PyTorch |

Ideas C0ven takes from them:

- The web server and tokenizer in a process apart from the engine, talking in token ids, as vLLM
  ([architecture][v-arch]) and SGLang ([`engine.py`][sg-engine]) do.
- A request's data sent to the engine once, then only what changes each step, as in vLLM
  ([`sched/output.py`][v-schedout]).
- The KV cache in pages taken from a pool made at start, shared between requests that begin the same way
  ([`block_pool.py`][v-pool]), with one rule for each kind of layer state ([hybrid KV cache][v-hybrid]), as in vLLM.
- The GPU's work recorded ahead of time for a few batch sizes, as vLLM does with CUDA graphs
  ([`cudagraph_dispatcher.py`][v-graphs]).
- Memory for the worst case reserved at start, as llama.cpp does ([`llama-context.cpp`][l-reserve]).

Read at vLLM [`656d0d4`][v], SGLang [`e0c957e`][sg] and llama.cpp [`9d7d504`][l].

## 9. One decode step, and the CPU side

A decode step runs one row for each writing slot, or a window of one slot's rows. Each card runs a command list
recorded at load for the step's width: the smallest of 1, 2, 3, 4, 6, 8, 12 and 16 rows that holds the step's rows. The
list's first command copies the step plan from host memory to the card, and the kernels read that copy: a word read
from host memory at each launch's start makes every launch slower
([the record](measurements/MEASUREMENTS.md#2026-10-16-bf16-products-occupancy)).

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "textColor": "#8b5cf6", "actorBkg": "#2e1065", "actorBorder": "#8b5cf6", "actorTextColor": "#ede9fe", "actorLineColor": "#8b5cf6", "signalColor": "#8b5cf6", "signalTextColor": "#8b5cf6", "labelBoxBkgColor": "#6d28d9", "labelBoxBorderColor": "#8b5cf6", "labelTextColor": "#ffffff", "loopTextColor": "#8b5cf6", "noteBkgColor": "#1f2433", "noteBorderColor": "#64748b", "noteTextColor": "#e2e8f0"}, "sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    box rgba(100,116,139,0.12) HOST
        participant W as CPU workers
        participant H as Engine thread
    end
    box rgba(0,113,197,0.12) ARC PRO B60 × 2
        participant A as Card 0
        participant B as Card 1
    end

    Note over H: embed the rows, write the step plan
    H->>A: run the recorded list
    H->>B: run the recorded list
    Note over H: read the n-gram rows, cache or SSD
    H-->>A: event: n-gram rows ready
    H-->>B: event: n-gram rows ready
    loop each of the 48 layers
        Note over A,B: mix · token mixer<br/>exchange 1 · route
        A->>H: the layer's record: experts, misses
        opt an expert is not cached
            H->>W: compute the missed experts
            W-->>H: done
            H-->>A: answer flag
        end
        Note over A,B: exchange 2 · combine
    end
    A-->>H: 64 best candidates
    B-->>H: 64 best candidates
    Note over H: merge, sample
```

Per layer, each card:

1. Mixes the hyper-connections with its half of the `hc_*` weights' rows.
2. Runs its half of the token mixer: half of a DeltaNet layer's value heads and their state, or one of an attention
   layer's two KV heads. In an attention layer the indexer scores the card's own pages, and the cards exchange their
   best 512 blocks (section 4).
3. Exchange 1: the mixer output's partial sums. Both cards now hold the same residual.
4. Routes the token in full. Both cards pick the same 10 experts, with no exchange for it. Reading the whole router
   costs each card about 0.3 ms a token (0.13 GB at 455 GB/s, *estimate*). Splitting it would need a third exchange
   per layer, about 0.5 ms (48 x 10.0-10.5 µs, [the card-to-card record](measurements/MEASUREMENTS.md#2026-10-12-card-to-card)).
5. Computes its half of every cached expert the token uses, and of the shared expert. Card 0 writes the layer's
   record into host memory and raises its flag: the routed experts, the missed ones, and the activation the CPU
   needs.
6. If an expert missed, card 0 waits for the CPU's answer and adds it to its partial sum. Card 1 never waits. In a
   layer with no miss the CPU computes nothing and card 0 goes straight on
   ([the expert hit rates record](measurements/MEASUREMENTS.md#2026-10-12-expert-hit-rates)).
7. Exchange 2: the experts' partial sums, then the hyper-connection combine.

Layer 1 waits for the n-gram rows, which the host reads while the cards run layer 0
([MODEL_IO.md, 1.2](spec/MODEL_IO.md#12-the-n-gram-embedding-ple)). After the last layer each card computes its half
of the vocabulary's logits and returns its 64 largest. Logits never leave the cards. The host merges both cards'
candidates and samples.

The host takes part in every step. It embeds the rows, reads the n-gram rows, serves the misses, and samples before
the next step starts ([ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md), item 1).

### Drafts

When the decoding slots all write, a step is a draft round
([ADR-0029](adr/0029-the-engine-process-drafts-and-swaps.md)). For each slot, the token sampled last and its drafts run
as one window, and the windows of all slots run in one step. The slots share the step's 16 rows, and one slot's window holds at most 8
([ADR-0078](adr/0078-a-decode-step-holds-16-rows.md)). The draft layer's default limit is 7 proposals with
DFlash 2 and 3 with MTP. Several slots make the same number each: the one that gives the
most tokens a millisecond in a step of 8 rows, or in one of 16 when that gives more in total and the slowest slot no fewer, from
each slot's acceptance and share of drafts made at each place of its drafts and the measured times of rounds of several slots
([ADR-0079](adr/0079-several-slots-take-more-rows-only-when-the-slowest-writes-no-slower.md), `core/api/lookup.h`). Each
slot's window is accepted and committed on
its own. A step of several slots runs no drafts when it gives one of them its second token, which already waits for
the prompt steps after its first. Writing slots draft while another slot reads its prompt: the scheduler owes them a
share of the prompt steps' time, so a round gives them more tokens in the same time
([ADR-0071](adr/0071-writers-draft-while-a-slot-reads-its-prompt.md), `core/api/draft_gate.h`). A step whose rows
include a prompt token, and a writer's row in a prompt chunk, run no drafts. A draft is accepted while it
equals what the main model samples at its place, and the main model samples one more token after the accepted ones. The
accepted rows are committed, and the draft layer reads them and drafts again. The draft layer stops at
the first pick below its probability floor under the request's sampler. The main model samples every
token, including any pick the verifier checks at that boundary.

With the default DFlash 2 depth, each writer count has its own target and drafter times. A shared
window counts each CPU expert once per layer when estimating cost, even when several rows use it.
The public miss counters still count each row's misses. When there is room to draft, skipping drafts
requires two timings of a plain step at that writer count and a predicted speed gain of at least 2%.
The estimate for a plain step cannot fall below its unclamped observed mean target time.
The scheduler times the even split first. Until it has measured a second width it tries larger and
smaller splits in pairs, subject to the model's row limit. For example, if two writers each stop
after two drafts, asking for three each gives no new timing. Asking for one each does.
Both directions share six attempts, then one retry every 32nd eligible choice.

`RoundTimes` limits the effect of latency spikes on the fit. The estimated cost of misses cannot
exceed 75% of any timed width's mean duration. The plain-step guard uses the unclamped mean.
`DraftOdds::layer_round` tracks requested, generated, verified and accepted drafts separately.
A probability stop before the first draft counts as a failed attempt. A verification cut does not.

#### One writer

At default DFlash 2 depth, a lone writer first chooses how many predictions to request, then
which prefix to verify ([ADR-0142](adr/0142-price-drafts-and-verification-separately.md)).
An explicit `engine_config.draft_max` or a fixed-work check disables both choices. So do sampling penalties
with `penalty_last_n` above zero and a nonneutral repeat, frequency or presence setting.
Both choices require a decode pass with no other active slot. A new writer can join after the request.
In that case the shared window takes the drafts already made. It supplies no solo timing.
Changing the active cards clears the solo times and history, shared window prices and trials.

The usual request is seven predictions. Removing mask rows can change even the first pick.
The core times real requests by width, including the anchor, separately after a plain step and
after a window. Both include confirmation of the preceding rows. Only a window has a pending
commit. The target has its own times by rows verified, adjusted for distinct CPU expert misses.
After a drop in cost the full-width controls may be far apart. Two consecutive samples of one
timed width reset its price to the second sample if each took less than two thirds of its
then-current mean time with at least its mean misses. A draft pass counts zero misses here.

Before drafting, `DraftOdds::place_expected` adds the probabilities of making and matching
through each position. A match at the first missing position is unknown when the block runs
out. The core keeps room for two predictions past the longest match in the last eight attempts.
It asks for seven on the first eight attempts and every eighth thereafter. It also does so if a
recent short request matched to its limit or a bonus matched the first omitted draft. It can
shorten a request only when the full block would fit in the output and mapped context.

For each length from three to six, the first omitted match must have probability at most 5%.
The core divides one plus expected matches by the block time plus the target time. It prices
the full block at the mean target cost of full requests in the last eight attempts, and gives
it at least their mean matches. A shorter block can leave more drafts above the floor. Charge
the higher of the full and short requests' mean target costs. Only the verifier can claim the
saving from a shorter check. Short requests get at most their own mean matches, with one
observation at the prefix estimate. A short request that matched to its limit or whose bonus
matched an omitted draft does not update these averages. Each update gives prior matches and
verification widths 0.9 times their weight. A measured alternative must beat seven by more than 2%.

The core can try the shortest safe request. Trials come in pairs, then wait at least 30 attempts.
To price a trial, scale the full pass time in proportion to the rows. For more than three
predictions use at least the measured time for three if known. Even at that optimistic price
the saving must cover the margin and two lost matches per 32 attempts, one for each trial.
After 64 attempts without a short request the core can try one again without the lower bound.

The core keeps the proposal intact until lookup declines and the writer still runs alone.
Changing the verification depth needs room for the whole request in the mapped context and for
the proposal and its bonus in the output. Adding a pick takes one more output token of room.

For a request without penalties, `match_chance` estimates the chance of a match if the target
reaches that prediction. The inputs are the gap between the two highest logits (at most six,
six for a single candidate), the entropy in nats of the returned candidates before sampling,
whether the pick repeats the preceding pick in this block and the request's recent agreement.
`SingleDrafts` keeps the last eight solo blocks with known outcomes. Only emitted matches and the
first emitted mismatch count. A bonus can test the first omitted pick even when no draft was
verified. Agreement is `(matches + 2) / (checks + 3)`.
Timing estimates are shared across requests; agreement is not.

The coefficients in `sampling.cpp` are a logistic fit, shared across models. To reproduce it,
request seven drafts and use one example per checked position, with a match as the positive label.
Use the unscaled inputs above in that order, an intercept and an L2 penalty of half the squared
coefficient norm excluding the intercept. Round to three decimal places. The fitting prompts in
`reference/prompts.jsonl` are `chat-hashmap`, `edit-py`, `gpqa-2`, `long-gen`, `code-cbug`,
`chat-arith` and `tool-result`. Generate 256 tokens each with seed 1. Use temperature 1, top-k 20
and top-p 0.95 for `long-gen`, `code-cbug` and `tool-result`, greedy for the others. A different
model file or expert placement can change the labels.

Multiplying the chances through position `i` gives the chance `P[i]` of accepting that whole prefix.
Verifying `k` drafts takes `k + 1` target rows and delivers an expected `1 + sum(P[1..k])` tokens.
The block is already paid for. A cut must save the time to replace the expected lost tokens, plus
2% of the combined block and shorter target time. The replacement cost per token is the total estimated cost
of up to eight recent passes, empty proposals included, divided by the sum of one token plus
accepted matches per pass. A match counts only if its token was emitted.
The draft pass and both target widths need two timings each for a cost comparison. Charge a
different target width at least its observed mean time, even if the miss adjustment predicts less.

Each new timing gives earlier samples at that width 15/16 of their weight. A rise in the cost
of long drafts can favor a shorter request. A rise shared by all request lengths need not.
For verification, the fitted price of a width cannot exceed a wider one. A wider check last
seen on other text can therefore hide a rise in the cost of checking the current proposal.

Only when pricing the uncut check against a cut, `RoundTimes::cut_ms` allows for this difference.
Once the sample weights sum to at least four, take the mean time after clipping spikes and
subtracting the cost of each sample's misses. Subtract the weighted standard deviation of
those times divided by the square root of the weight sum minus one, `σ / √(W − 1)`.
If all earlier times are equal, this cancels the increase from one slow sample. Restore the
expected miss cost. A price above the fit cannot exceed the observed mean at this width.
The price of an alternative still includes its observed delays.

The chance of matching through the first omitted pick must be at most 5%. The core does not cut
the first four checks with known outcomes or every eighth such check. A matching omitted pick
keeps verification at the proposed depth on the next eight attempts.
The core can try a prefix of at least two drafts if no safe shorter width has two timings.
It avoids a trial if even a narrower timed verification would miss the 2% margin at the fitted
prices. A measured or inferred price can go stale. If no cut pays and the last eight attempts
each verified at least the current proposal length and accepted fewer than the trial length,
the core can retry that prefix. It finishes a partial timing first. Otherwise it tries the
shortest eligible prefix. Attempts count even when their timings are lost. After a pair,
the next 30 checks cannot probe.

A plain step is also a candidate after four consecutive first misses. For this comparison alone,
the first match estimate is at most `2 / (3 + misses)`, with the count capped at 64. The same
factor reduces the expected matches lost further down the block. Only known outcomes of first
picks at or above the floor count.

The core never tries a plain step or a one-draft cut without a measured price. If neither a
cut nor a longer probe pays, it can retime one of those two widths after eight known mismatches
at or before the first omitted pick. If both trials are due, try the shorter first. Its estimated loss,
including replacement tokens, must be below 64 times the 2% margin on the uncut pass.

With `draft_min_p` set to zero and a full-vocabulary DFlash provider whose default floor is 0.5,
the verifier can also check the pick that stopped the proposal. This takes no second draft pass.
A below-floor pick must have matched in the last eight attempts. The target's bonus gives the label
if it reaches an unchecked pick. An earlier mismatch ages the last hit but gives no label.
The extra pick does not count as a proposal in `DraftOdds`, which also prices shared windows.

The extra pick starts at the geometric mean of its sampler probability and conditional match score.
Add the mean error on reached stops (match minus score) and clamp to the unit interval.
Two observations at zero error temper the estimate. Earlier samples have weight 0.9 per
observation. Multiply by the chance of reaching the pick. The expected time
saved must cover the extra target time plus 2% of the combined block and wider target time.
When the extra pick turns a plain step into a window, also charge the measured extra cost of
confirmation after a window if both full-pass times are known.

The two shortest cuts and both widths at a probability stop share a retiming rule. On the
64th eligible choice that would pass over the same width, the core tries that width instead.
A check of that width for any reason resets its count. If the trial reports a sharp price
drop, the next eligible choice can confirm it once.
At a probability stop the floor and recent-hit requirements still apply. If the extra pick wins,
the core can retime the original width instead. Otherwise it considers a cut before trying the
extra pick. To try it, its expected value must clear the margin if the target costs the same
at both widths. Its estimated extra cost, including confirmation, must be below 64 times
the margin on the unextended window. This limits the price of a trial, not its actual time.

#### Lookup

A lone writer can use up to seven tokens that followed an earlier match of at least 12 tokens.
With lookup a round can emit 8 tokens even when `engine_config.draft_max` limits the draft layer to fewer than 7
proposals. Lookup checks the last four earlier occurrences of the final three tokens. Ordinarily the core
compares the longest match with the draft layer's proposal. It chooses by expected tokens per
millisecond, using recent acceptance for each source and measured window times (`core/api/lookup.cpp`,
[ADR-0041](adr/0041-drafts-from-the-slots-own-tokens.md)).

The core can skip asking DFlash 2 for predictions if at least two matches qualify and all give
the same seven tokens. Before drafting, the core does not know where DFlash would stop. Lookup
must therefore win the same comparison for every possible proposal length, from zero to seven.
DFlash still receives confirmed rows and the target verifies the seven tokens as usual.
This shortcut requires default depth, room for the full round and no other active slot.
Sampling penalties or a fixed-work check disable it. If a second writer
joins the round before verification, the core drops the lookup.

The target binds a drafter from the [selected files](MODEL_FILES.md#pointing-the-engine-at-the-files), or none.
The scheduler gives it confirmed target rows and a proposal budget through the
[bound drafter interface](adr/0085-the-target-binds-its-drafter.md).

[DFlash 2](MODEL_FILES.md#the-dflash-2-drafter) splits its dense layers across the last group's cards
by heads and MLP rows. Each layer has two exchanges, card to card with peer access, else through host
memory. Flash-Next supplies the mean residual after each selected layer. Qwen4 uses the normalized
attention input of the next block. Nano reads normalized mixer inputs and the input of the output head.

Each target projects the part of each prompt chunk inside the [draft window](adr/0131-dflash-window.md)
into a per-slot FP16 ring, starting no earlier than a checkpoint restore. Prompt tokens read as decode
steps enter once. Each writer appends the last step's confirmed rows. The block starts with the token
sampled last, followed by mask tokens. All rows attend to the ring. Within the block a row sees either
all rows or only itself and earlier ones, as set by the drafter. The target head scores the rows after
the first, over the full vocabulary or a [subset](MODEL_FILES.md#a-smaller-dflash-output-vocabulary).

The MTP layer is split across the cards as an attention layer is. A split prompt shares only the last
`STEP_MAX_RUN` residual rows of each run between cards. MTP rejects a prompt row outside that tail before
copying it. All its experts sit on the cards, so a draft never waits for the CPU. Each further draft takes one pass.

### Swaps

Each [group](OPTIONS.md#card-groups) keeps a cache on the cards. The remaining experts occupy
an arena of locked or reserved host pages, then [checkpoint files](adr/0133-expert-tiers.md).
Workers read cold experts into bounded staging slots. A promotion from disk into RAM leaves
the displaced expert on disk. A promotion onto the cards frees a place in RAM only if the
expert was there before the swap.

The core counts which experts the requests route to. Between plans it lets the uncached experts used most replace the
cached ones used least, up to 64 in a round, shared out among the slots that wrote in the plan before (32 for two, 16
for four). A round is due after a plan that ends a prompt, and otherwise once the cost of the CPU's misses since the
last completed round reaches that round's time, at least 4 plans and at most 16 after it
([expert movement](../core/models/shared/expert_movement.h), [cadence](../core/api/swap_cadence.h)). While a slot reads its prompt and no slot writes, no
round runs; while any slot writes, rounds keep this cadence beside the prompt, and the prompt's routing stays out of
the counts ([ADR-0074](adr/0074-swap-rounds-beside-a-prompt.md)). A missed layer's cost is a line through the decode steps'
times against their missed layers, for each step width. Until a round is timed and a cost is fitted, a round is due
every 4th plan. While several slots write, a round is due every 16th plan. When the KV pool and the cache share the
cards (section 6), a round also moves blocks between them: to the pool when the pages backed above those in use run
low, and back to the cache, with the most used uncached experts, when many are free. A swap changes which experts the CPU computes, and so their rounding. Tokens repeat
exactly from run to run only with `--deterministic`, which turns swaps off
([ADR-0029](adr/0029-the-engine-process-drafts-and-swaps.md)), and the CPU's part in a short chunk
([ADR-0072](adr/0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md)).

The engine checks every group before it [publishes a map](adr/0137-expert-lifetimes.md). If an exchange
is still busy, all groups keep their placement and routing counts. The next eligible plan retries the round.
A refill, an eviction or a short KV margin in any group makes the whole round wait. Fixed-work and idle
rounds also wait ([ADR-0108](adr/0108-skip-busy-exchanges.md)). `swap_rounds_skipped` counts deferred
attempts, separately from `swap_rounds` and `swap_ns`.

Qwen packs resident experts while [background readers](../core/models/shared/swap_reads.h) fill spare
pieces. Each matrix read yields to outstanding decode n-gram misses ([ADR-0109](adr/0109-direct-expert-reads.md)).
The [promotion ring](adr/0133-expert-tiers.md) limits concurrency further when the checkpoint holds cold experts.
Nano can copy a displaced expert from the cards. Each model supplies its own packing rules.

Once no plan has come for 100 ms, the engine thread keeps running rounds on the counts as they stand, without decaying
them, one each time the swap thread is done, until a round chooses nothing: the cache catches up with the routing,
and the KV pool and the cache settle, while nothing waits. A plan that comes waits at most for the round in hand.
A load ends with the same rounds, before any request: its first round can record the prompt path's copy list again,
and a request behind that round would wait for it.
`engine_stats.idle_rounds` counts these rounds.

### A prompt chunk

The prompt path reads up to 4,352 tokens in one pass on both cards, from up to four sequences at once. The products
run on the cards' matrix units (XMX). Each card's copy engine streams the experts the card does not cache from the
arena, two layers ahead. That streaming is most of a short chunk's time, and prompts read in one chunk share it
([ADR-0017](adr/0017-scheduling-several-requests.md), item 2). On one card, in a chunk of 1,024 rows or fewer, the CPU
computes the uncached experts that three rows or fewer picked, in place of copying them
([ADR-0072](adr/0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md)); otherwise it computes nothing for a
prompt. The Qwen image encoder
runs just before the chunk that holds the image's tokens. Its matrices stream through the prompt path's
staging slots if they fit, or through two slots of their own ([ADR-0120](adr/0120-qwen-projector-geometry.md)).
[DEVELOPING.md](DEVELOPING.md#how-a-prompt-chunk-runs) gives the kernels.

### The CPU side

One thread per core the process can keep busy computes the misses: the engine thread and the workers, 16 on the test
machine's 7945HX. The count is the CPUs the process may run on (`sched_getaffinity`), cut to the cgroup's `cpu.max` and
to the physical cores among them (`engine/host.py`); `ENGINE_CPU_WORKERS` overrides it. Each worker is pinned to a
physical core of its own, from the second core on, when there are more cores than workers; the engine thread is not
pinned. At the first load the workers read up to 4 GiB of the arena once, and the fit report gives the rate. ggml is
built for nine x86-64 levels, from the reference build's flags (AVX-512 with VBMI, VNNI and BF16) down to plain x86-64,
each in a library of its own, and the control plane loads the first level the CPU has
([ADR-0059](adr/0059-a-library-for-each-cpu-level.md)). A library refuses to open on a CPU without a feature its level
uses.

A job is one layer's misses for all the step's rows, and each missed expert's weights are read once for all of them.
The workers compute each missed expert whole, from its place in the arena, with ggml's kernels for its type
([ADR-0004](adr/0004-write-or-reuse.md)). As the reference does, the activation is first converted to the type's
dot-product type ([MODEL_LAYER.md, section 6](spec/MODEL_LAYER.md#6-numerics-on-llamacpps-cpu-backend)).
With an AVX2 build of ggml and AVX2, FMA and F16C on the host, the CPU decodes an IQ2_S, IQ3_XXS, IQ3_S,
IQ4_XS, IQ4_NL or Q2_0 weight row once for up to four rows. Each sum keeps ggml's bits
([ADR-0040](adr/0040-multi-row-dots-for-the-cpus-misses.md)). Other builds use ggml's own dot for each row.
One job runs gate, up, h and down when h's tasks hold whole blocks of the down type's dot-product type: 32 rows, or
that type's block when it is larger, and K of down is a whole number of them. A down stored in two equal parts takes
one dot per part. A down stored in parts of unequal width takes one dot over each row's parts joined again, so it has
the bits of the file's whole row.

The workers sleep between jobs. Workers that kept polling made decode slower on the shared host
([the CPU miss path's record](measurements/MEASUREMENTS.md#2026-10-15-cpu-miss-path)).

ggml has no SIMD path for Q2_0, so the 9 down tensors of that type are the slowest misses
([the CPU bar record](measurements/MEASUREMENTS.md#2026-10-11-cpu-bar)).

The workers share RAM bandwidth with both cards' reads of host memory and everything else on the host. Under a
competing RAM load they are 1.6-2.2 times slower ([the design-inputs record](measurements/MEASUREMENTS.md#2026-10-13-design-inputs)).
So the front end and the Python side stay light on RAM during decode, and the n-gram table bypasses the page cache.

## 10. Terms

| Term | Meaning |
| --- | --- |
| Slot | The place in the engine's tables that one request holds from admission to release. `--slots` sets how many |
| Plan, step plan | What Python submits for the core to run next: page changes, prompt pieces and the slots to decode |
| Step | One run of each card's recorded list: a row for each writing slot, or a window |
| Window | A step whose rows are consecutive positions of one sequence: drafts being checked, or a short prompt piece |
| Prompt path | The kernels that read a long prompt chunk in one pass |
| Expert | One of the 512 small feed-forward blocks in each layer. Each token uses 10 |
| Cached expert | An expert held on the cards, half on each |
| Miss | An expert a token uses that the cards do not hold. The CPU computes it |
| Expert arena | The host memory that holds every expert no card caches |
| Exchange | The two cards adding their partial sums, twice per layer |
| Cell, page | A cell is one position's KV in an attention layer. A page is 4 cells, the unit Python maps |
| Fixed state | The DeltaNet layers' state and the n-gram embedding's history: the same size at any position |
| Checkpoint | A copy of a slot's fixed state at a known position, so a later request that starts the same way skips reading that part |
| n-gram rows | The rows of the model's n-gram embedding that a token needs, from a 28.8 GB table on the SSD |
| Draft layer | The model's MTP layer, which proposes tokens that the main model then checks |
| DFlash 2 | A separate small model that proposes a block of tokens in one pass, from the main model's hidden states |
| Swap | Replacing a cached expert with one the requests use more |
| Control plane, data plane | Code comments' names for the engine process's Python side and its C++ core |

[v]: https://github.com/vllm-project/vllm/tree/656d0d4506052a23d100c56e148c7b984828d637
[v-arch]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/docs/design/arch_overview.md
[v-offload]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/vllm/config/offload.py
[v-schedout]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/vllm/v1/core/sched/output.py#L232
[v-graphs]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/vllm/v1/cudagraph_dispatcher.py
[v-pool]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/vllm/v1/core/block_pool.py
[v-hybrid]: https://github.com/vllm-project/vllm/blob/656d0d4506052a23d100c56e148c7b984828d637/docs/design/hybrid_kv_cache_manager.md
[sg]: https://github.com/sgl-project/sglang/tree/e0c957e22259cef81587b26d0a9a15ca630dcadf
[sg-engine]: https://github.com/sgl-project/sglang/blob/e0c957e22259cef81587b26d0a9a15ca630dcadf/python/sglang/srt/entrypoints/engine.py#L242
[l]: https://github.com/ggml-org/llama.cpp/tree/9d7d5049804be03fce6575cc9f49c058b3c48788
[l-split]: https://github.com/ggml-org/llama.cpp/blob/9d7d5049804be03fce6575cc9f49c058b3c48788/common/arg.cpp#L2763-L2825
[l-queue]: https://github.com/ggml-org/llama.cpp/blob/9d7d5049804be03fce6575cc9f49c058b3c48788/tools/server/server-queue.h
[l-reserve]: https://github.com/ggml-org/llama.cpp/blob/9d7d5049804be03fce6575cc9f49c058b3c48788/src/llama-context.cpp#L715

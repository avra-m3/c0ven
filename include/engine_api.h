/* The engine core's C ABI: the one boundary between the Python control plane and the C++ core (ADR-0022,
 * docs/DESIGN.md section 3). Rules:
 *   - C++ never calls Python: no callbacks.
 *   - Only the plain structs below and buffers cross; every call returns an engine_status; no exception crosses.
 *   - C++ owns all memory and threads; Python owns every decision.
 *   - The core's engine thread runs the plans. A call on the caller's thread never uses a command list, fence or event
 *     while the engine thread may: it waits for the queued plans (checkpoint, restore, sleep) or leaves the work to
 *     the engine thread, before its next plan (admit, admit_images) (docs/adr/0077-one-thread-uses-the-cards.md).
 * engine/api/abi.py mirrors this file by hand; engine_abi_layout() lets a test check every size and offset.
 * Symbols carry the prefix engine_ (ADR-0024, item 2). */
#ifndef ENGINE_API_H
#define ENGINE_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(ENGINE_API_EXPORT)
#define ENGINE_API __attribute__((visibility("default")))
#else
#define ENGINE_API
#endif

#define ENGINE_API_VERSION 34
#define ENGINE_MAX_CARDS 8

typedef enum {
  ENGINE_OK = 0,
  ENGINE_ERROR = 1,         /* see engine_last_error */
  ENGINE_BAD_ARGUMENT = 2,
  ENGINE_BUSY = 3,          /* the slot is in use, the plan queue is full, or a slot is admitted at a sleep */
  ENGINE_TIMEOUT = 4
} engine_status;

typedef struct engine_ctx engine_ctx;

/* One active card. pci is a NUL-terminated PCI BDF, e.g. "0000:03:00.0". At open only,
 * leave every address empty to use enumeration order. limit caps reported bytes before reserve
 * (0: no additional cap). ff is the local expert hidden width, keys the number of recurrent
 * key groups and vocab the number of output rows. Zero requests equal division on that axis.
 * Within a pair both counts must be positive and cover the axis, or both must be zero. group_id
 * is 1-based in layer order, with devices in input order within a group. All zero selects automatic grouping. */
typedef struct {
  char pci[16];
  uint64_t limit;
  uint32_t ff, keys, vocab, group_id;
} engine_rank;

/* What open loads and allocates. Zero means the default given here. */
typedef struct {
  const char *model_path;      /* the first shard of the GGUF */
  uint32_t slots;              /* sequences resident at once; default 1, at most 8 decode together */
  uint32_t max_ctx;            /* positions per sequence, a multiple of 4; default 32768 */
  uint32_t max_cards;          /* 1 to ENGINE_MAX_CARDS; 0: up to ENGINE_MAX_CARDS */
  int32_t experts_per_layer;   /* cap per layer with EXPERTS_SET, 0 caches none; negative or flag absent: no cap */
  uint32_t cpu_threads;        /* the CPU's expert workers, the engine thread among them; default 16 */
  uint32_t flags;              /* ENGINE_CONFIG_* */
  uint64_t reserve_bytes;      /* device memory per card the core does not count on; default 1 GiB */
  uint32_t prompt_chunk;       /* tokens per prompt pass at most, a multiple of 64; default 4352; with the flag, 0
                                  turns the prompt path off */
  uint32_t checkpoints;        /* slot checkpoints held in host memory, each a slot's fixed state; 0: none */
  const char *routing_profile; /* the profile that chooses the cached experts; null: the engine's own */
  const char *mtp_dir;         /* drafter file or directory (docs/MODEL_FILES.md); null or empty: no drafting */
  /* Draft layer's proposal limit per slot per round, 1-7; 0: default (MTP 3, DFlash 2 requests 7 for a lone writer).
     For DFlash 2 a nonzero limit disables early lookup and adaptive verification for a lone writer. Ordinary
     lookup may still offer up to 7 drafts (ADR-0041). Shared rounds then pool timings across writer counts, price CPU
     expert misses per row and can skip drafting without two plain-step timings or a predicted 2% speed gain. */
  uint32_t draft_max;
  /* A pick below this sampler probability stops the proposal. A positive value is strict. Nonpositive values
     use the provider's default. Only with zero can a lone full-vocabulary DFlash writer adaptively verify
     the first pick below a default floor of 0.5. */
  float draft_min_p;
  const char *vision_path;     /* mmproj GGUF or Nano indexed checkpoint; null: no images. Needs the prompt path */
  uint32_t kv_pages;           /* the KV cache's pages of 4 cells, rounded up to a multiple of page_classes;
                                  default: slots x the context's */
  uint32_t kv_resident_cells;  /* K and V cells per slot kept in VRAM, the rest in host memory (ADR-0008 item 3);
                                  0: every cell */
  uint64_t ngram_huge_bytes;   /* bytes of the host's reserved huge pages for the n-gram table, a multiple of their
                                  size (ADR-0070): with NGRAM_RAM the table's first part, the rest in the process's
                                  own memory; without it the row cache, as many rows as they hold, when that is more
                                  than the default 1,048,576. If they cannot be mapped, the log says so and the table
                                  is read from the file with the default cache. 0: none */
  uint64_t kv_huge_bytes;      /* bytes of the host's reserved huge pages allowed for streamed target KV; 0: none */
  uint64_t checkpoint_huge_bytes;  /* bytes of the host's reserved huge pages allowed for slot checkpoints; 0: none */
  uint64_t huge_fallback_bytes;    /* with LIMIT_HUGE_FALLBACK, combined ordinary bytes allowed if requested KV
                                      or checkpoint slabs fail, including on wake; 0 forbids fallback */
  uint64_t card_memory_bytes;      /* cap on each card's reported bytes before reserve_bytes; 0: no cap */
  /* Optional caps on experts kept in RAM per routed layer, in checkpoint order. Borrowed for engine_open.
     Others outside VRAM are read from the checkpoint. Null with count 0 leaves placement to the model.
     A nonzero count must match the number of routed layers. */
  const uint32_t *host_experts;
  uint32_t host_expert_layers;
  uint32_t arena_huge_pieces; /* 1 GiB pieces allowed for HUGETLB; 0 uses all available pieces when enabled */
  const engine_rank *ranks; /* max_cards entries borrowed until open returns; null uses native defaults */
} engine_config;

#define ENGINE_CONFIG_EXPERTS_SET 1u  /* experts_per_layer is meaningful, 0 included */
#define ENGINE_CONFIG_PROMPT_SET 2u   /* prompt_chunk is meaningful, 0 included */
#define ENGINE_CONFIG_SWAPS 4u        /* adaptive swaps: the cached experts follow the routing, a round due once the CPU's
                                         misses have cost as much time as the last round took, 4 to 16 plans apart (4
                                         before both are known; 16 while several slots write). A busy exchange can
                                         skip a round unless KV needs pages or FIXED_WORK is set. Also allows the CPU to
                                         compute rare experts in short prompt chunks. Both can change rounding. */
#define ENGINE_CONFIG_SHARE_KV 8u     /* with SWAPS and the experts not set: the KV pages the plans leave free (kv_free)
                                         lend their memory to the expert cache, so it holds more experts while the
                                         pool holds less */
#define ENGINE_CONFIG_NGRAM_RAM 16u   /* the whole n-gram table read into RAM at open, rows served from it */
#define ENGINE_CONFIG_HUGETLB 32u     /* the expert arena in the host's reserved huge pages (vm.nr_hugepages) while they
                                         last, the rest in the process's own memory; the log says how many pieces */
#define ENGINE_CONFIG_LIMIT_HUGE_FALLBACK 64u  /* enforce huge_fallback_bytes before pinning; otherwise unlimited */

/* With ENGINE_STREAM_VISION_WEIGHTS, allow spare reserved pages for image weights (Qwen up to 1 GiB,
   Nano up to 4 GiB). Without the slab Qwen pins its stages; Nano uses ordinary host memory. */
#define ENGINE_CONFIG_HUGETLB_VISION 128u
/* Single-request checks: fixed window costs and swap intervals, no idle swaps, early lookup or adaptive verification. */
#define ENGINE_CONFIG_FIXED_WORK 256u

/* One active rank. Layer and tensor ranges are half-open, in logical order. Layers are
 * checkpoint blocks. keys counts recurrent key groups, q and kv attention heads (a
 * replicated head has the same range on both ranks). Missing projections have empty ranges.
 * ff describes cached expert channels. In Qwen pairs with unequal ff widths, each rank
 * stages the other rank's ff range for uncached prompt experts.
 * peer is one for direct exchange. cached_experts counts IDs in the group. expert_bytes
 * and host_expert_bytes count this rank's share of resident experts on the device and
 * in RAM, excluding padding, vacant slots and scratch. These are placement-time values. */
typedef struct {
  uint32_t group, rank, layers_first, layers_end;
  uint32_t ff_first, ff_end, keys_first, keys_end;
  uint32_t q_first, q_end, kv_first, kv_end, vocab_first, vocab_end;
  uint32_t peer, cached_experts;
  uint64_t expert_bytes, host_expert_bytes;
} engine_partition;

/* High-water marks in bytes during a successful move. device_bytes is the overlapping device
 * allocation on each target PCI address, in target order. host_bytes counts additional ordinary
 * workspace (including recovery and staging); pinned_bytes is its driver and locked arena part.
 * direct_bytes counts device copies, including its peer_bytes subset written across a verified
 * link. Other device copies go through host staging and count toward bounced_bytes. */
typedef struct {
  uint64_t device_bytes[ENGINE_MAX_CARDS];
  uint64_t host_bytes, pinned_bytes, direct_bytes, bounced_bytes, peer_bytes;
} engine_migration;

/* Arrays are borrowed until engine_reshard returns. ranks[cards] selects distinct PCI addresses.
 * pages is the new pool size, classes the widest group, resident the streamed ring in cells per slot
 * (zero for device KV). page_map[old_pages] maps each live physical page exactly once; ENGINE_NO_PAGE
 * marks free pages. Keep references from checkpoints as well as admitted slots. gpu and host are
 * optional arrays of banks expert counts in routed layer order. arena_huge_pieces caps the number
 * of 1 GiB arena pieces on reserved pages. workspace bounds additional ordinary RAM in bytes.
 * kv_huge_bytes, checkpoint_huge_bytes and huge_fallback_bytes have the same units and meaning
 * as on open. If provided, stats is written on success only, and must outlive the call. */
typedef struct {
  const engine_rank *ranks;
  uint32_t cards, pages, classes, resident;
  const uint32_t *page_map;
  uint32_t old_pages, banks;
  const uint32_t *gpu, *host;
  uint32_t arena_huge_pieces;
  uint64_t workspace;
  uint64_t kv_huge_bytes, checkpoint_huge_bytes, huge_fallback_bytes;
  engine_migration *stats;
} engine_target;

/* What open reports. */
typedef struct {
  uint32_t api_version;
  uint32_t cards;
  uint32_t slots;
  uint32_t max_ctx;
  uint32_t experts_per_layer;
  uint32_t vocab;
  uint64_t device_bytes[ENGINE_MAX_CARDS];
  uint64_t arena_bytes;        /* host memory holding the experts the cards do not cache */
  double load_seconds;
  uint32_t prompt_chunk;       /* 0: prompts go one token per step */
  uint32_t checkpoints;
  uint32_t max_step_rows;      /* rows a round's window of several slots holds at most, drafts included; a plan has
                                  ENGINE_MAX_STEP_SLOTS decode slots at most */
  uint32_t drafting;           /* 1: a plan whose decode slots all write runs a round of drafts verified in a window */
  uint32_t image_tokens_max;   /* maximum projected rows per image, excluding row ends; 0: no images */
  uint32_t kv_pages;           /* the KV cache's pages */
  uint32_t pages_per_slot;     /* logical pages a slot can map: the context's, rounded up to a multiple of page_classes */
  double host_read_bytes_per_s; /* the CPU workers' read of the arena at open, bytes a second; 0: not measured */
  uint32_t loader_threads;     /* threads reading the model file, the fastest of 4, 8 and 16 on its largest shard,
                                  or 8 when that shard is under 1 GiB (ENGINE_LOADER_THREADS sets it; a probed choice
                                  is kept in ENGINE_CACHE_DIR) */
  uint32_t ngram_in_ram;       /* 1: the n-gram table is in RAM */
  double loader_bytes_per_s;   /* their read rate in the probe; 0: not measured (ENGINE_LOADER_THREADS is set, or
                                  the largest shard is too short to probe) */
  double ngram_read_us;        /* one 4 KiB row read from the file at open, microseconds; 0 with the table in RAM */
  double copy_bytes_per_s[ENGINE_MAX_CARDS];  /* each card's copy engine reading pinned host memory, bytes a second */
  uint64_t expert_budget[ENGINE_MAX_CARDS];   /* per card: the device memory left for the expert cache at load, once
                                                 everything else is allocated, the whole KV pool backed and
                                                 reserve_bytes kept free */
  uint32_t fetch_rows;         /* the most rows a prompt chunk may have and still fetch only the uncached experts its
                                  router picks; a longer one copies every uncached expert; 0: every chunk is staged
                                  one way (all experts cached, or a model with one path) */
  uint32_t decode_weight;      /* what a decode token is worth in prompt rows when the scheduler sizes a prompt piece
                                  beside writers; 0: decode does not count */
  uint64_t ngram_cache_rows;   /* rows in the file-backed table's cache; zero for a RAM table */
  uint64_t ngram_huge_bytes;   /* the n-gram table's or its cache's bytes in reserved huge pages */
  uint32_t page_classes;       /* KV page pool classes: logical page i maps to p with p % page_classes == i % page_classes */
  uint32_t private_prefix_tail; /* 1: the model rewrites the last cell of a reused prefix. Give each slot its own
                                   copy of the last page even when full. 0: share full pages. */
  uint64_t checkpoint_layout;  /* opaque identifier of the card layout of saved KV pages and checkpoint state */
  uint64_t arena_huge_bytes;        /* reserved huge page bytes mapped for the expert arena */
  uint64_t kv_huge_bytes;           /* payload bytes of streamed target KV backed by reserved huge pages */
  uint64_t checkpoint_huge_bytes;   /* payload bytes of slot checkpoints backed by reserved huge pages */
  uint64_t huge_pages_mapped_bytes; /* total reserved huge page bytes currently mapped across the host pool */
  uint32_t image_patch_bytes;  /* bytes per RGB patch per frame; 0 without an encoder */
  uint32_t image_merge;        /* patches per side of one projected row; 0 without an encoder */
  engine_partition placement[ENGINE_MAX_CARDS]; /* in active card order */
  uint32_t release_confirmed; /* engine_reshard only: 1 when the old context and allocations are gone */
} engine_info;

/* A request's sampling and stopping, copied once by admit. The core samples in llama.cpp's order: penalties, top-k,
 * top-p, min-p, temperature (docs/spec/MODEL_IO.md, section 2.4). A sampled token depends only on the seed, its
 * position and the tokens before it, never on how the work was split into steps. */
#define ENGINE_MAX_STOP 8
typedef struct {
  float temperature;           /* 0: greedy */
  uint32_t top_k;              /* 0 or above the engine's candidates (64): 64 */
  float top_p;                 /* 0 or 1: off */
  uint32_t max_tokens;         /* new tokens at most */
  uint64_t seed;
  uint32_t n_stop;
  int32_t stop[ENGINE_MAX_STOP];  /* token ids that end the request (kept as its last token) */
  float min_p;                 /* keep the tokens at least min_p times as likely as the top one; 0: off */
  uint32_t penalty_last_n;     /* the penalties count the last this many tokens before the one sampled, the prompt's
                                  included and image and video tokens not; 0: no penalties */
  float penalty_repeat;        /* a counted token's logit divided by it (multiplied when <= 0); 1: off */
  float penalty_freq;          /* subtracted from a counted token's logit once per occurrence; 0: off */
  float penalty_present;       /* subtracted from a counted token's logit once; 0: off */
} engine_settings;

/* The KV cache is paged, and the caller keeps the page table (docs/DESIGN.md, section 4). A page is 4 cells: logical
 * page i of a slot holds its positions 4i .. 4i + 3. Each card has kv_pages pages; a page id names the same page on
 * every card. Logical page i maps only to a page p with p % page_classes == i % page_classes. A slot's pages are
 * mapped from its logical page 0 up, with no gap; admit unmaps them all. A slot reads and writes only through its
 * mapped pages: reaching a position past them stalls (ENGINE_EVENT_STALLED) until a plan maps more. Drafts stop
 * short of them. A page may be mapped in several slots, for a shared prefix: a slot
 * writes the cells of the positions it computes, so a page is shared only once its 4 cells are computed.
 * When engine_info.private_prefix_tail is 1, the last cell depends on the next token: copy that page even when full. */
#define ENGINE_NO_PAGE 0xffffffffu
typedef struct {
  uint32_t slot;
  uint32_t logical;            /* at most the slot's mapped pages: the next one, or one mapped already */
  uint32_t page;               /* the page it maps to; ENGINE_NO_PAGE: unmap logical and every page after it */
  uint32_t source;             /* with cells: the page to copy from first */
  uint32_t cells;              /* 0-3, or 4 if private_prefix_tail is 1: copy the first cells cells of source into page,
                                  then map it (the last page of a shared prefix); source and page alike modulo
                                  page_classes */
} engine_page_change;

/* One plan: page changes, applied in order before anything else; some slots' prompt pieces, each of up to window_rows
 * tokens with no image as decode windows, a longer one through the prompt path; then one decode step for the decode slots,
 * batched (up to ENGINE_MAX_STEP_SLOTS). A slot still reading its prompt may be in decode: it then reads its next
 * prompt token in the step. The scheduler decides the mix and the pieces' sizes (ADR-0017). */

/* A draft round verifies each writing slot's drafts in one window. Each slot emits at most one token per accepted
 * draft plus one more. With draft layer proposals the bound is the layer's effective limit plus one (see draft_max).
 * A lone writer can instead use lookup drafts and emit up to 8 tokens even with a lower draft_max (ADR-0041). */

/* Several decode slots run a round only when all are writing and none is about to sample its second token. They
 * share max_step_rows rows (8 if memory is short) as evenly as possible. Starting from 2 drafts per slot, the core
 * uses window timings to choose the count that gives the most tokens a millisecond without slowing any slot
 * compared with an 8-row window. */
#define ENGINE_MAX_STEP_SLOTS 8
#define ENGINE_MAX_PROMPT_PIECES 4
typedef struct {
  uint32_t slot;
  uint32_t tokens;             /* prompt tokens to read now, at most prompt_chunk; 0: as many as remain, up to it */
} engine_prompt_piece;

typedef struct {
  uint32_t nslots;             /* decode slots */
  uint32_t slots[ENGINE_MAX_STEP_SLOTS];
  uint32_t npieces;
  engine_prompt_piece pieces[ENGINE_MAX_PROMPT_PIECES];
  uint32_t npages;
  const engine_page_change *pages;  /* npages changes, copied by submit */
  uint32_t kv_free;            /* the pages at the top of the pool the caller holds nothing in, after the changes:
                                  ids kv_pages - kv_free and up; 0 says none. With ENGINE_CONFIG_SHARE_KV their memory
                                  may serve the expert cache until a plan maps them again */
  uint32_t window_rows;        /* prompt pieces of at most this many tokens, with no image, are read as decode windows;
                                  0: 64 */
} engine_step_plan;

typedef enum {
  ENGINE_EVENT_TOKEN = 1,      /* slot sampled token; value: its position */
  ENGINE_EVENT_PROMPT = 2,     /* slot read prompt tokens; value: how many so far */
  ENGINE_EVENT_DONE = 3,       /* slot finished; value: ENGINE_DONE_* */
  ENGINE_EVENT_STEP = 4,       /* a submitted plan finished; value: the plan's sequence number from 1 */
  ENGINE_EVENT_ERROR = 5,      /* value: an engine_status; engine_last_error says more */
  ENGINE_EVENT_STALLED = 6     /* slot waits for a page; value: the position it needs. Once until pages are mapped */
} engine_event_kind;

#define ENGINE_DONE_STOP 1     /* a stop token */
#define ENGINE_DONE_LENGTH 2   /* max_tokens */
#define ENGINE_DONE_CONTEXT 3  /* the slot's context is full */

typedef struct {
  uint32_t kind;
  uint32_t slot;
  int32_t token;
  uint32_t value;
} engine_event;

/* One timing record (docs/DESIGN.md, section 7): a prompt piece, a decode step or round, or the draft pass after one, as the engine ran it. */
typedef enum {
  ENGINE_TIMING_PROMPT = 1,
  ENGINE_TIMING_DECODE = 2,
  ENGINE_TIMING_ROUND = 3,     /* a draft round: rows = the window's rows, misses as decode */
  ENGINE_TIMING_DRAFT = 4      /* the rest of a plan's decode after its step or round: the draft layer's pass; rows 0 */
} engine_timing_kind;

typedef struct {
  uint32_t kind;
  uint32_t plan;               /* the plan's sequence number */
  uint32_t rows;               /* prompt tokens, or decode rows */
  uint32_t misses;             /* experts the CPU computed (decode) */
  uint64_t start_ns;           /* steady clock */
  uint64_t end_ns;
} engine_timing;

/* The engine's counters since open (docs/DESIGN.md, section 7): sums over everything the engine thread ran. A reader
 * takes two snapshots and differences them. Times are the steady clock's nanoseconds, as the timing records'. */
typedef struct {
  uint64_t up_ns;              /* since open */
  uint64_t plans;              /* plans run */
  uint64_t busy_ns;            /* the engine thread's time in plans */
  uint64_t prompt_chunks;      /* prompt chunks through the prompt path */
  uint64_t prompt_rows;
  uint64_t prompt_ns;
  uint64_t window_pieces;      /* prompt pieces read as decode windows */
  uint64_t window_rows;
  uint64_t window_ns;
  uint64_t steps;              /* decode steps that verified no drafts */
  uint64_t step_rows;
  uint64_t step_ns;
  uint64_t step_misses;        /* experts the CPU computed in them */
  uint64_t step_layers_missed; /* layers with a miss, summed over them */
  uint64_t undrafted_steps;    /* steps with drafting on, all rows writing and no drafts verified; a proposal
                                  may have been made */
  uint64_t rounds;             /* draft rounds: windows that verified drafts, of one slot or several */
  uint64_t round_rows;
  uint64_t round_ns;
  uint64_t round_misses;
  uint64_t round_layers_missed;
  uint64_t layer_runs;         /* a slot's run in a round with the draft layer's drafts */
  uint64_t layer_drafts;       /* drafts verified in them */
  uint64_t layer_accepted;
  uint64_t layer_ns;           /* the rounds' time, by the source of a lone slot's drafts; several slots' to the layer */
  uint64_t lookup_runs;        /* a slot's run with drafts from its own tokens (ADR-0041) */
  uint64_t lookup_drafts;
  uint64_t lookup_accepted;
  uint64_t lookup_ns;
  uint64_t swap_rounds;        /* swap rounds run (ENGINE_CONFIG_SWAPS) */
  uint64_t swap_rounds_skipped; /* due plans deferred while an exchange was busy, excluded from swap_rounds */
  uint64_t swaps;              /* experts swapped in them */
  uint64_t swap_ns;            /* the engine thread's time in them */
  uint64_t stalls;             /* ENGINE_EVENT_STALLED sent */
  uint64_t checkpoints_taken;
  uint64_t restores;
  uint64_t ngram_rows;         /* the n-gram table's rows asked for (ADR-0015) */
  uint64_t ngram_hits;         /* of them, served by the RAM table or its row cache */
  uint64_t ngram_reads;        /* rows read from the SSD */
  uint64_t experts_cached;     /* experts cached per layer at the last plan's end, the mean over the layers */
  uint64_t experts_floor;      /* the fewest the load keeps room for, whatever the KV pool holds (ENGINE_CONFIG_SHARE_KV) */
  uint64_t idle_rounds;        /* of the swap rounds, those run while no plan came */
  uint64_t reading_steps;      /* of the undrafted steps, those run while another slot read its prompt */
  uint64_t reading_rounds;     /* of the rounds, those run while another slot read its prompt */
  uint64_t draft_passes;       /* ENGINE_TIMING_DRAFT records: what a plan's decode did after its step or round */
  uint64_t draft_ns;           /* their time */
  uint64_t layer_drafts_1;     /* of layer_drafts, those verified at position 1 of the slot's run, ... 7 */
  uint64_t layer_drafts_2;
  uint64_t layer_drafts_3;
  uint64_t layer_drafts_4;
  uint64_t layer_drafts_5;
  uint64_t layer_drafts_6;
  uint64_t layer_drafts_7;
  uint64_t layer_accepted_1;   /* of layer_accepted, those at position 1, ... 7: accepted_n / drafts_n is the share
                                  of runs that verified at least n drafts whose first n were all accepted */
  uint64_t layer_accepted_2;
  uint64_t layer_accepted_3;
  uint64_t layer_accepted_4;
  uint64_t layer_accepted_5;
  uint64_t layer_accepted_6;
  uint64_t layer_accepted_7;
  uint64_t layer_stop_max;     /* of layer_runs, those that reached draft_max, including by verifying a pick
                                  below the floor at that limit */
  uint64_t layer_stop_share;   /* those that reached the fewer rows the round's share gave the slot, or whose window
                                  held fewer rows than its drafts */
  uint64_t layer_stop_p;       /* those that stopped at a pick below the probability floor */
  uint64_t layer_stop_choice;  /* runs cut below the slot's share or shortened by the solo verifier,
                                  or with a below-floor pick before draft_max; plain steps are not layer runs */
  uint64_t plan_hash;          /* FIXED_WORK only: ordered timing records since open, without their times; else 0 */
} engine_stats;

/* One slot's counters since admit: its own decode, not its prompt. */
typedef struct {
  uint64_t steps;              /* decode steps and rounds that fed it one of its own tokens */
  uint64_t rounds;             /* of them, draft rounds */
  uint64_t drafts;             /* drafts verified for it */
  uint64_t accepted;
  uint64_t lookup_rounds;      /* of the rounds, those with drafts from its own tokens */
  uint64_t lookup_drafts;
  uint64_t lookup_accepted;
} engine_slot_stats;

/* Loads the model and allocates everything. Blocks until ready. */
ENGINE_API engine_status engine_open(const engine_config *config, engine_info *info, engine_ctx **out);

/* Copies a request into a free slot: its settings and prompt ids. Its pages are unmapped, and the engine thread
 * resets the slot's state before the next plan it runs, or checkpoint or restore does first; a failure there ends that
 * plan with ENGINE_EVENT_ERROR. Does not wait. No queued plan may name the slot, in its decode slots, pieces or page
 * changes. ENGINE_BAD_ARGUMENT for min_p outside [0, 1], or a penalty with penalty_repeat <= 0. */
ENGINE_API engine_status engine_admit(engine_ctx *e, uint32_t slot, const engine_settings *settings, const int32_t *prompt,
                           uint32_t n_prompt);

/* At prompt index first, grid_h / image_merge rows of grid_w / image_merge image or video tokens.
 * Qwen: contiguous. Nano: image token 10 only; each row ends in token 12, or 13 for the last row.
 * pixels: grid_h x grid_w patches in row-major merge windows, each window's patches row-major.
 * Each patch has frames x image_patch_bytes bytes of RGB8, frame, channel, row, column. */
typedef struct {
  uint32_t first;
  uint32_t grid_h, grid_w;     /* in patches, both positive multiples of engine_info.image_merge */
  uint32_t frames;             /* 1: a still image; 2: a pair of a video's frames (section 6) */
  const uint8_t *pixels;
} engine_image;

/* Gives an admitted slot the images and frame pairs of its prompt, in order, their blocks apart: they set the positions of every
 * prompt token from the first image on, and the encoder turns each into its block's rows when the prompt reaches
 * it. Copies the pixels, which the engine thread gives the model with admit's reset. Before the slot's first plan, and
 * before restore; at most image_tokens_max projected rows an image. */
ENGINE_API engine_status engine_admit_images(engine_ctx *e, uint32_t slot, const engine_image *images, uint32_t n);

/* Frees a slot. A slot named in a plan still queued is skipped. */
ENGINE_API engine_status engine_release(engine_ctx *e, uint32_t slot);

/* Queues a step plan. Does not wait. BAD_ARGUMENT for an out-of-range slot or a page change that breaks
 * the rules above, counting the changes of the plans queued before it. */
ENGINE_API engine_status engine_submit(engine_ctx *e, const engine_step_plan *plan);

/* Moves up to cap events into buf; *n receives how many. Does not wait. */
ENGINE_API engine_status engine_poll(engine_ctx *e, engine_event *buf, uint32_t cap, uint32_t *n);

/* Waits until an event is ready or timeout_ms passes (ENGINE_TIMEOUT). */
ENGINE_API engine_status engine_wait(engine_ctx *e, uint32_t timeout_ms);

/* Copies slot's fixed state (its recurrent state: not the KV, which stays in its pages) into checkpoint id
 * (< checkpoints), with its token history, so a later request sharing the prefix restores it instead of reading it
 * again. The caller keeps the pages of the checkpoint's positions. Waits for the plans queued before it. */
ENGINE_API engine_status engine_checkpoint(engine_ctx *e, uint32_t slot, uint32_t id);

/* Copies checkpoint id into slot, which must be admitted: the slot then holds the checkpoint's positions, and its own
 * prompt continues after them (the checkpoint's tokens must be a prefix of the slot's prompt, and the images whose
 * blocks start inside it the same images, pixel for pixel). Before the slot's next step the caller maps the pages
 * in a plan, copying the last page if partial or if engine_info.private_prefix_tail is 1 (see engine_page_change). */
ENGINE_API engine_status engine_restore(engine_ctx *e, uint32_t slot, uint32_t id);

/* Empties checkpoint id. */
ENGINE_API engine_status engine_drop(engine_ctx *e, uint32_t id);

/* The disk tier (docs/CACHING.md): files of KV pages and of checkpoints, which the caller names, keeps and removes. A
 * file records the ABI, cards, checkpoint_layout, max_ctx and the bytes a page or a checkpoint holds. Loading a file
 * of another layout fails with ENGINE_BAD_ARGUMENT. Page calls wait for queued plans.
 * Save and load checkpoint calls run without blocking queued plans and return ENGINE_BUSY if another call is already
 * reading or writing that checkpoint. Calls fail with ENGINE_ERROR when a file cannot be written or read; a file a save
 * could not finish is removed. */

/* Writes the KV of pages[0..n) to the file at path, replacing it: every cell of each page, as the plans queued before
 * it left them. */
ENGINE_API engine_status engine_save_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path);

/* Reads a file engine_save_pages wrote into pages[0..n), n the file's count: the file's i-th page into pages[i],
 * which must be of the class of the page it was saved from (p % page_classes). The caller holds the pages, and no queued
 * plan writes them. */
ENGINE_API engine_status engine_load_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path);

/* Writes checkpoint id, which must hold a state and no image, to the file at path: its fixed state and its tokens. */
ENGINE_API engine_status engine_save_checkpoint(engine_ctx *e, uint32_t id, const char *path);

/* Reads a file engine_save_checkpoint wrote, of ntokens tokens, into checkpoint id. It then holds that state and those
 * tokens, as if engine_checkpoint had taken it; the caller keeps the KV pages of its positions (engine_load_pages). A
 * file of another count fails as one of another layout. */
ENGINE_API engine_status engine_load_checkpoint(engine_ctx *e, uint32_t id, const char *path, uint32_t ntokens);

/* Moves up to cap timing records into buf, oldest first; *n receives how many. A full ring drops the oldest. */
ENGINE_API engine_status engine_read_timing(engine_ctx *e, engine_timing *buf, uint32_t cap, uint32_t *n);

/* Copies the counters into *out. Awake or asleep. */
ENGINE_API engine_status engine_read_stats(engine_ctx *e, engine_stats *out);

/* Copies an admitted slot's counters into *out; ENGINE_BAD_ARGUMENT for a slot not admitted. */
ENGINE_API engine_status engine_read_slot_stats(engine_ctx *e, uint32_t slot, engine_slot_stats *out);

/* Sleep (ADR-0032): frees everything the engine holds on the cards, the image encoder's included, and the
 * checkpoints, and keeps the host's copy of the experts the cards do not cache and of the encoder's weights, so a
 * wake reads only the cards' part of the model again. Waits for the queued plans; ENGINE_BUSY while a slot is
 * admitted. While asleep, admit, admit_images, submit, checkpoint and restore fail with ENGINE_ERROR; the checkpoints
 * are empty. Sleeping twice does nothing. */
ENGINE_API engine_status engine_sleep(engine_ctx *e);

/* Run between submissions on the control thread. Wait for queued work and keep admitted slots,
 * events, logical sequence state and checkpoints. Serialize with other control calls and close.
 * ENGINE_OK publishes info; only info->release_confirmed confirms release of omitted cards.
 * A recoverable error retains the old layout. If teardown fails after publication, the new layout
 * is active but the caller must not reuse omitted devices. If discarding a failed target also fails,
 * the original layout stays active. Either cleanup failure prevents further changes on this engine.
 * Never physically disconnect a card while this call is running. */
ENGINE_API engine_status engine_reshard(engine_ctx *e, const engine_target *target, engine_info *info);

/* Loads the cards again, with the experts they cached when the engine slept, and pins the checkpoints. Blocks until
 * ready; info, if not null, receives what open reported, with this load's device bytes and seconds. On failure the
 * engine stays asleep. Waking an engine that is awake only fills info. */
ENGINE_API engine_status engine_wake(engine_ctx *e, engine_info *info);

/* The last error's message, valid until the next call on e (or for open's failures, with e null). */
ENGINE_API const char *engine_last_error(const engine_ctx *e);

/* Frees everything. Once a command list has timed out ("did not finish a list"), the cards' memory and queues stay,
 * as the driver's calls would wait on the stuck queue. */
ENGINE_API void engine_close(engine_ctx *e);

/* 1 once a command list has timed out in this process, else 0. The driver's teardown at a normal exit waits on the
 * stuck queue, so the caller then ends the process with _exit. Otherwise it exits normally: the teardown stops the
 * driver's loop on each card's copy engine, and a process that ends with one running can leave that copy engine unable
 * to run the next process's work. */
ENGINE_API int engine_queue_stuck(void);

/* One card the engine can use, as Level Zero reports it (ZE_AFFINITY_MASK applies). */
typedef struct {
  char name[64];
  char pci[16];                /* bus address, "0000:03:00.0" */
  uint64_t memory;             /* device-local memory, bytes */
  uint32_t device_id;
  uint32_t ip_version;         /* architecture << 22 | release << 14 | revision; 0: not reported */
  uint32_t xe_cores;
  int32_t pcie_gen;            /* the link's most, as the driver reports it; -1: unknown */
  int32_t pcie_width;          /* lanes; -1: unknown */
  uint32_t host_flag_polling;  /* nonzero if the card can wait for host flags during decode */
  int64_t pcie_bytes_per_s;    /* -1: unknown */
  uint64_t vm_block_bytes;     /* allocation granularity for cache blocks on this card, bytes */
  uint32_t peer_mask;           /* bit i: driver reports bidirectional access to entry i, before the load's tests */
} engine_card;

/* Lists the cards without opening an engine: up to cap of them into cards (which may be null), and how many there are
 * into *n. Errors as engine_open's, read with engine_last_error(null). */
ENGINE_API engine_status engine_cards(engine_card *cards, uint32_t cap, uint32_t *n);

/* For the ABI test: one row per field of every struct above, name "struct.field" with its offset and size, then
 * one row per struct, name "struct", with offset 0 and its size. Returns the number of rows; table may be null. */
typedef struct {
  const char *name;
  uint32_t offset;
  uint32_t size;
} engine_abi_row;
ENGINE_API uint32_t engine_abi_layout(engine_abi_row *table, uint32_t cap);

#ifdef __cplusplus
}
#endif

#endif

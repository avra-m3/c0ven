// The model as the C ABI's code drives it (api/engine_api.cpp): the values passed both ways, and the calls made. Each
// architecture's class in models/<arch>/ derives from Model. open_model dispatches by GGUF general.architecture
// (ADR-0061) or the parameters beside indexed safetensors.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine_api.h"
#include "step.h"

namespace engine {

constexpr int32_t kNoToken = -1;
constexpr uint32_t kMaxCards = 8;

inline std::string too_many_cards_error(uint32_t cards) {
  return std::to_string(cards) + " cards? The limit is " + std::to_string(kMaxCards) +
         ". If you have a rig with more than " + std::to_string(kMaxCards) +
         " GPUs, you have outgrown C0ven: please go use a production-grade inference engine like vLLM or SGLang "
         "(or narrow the cards with ZE_AFFINITY_MASK).";
}

struct Rank {
  std::string pci;
  uint64_t limit = 0;
  uint32_t ff = 0, keys = 0, vocab = 0, group_id = 0;
};

struct Options {
  uint32_t slots = 1;                       // sequences resident at once
  uint32_t max_ctx = 32768;                 // positions per sequence, a multiple of KV_PAGE_CELLS
  uint32_t kv_pages = 0;                    // the KV cache's pool, in pages of KV_PAGE_CELLS cells; 0: every slot's
                                            // whole context
  uint32_t kv_resident = 0;                 // K and V cells per slot kept in VRAM, the rest in host memory (ADR-0008
                                            // item 3); 0: every cell
  uint32_t max_cards = kMaxCards;           // 1 runs the whole model on card 0; up to kMaxCards
  uint64_t reserve_bytes = 1ull << 30;      // device memory the engine does not count on: the driver's own, and some free
  int32_t experts_per_layer = -1;           // experts cached per layer; -1: as many as fit
  unsigned cpu_threads = 16;                // the CPU's expert workers, with the host thread
  uint32_t candidates = 64;                 // logits returned per step, the largest
  uint32_t prompt_chunk = 4352;             // tokens per prompt pass at most, a multiple of 64; 0: one token per
                                            // step
  bool trace = false;                       // the model times every kernel of its lists
  bool profile_routing = false;             // the prompt path counts each expert's rows
  bool adapt_swaps = false;                 // count the routing, for Model::swap_round
  // On one card, the CPU computes a short chunk's rarest uncached experts (ADR-0072). Its rows round differently from
  // the card's, so a run's numbers then depend on what shares its chunk: off where they must repeat exactly.
  bool rare_on_cpu = true;
  // The pages of the KV pool not in use lend their memory to the expert cache; needs adapt_swaps.
  bool share_kv = false;
  // The arena in the process's own memory, which the copy engines read in place (ADR-0035). false, or a card without
  // shared system USM: the driver's buffers, which xe moves out of GTT under reclaim and so stalls the CPU's experts
  // (docs/measurements/MEASUREMENTS.md#2026-10-17-decode-stalls-eviction).
  bool anon_arena = true;
  // The arena's pieces from the host's reserved huge pages (vm.nr_hugepages) while they last, then as anon_arena's:
  // pages the kernel never moves, so it never stops a card to bind one again. Needs anon_arena.
  bool hugetlb_arena = false;
  uint32_t arena_huge_pieces = UINT32_MAX;  // 1 GiB pieces, within the arena's share of reserved pages
  bool hugetlb_vision = false;  // after the other reservations, up to the encoder budget
  bool ngram_in_ram = false;                // the whole n-gram table in RAM
  // Bytes of the host's reserved huge pages for the n-gram table: with ngram_in_ram its first part, without it the row
  // cache (models/shared/qwen-family/ngram.h). A multiple of the huge page size; 0: none.
  uint64_t ngram_huge_bytes = 0;
  // Bytes of the host's reserved huge pages allowed for streamed target KV and slot checkpoints; 0: none.
  uint64_t kv_huge_bytes = 0;
  uint64_t checkpoint_huge_bytes = 0;
  uint64_t huge_fallback_bytes = UINT64_MAX;  // ordinary memory available if KV or checkpoint mappings fail
  // A profile to choose the cached experts by (tools/route_profile.cpp); empty: the first experts of each layer;
  // none: the model's own.
  std::optional<std::string> routing_profile;
  std::vector<uint32_t> host_experts;  // optional arena caps, one per routed layer
  // The drafter's files (docs/MODEL_FILES.md); empty: no drafting.
  std::string draft_dir;
  // The image encoder's file (docs/spec/MODEL_VISION.md, section 1); empty: no images. Needs prompt_chunk.
  std::string vision_path;
  uint32_t checkpoints = 0;  // count to reserve before optional host allocations
  uint64_t card_memory_bytes = 0;  // ceiling on each card's memory before reserve_bytes; 0: no cap

  std::vector<Rank> ranks;

  std::vector<std::string> devices() const {
    std::vector<std::string> ids;
    for (const auto &rank : ranks)
      if (!rank.pci.empty()) ids.push_back(rank.pci);
    if (!ids.empty() && ids.size() != ranks.size()) throw std::invalid_argument("missing card PCI address");
    return ids;
  }
  uint64_t card_memory(uint64_t reported, uint32_t d = 0) const {
    const uint64_t limit = ranks.empty() ? 0 : ranks.at(d).limit;
    if (limit) reported = std::min(reported, limit);
    return card_memory_bytes ? std::min(reported, card_memory_bytes) : reported;
  }
};

// One kernel's share of a traced list's last run.
struct TraceRow {
  std::string kernel;
  uint32_t launches = 0;
  double ms = 0;  // from the end of the launch before it, so waits on events count to the kernel after them
};

struct Candidate {
  int32_t token;
  float logit;
};

struct LoadInfo {
  uint32_t cards = 0;
  uint32_t experts_per_layer = 0;
  uint32_t vocab = 0;
  uint64_t device_bytes[kMaxCards]{};
  engine_partition placement[kMaxCards]{};
  uint64_t arena_bytes = 0;  // host memory holding the experts not on the cards
  uint64_t expert_budget[kMaxCards]{};  // device memory each card had left for the expert cache with the whole KV pool
                                        // backed
  bool arena_anon = false;   // the arena is the process's own memory (Options::anon_arena)
  double seconds = 0;
  double host_read_bytes_per_s = 0;  // the CPU workers' read of the arena at the first load; 0: not measured
  unsigned loader_threads = 0;       // the loader's threads, from DirectReader::probe_threads
  double loader_bytes_per_s = 0;     // their read rate in the probe
  bool ngram_in_ram = false;
  double ngram_read_us = 0;          // one 4 KiB row read from the file, when the table is not in RAM
  uint64_t ngram_cache_rows = 0;     // rows the n-gram cache holds
  uint64_t ngram_huge_bytes = 0;     // the n-gram table's or its cache's bytes in reserved huge pages
  uint64_t arena_huge_bytes = 0;         // reserved huge page bytes mapped for the arena
  uint64_t kv_huge_bytes = 0;            // payload bytes of streamed target KV in reserved huge pages
  uint64_t checkpoint_huge_bytes = 0;    // payload bytes of checkpoints in reserved huge pages
  uint64_t huge_pages_mapped_bytes = 0;  // total reserved huge page bytes mapped across the host pool
  double copy_bytes_per_s[kMaxCards]{};  // each card's copy engine reading pinned host memory
};

// One row of a decode step: a token of a sequence at its position; p1, p2 and p3 are the three tokens before it, p1
// the nearest (kNoToken when absent).
struct StepIn {
  uint32_t slot = 0, pos = 0;
  int32_t token = 0, p1 = -1, p2 = -1, p3 = -1;
};

enum class StepInput { decode, prompt_prefix, prompt_last };

// The row of token at position pos of a sequence whose tokens before it are tokens[0 .. pos).
inline StepIn row_at(uint32_t slot, uint32_t pos, int32_t token, const std::vector<int32_t> &tokens) {
  auto back = [&](uint32_t k) { return pos >= k ? tokens[pos - k] : kNoToken; };
  return {slot, pos, token, back(1), back(2), back(3)};
}

// The row after row b of the same sequence, holding token.
inline StepIn row_after(const StepIn &b, int32_t token) { return {b.slot, b.pos + 1, token, b.token, b.p1, b.p2}; }

// How a prompt holds an image (include/engine_api.h, engine_image): the token that fills an image's block, the one
// that fills a pair of video frames' (kNoToken: no video), and the patches. One token is merge x merge patches.
struct ImageShape {
  int32_t image_token = kNoToken;
  int32_t video_token = kNoToken;
  uint32_t patch_bytes = 0;  // one frame of one patch, 8-bit RGB
  uint32_t merge = 1;
  int32_t row_break = kNoToken, image_end = kNoToken;  // optional row terminators
  uint32_t grid_max = 0;  // patch limit per side; zero: only the token limit applies
};

// Exclude all media controls from repetition penalties and prompt lookups.
inline bool is_media(const ImageShape &sh, int32_t tok) {
  return tok != kNoToken && (tok == sh.image_token || tok == sh.video_token || tok == sh.row_break || tok == sh.image_end);
}

// Number of projected rows, excluding delimiters. Zero for a grid or frame count the shape cannot hold.
inline uint64_t image_block_tokens(const ImageShape &sh, uint32_t frames, uint32_t grid_h, uint32_t grid_w) {
  if (sh.grid_max && std::max(grid_h, grid_w) > sh.grid_max) return 0;
  if (grid_h % sh.merge || grid_w % sh.merge || (frames != 1 && !(frames == 2 && sh.video_token != kNoToken)))
    return 0;
  return (uint64_t)(grid_h / sh.merge) * (grid_w / sh.merge);
}

// Prompt length includes any row terminators, which keep their ordinary token embeddings.
inline uint64_t image_span(const ImageShape &sh, uint32_t frames, uint32_t grid_h, uint32_t grid_w) {
  const auto n = image_block_tokens(sh, frames, grid_h, grid_w);
  return n && sh.row_break != kNoToken ? n + grid_h / sh.merge : n;
}

inline int32_t image_token_at(const ImageShape &sh, uint32_t frames, uint32_t grid_h, uint32_t grid_w, uint32_t i) {
  if (sh.row_break != kNoToken) {
    const uint32_t stride = grid_w / sh.merge + 1;
    if ((i + 1) % stride == 0) return (i + 1) / stride == grid_h / sh.merge ? sh.image_end : sh.row_break;
  }
  return frames == 1 ? sh.image_token : sh.video_token;
}

// The bytes of Image::pixels for an image of that many tokens and frames.
inline uint64_t image_bytes(const ImageShape &sh, uint64_t tokens, uint32_t frames) {
  return tokens * sh.merge * sh.merge * sh.patch_bytes * frames;
}

// An image in a slot's prompt (docs/spec/MODEL_VISION.md): its block of image_span(...) tokens
// starts at prompt index first; grid_h and grid_w are its size in patches; frames is 2 for a pair of video frames.
// pixels: its patches in the encoder's order (section 2.2), each frames x patch_bytes bytes of 8-bit RGB, frame,
// channel, row, column; null when only the positions are wanted.
struct Image {
  uint32_t first = 0;
  uint32_t frames = 1, grid_h = 0, grid_w = 0;
  const uint8_t *pixels = nullptr;
};

struct StepStats {
  uint32_t misses = 0;          // routed experts the CPU computed
  uint32_t layers_missed = 0;   // layers with at least one miss
  uint32_t distinct_misses = 0;  // each CPU expert once per layer, even when several rows need it
};

struct NgramStats {
  uint64_t rows = 0;    // rows asked for
  uint64_t hits = 0;    // served by the cache
  uint64_t reads = 0;   // read from the SSD
};

// Built only for a requested change. Page tables name the new physical pages, while
// full checkpoint pointers belong to the old model until replace() publishes their copies.
namespace shared { class Drain; }

struct Migration {
  const engine_target &target;
  std::vector<Rank> ranks;
  std::vector<std::vector<uint32_t>> tables;
  std::vector<uint32_t> positions;
  std::vector<const uint8_t *> checkpoints;
  std::vector<uint8_t *> converted;
  shared::Drain &drain;

  // A VA reserved for a dynamic pool is not necessarily a mapped source.
  void require_backing(uint32_t pages) const {
    for (uint32_t i = pages; i < target.old_pages; ++i)
      if (target.page_map[i] != ENGINE_NO_PAGE)
        throw std::invalid_argument("live page outside the backed KV pool: " + std::to_string(i));
  }

  Options options(const Options &old) const {
    Options o = old;
    o.max_cards = target.cards;
    o.ranks = ranks;
    o.kv_pages = target.pages;
    o.kv_resident = target.resident;
    o.hugetlb_arena = target.arena_huge_pieces != 0;
    o.arena_huge_pieces = target.arena_huge_pieces;
    o.kv_huge_bytes = target.kv_huge_bytes;
    o.checkpoint_huge_bytes = target.checkpoint_huge_bytes;
    o.huge_fallback_bytes = target.huge_fallback_bytes;
    o.host_experts.clear();
    if (target.host) o.host_experts.assign(target.host, target.host + target.banks);
    return o;
  }
};

class Drafter;
namespace shared {
class BankLayout;
}

enum class SwapMode { adaptive, fixed, idle };

// The calls the C ABI's code makes on an open model. They run on one thread at a time: the engine thread, or a C ABI
// call's while the engine thread waits idle (docs/adr/0077-one-thread-uses-the-cards.md). "Between steps" means no
// step, prompt chunk or draft pass is running.
class Model {
 public:
  virtual ~Model() = default;

  // Drained, with the caller holding the control lock. On success return the complete new
  // execution state and pinned checkpoint buffers. On failure leave this model usable.
  virtual std::unique_ptr<Model> replace(Migration &) {
    throw std::invalid_argument("this model cannot change placement");
  }

  // Zeroes a slot's state, before a new sequence, and forgets its images.
  virtual void reset_slot(uint32_t slot) = 0;

  // The images of the prompt a slot reads, in order, their blocks apart. The pixels are read when the first prompt
  // chunk that holds part of an image's block runs, so they must live until then. Throws for an image it refuses.
  virtual void set_images(uint32_t slot, const Image *images, uint32_t n) = 0;
  // The most projected rows an image may have: 0 when the model reads no images.
  virtual uint32_t image_tokens_max() const = 0;
  virtual ImageShape image_shape() const = 0;

  // One step of n rows (1 to STEP_MAX_ROWS) of several sequences, or consecutive positions of one, in order. Returns
  // each row's largest logits, highest first. window: one run of positions a sequence, whose state waits for commit to
  // keep the run's first rows (the accepted drafts and the row before them); the rest's KV is overwritten later.
  // Prompt rows count as prompt routing. A full prompt_prefix window needs no scores; prompt_last scores its last
  // row only. Unscored rows come back empty.
  virtual std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool window = false,
                                                   StepInput input = StepInput::decode) = 0;
  // Whether step takes these rows now. A step of up to STEP_MAX_RUN rows always fits; a wider one may need more of the
  // cards' memory than the model holds for it.
  virtual bool step_fits(const StepIn *rows, uint32_t n) const {
    (void)rows;
    return n > 0 && n <= STEP_MAX_ROWS;
  }
  // Return before the cards finish; the next call on a slot's state waits for them. commit: one run, the window's
  // first n rows. commit_runs: n runs of the window, each its own sequence's.
  virtual void commit(uint32_t slot, uint32_t pos0, uint32_t n) = 0;
  virtual void commit_runs(const CommitRun *runs, uint32_t n) = 0;

  // The drafter bound to this target, borrowed for its lifetime; null without one.
  virtual Drafter *drafter() { return nullptr; }

  // One sequence's run of a prompt chunk: n tokens from position pos0; p1, p2 and p3 are the three tokens before
  // pos0, p1 the nearest (kNoToken when absent).
  struct PromptRun {
    uint32_t slot, pos0;
    const int32_t *tokens;
    uint32_t n;
    int32_t p1, p2, p3 = kNoToken;
    uint32_t draft_rows = 0;  // suffix to project into the drafter's ring during this pass
    bool writer = false;  // one decode row beside a prompt, not the last row of a prompt
  };
  // Runs of 1 to PROMPT_MAX_RUNS sequences, each of them once, in one pass, at most prompt_chunk() rows. Returns each
  // run's last token's largest logits. next: with one run, the tokens of the chunk expected to follow (next_n of them),
  // or null; the model may read ahead for them.
  virtual std::vector<std::vector<Candidate>> prompt_runs(const PromptRun *runs, uint32_t nruns,
                                                          const int32_t *next = nullptr, uint32_t next_n = 0) = 0;
  // The most rows a prompt chunk takes; 0: no prompt path, one token a step.
  virtual uint32_t prompt_chunk() const = 0;
  // The most rows a chunk may have and fetch only the uncached experts its router picks; a longer one copies every
  // uncached expert. 0 when the cards cache every expert, and every chunk is staged one way.
  virtual uint32_t fetch_rows() const = 0;
  // What a decode token is worth in prompt rows when the scheduler sizes a prompt piece beside writers.
  virtual uint32_t decode_weight() const = 0;

  // A slot's fixed state as one block: what the KV pages do not hold. Its size, and copies to and from host memory
  // (the block must be host memory every card reaches: alloc_pinned).
  virtual uint64_t slot_state_bytes() = 0;
  virtual void save_slot(uint32_t slot, uint8_t *dst) = 0;
  virtual void load_slot(uint32_t slot, const uint8_t *src) = 0;
  virtual void *alloc_pinned(size_t bytes) = 0;
  virtual void free_pinned(void *p) = 0;
  // Allocates or frees `count` checkpoint buffers of `slot_bytes` together, allowing models to back them from a
  // shared host pool instead of per-slot driver host allocations.
  virtual void alloc_checkpoints(uint32_t count, uint64_t slot_bytes, std::vector<uint8_t *> &out) {
    out.assign(count, nullptr);
    for (uint32_t i = 0; i < count; i++) out[i] = static_cast<uint8_t *>(alloc_pinned(slot_bytes));
  }
  virtual void free_checkpoints(std::vector<uint8_t *> &ptrs) {
    for (uint8_t *p : ptrs)
      if (p) free_pinned(p);
    ptrs.clear();
  }

  // Sleep (ADR-0032): sleep frees all the model holds on the cards and keeps the runtime, kernels, host buffers and
  // arena. wake loads the cards again, and throws, leaving the model asleep, when they no longer fit. Slots are empty
  // after a wake. Neither runs during a step, and while asleep no other call may run.
  virtual void sleep() = 0;
  virtual void wake() = 0;

  // The KV cache's pages (include/engine_api.h): the pool holds kv_pages() pages of KV_PAGE_CELLS cells, and a
  // slot's row of the page table has pages_per_slot() entries. set_pages maps n logical pages of a slot from first;
  // copy_cells copies the first cells cells of page from into page to. Between steps.
  // private_prefix_tail: a slot rewrites the last cell of a reused prefix, so it needs its own copy of that page even
  // when the page is full. unmap_pages tells the model that a slot's logical pages from first on are no longer mapped.
  virtual bool private_prefix_tail() const { return false; }
  virtual void unmap_pages(uint32_t, uint32_t) {}
  virtual uint32_t kv_pages() const = 0;
  virtual uint32_t pages_per_slot() const = 0;
  // Stable identifier of the card layout of saved pages and slot state. Zero for a fixed layout.
  virtual uint64_t checkpoint_layout() const { return 0; }
  virtual uint32_t page_classes() const { return info().cards ? info().cards : 1; }
  virtual void set_pages(uint32_t slot, uint32_t first, const uint32_t *pages, uint32_t n) = 0;
  virtual void copy_cells(uint32_t from, uint32_t to, uint32_t cells) = 0;
  // The pool's pages from in_use up hold nothing to read again: kv_need backs every page below in_use, and the
  // pages streamed slots read (resident) in VRAM; kv_ahead readies the next pages behind the steps; kvs_drop takes a
  // slot's first `pages` logical pages out of the resident ones. Between steps.
  virtual void kv_need(uint32_t in_use, uint32_t resident = UINT32_MAX) = 0;
  virtual void kv_ahead() = 0;
  virtual void kvs_drop(uint32_t slot, uint32_t pages) = 0;
  // The disk tier (engine_save_pages): kv_page_bytes is what one page holds on all the cards together. kv_back backs
  // pages [0, pages) in the pool without changing the streamed resident ring. read_pages copies whole pages into dst,
  // n * kv_page_bytes() bytes of host memory every card reaches (alloc_pinned), in an order write_pages reads back from
  // src for pages of the same classes (p % page_classes()), once the caller has backed them (kv_back). Between steps.
  virtual void kv_back(uint32_t pages) { (void)pages; }
  virtual uint64_t kv_page_bytes() const = 0;
  virtual void read_pages(const uint32_t *pages, uint32_t n, uint8_t *dst) = 0;
  virtual void write_pages(const uint32_t *pages, uint32_t n, const uint8_t *src) = 0;

  // With trace, one physical card's last pass by kernel, largest first. Empty without a recorded pass.
  virtual std::vector<TraceRow> prompt_trace(uint32_t) const { return {}; }
  virtual std::vector<TraceRow> step_trace(uint32_t) const { return {}; }
  virtual std::vector<TraceRow> df_trace(uint32_t) const { return {}; }

  // Prompt routing counts by checkpoint layer and expert, or empty when unavailable. Read between steps.
  virtual uint32_t routing_width() const { return 0; }  // experts per checkpoint layer
  virtual std::vector<uint32_t> routing_counts() const { return {}; }
  // Target rows in execution order, with no padding for non-routed layers. The layout lives with the model.
  virtual const shared::BankLayout *expert_banks() const { return nullptr; }
  virtual std::vector<uint32_t> bank_routing_counts() const { return routing_counts(); }

  // Adaptive swaps of the cached experts: note_prompt_routing adds the last prompt chunk's routing to the counts, or
  // with add false drops it;
  // swap_round applies the last choice and plans up to max_swaps. Returns the count applied, or nullopt if an
  // adaptive round skipped a busy exchange. Fixed rounds wait; idle rounds also leave the routing counts undecayed.
  // swaps_ready: a round would not wait for the last one's work.
  // swaps_settled: the last round chose nothing for the next. Between steps.
  virtual void note_prompt_routing(bool add) = 0;
  virtual std::optional<uint32_t> swap_round(uint32_t max_swaps, SwapMode mode) = 0;
  virtual bool swaps_ready() const = 0;
  virtual bool swaps_settled() const = 0;

  virtual const LoadInfo &info() const = 0;
  virtual const StepStats &last_stats() const = 0;
  // Experts cached per layer now, the mean over the layers, and the count the load keeps room for whatever the KV
  // pool holds. Between steps.
  virtual uint32_t experts_cached() const = 0;
  virtual uint32_t experts_floor() const = 0;
  // The n-gram table's counters; zeros without one. Between steps.
  virtual NgramStats ngram_stats() const = 0;
};

// Opens a first GGUF shard or checks a safetensors directory, index or shard. Throws for unsupported execution.
std::unique_ptr<Model> open_model(const std::string &path, const Options &opt);

}  // namespace engine

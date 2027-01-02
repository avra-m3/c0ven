// Open, sleep, wake and submit the host side of a Qwen session.
#include "models/shared/qwen-family/migration.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

#include "ggml.h"
#include "load/runs.h"
#include "models/shared/decode_exchange.h"
#include "models/shared/qwen-family/banks.h"
#include "models/shared/qwen-family/expert_budget.h"
#include "models/shared/qwen-family/token_embedding.h"
#include "quant.h"
#include "util/cache_dir.h"
#include "ze/allocation.h"

namespace engine::qwen_family {

using namespace detail;

ze_kernel_handle_t Runtime::kernel(uint32_t card, const std::string &module, const std::string &name) {
  return lib_->get(card, module, name);
}

uint32_t Runtime::ev(uint32_t layer, uint32_t which) const { return layer * (2 * page_classes_) + which; }
uint32_t Runtime::ngram_ev() const { return page_classes_ > 1 ? ev(shape_.layers, 0) : 0; }
uint32_t Runtime::idx_ev(uint32_t attn, uint32_t c) const {
  return ngram_ev() + 1 + attn * page_classes_ + c;
}
uint32_t Runtime::handoff_ev(uint32_t dev) const {
  return idx_ev(page_classes_ > 1 ? shape_.attn_layers() : 0, dev);
}
uint32_t Runtime::df_tap_ev(uint32_t k) const { return handoff_ev(0) + ncards_ + k; }

Runtime::Runtime(const std::string &path, const Options &opt)
    : opt_(opt), files_(std::make_shared<GgufModel>(path)), gguf_(*files_) {}

void Runtime::initialize(const std::string &path, const Binding &binding, Transition *tx) {
  auto t0 = std::chrono::steady_clock::now();
  if (gguf_.get_string("general.architecture") != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
  shape_ = binding.read(gguf_.metadata(), gguf_.tensors());
  image_shape_ = image_shape_of(gguf_.metadata());
  if (const auto bad = binding.check(shape_, gguf_.tensors()); !bad.empty()) {
    std::string why = bad[0];
    for (size_t i = 1; i < std::min<size_t>(bad.size(), 5); i++) why += "; " + bad[i];
    if (bad.size() > 5) why += "; and " + std::to_string(bad.size() - 5) + " more";
    throw std::runtime_error(path + ": this build cannot run a file of this shape: " + why);
  }
  default_profile_ = binding.default_profile;
  prompt_layout_ = binding.prompt;
  if (opt_.max_ctx % shape_.idx_block) throw std::runtime_error("max_ctx must be a multiple of 4");
  const bool dflash = tx ? tx->source.df_on_ : !opt_.draft_dir.empty() && shared::is_dflash_dir(opt_.draft_dir);
  if (tx) mtp_shape_ = tx->source.mtp_shape_;
  else if (!opt_.draft_dir.empty() && !dflash) mtp_shape_ = open_mtp_shape(opt_.draft_dir, shape_, gguf_, binding.module);
  banks_ = qwen_family::bank_layout(shape_, mtp_shape_);
  host_layers_ = qwen_family::bind_experts(gguf_, *banks_);
  tmax_ = std::min(opt_.prompt_chunk, opt_.max_ctx / 64 * 64);
  for (const uint32_t rows : {STEP_NARROW_ROWS, STEP_MAX_ROWS}) {
    const kernel_layout::RouteCapacity capacity{
        0, shape_.used, rows, binding.misses.used, binding.misses.embd, group_wg(rows), ExpertOutput::weighted_sum};
    for (const auto &layer : host_layers_) capacity.check(layer->bank, layer->product.spec(), tmax_);
  }
  rt_ = std::make_unique<ze::Runtime>(1, [&](uint32_t visible) {
    if (opt_.max_cards == kMaxCards && visible > kMaxCards) throw std::runtime_error(too_many_cards_error(visible));
    if (!opt_.ranks.empty() && opt_.ranks.size() > visible) throw std::invalid_argument("missing GPU");
    return std::min(opt_.max_cards, visible);
  }, opt_.devices());
  if (opt_.max_cards > kMaxCards) throw std::runtime_error(too_many_cards_error(opt_.max_cards));
  if (opt_.max_cards == kMaxCards && rt_->ncards() > kMaxCards)
    throw std::runtime_error(too_many_cards_error(rt_->ncards()));
  ncards_ = std::min(opt_.max_cards, rt_->ncards());
  if (ncards_ < 1 || ncards_ > kMaxCards)
    throw std::runtime_error("card count " + std::to_string(ncards_) + " out of range 1.." + std::to_string(kMaxCards));
  for (uint32_t c = 0; c < ncards_; c++) {
    host_poll_ = host_poll_ && rt_->cards()[c].host_flag_polling;
    copy_2d_arena_ = copy_2d_arena_ && rt_->cards()[c].copy_2d_arena;
  }
  lib_ = std::make_unique<ze::Library>(*rt_);
  layer_module_ = binding.module("", shape_.experts);
  prompt_module_ = binding.module("prompt", shape_.experts);
  df_module_ = binding.module("dflash", 0);
  vision_module_ = binding.module("vision", 0);
  // The copy engines read an anonymous arena through a userptr binding of each copy's source (ADR-0035, item 2), which
  // needs no shared system USM. Out of fault mode (ADR-0037) the cards report none: 0x0 here.
  for (uint32_t c = 0; c < ncards_ && opt_.anon_arena; c++)
    std::fprintf(stderr, "engine: %s: shared system USM capabilities 0x%x\n", rt_->cards()[c].name.c_str(),
                 rt_->cards()[c].shared_system);
  uint64_t head_draft = gguf_.tensor("output.weight").bytes;
  if (!opt_.draft_dir.empty()) head_draft += dflash ? (1536ull << 20) : (2048ull << 20);
  const bool any_no_p2p_pair = place_groups(*rt_, *lib_, shape_.layers, shape_.attn_layers(), head_draft, opt_);
  if (tx) tx->track();
  shared::bind_ranges(groups_, opt_.ranks, shape_.ff, 64, shape_.gdn_kh, shape_.vocab);
  for (const auto &g : groups_) {
    if (!g.ff_cut && !g.key_cut) continue;
    for (uint32_t l = g.l0; l < g.l1; ++l) {
      auto check = [&](const char *suffix, uint32_t cut) {
        const auto &t = gguf_.tensor(blk(l, suffix));
        if (cut % quant_block_values(t.type)) throw std::invalid_argument(t.name + ": cut splits a quantization block");
      };
      check("ffn_down_exps.weight", g.ff_cut);
      check("ffn_down_shexp.weight", g.ff_cut);
      if (!shape_.attn(l)) check("ssm_out.weight", g.key_cut * shape_.gdn_d);
    }
  }
  if (mtp_shape_) mtp_split_ = mtp_shape_->split(last_width());
  if (const auto bad = check_split(shape_, gguf_.tensors(), page_classes_, groups_); !bad.empty())
    throw std::runtime_error(path + ": this file does not split over " + std::to_string(page_classes_) + " cards: " +
                             bad[0]);
  npp_ = (opt_.max_ctx / KV_PAGE_CELLS + page_classes_ - 1) / page_classes_ * page_classes_;
  kv_pages_ = opt_.kv_pages ? (opt_.kv_pages + page_classes_ - 1) / page_classes_ * page_classes_ : opt_.slots * npp_;
  if (opt_.kv_resident) {
    const uint64_t r = (uint64_t)opt_.slots * ((opt_.kv_resident + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS);
    kv_res_ = r < kv_pages_ ? (uint32_t)r : 0;  // a pool no larger than the resident pages is not streamed
    const uint32_t run_claims = STEP_MAX_RUN * kvs_row_claims(shape_);
    if (kv_res_ && kv_res_ <= run_claims)
      throw std::runtime_error("kv_resident must leave more than " +
                               std::to_string(run_claims * KV_PAGE_CELLS / opt_.slots) + " cells a slot resident");
  }
  // Sharing moves experts in and out of the cache, so it needs the swaps, and a cache the engine sizes.
  share_ = opt_.share_kv && opt_.adapt_swaps && opt_.experts_per_layer < 0;
  blk_ = rt_->vm_block(0);
  pool_ = std::make_unique<Pool>(opt_.cpu_threads > 1 ? opt_.cpu_threads - 1 : 0, true);
  cpu_ = std::make_unique<CpuExperts>(*pool_);
  info_.loader_threads = tx ? tx->source.info_.loader_threads : loader_threads();
  host_pool_ = std::make_unique<HostPool>();
  // The table, its cache and its own host pool stay in place even when the last original device goes.
  ngram_ = tx ? tx->source.ngram_
              : std::make_shared<qwen_family::Ngram>(gguf_, 1u << 20, 128, opt_.ngram_in_ram, info_.loader_threads,
                                                     opt_.ngram_huge_bytes);
  kv_tiles_ = opt_.max_ctx ? (opt_.max_ctx + kKvTileTokens - 1) / kKvTileTokens : 0;
  info_.ngram_in_ram = ngram_->in_ram();
  info_.ngram_cache_rows = ngram_->cache_rows();
  info_.ngram_huge_bytes = ngram_->huge_bytes();
  if (!info_.ngram_in_ram) info_.ngram_read_us = tx ? tx->source.info_.ngram_read_us : ngram_->read_latency_us();
  for (uint32_t c = 0; c < ncards_; c++) info_.copy_bytes_per_s[c] = tx ? tx->copy_rate(c) : measure_copy(c);

  plan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
  std::memset(plan_, 0, sizeof(StepPlan));
  embed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
  ngram_u_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
  if (page_classes_ > 1) {
    const size_t bytes = (size_t)shape_.layers * page_classes_ * STEP_MAX_ROWS * shape_.embd * sizeof(float);
    ex1_ = static_cast<float *>(rt_->alloc_host(bytes));
    ex2_ = static_cast<float *>(rt_->alloc_host(bytes));
    icand_ = static_cast<uint32_t *>(
        rt_->alloc_host((size_t)shape_.attn_layers() * page_classes_ * STEP_MAX_ROWS * shape_.idx_cand() * 4));
  }
  job_layer_bytes_ = STEP_MAX_ROWS * binding.misses.bytes;
  const size_t job_bytes = shape_.layers * job_layer_bytes_;
  jobs_ = rt_->alloc_host(job_bytes);
  std::memset(jobs_, 0, job_bytes);
  ans_seq_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)shape_.layers * 64));
  std::memset(ans_seq_, 0, (size_t)shape_.layers * 64);
  stuck_ = static_cast<uint32_t *>(rt_->alloc_host(64));
  std::fill_n(stuck_, 1 + ncards_, 0u);
  cpu_y_ = static_cast<float *>(rt_->alloc_host((size_t)shape_.layers * STEP_MAX_ROWS * shape_.embd * 4));
  const uint32_t last_w = last_width();
  top_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
  top_val_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
  top_n_ = static_cast<uint32_t *>(rt_->alloc_host(last_w * STEP_MAX_ROWS * 4));
  if (ngroups() > 1)
    handoff_host_ =
        static_cast<float *>(rt_->alloc_host((size_t)(ngroups() - 1) * STEP_MAX_ROWS * shape_.hc_dim() * 4));
  head_plan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
  std::memset(head_plan_, 0, sizeof(StepPlan));
  head_plan_->nrows = 1;
  head_plan_->nhead = 1;
  cplan_ = static_cast<CommitPlan *>(rt_->alloc_host(sizeof(CommitPlan)));
  std::memset(cplan_, 0, sizeof(CommitPlan));
  yarn_fs_ = opt_.max_ctx > shape_.context ? (float)shape_.context / (float)opt_.max_ctx : 1.0f;
  q_yarn_range(shape_.context, shape_.rot, shape_.rope_base, &yarn_low_, &yarn_high_);
  rope_ = static_cast<SlotRope *>(rt_->alloc_host(opt_.slots * sizeof(SlotRope)));
  std::memset(rope_, 0, opt_.slots * sizeof(SlotRope));
  images_.resize(opt_.slots);
  blocks_.resize(opt_.slots);
  kvs_to_.assign(opt_.slots, 0);

  kv_margin_ = std::max<uint32_t>(2048, 2 * tmax_ / KV_PAGE_CELLS);  // two prompt chunks, or 8,192 positions
  if (tmax_) {
    if (opt_.prompt_chunk % 64) throw std::runtime_error("prompt_chunk must be a multiple of 64");
    pevents_ = std::make_unique<ze::EventPool>(*rt_, pev_base());
    pplan_ = static_cast<PromptPlan *>(rt_->alloc_host((1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan)));
    std::memset(pplan_, 0, (1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan));
    prows_ = static_cast<uint32_t *>(rt_->alloc_host(2 * 4));
    std::memset(prows_, 0, 2 * 4);
    ppos_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)PROMPT_MAX_RUNS * ppos_run() * 4));
    std::memset(ppos_, 0, (size_t)PROMPT_MAX_RUNS * ppos_run() * 4);
    pembed_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 4));
    pngram_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 4));
    pngram16_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 2));
    std::memset(pngram16_, 0, (size_t)tmax_ * shape_.embd * 2);
    if (any_no_p2p_pair) {
      pex_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)2 * page_classes_ * tmax_ * shape_.embd * 2));
      picand_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)page_classes_ * tmax_ * shape_.idx_cand() * 4));
    }
    if (ngroups() > 1)
      phandoff_host_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.hc_dim() * 4));
  }
  if (dflash) init_dflash(binding.feature, tx);
  const auto event_count = ngroups() > 1 ? df_tap_ev(dfc_.shape.layers) : handoff_ev(0);
  events_ = std::make_unique<ze::EventPool>(*rt_, event_count);
  if (mtp_shape_) {
    mplan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
    std::memset(mplan_, 0, sizeof(StepPlan));
    mrest_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
    std::memset(mrest_, 0, sizeof(StepPlan));
    membed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
    if (last_w > 1) {
      const size_t bytes = (size_t)last_w * STEP_MAX_ROWS * shape_.embd * sizeof(float);
      mex1_ = static_cast<float *>(rt_->alloc_host(bytes));
      mex2_ = static_cast<float *>(rt_->alloc_host(bytes));
    }
    mtop_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
    mtop_val_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
    mtop_n_ = static_cast<uint32_t *>(rt_->alloc_host(last_w * STEP_MAX_ROWS * 4));
    if (last_w > 1) mevents_ = std::make_unique<ze::EventPool>(*rt_, 2 * last_w);
  }
  use_.assign(banks_->experts(), 0.0f);
  if (tx) {
    const auto &t = tx->move.target;
    if (t.pages != kv_pages_ || t.classes != page_classes_ || (t.banks && t.banks != shape_.layers))
      throw std::invalid_argument("target dimensions do not match the Qwen configuration");
    for (uint32_t p : std::span(t.page_map, t.old_pages))
      if (p != ENGINE_NO_PAGE) kv_want_ = std::max(kv_want_, p + 1);
  }
  load_cards(true, tx);
  if (df_on_)
    drafter_ = std::make_unique<shared::DflashDrafter>(
        static_cast<DflashPasses &>(*this), opt_.slots, opt_.max_ctx, shape_.vocab, dfc_.targets,
        dfc_.feature, 0.5, dfc_.shape.sliding_window);
  else if (mtp_shape_)
    drafter_ = std::make_unique<shared::MtpDrafter>(static_cast<MtpPasses &>(*this), opt_.slots, opt_.max_ctx,
                                                    shape_.vocab);
  if (drafter_) std::fprintf(stderr, "engine: drafter: %s\n", df_on_ ? "dflash" : "mtp");
  info_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Runtime::record_passes() {
  for (auto &card : cards_) {
    record_steps(*card);
    if (mtp_shape_ && card->last()) {
      for (uint32_t W = 1; W <= STEP_MAX_ROWS; W *= 2) {
        record_mtp(*card, W, 0, false);
        for (uint32_t Wr = 1; Wr <= W; Wr *= 2) record_mtp(*card, W, Wr, false);
        record_mtp(*card, W, W, true);
      }
    }
    if (df_on_ && card->last())
      for (uint32_t W = 1; W <= STEP_MAX_ROWS; W *= 2) {
        record_df(*card, W, false);
        for (uint32_t Wh = 1; Wh <= W; Wh *= 2) record_df(*card, W, true, Wh);
      }
  }
  if (tmax_) {
    for (auto &card : cards_) record_prompt_copy(*card);
    // Every chunk size's lists now, so no request waits for one to be recorded. The engine reads a short prompt piece
    // as decode windows, so a chunk of several runs is seldom under 256 rows; a smaller one's lists are recorded when
    // first used.
    for (uint32_t T = 64;; T = std::min(2 * T, tmax_)) {
      for (auto &card : cards_) prompt_list(*card, T, 1);
      if (T >= 256)
        for (auto &card : cards_) prompt_list(*card, T, PROMPT_MAX_RUNS);
      if (T == tmax_) break;
    }
  }
}

// Everything on the cards, from the file: the weights, each card's share of the cached experts, the state and the
// buffers, the recorded lists, and a warm-up chunk. first: the constructor's load, which also chooses the cached
// experts and fills the arena with the others; after a sleep, the cards cache the experts they cached when they slept.
void Runtime::load_cards(bool first, Transition *tx) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!tx) reader_ = std::make_unique<DirectReader>(qwen_family::weight_files(gguf_, mtp_shape_), info_.loader_threads);
  disk_files_ = tx ? tx->source.disk_files_ : reader_->handles();
  struct Done {
    Runtime *m;
    ~Done() {
      m->unstage();
      m->reader_.reset();
    }
  } done{this};
  cards_.resize(ncards_);
  for (const Group &g : groups_) {
    for (uint32_t r = 0; r < g.w; r++) {
      const uint32_t dev = g.devs[r];
      auto card = std::make_unique<Card>();
      card->dev = dev;
      card->g = g.g;
      card->c = r;
      card->C = g.w;
      card->l0 = g.l0;
      card->l1 = g.l1;
      card->p2p = g.p2p;
      card->last_ = g.g + 1 == ngroups();
      card->up = std::make_unique<ze::List>(*rt_, dev, ze::List::immediate);
      card->page_copy = std::make_unique<ze::List>(*rt_, dev, ze::List::regular, true);
      cards_[dev] = std::move(card);
    }
  }
  ring_level_ = 0;
  std::fill(kvs_to_.begin(), kvs_to_.end(), 0);  // the ring starts empty
  // The dense graph has one lifetime. Share a virtual extent per rank rather than rounding
  // every small norm and activation to a driver allocation. Cache banks remain independent.
  rt_->begin_binding();
  for (auto &card : cards_) load_card(*card, tx);
  if (tmax_)
    for (auto &card : cards_) load_prompt(*card, tx ? tx->source.vision_ : vision_);
  if (tx)
    for (auto &card : cards_) {
      if (card->pc) tx->transfer.exchange(*card->up, card->pc->reg[1]);
      else tx->transfer.exchange(*card->up, card->xp);
    }
  load_vision(tx);
  if (mtp_shape_)
    for (auto &card : cards_)
      if (card->last()) load_mtp(*card, tx);
  if (df_on_)
    for (auto &card : cards_)
      if (card->last()) load_dflash(*card, tx);
  // Swap rounds rewrite the small routing maps independently of the weights.
  // Keep those transfers on the direct USM copy path.
  rt_->end_binding();
  load_experts(first, tx);
  init_kv_host(first);
  if (first && vision_.limit()) vision_.pack(*rt_, *host_pool_, opt_, slot_state_bytes(), tx ? &tx->source.vision_ : nullptr);
  if (tx) tx->embedding();
  else if (first) token_embedding_ = qwen_family::token_embedding(gguf_, *host_pool_, *reader_);
  ring_sync();
  init_decode_events();
  if (!tx) std::fprintf(stderr, "engine: read %.2f GB of weights with O_DIRECT in %.2f s%s\n", reader_->bytes_read() / 1e9,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               first ? ", the arena with them" : "");
  reader_.reset();
  if (first && opt_.anon_arena) {
    settle_arena();
    info_.host_read_bytes_per_s = tx ? tx->source.info_.host_read_bytes_per_s : measure_host_read();
  }
  record_passes();
  for (uint32_t s = 0; s < opt_.slots; s++) reset_slot(s);
  if (tmax_ && !tx) {
    // One chunk of the largest size, once, because a list's first run is much slower than the next ones. Varied
    // tokens, so the experts' tiles and the attention's sparse rows run as for a real prompt.
    std::vector<int32_t> warm(tmax_);
    for (uint32_t i = 0; i < tmax_; i++) warm[i] = (int32_t)((7919ull * i + 13) % 150000);
    prompt(0, 0, warm.data(), tmax_, kNoToken, kNoToken);
    reset_slot(0);
  }
  info_.cards = ncards_;
  info_.experts_per_layer = experts_cached();
  if (share_) log_share("loaded");
  info_.arena_anon = opt_.anon_arena;
  info_.arena_huge_bytes = host_pool_->mapped_bytes(HostPoolTag::arena);
  info_.kv_huge_bytes = host_pool_->payload_bytes(HostPoolTag::kv);
  info_.huge_pages_mapped_bytes = host_pool_->total_mapped_bytes() + info_.ngram_huge_bytes;
  info_.vocab = shape_.vocab;
  for (uint32_t c = 0; c < ncards_; c++) {
    info_.device_bytes[c] = rt_->device_bytes(c);
    const auto &r = *cards_[c];
    uint64_t experts = 0, host = 0;
    uint32_t cached = 0;
    for (uint32_t l = r.l0; l < r.l1; ++l) {
      const auto &hl = *host_layers_[l];
      const auto bytes = (2 * hl.gate_bytes + hl.down_bytes) * r.ff / shape_.ff;
      for (uint32_t e = 0; e < hl.bank.experts; ++e) {
        if (hl.slot_of[e] >= 0) {
          ++cached;
          experts += bytes;
        } else if (hl.arena[e]) host += bytes;
      }
    }
    info_.placement[c] = {r.g, r.c, r.l0, r.l1, r.ff0, r.ff0 + r.ff, r.kh0, r.kh0 + r.nkh,
                          r.c * r.nq, (r.c + 1) * r.nq, r.c * r.nkv, (r.c + 1) * r.nkv,
                          r.vocab0, r.vocab0 + r.vocab_n, r.p2p, cached, experts, host};
  }
  // The file's pages back to the host, but the token embedding's, which each step reads: everything else is on the
  // cards or in the arena now, and a swap reads its experts again. Otherwise the mapping holds most of the file in
  // the page cache (docs/measurements/MEASUREMENTS.md#2026-10-14-decode-stalls) on a host short of memory (MEASUREMENTS.md#the-test-machine).
  if (!tx) for (const auto &[name, t] : gguf_.tensors())
    if (name != "token_embd.weight" || t.data != token_embedding_.data) gguf_.release(t);
  // Every page of the arena mapped for the CPU before the first step, after a sleep too. The load wrote them all,
  // but the CPU's mappings may be gone, and an expert's first miss would fault
  // (docs/measurements/MEASUREMENTS.md#2026-10-15-arena-touch).
  std::vector<std::pair<const uint8_t *, uint64_t>> pieces;
  for (auto &hl : host_layers_)
    for (const uint8_t *p : hl->arena)
      if (p) pieces.push_back({p, 2 * hl->gate_bytes + hl->down_bytes});
  pool_->run(pieces.size(), [&](uint64_t i) {
    for (uint64_t o = 0; o < pieces[i].second; o += 4096) (void)*(volatile const uint8_t *)(pieces[i].first + o);
  });
}

void Runtime::sleep() {
  if (asleep_) return;
  wait_commit();
  join_round();
  settle_moves();
  finish_remap();
  discard_round();
  vision_.unbind();
  for (auto &card : cards_) {
    if (!card) continue;  // a wake may fail while creating the lists
    for (auto &[w, ts] : card->trace) rt_->free(ts);
    if (card->df)
      for (auto &[w, ts] : card->df->trace) rt_->free(ts);
    if (card->pc)
      for (auto &[t, ts] : card->pc->trace) rt_->free(ts);
  }
  cards_.clear();  // the lists and their queues
  for (uint32_t c = 0; c < ncards_; c++) {
    rt_->free_card(c);
    info_.device_bytes[c] = 0;
  }
  asleep_ = true;
}

void Runtime::wake() {
  if (!asleep_) return;
  auto t0 = std::chrono::steady_clock::now();
  try {
    load_cards(false);
  } catch (...) {
    rt_->end_binding();
    asleep_ = false;
    try {
      sleep();
    } catch (...) {
      // engine_wake retries cleanup. Preserve the load error.
    }
    throw;
  }
  asleep_ = false;
  info_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The host's free memory in blocks of 2 MiB or more, from /proc/buddyinfo: a line per zone, then the free blocks of
// each order. All the memory there could be if the file cannot be read.
static uint64_t free_huge_blocks() {
  std::ifstream f("/proc/buddyinfo");
  if (!f) return UINT64_MAX;
  uint64_t bytes = 0;
  const int huge_order = 9;
  for (std::string line; std::getline(f, line);) {
    std::istringstream words(line);
    std::string node, id, zone, name;
    words >> node >> id >> zone >> name;
    uint64_t count;
    for (int order = 0; words >> count; order++)
      if (order >= huge_order) bytes += count * (4096ull << order);
  }
  return bytes;
}

void Runtime::Unmap::operator()(void *map) const noexcept {
  if (map) munmap(map, bytes);
}

// Large pieces reduce allocation and read overhead (docs/measurements/MEASUREMENTS.md).
// Anonymous allocations use reserved huge pages first, then aligned process memory (ADR-0035).
uint8_t *Runtime::arena_piece(uint64_t need, std::optional<bool> reserve) {
  if (arena_left_ < need) {
    const bool reserved_piece = reserve.value_or(
        opt_.anon_arena && opt_.hugetlb_arena && anon_pieces_.size() < opt_.arena_huge_pieces);
    void *reserved = reserved_piece ? host_pool_->alloc_arena_piece(kArenaPiece, anon_pieces_.size()) : nullptr;
    if (reserved) {
      arena_at_ = static_cast<uint8_t *>(reserved);
      anon_pieces_.push_back({Mapping(nullptr, Unmap{0}), arena_at_, 0, false, true});
    } else if (opt_.anon_arena) {
      const uint64_t huge = 2ull << 20, bytes = kArenaPiece + huge;
      rt_->charge_host(bytes);
      void *m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (m == MAP_FAILED) throw std::runtime_error("anon_arena: mmap of a piece failed");
      Mapping mapping(m, Unmap{bytes});
      // Locked as the load fills it: a page the kernel swaps out drops the cards' userptr bindings of it, and a copy
      // that faults it back in under reclaim can fail and reset the copy engine. A memory lock too small for it
      // (Docker's default) stops the load, unless ENGINE_UNLOCKED_ARENA is set (docs/DEVELOPING.md).
      if (mlock2(m, bytes, MLOCK_ONFAULT) != 0) {
        const int e = errno;
        if (!std::getenv("ENGINE_UNLOCKED_ARENA")) {
          throw std::runtime_error(std::string("anon_arena: the arena cannot be locked in memory (mlock2: ") +
                                   std::strerror(e) +
                                   "); run the container with --ulimit memlock=-1:-1, or set ENGINE_UNLOCKED_ARENA=1 "
                                   "to load it unlocked");
        }
        if (!arena_lock_errno_) arena_lock_errno_ = e;
      }
      arena_at_ = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(m) + huge - 1) & ~(huge - 1));
      // The pieces that may take huge pages: settled at the first such piece, before any is filled.
      if (!thp_settled_) {
        const uint64_t blocks = free_huge_blocks();
        huge_pieces_ = blocks > kKeepFreeHuge ? (blocks - kKeepFreeHuge) / kArenaPiece : 0;
        thp_settled_ = true;
      }
      const bool in_huge = thp_pieces_++ < huge_pieces_;
      anon_pieces_.push_back({std::move(mapping), arena_at_, 0, in_huge, false});
      madvise(arena_at_, kArenaPiece, in_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    } else {
      arena_at_ = static_cast<uint8_t *>(rt_->alloc_host(kArenaPiece));
    }
    arena_left_ = kArenaPiece;
  }
  uint8_t *p = arena_at_;
  arena_at_ += need;
  arena_left_ -= need;
  if (opt_.anon_arena && !anon_pieces_.empty()) anon_pieces_.back().used = kArenaPiece - arena_left_;
  return p;
}

// Each huge piece's filled part in huge pages before any list binds it (record_prompt_copy). Compaction moves small
// pages, locked ones too while vm.compact_unevictable_allowed is 1, but not huge ones, and khugepaged would collapse
// the small ones later, under the bindings. Best effort: a range the kernel cannot collapse now stays in small pages.
void Runtime::settle_arena() {
  const uint64_t huge = 2ull << 20;
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t ranges = 0, collapsed = 0;
  uint64_t reserved = 0;
  for (const AnonPiece &a : anon_pieces_)
    if (a.reserved)
      reserved++;
    else
      for (uint64_t o = 0; o + huge <= a.used; o += huge, ranges++)
        if (a.in_huge && madvise(a.at + o, huge, MADV_COLLAPSE) == 0) collapsed++;
  const std::string lock = arena_lock_errno_ ? std::string("not locked (mlock2: ") + std::strerror(arena_lock_errno_) +
                                                   "), so the kernel may swap it out"
                                             : "locked in memory";
  std::fprintf(stderr,
               "engine: the arena: %llu of %llu pieces in reserved huge pages; of the rest, %llu of %llu 2 MiB ranges "
               "in huge pages, in %.2f s; %s\n",
               (unsigned long long)reserved, (unsigned long long)anon_pieces_.size(), (unsigned long long)collapsed,
               (unsigned long long)ranges,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), lock.c_str());
}

// The loader's thread count: probed on the largest shard, and kept in ENGINE_CACHE_DIR beside the draft layer's
// cache, keyed by that shard's device, inode, size and time, so a later start does not probe again. A shard too short
// to probe gives DirectReader's default, not kept. ENGINE_LOADER_THREADS sets it.
unsigned Runtime::loader_threads() {
  if (const char *e = std::getenv("ENGINE_LOADER_THREADS")) return (unsigned)std::max(1, std::atoi(e));
  const std::string shard = DirectReader::largest(gguf_.files());
  struct stat st;
  std::string cache;
  if (const char *dir = engine::cache_dir(); dir && ::stat(shard.c_str(), &st) == 0) {
    char name[96];
    std::snprintf(name, sizeof name, "/loader-%llx-%llx-%llx-%llx.txt", (unsigned long long)st.st_dev,
                  (unsigned long long)st.st_ino, (unsigned long long)st.st_size, (unsigned long long)st.st_mtime);
    cache = std::string(dir) + name;
    if (FILE *f = std::fopen(cache.c_str(), "r")) {
      unsigned n = 0;
      double rate = 0;
      const bool ok = std::fscanf(f, "%u %lf", &n, &rate) == 2 && n > 0;
      std::fclose(f);
      if (ok) {
        info_.loader_bytes_per_s = rate;
        return n;
      }
    }
  }
  double rate = 0;
  const unsigned n = DirectReader::probe_threads(shard, &rate);
  info_.loader_bytes_per_s = rate;
  if (rate == 0) {
    std::fprintf(stderr, "engine: the loader reads the model file with %u threads: %s is too short to probe\n", n,
                 shard.c_str());
    return n;
  }
  std::fprintf(stderr, "engine: the loader reads the model file at %.2f GB/s with %u threads, the fastest of 4, 8 and 16\n",
               rate / 1e9, n);
  if (!cache.empty())
    if (FILE *f = std::fopen(cache.c_str(), "w")) {
      std::fprintf(f, "%u %.0f\n", n, rate);
      std::fclose(f);
    }
  return n;
}

// One card's copy engine reading pinned host memory: 4 copies of 256 MiB into a buffer on the card, after one to warm
// up, both freed before the load sizes anything.
double Runtime::measure_copy(uint32_t card) {
  constexpr size_t kBytes = 256ull << 20;
  ze::Allocation host(*rt_, rt_->alloc_host(kBytes));
  ze::Allocation dev(*rt_, rt_->alloc_device(card, kBytes));
  std::memset(host.get(), 1, kBytes);
  ze::List l(*rt_, card, ze::List::immediate, true);
  l.copy(dev.get(), host.get(), kBytes);
  l.synchronize();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 4; i++) l.copy(dev.get(), host.get(), kBytes);
  l.synchronize();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rt_->free(dev.release());
  rt_->free(host.release());
  const double rate = 4.0 * kBytes / s;
  std::fprintf(stderr, "engine: card %u's copy engine reads pinned host memory at %.1f GB/s\n", card, rate / 1e9);
  return rate;
}

// The rate the CPU's expert workers read the arena, the bound on its misses: one pass over up to 4 GiB of its pieces by
// every worker, 4 MiB a task.
double Runtime::measure_host_read() {
  constexpr uint64_t kTask = 4ull << 20, kMost = 4ull << 30;
  std::vector<const uint64_t *> tasks;
  for (const AnonPiece &a : anon_pieces_)
    for (uint64_t o = 0; o + kTask <= a.used && tasks.size() * kTask < kMost; o += kTask)
      tasks.push_back(reinterpret_cast<const uint64_t *>(a.at + o));
  if (tasks.empty()) return 0;
  std::atomic<uint64_t> sink{0};
  const auto t0 = std::chrono::steady_clock::now();
  pool_->run(tasks.size(), [&](uint64_t i) {
    uint64_t x = 0;
    for (uint64_t w = 0; w < kTask / 8; w++) x ^= tasks[i][w];
    sink.fetch_xor(x, std::memory_order_relaxed);
  });
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double rate = (double)(tasks.size() * kTask) / s;
  std::fprintf(stderr, "engine: the CPU's %u workers read the arena at %.1f GB/s (%.2f GiB in %.3f s; %llx)\n",
               pool_->size(), rate / 1e9, tasks.size() * kTask / 1073741824.0, s, (unsigned long long)sink.load());
  return rate;
}

Runtime::~Runtime() {
  wait_commit();
  movement_.drain();
  vm_remap_.join_for_teardown();
}

// y[t] = m x[t] for the *ntok tokens of a8 activations (read when the list runs, at most W), rows of m.rows apart.
void Runtime::matvec(ze::List &list, Card &card, const Mat &m, const uint8_t *act, float *y, uint32_t W,
                   const uint32_t *ntok, ze_event_handle_t signal) {
  const uint32_t stride = (uint32_t)a8_bytes(m.K);
  if (opt_.trace)
    list.label(std::string("matvec ") + ggml_type_label(m.type) + " " + std::to_string(m.rows) + "x" + std::to_string(m.K));
  const auto layout = kernel_layout::select_quant_matvec(lib_->arch(card.dev), m.type, m.K, m.rows, W, kMvKsRows);
  auto k = kernel(card.dev, layout.module, layout.entry);
  if (layout.ksplit) {
    // Few rows: K split over sub-groups of 8 lanes per row (matvec_ks), so that the card has enough of them.
    list.launch(k, {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids, layout.ksplit},
                layout.groups_n(m.rows), 1, 1, layout.local_x, 1, 1, signal);
    return;
  }
  list.launch(k, {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids}, layout.groups_n(m.rows), 1, 1,
              layout.local_x, 1, 1, signal);
}

void Runtime::commit(uint32_t slot, uint32_t pos0, uint32_t n) {
  CommitRun run{n, pos0, slot, 0};
  commit_runs(&run, 1);
}

void Runtime::commit_runs(const CommitRun *runs, uint32_t n) {
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("commit out of range");
  for (uint32_t k = 0; k < n; k++)
    if (runs[k].slot >= opt_.slots || runs[k].n == 0 || runs[k].row0 + runs[k].n > STEP_MAX_ROWS)
      throw std::runtime_error("commit out of range");
  wait_commit();
  cplan_->nruns = n;
  std::copy(runs, runs + n, cplan_->runs);
  for (auto &card : cards_) card->commit->execute();
  commit_pending_ = true;
}

void Runtime::wait_commit() {
  if (!commit_pending_) return;
  for (auto &card : cards_) card->commit->synchronize();
  commit_pending_ = false;
}

// The final mixer and this card's share of the head (MODEL_IO.md, section 2), from the residuals in card.R: the 64
// largest logits of each of the plan's last nhead rows into the host's candidate buffers, from row 0. plan gives the
// rows.
void Runtime::record_head(ze::List &L, Card &card, const StepPlan *plan, uint32_t W) {
  const uint32_t c = card.c, dev = card.dev;
  auto common = [&](const char *name) { return kernel(dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(dev, rows_module(layer_module_, W), name); };
  const float one = 1.0f, quarter = 1.0f / (float)shape_.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1, gs = shape_.embd;
  uint16_t *no_bf16 = nullptr;
  L.launch(q4("rms_norm"), {card.R, card.out_norm, plan, card.n, no_bf16}, shape_.hc, W, 1, 256);
  {
    uint32_t post = shape_.hc_lr, lw = shape_.hc_lr + shape_.hc;
    L.launch(common("matvec_bf16_ks"), {card.out_down, shape_.hc_lr, shape_.hc_dim(), card.n, shape_.hc_dim(),
                                        &plan->nrows, card.lr, lw, mode_silu, quarter, post}, shape_.hc_lr, 1, 1, 256);
    const auto bf = kernel_layout::select_matvec_bf16(lib_->arch(dev), bf16_lanes(shape_.hc_lr));
    L.launch(common("matvec_bf16"), {card.out_up, shape_.hc_dim(), shape_.hc_lr, card.lr, lw, W, card.a,
                                     shape_.hc_dim(), zero, one, bf.lpr},
             bf.groups_n(shape_.hc_dim()), 1, 1, bf.local_x);
  }
  L.launch(q4("hc_mix"), {card.n, card.a, plan, card.x}, shape_.embd / 64, W, 1, 64);
  uint32_t units = shape_.embd / 32 * W;
  L.launch(common("quantize_a8_last"), {card.x, gs, gs, &plan->nrows, &plan->nhead, card.xa8}, (units + 3) / 4, 1, 1,
           64);
  matvec(L, card, card.head, card.xa8, card.logits, W, &plan->nhead);
  uint32_t *ti = top_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  float *tv = top_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  L.launch(common("topk_rows"), {card.logits, card.vocab_n, card.vocab_n, opt_.candidates, card.vocab0, &plan->nhead, ti,
                                 tv, top_n_ + (size_t)c * STEP_MAX_ROWS}, W, 1, 1, 1024);
}

std::vector<float> Runtime::logits(uint32_t row) {
  if (row >= STEP_MAX_ROWS) throw std::runtime_error("no such row");
  std::vector<float> v(shape_.vocab);
  for (auto &card : cards_)
    if (card->last())
      card->up->copy(v.data() + card->vocab0, card->logits + (size_t)row * card->vocab_n, (size_t)card->vocab_n * 4);
  for (auto &card : cards_)
    if (card->last()) card->up->synchronize();
  return v;
}

void Runtime::reset_slot(uint32_t slot) {
  if (slot >= opt_.slots) throw std::runtime_error("slot out of range");
  wait_commit();
  images_[slot].clear();
  blocks_[slot].clear();
  const uint32_t zero = 0;
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (L.attn) continue;
      card->up->fill(L.conv_state + slot * L.conv_stride, &zero, 4, L.conv_stride * 4);
      card->up->fill(L.S + slot * L.S_stride, &zero, 4, L.S_stride * 4);
    }
    if (card->holds(1)) card->up->fill(card->ple_hist + slot * card->ple_stride, &zero, 4, card->ple_stride * 4);
    card->up->synchronize();
  }
}

std::vector<Candidate> Runtime::step(uint32_t slot, uint32_t pos, int32_t token, int32_t p1, int32_t p2) {
  StepIn r{slot, pos, token, p1, p2};
  return std::move(step(&r, 1)[0]);
}

bool Runtime::step_fits(const StepIn *rows, uint32_t n) const {
  return step_fits_ring(rows, n, kv_res_ != 0, kvs_row_claims(shape_), ring_level_);
}

bool step_fits_ring(const StepIn *rows, uint32_t n, bool streamed, uint32_t row_claims, uint32_t ring) {
  if (n == 0 || n > STEP_MAX_ROWS) return false;
  if (!streamed || n <= STEP_MAX_RUN) return true;
  uint64_t claims = 0;
  for (uint32_t r = 0; r < n; r++) {
    bool first = true;
    for (uint32_t q = 0; q < r && first; q++) first = rows[q].slot != rows[r].slot;
    if (!first) continue;
    uint32_t k = 0, last = 0;
    for (uint32_t q = r; q < n; q++)
      if (rows[q].slot == rows[r].slot) k++, last = std::max(last, rows[q].pos);
    claims += std::min<uint64_t>((uint64_t)k * row_claims, last / KV_PAGE_CELLS + 1 + kKvsAhead);
  }
  return claims < ring;
}

void Runtime::init_decode_events() {
  decode_ = {};
  miss_events_.reset();
  if (host_poll_) return;
  for (uint32_t l = 0; l < shape_.layers; ++l)
    decode_.add(l, kv_staged_ && shape_.attn(l), share_ || !host_layers_[l]->uncached.empty(),
                group_width(layer_group_[l]));
  if (decode_.size()) miss_events_ = std::make_unique<ze::EventPool>(*rt_, decode_.size());
}

}  // namespace engine::qwen_family

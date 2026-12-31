// KV pages and expert cache slots share each card's memory (ADR-0045). Their addresses stay fixed while
// backing blocks move between them. A move waits until no command list can read the block.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "models/shared/qwen-family/expert_budget.h"
#include "models/shared/qwen-family/migration.h"
#include "models/shared/expert_movement.h"
#include "models/shared/expert_transfer.h"

namespace engine::qwen_family {

using namespace detail;

namespace {

using shared::vm_cdiv;

}  // namespace

const Runtime::Region &Runtime::kv_home(uint32_t x) const { return group_card(kv_g_[x], 0).kv[x]; }

// Region x of the KV pool on a card: addresses for the whole pool, its fixed part backed (load_cards' warm-up runs a
// prompt chunk in slot 0's first pages). share_cards backs the rest as needed. unit: bytes a page, or a local page
// of the card's own pages when div is the group's width. cap: a ring region, of that many pages in place of the
// pool's; min_units: units its fixed part holds at least.
uint8_t *Runtime::kv_region(Card &card, uint32_t x, uint64_t unit, uint32_t div, uint32_t cap, uint32_t min_units) {
  if (kv_unit_.size() <= x) {
    kv_unit_.resize(x + 1);
    kv_div_.resize(x + 1);
    kv_cap_.resize(x + 1);
    kv_ring_.resize(x + 1);
    kv_g_.resize(x + 1);
  }
  kv_unit_[x] = unit;
  kv_div_[x] = div;
  kv_cap_[x] = cap ? cap : kv_pages_;
  kv_ring_[x] = cap != 0;
  kv_g_[x] = card.g;
  if (card.kv.size() < x) card.kv.resize(x);
  if (card.kv.size() != x) throw std::logic_error("kv_region: regions out of order");
  const uint64_t whole = vm_cdiv(vm_cdiv(kv_cap_[x], div) * unit, blk_) * blk_;
  Region r;
  r.va = static_cast<uint8_t *>(rt_->vm_reserve(card.dev, whole));
  const uint64_t units = std::max<uint64_t>(tmax_ / KV_PAGE_CELLS + 1, min_units);
  r.fixed = std::min(whole, vm_cdiv(vm_cdiv(units, div) * unit, blk_) * blk_);
  rt_->vm_map(r.va, r.fixed, rt_->vm_create(card.dev, r.fixed));
  card.kv.push_back(std::move(r));
  return card.kv.back().va;
}

// The pages region x backs with its fixed part and `blocks` blocks.
uint32_t Runtime::kv_pages_of(uint32_t x, size_t blocks) const {
  return shared::vm_region_pages(kv_home(x).fixed, blk_, kv_unit_[x], kv_div_[x], kv_cap_[x], blocks);
}

// The blocks region x needs past its fixed part for the pages [0, pages).
size_t Runtime::kv_blocks_for(uint32_t x, uint32_t pages) const {
  return shared::vm_region_blocks(kv_home(x).fixed, blk_, kv_unit_[x], kv_div_[x], pages);
}

const Runtime::Card &Runtime::wider_card(uint32_t l) const {
  const auto &group = groups_[layer_group_[l]];
  const auto &a = group_card(group.g, 0);
  if (group.w < 2) return a;
  const auto &b = group_card(group.g, 1);
  return b.layers[l].slot_bytes > a.layers[l].slot_bytes ? b : a;
}

size_t Runtime::group_spare(uint32_t g) const {
  size_t s = group_card(g, 0).spare.size();
  for (uint32_t r = 1; r < group_width(g); ++r) s = std::min(s, group_card(g, r).spare.size());
  return s;
}

// The slots layer l's cache holds with its fixed part and `blocks` blocks on the wider rank.
uint32_t Runtime::cache_slots(uint32_t l, size_t blocks) const {
  const auto &card = wider_card(l);
  return shared::vm_cache_slots(card.cache[l].fixed, blk_, card.layers[l].slot_bytes, banks_->target()[l].experts,
                                blocks);
}

// The fixed part is sized independently. A movable block is lent by every rank at once;
// the common slot count is the smaller of the resulting capacities.
void Runtime::share_cards(bool first, const std::vector<uint64_t> &budget, std::vector<uint32_t> &count, Transition *tx) {
  const uint32_t ng = ngroups();
  const uint32_t nkv = (uint32_t)kv_unit_.size();
  auto staging = [&](const Card &c, uint64_t n) {
    uint64_t mx = 0;
    for (uint32_t l = c.l0; tmax_ && l < c.l1; ++l)
      mx = std::max(mx, (banks_->target()[l].experts - n) * host_layers_[l]->slices[c.stage_rank].layout.slot_bytes);
    return staging_bytes(mx, c.vc ? vision_.stage_slot() : 0);
  };
  std::vector<size_t> kv_all(ng, 0);
  for (uint32_t x = 0; x < nkv; x++) kv_all[kv_g_[x]] += kv_blocks_for(x, kv_level(x, kv_pages_, kv_res_));
  for (auto &card : cards_) {
    uint64_t &b = info_.expert_budget[card->dev];
    b = b > kv_all[card->g] * blk_ ? b - kv_all[card->g] * blk_ : 0;
  }
  auto fixed_blocks = [&](const Card &card, uint64_t n) {
    uint64_t blocks = 0;
    for (uint32_t l = card.l0; l < card.l1; l++) blocks += vm_cdiv(n * card.layers[l].slot_bytes, blk_);
    return blocks;
  };
  auto fits = [&](uint32_t g, uint64_t n) {
    for (uint32_t r = 0; r < group_width(g); ++r) {
      const auto &c = group_card(g, r);
      if ((kv_all[g] + fixed_blocks(c, n)) * blk_ + staging(c, n) > budget[c.dev]) return false;
    }
    return true;
  };
  if (first) group_floor_.assign(ng, 0);
  std::vector<int64_t> free(ng, INT64_MAX);
  for (uint32_t g = 0; g < ng; g++) {
    uint32_t n = group_floor_[g];
    if (first) {
      if (groups_[g].ff_cut) {
        // On unequal ranks staging can grow faster than the narrower bank
        // frees pages. Find the largest count that fits both ranks.
        n = shape_.experts;
        while (n && !fits(g, n)) --n;
      } else {
        while (n < shape_.experts && fits(g, n + 1)) n++;
      }
      group_floor_[g] = n;
    }
    if (n == 0 || !fits(g, n))
      throw std::runtime_error(first ? "the cards have no room for the KV pool and an expert cache"
                                     : "the cards no longer have room for the KV pool and the cache they held before the sleep");
    for (uint32_t r = 0; r < group_width(g); ++r) {
      const auto &c = group_card(g, r);
      const uint64_t blocks = (budget[c.dev] - staging(c, n)) / blk_ - fixed_blocks(c, n);
      free[g] = std::min(free[g], int64_t(blocks));
    }
  }
  nslots_cached_ = *std::min_element(group_floor_.begin(), group_floor_.end());
  auto card_blocks_for = [&](const Card &c, uint32_t l, uint64_t n) -> size_t {
    const uint64_t slot = c.layers[l].slot_bytes;
    const uint64_t fixed = vm_cdiv(group_floor_[c.g] * slot, blk_) * blk_;
    return shared::vm_cache_blocks_for(fixed, blk_, slot, uint32_t(n));
  };
  auto blocks_for = [&](uint32_t l, uint64_t n) -> size_t {
    return card_blocks_for(wider_card(l), l, n);
  };
  if (first) {
    kv_own_ = kv_pages_;
    ring_own_ = kv_res_;
    for (uint32_t x = 0; x < nkv; x++)
      (kv_ring_[x] ? ring_own_ : kv_own_) = std::min(kv_ring_[x] ? ring_own_ : kv_own_, kv_pages_of(x, 0));
    // A new placement starts with the complete live page set. Do not fill an expert cache
    // which would immediately have to evict from the original files to make room for those pages.
    kv_own_ = std::max(kv_own_, kv_want_);
  }
  std::vector<size_t> kv_now(ng, 0);
  for (uint32_t x = 0; x < nkv; x++) kv_now[kv_g_[x]] += kv_blocks_for(x, kv_level(x, kv_own_, ring_own_));
  std::vector<uint32_t> target_slots(shape_.layers, 0);
  std::vector<size_t> dyn(shape_.layers, 0);
  for (uint32_t g = 0; g < ng; g++) {
    if (first) {
      auto need = [&](uint64_t n) {
        size_t b = kv_now[g];
        for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) b += blocks_for(l, n);
        return b;
      };
      uint64_t n = group_floor_[g];
      uint64_t cap = opt_.experts_per_layer >= 0 ? std::min<uint64_t>(shape_.experts, (uint64_t)opt_.experts_per_layer)
                                                 : shape_.experts;
      while (n < cap && (int64_t)need(n + 1) <= free[g]) n++;
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) {
        target_slots[l] = uint32_t(n);
        dyn[l] = blocks_for(l, n);
      }
    } else {
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) {
        target_slots[l] = count[l];
        dyn[l] = blocks_for(l, count[l]);
      }
    }
    int64_t spare = free[g] - (int64_t)kv_now[g];
    for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) spare -= (int64_t)dyn[l];
    if (spare < 0)
      throw std::runtime_error("the cards no longer have room for the KV pool and the cache they held before the sleep");
  }
  vm_remap_.reset(0, 0);
  if (tx) {
    tx->spare.resize(ncards_);
    tx->extra.assign(ncards_, std::vector<size_t>(shape_.layers, 0));
  }
  for (auto &card : cards_) {
    const auto g = card->g;
    const size_t now = tx ? kv_now[g] : size_t(free[g]);
    if (tx) tx->spare[card->dev] = free[g] - now;
    for (size_t i = 0; i < now; ++i) card->spare.push_back(rt_->vm_create(card->dev, blk_));
    card->cache.resize(shape_.layers);
    for (uint32_t l = card->l0; l < card->l1; l++) {
      Region &r = card->cache[l];
      r.fixed = vm_cdiv(group_floor_[card->g] * card->layers[l].slot_bytes, blk_) * blk_;
      const size_t c_dyn = card_blocks_for(*card, l, target_slots[l]);
      const auto bytes = r.fixed + card_blocks_for(*card, l, banks_->target()[l].experts) * blk_;
      r.va = static_cast<uint8_t *>(rt_->vm_reserve(card->dev, bytes));
      card->layers[l].cache = r.va;
      if (tx) {
        tx->extra[card->dev][l] = c_dyn;
        tx->spare[card->dev] -= c_dyn;
      } else {
        rt_->vm_map(r.va, r.fixed, rt_->vm_create(card->dev, r.fixed));
        map_cache(*card, l, c_dyn);
      }
    }
  }
  grow_kv(kv_own_, ring_own_);
  run_vm(false);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const uint32_t s = cache_slots(l, dyn[l]);
    count[l] = first ? s : std::min(count[l], s);
  }
}

// Layer l's cache on a card at `blocks` blocks past its fixed part: blocks from the spare ones, or back to them. The
// maps are queued (run_vm).
void Runtime::map_cache(Card &card, uint32_t l, size_t blocks) {
  shared::vm_resize_region(card.cache[l], card.spare, blk_, blocks, vm_remap_, "map_cache");
}

// The pool's pages [0, pages) and the ring's [0, ring) backed on every card, from the spare blocks; the maps queued
// (run_vm). Preflights every card's spare count before mutating any region.
void Runtime::grow_kv(uint32_t pages, uint32_t ring) {
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  for (auto &card : cards_) {
    size_t need = 0;
    for (uint32_t x = 0; x < card->kv.size(); x++) {
      const Region &r = card->kv[x];
      if (!r.va) continue;
      const size_t want = kv_blocks_for(x, kv_level(x, pages, ring));
      if (r.blocks.size() < want) need += want - r.blocks.size();
    }
    if (card->spare.size() < need) throw std::logic_error("grow_kv: no spare block");
  }
  for (auto &card : cards_)
    for (uint32_t x = 0; x < card->kv.size(); x++) {
      Region &r = card->kv[x];
      if (!r.va) continue;
      const size_t want = kv_blocks_for(x, kv_level(x, pages, ring));
      if (r.blocks.size() < want) shared::vm_resize_region(r, card->spare, blk_, want, vm_remap_, "grow_kv");
    }
  own_levels();
}

// kv_own_ and ring_own_ from the blocks the regions hold.
void Runtime::own_levels() {
  kv_own_ = kv_pages_;
  ring_own_ = kv_res_;
  for (uint32_t x = 0; x < kv_unit_.size(); x++) {
    const uint32_t p = kv_pages_of(x, kv_home(x).blocks.size());
    (kv_ring_[x] ? ring_own_ : kv_own_) = std::min(kv_ring_[x] ? ring_own_ : kv_own_, p);
  }
}

// The blocks of the pool's pages from `pages` up and the ring's from `ring` up back to the spare ones: the caller has
// nothing in the pool's, and the ring is trimmed first, so no list reads them, and the unmaps run beside the steps.
// Pages that the fixed parts or the last block hold give nothing back: then nothing runs and nothing is logged.
void Runtime::shrink_kv(uint32_t pages, uint32_t ring) {
  const auto t0 = std::chrono::steady_clock::now();
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  bool gave = false;
  if (kv_res_) {
    uint32_t R = kv_res_;
    for (uint32_t x = 0; x < kv_unit_.size(); x++)
      if (kv_ring_[x]) R = std::min(R, kv_pages_of(x, kv_blocks_for(x, ring)));
    if (R < ring_level_) {
      ring_resize(R);
      gave = true;
    }
  }
  for (auto &card : cards_)
    for (uint32_t x = 0; x < card->kv.size(); x++) {
      Region &r = card->kv[x];
      if (!r.va) continue;
      const size_t want = kv_blocks_for(x, kv_level(x, pages, ring));
      if (r.blocks.size() > want)
        gave |= shared::vm_resize_region(r, card->spare, blk_, want, vm_remap_, "shrink_kv");
    }
  if (!gave) return;
  own_levels();
  run_vm(true);
  log_share("the KV gave memory back", t0);
}

// The blocks to back the pages [0, pages): the spare ones, then each next block from the layer whose experts it
// would put out are the coldest, by the routing counts, per group.
void Runtime::plan_evict(uint32_t pages, uint32_t ring, bool beside) {
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  const uint32_t ng = ngroups();
  std::vector<size_t> need(ng, 0), want(ng, 0);
  for (uint32_t x = 0; x < kv_unit_.size(); x++) {
    const size_t w = kv_blocks_for(x, kv_level(x, pages, ring)), have = kv_home(x).blocks.size();
    need[kv_g_[x]] += w > have ? w - have : 0;
  }
  bool any_evict = false;
  for (uint32_t g = 0; g < ng; g++) {
    const size_t sp = group_spare(g);
    if (need[g] > sp) {
      want[g] = need[g] - sp;
      any_evict = true;
    }
  }
  if (!any_evict) {
    grow_kv(pages, ring);
    run_vm(beside);
    return;
  }
  std::vector<shared::LayerSlots> state(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++)
    state[l] = {layer_group_[l], wider_card(l).cache[l].blocks.size(), host_layers_[l]->slot_of};
  auto choices = shared::plan_cache_eviction(
      *banks_, want, use_, state, [&](uint32_t l, size_t b) { return cache_slots(l, b); });
  for (auto &c : choices) {
    const HostLayer &hl = *host_layers_[c.layer];
    if (hl.uncached.size() + c.victims.size() > hl.pieces.size())
      throw std::logic_error("plan_evict: no staging position left");
    evict_next_.push_back({c.layer, c.take_blocks, (uint32_t)hl.uncached.size(), std::move(c.victims)});
  }
  evict_to_ = pages;
  ring_to_ = ring;
}

void Runtime::fill_evict() {
  std::vector<std::pair<const Evict *, uint32_t>> v;
  for (const Evict &ev : evict_next_)
    for (uint32_t k = 0; k < ev.victims.size(); k++) v.push_back({&ev, k});
  auto *staging = demotions(v.size());
  auto read = [&](uint64_t i) {
    const Evict &ev = *v[i].first;
    fill_piece(ev.l, ev.victims[v[i].second], host_layers_[ev.l]->pieces[ev.first + v[i].second], staging);
  };
  if (cold_) {
    for (size_t i = 0; i < v.size(); ++i) read(i);
  } else {
    swap_reader().pool().run(v.size(), read);
  }
}

// The planned eviction, its pieces filled: the experts in the slots a layer gives up move into the slots below that
// its victims or nothing hold, the victims join the staging, the blocks go to the pool. The copies and the maps are
// waited for once; then no list reads the blocks given up, and beside: they move beside the steps.
void Runtime::apply_evict(std::chrono::steady_clock::time_point t0, bool beside) {
  std::vector<size_t> keep;  // each eviction's wider-rank blocks after it
  std::vector<uint32_t> keep_slots;
  auto submit = [&] {
    for (const Evict &ev : evict_next_) {
      HostLayer &hl = *host_layers_[ev.l];
      const uint32_t g = layer_group_[ev.l], W = group_width(g);
      const size_t blocks = wider_card(ev.l).cache[ev.l].blocks.size();
      keep.push_back(blocks - ev.take);
      const uint32_t old = cache_slots(ev.l, blocks), now = cache_slots(ev.l, blocks - ev.take);
      keep_slots.push_back(now);
      const auto moves = shared::compact_evicted_slots(old, now, hl.slot_of, ev.victims);
      // The up list runs in order: each layer's maps are copied after its experts.
      for (uint32_t c = 0; c < W; c++) {
        Card &card = group_card(g, c);
        Layer &L = card.layers[ev.l];
        for (const auto &mv : moves)
          card.up->copy(L.cache + (uint64_t)mv.to * L.slot_bytes, L.cache + (uint64_t)mv.from * L.slot_bytes,
                        L.slot_bytes);
      }
      hl.prepare();
      auto &map = hl.pending;
      for (const auto &mv : moves) map.slot_of[mv.expert] = (int32_t)mv.to;
      for (uint32_t k = 0; k < ev.victims.size(); k++) {
        const uint32_t e = ev.victims[k], pos = ev.first + k;
        if (pos != map.uncached.size()) throw std::logic_error("apply_evict: staging out of step");
        uint8_t *p = map.pieces[pos];
        map.slot_of[e] = -1;
        map.stage_of[e] = (int32_t)pos;
        map.uncached.push_back(e);
        map.arena[e] = p;
        map.weights[e] = hl.view(p);
      }
      upload_maps(ev.l);
    }
  };
  movement_.publish(cards_.size(), submit, [&](size_t c) { shared::wait_expert_copy(*cards_[c]->up); }, [&] {
    for (const Evict &ev : evict_next_) host_layers_[ev.l]->publish();
  });
  for (size_t i = 0; i < evict_next_.size(); i++) {
    const uint32_t l = evict_next_[i].l, g = layer_group_[l];
    const auto &wider = wider_card(l);
    for (uint32_t c = 0; c < group_width(g); c++) {
      Card &card = group_card(g, c);
      const size_t want =
          (&card == &wider)
              ? keep[i]
              : std::min(card.cache[l].blocks.size(),
                         shared::vm_cache_blocks_for(card.cache[l].fixed, blk_, card.layers[l].slot_bytes,
                                                     keep_slots[i]));
      map_cache(card, l, want);
    }
  }
  if (!evict_next_.empty()) copies_dirty_ = true;
  evict_next_.clear();
  grow_kv(evict_to_, ring_to_);
  run_vm(beside);
  log_share("the cache gave memory to the KV", t0);
}

// Up to max experts back into the caches, the hottest left out first: into a layer's empty slots, or the slots of a
// spare block. apply_round maps the blocks and copies them in, as for swaps.
void Runtime::plan_refills(uint32_t max) {
  std::vector<size_t> spare(ngroups());
  for (uint32_t g = 0; g < ngroups(); g++) spare[g] = group_spare(g);
  std::vector<shared::LayerSlots> state(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++)
    state[l] = {layer_group_[l], wider_card(l).cache[l].blocks.size(), host_layers_[l]->slot_of,
                host_layers_[l]->uncached};
  for (const auto &r : shared::plan_cache_refills(
           *banks_, spare, use_, state, [&](uint32_t l, size_t b) { return cache_slots(l, b); }, max))
    swap_next_.push_back({r.layer, r.expert, kNoExpert, nullptr, r.slot});
}

// The staging after the chosen round: refills in descending order, then the eviction's victims.
Runtime::Staging Runtime::staging_after() const {
  Staging st = staging_now();
  auto at = [&](uint32_t l, uint32_t pos) {
    const HostLayer &hl = *host_layers_[l];
    uint8_t *p = hl.pieces[pos];
    return hl.view(p);
  };
  std::vector<std::pair<uint32_t, uint32_t>> refills;  // layer, staging position: the highest first, as apply_round
  for (const SwapPlan &w : swap_next_)
    if (w.out == kNoExpert) refills.push_back({w.l, (uint32_t)host_layers_[w.l]->stage_of[w.in]});
  std::sort(refills.begin(), refills.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
  for (auto [l, pos] : refills) {
    if (pos + 1 != st[l].size()) st[l][pos] = at(l, pos);
    st[l].pop_back();
  }
  for (const Evict &ev : evict_next_)
    for (uint32_t k = 0; k < ev.victims.size(); k++) st[ev.l].push_back(at(ev.l, ev.first + k));
  return st;
}

// After a round that changed the staging: the copy list recorded behind it in place of the one before.
void Runtime::install_copies() {
  if (next_copies_.empty()) return;
  for (size_t c = 0; copies_dirty_ && c < cards_.size(); c++)
    if (next_copies_[c]) std::swap(cards_[c]->pc->copy, next_copies_[c]);
  if (copies_dirty_) copy_count_ = next_copy_count_;
  copies_dirty_ = false;
  for (auto &list : next_copies_)
    if (list) retired_.push_back(std::move(list));
  next_copies_.clear();
}

void Runtime::kv_need(uint32_t in_use, uint32_t resident) {
  movement_.require_valid();
  if (!share_) return;
  kv_want_ = std::min(in_use, kv_pages_);
  ring_want_ = std::min(resident, kv_res_);
  auto backed = [&] { return kv_want_ <= vm_remap_.kv_mapped() && ring_want_ <= vm_remap_.ring_mapped(); };
  reap_remap();
  if (!backed()) finish_remap();
  if (!backed()) {
    join_round();
    apply_round();
    finish_remap();
  }
  if (!backed()) {
    const auto t0 = std::chrono::steady_clock::now();
    plan_evict(std::min(kv_pages_, kv_want_ + kv_margin_), std::min(kv_res_, ring_want_ + kv_margin_), false);
    if (!evict_next_.empty()) {
      try {
        fill_evict();
      } catch (...) {
        discard_round();
        throw;
      }
      apply_evict(t0, false);
    }
    if (!backed()) throw std::logic_error("kv_need: the pages are not backed");
  }
  ring_sync();
}

bool Runtime::kv_short() const {
  return kv_own_ < std::min(kv_pages_, kv_want_ + kv_margin_) ||
         ring_own_ < std::min(kv_res_, ring_want_ + kv_margin_);
}

void Runtime::kv_ahead() {
  if (!share_) return;
  reap_remap();
  ring_sync();
  if (!evict_next_.empty() || !kv_short()) return;
  join_round();
  if (!swap_next_.empty()) apply_round();
  plan_evict(std::min(kv_pages_, kv_want_ + 2 * kv_margin_), std::min(kv_res_, ring_want_ + 2 * kv_margin_), true);
  if (!evict_next_.empty()) start_round();  // the eviction only: no swaps chosen with it
}

// The ring's size on the cards follows the pages backed now.
void Runtime::ring_sync() {
  if (kv_res_ && share_) ring_resize(vm_remap_.ring_mapped());
}

uint32_t Runtime::experts_cached() const {
  uint64_t sum = 0;
  for (auto &hl : host_layers_) sum += uint32_t(hl->slot_of.size() - hl->uncached.size());
  return (uint32_t)(sum / shape_.layers);
}

// The queued maps in order, after the last batch: now, or beside the steps on their own thread. Pages leaving the
// pool are not backed from now; pages joining it once the batch ends.
void Runtime::run_vm(bool beside) {
  vm_remap_.run(
      kv_own_, ring_own_, beside,
      [this](const VmOp &op) {
        if (op.block)
          rt_->vm_map(op.va, blk_, op.block);
        else
          rt_->vm_unmap(op.va, blk_);
      },
      [](size_t n, double ms) {
        std::fprintf(stderr, "engine: %zu blocks mapped or unmapped beside the steps in %.1f ms\n", n, ms);
      });
}

void Runtime::finish_remap() { vm_remap_.finish(); }

void Runtime::reap_remap() { vm_remap_.reap(); }

// A change of the split, on stderr: t0, when given, the time it took from.
void Runtime::log_share(const char *why, std::chrono::steady_clock::time_point t0) {
  uint32_t lo = shape_.experts, hi = 0;
  uint64_t sum = 0;
  for (auto &hl : host_layers_) {
    const uint32_t n = uint32_t(hl->slot_of.size() - hl->uncached.size());
    lo = std::min(lo, n), hi = std::max(hi, n), sum += n;
  }
  char took[32] = "";
  if (t0 != std::chrono::steady_clock::time_point{})
    std::snprintf(took, sizeof took, " in %.1f ms",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  char ring[64] = "";
  if (kv_res_) std::snprintf(ring, sizeof ring, "; resident ring %u of %u pages, %u wanted", ring_own_, kv_res_, ring_want_);
  size_t spare_min = SIZE_MAX;
  for (uint32_t g = 0; g < ngroups(); g++) spare_min = std::min(spare_min, group_card(g, 0).spare.size());
  std::fprintf(stderr,
               "engine: %s%s: KV pages %u backed, %u in use%s; experts cached a layer %.1f (%u-%u, at least %u); %zu "
               "blocks spare\n",
               why, took, kv_own_, kv_want_, ring, (double)sum / shape_.layers, lo, hi, nslots_cached_, spare_min);
}

}  // namespace engine::qwen_family

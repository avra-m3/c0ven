#include "models/nemochonk/mixers.h"
#include "models/nemochonk/receive.h"
#include "models/nemochonk/rows.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/nemochonk/mqa.h"
#include "models/nemochonk/pair.h"
#include "models/shared/checkpoints.h"
#include "models/shared/kv_stream.h"
#include "models/shared/scratch_layout.h"

namespace engine::nemochonk {
namespace {

constexpr uint32_t tile = 512, gdp_tile = 1280, index_dim = 128;
constexpr size_t gdp_layers = 32;
static_assert(GDP::E == MQA::E && tile % 8 == 0 && gdp_tile % 8 == 0);

// The indexer writes one float per key and query. Keep a whole number of XMX tiles in 64 MiB.
constexpr uint32_t score_floats = (64u << 20) / sizeof(float);
constexpr uint32_t score_rows(uint32_t length) {
  return std::min(tile, score_floats / length / 16 * 16);
}
static_assert(score_rows(max_context) >= kRows && score_rows(max_context) == 16);

template <unsigned cards>
struct Recurrent {
  uint16_t history[3 * GDP::C / cards];
  float state[GDP::state_size / cards];
};
constexpr size_t checkpoint = gdp_layers * sizeof(Recurrent<1>);
static_assert(sizeof(Recurrent<1>) == 2 * sizeof(Recurrent<2>));

// Ordered commands reuse one allocation across mixers and tiles via ScratchLayout.
struct GdpScratch {
  float *channels = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *gb = nullptr, *raw = nullptr;
  uint16_t *projected = nullptr, *gated = nullptr;
  uint16_t *wy_u16 = nullptr, *wy_w16 = nullptr, *wy_u = nullptr, *wy_raw16 = nullptr, *wy_kt16 = nullptr;
  float *wy_gb = nullptr, *wy_gam = nullptr;
  uint32_t wy_chunks = 0;

  GDP::Scratch scratch() const {
    return {channels, z, a, b, channels, gb, raw, channels, projected, gated,
            wy_u16, wy_w16, wy_u, wy_raw16, wy_kt16, wy_gb, wy_gam, wy_chunks};
  }
};

template <unsigned cards>
void layout_gdp(shared::ScratchLayout &L, GdpScratch &g) {
  constexpr auto h = GDP::heads / cards, c = GDP::C / cards, v = GDP::V / cards;
  constexpr uint32_t wy_steps = gdp_tile * GDP::updates;
  constexpr uint32_t wy_chunks = (wy_steps + 63) / 64;
  constexpr uint32_t wy_nch = h * (2 * GDP::key + GDP::value);
  static_assert(c >= GDP::E);
  g.wy_chunks = wy_chunks;
  L.take(g.z, size_t(gdp_tile) * v);
  L.take(g.a, size_t(gdp_tile) * h);
  L.take(g.b, size_t(gdp_tile) * h * GDP::updates);
  L.take(g.gb, size_t(gdp_tile) * h * (1 + GDP::updates));
  L.take(g.raw, size_t(gdp_tile) * v);
  L.take(g.projected, size_t(gdp_tile) * c);
  L.take(g.gated, size_t(gdp_tile) * v);
  // The WY prompt path and the fallback/decode channel buffer are mutually exclusive.
  // Wo writes the FP32 partial into channels only after either path finishes.
  L.overlay(
      [&](auto &s) { s.take(g.channels, size_t(gdp_tile) * c); },
      [&](auto &s) {
        s.take(g.wy_u16, size_t(wy_steps) * wy_nch);
        s.take(g.wy_w16, size_t(h) * wy_steps * GDP::key);
        s.take(g.wy_u, size_t(h) * wy_steps * GDP::value);
        s.take(g.wy_raw16, size_t(wy_steps) * h * GDP::value);
        s.take(g.wy_kt16, size_t(h) * wy_chunks * GDP::key * 64);
        s.take(g.wy_gb, size_t(wy_steps) * 2 * h);
        s.take(g.wy_gam, size_t(h) * wy_chunks * 128);
      });
}

struct MqaScratch {
  uint32_t *cells = nullptr, *count = nullptr;
  uint16_t *norm = nullptr, *iq = nullptr, *ik = nullptr, *weights = nullptr;
  float *best = nullptr, *scores = nullptr;
  float *part = nullptr;
  uint16_t *query = nullptr, *key = nullptr, *value = nullptr, *qt = nullptr, *context = nullptr;

  MQA::IndexScratch index() const { return {norm, iq, ik, weights, scores, best}; }
  MQA::Scratch scratch() const { return {part, query, key, value, qt, context}; }
};

template <unsigned cards>
void layout_mqa(shared::ScratchLayout &L, MqaScratch &m, uint32_t context) {
  constexpr auto q = MQA::Q / cards;
  L.take(m.cells, size_t(tile) * MQA::budget);
  L.take(m.count, tile);
  // Index selection and merge finish before attention projects Q/K/V and attends.
  L.overlay(
      [&](auto &s) {
        s.take(m.norm, size_t(tile) * MQA::E);
        s.take(m.iq, size_t(tile) * 4 * index_dim);
        s.take(m.ik, size_t(tile) * index_dim);
        s.take(m.weights, size_t(tile) * 4);
        s.take(m.best, size_t(tile) * MQA::budget);
        s.take(m.scores, std::min<uint64_t>(uint64_t(tile) * context, score_floats));
      },
      [&](auto &s) {
        s.take(m.part, size_t(kRows) * MQA::parts / cards);
        s.take(m.query, size_t(tile) * q);
        s.take(m.key, size_t(tile) * MQA::D);
        s.take(m.value, size_t(tile) * MQA::D);
        s.take(m.qt, size_t(tile) * q);
        s.take(m.context, size_t(tile) * q);
      });
}

struct ExchangeTile {
  // Round k+1's peer signal follows consumption of round k, so k+2 may reuse its destination.
  static constexpr size_t words = std::max<size_t>(tile * MQA::budget * 2, gdp_tile * GDP::E);
  float remote[2][words];
};

struct Plans {
  PromptPlan prompt;
  uint32_t counts[gdp_tile / 8];
};

struct Allocation {
  ze::Runtime &rt;
  void *ptr;
  ~Allocation() {
    if (!ptr || ze::queue_stuck()) return;
    try {
      rt.free(ptr);
    } catch (...) {
      // A failed release must not mask the original device error during unwinding.
    }
  }
};

struct Card {
  GDP gdp;
  MQA mqa;
  size_t ngdp, nattn;
  Allocation recurrent, snapshots, attention, workspace, table, local, exchange;
  GdpScratch gdp_scratch{};
  MqaScratch mqa_scratch{};
  // Admission can reset a free slot while the engine thread computes another.
  ze::List list, admission;
  struct Layer {
    size_t gdp = gdp_layers;
    MQA::Cache kv{};
    uint16_t *index = nullptr;
    uint16_t *host_key = nullptr, *host_value = nullptr, *host_index = nullptr;
    uint16_t *keys() const { return host_key ? host_key : kv.key; }
    uint16_t *values() const { return host_value ? host_value : kv.value; }
    uint16_t *indices() const { return host_index ? host_index : index; }
    // A dense single-card VM cache has K and V but no index keys.
    bool is_mqa() const { return kv.key != nullptr; }
  };
  std::array<Layer, draft_layer + 1> layers{};

  template <unsigned cards>
  Recurrent<cards> *state(uint32_t slot) {
    return static_cast<Recurrent<cards> *>(recurrent.ptr) + slot * ngdp;
  }

  ExchangeTile *buffers() { return static_cast<ExchangeTile *>(exchange.ptr); }

  template <unsigned cards>
  static size_t scratch_bytes(uint32_t context) {
    GdpScratch g;
    MqaScratch m;
    shared::ScratchLayout L;
    L.overlay([&](auto &s) { layout_gdp<cards>(s, g); }, [&](auto &s) { layout_mqa<cards>(s, m, context); });
    return L.bytes();
  }

  std::vector<shared::VmRegion<ze_physical_mem_handle_t>> kv_regions;
  Card(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t id, uint32_t context,
       uint32_t slots, uint32_t npp, uint32_t pool, size_t layer_words, bool p2p, bool share_kv, bool verify,
       uint32_t physical, uint32_t resident, uint32_t min_pages, std::vector<shared::KvRegionSpec> *out_specs)
      : gdp{lib, weights, id},
        mqa{lib, weights, id},
        ngdp(std::count_if(weights.trunk.begin(), weights.trunk.end(),
                           [](const auto &t) { return t.first.ends_with(".attention.w_decay.weight"); })),
        nattn(std::count_if(weights.trunk.begin(), weights.trunk.end(),
                            [](const auto &t) { return t.first.ends_with(".attention.indexer.wk.weight"); })),
        recurrent{rt, !ngdp ? nullptr : rt.alloc_device(id, slots * ngdp * sizeof(Recurrent<1>) / rt.ncards())},
        snapshots{rt, !ngdp || (weights.draft_experts.empty() && !verify) ? nullptr :
                         rt.alloc_device(id, kRows * ngdp * sizeof(Recurrent<1>) / rt.ncards())},
        attention{rt, share_kv || !nattn ? nullptr : rt.alloc_device(id, nattn * layer_words * sizeof(uint16_t))},
        workspace{rt, rt.alloc_device(id, rt.ncards() == 2 ? scratch_bytes<2>(context) : scratch_bytes<1>(context))},
        table{rt, rt.alloc_device(id, sizeof(uint32_t) * npp * slots * (resident == pool ? 1 : 2))},
        local{rt, rt.ncards() == 2 ? rt.alloc_device(id, ExchangeTile::words * sizeof(float)) : nullptr},
        exchange{rt, rt.ncards() == 1 ? nullptr : p2p ? rt.alloc_usm(id, sizeof(ExchangeTile))
                                                       : rt.alloc_host(sizeof(ExchangeTile))},
        list(rt, id, ze::List::immediate),
        admission(rt, id, ze::List::immediate) {
    {
      shared::ScratchLayout L(static_cast<uint8_t *>(workspace.ptr));
      if (rt.ncards() == 2)
        L.overlay([&](auto &s) { layout_gdp<2>(s, gdp_scratch); },
                  [&](auto &s) { layout_mqa<2>(s, mqa_scratch, context); });
      else
        L.overlay([&](auto &s) { layout_gdp<1>(s, gdp_scratch); },
                  [&](auto &s) { layout_mqa<1>(s, mqa_scratch, context); });
    }
    auto *pages = static_cast<uint32_t *>(table.ptr);
    size_t ng = 0, na = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
      const auto prefix = layer_prefix(i) + "attention.";
      if (weights.trunk.contains(prefix + "w_decay.weight")) {
        if (ng == gdp_layers) throw std::invalid_argument("too many Nano GDP layers");
        layers[i].gdp = ng++;
      } else if (weights.trunk.contains(prefix + "indexer.wk.weight")) {
        if (i == draft_layer && weights.draft_experts.empty())
          throw std::invalid_argument("invalid Nano MQA schedule");
        uint16_t *key = nullptr, *value = nullptr, *idx = nullptr;
        if (share_kv) {
          const uint64_t blk = rt.vm_block(id);
          const uint64_t kv_unit = uint64_t(KV_PAGE_CELLS) * MQA::D * sizeof(uint16_t);
          const uint64_t idx_unit = uint64_t(KV_PAGE_CELLS) * index_dim * sizeof(uint16_t);
          const uint32_t ncards = rt.ncards();
          const bool use_idx = ncards == 2 || context > MQA::budget;
          auto make_region = [&](uint64_t unit, uint32_t div) -> uint16_t * {
            const uint64_t whole = shared::vm_cdiv(shared::vm_cdiv(physical, div) * unit, blk) * blk;
            const uint64_t fixed = std::min(whole, shared::vm_cdiv(shared::vm_cdiv(min_pages, div) * unit, blk) * blk);
            auto *va = static_cast<uint8_t *>(rt.vm_reserve(id, whole));
            if (fixed) rt.vm_map(va, fixed, rt.vm_create(id, fixed));
            kv_regions.push_back({va, fixed, {}});
            if (out_specs) out_specs->push_back({unit, div, physical});
            return reinterpret_cast<uint16_t *>(va);
          };
          key = make_region(kv_unit, 1);
          value = make_region(kv_unit, 1);
          if (use_idx) idx = make_region(idx_unit, ncards);
          ++na;
        } else {
          key = static_cast<uint16_t *>(attention.ptr) + na++ * layer_words;
          value = key + size_t(resident) * MQA::D;
          idx = value + size_t(resident) * MQA::D;
        }
        layers[i].kv = {key, value, pages, npp, pool};
        if (resident < pool) layers[i].kv.resident = resident;
        layers[i].index = idx;
      }
    }
    if (ng != ngdp || na != nattn)
      throw std::invalid_argument("incomplete Nano mixer schedule");
    const uint32_t zero = 0;
    if (ngdp) list.fill(recurrent.ptr, &zero, sizeof(zero), slots * ngdp * sizeof(Recurrent<1>) / rt.ncards());
    list.synchronize();
  }
};

}  // namespace

struct Mixers::Impl {
  uint32_t context, max_rows, npp, pool;
  const uint32_t mqa_tile;
  const bool p2p;
  std::vector<shared::KvRegionSpec> kv_specs;
  std::vector<uint32_t> mapped;
  std::optional<shared::KvRing> ring;
  uint32_t classes = 1, resident = 0;
  bool staged = false;
  void publish();
  void stage(uint32_t layer, uint32_t slot, uint32_t pos, uint32_t n, bool flush);
  void invalidate(std::span<const uint32_t> ids);
  std::vector<std::unique_ptr<Card>> cards;
  Allocation plans, step;
  std::unique_ptr<Pair> pair;
  std::unique_ptr<Allocation> audit;
  uint32_t *capture = nullptr;
  float *scores = nullptr;

  Impl(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t capacity, uint32_t rows,
       uint32_t slots, uint32_t pages_per_slot, uint32_t physical, bool share_kv, bool verify, uint32_t resident)
      : context(capacity),
        max_rows(rows),
        npp(pages_per_slot),
        pool(physical * KV_PAGE_CELLS),
        mqa_tile(score_rows(context)),
        p2p(rt.ncards() == 2 && lib.peer_access()),
        mapped(slots),
        plans{rt, rt.alloc_host(sizeof(Plans) * ((max_rows - 1) / mqa_tile + 1))},
        step{rt, rt.alloc_host(sizeof(StepPlan))} {
    for (uint32_t c = 0; c < rt.ncards(); ++c) {
      const size_t owned = (resident / KV_PAGE_CELLS + rt.ncards() - 1 - c) / rt.ncards();
      const size_t words = size_t(resident) * 2 * MQA::D + owned * KV_PAGE_CELLS * index_dim;
      const uint32_t min_pages = std::min(physical, std::max<uint32_t>(4u, (max_rows + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS + 1));
      cards.push_back(std::make_unique<Card>(rt, lib, weights, c, context, slots, npp, pool, words, p2p, share_kv, verify,
                                             physical, resident, min_pages, c == 0 ? &kv_specs : nullptr));
    }
    if (rt.ncards() == 2) pair = std::make_unique<Pair>(rt, lib, 2 * ((rows - 1) / mqa_tile + 1));
  }

  bool uses_index() const { return pair || context > MQA::budget; }

  uint32_t validate_decode(uint32_t n, const StepPlan &batch) const {
    if (!n || n > kRows || batch.nrows != n) throw std::invalid_argument("invalid Nano decode batch");
    if (batch.window && !cards.front()->snapshots.ptr) throw std::invalid_argument("missing Nano window storage");
    uint32_t last = 0;
    for (uint32_t r = 0; r < n; ++r) {
      const auto &row = batch.rows[r];
      if (row.pos >= context || row.pos >= mapped.at(row.slot) * KV_PAGE_CELLS)
        throw std::invalid_argument("unmapped Nano decode row");
      last = std::max(last, row.pos);
    }
    return last;
  }

  template <unsigned count>
  void run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *const *normalized,
           uint16_t *const *output, const GdpCapture *diagnostics, uint32_t slot,
           Pair *chain = nullptr, uint32_t *next_round = nullptr, const StepPlan *batch = nullptr);
  void transfer(uint32_t slot, void *dst, const void *src);
};

Mixers::Mixers(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t context, uint32_t max_rows,
               uint32_t slots, uint32_t pages, bool share_kv, bool verify,
               uint32_t resident_cells, uint32_t page_classes) {
  const uint64_t needed = (uint64_t(context) + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  const uint64_t npp = needed + (std::max(rt.ncards(), page_classes) == 2 && needed % 2);
  const uint64_t physical = pages ? pages : npp * slots;
  if (!context || context > max_context || !max_rows || !slots ||
      physical < npp || physical > UINT32_MAX / KV_PAGE_CELLS)
    throw std::invalid_argument("invalid Nano mixer capacity");
  const uint32_t classes = std::max(rt.ncards(), page_classes);
  const auto stripe = uint64_t(KV_PAGE_CELLS) * classes;
  const auto per_slot = (uint64_t(resident_cells) + stripe - 1) / stripe * classes;
  const auto resident = resident_cells ? std::min(physical, per_slot * slots) : physical;
  if (share_kv && resident < physical) throw std::invalid_argument("streamed Nano pages cannot lend VM blocks");
  impl_ = std::make_unique<Impl>(rt, lib, weights, context, max_rows, slots, uint32_t(npp), uint32_t(physical),
                                 share_kv, verify, uint32_t(resident * KV_PAGE_CELLS));
  impl_->classes = classes;
  impl_->resident = uint32_t(resident * KV_PAGE_CELLS);
  // Standalone slots start on class zero. Smaller pools require explicit scheduler mappings.
  if (physical >= npp * slots) {
    std::vector<uint32_t> ids(npp);
    for (uint32_t s = 0; s < slots; ++s) {
      std::iota(ids.begin(), ids.end(), uint32_t(npp * s));
      set_pages(s, 0, ids.data(), uint32_t(npp));
    }
  }
}

void Mixers::peer_buffers(PeerBuffers &buffers) {
  impl_->pair->begin();
  for (uint32_t c = 0; c < 2; ++c) buffers.add(c, impl_->cards[c]->exchange.ptr);
}

Mixers::~Mixers() = default;

uint64_t Mixers::host_bytes() const {
  const auto &m = *impl_;
  if (m.resident == m.pool) return 0;
  return m.cards.front()->nattn * uint64_t(m.pool) * (2 * MQA::D * m.cards.size() + index_dim) * sizeof(uint16_t);
}

bool Mixers::staged() const { return impl_->staged; }

void Mixers::init_kv_host(Backing &backing) {
  auto *slab = backing.storage.slab;
  auto &m = *impl_;
  if (!host_bytes()) return;
  const auto slots = uint32_t(m.mapped.size());
  const auto cards = m.cards.size();
  m.staged = slab != nullptr;
  m.ring.emplace(slots, m.npp, kv_pages(), m.resident / KV_PAGE_CELLS / slots, m.classes, m.staged);
  size_t plane = 0;
  auto take = [&](size_t width) -> uint16_t * {
    const auto bytes = size_t(m.pool) * width * sizeof(uint16_t);
    return reinterpret_cast<uint16_t *>(backing.storage.bind(plane++, bytes, m.plans.rt));
  };
  for (auto &c : m.cards) {
    const size_t cells = size_t(m.npp) * KV_PAGE_CELLS;
    auto *stage = backing.staging[c->list.card()];
    if (slab && !stage) throw std::logic_error("missing pinned Nano KV staging");
    for (auto &l : c->layers) {
      if (!l.is_mqa()) continue;
      l.host_key = take(MQA::D);
      l.host_value = take(MQA::D);
      l.host_index = take(index_dim / cards);
      auto &kv = l.kv;
      kv.host_key = slab ? stage : l.host_key;
      kv.host_value = slab ? stage + cells * MQA::D : l.host_value;
      kv.host_index = slab ? stage + 2 * cells * MQA::D : l.host_index;
      kv.physical = slab ? nullptr : kv.pages + size_t(slots) * m.npp;
    }
  }
  // Standalone slot mappings are installed by the constructor before host backing is bound.
  std::vector<uint32_t> ids(m.npp);
  for (uint32_t s = 0; s < slots; ++s) {
    if (!m.mapped[s]) continue;
    std::iota(ids.begin(), ids.end(), s * m.npp);
    set_pages(s, 0, ids.data(), m.mapped[s]);
  }
}

void Mixers::Impl::publish() {
  if (!ring) return;
  const auto changes = ring->changes();
  if (changes.empty()) return;
  for (auto &c : cards) {
    for (auto [slot, first, count] : changes) {
      auto *dest = static_cast<uint32_t *>(c->table.ptr) + size_t(slot) * npp + first;
      c->list.copy(dest, ring->table(slot) + first, count * sizeof(uint32_t));
    }
    c->list.synchronize();
  }
}

void Mixers::Impl::invalidate(std::span<const uint32_t> ids) {
  if (!ring) return;
  ring->invalidate(ids);
  publish();
}

void Mixers::kvs_claim(uint32_t slot, uint32_t pos, uint32_t tokens) {
  auto &m = *impl_;
  if (!m.ring) return;
  if (uint64_t(pos) + tokens > uint64_t(m.mapped.at(slot)) * KV_PAGE_CELLS)
    throw std::invalid_argument("unmapped streamed Nano KV write");
  // Only a write into an already partially filled page needs a read before it can enter the ring.
  for (auto [page, dest] : m.ring->kvs_claim(slot, pos, tokens)) {
    for (auto &c : m.cards) {
      auto fetch = [&](uint16_t *gpu, const uint16_t *host, uint16_t *scratch, size_t width, size_t div) {
        const size_t words = KV_PAGE_CELLS * width;
        const auto *src = host + page / div * words;
        if (m.staged) {
          std::memcpy(scratch, src, words * sizeof(uint16_t));
          src = scratch;
        }
        c->list.copy(gpu + dest / div * words, src, words * sizeof(uint16_t));
      };
      for (auto &l : c->layers) {
        if (!l.is_mqa()) continue;
        fetch(l.kv.key, l.host_key, l.kv.host_key, MQA::D, 1);
        fetch(l.kv.value, l.host_value, l.kv.host_value, MQA::D, 1);
        if (m.uses_index() && page % m.cards.size() == c->list.card())
          fetch(l.index, l.host_index, l.kv.host_index, index_dim, m.cards.size());
        if (m.staged) c->list.synchronize();  // staging is shared by the layers
      }
    }
  }
  m.publish();
}

void Mixers::kvs_drop(uint32_t slot, uint32_t pages) {
  if (!impl_->ring) return;
  impl_->ring->kvs_drop(slot, pages);
  impl_->publish();
}

// A single pinned layer serves all slots and groups. Never pass a HugeTLB address to the driver.
void Mixers::Impl::stage(uint32_t layer, uint32_t slot, uint32_t pos, uint32_t n, bool flush) {
  if (!staged) return;
  const auto begin = flush ? pos : 0;
  const auto end = flush ? pos + n : pos;
  for (auto &c : cards) {
    const auto &l = c->layers[layer];
    for (auto p = begin / KV_PAGE_CELLS; p * KV_PAGE_CELLS < end; ++p) {
      if (!flush && ring->hot(slot, p)) continue;
      const auto id = ring->physical(slot, p);
      const auto first = std::max(begin, p * KV_PAGE_CELLS);
      const auto last = std::min(end, (p + 1) * KV_PAGE_CELLS);
      auto transfer = [&](uint16_t *host, uint16_t *pinned, size_t width, size_t div) {
        auto *logical = pinned + kv_cell(p / div, first) * width;
        const size_t row = width * sizeof(uint16_t);
        if (flush)
          shared::flush_dec_kv(host, id / div, first, logical, row, last - first);
        else
          std::memcpy(logical, host + kv_cell(id / div, first) * width, (last - first) * row);
      };
      transfer(l.host_key, l.kv.host_key, MQA::D, 1);
      transfer(l.host_value, l.kv.host_value, MQA::D, 1);
      if (uses_index() && id % cards.size() == c->list.card())
        transfer(l.host_index, l.kv.host_index, index_dim, cards.size());
    }
  }
}

size_t Mixers::checkpoint_bytes() const { return impl_->cards.front()->ngdp * sizeof(Recurrent<1>); }

Mixers::StateHash Mixers::state_hash(uint32_t slot, uint32_t tokens, std::vector<uint8_t> *valid, bool draft) {
  auto &m = *impl_;
  const uint32_t count = (tokens + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  if (tokens > m.context || count > m.mapped.at(slot)) throw std::runtime_error("unmapped Nano audit prefix");
  auto &rt = m.plans.rt;
  if (!m.audit) m.audit = std::make_unique<Allocation>(rt, rt.alloc_host(checkpoint));
  auto *buffer = static_cast<char *>(m.audit->ptr);
  // GDP and each page plane are whole 64-bit words. Rotate so repeated
  // changes to sign bits in different words do not simply cancel.
  static_assert(checkpoint % 8 == 0 && (MQA::D * 2) % 8 == 0 && (index_dim * 2) % 8 == 0);
  auto mix = [](uint64_t &hash, uint64_t word) { hash = std::rotl((hash ^ word) * 1099511628211ull, 23); };
  auto fold = [&](uint64_t &hash, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 8) {
      uint64_t word;
      std::memcpy(&word, buffer + i, sizeof(word));
      mix(hash, word);
    }
  };
  constexpr uint64_t seed = 14695981039346656037ull;
  StateHash result{seed, seed, 0};
  if (valid) valid->clear();
  save(slot, buffer);
  fold(result.gdp, checkpoint_bytes());
  if (!count) return result;
  for (auto &card : m.cards) {
    auto &list = card->list;
    std::vector<uint32_t> pages(count), owned;
    if (m.ring) {
      for (uint32_t p = 0; p < count; ++p) pages[p] = m.ring->physical(slot, p);
    } else {
      list.copy(pages.data(), static_cast<uint32_t *>(card->table.ptr) + size_t(slot) * m.npp, count * sizeof(uint32_t));
      list.synchronize();
    }
    for (uint32_t i = 0; i < count; ++i) {
      const auto page = pages[i];
      if (page >= kv_pages() || page % rt.ncards() != i % rt.ncards())
        throw std::runtime_error("invalid Nano audit page ID");
      mix(result.pages, page);
      if (page % rt.ncards() == list.card()) owned.push_back(page / rt.ncards());
    }

    // Reuse the GDP buffer even for long contexts. Copy contiguous physical pages together.
    size_t used = 0;
    auto flush = [&] {
      if (!used) return;
      list.synchronize();
      if (valid) valid->insert(valid->end(), buffer, buffer + used);
      fold(result.pages, used);
      result.page_bytes += used;
      used = 0;
    };
    auto plane = [&](const uint16_t *base, size_t width, const std::vector<uint32_t> &ids, bool tail) {
      const size_t stride = KV_PAGE_CELLS * width * sizeof(uint16_t);
      for (size_t i = 0; i < ids.size();) {
        size_t end = i + 1;
        while (end < ids.size() && ids[end] == ids[end - 1] + 1 &&
               (end - i + 1) * stride <= checkpoint) ++end;
        size_t bytes = (end - i) * stride;
        if (valid && tail && end == ids.size()) bytes -= (count * KV_PAGE_CELLS - tokens) * width * sizeof(uint16_t);
        if (used + bytes > checkpoint) flush();
        auto *src = reinterpret_cast<const char *>(base) + size_t(ids[i]) * stride;
        if (m.ring) std::memcpy(buffer + used, src, bytes);
        else list.copy(buffer + used, src, bytes);
        used += bytes;
        i = end;
      }
    };
    for (const auto &layer : card->layers) {
      if (!layer.is_mqa()) continue;
      if (valid && (&layer == &card->layers[draft_layer]) != draft) continue;
      plane(layer.keys(), MQA::D, pages, true);
      plane(layer.values(), MQA::D, pages, true);
      if (m.uses_index()) plane(layer.indices(), index_dim, owned, pages.back() % rt.ncards() == list.card());
    }
    flush();
  }
  return result;
}

uint32_t Mixers::kv_pages() const { return impl_->pool / KV_PAGE_CELLS; }
uint32_t Mixers::pages_per_slot() const { return impl_->npp; }

void Mixers::reset(uint32_t slot) {
  if (slot >= impl_->mapped.size()) throw std::invalid_argument("invalid Nano slot");
  const uint32_t zero = 0;
  const size_t bytes = checkpoint_bytes() / impl_->cards.size();
  if (!bytes) return;
  for (auto &c : impl_->cards)
    c->admission.fill(static_cast<char *>(c->recurrent.ptr) + slot * bytes, &zero, sizeof(zero), bytes);
  for (auto &c : impl_->cards) c->admission.synchronize();
}

void Mixers::Impl::transfer(uint32_t slot, void *dst, const void *src) {
  if (slot >= mapped.size()) throw std::invalid_argument("invalid Nano slot");
  const auto layers = cards.front()->ngdp;
  if (!layers) return;
  if (!pair) {
    auto &card = *cards.front();
    if (dst)
      card.list.copy(dst, card.state<1>(slot), layers * sizeof(Recurrent<1>));
    else
      card.list.copy(card.state<1>(slot), src, layers * sizeof(Recurrent<1>));
    card.list.synchronize();
    return;
  }
  // Each history row splits Q, K and V independently. Copy one field across all layers at once.
  for (auto &card : cards) {
    auto *device = reinterpret_cast<char *>(card->state<2>(slot));
    constexpr size_t full = sizeof(Recurrent<1>), local = sizeof(Recurrent<2>);
    size_t offset = 0;
    auto field = [&](size_t width) {
      const size_t host = 2 * offset + card->list.card() * width;
      if (dst)
        card->list.copy_rows(static_cast<char *>(dst) + host, full, device + offset, local, width, layers);
      else
        card->list.copy_rows(device + offset, local, static_cast<const char *>(src) + host, full, width, layers);
      offset += width;
    };
    for (int row = 0; row < 3; ++row) {
      field(GDP::Q / 2 * sizeof(uint16_t));
      field(GDP::updates * GDP::Q / 2 * sizeof(uint16_t));
      field(GDP::updates * GDP::V / 2 * sizeof(uint16_t));
    }
    field(GDP::state_size / 2 * sizeof(float));
  }
  for (auto &card : cards) card->list.synchronize();
}

void Mixers::save(uint32_t slot, void *dst) {
  if (!dst) throw std::invalid_argument("missing Nano checkpoint destination");
  impl_->transfer(slot, dst, nullptr);
}

void Mixers::load(uint32_t slot, const void *src) {
  if (!src) throw std::invalid_argument("missing Nano checkpoint source");
  impl_->transfer(slot, nullptr, src);
}

void Mixers::save_verification_row(uint32_t slot, uint32_t row) {
  if (!checkpoint_bytes()) return;
  if (!impl_->cards.front()->snapshots.ptr || row >= kRows || slot >= impl_->mapped.size())
    throw std::invalid_argument("invalid serial Nano verification");
  const size_t stride = checkpoint_bytes() / impl_->cards.size();
  for (auto &c : impl_->cards) {
    auto *rows = static_cast<uint8_t *>(c->snapshots.ptr);
    auto *states = static_cast<uint8_t *>(c->recurrent.ptr);
    c->list.copy(rows + row * stride, states + slot * stride, stride);
  }
  for (auto &c : impl_->cards) c->list.synchronize();
}

void Mixers::commit_runs(const CommitPlan &plan) {
  const size_t stride = checkpoint_bytes() / impl_->cards.size();
  if (!stride) return;
  // Row-major checkpoints keep all layers of the chosen prefix in one device copy.
  for (auto &card : impl_->cards) {
    auto *rows = static_cast<uint8_t *>(card->snapshots.ptr);
    auto *states = static_cast<uint8_t *>(card->recurrent.ptr);
    for (uint32_t i = 0; i < plan.nruns; ++i) {
      const auto &r = plan.runs[i];
      card->list.copy(states + r.slot * stride, rows + (r.row0 + r.n - 1) * stride, stride);
    }
  }
  for (auto &card : impl_->cards) card->list.synchronize();
}

void Mixers::set_pages(uint32_t slot, uint32_t first, const uint32_t *pages, uint32_t n) {
  auto &m = *impl_;
  auto &mapped = m.mapped.at(slot);
  if (first > mapped || n > m.npp - first || (n && !pages)) throw std::invalid_argument("invalid Nano page range");
  if (!n) return;
  const shared::PageTableLayout layout{uint32_t(m.mapped.size()), m.npp, kv_pages(), m.classes};
  shared::validate_page_table_write(layout, slot, first, std::span(pages, n));
  if (m.ring) m.ring->map(slot, first, std::span(pages, n));
  if (!m.staged) {
    const size_t row = slot + (m.ring ? m.mapped.size() : 0);
    for (auto &c : m.cards)
      c->list.copy(static_cast<uint32_t *>(c->table.ptr) + row * m.npp + first, pages, n * sizeof(uint32_t));
    for (auto &c : m.cards) c->list.synchronize();
  }
  m.publish();
  mapped = std::max(mapped, first + n);
}

void Mixers::unmap_pages(uint32_t slot, uint32_t first) {
  auto &mapped = impl_->mapped.at(slot);
  mapped = std::min(mapped, first);
}

void Mixers::copy_page(uint32_t dst, uint32_t src, uint32_t cells) {
  auto &m = *impl_;
  if (dst >= kv_pages() || src >= kv_pages() || cells > KV_PAGE_CELLS || dst % m.classes != src % m.classes)
    throw std::invalid_argument("invalid Nano page copy");
  if (!cells || dst == src) return;
  m.invalidate(std::span(&dst, 1));
  const auto count = m.cards.size();
  for (auto &c : m.cards) {
    auto copy = [&](uint16_t *p, size_t width, size_t div) {
      const auto stride = width * KV_PAGE_CELLS;
      auto *to = p + dst / div * stride;
      auto *from = p + src / div * stride;
      if (m.ring) std::memcpy(to, from, cells * width * sizeof(uint16_t));
      else c->list.copy(to, from, cells * width * sizeof(uint16_t));
    };
    for (const auto &layer : c->layers) {
      if (!layer.is_mqa()) continue;
      copy(layer.keys(), MQA::D, 1);
      copy(layer.values(), MQA::D, 1);
      if (m.uses_index() && src % count == c->list.card()) copy(layer.indices(), index_dim, count);
    }
  }
  for (auto &c : m.cards) c->list.synchronize();
}

uint64_t Mixers::kv_page_bytes() const {
  const auto &m = *impl_;
  const uint64_t kv = 2ull * KV_PAGE_CELLS * MQA::D * sizeof(uint16_t);
  const uint64_t idx = m.uses_index() ? uint64_t(KV_PAGE_CELLS) * index_dim * sizeof(uint16_t) : 0;
  uint64_t layers = 0;
  for (const auto &layer : m.cards.front()->layers)
    if (layer.is_mqa()) ++layers;
  return layers * (kv + idx);
}

void Mixers::read_pages(const uint32_t *pages, uint32_t n, uint8_t *dst) {
  auto &m = *impl_;
  shared::validate_page_ids(pages, n, kv_pages());
  if (!n) return;
  if (!dst) throw std::invalid_argument("missing Nano KV read destination");
  const size_t kv_stride = size_t(KV_PAGE_CELLS) * MQA::D * sizeof(uint16_t);
  const size_t idx_stride = size_t(KV_PAGE_CELLS) * index_dim * sizeof(uint16_t);
  const bool use_idx = m.uses_index();
  const size_t ncards = m.cards.size();
  uint8_t *out = dst;
  auto copy = [&](Card &c, const uint16_t *from, size_t page, size_t bytes) {
    auto *input = reinterpret_cast<const uint8_t *>(from) + page * bytes;
    if (m.ring) std::memcpy(out, input, bytes);
    else c.list.copy(out, input, bytes);
    out += bytes;
  };
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t p = pages[i];
    const size_t owner = p % ncards;
    const size_t local = p / ncards;
    for (size_t li = 0; li < m.cards.front()->layers.size(); ++li) {
      const auto &l0 = m.cards.front()->layers[li];
      if (!l0.is_mqa()) continue;
      // K and V are replicated across cards; read once from card 0.
      copy(*m.cards.front(), l0.keys(), p, kv_stride);
      copy(*m.cards.front(), l0.values(), p, kv_stride);
      if (use_idx) {
        auto &oc = *m.cards[owner];
        copy(oc, oc.layers[li].indices(), local, idx_stride);
      }
    }
  }
  for (auto &c : m.cards) c->list.synchronize();
}

void Mixers::write_pages(const uint32_t *pages, uint32_t n, const uint8_t *src) {
  auto &m = *impl_;
  shared::validate_page_ids(pages, n, kv_pages());
  if (!n) return;
  if (!src) throw std::invalid_argument("missing Nano KV write source");
  const size_t kv_stride = size_t(KV_PAGE_CELLS) * MQA::D * sizeof(uint16_t);
  const size_t idx_stride = size_t(KV_PAGE_CELLS) * index_dim * sizeof(uint16_t);
  const bool use_idx = m.uses_index();
  const size_t ncards = m.cards.size();
  m.invalidate(std::span(pages, n));
  const uint8_t *in = src;
  auto copy = [&](Card &c, uint16_t *to, size_t page, size_t bytes) {
    auto *output = reinterpret_cast<uint8_t *>(to) + page * bytes;
    if (m.ring) std::memcpy(output, in, bytes);
    else c.list.copy(output, in, bytes);
  };
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t p = pages[i];
    const size_t owner = p % ncards;
    const size_t local = p / ncards;
    for (size_t li = 0; li < m.cards.front()->layers.size(); ++li) {
      if (!m.cards.front()->layers[li].is_mqa()) continue;
      for (auto &c : m.cards)
        copy(*c, c->layers[li].keys(), p, kv_stride);
      in += kv_stride;
      for (auto &c : m.cards)
        copy(*c, c->layers[li].values(), p, kv_stride);
      in += kv_stride;
      if (use_idx) {
        auto &oc = *m.cards[owner];
        copy(oc, oc.layers[li].indices(), local, idx_stride);
        in += idx_stride;
      }
    }
  }
  for (auto &c : m.cards) c->list.synchronize();
}

void Mixers::capture_cells(uint32_t *host_cells, float *host_scores) {
  impl_->capture = host_cells;
  impl_->scores = host_scores;
}

void Mixers::run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized,
                 uint16_t *output, const GdpCapture *capture, uint32_t slot, const StepPlan *batch) {
  impl_->run<1>(schedule_index, pos, n, prompt, &normalized, &output, capture, slot, nullptr, nullptr, batch);
}

void Mixers::store_history(uint32_t slot, uint32_t pos, uint32_t n, const uint16_t *first, const uint16_t *second) {
  auto &m = *impl_;
  if (!m.cards.front()->layers[draft_layer].is_mqa() || !n || n > m.max_rows ||
      pos > m.context || n > m.context - pos || pos + n > m.mapped.at(slot) * KV_PAGE_CELLS)
    throw std::invalid_argument("invalid Nano draft span");
  auto *plan = static_cast<Plans *>(m.plans.ptr);
  if (!m.pair) {
    auto &card = *m.cards.front();
    const auto &layer = card.layers[draft_layer];
    auto kv = layer.kv;
    kv.rebase(slot);
    auto *s = &card.mqa_scratch;
    for (uint32_t r = 0; r < n; r += tile, ++plan) {
      const auto rows = std::min(tile, n - r);
      plan->prompt = {rows, pos + r, 0, 0};
      for (uint32_t j = 0; j < rows; j += 8) plan->counts[j / 8] = std::min(8u, rows - j);
      const auto *input = first + size_t(r) * MQA::E;
      if (m.uses_index())
        card.mqa.store_index(card.list, draft_layer, rows, plan->counts, pos + r, 0, input, kv, layer.index,
                             s->index(), nullptr, &plan->prompt.n);
      card.mqa.store(card.list, draft_layer, rows, plan->counts, &plan->prompt, nullptr, input, kv, s->scratch());
    }
    card.list.synchronize();
    return m.stage(draft_layer, slot, pos, n, true);
  }
  m.pair->begin();
  for (uint32_t r = 0; r < n; r += tile, ++plan) {
    const auto rows = std::min(tile, n - r);
    plan->prompt = {rows, pos + r, 0, 0};
    for (uint32_t j = 0; j < rows; j += 8) plan->counts[j / 8] = std::min(8u, rows - j);
    for (uint32_t c = 0; c < 2; ++c) {
      auto &card = *m.cards[c];
      const auto &layer = card.layers[draft_layer];
      auto kv = layer.kv;
      kv.rebase(slot);
      auto *s = &card.mqa_scratch;
      auto &list = m.pair->list(c);
      const auto *input = (c ? second : first) + size_t(r) * MQA::E;
      card.mqa.store_index(list, draft_layer, rows, plan->counts, pos + r, 0, input, kv, layer.index,
                           s->index(), nullptr, &plan->prompt.n);
      card.mqa.store(list, draft_layer, rows, plan->counts, &plan->prompt, nullptr, input, kv, s->scratch());
    }
  }
  m.pair->run();
  m.stage(draft_layer, slot, pos, n, true);
}

void Mixers::store_history_batch(const StepPlan &batch, const uint16_t *first, const uint16_t *second) {
  auto &m = *impl_;
  if (m.staged && batch.nrows && batch.nrows <= kRows) {
    for (uint32_t r = 0; r < batch.nrows; ++r)
      store_history(batch.rows[r].slot, batch.rows[r].pos, 1, first + r * MQA::E, m.pair ? second + r * MQA::E : nullptr);
    return;
  }
  if (!m.cards.front()->layers[draft_layer].is_mqa() || !batch.nrows || batch.nrows > kRows)
    throw std::invalid_argument("invalid Nano draft batch span");
  for (uint32_t i = 0; i < batch.nrows; ++i) {
    const auto &row = batch.rows[i];
    if (row.pos >= m.context || row.pos + 1 > m.mapped.at(row.slot) * KV_PAGE_CELLS)
      throw std::invalid_argument("invalid Nano draft batch position");
  }
  auto *decode = static_cast<StepPlan *>(m.step.ptr);
  *decode = batch;
  auto *plan = static_cast<Plans *>(m.plans.ptr);
  plan->counts[0] = batch.nrows;
  if (m.pair) m.pair->begin();
  for (uint32_t c = 0; c < m.cards.size(); ++c) {
    auto &card = *m.cards[c];
    const auto &layer = card.layers[draft_layer];
    auto *s = &card.mqa_scratch;
    auto &list = m.pair ? m.pair->list(c) : card.list;
    const auto *input = c ? second : first;
    if (m.uses_index())
      card.mqa.store_index(list, draft_layer, batch.nrows, plan->counts, 0, 0, input, layer.kv, layer.index,
                           s->index(), decode);
    card.mqa.store(list, draft_layer, batch.nrows, plan->counts, nullptr, decode, input, layer.kv, s->scratch());
  }
  if (m.pair) m.pair->run();
  else m.cards.front()->list.synchronize();
}

void Mixers::run_pair(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized0,
                      const uint16_t *normalized1, uint16_t *output0, uint16_t *output1, uint32_t slot,
                      Pair *chain, uint32_t *next_round, const StepPlan *batch) {
  if (chain && (prompt || !next_round)) throw std::invalid_argument("invalid Nano mixer chain");
  const uint16_t *inputs[]{normalized0, normalized1};
  uint16_t *outputs[]{output0, output1};
  impl_->run<2>(schedule_index, pos, n, prompt, inputs, outputs, nullptr, slot, chain, next_round, batch);
}

void Mixers::prepare_decode(uint32_t rows, const StepPlan &batch) {
  auto &m = *impl_;
  m.validate_decode(rows, batch);
  auto *decode = static_cast<StepPlan *>(m.step.ptr);
  *decode = batch;
  auto *plan = static_cast<Plans *>(m.plans.ptr);
  plan->counts[0] = rows;
}

const std::vector<shared::KvRegionSpec> &Mixers::vm_kv_specs() const { return impl_->kv_specs; }
const std::vector<shared::VmRegion<ze_physical_mem_handle_t>> &Mixers::vm_kv_regions(uint32_t card) const {
  return impl_->cards.at(card)->kv_regions;
}

template <unsigned count>
void Mixers::Impl::run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt,
                       const uint16_t *const *normalized, uint16_t *const *output, const GdpCapture *diagnostics,
                       uint32_t slot, Pair *chain, uint32_t *next_round, const StepPlan *batch) {
  if (count != cards.size() || !n || n > max_rows || schedule_index >= cards.front()->layers.size())
    throw std::invalid_argument("invalid Nano mixer run");
  if (batch) {
    if (prompt) throw std::invalid_argument("invalid Nano decode batch");
    pos = std::max(pos, validate_decode(n, *batch));
  } else if (n > context || pos > context - n || (!prompt && n != 1) || pos + n > mapped.at(slot) * KV_PAGE_CELLS) {
    throw std::invalid_argument("invalid Nano mixer span");
  }
  for (uint32_t c = 0; c < count; ++c)
    if (!normalized[c] || !output[c]) throw std::invalid_argument("missing Nano mixer buffer");
  const auto &first = cards.front()->layers[schedule_index];
  if (first.gdp == gdp_layers && !first.is_mqa()) throw std::invalid_argument("expected a Nano mixer schedule index");
  // A writer packed beside a prompt needs decode's attention sum order (ADR-0016).
  if (first.is_mqa() && n == 1) prompt = false;
  if (first.is_mqa() && staged) {
    if (batch || chain) throw std::logic_error("staged Nano KV must run a contiguous slot");
    stage(schedule_index, slot, pos, n, false);
  }
  if (diagnostics && (first.is_mqa() || !diagnostics->projected || !diagnostics->gated))
    throw std::invalid_argument("invalid Nano GDP capture");
  auto *cells = first.is_mqa() ? std::exchange(capture, nullptr) : nullptr;
  auto *raw = first.is_mqa() ? std::exchange(scores, nullptr) : nullptr;
  const size_t stride = pos + (batch ? 1 : n);
  if (stride <= MQA::budget) raw = nullptr;
  std::vector<uint32_t> peer_cells(cells && pair ? size_t(n) * MQA::budget : 0);
  std::vector<uint32_t> counts_seen(cells ? size_t(n) * count : 0);
  // Odd pages never hold more than half of a prefix.
  std::vector<float> compact(raw && pair ? (stride / 2) * n : 0);
  // A batch addresses the whole pool; contiguous runs rebase their slot to zero.
  auto *decode = static_cast<StepPlan *>(step.ptr);
  *decode = {};
  decode->nrows = 1;
  decode->rows[0].pos = pos;
  if (batch) *decode = *batch;
  const auto *multi = batch ? decode : nullptr;
  // Plans live until the final fence. Only the device scratch can be overwritten between tiles.
  auto *plan = static_cast<Plans *>(plans.ptr);
  auto *commands = chain ? chain : pair.get();
  if (pair && !chain) pair->begin();
  uint32_t round = chain ? *next_round : 0;
  const uint32_t step_tile = first.is_mqa() ? score_rows(uint32_t(stride)) : gdp_tile;
  for (uint32_t r = 0; r < n; ++plan) {
    const auto rows = std::min(step_tile, n - r);
    const auto length = pos + r + (batch ? 1 : rows);
    const bool sparse = first.is_mqa() && length > MQA::budget;
    plan->prompt = {rows, pos + r, 0, 0};
    for (uint32_t j = 0; j < rows; j += 8) plan->counts[j / 8] = std::min(8u, rows - j);
    const auto *pp = prompt ? &plan->prompt : nullptr;
    const auto offset = size_t(r) * GDP::E;
    for (uint32_t c = 0; c < count; ++c) {
      auto &card = *cards[c];
      const auto &layer = card.layers[schedule_index];
      auto &list = commands ? commands->list(c) : card.list;
      const auto *input = normalized[c] + offset;
      auto *dest = pair ? nullptr : output[c] + offset;
      auto *local = card.buffers();
      auto *peer = pair ? cards[1 - c]->buffers() : nullptr;
      float *partial;
      const auto sum = round + sparse;
      bool used_y2 = false;
      if (!layer.is_mqa()) {
        auto *s = &card.gdp_scratch;
        auto *cache = card.state<count>(batch ? 0 : slot) + layer.gdp;
        GDP::Cache target{cache->history, cache->state, multi, card.ngdp * sizeof(Recurrent<count>)};
        if (batch && batch->window) {
          auto *row = static_cast<Recurrent<count> *>(card.snapshots.ptr) + layer.gdp;
          target.window_history = row->history;
          target.window_state = row->state;
        }
        auto sc = s->scratch();
        if (p2p && (!prompt || rows > 8)) {
          sc.peer_out = peer->remote[sum % 2];
          used_y2 = true;
        }
        card.gdp.record(list, schedule_index, rows, plan->counts, pp, input,
                        target, sc, dest);
        partial = s->channels;
        if (diagnostics) {
          list.copy(diagnostics->projected + size_t(r) * GDP::C, s->projected, rows * GDP::C * sizeof(uint16_t));
          list.copy(diagnostics->gated + size_t(r) * GDP::V, s->gated, rows * GDP::V * sizeof(uint16_t));
        }
      } else {
        auto kv = layer.kv;
        if (!batch) kv.rebase(slot);
        auto *s = &card.mqa_scratch;
        auto index = s->index();
        MQA::Selection selected{s->cells, s->count};
        if (pair) index.candidates = card.local.ptr;
        // Populate keys even for dense tiles if a later query can exceed the budget.
        if (!sparse && !raw) {
          if (uses_index())
            card.mqa.store_index(list, schedule_index, rows, plan->counts, pos + r, 0, input, kv, layer.index,
                                 index, multi, prompt ? &plan->prompt.n : nullptr);
          card.mqa.causal(list, pos + r, rows, selected, multi);
        } else if (uses_index()) {
          card.mqa.select(list, schedule_index, rows, plan->counts, pos + r, 0, input, kv, layer.index,
                          selected, index, multi, prompt ? &plan->prompt.n : nullptr);
        } else {
          card.mqa.causal(list, pos + r, rows, selected);
        }
        if (raw) {
          // Merge reuses the score matrix. Read the compact columns with this tile's pitch first.
          const auto pairs = length / (2 * KV_PAGE_CELLS);
          const auto even = pairs * KV_PAGE_CELLS + std::min(length % (2 * KV_PAGE_CELLS), uint32_t(KV_PAGE_CELLS));
          const size_t width = !pair ? length : c ? length - even : even;
          const auto pitch = c ? stride / 2 : stride;
          auto *target = (c ? compact.data() : raw) + r * pitch;
          if (width)
            list.copy_rows(target, pitch * sizeof(float), index.scores, length * sizeof(float),
                           width * sizeof(float), rows);
        }
        if (pair && sparse) {
          commands->exchange(c, round, peer->remote[round % 2], index.candidates, rows * MQA::budget * 2 * sizeof(float));
          card.mqa.merge(list, rows, pos + r, selected, index.candidates, local->remote[round % 2], index.scores, multi);
        }
        if (cells) {
          list.copy(counts_seen.data() + size_t(c) * n + r, s->count, rows * sizeof(uint32_t));
          list.copy((c ? peer_cells.data() : cells) + size_t(r) * MQA::budget, s->cells,
                    rows * MQA::budget * sizeof(uint32_t));
        }
        auto scratch = s->scratch();
        // The local candidate buffer dies at merge, before Wo writes its partial.
        if (pair) {
          scratch.out = static_cast<float *>(card.local.ptr);
          if (p2p && (!prompt || rows > 8)) {
            scratch.peer_out = peer->remote[sum % 2];
            used_y2 = true;
          }
        }
        card.mqa.record(list, schedule_index, rows, plan->counts, pp, prompt ? nullptr : decode, input,
                        kv, selected, scratch, dest);
        partial = scratch.out;
      }
      if (pair) {
        if (used_y2) {
          commands->reduce_y2(c, sum, partial, local->remote[sum % 2], output[c] + offset, rows * GDP::E);
        } else {
          commands->reduce(c, sum, partial, local->remote[sum % 2], peer->remote[sum % 2], output[c] + offset, rows * GDP::E);
        }
      }
    }
    round += 1 + sparse;
    r += rows;
  }
  if (chain)
    *next_round = round;
  else if (pair)
    pair->run();
  else
    cards.front()->list.synchronize();
  if (first.is_mqa() && staged) stage(schedule_index, slot, pos, n, true);
  if (!cells && !raw) return;
  auto check = [=, this, counts_seen = std::move(counts_seen), peer_cells = std::move(peer_cells),
                compact = std::move(compact)] {
    for (uint32_t r = 0; r < n; ++r) {
      const auto active = (multi ? multi->rows[r].pos : pos + r) + 1;
      if (cells)
        for (uint32_t c = 0; c < count; ++c)
          if (counts_seen[size_t(c) * n + r] != std::min(active, MQA::budget))
            throw std::runtime_error("Nano attention selected the wrong number of cells");
      if (cells && pair) {
        const auto start = size_t(r) * MQA::budget;
        if (!std::equal(cells + start, cells + start + std::min(active, MQA::budget), peer_cells.data() + start))
          throw std::runtime_error("Nano attention cards selected different cells");
      }
      if (!raw) continue;
      auto *row = raw + r * stride;
      // Expand card zero in place, backwards so compact columns survive until their last read.
      if (pair) {
        const auto *other = compact.data() + r * (stride / 2);
        for (auto t = active; t-- > 0;) {
          const auto page = t / KV_PAGE_CELLS;
          row[t] = (page % 2 ? other : row)[page / 2 * KV_PAGE_CELLS + t % KV_PAGE_CELLS];
        }
      }
      std::fill(row + active, row + stride, 0.f);
    }
  };
  if (chain) chain->after(std::move(check));
  else check();
}

void Mixers::migrate(shared::Transfer &copy, Mixers &source, std::span<const uint32_t> pages,
                     std::span<const uint32_t> positions) {
  auto &a = *source.impl_, &b = *impl_;
  const uint32_t before = a.cards.size(), after = b.cards.size();
  const auto runs = shared::page_runs(pages);
  for (uint32_t i = 0; i <= draft_layer; ++i) {
    const auto &x = a.cards[0]->layers[i];
    const auto &y = b.cards[0]->layers[i];
    if (x.gdp != gdp_layers && y.gdp != gdp_layers) {
      // The checkpoint schedule numbers layers globally; the recurrent slab numbers only
      // the GDP layers owned by its group. Split Q, K, V separately in each history row.
      auto state = [](Card &c, size_t index, size_t slot, size_t width) {
        return shared::Region{&c.list, c.recurrent.ptr}.at((slot * c.ngdp + index) * (sizeof(Recurrent<1>) / width));
      };
      for (uint32_t slot = 0; slot < positions.size(); ++slot) {
        if (positions[slot] == UINT32_MAX) continue;
        size_t offset = 0;
        auto field = [&](size_t bytes) {
          std::vector<shared::Stripe> parts;
          for (auto &c : a.cards)
            parts.push_back({state(*c, x.gdp, slot, before).at(offset / before), bytes / before});
          for (uint32_t r = 0; r < after; ++r)
            copy.stripes(state(*b.cards[r], y.gdp, slot, after).at(offset / after), parts,
                         r * (bytes / after), bytes / after, 1);
          offset += bytes;
        };
        for (uint32_t row = 0; row < 3; ++row) {
          field(GDP::Q * sizeof(uint16_t));
          field(GDP::updates * GDP::Q * sizeof(uint16_t));
          field(GDP::updates * GDP::V * sizeof(uint16_t));
        }
        field(GDP::state_size * sizeof(float));
      }
    } else if (x.is_mqa() && y.is_mqa()) {
      // The ring writes through to the physical host pool. In either layout K and V are
      // replicated, including shifted draft cells. Index keys have just one owner.
      auto region = [](auto &m, uint32_t r, const void *p) {
        return shared::Region{m.ring ? nullptr : &m.cards[r]->list, p};
      };
      constexpr size_t kv = KV_PAGE_CELLS * MQA::D * sizeof(uint16_t);
      constexpr size_t idx = KV_PAGE_CELLS * index_dim * sizeof(uint16_t);
      for (uint32_t r = 0; r < after; ++r) {
        auto &out = b.cards[r]->layers[i];
        for (auto run : runs) {
          auto cells = [&](uint16_t *dst, const uint16_t *src) {
            copy.copy(region(b, r, dst).at(run.to * kv), region(a, 0, src).at(run.from * kv), run.count * kv);
          };
          cells(out.keys(), x.keys());
          cells(out.values(), x.values());
        }
        if (!a.uses_index() || !b.uses_index()) continue;  // A dense-only context never selects sparse keys.
        for (uint32_t q = 0; q < before; ++q) {
          const auto &in = a.cards[q]->layers[i];
          for (auto run : shared::page_runs(pages, before, after, q, r))
            copy.copy(region(b, r, out.indices()).at(run.to * idx), region(a, q, in.indices()).at(run.from * idx),
                      run.count * idx);
        }
      }
    }
  }
}

}  // namespace engine::nemochonk

#include "models/nemochonk/mixers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/nemochonk/mqa.h"

namespace engine::nemochonk {
namespace {

constexpr uint32_t tile = 64, index_dim = 128;
constexpr size_t gdp_layers = 32, mqa_layers = 8;
static_assert(GDP::E == MQA::E && tile % 8 == 0);

struct Recurrent {
  uint16_t history[3 * GDP::C];
  float state[GDP::state_size];
};

// The in-order list reuses one allocation across mixers and tiles. GDP's projection
// dies at the BF16 cast, before convolution writes u. Wo runs after recurrence.
struct GdpTile {
  float channels[tile * GDP::C], z[tile * GDP::V], a[tile * GDP::heads], b[tile * GDP::heads * GDP::updates];
  float gb[tile * GDP::heads * (1 + GDP::updates)], raw[tile * GDP::V];
  uint16_t projected[tile * GDP::C], gated[tile * GDP::V];

  GDP::Scratch scratch() { return {channels, z, a, b, channels, gb, raw, channels, projected, gated}; }
};

struct MqaTile {
  float projection[8 * MQA::Q], part[MQA::parts], context32[tile * MQA::Q];
  uint16_t query[tile * MQA::Q], key[tile * MQA::D], value[tile * MQA::D];
  uint16_t qt[tile * MQA::Q], context[tile * MQA::Q];
  uint32_t cells[tile * MQA::budget], count[tile];
  uint16_t norm[tile * MQA::E], iq[tile * 4 * index_dim], ik[tile * index_dim], weights[tile * 4];
  float best[tile * MQA::budget];
  // The score matrix follows this struct. Its stride is the current prefix length.
  MQA::IndexScratch index() { return {norm, iq, ik, weights, reinterpret_cast<float *>(this + 1), best}; }
  MQA::Scratch scratch() { return {projection, part, query, key, value, qt, context, context32}; }
};

struct Plans {
  PromptPlan prompt;
  uint32_t counts[tile / 8];
};

struct Allocation {
  ze::Runtime &rt;
  void *ptr;
  ~Allocation() {
    try {
      rt.free(ptr);
    } catch (...) {
      // A failed release must not mask the original device error during unwinding.
    }
  }
};

}  // namespace

struct Mixers::Impl {
  GDP gdp;
  MQA mqa;
  uint32_t context, max_rows, npp, pool;
  std::vector<uint32_t> mapped;
  Allocation recurrent, attention, workspace, table, plans, step;
  // Admission can reset a free slot while the engine thread computes another.
  ze::List list, admission;
  struct Audit {
    Allocation buffer;
    ze::List list;
    Audit(ze::Runtime &rt, size_t bytes) : buffer{rt, rt.alloc_host(bytes)}, list(rt, 0, ze::List::immediate) {}
  };
  std::unique_ptr<Audit> audit;
  struct Layer {
    Recurrent *gdp = nullptr;
    MQA::Cache kv{};
    uint16_t *index = nullptr;
  };
  std::array<Layer, 72> layers{};

  Recurrent *state(uint32_t slot) {
    if (slot >= mapped.size()) throw std::invalid_argument("invalid Nano slot");
    return static_cast<Recurrent *>(recurrent.ptr) + slot * gdp_layers;
  }

  Impl(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t capacity, uint32_t rows,
       uint32_t slots, uint32_t physical)
      : gdp{lib, weights, 0},
        mqa{lib, weights, 0},
        context(capacity),
        max_rows(rows),
        npp((context - 1) / KV_PAGE_CELLS + 1),
        pool(physical * KV_PAGE_CELLS),
        mapped(slots),
        recurrent{rt, rt.alloc_device(0, slots * gdp_layers * sizeof(Recurrent))},
        attention{rt, rt.alloc_device(0, mqa_layers * pool * (2 * MQA::D + index_dim) * sizeof(uint16_t))},
        workspace{rt, rt.alloc_device(0, std::max(sizeof(GdpTile), sizeof(MqaTile) + sizeof(float) * tile * context))},
        table{rt, rt.alloc_device(0, sizeof(uint32_t) * npp * slots)},
        plans{rt, rt.alloc_host(sizeof(Plans) * ((max_rows - 1) / tile + 1))},
        step{rt, rt.alloc_host(sizeof(StepPlan))},
        list(rt, 0, ze::List::immediate),
        admission(rt, 0, ze::List::immediate) {
    auto *pages = static_cast<uint32_t *>(table.ptr);
    size_t ng = 0, na = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
      const auto prefix = "layers." + std::to_string(i) + ".attention.";
      if (weights.trunk.contains(prefix + "w_decay.weight")) {
        if (ng == gdp_layers) throw std::invalid_argument("too many Nano GDP layers");
        layers[i].gdp = static_cast<Recurrent *>(recurrent.ptr) + ng++;
      } else if (weights.trunk.contains(prefix + "indexer.wk.weight")) {
        if (na == mqa_layers) throw std::invalid_argument("too many Nano MQA layers");
        auto *key = static_cast<uint16_t *>(attention.ptr) + na++ * pool * (2 * MQA::D + index_dim);
        auto *value = key + size_t(pool) * MQA::D;
        layers[i].kv = {key, value, pages, npp, pool};
        layers[i].index = value + size_t(pool) * MQA::D;
      }
    }
    if (ng != gdp_layers || na != mqa_layers) throw std::invalid_argument("incomplete Nano mixer schedule");
    // Standalone runs use disjoint pages. A smaller pool needs explicit mappings from the scheduler.
    const uint32_t zero = 0;
    list.fill(recurrent.ptr, &zero, sizeof(zero), slots * gdp_layers * sizeof(Recurrent));
    std::vector<uint32_t> identity(physical >= size_t(npp) * slots ? size_t(npp) * slots : 0);
    std::iota(identity.begin(), identity.end(), 0u);
    if (!identity.empty()) {
      list.copy(pages, identity.data(), identity.size() * sizeof(uint32_t));
      std::fill(mapped.begin(), mapped.end(), npp);
    }
    list.synchronize();
  }
};

Mixers::Mixers(ze::Runtime &rt, ze::Library &lib, const Residency &weights, uint32_t context, uint32_t max_rows,
               uint32_t slots, uint32_t pages) {
  const uint64_t npp = (uint64_t(context) + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  const uint64_t physical = pages ? pages : npp * slots;
  if (!context || !max_rows || !slots || physical < npp || physical > UINT32_MAX / KV_PAGE_CELLS)
    throw std::invalid_argument("invalid Nano mixer capacity");
  impl_ = std::make_unique<Impl>(rt, lib, weights, context, max_rows, slots, uint32_t(physical));
}

Mixers::~Mixers() = default;

size_t Mixers::checkpoint_bytes() const { return gdp_layers * sizeof(Recurrent); }

Mixers::StateHash Mixers::state_hash(uint32_t slot, uint32_t tokens) {
  auto &m = *impl_;
  const uint32_t count = (tokens + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS;
  if (tokens > m.context || count > m.mapped.at(slot)) throw std::runtime_error("unmapped Nano audit prefix");
  if (!m.audit) m.audit = std::make_unique<Impl::Audit>(m.recurrent.rt, checkpoint_bytes());
  auto &list = m.audit->list;
  auto *buffer = static_cast<char *>(m.audit->buffer.ptr);
  // GDP and each page plane are whole 64-bit words. Rotate so repeated
  // changes to sign bits in different words do not simply cancel.
  static_assert(sizeof(Recurrent) % 8 == 0 && (MQA::D * 2) % 8 == 0 && (index_dim * 2) % 8 == 0);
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
  std::vector<uint32_t> pages(count);
  if (count)
    list.copy(pages.data(), static_cast<uint32_t *>(m.table.ptr) + size_t(slot) * m.npp, count * sizeof(uint32_t));
  list.copy(buffer, m.state(slot), checkpoint_bytes());
  list.synchronize();
  fold(result.gdp, checkpoint_bytes());
  for (auto page : pages) {
    if (page >= kv_pages()) throw std::runtime_error("invalid Nano audit page ID");
    mix(result.pages, page);
  }

  // Reuse the GDP buffer even for long contexts. Consecutive physical pages need only one copy per plane.
  size_t used = 0;
  auto flush = [&] {
    if (!used) return;
    list.synchronize();
    fold(result.pages, used);
    result.page_bytes += used;
    used = 0;
  };
  auto plane = [&](const uint16_t *base, size_t width) {
    const size_t stride = KV_PAGE_CELLS * width * sizeof(uint16_t);
    for (size_t i = 0; i < count;) {
      size_t end = i + 1;
      while (end < count && pages[end] == pages[end - 1] + 1 && (end - i + 1) * stride <= checkpoint_bytes()) ++end;
      const size_t bytes = (end - i) * stride;
      if (used + bytes > checkpoint_bytes()) flush();
      list.copy(buffer + used, reinterpret_cast<const char *>(base) + pages[i] * stride, bytes);
      used += bytes;
      i = end;
    }
  };
  for (const auto &layer : m.layers) {
    if (!layer.index) continue;
    plane(layer.kv.key, MQA::D);
    plane(layer.kv.value, MQA::D);
    plane(layer.index, index_dim);
  }
  flush();
  return result;
}

uint32_t Mixers::kv_pages() const { return impl_->pool / KV_PAGE_CELLS; }
uint32_t Mixers::pages_per_slot() const { return impl_->npp; }

void Mixers::reset(uint32_t slot) {
  const uint32_t zero = 0;
  impl_->admission.fill(impl_->state(slot), &zero, sizeof(zero), checkpoint_bytes());
  impl_->admission.synchronize();
}

void Mixers::save(uint32_t slot, void *dst) {
  if (!dst) throw std::invalid_argument("missing Nano checkpoint destination");
  impl_->list.copy(dst, impl_->state(slot), checkpoint_bytes());
  impl_->list.synchronize();
}

void Mixers::load(uint32_t slot, const void *src) {
  if (!src) throw std::invalid_argument("missing Nano checkpoint source");
  impl_->list.copy(impl_->state(slot), src, checkpoint_bytes());
  impl_->list.synchronize();
}

void Mixers::set_pages(uint32_t slot, uint32_t first, const uint32_t *pages, uint32_t n) {
  auto &m = *impl_;
  auto &mapped = m.mapped.at(slot);
  if (first > mapped || n > m.npp - first || (n && !pages)) throw std::invalid_argument("invalid Nano page range");
  if (!n) return;
  for (uint32_t i = 0; i < n; ++i)
    if (pages[i] >= kv_pages()) throw std::invalid_argument("invalid Nano page ID");
  m.list.copy(static_cast<uint32_t *>(m.table.ptr) + size_t(slot) * m.npp + first, pages, n * sizeof(uint32_t));
  m.list.synchronize();
  mapped = std::max(mapped, first + n);
}

void Mixers::copy_page(uint32_t dst, uint32_t src, uint32_t cells) {
  auto &m = *impl_;
  if (dst >= kv_pages() || src >= kv_pages() || cells > KV_PAGE_CELLS)
    throw std::invalid_argument("invalid Nano page copy");
  if (!cells || dst == src) return;
  auto copy = [&](uint16_t *p, size_t width) {
    const auto stride = width * KV_PAGE_CELLS;
    m.list.copy(p + dst * stride, p + src * stride, cells * width * sizeof(uint16_t));
  };
  for (const auto &layer : m.layers) {
    if (!layer.index) continue;
    copy(layer.kv.key, MQA::D);
    copy(layer.kv.value, MQA::D);
    copy(layer.index, index_dim);
  }
  m.list.synchronize();
}

GDP::Cache Mixers::gdp_cache(uint32_t schedule_index, uint32_t slot) {
  auto *cache = impl_->layers.at(schedule_index).gdp;
  if (!cache) throw std::invalid_argument("expected a Nano GDP schedule index");
  if (slot >= impl_->mapped.size()) throw std::invalid_argument("invalid Nano slot");
  cache += slot * gdp_layers;
  return {cache->history, cache->state};
}

void Mixers::run(uint32_t schedule_index, uint32_t pos, uint32_t n, bool prompt, const uint16_t *normalized,
                 uint16_t *output, const GdpCapture *capture, uint32_t slot) {
  auto &m = *impl_;
  if (!normalized || !output || !n || n > m.max_rows || n > m.context || pos > m.context - n || (!prompt && n != 1) ||
      schedule_index >= m.layers.size() || pos + n > m.mapped.at(slot) * KV_PAGE_CELLS)
    throw std::invalid_argument("invalid Nano mixer run");
  const auto &layer = m.layers[schedule_index];
  if (!layer.gdp && !layer.index) throw std::invalid_argument("expected a Nano mixer schedule index");
  if (capture && (!layer.gdp || !capture->projected || !capture->gated))
    throw std::invalid_argument("invalid Nano GDP capture");
  // Both plans name slot zero within the selected slot's state and page-table row.
  auto kv = layer.kv;
  if (layer.index) kv.pages += size_t(slot) * m.npp;
  auto *step = static_cast<StepPlan *>(m.step.ptr);
  *step = {};
  step->nrows = 1;
  step->rows[0].pos = pos;
  // Plans live until the final fence. Only the device scratch can be overwritten between tiles.
  auto *plan = static_cast<Plans *>(m.plans.ptr);
  for (uint32_t r = 0; r < n; ++plan) {
    const auto rows = std::min(tile, n - r);
    plan->prompt = {rows, pos + r, 0, 0};
    for (uint32_t j = 0; j < rows; j += 8) plan->counts[j / 8] = std::min(8u, rows - j);
    const auto *pp = prompt ? &plan->prompt : nullptr;
    const auto offset = size_t(r) * GDP::E;
    if (layer.gdp) {
      auto *s = static_cast<GdpTile *>(m.workspace.ptr);
      m.gdp.record(m.list, schedule_index, rows, plan->counts, pp, normalized + offset, gdp_cache(schedule_index, slot),
                   s->scratch(), output + offset);
      if (capture) {
        m.list.copy(capture->projected + size_t(r) * GDP::C, s->projected, rows * GDP::C * sizeof(uint16_t));
        m.list.copy(capture->gated + size_t(r) * GDP::V, s->gated, rows * GDP::V * sizeof(uint16_t));
      }
    } else {
      auto *s = static_cast<MqaTile *>(m.workspace.ptr);
      MQA::Selection selected{s->cells, s->count};
      // Even a dense prefix must populate index keys if a later query can exceed the budget.
      if (m.context > MQA::budget)
        m.mqa.select(m.list, schedule_index, rows, plan->counts, pos + r, 0, normalized + offset, kv, layer.index,
                     selected, s->index(), s->projection);
      else
        m.mqa.causal(m.list, pos + r, rows, selected);
      m.mqa.record(m.list, schedule_index, rows, plan->counts, pp, prompt ? nullptr : step, normalized + offset,
                   kv, selected, s->scratch(), output + offset);
    }
    r += rows;
  }
  m.list.synchronize();
}

}  // namespace engine::nemochonk

// Compare uninterrupted Nano execution with checkpoint forks on the same placement.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

#include "api/drafter.h"
#include "load/safetensors.h"
#include "models/nemochonk/gdp.h"
#include "models/nemochonk/mixers.h"
#include "models/nemochonk/model.h"
#include "models/nemochonk/mqa.h"
#include "models/shared/dflash_loader.h"
#include "models/shared/draft_vocab.h"
#include "models/shared/groups.h"
#include "quant.h"
#include "step.h"

namespace {
using namespace engine;
using State = std::vector<uint8_t>;
using Batch = std::vector<std::vector<Candidate>>;
namespace fs = std::filesystem;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

using Continuation = std::array<int32_t, 8>;

struct WriterCheck {
  size_t solo_prompt, packed, decoded;
  Continuation packed_tokens, decode_tokens;
  bool cells, gdp, logits = false;
};

struct Trace {
  fs::path dir;
  Batch rows;
  std::vector<std::pair<size_t, size_t>> comparisons;

  ~Trace() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  void start(bool residuals = false) {
    auto path = (fs::temp_directory_path() / "nano-slots-XXXXXX").string();
    require(mkdtemp(path.data()), "cannot create trace directory");
    dir = path;
    // Keep the head outputs without writing every trunk layer to disk.
    if (!residuals) fs::create_symlink("/dev/null", dir / "residuals.bin");
    require(!setenv("NANO_TRACE_DIR", dir.c_str(), 1) && !setenv("NANO_AUDIT_STATE", "1", 1), "trace setup");
  }

  size_t record(const Batch &batch, size_t count = 1) {
    require(batch.size() == count, "wrong batch size");
    const auto first = rows.size();
    rows.insert(rows.end(), batch.begin(), batch.end());
    return first;
  }

  void verify(uint32_t vocab, uint32_t k, WriterCheck *writer = nullptr) const {
    std::ifstream file(dir / "logits.bin", std::ios::binary);
    std::vector<std::vector<float>> logits(rows.size(), std::vector<float>(vocab));
    std::vector<int32_t> ids(vocab);
    for (size_t r = 0; r < rows.size(); ++r) {
      auto &v = logits[r];
      const auto label = " at trace row " + std::to_string(r);
      require(bool(file.read(reinterpret_cast<char *>(v.data()), vocab * sizeof(float))), "missing logits" + label);
      require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "nonfinite logits" + label);
      std::iota(ids.begin(), ids.end(), 0);
      std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) {
        return v[a] == v[b] ? a < b : v[a] > v[b];
      });
      require(rows[r].size() == k, "candidate count" + label);
      for (uint32_t i = 0; i < k; ++i)
        require(rows[r][i].token == ids[i] && rows[r][i].logit == v[ids[i]], "candidate mismatch" + label);
    }
    require(file.peek() == EOF, "extra logit rows");
    auto equal = [&](size_t a, size_t b) {
      return !std::memcmp(logits.at(a).data(), logits.at(b).data(), vocab * sizeof(float));
    };
    for (const auto &[a, b] : comparisons)
      require(equal(a, b), "logits differ at rows " + std::to_string(a) + " and " + std::to_string(b));
    if (!writer) return;
    writer->logits = equal(writer->solo_prompt, writer->packed);
    // The two histories still match at their first disagreement.
    for (size_t i = 0; i < writer->packed_tokens.size(); ++i) {
      const auto a = writer->packed_tokens[i], b = writer->decode_tokens[i];
      if (a == b) continue;
      const auto &p = logits.at(writer->packed + i), &d = logits.at(writer->decoded + i);
      std::fprintf(stderr, "Nano writer offset %zu: logit[%d] - logit[%d] packed=%.9g decode=%.9g\n",
                   i, a, b, p.at(a) - p.at(b), d.at(a) - d.at(b));
      break;
    }
  }
};

struct Checkpoints {
  Model &m;
  size_t bytes = m.slot_state_bytes();
  uint8_t *buffer = static_cast<uint8_t *>(m.alloc_pinned(bytes));
  std::vector<std::vector<uint32_t>> mappings{};
  ~Checkpoints() { m.free_pinned(buffer); }

  State save(uint32_t slot, uint32_t pos) {
    std::memset(buffer, 0xa5, bytes);
    m.save_slot(slot, buffer);
    require(!std::memcmp(buffer + bytes - sizeof(pos), &pos, sizeof(pos)), "wrong checkpoint position");
    return {buffer, buffer + bytes};
  }

  void restore(uint32_t slot, uint32_t pos, const State &state) {
    m.reset_slot(slot);
    require(save(slot, 0) == State(bytes), "reset left recurrent state");
    if (!mappings.empty()) m.set_pages(slot, 0, mappings.at(slot).data(), mappings[slot].size());
    std::memcpy(buffer, state.data(), bytes);
    m.load_slot(slot, buffer);
    require(save(slot, pos) == state, "checkpoint round trip");
  }
};

size_t cell_bytes(Model &m) {
  const auto width = shared::configured_group_widths(m.info().cards).back();
  const bool indexed = width == 2 || m.pages_per_slot() * KV_PAGE_CELLS > 2048;
  return sizeof(uint16_t) * (width * 2 * 256 + (indexed ? 128 : 0));
}

void prompt_windows(Model &m, Trace &trace) {
  m.reset_slot(0);
  const uint32_t pages[]{0, 1, 2};
  m.set_pages(0, 0, pages, 3);
  uint32_t pos = 0;
  for (auto mode : {StepInput::prompt_prefix, StepInput::prompt_last}) {
    const bool last = mode == StepInput::prompt_last;
    const uint32_t n = last ? 3 : STEP_MAX_RUN;
    StepIn rows[STEP_MAX_RUN];
    for (uint32_t i = 0; i < n; ++i) rows[i] = {0, pos + i, int32_t(100 + pos + i)};
    auto batch = m.step(rows, n, true, mode);
    require(batch.size() == n, "short prompt result size");
    for (uint32_t i = 0; i < n - last; ++i) require(batch[i].empty(), "unexpected prompt projection");
    if (last) trace.record({batch.back()});
    m.commit(0, pos, n);
    pos += n;
    if (m.drafter()) require(nemochonk::draft_cells(m, 0).size() == (pos - 1) * cell_bytes(m), "missing prompt pairs");
  }
  Checkpoints cp{m};
  const auto expected = cp.save(0, pos);
  std::vector<uint8_t *> buffers;
  const auto mapped = m.info().huge_pages_mapped_bytes;
  require(mapped == m.info().arena_huge_bytes && !m.info().kv_huge_bytes, "unexpected Nano host mappings");
  m.alloc_checkpoints(1, cp.bytes, buffers);
  if (std::getenv("NANO_TEST_CHECKPOINT_HUGE")) require(m.info().checkpoint_huge_bytes >= cp.bytes, "missing slab");
  require(m.info().huge_pages_mapped_bytes >= mapped + m.info().checkpoint_huge_bytes, "missing checkpoint mapping");
  m.save_slot(0, buffers.at(0));
  require(!std::memcmp(expected.data(), buffers[0], cp.bytes), "checkpoint buffer differs from pinned save");
  m.reset_slot(0);
  m.set_pages(0, 0, pages, 3);
  m.load_slot(0, buffers[0]);
  require(cp.save(0, pos) == expected, "checkpoint buffer restore");
  m.free_checkpoints(buffers);
  require(!m.info().checkpoint_huge_bytes && m.info().huge_pages_mapped_bytes == mapped && buffers.empty(),
          "checkpoint buffer release");

  // With peer auditing on, the next forward must not hash the released prefix.
  m.reset_slot(1);
  m.unmap_pages(0, 0);
  m.set_pages(1, 0, pages, 1);
  const StepIn next{1, 0, 100};
  trace.record(m.step(&next, 1));
  m.unmap_pages(1, 0);
}

void exercise(Model &m, Trace &trace) {
  using nemochonk::GDP;
  constexpr uint32_t prefix = nemochonk::MQA::budget + 3, page = prefix / KV_PAGE_CELLS;
  static_assert(page % 2 == 0 && prefix % KV_PAGE_CELLS == 3);
  Checkpoints cp{m};
  require(cp.bytes == 32 * (3 * GDP::C * sizeof(uint16_t) + GDP::state_size * sizeof(float)) + sizeof(uint32_t),
          "wrong GDP checkpoint size");
  const auto npp = m.pages_per_slot();
  require(npp == 4096 / KV_PAGE_CELLS && m.kv_pages() == 2 * npp, "wrong page pool");
  m.kv_need(m.kv_pages());
  // Interleave pairs of pages. Each physical ID keeps its logical page's parity.
  std::vector<uint32_t> a(page + 4), b(page + 4);
  for (uint32_t i = 0; i < a.size(); ++i) {
    a[i] = 4 * (i / 2) + i % 2;
    b[i] = i < page ? a[i] : a[i] + 2;
  }
  m.reset_slot(0);
  m.set_pages(0, 0, a.data(), uint32_t(a.size()));
  std::vector<int32_t> tokens(prefix + 9);
  for (uint32_t i = 0; i < tokens.size(); ++i) tokens[i] = int32_t(100 + (7919 * i) % 32000);
  auto run = [](uint32_t slot, const std::vector<int32_t> &t, uint32_t pos, uint32_t n) {
    const auto r = row_at(slot, pos, t[pos], t);
    return Model::PromptRun{slot, pos, t.data() + pos, n, r.p1, r.p2, r.p3};
  };
  for (uint32_t pos = 0; pos < prefix;) {
    const auto r = run(0, tokens, pos, std::min(m.prompt_chunk(), prefix - pos));
    trace.record(m.prompt_runs(&r, 1));
    pos += r.n;
  }
  const auto saved = cp.save(0, prefix);
  auto other = tokens;
  for (uint32_t i = prefix; i < other.size(); ++i) other[i] += 32000;
  auto ra = run(0, tokens, prefix, 4), rb = run(0, other, prefix, 8);
  auto da = row_at(0, prefix + ra.n, tokens[prefix + ra.n], tokens);
  auto db = row_at(0, prefix + rb.n, other[prefix + rb.n], other);

  const auto pa = trace.record(m.prompt_runs(&ra, 1));
  const auto state_a = cp.save(0, da.pos);
  const auto sa = trace.record(m.step(&da, 1));
  const auto final_a = cp.save(0, da.pos + 1);
  cp.restore(0, prefix, saved);
  const auto pb = trace.record(m.prompt_runs(&rb, 1));
  const auto state_b = cp.save(0, db.pos);
  const auto sb = trace.record(m.step(&db, 1));
  const auto final_b = cp.save(0, db.pos + 1);

  // Recycle a dirty page as the fork's private tail. Only full prefix pages stay shared.
  m.reset_slot(1);
  m.set_pages(1, 0, &b[page], 1);
  const auto dirty = run(1, other, 0, KV_PAGE_CELLS);
  trace.record(m.prompt_runs(&dirty, 1));
  require(cp.save(0, db.pos + 1) == final_b, "peer changed during page reuse");
  cp.restore(0, prefix, saved);
  m.copy_cells(a[page], b[page], prefix % KV_PAGE_CELLS);
  m.set_pages(1, 0, b.data(), uint32_t(b.size()));
  cp.restore(1, prefix, saved);
  require(cp.save(0, prefix) == saved, "peer changed during restore");
  rb.slot = db.slot = 1;
  const Model::PromptRun prompts[] = {rb, ra};
  const auto p = trace.record(m.prompt_runs(prompts, 2), 2);
  trace.comparisons = {{pa, p + 1}, {pb, p}};
  require(cp.save(0, da.pos) == state_a && cp.save(1, db.pos) == state_b, "batched prompt state");

  // The next partial page has odd parity. Move it before decoding in the opposite order.
  const uint32_t spare = m.kv_pages() - 1;
  m.copy_cells(a[page + 1], spare, da.pos % KV_PAGE_CELLS);
  m.set_pages(0, page + 1, &spare, 1);
  // Keep the idle-peer checks for both writers before letting them advance together.
  trace.comparisons.emplace_back(sa, trace.record(m.step(&da, 1)));
  trace.comparisons.emplace_back(sb, trace.record(m.step(&db, 1)));
  cp.restore(0, da.pos, state_a);
  cp.restore(1, db.pos, state_b);
  const StepIn steps[] = {da, db};
  const auto s = trace.record(m.step(steps, 2), 2);
  trace.comparisons.emplace_back(sa, s);
  trace.comparisons.emplace_back(sb, s + 1);
  require(cp.save(0, da.pos + 1) == final_a && cp.save(1, db.pos + 1) == final_b, "batched decode state");
  m.reset_slot(0);
  require(cp.save(1, db.pos + 1) == final_b, "peer changed during reset");
}

WriterCheck packed_writer(Model &m, Trace &trace) {
  constexpr uint32_t prefix = 16;
  std::vector<int32_t> tokens(prefix + 1);
  std::iota(tokens.begin(), tokens.end(), 100);
  for (uint32_t s : {0u, 1u}) {
    m.reset_slot(s);
    std::array<uint32_t, 6> pages;
    std::iota(pages.begin(), pages.end(), s * m.pages_per_slot());
    m.set_pages(s, 0, pages.data(), pages.size());
  }
  Checkpoints cp{m};
  Model::PromptRun run{1, 0, tokens.data(), prefix, -1, -1, -1};
  trace.record(m.prompt_runs(&run, 1));
  const auto before = cp.save(1, prefix);
  const auto row = row_at(1, prefix, tokens.back(), tokens);
  auto decode = trace.record(m.step(&row, 1));
  if (m.info().cards == 1) {
    const auto after = cp.save(1, prefix + 1);
    const auto cells = nemochonk::target_cells(m, 1);
    require(m.pages_per_slot() * KV_PAGE_CELLS == 2048 && cells.size() == (prefix + 1) * 8 * 2 * 256 * 2,
            "inactive index included in dense KV");
    cp.restore(1, prefix, before);
    const auto replay = trace.record(m.step(&row, 1));
    trace.comparisons.emplace_back(decode, replay);
    decode = replay;
    require(nemochonk::target_cells(m, 1) == cells, "dense replay KV changed");
    require(cp.save(1, prefix + 1) == after, "dense replay GDP changed");
  }
  auto greedy = [&](size_t first) {
    Continuation ids{trace.rows[first].at(0).token};
    auto next = row;
    for (size_t i = 1; i < ids.size(); ++i) {
      next = row_after(next, ids[i - 1]);
      const auto id = trace.record(m.step(&next, 1));
      ids[i] = trace.rows[id].at(0).token;
    }
    return ids;
  };
  const auto decoded = greedy(decode);
  // A one-row prompt uses decode attention but prompt expert products (ADR-0053).
  // Its greedy continuation must match decode; packing must preserve every bit.
  const Model::PromptRun packed[]{{0, 0, tokens.data() + 1, prefix, -1, -1, -1},
                                  {1, prefix, &row.token, 1, row.p1, row.p2, row.p3}};
  cp.restore(1, prefix, before);
  const auto solo = trace.record(m.prompt_runs(&packed[1], 1));
  const auto after = cp.save(1, prefix + 1);
  const auto cells = nemochonk::target_cells(m, 1);
  // Restore hides the solo writer's cell without clearing it. Replace it while it is still visible.
  const auto base = m.pages_per_slot();
  m.copy_cells(base, base + prefix / KV_PAGE_CELLS, 1);
  const auto dirty = nemochonk::target_cells(m, 1);
  require(dirty.size() == cells.size() && dirty != cells, "solo writer KV was not overwritten");
  cp.restore(1, prefix, before);
  const auto writer = trace.record(m.prompt_runs(packed, 2), 2) + 1;
  const bool same_cells = nemochonk::target_cells(m, 1) == cells;
  const bool same_gdp = cp.save(1, prefix + 1) == after;
  return {solo, writer, decode, greedy(writer), decoded, same_cells, same_gdp};
}

// Isolate the attention sum from the rest of the model. Keep the schedule and
// one MQA block in a separate residency; its test projections never reach serving.
void cancellation(const SafetensorsSource &source) {
  using namespace nemochonk;
  auto w = load_weights(source);
  const auto &pattern = source.params.at("hybrid_layer_pattern").string;
  const uint32_t layer = pattern.find('*');
  const auto prefix = layer_prefix(layer) + "attention.";
  std::vector<LayerPlan> plan;
  for (uint32_t i = 1; i < pattern.size(); ++i)
    if (pattern[i] == 'E') plan.push_back({i - 1, 0, 0, 512});
  std::erase_if(w.tensors, [&](const auto &item) {
    const auto &name = item.first;
    return item.second.type != QT_MXFP4 && !name.ends_with(".attention.w_decay.weight") &&
           !name.ends_with(".attention.indexer.wk.weight") && !name.starts_with(prefix);
  });
  ze::Runtime rt(1, [](uint32_t) { return 1u; });
  ze::Library lib(rt);
  Residency weights(rt, w, plan);
  ze::List list(rt, 0, ze::List::immediate);
  const uint16_t zero = 0, one = 0x3f80;
  // Zero queries and keys give 17 equal scores. Pass two V components through Wo:
  // one cancels in decode stripe order, the other verifies a live, nonzero output.
  for (auto name : {"wq.weight", "wk.weight", "wv.weight", "wo.weight"}) {
    const auto key = prefix + name;
    auto *matrix = reinterpret_cast<uint16_t *>(weights.trunk.at(key));
    const auto &t = w.tensors.at(key);
    list.fill(matrix, &zero, sizeof(zero), t.data.bytes);
    if (name[1] == 'v' || name[1] == 'o') {
      list.copy(matrix, &one, sizeof(one));
      list.copy(matrix + t.shape[1] + 1, &one, sizeof(one));
    }
  }
  constexpr size_t width = MQA::E;
  std::vector<uint16_t> input(24 * width);
  input[0] = one;
  input[width] = 0xbf80;       // -1
  input[16 * width] = 0x3280;  // 2^-26
  for (size_t i = 0; i < 17; ++i) input[i * width + 1] = one;
  auto buffer = [&] { return static_cast<uint16_t *>(rt.alloc_device(0, input.size() * sizeof(uint16_t))); };
  auto *x = buffer(), *y = buffer();
  list.copy(x, input.data(), input.size() * sizeof(uint16_t));
  list.synchronize();
  Mixers mixers(rt, lib, weights, 32, 16, 2);
  mixers.run(layer, 0, 16, true, x, y, nullptr, 1);
  auto writer = [&](bool prompt) {
    mixers.run(layer, 16, 1, prompt, x + 16 * width, y, nullptr, 1);
    std::vector<uint16_t> result(width);
    list.copy(result.data(), y, width * sizeof(uint16_t));
    list.synchronize();
    return result;
  };
  const auto solo = writer(false);
  require(!solo[0] && solo[1] == one, "wrong 17-cell decode sum");
  mixers.run(layer, 0, 16, true, x + width, y, nullptr, 0);
  require(writer(true) == solo, "packed 17-cell attention differs from decode");
  std::puts("Nano attention: 17 equal scores, packed writer and decode exact");
}

struct ReplayRun {
  std::vector<float> logits;
  Batch candidates;
  std::vector<uint32_t> misses;
  std::array<State, 2> checkpoints, cells;
};

// Tracing records each step afresh and uses separate connection reads and writes.
// Read back the serving path after the fences so it can actually reuse its lists.
ReplayRun replay_case(Model &m, Trace *trace, bool streamed) {
  ReplayRun out;
  const auto npp = m.pages_per_slot();
  if (!trace) require(npp == 514 && m.kv_pages() == 2 * npp, "wrong two-card page stride at context 2052");
  std::vector<uint32_t> pages(npp);
  for (uint32_t s = 0; s < 2; ++s) {
    m.reset_slot(s);
    std::iota(pages.begin(), pages.end(), s * npp);
    m.set_pages(s, 0, pages.data(), npp - 1);
    m.set_pages(s, npp - 1, &pages.back(), 1);
  }
  constexpr uint32_t prefix = nemochonk::MQA::budget - 3;
  std::vector<int32_t> tokens(prefix + 5);
  std::iota(tokens.begin(), tokens.end(), 100);
  std::array<uint32_t, 2> pos{};
  auto reject_unmapped = [&] {
    const auto row = row_at(1, pos[1], tokens[pos[1]], tokens);
    try {
      m.step(&row, 1);
    } catch (const std::invalid_argument &e) {
      // The host ring claims the write before the decode list checks its rows.
      const auto expected = streamed ? "unmapped streamed Nano KV write" : "unmapped Nano decode row";
      require(std::string_view(e.what()) == expected, e.what());
      return;
    }
    throw std::runtime_error("accepted unmapped Nano decode");
  };
  uint32_t fresh_misses = 0, cached_misses = 0;
  auto step = [&](std::initializer_list<uint32_t> order, bool hit) {
    std::vector<StepIn> rows;
    for (auto s : order) rows.push_back(row_at(s, pos[s], tokens[pos[s]], tokens));
    auto batch = m.step(rows.data(), rows.size());
    auto read = nemochonk::decode_readback(m);
    require(read.replayed == (!trace && hit), "unexpected Nano replay path");
    out.misses.push_back(m.last_stats().misses);
    (read.replayed ? cached_misses : fresh_misses) += out.misses.back();
    require(batch.size() == rows.size() && read.logits.size() == rows.size() * m.info().vocab, "decode width");
    if (trace) trace->record(batch, rows.size());
    out.candidates.insert(out.candidates.end(), batch.begin(), batch.end());
    out.logits.insert(out.logits.end(), read.logits.begin(), read.logits.end());
    for (auto s : order) ++pos[s];
  };
  if (!trace) {
    m.unmap_pages(1, 0);
    reject_unmapped();  // Retry the same width before any list has been cached.
    m.set_pages(1, 0, pages.data(), npp);
  }
  step({1}, false);
  step({1}, true);
  // A prompt overwrites the shared plans before the next replay.
  while (pos[0] < prefix) {
    const uint32_t p = pos[0], n = std::min(m.prompt_chunk(), prefix - p);
    const auto r = row_at(0, p, tokens[p], tokens);
    Model::PromptRun run{0, p, tokens.data() + p, n, r.p1, r.p2, r.p3};
    auto batch = m.prompt_runs(&run, 1);
    if (trace) trace->record(batch);
    pos[0] += n;
  }
  step({0, 1}, false);
  step({1, 0}, true);
  require(pos[1] == KV_PAGE_CELLS, "expected a new KV page");
  // Give slot 0 the page still named by slot 1's stale device table. Then recycle
  // slot 0's dirty page for the valid retry.
  const uint32_t old_page = 1, donated = npp + 1;
  m.unmap_pages(1, 1);
  m.copy_cells(old_page, donated, KV_PAGE_CELLS);
  m.set_pages(0, 1, &donated, 1);
  if (!trace) reject_unmapped();
  m.set_pages(1, 1, &old_page, 1);
  step({1}, true);
  step({0, 1}, true);   // Last dense position.
  step({1, 0}, false);  // One sparse row forces a fresh recording.
  step({0, 1}, true);   // Reuse the sparse list with the slots reversed.
  m.set_pages(1, 2, &pages[2], 1);
  step({1}, true);
  if (!trace) {
    require(fresh_misses && cached_misses, "need real expert misses on both fresh and cached decode");
    std::printf("Nano decode misses: fresh=%u cached=%u\n", fresh_misses, cached_misses);
  }
  Checkpoints cp{m};
  for (uint32_t s = 0; s < 2; ++s) {
    out.checkpoints[s] = cp.save(s, pos[s]);
    out.cells[s] = nemochonk::target_cells(m, s);
  }
  return out;
}

void compare_replay(const ReplayRun &ref, const ReplayRun &live) {
  require(ref.misses == live.misses, "Nano replay misses differ");
  require(ref.logits.size() == live.logits.size(), "Nano replay logit count");
  const auto diff = std::mismatch(ref.logits.begin(), ref.logits.end(), live.logits.begin(),
                                  [](float a, float b) { return !std::memcmp(&a, &b, sizeof(float)); });
  require(diff.first == ref.logits.end(),
          "Nano replay logits differ at offset " + std::to_string(diff.first - ref.logits.begin()));
  require(ref.candidates.size() == live.candidates.size(), "Nano replay row count");
  for (size_t r = 0; r < ref.candidates.size(); ++r) {
    const auto &a = ref.candidates[r], &b = live.candidates[r];
    require(std::equal(a.begin(), a.end(), b.begin(), b.end(), [](Candidate x, Candidate y) {
      return x.token == y.token && x.logit == y.logit;
    }), "Nano replay candidates differ");
  }
  require(ref.checkpoints == live.checkpoints && ref.cells == live.cells, "Nano replay slot state differs");
  std::puts("Nano replay: full logits, candidates and slot state OK");
}

LoadInfo check_model(Model &model, const Options &opt) {
  const auto info = model.info();
  require(info.cards == opt.max_cards && info.vocab == 262144 && model.prompt_chunk() == opt.prompt_chunk,
          "unexpected Nano configuration");
  require(!opt.hugetlb_arena || info.arena_huge_bytes >= info.arena_bytes, "incomplete arena backing");
  for (uint32_t i = 0; i < info.cards; ++i) require(info.device_bytes[i] != 0, "empty card");
  return info;
}

void slots(const SafetensorsSource &source, Options opt) {
  // ADR-0016: direct Nano calls bypass the prompt cache. Decode misses stay on
  // the CPU; prompt staging does not change the routing profile's placement.
  opt.adapt_swaps = false;
  opt.share_kv = false;
  opt.rare_on_cpu = false;
  const auto widths = shared::configured_group_widths(opt.max_cards);
  const bool dual = std::find(widths.begin(), widths.end(), 2u) != widths.end();
  // Collect writer differences across placements so expert arithmetic cannot mask
  // a failure in the independent attention or event-based replay checks.
  std::vector<WriterCheck> writers;
  for (bool fallback : {false, true}) {
    if (fallback && !dual) break;
    if (dual) {
      require(!(fallback ? setenv("ENGINE_NO_P2P", "1", 1) : unsetenv("ENGINE_NO_P2P")), "set peer mode");
      require(!unsetenv("ENGINE_NO_HOST_POLL"), "enable default host polling");
      std::puts(fallback ? "Nano slots: forced host copies" : "Nano slots: automatic peer detection");
    }
    Trace trace;
    trace.start();
    auto model = nemochonk::open(source, opt);
    const auto info = check_model(*model, opt);
    prompt_windows(*model, trace);
    exercise(*model, trace);
    if (dual) {
      writers.push_back(packed_writer(*model, trace));
    }
    if (dual && widths.size() == 1) {
      const auto ref = replay_case(*model, &trace, opt.kv_resident != 0);
      model.reset();
      require(!unsetenv("NANO_TRACE_DIR") && !unsetenv("NANO_AUDIT_STATE"), "disable tracing");
      if (fallback) {
        require(!setenv("ENGINE_NO_HOST_POLL", "1", 1), "force split decode");
        std::puts("Nano slots: event-based expert misses and cached replay");
      }
      auto live = opt;
      live.max_ctx = 2052;
      model = nemochonk::open(source, live);
      check_model(*model, live);
      compare_replay(ref, replay_case(*model, nullptr, live.kv_resident != 0));
    }
    model.reset();
    trace.verify(info.vocab, opt.candidates, dual ? &writers.back() : nullptr);
  }
  if (!dual) {
    Trace trace;
    trace.start();
    opt.max_ctx = 2048;
    auto model = nemochonk::open(source, opt);
    const auto info = check_model(*model, opt);
    writers.push_back(packed_writer(*model, trace));
    model.reset();
    trace.verify(info.vocab, opt.candidates, &writers.back());
    cancellation(source);
  }
  for (size_t i = 0; i < writers.size(); ++i) {
    const auto &w = writers[i];
    std::printf("Nano packed writer: cards=%u forced_host=%zu reference=solo_prompt "
                "KV_equal=%d GDP_equal=%d logits_equal=%d packed_tokens=",
                opt.max_cards, i, w.cells, w.gdp, w.logits);
    for (auto token : w.packed_tokens) std::printf(" %d", token);
    std::printf(" decode_tokens=");
    for (auto token : w.decode_tokens) std::printf(" %d", token);
    std::puts("");
  }
  for (const auto &w : writers) {
    require(w.cells && w.gdp && w.logits, "packed writer differs from one-row prompt alone");
    require(w.packed_tokens == w.decode_tokens, "packed writer greedy continuation differs from standalone decode");
  }
  std::printf("Nano slots: %u cards, checkpoint, page reuse, isolation, packed writer and logits OK\n", opt.max_cards);
}

// Read each draft head before the next depth reuses it. The traced run records fresh
// lists; the serving run must replay both the window and the changing feedback banks.
struct DraftSampler final : ProposalSampler {
  Model &model;
  Trace *trace;
  ReplayRun result;
  uint32_t hits = 0;

  DraftSampler(Model &m, Trace *t) : model(m), trace(t) {}

  bool read(uint32_t rows) {
    const auto head = nemochonk::decode_readback(model);
    require(head.logits.size() == size_t(rows) * model.info().vocab, "wrong head width");
    result.logits.insert(result.logits.end(), head.logits.begin(), head.logits.end());
    return head.replayed;
  }

  int32_t pick(uint32_t request, uint32_t, const std::vector<Candidate> &row) override {
    if (!request && read(2)) ++hits;
    if (trace) trace->record({row});
    result.candidates.push_back(row);
    return row.at(0).token;
  }
};

// Capture just this target step: a fresh recording prints the same fields as a replay.
Batch logged_step(Model &m, const std::vector<StepIn> &rows, bool window) {
  auto close_log = [](FILE *file) { std::fclose(file); };
  std::unique_ptr<FILE, decltype(close_log)> log(std::tmpfile(), close_log);
  require(bool(log), "open chain log");
  Batch result;
  {
    struct Restore {
      int fd = dup(STDERR_FILENO);
      ~Restore() {
        if (fd < 0) return;
        std::fflush(stderr);
        dup2(fd, STDERR_FILENO);
        close(fd);
      }
    } saved;
    require(saved.fd >= 0 && dup2(fileno(log.get()), STDERR_FILENO) >= 0, "redirect chain log");
    result = m.step(rows.data(), rows.size(), window);
  }
  std::rewind(log.get());
  unsigned chains = 0;
  char line[2048];
  while (std::fgets(line, sizeof(line), log.get())) {
    std::fputs(line, stderr);
    const std::string_view record(line);
    if (!record.starts_with("NANO_CHAIN ")) continue;
    ++chains;
    require(record.ends_with(window ? " window=1\n" : " window=0\n"), "wrong cached window flag");
  }
  require(chains == 1, "expected one cached chain record");
  return result;
}

void dflash_window(Model &m, uint64_t incarnation, uint32_t window, uint32_t accepted,
                   const shared::DraftVocab &vocab) {
  struct Greedy final : ProposalSampler {
    const std::vector<uint32_t> &ids;
    explicit Greedy(const shared::DraftVocab &map) : ids(map.ids) {}
    int32_t pick(uint32_t, uint32_t, const std::vector<Candidate> &row) override {
      require(!row.empty() && std::isfinite(row.front().logit), "invalid DFlash head");
      if (!ids.empty())
        for (const auto &item : row)
          require(std::binary_search(ids.begin(), ids.end(), uint32_t(item.token)), "unmapped draft token");
      return row.front().token;
    }
  } greedy(vocab);
  auto *draft = m.drafter();
  require(draft && draft->prompt_window() == window && !m.private_prefix_tail(), "wrong Nano drafter");
  const DraftSequence seq{0, incarnation};
  constexpr uint32_t n = 20;  // exercise the tiled prompt pass before the decode gather
  int32_t tokens[n];
  std::iota(tokens, tokens + n, 100);
  Model::PromptRun prompt{0, 0, tokens, n, -1, -1, -1};
  std::array<uint32_t, 8> pages;
  std::iota(pages.begin(), pages.end(), 0);
  auto start = [&] {
    m.reset_slot(0);
    m.set_pages(0, 0, pages.data(), pages.size());
    return m.prompt_runs(&prompt, 1).at(0).at(0).token;
  };
  const auto anchor = start();
  const uint32_t first = n - draft->prompt_suffix(n, 0);
  draft->reset(seq, first);
  StepIn prefix[n];
  for (uint32_t i = 0; i < n; ++i) prefix[i] = {0, i, tokens[i]};
  ConfirmedRun confirmed{seq, first, n - first, anchor};
  DraftRequest request{seq, n, anchor, STEP_MAX_RUN - 1};
  auto proposals = draft->advance({RowSource::prompt, 0, prefix}, {&confirmed, 1}, {&request, 1}, greedy);
  require(proposals.at(0).tokens.size() == STEP_MAX_RUN - 1, "short DFlash block");
  StepIn rows[STEP_MAX_RUN]{{0, n, anchor}};
  for (uint32_t i = 1; i < STEP_MAX_RUN; ++i) rows[i] = {0, n + i, proposals[0].tokens[i - 1]};
  const uint32_t keep = accepted + 1;  // the anchor and the accepted proposals
  const auto next = m.step(rows, STEP_MAX_RUN, true).at(accepted).at(0).token;
  m.commit(0, n, keep);
  confirmed = {seq, 0, keep, next};
  request = {seq, n + keep, next, 2};
  proposals = draft->advance({RowSource::decode, 0, rows}, {&confirmed, 1}, {&request, 1}, greedy);
  require(proposals.at(0).tokens.size() == 2, "DFlash continuation after rejection");
  draft->release(seq);
  Checkpoints cp{m};
  const auto state = cp.save(0, n + keep);
  const auto cells = nemochonk::target_cells(m, 0);
  require(start() == anchor, "changed prompt anchor");
  for (uint32_t i = 0; i < accepted; ++i) m.step(rows + i, 1, false);
  require(m.step(rows + accepted, 1, false).at(0).at(0).token == next, "changed target after verification");
  require(cp.save(0, n + keep) == state && nemochonk::target_cells(m, 0) == cells, "rejected rows changed target state");
}

ReplayRun serving_drafts(Model &m, Trace *trace) {
  auto *draft = m.drafter();
  require(draft && draft->default_tokens() == 3, "missing serving drafter");
  DraftSampler sampler(m, trace);
  const auto widths = shared::configured_group_widths(m.info().cards);
  const bool paired = widths.back() == 2 && !m.info().kv_huge_bytes;
  std::array<DraftSequence, 2> seq{{{0, 1}, {1, 1}}};
  std::array<int32_t, 2> anchor{};
  std::array<uint32_t, 2> pos{4, 4};
  for (uint32_t s : {0u, 1u}) {
    m.reset_slot(s);
    std::array<uint32_t, 6> pages;
    std::iota(pages.begin(), pages.end(), s * 6);
    m.set_pages(s, 0, pages.data(), 1);
    draft->reset(seq[s], 0);
    int32_t tokens[]{1, 100, 200, int32_t(300 + s)};
    Model::PromptRun prompt{s, 0, tokens, 4, -1, -1, -1};
    const auto batch = m.prompt_runs(&prompt, 1);
    if (trace) trace->record(batch);
    anchor[s] = batch.at(0).at(0).token;
    StepIn rows[4];
    for (uint32_t i = 0; i < 4; ++i) rows[i] = {s, i, tokens[i]};
    ConfirmedRun run{seq[s], 0, 4, anchor[s]};
    DraftRequest request{seq[s], 4, anchor[s], 3};
    auto stalled = draft->advance({RowSource::prompt, 0, rows}, {&run, 1}, {&request, 1}, sampler);
    require(stalled.at(0).tokens.empty() && nemochonk::draft_cells(m, s).size() == 4 * cell_bytes(m),
            "unmapped draft or missing confirmed pair");
    if (!trace && !s) {
      // A valid two-row replay would fit the mapped page, but the serving model has no trace buffers.
      const auto before = nemochonk::draft_cells(m, s);
      std::array<uint16_t, 2 * 3 * 3072> residual{};
      State cells{1};
      try {
        nemochonk::replay_draft(m, residual.data(), tokens, 2, cells);
        throw std::logic_error("accepted untraced Nano replay");
      } catch (const std::runtime_error &error) {
        require(std::string_view(error.what()).find("NANO_TRACE_DIR") != std::string_view::npos, error.what());
      }
      require(cells == State{1} && nemochonk::draft_cells(m, s) == before, "untraced replay altered cells");
    }
    m.set_pages(s, 1, pages.data() + 1, 5);
  }
  std::vector<Proposal> proposals;
  for (uint32_t round = 0; round < 5; ++round) {
    const bool window = round > 0 && round < 4;
    const bool cached = paired && widths.size() == 1 && !trace && round > 1;
    std::vector<StepIn> rows;
    std::array<CommitRun, 2> commits;
    for (uint32_t i : {0u, 1u}) {
      const uint32_t s = i ^ (round % 2);
      commits[s] = {window ? 1 + s : 1, pos[s], s, uint32_t(rows.size())};
      rows.push_back({s, pos[s], anchor[s]});
      if (window)
        for (uint32_t j = 0; j < 3; ++j) rows.push_back({s, pos[s] + j + 1, proposals[s].tokens.at(j)});
    }
    auto batch = cached ? logged_step(m, rows, window) : m.step(rows.data(), rows.size(), window);
    require(sampler.read(rows.size()) == cached, "unexpected window replay");
    if (trace) trace->record(batch, rows.size());
    if (window) m.commit_runs(commits.data(), commits.size());
    std::array<ConfirmedRun, 2> runs;
    std::array<DraftRequest, 2> requests;
    for (const auto &c : commits) {
      const auto s = c.slot;
      pos[s] += c.n;
      anchor[s] = batch.at(c.row0 + c.n - 1).at(0).token;
      runs[s] = {seq[s], c.row0, c.n, anchor[s]};
      requests[s] = {seq[s], pos[s], anchor[s], 3};
    }
    proposals = draft->advance({RowSource::decode, 0, rows}, runs, requests, sampler);
    for (const auto &p : proposals) require(p.tokens.size() == 3, "short draft after page growth");
  }
  require((sampler.hits > 0) == (paired && !trace), "unexpected draft replay");
  Checkpoints cp{m};
  for (uint32_t s : {0u, 1u}) {
    sampler.result.cells[s] = nemochonk::draft_cells(m, s);
    sampler.result.checkpoints[s] = cp.save(s, pos[s]);
  }
  return std::move(sampler.result);
}

// Rewind the GDP state after each step. At the same position the next KV write
// replaces the previous trial's cell before attention can read it.
void batches(Model &m, Trace &trace, const char *path) {
  constexpr uint32_t writers = STEP_NARROW_ROWS;
  std::vector<int32_t> tokens(2339);
  std::ifstream file(path, std::ios::binary);
  require(bool(file.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(int32_t))), "long tokens");
  Checkpoints cp{m};
  std::array<State, writers> before, after;
  std::array<StepIn, writers> rows;
  std::array<size_t, writers> solo;
  std::array<uint32_t, writers> misses;
  m.kv_need(m.kv_pages());
  for (uint32_t s = 0; s < writers; ++s) {
    // Six equal prefixes exercise a resident group larger than the four-member product.
    const uint32_t length = s == 0 ? 2338 : s == 1 ? 127 : 27;
    std::vector<uint32_t> pages(length / KV_PAGE_CELLS + 1);
    std::iota(pages.begin(), pages.end(), s * m.pages_per_slot());
    m.reset_slot(s);
    m.set_pages(s, 0, pages.data(), uint32_t(pages.size()));
    for (uint32_t pos = 0; pos < length;) {
      const auto r = row_at(s, pos, tokens[pos], tokens);
      Model::PromptRun run{s, pos, tokens.data() + pos, std::min(m.prompt_chunk(), length - pos), r.p1, r.p2, r.p3};
      trace.record(m.prompt_runs(&run, 1));
      pos += run.n;
    }
    rows[s] = row_at(s, length, tokens[length], tokens);
    before[s] = cp.save(s, length);
    solo[s] = trace.record(m.step(&rows[s], 1));
    misses[s] = m.last_stats().misses;
    after[s] = cp.save(s, length + 1);
  }
  for (uint32_t n = 2; n <= writers; ++n) {
    std::array<StepIn, writers> plan;
    uint32_t expected = 0;
    for (uint32_t r = 0; r < n; ++r) {
      const auto s = (r + 1) % n;
      plan[r] = rows[s];
      cp.restore(s, rows[s].pos, before[s]);
      expected += misses[s];
    }
    const auto start = trace.record(m.step(plan.data(), n), n);
    require(expected && expected == m.last_stats().misses, "missing or miscounted CPU ranks");
    for (uint32_t r = 0; r < n; ++r) {
      const auto s = plan[r].slot;
      require(cp.save(s, rows[s].pos + 1) == after[s], "batch GDP state for slot " + std::to_string(s));
      trace.comparisons.emplace_back(solo[s], start + r);
    }
    std::printf("batch width=%u misses=%u GDP bytes match solo\n", n, expected);
  }
}

template <typename F>
void invalid(F f) {
  try {
    f();
  } catch (const std::logic_error &) {
    return;
  }
  throw std::runtime_error("accepted invalid window operation");
}

void windows(Model &m, Trace &trace, const char *path, uint32_t slots) {
  using nemochonk::target_cells;
  constexpr uint32_t prefix = nemochonk::MQA::budget - 1;
  require(!nemochonk::native_draft(m).drafting() && m.pages_per_slot() * KV_PAGE_CELLS == prefix + 9, "verification configuration");
  std::vector<int32_t> tokens(prefix + 1);
  std::ifstream file(path, std::ios::binary);
  require(bool(file.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(int32_t))), "prompt tokens");
  Checkpoints cp{m};
  struct Run {
    uint32_t slot, pos, depth, accept;
    State base, accepted, cells, final, final_cells;
    std::vector<StepIn> greedy, forced;
    std::vector<size_t> solo, proposed;
    uint32_t misses;
  };
  std::vector<Run> runs(slots);
  for (uint32_t s = 0; s < slots; ++s) {
    auto &r = runs[s];
    r.slot = s;
    r.pos = s ? 27 : prefix;
    m.reset_slot(s);
    // Reverse the page pairs, keeping the logical parity of each index shard.
    std::vector<uint32_t> pages(m.pages_per_slot());
    for (uint32_t i = 0; i < pages.size(); ++i) pages[i] = (s + 1) * m.pages_per_slot() - 2 - (i & ~1u) + i % 2;
    m.set_pages(s, 0, pages.data(), pages.size());
    cp.mappings.push_back(pages);
    Model::PromptRun prompt{s, 0, tokens.data(), r.pos, -1, -1, -1};
    trace.record(m.prompt_runs(&prompt, 1));
    r.base = cp.save(s, r.pos);
  }
  auto serial = [&](Run &r, uint32_t depth, uint32_t accept) {
    r.depth = depth;
    r.accept = accept;
    r.misses = 0;
    r.greedy.clear();
    r.solo.clear();
    cp.restore(r.slot, r.pos, r.base);
    auto row = row_at(r.slot, r.pos, tokens[r.pos], tokens);
    for (uint32_t i = 0; i <= depth + 1; ++i) {
      r.greedy.push_back(row);
      const auto id = trace.record(m.step(&row, 1));
      r.solo.push_back(id);
      if (i <= accept) r.misses += m.last_stats().misses;
      if (i == accept) {
        r.accepted = cp.save(r.slot, row.pos + 1);
        r.cells = target_cells(m, r.slot);
        require(r.cells.size() == size_t(row.pos + 1) * 8 * cell_bytes(m), "valid cell bytes");
      }
      row = row_after(row, trace.rows[id].front().token);
    }
    r.final = cp.save(r.slot, row.pos);
    r.final_cells = target_cells(m, r.slot);
    r.forced.assign(r.greedy.begin(), r.greedy.begin() + accept + 1);
    r.proposed.assign(r.solo.begin(), r.solo.begin() + accept + 1);
    // Run the rejected continuation independently too. Its cells remain dirty on rewind.
    if (accept < depth) {
      cp.restore(r.slot, r.pos + accept + 1, r.accepted);
      for (uint32_t i = accept + 1; i <= depth; ++i) {
        r.forced.push_back(row_after(r.forced.back(), r.greedy[i].token ^ 1));
        r.proposed.push_back(trace.record(m.step(&r.forced.back(), 1)));
        r.misses += m.last_stats().misses;
      }
    }
    cp.restore(r.slot, r.pos, r.base);
  };
  auto trial = [&](uint32_t depth, uint32_t accept) {
    serial(runs[0], depth, accept);
    if (slots == 2) serial(runs[1], 3, 3 - accept);
    std::vector<StepIn> plan;
    std::vector<CommitRun> commits(slots);
    uint32_t misses = 0;
    for (uint32_t s = slots; s-- > 0;) {
      auto &r = runs[s];
      commits[s] = {r.accept + 1, r.pos, s, uint32_t(plan.size())};
      plan.insert(plan.end(), r.forced.begin(), r.forced.end());
      misses += r.misses;
    }
    const uint32_t n = plan.size();
    auto broken = plan;
    ++broken.back().pos;
    invalid([&] { m.step(broken.data(), n, true); });
    if (slots == 2) {
      broken = plan;
      broken.back().slot = 1;
      invalid([&] { m.step(broken.data(), n, true); });
    }
    const auto first = trace.record(m.step(plan.data(), n, true), n);
    require(m.last_stats().misses == misses, "window miss count");
    for (const auto &r : runs) {
      const auto start = first + commits[r.slot].row0;
      for (uint32_t i = 0; i <= r.depth; ++i) trace.comparisons.emplace_back(r.proposed[i], start + i);
      uint32_t a = 0;
      while (a < r.depth && trace.rows[start + a].front().token == r.forced[a + 1].token) ++a;
      require(a == r.accept && trace.rows[start + a].front().token == r.greedy[a + 1].token, "correction or bonus");
    }
    invalid([&] { m.save_slot(0, cp.buffer); });
    invalid([&] { m.load_slot(0, cp.buffer); });
    invalid([&] { m.step(plan.data(), n, true); });
    invalid([&] { m.commit_runs(nullptr, slots); });
    invalid([&] { m.commit_runs(commits.data(), slots - 1); });
    auto bad = commits;
    auto reject = [&] { invalid([&] { m.commit_runs(bad.data(), slots); }); bad = commits; };
    bad.back().n = 0;
    reject();
    bad.back().n = UINT32_MAX;
    reject();
    ++bad.back().pos0;
    reject();
    ++bad.back().row0;
    reject();
    bad.back().slot = slots;
    reject();
    if (slots == 2) {
      bad.back() = bad.front();
      reject();
      m.commit_runs(commits.data(), slots);
    } else {
      m.commit(0, prefix, accept + 1);
    }
    invalid([&] { m.commit_runs(commits.data(), slots); });
    for (const auto &r : runs) {
      require(cp.save(r.slot, r.pos + r.accept + 1) == r.accepted, "accepted GDP/history");
      require(target_cells(m, r.slot) == r.cells, "accepted KV/index");
      // Consume the correction or bonus, overwrite the entire tail and read past it.
      for (uint32_t i = r.accept + 1; i <= r.depth + 1; ++i)
        trace.comparisons.emplace_back(r.solo[i], trace.record(m.step(&r.greedy[i], 1)));
      require(cp.save(r.slot, r.pos + r.depth + 2) == r.final, "continued GDP/history");
      require(target_cells(m, r.slot) == r.final_cells, "continued KV/index");
    }
    std::printf("window slots=%u rows=%u depth=%u accepted=%u peer=%u misses=%u GDP/history/KV/index OK\n",
                slots, n, depth, accept, slots == 2 ? runs[1].accept : 0, misses);
  };
  if (slots == 1) {
    for (uint32_t d = 1; d <= 3; ++d)
      for (uint32_t a = 0; a <= d; ++a) trial(d, a);
    trial(7, 1);
    StepIn past{0, prefix + 9, tokens.back()};
    invalid([&] { m.step(&past, 1, true); });
    cp.restore(0, prefix, runs[0].base);
    const auto &rows = runs[0].greedy;
    trace.comparisons.emplace_back(runs[0].solo[0], trace.record(m.step(rows.data(), 1)));
    trace.comparisons.emplace_back(runs[0].solo[1], trace.record(m.step(rows.data() + 1, 1)));
    auto over = std::vector<StepIn>(rows.begin() + 2, rows.end());
    over.push_back(past);
    invalid([&] { m.step(over.data(), STEP_MAX_ROWS, true); });
    require(cp.save(0, prefix + 2) == runs[0].accepted, "context overflow changed state");
  } else {
    trial(3, 0);
    trial(3, 2);
    trial(1, 1);
  }
}
// Reconstruct the independent three-stream replay input from the target trace,
// before any readout, row gather, commit or shifted-token handling.
struct Replay {
  static constexpr size_t width = 3 * 3072;
  std::vector<uint16_t> residual;
  std::vector<int32_t> tokens;
  std::array<size_t, 3> predictions{};
  State cells;

  void append(const Trace &trace, uint32_t trailing, const int32_t *ids, uint32_t n) {
    const auto path = trace.dir / "residuals.bin";
    std::ifstream file(path, std::ios::binary);
    file.seekg(fs::file_size(path) - trailing * width * 2);
    const auto start = residual.size();
    residual.resize(start + n * width);
    require(bool(file.read(reinterpret_cast<char *>(residual.data() + start), n * width * 2)), "target trace");
    tokens.insert(tokens.end(), ids, ids + n);
  }

  void check(Model &m, Trace &trace) const {
    State fresh;
    const auto n = uint32_t(tokens.size() - 1);
    require(residual.size() == n * width && cells.size() == n * cell_bytes(m), "draft replay size");
    const auto start = trace.record(nemochonk::replay_draft(m, residual.data(), tokens.data(), n, fresh), 3);
    require(cells.size() == fresh.size(), "draft replay byte count");
    const auto diff = std::mismatch(cells.begin(), cells.end(), fresh.begin());
    if (diff.first != cells.end())
      throw std::runtime_error("draft K/V/index differ from full replay at " + std::to_string(n) +
                               " rows, byte " + std::to_string(diff.first - cells.begin()) +
                               ": live " + std::to_string(*diff.first) + ", replay " + std::to_string(*diff.second));
    for (size_t j = 0; j < 3; ++j) trace.comparisons.emplace_back(predictions[j], start + j);
    std::printf("full replay rows=%u live_bytes=%zu K/V and index exact\n", n, cells.size());
  }
};

void histories(Model &m, Trace &trace, const char *path) {
  using nemochonk::draft_cells;
  Checkpoints cp{m};
  require(cp.bytes == 28409856 + 6144 + 4 && !nemochonk::native_draft(m).drafting(), "draft checkpoint or serving");
  std::vector<int32_t> tokens(2056);
  std::ifstream file(path, std::ios::binary);
  require(bool(file.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * 4)), "long tokens");
  const uint32_t pages = m.pages_per_slot();
  for (uint32_t s : {0u, 1u}) {
    m.reset_slot(s);
    auto &ids = cp.mappings.emplace_back(pages);
    for (uint32_t p = 0; p < pages; ++p) ids[p] = (s + 1) * pages - 2 - (p & ~1u) + p % 2;
    m.set_pages(s, 0, ids.data(), s ? pages : 512);
  }
  const auto &a = cp.mappings[0];
  const auto &b = cp.mappings[1];
  std::array<Replay, 2> runs;
  Model::PromptRun first{0, 0, tokens.data(), 2020, -1, -1, -1};
  trace.record(m.prompt_runs(&first, 1));
  runs[0].append(trace, first.n, tokens.data(), first.n);
  require(draft_cells(m, 0).size() == 2019 * cell_bytes(m), "missing early prompt pairs");
  Model::PromptRun pieces[]{{1, 0, tokens.data(), 27, -1, -1, -1},
                            {0, 2020, tokens.data() + 2020, 27, -1, -1, -1}};
  trace.record(m.prompt_runs(pieces, 2), 2);
  runs[1].append(trace, 54, tokens.data(), 27);
  runs[0].append(trace, 27, tokens.data() + 2020, 27);
  std::array<uint32_t, 2> pos{2047, 27};
  std::vector<Replay> references;
  // Save all three predictions in slot order while reversing the feedback gather twice.
  auto extend = [&](size_t start) {
    for (uint32_t s : {0u, 1u}) {
      runs[s].cells = draft_cells(m, s);
      runs[s].predictions[0] = start + s;
    }
    StepIn rows[]{{1, pos[1], trace.rows[start + 1][0].token}, {0, pos[0], trace.rows[start][0].token}};
    const uint32_t reverse[]{1, 0}, bad[]{1, 1};
    invalid([&] { nemochonk::native_draft(m).mtp_drafts(rows, 2, bad); });
    const auto second = trace.record(nemochonk::native_draft(m).mtp_drafts(rows, 2, reverse), 2);
    for (uint32_t s : {0u, 1u}) {
      runs[s].predictions[1] = second + 1 - s;
      rows[s] = {s, pos[s] + 1, trace.rows[second + 1 - s][0].token};
    }
    if (pos[0] == 2047) {
      invalid([&] { nemochonk::native_draft(m).mtp_drafts(rows, 2, reverse); });
      m.set_pages(0, 512, a.data() + 512, pages - 512);
    }
    const auto third = trace.record(nemochonk::native_draft(m).mtp_drafts(rows, 2, reverse), 2);
    invalid([&] { nemochonk::native_draft(m).mtp_draft(0, pos[0] + 2, 1, 0); });
    for (uint32_t s : {0u, 1u}) {
      runs[s].predictions[2] = third + s;
      require(runs[s].cells == draft_cells(m, s), "feedback changed committed cells");
      references.push_back(runs[s]);
    }
  };
  StepIn tails[]{{1, 26, tokens[27]}, {0, 2046, tokens[2047]}};
  for (uint32_t s : {0u, 1u}) runs[s].tokens.push_back(tokens[pos[s]]);
  nemochonk::native_draft(m).draft_start(0, 2039);
  trace.record(nemochonk::native_draft(m).mtp_catchup_prompt(tails, 1, 27, {0}));
  StepIn tail[8];
  for (uint32_t i = 0; i < 8; ++i) tail[i] = {0, 2039 + i, tokens[2040 + i]};
  const auto solo = trace.record(nemochonk::native_draft(m).mtp_catchup_prompt(tail, 8, 54, {7}));
  const uint32_t src[]{26, 53};
  const auto start = trace.record(nemochonk::native_draft(m).mtp_catchup(tails, 2, {1, 0}, src), 2);
  trace.comparisons.emplace_back(solo, start);
  trace.comparisons.emplace_back(solo - 1, start + 1);
  extend(start);
  auto window = [&](uint32_t left, uint32_t right) {
    const uint32_t accepted[]{left, right};
    StepIn plan[8];
    CommitRun commits[2];
    for (uint32_t s : {0u, 1u}) {
      const auto row = 4 * (1 - s);
      commits[s] = {accepted[s] + 1, pos[s], s, row};
      plan[row] = {s, pos[s], runs[s].tokens.back()};
      for (uint32_t j = 1; j <= 3; ++j)
        plan[row + j] = {s, pos[s] + j, trace.rows[runs[s].predictions[j - 1]][0].token};
    }
    const auto path = trace.dir / "residuals.bin";
    const auto before = fs::file_size(path);
    const auto base = trace.record(m.step(plan, 8, true), 8);
    require(fs::file_size(path) == before + 8 * Replay::width * sizeof(uint16_t), "target window trace layout");
    CommitRun bad[]{commits[0], commits[0]};
    invalid([&] { m.commit_runs(bad, 2); });
    bad[1] = commits[1];
    bad[1].n = 5;
    invalid([&] { m.commit_runs(bad, 2); });
    for (uint32_t s : {0u, 1u}) require(draft_cells(m, s) == runs[s].cells, "invalid commit wrote history");
    m.commit_runs(commits, 2);
    invalid([&] { m.commit_runs(commits, 2); });
    std::vector<StepIn> shifted;
    std::vector<uint32_t> from, keep;
    for (const auto &c : commits) {
      auto &run = runs[c.slot];
      run.tokens.pop_back();
      for (uint32_t j = 0; j < c.n; ++j) {
        const auto i = c.row0 + j;
        run.append(trace, 8 - i, &plan[i].token, 1);
        const auto next = j + 1 < c.n ? plan[i + 1].token : trace.rows[base + i][0].token;
        shifted.push_back({c.slot, plan[i].pos, next});
        from.push_back(i);
      }
      keep.push_back(shifted.size() - 1);
      run.tokens.push_back(shifted.back().token);
      pos[c.slot] += c.n;
    }
    auto wrong = from;
    wrong.back() = wrong.front();
    invalid([&] { nemochonk::native_draft(m).mtp_catchup(shifted.data(), shifted.size(), keep, wrong.data()); });
    invalid([&] { nemochonk::native_draft(m).mtp_catchup(shifted.data(), shifted.size(), {keep[0], keep[0]}, from.data()); });
    extend(trace.record(nemochonk::native_draft(m).mtp_catchup(shifted.data(), shifted.size(), keep, from.data()), 2));
    std::printf("native proposals forced acceptance=%u,%u reordered catch-up and feedback OK\n", left, right);
  };
  window(0, 3);
  window(2, 1);

  // Restore an aligned checkpoint with a shared head and two private tails.
  const auto saved = cp.save(0, pos[0]);
  const auto live = draft_cells(m, 0);
  const auto boundary = pos[0] + 1;
  StepIn last{0, pos[0], runs[0].tokens.back()};
  trace.record(m.step(&last, 1));
  const auto fork = cp.save(0, boundary);
  const auto prefix = draft_cells(m, 0);
  require(boundary == 2052, "aligned checkpoint");
  m.reset_slot(1);
  require(draft_cells(m, 1).empty(), "reset kept draft history");
  std::memcpy(cp.buffer, fork.data(), cp.bytes);
  m.load_slot(1, cp.buffer);
  StepIn next{1, boundary, tokens[boundary]};
  invalid([&] { m.step(&next, 1); });
  m.set_pages(1, 0, a.data(), boundary / 4);
  m.set_pages(1, boundary / 4, &b.back(), 1);
  invalid([&] { m.step(&next, 1); });
  m.copy_cells(a[512], b[512], 4);
  m.set_pages(1, 512, &b[512], 1);
  require(draft_cells(m, 1) == prefix, "aligned prefix copy");
  const auto branch = trace.record(m.step(&next, 1));
  const auto branch_cells = draft_cells(m, 1);
  next.slot = 0;
  next.token ^= 1;
  trace.record(m.step(&next, 1));
  require(draft_cells(m, 1) == branch_cells && draft_cells(m, 0) != branch_cells, "fork isolation");
  m.reset_slot(1);
  cp.restore(0, boundary, fork);
  next.token ^= 1;
  trace.comparisons.emplace_back(branch, trace.record(m.step(&next, 1)));
  require(draft_cells(m, 0) == branch_cells, "fork replay");
  cp.restore(0, pos[0], saved);
  m.copy_cells(a[512], b[512], 3);
  m.set_pages(0, 512, &b[512], 1);
  trace.record(m.step(&last, 1));
  require(draft_cells(m, 0) == prefix && live == prefix, "partial page deferred replay");
  StepIn end[4];
  for (uint32_t j = 0; j < 4; ++j) end[j] = {0, boundary + j, tokens[boundary + j]};
  trace.record(m.step(end, 4, true), 4);
  m.commit(0, boundary, 4);
  const StepIn final{0, 2055, trace.rows.back()[0].token};
  const uint32_t index = 3;
  trace.record(nemochonk::native_draft(m).mtp_catchup(&final, 1, {0}, &index));
  invalid([&] { nemochonk::native_draft(m).mtp_draft(0, 2056, 1, 0); });
  require(draft_cells(m, 0).size() == 2056 * cell_bytes(m), "context end");
  std::puts("checkpoint, aligned/partial copy, reset, reuse, isolation, unmapped and context limits OK");
  m.reset_slot(0);
  m.set_pages(0, 0, a.data(), pages);
  for (const auto &run : references) run.check(m, trace);
}
}  // namespace

int main(int argc, char **argv) try {
  require(argc >= 3 && argc <= 6, "usage: nemochonk_slots MODEL_DIR PROFILE [cards [mtp|share|dflash DIR|long-tokens.bin [window-slots]]]");
  engine::Options opt;
  if (const char *pieces = std::getenv("NANO_TEST_ARENA_PIECES")) {
    const auto n = std::stoul(pieces);
    require(n <= UINT32_MAX, "invalid arena piece count");
    opt.arena_huge_pieces = uint32_t(n);
    opt.hugetlb_arena = n != 0;
  }
  if (std::getenv("NANO_TEST_CHECKPOINT_HUGE")) {
    opt.checkpoint_huge_bytes = 1ull << 30;
    opt.huge_fallback_bytes = 0;
  }
  opt.max_cards = opt.slots = 2;
  if (argc >= 4) {
    require(std::string_view(argv[3]).size() == 1 && argv[3][0] >= '1' && argv[3][0] <= '0' + int(kMaxCards),
            "expected 1 to 8 cards");
    opt.max_cards = uint32_t(argv[3][0] - '0');
  }
  opt.routing_profile = argv[2];
  if (std::getenv("NANO_TEST_STREAM")) opt.kv_resident = 8;
  opt.prompt_chunk = 256;
  if (argc == 5 && std::string(argv[4]) == "share") {
    opt.max_ctx = 8192;
    opt.adapt_swaps = opt.share_kv = true;
    opt.draft_dir = argv[1];
    auto model = nemochonk::open(engine::SafetensorsSource(argv[1]), opt);
    const auto opened = check_model(*model, opt);
    require(model->drafter(), "missing NextN head");
    const auto initial = model->experts_cached();
    model->swap_round(64, engine::SwapMode::idle);
    model->kv_need(model->kv_pages());
    const auto full = model->experts_cached();
    require(full < initial, "need a profile with enough host experts to lend KV blocks");
    model->kv_need(0);
    // The first round schedules uploads into the released blocks. The next publishes them.
    model->swap_round(64, engine::SwapMode::idle);
    require(model->experts_cached() == full, "published a pending refill");
    const auto applied = model->swap_round(64, engine::SwapMode::idle);
    require(applied && *applied > 0, "released KV did not return to experts");
    const auto before = model->info();
    model->sleep();
    model->wake();
    const auto after = check_model(*model, opt);
    for (uint32_t c = 0; c < opened.cards; ++c) {
      require(before.expert_budget[c] == opened.expert_budget[c], "refill changed expert budget");
      require(after.expert_budget[c] == before.expert_budget[c], "wake counted borrowed KV as expert budget");
    }
    require(model->experts_cached() == initial, "wake changed cache capacity");
    std::printf("Nano KV sharing: %u cached, %u with full KV, %u refills, %u after wake\n", initial, full, *applied,
                model->experts_cached());
    return 0;
  }
  if (argc == 6 && std::string(argv[4]) == "dflash") {
    opt.draft_dir = argv[5];
    opt.max_ctx = 4096;
    opt.adapt_swaps = opt.share_kv = false;
    auto model = nemochonk::open(engine::SafetensorsSource(argv[1]), opt);
    check_model(*model, opt);
    const uint32_t window = shared::read_dflash_config(opt.draft_dir).shape.sliding_window;
    const auto vocab = shared::DraftVocab::read(opt.draft_dir, model->info().vocab);
    dflash_window(*model, 1, window, 0, vocab);
    dflash_window(*model, 2, window, 3, vocab);
    model->sleep();
    model->wake();
    dflash_window(*model, 3, window, 0, vocab);
    dflash_window(*model, 4, window, 3, vocab);
    return 0;
  }
  const bool serving = argc == 5 && std::string(argv[4]) == "mtp";
  if (serving) opt.draft_dir = argv[1];
  else if (argc == 5) opt.slots = STEP_NARROW_ROWS;
  opt.max_ctx = 4096;
  const bool history = argc == 6 && std::string(argv[5]) == "history";
  if (argc == 6) {
    require(history || std::string(argv[5]) == "1" || std::string(argv[5]) == "2", "window slots");
    opt.slots = history ? 2 : argv[5][0] - '0';
    opt.max_ctx = 2056;
    opt.prompt_chunk = history ? 2056 : 2048;
  }
  if (argc <= 4) {
    slots(engine::SafetensorsSource(argv[1]), opt);
    return 0;
  }
  Trace trace;
  trace.start(history);
  const engine::SafetensorsSource source(argv[1]);
  auto model = argc == 6 ? engine::nemochonk::open_verifier(source, opt, history) : engine::nemochonk::open(source, opt);
  const auto info = check_model(*model, opt);
  if (serving) {
    prompt_windows(*model, trace);
    const auto ref = serving_drafts(*model, &trace);
    model.reset();
    require(!unsetenv("NANO_TRACE_DIR") && !unsetenv("NANO_AUDIT_STATE"), "disable tracing");
    require(!setenv("NANO_BENCH", "1", 1), "enable chain log");
    model = engine::nemochonk::open(source, opt);
    compare_replay(ref, serving_drafts(*model, nullptr));
  } else if (argc == 6) {
    std::printf("device_B=%zu,%zu\n", size_t(info.device_bytes[0]), size_t(info.device_bytes[1]));
    if (history)
      histories(*model, trace, argv[4]);
    else
      windows(*model, trace, argv[4], opt.slots);
  } else
    batches(*model, trace, argv[4]);
  model.reset();
  trace.verify(info.vocab, opt.candidates);
  if (serving)
    std::puts("Nano MTP: page growth, partial commits, verification windows and all three draft heads OK");
  else if (argc == 6)
    std::printf("Nano windows: %zu full logits comparisons, %zu candidate lists OK\n", trace.comparisons.size(),
                trace.rows.size());
  else
    std::printf("Nano batches: %u cards, permuted slots, mixed prefixes, misses and full logits OK\n", info.cards);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "nemochonk_slots: %s\n", e.what());
  return 1;
}

// Compare uninterrupted Nano execution with checkpoint forks on the same placement.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "load/safetensors.h"
#include "models/nemochonk/gdp.h"
#include "models/nemochonk/model.h"
#include "models/nemochonk/mqa.h"
#include "step.h"

namespace {
using namespace engine;
using State = std::vector<uint8_t>;
using Batch = std::vector<std::vector<Candidate>>;
namespace fs = std::filesystem;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

struct Trace {
  fs::path dir;
  Batch rows;
  std::vector<std::pair<size_t, size_t>> comparisons;

  ~Trace() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  void start() {
    auto path = (fs::temp_directory_path() / "nano-slots-XXXXXX").string();
    require(mkdtemp(path.data()), "cannot create trace directory");
    dir = path;
    // Keep the head outputs without writing every trunk layer to disk.
    fs::create_symlink("/dev/null", dir / "residuals.bin");
    require(!setenv("NANO_TRACE_DIR", dir.c_str(), 1) && !setenv("NANO_AUDIT_STATE", "1", 1), "trace setup");
  }

  size_t record(const Batch &batch, size_t count = 1) {
    require(batch.size() == count, "wrong batch size");
    const auto first = rows.size();
    rows.insert(rows.end(), batch.begin(), batch.end());
    return first;
  }

  void verify(uint32_t vocab, uint32_t k) const {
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
    for (const auto &[a, b] : comparisons)
      require(!std::memcmp(logits[a].data(), logits[b].data(), vocab * sizeof(float)),
              "logits differ at rows " + std::to_string(a) + " and " + std::to_string(b));
  }
};

struct Checkpoints {
  Model &m;
  size_t bytes = m.slot_state_bytes();
  uint8_t *buffer = static_cast<uint8_t *>(m.alloc_pinned(bytes));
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
    std::memcpy(buffer, state.data(), bytes);
    m.load_slot(slot, buffer);
    require(save(slot, pos) == state, "checkpoint round trip");
  }
};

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

// Rewind the GDP state after each step. At the same position the next KV write
// replaces the previous trial's cell before attention can read it.
void batches(Model &m, Trace &trace, const char *path) {
  constexpr uint32_t writers = STEP_MAX_ROWS;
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
}  // namespace

int main(int argc, char **argv) try {
  require(argc >= 3 && argc <= 5, "usage: nemochonk_slots MODEL_DIR PROFILE [cards [long-tokens.bin]]");
  engine::Options opt;
  opt.max_cards = opt.slots = 2;
  if (argc >= 4) {
    require(std::string(argv[3]) == "1" || std::string(argv[3]) == "2", "expected 1 or 2 cards");
    opt.max_cards = uint32_t(argv[3][0] - '0');
  }
  if (argc == 5) opt.slots = STEP_MAX_ROWS;
  opt.max_ctx = 4096;
  opt.prompt_chunk = 256;
  opt.routing_profile = argv[2];
  Trace trace;
  trace.start();
  const engine::SafetensorsSource source(argv[1]);
  auto model = engine::nemochonk::open(source, opt);
  const auto info = model->info();
  require(info.cards == opt.max_cards && info.vocab == 262144 && model->prompt_chunk() == opt.prompt_chunk,
          "unexpected Nano configuration");
  for (uint32_t i = 0; i < info.cards; ++i) require(info.device_bytes[i] != 0, "empty card");
  if (argc == 5)
    batches(*model, trace, argv[4]);
  else
    exercise(*model, trace);
  model.reset();
  trace.verify(info.vocab, opt.candidates);
  if (argc == 5)
    std::printf("Nano batches: %u cards, permuted slots, mixed prefixes, misses and full logits OK\n", info.cards);
  else
    std::printf("Nano slots: %u cards, checkpoint, page reuse, isolation and logits OK\n", info.cards);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "nemochonk_slots: %s\n", e.what());
  return 1;
}

// Level 1 (docs/TESTING.md): the C ABI's engine thread on a model of the test's own. No card. The model notes which
// thread makes each call and whether two calls overlap, which the model's lists do not allow
// (docs/adr/0077-one-thread-uses-the-cards.md). It skips on a CPU that lacks a feature of the tests' ggml build, as
// open_engine refuses one (cpu_features_test).
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "fake_model.h"
#include "api/open_engine.h"
#include "cpu/features.h"
#include "engine_api.h"
#include "ze/ze.h"

#define EXPECT(cond, ...)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      std::exit(1);                                             \
    }                                                           \
  } while (0)

namespace {

using namespace engine;

using test::Call;
using test::FakeModel;

FakeModel *fake = nullptr;
uint64_t next_state_bytes = 16;
uint32_t fake_cards = 1;
uint64_t fake_layout = 0;

std::unique_ptr<Model> open_fake(const std::string &, const Options &opt) {
  auto m = std::make_unique<FakeModel>(opt, fake_cards);
  m->state_bytes = next_state_bytes;
  m->layout = fake_layout;
  fake = m.get();
  return m;
}

// Plans that ended before the wait that counts them asked for them: a poll may return more events than the wait wants.
uint32_t carried_ended = 0, carried_errors = 0;

engine_ctx *open_test_engine(uint32_t slots, uint32_t max_ctx, uint32_t checkpoints, uint32_t flags = 0) {
  engine_config c{};
  c.flags = flags;
  c.model_path = "fake";
  c.slots = slots;
  c.max_ctx = max_ctx;
  c.checkpoints = checkpoints;
  carried_ended = carried_errors = 0;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  return e;
}

void admit(engine_ctx *e, uint32_t slot, const std::vector<int32_t> &prompt, uint32_t max_tokens) {
  engine_settings s{};
  s.max_tokens = max_tokens;
  EXPECT(engine_admit(e, slot, &s, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "admit %u: %s", slot,
         engine_last_error(e));
  EXPECT(engine_admit_images(e, slot, nullptr, 0) == ENGINE_OK, "admit_images %u: %s", slot, engine_last_error(e));
}

// A plan that decodes `slot` and maps its logical pages [0, map) to pages first, first + 1, ...
void submit(engine_ctx *e, uint32_t slot, uint32_t map = 0, uint32_t first = 0) {
  std::vector<engine_page_change> pages;
  for (uint32_t i = 0; i < map; i++) pages.push_back({slot, i, first + i, 0, 0});
  engine_step_plan p{};
  p.nslots = 1;
  p.slots[0] = slot;
  p.npages = (uint32_t)pages.size();
  p.pages = pages.data();
  EXPECT(engine_submit(e, &p) == ENGINE_OK, "submit: %s", engine_last_error(e));
}

// Waits for n plans to end, counting those an earlier wait read past its n; returns how many of them ended with an
// error.
uint32_t wait_plans(engine_ctx *e, uint32_t n) {
  uint32_t ended = 0, errors = 0;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (ended < n) {
    if (carried_ended) {
      const uint32_t take = std::min(carried_ended, n - ended);
      const uint32_t bad = std::min(carried_errors, take);
      ended += take;
      errors += bad;
      carried_ended -= take;
      carried_errors -= bad;
      continue;
    }
    EXPECT(std::chrono::steady_clock::now() < until, "no plan ended in 30 s");
    engine_wait(e, 100);
    engine_event ev[64];
    uint32_t got = 0;
    EXPECT(engine_poll(e, ev, 64, &got) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < got; i++) {
      if (ev[i].kind != ENGINE_EVENT_STEP && ev[i].kind != ENGINE_EVENT_ERROR) continue;
      carried_ended++;
      carried_errors += ev[i].kind == ENGINE_EVENT_ERROR;
    }
  }
  return errors;
}

// The index of the first call `what` on slot at or after `from`; -1 when none.
int find_call(const std::vector<Call> &calls, const char *what, uint32_t slot, size_t from = 0) {
  for (size_t i = from; i < calls.size(); i++)
    if (calls[i].what == what && calls[i].slot == slot) return (int)i;
  return -1;
}

void test_fixed_work_trace() {
  auto trace = [](uint32_t flags) {
    engine_ctx *e = open_test_engine(2, 64, 0, flags);
    admit(e, 0, {1, 2, 3}, 2);
    engine_stats stats{};
    EXPECT(engine_read_stats(e, &stats) == ENGINE_OK, "stats");
    for (uint32_t i = 0; i < 2; ++i) {
      const uint64_t before = stats.plan_hash;
      submit(e, 0, i == 0 ? 2 : 0);
      EXPECT(wait_plans(e, 1) == 0 && engine_read_stats(e, &stats) == ENGINE_OK, "decode");
      EXPECT(flags ? stats.plan_hash != before : stats.plan_hash == 0, "unexpected trace");
    }
    engine_close(e);
    return stats.plan_hash;
  };
  trace(0);
  EXPECT(trace(ENGINE_CONFIG_FIXED_WORK) == trace(ENGINE_CONFIG_FIXED_WORK), "plan hash depends on timing");
}

void test_live_placement() {
  static std::vector<StepIn> history;
  static uint32_t opened, active, pinned, restored;
  static bool fail, partial_release;
  struct Moving final : FakeModel {
    Options opts;
    Moving(const Options &o, uint32_t cards) : FakeModel(o, cards), opts(o) { ++active; }
    ~Moving() override {
      --active;
      if (partial_release) ze::Retirement::note(ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE);
      ze::Retirement::note(ZE_RESULT_SUCCESS, true);
    }
    std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool w, StepInput input) override {
      history.insert(history.end(), rows, rows + n);
      return FakeModel::step(rows, n, w, input);
    }
    void *alloc_pinned(size_t n) override {
      ++pinned;
      return FakeModel::alloc_pinned(n);
    }
    void free_pinned(void *p) override {
      --pinned;
      FakeModel::free_pinned(p);
    }
    void load_slot(uint32_t, const uint8_t *data) override {
      EXPECT(data[0] == 1 && data[state_bytes - 1] == 1, "checkpoint bytes");
      ++restored;
    }
    std::unique_ptr<Model> replace(Migration &move) override {
      EXPECT(!overlap && move.positions[0] == history.size() && move.positions[1] == UINT32_MAX, "not drained");
      EXPECT(move.tables[0].size() == 3 && move.tables[1].empty(), "live page counts");
      EXPECT(move.tables[0][0] == (move.target.cards == 2 ? 2u : 0u), "old page order survived");
      auto next = std::make_unique<Moving>(move.options(opts), move.target.cards);
      if (fail) ze::check(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, "simulated transfer");
      // The transfer succeeded but a retiring list could not be destroyed.
      if (move.target.cards == 1) ze::Retirement::note(ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE);
      next->layout = move.target.cards;
      next->alloc_checkpoints(move.checkpoints.size(), state_bytes, move.converted);
      for (size_t i = 0; i < move.checkpoints.size(); ++i)
        if (move.checkpoints[i]) std::memcpy(move.converted[i], move.checkpoints[i], state_bytes);
      return next;
    }
  };
  engine_config c{};
  c.model_path = "resident";
  c.slots = 2;
  c.max_ctx = 64;
  c.checkpoints = 2;
  engine_ctx *e = nullptr;
  engine_info info{};
  auto opener = [](const std::string &, const Options &o) -> std::unique_ptr<Model> {
    ++opened;
    return std::make_unique<Moving>(o, 1);
  };
  EXPECT(open_engine(&c, &info, &e, opener) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  engine_rank ranks[2]{};
  std::strcpy(ranks[0].pci, "0000:02:00.0");
  std::strcpy(ranks[1].pci, "0000:01:00.0");
  std::vector<uint32_t> ids(info.kv_pages, ENGINE_NO_PAGE);
  engine_target t{};
  t.ranks = ranks;
  t.pages = t.old_pages = info.kv_pages;
  t.page_map = ids.data();
  t.workspace = 64u << 20;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_BAD_ARGUMENT, "removed the last device");
  admit(e, 0, {1, 2, 3}, 5);
  submit(e, 0, 3);
  t.cards = t.classes = 2;
  ids[0] = 2;
  ids[1] = 3;
  ids[2] = 4;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_OK, "pair: %s", engine_last_error(e));
  EXPECT(info.cards == 2 && info.checkpoint_layout == 2 && active == 1 && pinned == 2, "pair ownership");
  EXPECT(info.release_confirmed, "context release unconfirmed");
  EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "save");
  submit(e, 0);
  t.cards = t.classes = 1;
  std::fill(ids.begin(), ids.end(), ENGINE_NO_PAGE);
  ids[2] = ids[3] = 0;
  ids[4] = 2;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_BAD_ARGUMENT, "accepted overlapping pages");
  ids[3] = 1;
  fail = true;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_ERROR, "accepted a failed transfer");
  EXPECT(active == 1 && info.cards == 2 && pinned == 2, "failure changed active graph");
  fail = false;
  submit(e, 0);
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_OK, "single: %s", engine_last_error(e));
  EXPECT(info.cards == 1 && !info.device_bytes[1] && active == 1 && pinned == 2, "release was premature");
  EXPECT(!info.release_confirmed, "context close hid a teardown error");
  t.cards = t.classes = 2;
  ids[0] = 2;
  ids[1] = 3;
  ids[2] = 4;
  ids[3] = ids[4] = ENGINE_NO_PAGE;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_ERROR && std::strstr(engine_last_error(e), "unconfirmed"),
         "accepted another move with unknown device ownership");
  for (uint32_t i = 3; i < 7; ++i) submit(e, 0);
  EXPECT(engine_checkpoint(e, 0, 1) == ENGINE_OK, "drain");
  engine_event events[64]{};
  uint32_t got = 0, tokens = 0, steps = 0, done = 0;
  EXPECT(engine_poll(e, events, 64, &got) == ENGINE_OK, "poll");
  for (uint32_t i = 0; i < got; ++i) {
    const auto &ev = events[i];
    EXPECT(ev.kind != ENGINE_EVENT_ERROR, "plan failed: %s", engine_last_error(e));
    if (ev.kind == ENGINE_EVENT_TOKEN) {
      EXPECT(ev.token == 7 && ev.value == 3 + tokens, "token order");
      ++tokens;
    }
    if (ev.kind == ENGINE_EVENT_STEP) ++steps;
    if (ev.kind == ENGINE_EVENT_DONE) ++done;
  }
  EXPECT(tokens == 5 && done == 1 && steps == 7 && history.size() == 7,
         "events: %u tokens %u done %u steps %zu positions", tokens, done, steps, history.size());
  for (size_t i = 0; i < history.size(); ++i)
    EXPECT(history[i].pos == i && history[i].token == (i < 3 ? int(i + 1) : 7), "history at %zu", i);
  admit(e, 1, {1, 2, 9}, 1);
  EXPECT(engine_restore(e, 1, 0) == ENGINE_OK && restored == 1, "lost checkpoint");
  engine_close(e);
  EXPECT(!active && opened == 1 && !pinned, "reopened the model or leaked memory");

  // Even a failed attempt can leave driver objects on a proposed card. The
  // original model still works; a subsequent success cannot vouch for these handles.
  history.clear();
  EXPECT(open_engine(&c, &info, &e, opener) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  admit(e, 0, {1, 2, 3}, 2);
  submit(e, 0, 3);
  fail = partial_release = true;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_ERROR && std::strstr(engine_last_error(e), "unconfirmed"),
         "failed transfer hid incomplete cleanup of its target");
  fail = partial_release = false;
  EXPECT(engine_reshard(e, &t, &info) == ENGINE_ERROR && std::strstr(engine_last_error(e), "unconfirmed"),
         "another move after incomplete rollback cleanup");
  for (uint32_t i = 1; i < 4; ++i) submit(e, 0);
  EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK && history.size() == 4, "old placement stopped serving");
  EXPECT(history[3].pos == 3 && history[3].token == 7, "lost the pending decode token");
  engine_close(e);
  EXPECT(!active && opened == 2 && !pinned, "rollback leaked state");
}

// Admit hands the reset to the engine thread, which does it, then the images, before the slot's first step.
void test_reset_before_first_plan() {
  engine_ctx *e = open_test_engine(2, 64, 0);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 0, {1, 2, 3}, 2);
  EXPECT(find_call(fake->calls(), "reset", 0) < 0, "admit reset the slot on the caller's thread");
  submit(e, 0, 2);
  EXPECT(wait_plans(e, 1) == 0, "the plan failed: %s", engine_last_error(e));
  const std::vector<Call> calls = fake->calls();
  const int r = find_call(calls, "reset", 0), im = find_call(calls, "images", 0), st = find_call(calls, "step", 0);
  EXPECT(r >= 0 && im > r && st > im, "reset %d, images %d, step %d: not in that order", r, im, st);
  EXPECT(calls[r].thread != caller && calls[r].thread == calls[st].thread, "the reset ran off the engine thread");
  EXPECT(calls[im].thread == calls[st].thread, "the images were set off the engine thread");
  submit(e, 0);
  EXPECT(wait_plans(e, 1) == 0, "the second plan failed");
  EXPECT(find_call(fake->calls(), "reset", 0, (size_t)r + 1) < 0, "the slot was reset twice");
  engine_close(e);
}

// A reset that fails ends the next plan with ENGINE_EVENT_ERROR, which the scheduler takes as the engine's failure.
void test_reset_error_is_an_event() {
  engine_ctx *e = open_test_engine(1, 64, 0);
  fake->fail_reset = true;
  admit(e, 0, {1, 2}, 2);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 1, "a failed reset did not end its plan with an error");
  EXPECT(std::string(engine_last_error(e)) == "reset failed", "the error says \"%s\"", engine_last_error(e));
  fake->fail_reset = false;
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  admit(e, 0, {1, 2}, 2);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 0, "the plan after a failed reset failed: %s", engine_last_error(e));
  engine_close(e);
}

// Admits while the engine thread runs plans for another slot: no model call overlaps another, and the caller's thread
// makes none.
void test_admits_beside_plans() {
  engine_ctx *e = open_test_engine(2, 4096, 0);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 1, {1}, 100000);
  submit(e, 1, 4096 / KV_PAGE_CELLS);
  submit(e, 1);
  const uint32_t rounds = 200;
  for (uint32_t i = 0; i < rounds; i++) {
    admit(e, 0, {1, 2}, 2);
    submit(e, 1);
    EXPECT(wait_plans(e, 1) == 0, "a plan failed: %s", engine_last_error(e));
    EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  }
  EXPECT(wait_plans(e, 2) == 0, "a plan failed: %s", engine_last_error(e));
  EXPECT(!fake->overlap, "two model calls overlapped");
  uint32_t resets = 0;
  for (const Call &c : fake->calls()) {
    EXPECT(c.thread != caller, "the caller's thread called %s", c.what.c_str());
    resets += c.what == "reset" && c.slot == 0;
  }
  EXPECT(resets > 0 && resets <= rounds, "%u resets of slot 0 in %u admits", resets, rounds);
  engine_close(e);
}

// Restore waits for the engine thread, then does the slot's handed-over work itself before it loads the checkpoint, so
// the reset never overwrites what the checkpoint gave.
void test_restore_sets_up_first() {
  engine_ctx *e = open_test_engine(2, 64, 1);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 1, {1, 2, 3, 4, 5}, 1);
  submit(e, 1, 2);
  submit(e, 1);
  submit(e, 1);
  EXPECT(wait_plans(e, 3) == 0, "a plan failed: %s", engine_last_error(e));
  EXPECT(engine_checkpoint(e, 1, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
  admit(e, 0, {1, 2, 3, 9, 9}, 2);
  fake->clear();
  EXPECT(engine_restore(e, 0, 0) == ENGINE_OK, "restore: %s", engine_last_error(e));
  std::vector<Call> calls = fake->calls();
  const int r = find_call(calls, "reset", 0), ld = find_call(calls, "load", 0);
  EXPECT(r >= 0 && ld > r, "reset %d, load %d: not in that order", r, ld);
  EXPECT(calls[r].thread == caller, "restore left the reset to the engine thread, after the load");
  submit(e, 0, 2, 2);
  EXPECT(wait_plans(e, 1) == 0, "the plan after restore failed: %s", engine_last_error(e));
  EXPECT(find_call(fake->calls(), "reset", 0, (size_t)ld + 1) < 0, "the slot was reset after the restore");
  EXPECT(!fake->overlap, "two model calls overlapped");
  engine_close(e);
}

void test_plan_bounds_and_wake_failure() {
  struct Probe : FakeModel {
    using FakeModel::FakeModel;
    uint32_t high = 0;
    bool fail_free = false, fail_wake = false;
    void kv_need(uint32_t n, uint32_t) override { high = n; }
    void sleep() override {
      if (fail_wake) throw std::runtime_error("cleanup failed");
    }
    void wake() override {
      if (fail_wake) throw std::runtime_error("load failed");
    }
    void free_checkpoints(std::vector<uint8_t *> &ptrs) override {
      FakeModel::free_checkpoints(ptrs);
      if (fail_free) throw std::runtime_error("unpin failed");
    }
  };
  auto opener = [](const std::string &, const Options &opt) -> std::unique_ptr<Model> {
    auto m = std::make_unique<Probe>(opt);
    fake = m.get();
    return m;
  };
  engine_config c{};
  c.model_path = "probe";
  c.slots = 1;
  c.checkpoints = 1;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, opener) == ENGINE_OK, "open probe");
  auto &probe = static_cast<Probe &>(*fake);
  engine_step_plan p{};
  p.kv_free = probe.kv_pages();
  p.nslots = 1;
  p.slots[0] = UINT32_MAX;
  EXPECT(engine_submit(e, &p) == ENGINE_BAD_ARGUMENT, "accepted bad decode slot");
  p.slots[0] = 0;
  p.npieces = 1;
  p.pieces[0].slot = 1;
  EXPECT(engine_submit(e, &p) == ENGINE_BAD_ARGUMENT, "accepted bad prompt slot");
  p.nslots = p.npieces = 0;
  engine_page_change change{0, 0, ENGINE_NO_PAGE, 9, UINT32_MAX};
  p.npages = 1;
  p.pages = &change;
  auto run = [&](uint32_t high) {
    EXPECT(engine_submit(e, &p) == ENGINE_OK && !wait_plans(e, 1), "plan: %s", engine_last_error(e));
    EXPECT(probe.high == high, "KV demand %u instead of %u", probe.high, high);
  };
  run(0);
  change.page = 6;
  change.cells = 0;
  run(7);
  p.npages = 0;
  p.pages = nullptr;
  p.nslots = 1;
  run(7);
  admit(e, 0, {1}, 1);
  run(0);
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  p.npages = 1;
  p.pages = &change;
  run(7);

  probe.fail_free = true;
  EXPECT(engine_sleep(e) == ENGINE_ERROR && engine_submit(e, &p) == ENGINE_ERROR, "submission after failed unpin");
  probe.fail_wake = true;
  EXPECT(engine_wake(e, nullptr) == ENGINE_ERROR && std::string(engine_last_error(e)) == "load failed",
         "wake cleanup hid primary error");
  probe.fail_free = probe.fail_wake = false;
  EXPECT(engine_wake(e, nullptr) == ENGINE_OK, "retry: %s", engine_last_error(e));
  p.npages = 0;
  p.pages = nullptr;
  run(0);
  engine_close(e);
}

void test_private_prefix_tail() {
  engine_page_change pages[] = {{0, 0, 0, 0, 0}, {0, 1, 1, 0, 0}, {0, 0, ENGINE_NO_PAGE, 0, 0},
                                {0, 0, 2, 0, KV_PAGE_CELLS}};
  engine_step_plan plan{};
  plan.pages = pages;
  plan.npages = 4;
  engine_ctx *e = open_test_engine(1, 64, 0);
  EXPECT(engine_submit(e, &plan) == ENGINE_BAD_ARGUMENT, "accepted a full-page copy without a private tail");
  engine_close(e);

  struct Shifted : FakeModel {
    using FakeModel::FakeModel;
    bool private_prefix_tail() const override { return true; }
    void unmap_pages(uint32_t slot, uint32_t first) override {
      EXPECT(slot == 0 && first == 0, "wrong unmap");
      unmapped = true;
    }
    void set_pages(uint32_t slot, uint32_t first, const uint32_t *p, uint32_t n) override {
      EXPECT(unmapped && slot == 0 && first == 0 && n == 1 && p[0] == 2, "wrong remap after unmap");
      FakeModel::set_pages(slot, first, p, n);
    }
    bool unmapped = false;
  };
  engine_config c{};
  c.model_path = "shifted";
  c.slots = 1;
  c.max_ctx = 64;
  engine_info info{};
  auto opener = [](const std::string &, const Options &opt) -> std::unique_ptr<Model> {
    auto m = std::make_unique<Shifted>(opt);
    fake = m.get();
    return m;
  };
  EXPECT(open_engine(&c, &info, &e, opener) == ENGINE_OK && info.private_prefix_tail == 1, "private tail at open");
  EXPECT(engine_submit(e, &plan) == ENGINE_OK && wait_plans(e, 1) == 0, "full-page copy: %s", engine_last_error(e));
  const auto calls = fake->calls();
  const int copy = find_call(calls, "cells", 0);
  EXPECT(copy >= 0 && find_call(calls, "pages", 0) > copy, "no full-page copy before remap");
  engine_close(e);
}

// A page can change its physical number within its class; both file types need the same context and card layout.
void test_disk_files_check_layout() {
  fake_cards = 3;
  char dir[] = "/tmp/engine-thread-test-XXXXXX";
  EXPECT(mkdtemp(dir) != nullptr, "mkdtemp");
  const std::string pages_file = std::string(dir) + "/pages";
  const std::string ck_file = std::string(dir) + "/checkpoint";

  {
    engine_ctx *e = open_test_engine(1, 64, 1);
    admit(e, 0, {1, 2, 3, 4, 5}, 1);
    submit(e, 0, 2);
    EXPECT(wait_plans(e, 1) == 0, "plan failed: %s", engine_last_error(e));
    EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
    const uint32_t src[2] = {0, 1};
    EXPECT(engine_save_pages(e, src, 2, pages_file.c_str()) == ENGINE_OK, "save pages: %s", engine_last_error(e));
    EXPECT(engine_save_checkpoint(e, 0, ck_file.c_str()) == ENGINE_OK, "save ck: %s", engine_last_error(e));
    engine_close(e);
  }
  // The checkpoint file's count, after magic, abi, cards, state bytes and max_ctx (CheckpointFileHead).
  uint32_t ntokens = 0;
  {
    std::FILE *f = std::fopen(ck_file.c_str(), "rb");
    EXPECT(f && std::fseek(f, 28, SEEK_SET) == 0 && std::fread(&ntokens, 4, 1, f) == 1 && ntokens > 0,
           "checkpoint file head");
    if (f) std::fclose(f);
  }
  {
    engine_ctx *e = open_test_engine(1, 64, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_OK, "load pages: %s", engine_last_error(e));
    EXPECT(fake->backed == 4, "kv_back saw top 4, got %u", fake->backed);
    EXPECT(fake->page_data[2] == std::vector<uint8_t>(8, 1) && fake->page_data[3] == std::vector<uint8_t>(8, 2),
           "loaded page bytes differ");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens + 1) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another count");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_OK, "load ck: %s", engine_last_error(e));
    engine_close(e);
  }
  {
    engine_ctx *e = open_test_engine(1, 128, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_BAD_ARGUMENT, "page file of another context");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another context");
    engine_close(e);
  }
  {
    fake_layout = 42;
    engine_ctx *e = open_test_engine(1, 64, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_BAD_ARGUMENT, "page file of another layout");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another layout");
    engine_close(e);
  }
  fake_layout = 0;
  fake_cards = 1;
  ::unlink(pages_file.c_str());
  ::unlink(ck_file.c_str());
  ::rmdir(dir);
}

// While engine_save_checkpoint writes unlocked, drop, checkpoint and sleep return ENGINE_BUSY without racing.
void test_checkpoint_busy_blocks_drop_and_sleep() {
  char dir[] = "/tmp/engine-thread-fifo-XXXXXX";
  EXPECT(mkdtemp(dir) != nullptr, "mkdtemp");
  const std::string fifo = std::string(dir) + "/ck.fifo";
  EXPECT(::mkfifo(fifo.c_str(), 0600) == 0, "mkfifo");

  next_state_bytes = 2ull << 20;
  engine_ctx *e = open_test_engine(1, 64, 1);
  next_state_bytes = 16;
  admit(e, 0, {1, 2, 3, 4}, 1);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 0, "plan failed: %s", engine_last_error(e));
  EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");

  const int rfd = ::open(fifo.c_str(), O_RDONLY | O_NONBLOCK);
  EXPECT(rfd >= 0, "open fifo read");
  engine_status save_status = ENGINE_ERROR;
  std::thread writer([&] { save_status = engine_save_checkpoint(e, 0, fifo.c_str()); });

  bool started = false;
  for (int i = 0; i < 500; i++) {
    struct pollfd pfd{rfd, POLLIN, 0};
    if (::poll(&pfd, 1, 10) > 0 && (pfd.revents & POLLIN)) {
      started = true;
      break;
    }
  }
  EXPECT(started, "writer did not open the fifo");
  EXPECT(engine_drop(e, 0) == ENGINE_BUSY, "drop while saving");
  EXPECT(engine_sleep(e) == ENGINE_BUSY, "sleep while saving");

  std::vector<uint8_t> sink(65536);
  for (;;) {
    struct pollfd pfd{rfd, POLLIN, 0};
    EXPECT(::poll(&pfd, 1, 5000) > 0, "fifo reader timed out");
    const ssize_t k = ::read(rfd, sink.data(), sink.size());
    if (k == 0) break;
    EXPECT(k > 0 || errno == EAGAIN, "fifo read failed");
  }
  writer.join();
  ::close(rfd);
  EXPECT(save_status == ENGINE_OK, "save_checkpoint: %s", engine_last_error(e));
  EXPECT(engine_drop(e, 0) == ENGINE_OK, "drop after save: %s", engine_last_error(e));
  EXPECT(engine_sleep(e) == ENGINE_OK, "sleep after save: %s", engine_last_error(e));
  engine_close(e);
  ::unlink(fifo.c_str());
  ::rmdir(dir);
}

// Exceeding ENGINE_MAX_CARDS fails loudly with the card-limit message, and up to ENGINE_MAX_CARDS cards carry all
// per-card fields across open, sleep and wake.
void test_row_images() {
  struct RowModel final : FakeModel {
    using FakeModel::FakeModel;
    uint32_t image_tokens_max() const override { return 4; }
    ImageShape image_shape() const override { return {10, kNoToken, 588, 2, 12, 13, 110}; }
  };
  engine_config c{};
  c.model_path = "row";
  c.slots = 1;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  auto opener = [](const std::string &, const Options &o) -> std::unique_ptr<Model> {
    return std::make_unique<RowModel>(o);
  };
  engine_info info{};
  EXPECT(open_engine(&c, &info, &e, opener) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  EXPECT(info.image_patch_bytes == 588 && info.image_merge == 2, "encoder patch layout");
  std::vector<uint8_t> pixels(4 * 4 * 588);
  const engine_image im{1, 4, 4, 1, pixels.data()};
  admit(e, 0, {1, 10, 10, 12, 10, 10, 13}, 1);
  EXPECT(engine_admit_images(e, 0, &im, 1) == ENGINE_OK, "four patches, six tokens: %s", engine_last_error(e));
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  admit(e, 0, {1, 10, 10, 10, 10, 10, 13}, 1);
  EXPECT(engine_admit_images(e, 0, &im, 1) == ENGINE_BAD_ARGUMENT, "missing row break");
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  admit(e, 0, {1, 10, 10, 12, 10, 10}, 1);
  EXPECT(engine_admit_images(e, 0, &im, 1) == ENGINE_BAD_ARGUMENT, "missing end");
  engine_close(e);
}

void test_multi_card_abi() {
  engine_config c{};
  c.model_path = "fake";
  c.slots = 1;
  c.max_ctx = 64;
  c.max_cards = ENGINE_MAX_CARDS + 1;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_BAD_ARGUMENT, "over max_cards did not fail");
  const std::string err = engine_last_error(nullptr);
  EXPECT(err.find("vLLM") != std::string::npos && err.find("SGLang") != std::string::npos &&
             err.find("ZE_AFFINITY_MASK") != std::string::npos,
         "unexpected max_cards error: %s", err.c_str());

  c.max_cards = ENGINE_MAX_CARDS;
  fake_cards = ENGINE_MAX_CARDS + 1;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_ERROR, "model over max_cards did not fail");
  EXPECT(std::string(engine_last_error(nullptr)).find("vLLM") != std::string::npos, "unexpected model error: %s",
         engine_last_error(nullptr));

  fake_cards = ENGINE_MAX_CARDS;
  engine_info info{};
  c.card_memory_bytes = 12ull << 30;
  auto limited = [](const std::string &path, const Options &o) {
    EXPECT(o.card_memory(16ull << 30) == 12ull << 30, "large card was not capped");
    EXPECT(o.card_memory(10ull << 30) == 10ull << 30, "small card lost capacity");
    EXPECT(o.reserve_bytes == 1ull << 30, "memory cap changed the default reserve");
    return open_fake(path, o);
  };
  EXPECT(open_engine(&c, &info, &e, limited) == ENGINE_OK, "open 8 cards: %s", engine_last_error(nullptr));
  EXPECT(info.api_version == ENGINE_API_VERSION && info.cards == ENGINE_MAX_CARDS, "info cards=%u", info.cards);
  for (uint32_t i = 0; i < ENGINE_MAX_CARDS; i++) {
    EXPECT(info.device_bytes[i] == (uint64_t)(i + 1) * 1024, "device_bytes[%u]", i);
    EXPECT(info.expert_budget[i] == (uint64_t)(i + 1) * 2048, "expert_budget[%u]", i);
    EXPECT(info.copy_bytes_per_s[i] == (double)(i + 1) * 1e9, "copy_bytes_per_s[%u]", i);
  }
  EXPECT(engine_sleep(e) == ENGINE_OK, "sleep: %s", engine_last_error(e));
  engine_info woke{};
  EXPECT(engine_wake(e, &woke) == ENGINE_OK, "wake: %s", engine_last_error(e));
  for (uint32_t i = 0; i < ENGINE_MAX_CARDS; i++) {
    EXPECT(woke.device_bytes[i] == (uint64_t)(i + 1) * 1024, "wake device_bytes[%u]", i);
    EXPECT(woke.expert_budget[i] == (uint64_t)(i + 1) * 2048, "wake expert_budget[%u]", i);
  }
  engine_close(e);
  fake_cards = 1;
}

}  // namespace

int main() {
  if (const std::string missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty()) {
    std::printf("SKIP: this CPU lacks %s, which the tests' ggml build uses\n", missing.c_str());
    return 77;
  }
  test_live_placement();
  test_reset_before_first_plan();
  test_fixed_work_trace();
  test_reset_error_is_an_event();
  test_admits_beside_plans();
  test_restore_sets_up_first();
  test_plan_bounds_and_wake_failure();
  test_private_prefix_tail();
  test_disk_files_check_layout();
  test_checkpoint_busy_blocks_drop_and_sleep();
  test_row_images();
  test_multi_card_abi();
  std::printf("engine_thread_test: ok\n");
  return 0;
}

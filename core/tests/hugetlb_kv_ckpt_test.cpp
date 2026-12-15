// Reserved huge-page backing for checkpoints and staged KV streaming on both Qwen models.
// Verifies C ABI hugetlb reporting, private huge-page mappings in /proc/self/smaps, sleep/wake slab reacquisition,
// multi-chunk prefill (p_kv16_new + p_kv16_tile), packed short+long prompts (p_short_pack + p_attn_rows_staged),
// decode hits & misses, copy_cells/read_pages/write_pages, and bit-for-bit agreement with ordinary pinned memory.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "engine_api.h"
#ifdef TEST_QWEN4
#include "models/qwen4/model.h"
namespace tested = engine::qwen4;
#else
#include "models/qwen4exp/model.h"
namespace tested = engine::qwen4exp;
#endif
#include "test_util.h"

using namespace engine;

namespace {

uint64_t free_hugepage_bytes() {
  std::ifstream f("/proc/meminfo");
  if (!f) return 0;
  uint64_t free_pages = 0, reserved = 0, page_kib = 0;
  for (std::string line; std::getline(f, line);) {
    if (line.rfind("HugePages_Free:", 0) == 0) {
      std::istringstream ss(line.substr(15));
      ss >> free_pages;
    } else if (line.rfind("HugePages_Rsvd:", 0) == 0) {
      std::istringstream ss(line.substr(15));
      ss >> reserved;
    } else if (line.rfind("Hugepagesize:", 0) == 0) {
      std::istringstream ss(line.substr(13));
      ss >> page_kib;
    }
  }
  return free_pages > reserved ? (free_pages - reserved) * page_kib * 1024ull : 0;
}

void check_private_hugetlb(uint64_t mapped_bytes, uint64_t kv_bytes) {
  std::ifstream f("/proc/self/smaps");
  EXPECT(f.is_open(), "cannot open /proc/self/smaps");
  uint64_t mapped = 0, private_kib = 0, shared_kib = 0;
  uint64_t region = 0;
  for (std::string line; std::getline(f, line);) {
    unsigned long lo, hi;
    char mode[5];
    if (std::sscanf(line.c_str(), "%lx-%lx %4s", &lo, &hi, mode) == 3) {
      region = std::strcmp(mode, "rw-p") == 0 ? hi - lo : 0;
    } else if (region && line.starts_with("VmFlags:")) {
      std::istringstream flags(line);
      for (std::string flag; flags >> flag;)
        if (flag == "ht") mapped += region;
    } else if (region && (line.starts_with("Private_Hugetlb:") || line.starts_with("Shared_Hugetlb:"))) {
      // Linux can charge a private 1 GiB page to Shared_Hugetlb. The VMA mode gives the sharing policy.
      std::istringstream field(line);
      std::string name;
      uint64_t kib;
      EXPECT(field >> name >> kib, "invalid smaps counter: %s", line.c_str());
      (name == "Private_Hugetlb:" ? private_kib : shared_kib) += kib;
    }
  }
  EXPECT(f.eof() && !f.bad(), "incomplete read of /proc/self/smaps");
  std::fprintf(stderr, "smaps: rw-p ht=%lu bytes, Private_Hugetlb=%lu KiB, Shared_Hugetlb=%lu KiB\n",
               mapped, private_kib, shared_kib);
  EXPECT(mapped >= mapped_bytes, "expected at least %lu private huge-page bytes, got %lu", mapped_bytes, mapped);
  // KV uses MAP_POPULATE. The arena may still have untouched pages.
  EXPECT((private_kib + shared_kib) * 1024 >= kv_bytes, "expected at least %lu bytes of huge-page backing", kv_bytes);
}

bool same_candidates(const std::vector<Candidate> &a, const std::vector<Candidate> &b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++) {
    if (a[i].token != b[i].token || std::memcmp(&a[i].logit, &b[i].logit, 4) != 0) return false;
  }
  return true;
}

struct TraceResult {
  std::vector<std::vector<Candidate>> snaps;
  std::vector<uint8_t> ckpt0_bytes;
  std::vector<uint8_t> page0_bytes;
};

TraceResult run_kv_trace(const std::string &path, uint64_t kv_huge_bytes) {
  Options opt;
  opt.hugetlb_arena = true;
  opt.slots = 2;
  opt.max_ctx = 40960;
  opt.kv_resident = 20000;  // 10,000 resident pages (> 8,720 min claims) < 20,480 pool pages
  opt.prompt_chunk = 4096;
  opt.kv_huge_bytes = kv_huge_bytes;
  opt.checkpoint_huge_bytes = kv_huge_bytes ? (2ull << 30) : 0;
  opt.adapt_swaps = false;
  opt.share_kv = false;

  tested::Model model(path, opt);
  const auto &info = model.info();
  if (kv_huge_bytes > 0) {
    if (info.arena_bytes > 0) {
      EXPECT(info.arena_huge_bytes > 0, "expected arena_huge_bytes > 0");
    }
    EXPECT(info.kv_huge_bytes > 0, "expected kv_huge_bytes > 0, got 0");
    EXPECT(info.huge_pages_mapped_bytes >= info.arena_huge_bytes + info.kv_huge_bytes,
           "huge_pages_mapped_bytes too small");
    check_private_hugetlb(info.huge_pages_mapped_bytes, info.kv_huge_bytes);
  } else {
    EXPECT(info.kv_huge_bytes == 0, "expected kv_huge_bytes == 0 in reference run");
  }

  TraceResult res;
  // Seed slot 0 with > 16384 tokens so prefix tile 0 and tile 1 both execute during continuation.
  constexpr uint32_t kSeedLen = 16500;
  std::vector<int32_t> seed(kSeedLen);
  for (uint32_t i = 0; i < kSeedLen; i++) seed[i] = (int32_t)((733u * i + 17u) % 150000u) + 10;

  std::vector<Candidate> last;
  for (uint32_t pos = 0; pos < kSeedLen;) {
    const uint32_t n = std::min<uint32_t>(4096, kSeedLen - pos);
    const int32_t p1 = pos > 0 ? seed[pos - 1] : kNoToken;
    const int32_t p2 = pos > 1 ? seed[pos - 2] : kNoToken;
    last = model.prompt(0, pos, seed.data() + pos, n, p1, p2);
    pos += n;
  }
  res.snaps.push_back(last);

  // Packed multi-run chunk: slot 0 continues past 16384 (long run > 64 -> p_kv16_tile + p_kv16_new),
  // while slot 1 runs a short run (<= PROMPT_SHORT_RUN -> p_short_pack + p_attn_rows_staged).
  std::vector<int32_t> long_cont(96);
  for (uint32_t i = 0; i < long_cont.size(); i++) long_cont[i] = (int32_t)((911u * i + 5u) % 150000u) + 10;
  const std::vector<int32_t> short_run = {120, 450, 890, 1234, 5678, 9012, 345, 678};
  const tested::Model::PromptRun runs[2] = {
      {0, kSeedLen, long_cont.data(), (uint32_t)long_cont.size(), seed.back(), seed[seed.size() - 2]},
      {1, 0, short_run.data(), (uint32_t)short_run.size(), kNoToken, kNoToken},
  };
  auto packed = model.prompt_runs(runs, 2);
  res.snaps.push_back(packed[0]);
  res.snaps.push_back(packed[1]);

  // Decode steps on slot 1 (within idx_cells and kvs -> resident hit) and slot 0.
  int32_t tok0 = packed[0][0].token, p1_0 = long_cont.back();
  int32_t tok1 = packed[1][0].token, p1_1 = short_run.back();
  for (uint32_t d = 0; d < 3; d++) {
    const StepIn batch[2] = {
        {0, kSeedLen + (uint32_t)long_cont.size() + d, tok0, p1_0, long_cont[long_cont.size() - 2]},
        {1, (uint32_t)short_run.size() + d, tok1, p1_1, short_run[short_run.size() - 2]},
    };
    auto step_out = model.step(batch, 2);
    res.snaps.push_back(step_out[0]);
    res.snaps.push_back(step_out[1]);
    p1_0 = tok0;
    tok0 = step_out[0][0].token;
    p1_1 = tok1;
    tok1 = step_out[1][0].token;
  }

  // Test copy_cells + set_pages (forces where[spare_page] = KV_NO_PAGE, triggering nmiss > 0 staged decode doorbell!).
  // Slot 1 is at position 11 (logical page 2 has 3 cells filled: 8, 9, 10), and 2 % page_classes == spare_page % page_classes.
  const uint32_t npp = model.pages_per_slot();
  const uint32_t spare_page = npp + 100;  // unused page on slot 1 with spare_page % page_classes == 2 % page_classes
  model.copy_cells(npp + 2, spare_page, 3);
  model.set_pages(1, 2, &spare_page, 1);
  auto miss_step = model.step(1, (uint32_t)short_run.size() + 3, tok1, p1_1, tok1);
  res.snaps.push_back(miss_step);

  // Test read_pages / write_pages roundtrip and decode after write_pages (also invalidates L.where).
  const uint64_t pb = model.kv_page_bytes();
  const uint32_t p_read[2] = {spare_page, npp + 1};
  res.page0_bytes.resize(2 * pb);
  model.read_pages(p_read, 2, res.page0_bytes.data());
  model.write_pages(p_read, 2, res.page0_bytes.data());
  res.snaps.push_back(model.step(1, (uint32_t)short_run.size() + 4, miss_step[0].token, tok1, p1_1));

  // Verify save_slot / load_slot on checkpoint buffer.
  res.ckpt0_bytes.resize(model.slot_state_bytes());
  model.save_slot(1, res.ckpt0_bytes.data());
  model.reset_slot(1);
  model.load_slot(1, res.ckpt0_bytes.data());
  res.snaps.push_back(model.step(1, (uint32_t)short_run.size() + 5, res.snaps.back()[0].token, miss_step[0].token, tok1));

  return res;
}

void test_c_abi_checkpoints_and_sleep(const std::string &path) {
  engine_config cfg;
  std::memset(&cfg, 0, sizeof cfg);
  cfg.model_path = path.c_str();
  cfg.slots = 2;
  cfg.max_ctx = 40960;
  cfg.checkpoints = 4;
  cfg.kv_resident_cells = 20000;
  cfg.prompt_chunk = 512;
  cfg.flags = ENGINE_CONFIG_HUGETLB;
  cfg.kv_huge_bytes = 2ull << 30;
  cfg.checkpoint_huge_bytes = 2ull << 30;

  engine_ctx *e = nullptr;
  engine_info info;
  EXPECT(engine_open(&cfg, &info, &e) == ENGINE_OK, "engine_open failed: %s", engine_last_error(nullptr));
  EXPECT(info.api_version == ENGINE_API_VERSION, "ABI mismatch");
  if (info.arena_bytes > 0) {
    EXPECT(info.arena_huge_bytes > 0, "C API arena_huge_bytes == 0");
  }
  EXPECT(info.kv_huge_bytes > 0, "C API kv_huge_bytes == 0");
  EXPECT(info.checkpoint_huge_bytes > 0, "C API checkpoint_huge_bytes == 0");
  EXPECT(info.huge_pages_mapped_bytes >= info.arena_huge_bytes + info.kv_huge_bytes + info.checkpoint_huge_bytes,
         "C API huge_pages_mapped_bytes too small");
  std::printf("C ABI open: arena=%.2f GiB, kv=%.2f GiB, ckpt=%.2f GiB, mapped=%.2f GiB\n",
              info.arena_huge_bytes / double(1ull << 30), info.kv_huge_bytes / double(1ull << 30),
              info.checkpoint_huge_bytes / double(1ull << 30), info.huge_pages_mapped_bytes / double(1ull << 30));

  engine_settings s;
  std::memset(&s, 0, sizeof s);
  s.top_k = 1;
  s.top_p = 1.0f;
  s.temperature = 0.0f;
  s.penalty_repeat = 1.0f;
  s.max_tokens = 4;
  s.seed = 1;
  const int32_t prompt[] = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198};
  constexpr uint32_t np = sizeof(prompt) / sizeof(prompt[0]);

  auto step_slot = [&](uint32_t slot, const engine_page_change *changes, uint32_t nchanges, int32_t *tokens_out,
                       uint32_t max_tok) {
    uint32_t n_got = 0;
    bool sent_pages = false;
    while (true) {
      engine_step_plan plan;
      std::memset(&plan, 0, sizeof plan);
      plan.slots[0] = slot;
      plan.nslots = 1;
      plan.kv_free = info.kv_pages;
      if (!sent_pages && nchanges > 0) {
        plan.npages = nchanges;
        plan.pages = changes;
        sent_pages = true;
      }
      EXPECT(engine_submit(e, &plan) == ENGINE_OK, "submit: %s", engine_last_error(e));
      bool step_done = false, req_done = false;
      while (!step_done) {
        EXPECT(engine_wait(e, 60000) == ENGINE_OK, "wait timeout");
        engine_event ev[16];
        uint32_t got = 0;
        EXPECT(engine_poll(e, ev, 16, &got) == ENGINE_OK, "poll");
        for (uint32_t i = 0; i < got; i++) {
          EXPECT(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
          if (ev[i].kind == ENGINE_EVENT_TOKEN && ev[i].slot == slot && n_got < max_tok)
            tokens_out[n_got++] = (int32_t)ev[i].token;
          if (ev[i].kind == ENGINE_EVENT_DONE && ev[i].slot == slot) req_done = true;
          if (ev[i].kind == ENGINE_EVENT_STEP) step_done = true;
        }
      }
      if (req_done) break;
    }
    EXPECT(n_got == max_tok, "expected %u tokens, got %u", max_tok, n_got);
  };

  auto run_one = [&](uint32_t slot, int32_t *tokens_out) {
    engine_page_change changes[8];
    for (uint32_t i = 0; i < 8; i++) changes[i] = {slot, i, slot * info.pages_per_slot + i, 0, 0};
    EXPECT(engine_admit(e, slot, &s, prompt, np) == ENGINE_OK, "admit %u: %s", slot, engine_last_error(e));
    step_slot(slot, changes, 8, tokens_out, 4);
  };

  int32_t tok0[4] = {}, tok_restored[4] = {};
  run_one(0, tok0);
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release 0");

  // Save checkpoint 1 after feeding prompt[0..np-2], then restore it into slot 1 sharing those pages and verify tokens.
  auto s_pre = s;
  s_pre.max_tokens = 1;
  engine_page_change shared_pages[8];
  for (uint32_t i = 0; i < 8; i++) shared_pages[i] = {0, i, i, 0, 0};
  int32_t dummy_tok[1] = {};
  EXPECT(engine_admit(e, 0, &s_pre, prompt, np - 1) == ENGINE_OK, "admit prefix: %s", engine_last_error(e));
  step_slot(0, shared_pages, 8, dummy_tok, 1);
  EXPECT(engine_checkpoint(e, 0, 1) == ENGINE_OK, "checkpoint 1: %s", engine_last_error(e));
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release prefix 0");

  engine_page_change slot1_pages[8];
  for (uint32_t i = 0; i < 8; i++) slot1_pages[i] = {1, i, i, 0, 0};
  EXPECT(engine_admit(e, 1, &s, prompt, np) == ENGINE_OK, "admit restore 1: %s", engine_last_error(e));
  EXPECT(engine_restore(e, 1, 1) == ENGINE_OK, "restore 1 -> slot 1: %s", engine_last_error(e));
  step_slot(1, slot1_pages, 8, tok_restored, 4);
  for (int i = 0; i < 4; i++) EXPECT(tok0[i] == tok_restored[i], "restored token %d differs", i);
  EXPECT(engine_release(e, 1) == ENGINE_OK, "release 1");

  // Sleep & wake: checkpoints slab is released during sleep and re-acquired on wake; kv_huge_bytes stays intact.
  EXPECT(engine_sleep(e) == ENGINE_OK, "sleep: %s", engine_last_error(e));
  engine_info wake_info;
  EXPECT(engine_wake(e, &wake_info) == ENGINE_OK, "wake: %s", engine_last_error(e));
  EXPECT(wake_info.kv_huge_bytes == info.kv_huge_bytes, "kv_huge_bytes changed across sleep/wake");
  EXPECT(wake_info.checkpoint_huge_bytes == info.checkpoint_huge_bytes, "checkpoint_huge_bytes not reacquired on wake");

  int32_t tok_after_wake[4] = {};
  run_one(0, tok_after_wake);
  for (int i = 0; i < 4; i++) EXPECT(tok0[i] == tok_after_wake[i], "post-wake token %d differs", i);
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release after wake");

  engine_close(e);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
#ifdef TEST_QWEN4
  const char *file = std::getenv("QWEN4_35B_GGUF");
  if (!file || !*file) return test::skip("set QWEN4_35B_GGUF");
  if (free_hugepage_bytes() < (8ull << 30)) return test::skip("host has < 8 GiB free reserved huge pages");
  const std::string path = file;
#else
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("set FLASH_MODEL or FLASH_MODEL_DIR");
  if (free_hugepage_bytes() < (32ull << 30)) return test::skip("host has < 32 GiB free reserved huge pages");
#endif
  {
    ze::Runtime rt(1);
    for (const auto &card : rt.cards())
      if (!card.host_flag_polling) return test::skip("staged KV requires host flag polling");
  }
  const TraceResult ref = run_kv_trace(path, 0);
  const TraceResult staged = run_kv_trace(path, 4ull << 30);

  EXPECT(ref.snaps.size() == staged.snaps.size(), "snapshot count mismatch");
  for (size_t i = 0; i < ref.snaps.size(); i++) {
    EXPECT(same_candidates(ref.snaps[i], staged.snaps[i]),
           "snapshot %zu differs between ordinary pinned KV and staged huge-page KV", i);
  }
  EXPECT(ref.ckpt0_bytes == staged.ckpt0_bytes, "checkpoint state bytes differ");
  EXPECT(ref.page0_bytes == staged.page0_bytes, "read_pages bytes differ");

  test_c_abi_checkpoints_and_sleep(path);
  std::printf("PASS: hugetlb_kv_ckpt_test (%zu snapshots verified bit-for-bit)\n", staged.snaps.size());
  return 0;
}

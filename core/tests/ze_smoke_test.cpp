// A kernel built by ocloc runs on every card, and a card waits on an event another card signals: the form of the
// exchanges between the cards. The lists are regular (recorded) lists, submitted in reverse order so that each
// wait is submitted before its signal; an immediate list blocks the host in that case. ENGINE_EXPECT_GPUS=N makes
// it fail unless N cards ran.
#include <cstdlib>
#include <memory>

#include "models/shared/event_decode.h"
#include "test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  const uint32_t n = 1024;
  std::vector<std::unique_ptr<ze::Module>> mods;
  std::vector<std::unique_ptr<ze::List>> lists;
  ze::EventPool events(rt, rt.ncards());
  auto *buf = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t) * rt.ncards()));
  for (uint32_t i = 0; i < n * rt.ncards(); i++) buf[i] = 0xffffffffu;
  for (uint32_t c = 0; c < rt.ncards(); c++) {
    const auto &card = rt.cards()[c];
    std::printf("card %u: %s at %s, %.2f GiB, shared system USM 0x%x\n", c, card.name.c_str(), card.pci.c_str(),
                card.memory / 1073741824.0, card.shared_system);
    mods.push_back(std::make_unique<ze::Module>(rt, c, ze::build_path(ENGINE_KERNEL_DIR) + "/" + card.ip() + "/smoke.bin"));
    lists.push_back(std::make_unique<ze::List>(rt, c, ze::List::regular));
  }
  // Card c writes its slice with bias c; card c > 0 first waits for card c - 1's event.
  for (uint32_t c = rt.ncards(); c-- > 0;) {
    uint32_t *slice = buf + c * n;
    uint32_t bias = 1000 * c;
    auto k = mods[c]->kernel("smoke");
    if (c > 0) lists[c]->wait({events[c - 1]});
    lists[c]->launch(k, {slice, bias}, n / 64, 1, 1, 64, 1, 1, events[c]);
    lists[c]->close();
  }
  for (uint32_t c = rt.ncards(); c-- > 0;) lists[c]->execute();
  for (auto &l : lists) l->synchronize();
  uint32_t bad = 0;
  for (uint32_t c = 0; c < rt.ncards(); c++)
    for (uint32_t i = 0; i < n; i++) bad += buf[c * n + i] != i + 1000 * c;
  EXPECT(bad == 0, "%u values wrong", bad);

  // copy_rows on each card's copy engine, in the prompt path's shape: rows of a wide source pitch into a narrower one.
  {
    const size_t rows = 5, width = 300, sp = 1000, dp = 512;
    auto *src = static_cast<uint8_t *>(rt.alloc_host(rows * sp));
    auto *back = static_cast<uint8_t *>(rt.alloc_host(rows * dp));
    for (size_t i = 0; i < rows * sp; i++) src[i] = (uint8_t)(i * 7 + 3);
    for (uint32_t c = 0; c < rt.ncards(); c++) {
      auto *dev = static_cast<uint8_t *>(rt.alloc_device(c, rows * dp));
      const uint8_t zero = 0;
      ze::List L(rt, c, ze::List::immediate, true);
      L.fill(dev, &zero, 1, rows * dp);
      L.copy_rows(dev, dp, src + 7, sp, width, rows);
      L.copy(back, dev, rows * dp);
      L.synchronize();
      uint32_t wrong = 0;
      for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < dp; i++) wrong += back[r * dp + i] != (i < width ? src[7 + r * sp + i] : 0);
      EXPECT(wrong == 0, "card %u: copy_rows, %u bytes wrong", c, wrong);
      rt.free(dev);
    }
    rt.free(src);
    rt.free(back);
  }
  // Resubmitting one regular list after reset_list() must execute the second recording rather than seeing the old fence.
  {
    auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
    for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
    ze::List L(rt, 0, ze::List::regular);
    uint32_t bias = 3000;
    const ze_kernel_handle_t k = mods[0]->kernel("smoke");
    L.launch(k, {out, bias}, n / 64, 1, 1, 64);
    L.close();
    L.execute();
    L.synchronize();
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + bias;
    EXPECT(wrong == 0, "reset_list run 1: %u values wrong", wrong);

    L.reset_list();
    bias = 7000;
    L.launch(k, {out, bias}, n / 64, 1, 1, 64);
    L.close();
    L.execute();
    L.synchronize();
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + bias;
    EXPECT(wrong == 0, "reset_list run 2: %u values wrong", wrong);
    rt.free(out);
  }
  // A split regular list on a shared out-of-order queue must execute its parts in split order.
  {
    auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
    for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
    ze::Queue q(rt, 0, false, false);
    ze::List L(rt, q);
    const ze_kernel_handle_t k = mods[0]->kernel("smoke");
    const uint32_t b0 = 4000, b1 = 9000;
    L.launch(k, {out, b0}, n / 64, 1, 1, 64);
    L.split();
    L.launch(k, {out, b1}, n / 64, 1, 1, 64);
    L.close();
    L.execute_part(0);
    L.execute_part(1);
    L.synchronize_part(1);
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + b1;
    EXPECT(wrong == 0, "split list ordering: %u values wrong", wrong);
    rt.free(out);
  }
  // A host failure must release every wait and leave the same single-submission list ready for another step.
  {
    using namespace model_ops;
    ze::Queue q(rt, 0, false, false);
    ze::EventPool handoff(rt, 4);
    ze::List L(rt, q);
    auto *rows = static_cast<uint32_t *>(rt.alloc_host(3 * sizeof(uint32_t)));
    auto *dev = static_cast<uint32_t *>(rt.alloc_device(0, sizeof(uint32_t)));
    for (uint32_t mi = 0; mi < 2; mi++) {
      L.copy(rows + mi, dev, sizeof(uint32_t));
      L.signal(handoff[router_ready(mi)]);
      L.wait({handoff[miss_done(mi)]});
      L.copy(dev, rows + mi, sizeof(uint32_t));
    }
    L.copy(rows + 2, dev, sizeof(uint32_t));
    L.close();
    ze::List up(rt, 0, ze::List::immediate);
    for (uint32_t step = 1; step <= 3; step++) {
      for (uint32_t i = 0; i < handoff.size(); i++) ZE_CHECK(zeEventHostReset(handoff[i]));
      rows[0] = rows[1] = rows[2] = 0;
      up.fill(dev, &step, sizeof(step), sizeof(step));
      up.synchronize();
      struct Injected {};
      try {
        run_event_decode(
            1, 0, 2, [&](uint32_t) { L.execute(); }, [&](uint32_t) { L.synchronize(); }, [] {}, [] {},
            [&](uint32_t mi) { handoff.synchronize(router_ready(mi)); },
            [&](uint32_t mi) {
              EXPECT(rows[mi] == step + mi, "step %u: wrong job %u", step, mi);
              if (step == 2) throw Injected{};
              rows[mi]++;
            },
            [&](uint32_t mi) { ZE_CHECK(zeEventHostSignal(handoff[miss_done(mi)])); },
            [] { return ze::queue_stuck(); }, [] { ze::mark_stuck(); });
        EXPECT(step != 2 && rows[2] == step + 2, "step %u: wrong result", step);
      } catch (const Injected &) {
        EXPECT(!ze::queue_stuck(), "failed to drain after an exception");
      }
    }
    rt.free(dev);
    rt.free(rows);
  }
  if (rt.ncards() > 1) {
    ze::Library lib(rt);
    const uint64_t h0 = rt.host_bytes(), d0 = rt.device_bytes(0), d1 = rt.device_bytes(1);
    std::string why;
    const bool ok = rt.peer_access(0, 1, &lib, &why);
    EXPECT(rt.host_bytes() == h0 && rt.device_bytes(0) == d0 && rt.device_bytes(1) == d1,
           "peer_access leaked memory");
    std::printf("peer access 0 <-> 1: %s\n", ok ? "yes" : why.c_str());
  }
  if (const char *e = std::getenv("ENGINE_EXPECT_GPUS"))
    EXPECT(rt.ncards() == (uint32_t)std::atoi(e), "%u cards ran, ENGINE_EXPECT_GPUS=%s", rt.ncards(), e);
  std::printf("PASS: %u card(s)\n", rt.ncards());
  return 0;
}

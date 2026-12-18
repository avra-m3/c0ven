// One prompt pass followed by single-row steps through the shared engine.
#include "engine_api.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(engine_ctx *e, engine_status status, const char *op) {
  if (status != ENGINE_OK)
    throw std::runtime_error(std::string(op) + " (" + std::to_string(status) + "): " + engine_last_error(e));
}

int32_t run(engine_ctx *e, const engine_step_plan &plan, uint32_t step, uint32_t pos, bool sample, bool last) {
  check(e, engine_submit(e, &plan), "submit");
  int32_t token = -1;
  bool done = false;
  for (;;) {
    check(e, engine_wait(e, 600000), "wait");
    engine_event events[8];
    uint32_t n;
    check(e, engine_poll(e, events, 8, &n), "poll");
    for (uint32_t i = 0; i < n; ++i) {
      const auto &ev = events[i];
      switch (ev.kind) {
        case ENGINE_EVENT_PROMPT:
          if (ev.value != pos) throw std::runtime_error("unexpected prompt position");
          break;
        case ENGINE_EVENT_TOKEN:
          if (token != -1 || ev.token < 0 || ev.value != pos) throw std::runtime_error("unexpected token event");
          token = ev.token;
          break;
        case ENGINE_EVENT_DONE:
          if (ev.value != ENGINE_DONE_LENGTH) throw std::runtime_error("unexpected stop reason");
          done = true;
          break;
        case ENGINE_EVENT_STEP:
          if (ev.value != step + 1 || (token >= 0) != sample || done != last)
            throw std::runtime_error("unexpected completion at step " + std::to_string(step));
          return token;
        case ENGINE_EVENT_ERROR:
          throw std::runtime_error(engine_last_error(e));
        default:
          throw std::runtime_error("unexpected engine event " + std::to_string(ev.kind));
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) try {
  if (argc != 6) throw std::invalid_argument("expected model, fixture, output, short|long|greedy, PCI[,PCI]");
  const std::string mode = argv[4];
  const bool greedy = mode == "greedy";
  if (!greedy && mode != "short" && mode != "long") throw std::invalid_argument("invalid mode");
  const uint32_t prompt = mode == "long" ? 2338 : 27;
  const uint32_t steps = greedy ? 64 : (mode == "long" ? 3 : 8);
  const std::filesystem::path dir(argv[2]), out(argv[3]), profile = out / "plan";
  std::vector<int32_t> tokens(greedy ? prompt : prompt + steps - 1);
  std::ifstream input(dir / "tokens.bin", std::ios::binary);
  if (!input.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(int32_t)) ||
      (!greedy && input.peek() != EOF))
    throw std::runtime_error("invalid tokens.bin length");
  std::filesystem::copy_file(dir / "tokens.bin", out / "tokens.bin");
  const char *no_trace = std::getenv("NANO_NO_TRACE");
  const bool trace = !greedy && !(no_trace && std::string(no_trace) == "1");
  if (setenv("NANO_TIMES", (out / "times.tsv").c_str(), 1) ||
      (trace ? setenv("NANO_TRACE_DIR", out.c_str(), 1) : unsetenv("NANO_TRACE_DIR")))
    throw std::runtime_error("cannot set Nano environment");

  const std::string pci = argv[5];
  const uint32_t expected = pci.find(',') == std::string::npos ? 1 : 2;
  engine_card cards[2]{};
  uint32_t count;
  check(nullptr, engine_cards(cards, 2, &count), "cards");
  if (count != expected || std::string(cards[0].pci) + (expected == 2 ? std::string(",") + cards[1].pci : "") != pci)
    throw std::runtime_error("unexpected cards or PCI order");
  engine_config cfg{};
  cfg.model_path = argv[1];
  cfg.routing_profile = profile.c_str();
  cfg.max_cards = expected;
  cfg.slots = 1;
  cfg.cpu_threads = 16;
  cfg.prompt_chunk = mode == "long" ? 2368 : 32;
  cfg.max_ctx = 4096;
  engine_info info{};
  engine_ctx *e = nullptr;
  check(nullptr, engine_open(&cfg, &info, &e), "open");
  std::unique_ptr<engine_ctx, decltype(&engine_close)> ctx(e, engine_close);
  if (info.api_version != ENGINE_API_VERSION || info.cards != expected || info.slots != 1 || info.drafting ||
      info.prompt_chunk < prompt || info.pages_per_slot < cfg.max_ctx / 4 || info.kv_pages < cfg.max_ctx / 4)
    throw std::runtime_error("unexpected engine configuration");
  for (int32_t id : tokens)
    if (static_cast<uint32_t>(id) >= info.vocab) throw std::runtime_error("invalid input token");
  std::cout << "LOADED" << std::endl;
  std::string ready;
  if (!(std::cin >> ready) || ready != "verify") throw std::runtime_error("missing placement confirmation");

  // Decode consumes the rest of the admitted tokens before it samples the first free token.
  engine_settings settings{};
  settings.max_tokens = greedy ? steps : 1;
  check(e, engine_admit(e, 0, &settings, tokens.data(), tokens.size()), "admit");
  std::vector<engine_page_change> pages;
  for (uint32_t i = 0; i < cfg.max_ctx / 4; ++i) pages.push_back({0, i, i, 0, 0});
  std::ofstream times(out / "wall.tsv");
  std::ofstream generated;
  if (greedy) {
    generated.exceptions(std::ios::badbit | std::ios::failbit);
    generated.open(out / "greedy.bin", std::ios::binary);
  }
  times.exceptions(std::ios::badbit | std::ios::failbit);
  times << "step\trows\tinput_id\ttoken_id\twall_ms\n" << std::setprecision(12);
  double prefill = 0, decode = 0;
  int32_t token = -1;
  for (uint32_t step = 0; step < steps; ++step) {
    engine_step_plan plan{};
    if (!step) {
      plan.pages = pages.data();
      plan.npages = pages.size();
      plan.npieces = 1;
      plan.pieces[0] = {0, prompt};
      plan.window_rows = 8;  // Keep the prompt on the prompt path and the fixed suffix out of lookahead.
    } else {
      plan.nslots = 1;
      plan.slots[0] = 0;
    }
    const uint32_t pos = prompt + step;
    const int32_t input_id = greedy && step ? token : tokens[pos - 1];
    const bool last = step + 1 == steps;
    const auto start = std::chrono::steady_clock::now();
    token = run(e, plan, step, pos, greedy || last, last);
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    (step ? decode : prefill) += elapsed.count();
    if (greedy) generated.write(reinterpret_cast<const char *>(&token), sizeof(token));
    times << step << '\t' << (step ? 1 : prompt) << '\t' << input_id << '\t' << token << '\t' << elapsed.count()
          << '\n';
  }
  times.close();
  engine_stats stats{};
  check(e, engine_read_stats(e, &stats), "stats");
  if (stats.prompt_chunks != 1 || stats.prompt_rows != prompt || stats.steps != steps - 1 ||
      stats.step_rows != steps - 1)
    throw std::runtime_error("unexpected prompt or decode counts");
  check(e, engine_release(e, 0), "release");
  if (const auto *mode_name = std::getenv("NANO_PARITY")) {
    std::ofstream record;
    record.exceptions(std::ios::badbit | std::ios::failbit);
    record.open(out / "parity.txt");
    record << mode << ' ' << mode_name << ' ' << pci << '\n';
    record.close();
  }
  std::cout << std::setprecision(12) << "prefill_rows=" << prompt << " prefill_ms=" << prefill
            << " decode_rows=" << steps - 1 << " decode_ms=" << decode << " decode_tps=" << 1000 * (steps - 1) / decode
            << '\n';
  return 0;
} catch (const std::exception &ex) {
  std::cerr << "nemochonk_forward: " << ex.what() << '\n';
  return 1;
}

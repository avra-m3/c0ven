// route_profile <reference dir> <out.tsv> [max tokens [model [placement]]]: reads every reference prompt with its reference
// output through the prompt path and writes how many times each layer routed to each expert, the profile the engine
// chooses its cached experts by (engine_config.routing_profile).
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <cstdlib>
#include <fstream>
#include <string>

#include "api/model.h"
#include "util/json.h"
#include "../core/tests/test_util.h"

using namespace engine;

namespace {
using Sequence = std::pair<std::string, std::vector<int32_t>>;

Sequence sequence(const std::string &line) {
  const auto row = parse_json(line);
  Sequence result{row.at("id").string, {}};
  for (const auto &token : row.at("tokens").array) {
    if (token.kind != Json::Kind::Number || !(token.number >= 0 && token.number <= INT32_MAX) ||
        token.number != int32_t(token.number))
      throw std::runtime_error("invalid reference token");
    result.second.push_back(int32_t(token.number));
  }
  return result;
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc < 3 || argc > 6) {
    std::fprintf(stderr, "usage: route_profile <reference dir> <out.tsv> [max tokens [model [placement]]]\n");
    return 2;
  }
  std::string dir = argv[1];
  size_t cap = argc > 3 ? std::stoul(argv[3]) : 32768;
  std::string path = argc > 4 ? argv[4] : test::model_path();
  EXPECT(cap && cap <= (1u << 20), "invalid maximum token count");
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  std::vector<Sequence> seqs;
  {
    std::ifstream pf(dir + "/prompts.jsonl"), gf(dir + "/llamacpp-3cf0325-IQ3_S-greedy.jsonl");
    std::string line;
    while (std::getline(pf, line)) seqs.push_back(sequence(line));
    while (std::getline(gf, line)) {
      auto [id, out] = sequence(line);
      for (auto &s : seqs)
        if (s.first == id) {
          s.second.insert(s.second.end(), out.begin(), out.end());
        }
    }
  }
  EXPECT(!seqs.empty(), "no prompts in %s/prompts.jsonl", dir.c_str());
  Options opt;
  opt.max_ctx = (uint32_t(cap) + 7) / 8 * 8;
  opt.prompt_chunk = std::min(opt.prompt_chunk, (opt.max_ctx + 63) / 64 * 64);
  opt.profile_routing = true;
  opt.rare_on_cpu = false;
  if (argc > 5) opt.routing_profile = argv[5];
  opt.hugetlb_arena = std::getenv("ENGINE_HUGEPAGES") != nullptr;
  opt.trace = std::getenv("ENGINE_TRACE") != nullptr;
  auto model = open_model(path, opt);
  std::vector<uint32_t> pages(model->pages_per_slot());
  std::iota(pages.begin(), pages.end(), 0u);
  model->kv_need(uint32_t(pages.size()));
  uint64_t total = 0;
  for (auto &[id, seq] : seqs) {
    size_t n = std::min(seq.size(), cap);
    model->reset_slot(0);
    model->set_pages(0, 0, pages.data(), uint32_t(pages.size()));
    for (uint32_t at = 0; at < n;) {
      uint32_t len = uint32_t(std::min<size_t>(model->prompt_chunk(), n - at));
      if (!len) throw std::runtime_error("routing profiles need a prompt path");
      const auto first = row_at(0, at, seq[at], seq);
      Model::PromptRun run{0, at, seq.data() + at, len, first.p1, first.p2, first.p3};
      model->prompt_runs(&run, 1);
      at += len;
    }
    total += n;
    std::printf("%-16s %6zu tokens\n", id.c_str(), n);
  }
  if (opt.trace)
    for (uint32_t c = 0; c < model->info().cards; ++c)
      for (const auto &row : model->prompt_trace(c))
        std::printf("card %u %s %u %.3f ms\n", c, row.kernel.c_str(), row.launches, row.ms);
  auto counts = model->routing_counts();
  const uint32_t width = model->routing_width();
  EXPECT(total && width && !counts.empty() && counts.size() % width == 0, "no routing profile");
  std::ofstream f(argv[2]);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f << "# routing profile: " << total << " tokens (" << dir << "), read by the prompt path\n# layer expert rows\n";
  for (size_t at = 0; at < counts.size(); at += width) {
    if (std::none_of(counts.begin() + at, counts.begin() + at + width, [](uint32_t n) { return n != 0; })) continue;
    for (uint32_t e = 0; e < width; ++e) f << at / width << ' ' << e << ' ' << counts[at + e] << '\n';
  }
  f.close();
  std::printf("wrote %s\n", argv[2]);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "route_profile: %s\n", e.what());
  return 1;
}

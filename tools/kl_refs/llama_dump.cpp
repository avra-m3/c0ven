// Read a KL set with llama.cpp and write its log-probabilities as a C0KLDUMP (REFERENCE_OUTPUTS.md, "The dump
// format"): llama_dump <model.gguf> <tokens.txt> <revision> <step dump> <batch dump>
// tokens.txt holds one segment of token ids a line. The step dump reads one token a decode, the batch dump a
// segment at once with a physical batch of 512.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"

static void check(bool ok, const char *what) {
  if (ok) return;
  std::fprintf(stderr, "failed: %s\n", what);
  std::exit(1);
}

template <class T> static void put(std::ofstream &f, const T *v, size_t n) {
  f.write(reinterpret_cast<const char *>(v), (std::streamsize)(n * sizeof(T)));
}

int main(int argc, char **argv) {
  check(argc == 6, "usage: llama_dump <model> <tokens> <revision> <step dump> <batch dump>");
  constexpr uint32_t K = 1024;
  std::vector<std::vector<llama_token>> set;
  std::ifstream in(argv[2]);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<llama_token> row;
    for (int t; s >> t;) row.push_back(t);
    if (!row.empty()) set.push_back(row);
  }
  check(!set.empty(), "read the tokens");
  ggml_backend_load_all();
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  llama_model *model = llama_model_load_from_file(argv[1], mp);
  check(model, "load the model");
  const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  for (int batch = 0; batch < 2; batch++) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096, cp.n_batch = 1024, cp.n_ubatch = 512, cp.n_seq_max = 1;
    llama_context *ctx = llama_init_from_model(model, cp);
    check(ctx, "make the context");
    std::ofstream f(argv[4 + batch], std::ios::binary);
    const uint32_t hdr[3] = {2, (uint32_t)set.size(), K};
    f.write("C0KLDUMP", 8);
    put(f, hdr, 3);
    f.write(argv[3], 40);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> order(vocab);
    std::vector<float> lps(K);
    for (const auto &tok : set) {
      const uint32_t seg[2] = {0, (uint32_t)tok.size() - 1};
      put(f, seg, 2);
      llama_memory_clear(llama_get_memory(ctx), true);
      double nll = 0;
      auto score = [&](const float *lg, llama_token target) {
        check(lg, "read the logits");
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [&](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
        const double mx = lg[order[0]];
        double sum = 0;
        for (int i = 0; i < vocab; i++) sum += std::exp((double)lg[i] - mx);
        const double lse = mx + std::log(sum);
        const float lp = (float)(lg[target] - lse);
        nll -= lp;
        for (uint32_t k = 0; k < K; k++) lps[k] = (float)(lg[order[k]] - lse);
        put(f, &target, 1), put(f, &lp, 1), put(f, order.data(), K), put(f, lps.data(), K);
      };
      llama_batch b = llama_batch_init((int32_t)tok.size(), 0, 1);
      for (size_t i = 0; i < tok.size(); i++) {
        const int j = batch ? (int)i : 0;
        b.token[j] = tok[i], b.pos[j] = (llama_pos)i, b.n_seq_id[j] = 1, b.seq_id[j][0] = 0, b.logits[j] = 1;
        b.n_tokens = j + 1;
        if (batch) continue;
        check(llama_decode(ctx, b) == 0, "decode a step");
        if (i + 1 < tok.size()) score(llama_get_logits_ith(ctx, 0), tok[i + 1]);
      }
      if (batch) {
        check(llama_decode(ctx, b) == 0, "decode a batch");
        for (size_t i = 0; i + 1 < tok.size(); i++) score(llama_get_logits_ith(ctx, (int32_t)i), tok[i + 1]);
      }
      llama_batch_free(b);
      std::printf("%s segment perplexity %.4f\n", batch ? "batch" : "step", std::exp(nll / (double)(tok.size() - 1)));
      std::fflush(stdout);
    }
    f.close();
    check(!f.fail(), "write the dump");
    std::printf("%s pass %.1f s\n", batch ? "batch" : "step",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    llama_free(ctx);
  }
  llama_model_free(model);
  return 0;
}

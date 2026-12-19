// Replay a split target trace. The final input token is the target's own greedy choice.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "load/safetensors.h"
#include "models/nemochonk/model.h"

int main(int argc, char **argv) try {
  if (argc != 5) throw std::invalid_argument("expected model, target trace, output, short|long");
  const std::filesystem::path source(argv[2]), out(argv[3]);
  const std::string mode(argv[4]);
  const uint32_t rows = mode == "short" ? 27 : mode == "long" ? 2338 : 0;
  if (!rows || setenv("NANO_TRACE_DIR", argv[3], 1)) throw std::runtime_error("invalid draft replay");
  std::vector<int32_t> tokens(rows + 1);
  std::vector<uint16_t> residual(size_t(rows) * 3 * 3072);
  auto read = [&](const char *file, size_t offset, void *dst, size_t bytes) {
    std::ifstream f(source / file, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.seekg(offset);
    f.read(static_cast<char *>(dst), bytes);
  };
  read("tokens.bin", 0, tokens.data(), rows * 4);
  read("greedy.bin", 0, &tokens[rows], 4);
  read("residuals.bin", 71 * residual.size() * 2, residual.data(), residual.size() * 2);
  engine::Options opt;
  opt.max_cards = 2;
  opt.max_ctx = 8704;
  opt.prompt_chunk = 2368;
  opt.routing_profile = out / "plan";
  auto top = engine::nemochonk::replay_draft(engine::SafetensorsSource(argv[1]), opt, residual.data(),
                                              tokens.data(), rows);
  if (top.size() != opt.candidates) throw std::runtime_error("short draft candidate list");
  std::ofstream f(out / "candidates.bin", std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  for (auto c : top) {
    f.write(reinterpret_cast<const char *>(&c.token), 4);
    f.write(reinterpret_cast<const char *>(&c.logit), 4);
  }
  f.close();
  std::printf("rows=%u next=%d draft=%d candidates=%zu\n", rows, tokens.back(), top.front().token, top.size());
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}

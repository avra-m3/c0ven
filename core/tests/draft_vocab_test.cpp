#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "models/shared/draft_vocab.h"

namespace {

void write_u32(const std::filesystem::path &path, const std::vector<uint32_t> &vals) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(vals.data()), static_cast<std::streamsize>(vals.size() * sizeof(uint32_t)));
}

void expect_throw(const std::filesystem::path &dir, uint32_t vocab) {
  bool threw = false;
  try {
    (void)engine::shared::DraftVocab::read(dir, vocab);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  if (!threw) std::abort();
}

}  // namespace

int main() {
  using engine::shared::DraftVocab;
  const auto dir = std::filesystem::temp_directory_path() / "c0ven_shared_draft_vocab_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  auto empty = DraftVocab::read(dir, 100);
  assert(empty.ids.empty());
  assert(empty.slice(20, 30).offset == 20 && empty.slice(20, 30).count == 30);
  assert(empty.token(42) == 42);

  write_u32(dir / "draft-vocab.u32", {3, 10, 49, 50, 99});
  auto v = DraftVocab::read(dir, 100);
  assert(v.ids.size() == 5);
  assert(v.slice(0, 50).offset == 0 && v.slice(0, 50).count == 3);
  assert(v.slice(50, 50).offset == 3 && v.slice(50, 50).count == 2);
  assert(v.token(0) == 3 && v.token(4) == 99);

  write_u32(dir / "draft-vocab.u32", {10, 10});
  expect_throw(dir, 100);
  write_u32(dir / "draft-vocab.u32", {10, 100});
  expect_throw(dir, 100);

  std::filesystem::remove_all(dir);
  return 0;
}

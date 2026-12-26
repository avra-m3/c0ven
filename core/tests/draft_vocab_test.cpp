#include <unistd.h>

#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "models/shared/draft_vocab.h"
#include "test_util.h"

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
  auto tmp = (std::filesystem::temp_directory_path() / "draft-vocab.XXXXXX").string();
  EXPECT(::mkdtemp(tmp.data()), "cannot create temporary directory");
  const std::filesystem::path dir(tmp);

  auto empty = DraftVocab::read(dir, 100);
  EXPECT(empty.ids.empty(), "unexpected vocabulary map");
  EXPECT(empty.slice(20, 30).offset == 20 && empty.slice(20, 30).count == 30, "wrong unfiltered slice");
  EXPECT(empty.token(42) == 42, "wrong identity mapping");

  write_u32(dir / "draft-vocab.u32", {3, 10, 49, 50, 99});
  auto v = DraftVocab::read(dir, 100);
  EXPECT(v.ids.size() == 5, "wrong vocabulary size");
  EXPECT(v.slice(0, 50).offset == 0 && v.slice(0, 50).count == 3, "wrong first shard");
  EXPECT(v.slice(50, 50).offset == 3 && v.slice(50, 50).count == 2, "wrong second shard");
  EXPECT(v.slice(11, 38).count == 0, "a shard without mapped IDs must be empty");
  EXPECT(v.token(0) == 3 && v.token(4) == 99, "wrong mapped IDs");

  write_u32(dir / "draft-vocab.u32", {10, 10});
  expect_throw(dir, 100);
  write_u32(dir / "draft-vocab.u32", {10, 100});
  expect_throw(dir, 100);

  std::filesystem::remove_all(dir);
  return 0;
}

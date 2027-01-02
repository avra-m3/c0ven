#include "gguf.h"

#include <emmintrin.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <regex>
#include <stdexcept>

#include "quant.h"

namespace engine {

namespace {

enum : uint32_t {
  T_U8 = 0, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STRING, T_ARRAY, T_U64, T_I64, T_F64
};

struct Cursor {
  const uint8_t *p;
  const uint8_t *end;
  const std::string &file;

  void need(uint64_t n) {
    if ((uint64_t)(end - p) < n) throw std::runtime_error(file + ": GGUF header runs past the end of the file");
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string str() {
    uint64_t n = get<uint64_t>();
    need(n);
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  }
  bool is_float(uint32_t t) { return t == T_F32 || t == T_F64; }
  int64_t integer(uint32_t t) {
    switch (t) {
      case T_U8: return get<uint8_t>();
      case T_I8: return get<int8_t>();
      case T_U16: return get<uint16_t>();
      case T_I16: return get<int16_t>();
      case T_U32: return get<uint32_t>();
      case T_I32: return get<int32_t>();
      case T_U64: return (int64_t)get<uint64_t>();
      case T_I64: return get<int64_t>();
      case T_BOOL: return get<uint8_t>();
    }
    throw std::runtime_error(file + ": GGUF value of type " + std::to_string(t) + " is not an integer");
  }
  double real(uint32_t t) { return t == T_F32 ? get<float>() : get<double>(); }

  GgufValue value(uint32_t t) {
    if (t == T_STRING) return str();
    if (t == T_BOOL) return get<uint8_t>() != 0;
    if (is_float(t)) return real(t);
    if (t != T_ARRAY) return integer(t);
    uint32_t et = get<uint32_t>();
    uint64_t n = get<uint64_t>();
    need(n);  // Even the shortest element takes a byte.
    if (et == T_STRING) {
      std::vector<std::string> v;
      v.reserve(n);
      for (uint64_t i = 0; i < n; i++) v.push_back(str());
      return v;
    }
    if (is_float(et)) {
      std::vector<double> v(n);
      for (auto &x : v) x = real(et);
      return v;
    }
    std::vector<int64_t> v(n);
    for (auto &x : v) x = integer(et);
    return v;
  }
};

// Opens path and maps it read-only. fd is set once the file is open, base and size once it is mapped.
void map_file(const std::string &path, int &fd, void *&base, uint64_t &size) {
  fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(path + ": cannot open: " + std::strerror(errno));
  struct stat st;
  if (fstat(fd, &st) != 0) throw std::runtime_error(path + ": cannot stat");
  void *p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) throw std::runtime_error(path + ": cannot map: " + std::strerror(errno));
  base = p;
  size = st.st_size;
}

// Checks a mapped file's magic and version and reads its tensor and key counts. The cursor is left on the first key.
Cursor read_header(const std::string &path, const void *map, uint64_t size, uint64_t &tensors, uint64_t &keys) {
  const uint8_t *base = static_cast<const uint8_t *>(map);
  Cursor c{base, base + size, path};
  if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error(path + ": not a GGUF file");
  uint32_t version = c.get<uint32_t>();
  if (version != 3) throw std::runtime_error(path + ": GGUF version " + std::to_string(version) + ", expected 3");
  tensors = c.get<uint64_t>();
  keys = c.get<uint64_t>();
  return c;
}

}  // namespace

uint64_t GgufTensor::elements() const {
  uint64_t n = 1;
  for (auto d : shape) {
    if (d && n > UINT64_MAX / d) throw std::runtime_error("GGUF tensor element count overflow");
    n *= d;
  }
  return n;
}

void unpack_gguf_mxfp4(std::span<uint8_t> matrix) {
  if (matrix.empty()) return;
  if (matrix.size() % 17) throw std::invalid_argument("incomplete ggml MXFP4 block");
  thread_local std::vector<uint8_t> scales;
  scales.resize(matrix.size() / 17);
  // Each 16-bit lane holds two bytes. Join their low nibbles; shifting first gives the high pair.
  auto pairs = [](__m128i v) {
    return _mm_or_si128(_mm_and_si128(v, _mm_set1_epi16(15)),
                        _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi16(240)));
  };
  for (size_t i = 0; i < scales.size(); ++i) {
    // The output advances by 16 bytes, the input by 17. Load the whole block before overwriting it.
    scales[i] = matrix[i * 17];
    const auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(matrix.data() + i * 17 + 1));
    const auto packed = _mm_packus_epi16(pairs(codes), pairs(_mm_srli_epi16(codes, 4)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(matrix.data() + i * 16), packed);
  }
  std::memcpy(matrix.data() + scales.size() * 16, scales.data(), scales.size());
}

uint64_t ggml_type_bytes(uint32_t type, uint64_t elements) {
  uint32_t bb = quant_block_bytes(type), bv = quant_block_values(type);
  if (type == kGgufMxfp4) { bb = 17; bv = 32; }
  if (bb == 0 || type == QT_MXFP4)
    throw std::runtime_error("ggml type " + std::to_string(type) + " is not read by the engine");
  if (elements % bv) throw std::runtime_error("element count is not a whole number of blocks");
  if (elements / bv > UINT64_MAX / bb) throw std::runtime_error("GGUF tensor byte count overflow");
  return elements / bv * bb;
}

const char *ggml_type_label(uint32_t type) {
  switch (type) {
    case kGgufMxfp4: return "MXFP4";
    case QT_F32: return "F32";
    case QT_F16: return "F16";
    case QT_BF16: return "BF16";
    case QT_Q4_0: return "Q4_0";
    case QT_Q5_0: return "Q5_0";
    case QT_Q5_1: return "Q5_1";
    case QT_Q8_0: return "Q8_0";
    case QT_Q2_K: return "Q2_K";
    case QT_Q3_K: return "Q3_K";
    case QT_Q4_K: return "Q4_K";
    case QT_Q5_K: return "Q5_K";
    case QT_Q6_K: return "Q6_K";
    case QT_IQ1_S: return "IQ1_S";
    case QT_IQ1_M: return "IQ1_M";
    case QT_IQ2_XXS: return "IQ2_XXS";
    case QT_IQ2_XS: return "IQ2_XS";
    case QT_IQ3_XXS: return "IQ3_XXS";
    case QT_IQ4_NL: return "IQ4_NL";
    case QT_IQ3_S: return "IQ3_S";
    case QT_IQ2_S: return "IQ2_S";
    case QT_IQ4_XS: return "IQ4_XS";
    case QT_Q2_0: return "Q2_0";
  }
  return "?";
}

GgufIdentity gguf_identity(const std::string &path, const std::string &width_family) {
  struct File {
    int fd = -1;
    void *base = nullptr;
    uint64_t size = 0;
    ~File() {
      if (base) munmap(base, size);
      if (fd >= 0) close(fd);
    }
  } f;
  map_file(path, f.fd, f.base, f.size);
  uint64_t n_tensors, n_kv;
  Cursor c = read_header(path, f.base, f.size, n_tensors, n_kv);
  GgufIdentity id;
  const std::string width_key = width_family + ".embedding_length";
  bool have_arch = false, invalid_width = false;
  for (uint64_t i = 0; i < n_kv; i++) {
    const std::string key = c.str();
    const uint32_t t = c.get<uint32_t>();
    if (key == "general.architecture" && t == T_STRING) {
      id.architecture = c.str();
      have_arch = true;
    } else if (!width_family.empty() && key == width_key) {
      const auto width = c.value(t);
      if (const auto *n = std::get_if<int64_t>(&width)) id.embedding_length = *n;
      else invalid_width = true;
    } else {
      c.value(t);
    }
    if (have_arch && (width_family.empty() || id.architecture != width_family)) return {id.architecture, {}};
    if (have_arch && invalid_width) throw std::runtime_error(path + ": " + width_key + " is not an integer");
    if (have_arch && id.embedding_length) return id;
  }
  if (!have_arch) throw std::runtime_error(path + ": no general.architecture");
  return id;
}

GgufModel::GgufModel(const std::string &path, Mxfp4 mxfp4) {
  // Shards: "<stem>-00001-of-00002.gguf".
  static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
  std::smatch m;
  if (std::regex_match(path, m, split)) {
    int count = std::stoi(m[3]);
    for (int i = 1; i <= count; i++) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, count);
      paths_.push_back(m[1].str() + buf);
    }
  } else {
    paths_.push_back(path);
  }
  maps_ = std::vector<Map>(paths_.size());
  for (uint32_t i = 0; i < paths_.size(); i++) open_shard(paths_[i], i, mxfp4);
}

GgufModel::Map::~Map() {
  if (base) munmap(base, size);
  if (fd >= 0) close(fd);
}

void GgufModel::open_shard(const std::string &path, uint32_t shard, Mxfp4 mxfp4) {
  Map &map = maps_.at(shard);
  map_file(path, map.fd, map.base, map.size);
  const uint8_t *base = static_cast<const uint8_t *>(map.base);
  uint64_t n_tensors, n_kv;
  Cursor c = read_header(path, map.base, map.size, n_tensors, n_kv);
  for (uint64_t i = 0; i < n_kv; i++) {
    std::string key = c.str();
    uint32_t t = c.get<uint32_t>();
    GgufValue v = c.value(t);
    if (shard == 0 || key.rfind("split.", 0) != 0) meta_.emplace(key, std::move(v));
  }
  // A tensor record needs at least a string length, dimension count, type and offset.
  if (n_tensors > uint64_t(c.end - c.p) / 24) throw std::runtime_error(path + ": incomplete tensor table");
  std::vector<GgufTensor> infos(n_tensors);
  for (auto &ti : infos) {
    ti.name = c.str();
    uint32_t nd = c.get<uint32_t>();
    c.need(uint64_t(nd) * sizeof(uint64_t));
    ti.shape.resize(nd);
    for (auto &d : ti.shape) d = c.get<uint64_t>();
    ti.type = c.get<uint32_t>();
    if (ti.type == kGgufMxfp4 && mxfp4 == Mxfp4::reject)
      throw std::runtime_error(path + ": this loader cannot read GGML MXFP4");
    ti.offset = c.get<uint64_t>();
    ti.shard = shard;
  }
  uint64_t align = 32;
  if (auto it = meta_.find("general.alignment"); it != meta_.end()) {
    const auto *a = std::get_if<int64_t>(&it->second);
    if (!a || *a <= 0 || *a > UINT32_MAX) throw std::runtime_error(path + ": invalid general.alignment");
    align = *a;
  }
  const uint64_t data_start = (uint64_t(c.p - base) + align - 1) / align * align;
  for (auto &ti : infos) {
    ti.bytes = ggml_type_bytes(ti.type, ti.elements());
    if (data_start > map.size || ti.offset > map.size - data_start || ti.bytes > map.size - data_start - ti.offset)
      throw std::runtime_error(path + ": tensor " + ti.name + " runs past the end");
    ti.offset += data_start;
    ti.data = base + ti.offset;
    std::string name = ti.name;
    if (!tensors_.emplace(name, std::move(ti)).second) throw std::runtime_error("tensor " + name + " appears twice");
  }
}

int64_t GgufModel::get_int(const std::string &key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) throw std::runtime_error("GGUF key missing: " + key);
  if (auto p = std::get_if<int64_t>(&it->second)) return *p;
  if (auto p = std::get_if<bool>(&it->second)) return *p;
  throw std::runtime_error("GGUF key is not an integer: " + key);
}

double GgufModel::get_float(const std::string &key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) throw std::runtime_error("GGUF key missing: " + key);
  if (auto p = std::get_if<double>(&it->second)) return *p;
  if (auto p = std::get_if<int64_t>(&it->second)) return (double)*p;
  throw std::runtime_error("GGUF key is not a number: " + key);
}

std::string GgufModel::get_string(const std::string &key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) throw std::runtime_error("GGUF key missing: " + key);
  if (auto p = std::get_if<std::string>(&it->second)) return *p;
  throw std::runtime_error("GGUF key is not a string: " + key);
}

std::vector<int64_t> GgufModel::get_ints(const std::string &key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) throw std::runtime_error("GGUF key missing: " + key);
  if (auto p = std::get_if<std::vector<int64_t>>(&it->second)) return *p;
  throw std::runtime_error("GGUF key is not an integer array: " + key);
}

const GgufTensor &GgufModel::tensor(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("tensor missing from the model: " + name);
  return it->second;
}

const GgufTensor *GgufModel::find(const std::string &name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

void GgufModel::release(const GgufTensor &t) const { release(t, 0, t.bytes); }

void GgufModel::release(const GgufTensor &t, uint64_t off, uint64_t bytes) const {
  const Map &m = maps_.at(t.shard);
  const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE), at = t.offset + off;
  const uint64_t a = (at + page - 1) / page * page, b = (at + bytes) / page * page;
  if (b > a) madvise(static_cast<uint8_t *>(m.base) + a, b - a, MADV_DONTNEED);
  posix_fadvise(m.fd, (off_t)at, (off_t)bytes, POSIX_FADV_DONTNEED);
}

}  // namespace engine

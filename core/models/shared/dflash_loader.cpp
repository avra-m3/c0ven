#include "models/shared/dflash_loader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

#include "step.h"
#include "util/json.h"

namespace engine::shared {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64u << 20;
constexpr double kMaxExactInt = 9007199254740992.0;  // 2^53

bool is_exact_uint(const Json &v, uint64_t &out) {
  if (v.kind != Json::Kind::Number || !std::isfinite(v.number) || v.number < 0 || v.number > kMaxExactInt ||
      std::floor(v.number) != v.number)
    return false;
  out = static_cast<uint64_t>(v.number);
  return true;
}

uint64_t require_uint(const Json &obj, const char *key, const std::string &path) {
  const Json &v = obj.at(key);
  uint64_t out = 0;
  if (!is_exact_uint(v, out)) throw std::runtime_error(path + ": " + key + " must be a non-negative integer");
  return out;
}

double require_number(const Json &obj, const char *key, const std::string &path) {
  const Json &v = obj.at(key);
  if (v.kind != Json::Kind::Number || !std::isfinite(v.number))
    throw std::runtime_error(path + ": " + key + " must be a finite number");
  return v.number;
}

bool readable(const std::string &path) { return ::access(path.c_str(), R_OK) == 0; }

}  // namespace

uint32_t DflashShape::splits() const {
  // Attention scores one cell per pair of work-items. Keep the window intact while appending a block.
  const uint32_t cells = head_dim / 2;
  return (sliding_window + STEP_MAX_RUN + cells - 1) / cells;
}

uint32_t DflashShape::tile_heads() const {
  const uint32_t group = heads / kv_heads;
  uint32_t tile = DRAFT_TILE_HEADS;
  while (group % tile) --tile;
  return tile;
}

void DflashShape::validate() const {
  if (!layers || !embd || !heads || !kv_heads || !head_dim || !ff || !conv_group_size || !sliding_window ||
      !(rope_base > 0.0f) || !(rms_norm_eps > 0.0f))
    throw std::runtime_error("DFlash 2 shape has an invalid zero dimension");
  if (!std::isfinite(rope_base) || !std::isfinite(rms_norm_eps))
    throw std::runtime_error("DFlash 2 RoPE base and epsilon must be finite");
  if (bool(selector_rank) != bool(selector_top_k) || selector_top_k > target_vocab || selector_rank > embd)
    throw std::runtime_error("DFlash 2 invalid candidate selector dimensions");
  if (heads % kv_heads)
    throw std::runtime_error("DFlash 2 requires whole query groups per KV head");
  if (head_dim % 32 || head_dim > DRAFT_MAX_HEAD_DIM)
    throw std::runtime_error("DFlash 2 head_dim must be a multiple of 32 up to " + std::to_string(DRAFT_MAX_HEAD_DIM));
  if (embd % 64 || ff % 32)
    throw std::runtime_error("DFlash 2 requires hidden_size divisible by 64 and intermediate_size divisible by 32");
  if (layers > UINT32_MAX / embd || embd > UINT32_MAX / 4 || ff > UINT32_MAX / 2 ||
      uint64_t(head_dim) * (heads + 2ull * kv_heads) > UINT32_MAX)
    throw std::runtime_error("DFlash 2 row width exceeds 32 bits");
  if (sliding_window < STEP_MAX_RUN || sliding_window > UINT32_MAX - STEP_MAX_RUN - head_dim)
    throw std::runtime_error("DFlash 2 sliding_window cannot hold the draft block or overflows its ring");
  if (splits() > UINT32_MAX / (head_dim + 2))
    throw std::runtime_error("DFlash 2 split stride exceeds 32 bits");
  if (embd % conv_group_size != 0)
    throw std::runtime_error("DFlash 2 embd is not divisible by conv_group_size");
  if (conv_kernel_size != 2)
    throw std::runtime_error("DFlash 2 supports only conv_kernel_size 2");
  if (block_size < 2)
    throw std::runtime_error("DFlash 2 block_size must be at least 2");
}

void DflashShape::validate_cards(uint32_t cards) const {
  if (!cards || heads % cards || kv_heads % cards || ff % cards || (ff / cards) % 32)
    throw std::runtime_error("DFlash 2 does not split over these cards");
}

DflashFile::Fd::~Fd() {
  if (fd >= 0) ::close(fd);
}

DflashFile::Fd &DflashFile::Fd::operator=(Fd &&o) noexcept {
  if (this != &o) {
    if (fd >= 0) ::close(fd);
    fd = o.fd;
    o.fd = -1;
  }
  return *this;
}

DflashFile::DflashFile(const std::string &dir, const DflashShape &expected)
    : path_(dir + "/" + kDflashWeightsFile), fd_(::open(path_.c_str(), O_RDONLY | O_CLOEXEC)) {
  expected.validate();
  if (!fd_) throw std::runtime_error("cannot open " + path_);
  struct stat st{};
  if (::fstat(fd_.get(), &st) != 0 || st.st_size < 8) fail("no safetensors header");
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  uint64_t n = 0;
  if (::pread(fd_.get(), &n, 8, 0) != 8 || n == 0 || n > kMaxHeaderBytes || n > file_size - 8)
    fail("no safetensors header");
  std::string text(n, '\0');
  if (::pread(fd_.get(), text.data(), n, 8) != (ssize_t)n) fail("a short safetensors header");
  const Json header = parse_json(text, /*reject_duplicates=*/true);
  if (header.kind != Json::Kind::Object) fail("safetensors header is not an object");
  const uint64_t payload_base = 8 + n;
  const uint64_t payload_size = file_size - payload_base;

  for (const auto &[name, t] : header.object) {
    if (name == "__metadata__") continue;
    if (t.kind != Json::Kind::Object) fail(name + " is not an object");
    const Json &dtype_j = t.at("dtype");
    if (dtype_j.kind != Json::Kind::String) fail(name + " has non-string dtype");
    const Json &off = t.at("data_offsets");
    if (off.kind != Json::Kind::Array || off.array.size() != 2) fail(name + " has no data_offsets pair");
    uint64_t begin = 0, end = 0;
    if (!is_exact_uint(off.array[0], begin) || !is_exact_uint(off.array[1], end) || end < begin || end > payload_size)
      fail(name + " has invalid data_offsets");
    const Json &shape = t.at("shape");
    if (shape.kind != Json::Kind::Array) fail(name + " has invalid shape");
    uint64_t elems = 1;
    bool overflow = false;
    for (const Json &d : shape.array) {
      uint64_t dim = 0;
      if (!is_exact_uint(d, dim)) fail(name + " has invalid shape dimension");
      if (dim == 0) {
        elems = 0;
      } else if (elems > UINT64_MAX / dim) {
        overflow = true;
      } else {
        elems *= dim;
      }
    }
    const uint64_t nbytes = end - begin;
    if (dtype_j.string == "BF16") {
      if (overflow || elems > UINT64_MAX / 2 || elems * 2 != nbytes)
        fail(name + " byte length does not match BF16 shape");
    }
    std::string key = name;
    if (name.starts_with("candidate_selector.")) {
      if (name == "candidate_selector.predecessor_codebook.weight" ||
          name == "candidate_selector.successor_codebook.weight")
        key.resize(key.size() - 7);
      if (!expected.selector_rank || dtype_j.string != "BF16" || ranges_.contains(key) ||
          (key != "candidate_selector.hidden_projection.weight" &&
           key != "candidate_selector.predecessor_codebook" && key != "candidate_selector.successor_codebook"))
        fail("incompatible DFlash 2 tensor " + name);
    }
    ranges_.emplace(key, Range{payload_base + begin, payload_base + end, dtype_j.string});
  }

  auto check = [&](const std::string &name, uint32_t rows, uint32_t cols) {
    const Json *t = header.find(name);
    if (!t) return;  // tensor() reports missing weights when requested.
    const Json *shape = t->find("shape");
    uint64_t s0 = 0, s1 = 0;
    if (shape && shape->kind == Json::Kind::Array && shape->array.size() == 2 && is_exact_uint(shape->array[0], s0) &&
        is_exact_uint(shape->array[1], s1) && s0 == rows && s1 == cols)
      return;

    std::ostringstream err;
    err << name << " has shape ";
    if (!shape || shape->kind != Json::Kind::Array) {
      err << (shape ? "<not an array>" : "<missing>");
    } else {
      err << '[';
      err.precision(17);
      for (size_t i = 0; i < shape->array.size(); i++) {
        if (i) err << ',';
        if (shape->array[i].kind == Json::Kind::Number)
          err << shape->array[i].number;
        else
          err << "<not a number>";
      }
      err << ']';
    }
    err << ", required [" << rows << ',' << cols << ']';
    fail(err.str());
  };
  if (expected.selector_rank) {
    for (const std::string name : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
                                   "candidate_selector.hidden_projection.weight"}) {
      if (!ranges_.contains(name)) fail("missing " + name);
      if (name.ends_with(".weight")) {
        check(name, expected.selector_rank, expected.embd);
      } else {
        check(header.find(name) ? name : name + ".weight", expected.target_vocab, expected.selector_rank);
      }
    }
  }
  check("fc.weight", expected.embd, expected.feat_dim());
  for (uint32_t l = 0; l < expected.layers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    check(p + "attention_conv.kernel_projection.weight", expected.kp_dim(), expected.embd);
    check(p + "mlp_conv.kernel_projection.weight", expected.kp_dim(), expected.embd);
    check(p + "self_attn.q_proj.weight", expected.heads * expected.head_dim, expected.embd);
    check(p + "self_attn.k_proj.weight", expected.kv_heads * expected.head_dim, expected.embd);
    check(p + "self_attn.v_proj.weight", expected.kv_heads * expected.head_dim, expected.embd);
    check(p + "self_attn.o_proj.weight", expected.embd, expected.heads * expected.head_dim);
    check(p + "mlp.gate_proj.weight", expected.ff, expected.embd);
    check(p + "mlp.up_proj.weight", expected.ff, expected.embd);
    check(p + "mlp.down_proj.weight", expected.embd, expected.ff);
  }
}

void DflashFile::fail(const std::string &what) const { throw std::runtime_error(path_ + ": " + what); }

std::vector<uint16_t> DflashFile::tensor(const std::string &name, size_t elements, bool last) const {
  auto it = ranges_.find(name);
  if (it == ranges_.end()) fail("no tensor " + name);
  const auto &[begin, end, dtype] = it->second;
  if (dtype != "BF16") fail(name + " is " + dtype + ", not BF16");
  if (end - begin != elements * 2) fail("the DFlash 2 tensor " + name + " has the wrong size");
  std::vector<uint16_t> v(elements);
  size_t got = 0;
  while (got < elements * 2) {
    ssize_t r = ::pread(fd_.get(), reinterpret_cast<uint8_t *>(v.data()) + got, elements * 2 - got, (off_t)(begin + got));
    if (r <= 0) fail("a short read of " + name);
    got += (size_t)r;
  }
#ifdef POSIX_FADV_DONTNEED
  if (last) ::posix_fadvise(fd_.get(), (off_t)begin, (off_t)(end - begin), POSIX_FADV_DONTNEED);
#else
  (void)last;
#endif
  return v;
}

DraftDirKind classify_draft_dir(const std::string &dir) {
  const bool has_weights = readable(dir + "/" + kDflashWeightsFile);
  const bool has_config = readable(dir + "/" + kDflashConfigFile);
  if (has_weights && has_config) return DraftDirKind::dflash;
  if (readable(dir + "/dflash-manifest.json")) return DraftDirKind::dflash_legacy;
  if (has_weights || has_config) return DraftDirKind::dflash_partial;
  if (readable(dir + "/mtp-manifest.json")) return DraftDirKind::mtp;
  return DraftDirKind::none;
}

bool is_dflash_dir(const std::string &dir) {
  switch (classify_draft_dir(dir)) {
    case DraftDirKind::dflash:
      return true;
    case DraftDirKind::dflash_legacy:
      throw std::runtime_error(dir + " holds DFlash 2 split into one file a tensor, which is no longer read: put the "
                                     "drafter's model.safetensors and config.json there (docs/MODEL_FILES.md)");
    case DraftDirKind::dflash_partial: {
      const char *missing = readable(dir + "/" + kDflashWeightsFile) ? kDflashConfigFile : kDflashWeightsFile;
      throw std::runtime_error(dir + " is an incomplete DFlash 2 directory: missing " + missing);
    }
    case DraftDirKind::mtp:
    case DraftDirKind::none:
      return false;
  }
  return false;
}

DflashConfig read_dflash_config(const std::string &dir) {
  const std::string path = dir + "/" + kDflashConfigFile;
  std::ifstream f(path);
  if (!f) throw std::runtime_error(path + " is missing");
  const Json config = parse_json(std::string(std::istreambuf_iterator<char>(f), {}), /*reject_duplicates=*/true);
  if (config.kind != Json::Kind::Object) throw std::runtime_error(path + ": expected JSON object");
  const Json &df = config.at("dflash_config");
  if (df.kind != Json::Kind::Object) throw std::runtime_error(path + ": dflash_config must be an object");
  const Json &rope = config.at("rope_parameters");
  if (rope.kind != Json::Kind::Object) throw std::runtime_error(path + ": rope_parameters must be an object");

  auto dimension = [&](const Json &obj, const char *key) {
    const uint64_t n = require_uint(obj, key, path);
    if (!n || n > UINT32_MAX) throw std::runtime_error(path + ": invalid dimension " + key);
    return static_cast<uint32_t>(n);
  };
  DflashConfig out{};
  auto &s = out.shape;
  s.layers = dimension(config, "num_hidden_layers");
  s.embd = dimension(config, "hidden_size");
  s.heads = dimension(config, "num_attention_heads");
  s.kv_heads = dimension(config, "num_key_value_heads");
  s.head_dim = dimension(config, "head_dim");
  s.ff = dimension(config, "intermediate_size");
  s.sliding_window = dimension(config, "sliding_window");
  s.rms_norm_eps = (float)require_number(config, "rms_norm_eps", path);
  s.rope_base = (float)require_number(rope, "rope_theta", path);
  s.block_size = dimension(df, "block_size");
  s.conv_group_size = dimension(df, "conv_group_size");
  s.conv_kernel_size = dimension(df, "conv_kernel_size");
  if (config.find("vocab_size")) s.target_vocab = dimension(config, "vocab_size");
  if (const auto *n = config.find("num_target_layers"); n && n->kind != Json::Kind::Null)
    s.target_layers = dimension(config, "num_target_layers");
  if (df.find("selector_rank") || df.find("selector_top_k")) {
    s.selector_rank = dimension(df, "selector_rank");
    s.selector_top_k = dimension(df, "selector_top_k");
  }
  s.validate();
  const uint64_t mask = require_uint(df, "mask_token_id", path);
  if (mask > INT32_MAX) throw std::runtime_error(path + ": mask_token_id must fit in int32_t");
  out.mask_token = static_cast<int32_t>(mask);
  if (const Json *causal = config.find("is_causal")) {
    if (causal->kind != Json::Kind::Bool) throw std::runtime_error(path + ": is_causal must be a boolean");
    out.is_causal = causal->boolean;
  }
  if (const Json *mode = df.find("tap_mode")) {
    if (mode->kind != Json::Kind::String) throw std::runtime_error(path + ": tap_mode must be a string");
    out.tap_mode = mode->string;
  }
  if (s.block_size < STEP_MAX_RUN || (!out.is_causal && s.block_size != STEP_MAX_RUN))
    throw std::runtime_error(path + ": incompatible DFlash 2 block_size");
  const Json &targets = df.at("target_layer_ids");
  if (targets.kind != Json::Kind::Array || targets.array.size() != s.layers)
    throw std::runtime_error(path + ": target_layer_ids is not one layer for each of its own");
  out.target_layer_ids.resize(s.layers);
  for (uint32_t k = 0; k < s.layers; k++) {
    uint64_t layer = 0;
    if (!is_exact_uint(targets.array[k], layer) || layer >= UINT32_MAX || (k && layer <= out.target_layer_ids[k - 1]))
      throw std::runtime_error(path + ": target_layer_ids must be increasing non-negative integers");
    out.target_layer_ids[k] = static_cast<uint32_t>(layer);
  }
  return out;
}

std::vector<uint16_t> read_dflash_tensor(const std::string &dir, const std::string &name, size_t elements,
                                         const DflashShape &expected) {
  return DflashFile(dir, expected).tensor(name, elements);
}

std::vector<float> bf16_to_f32(const std::vector<uint16_t> &h) {
  std::vector<float> f(h.size());
  for (size_t i = 0; i < h.size(); i++) {
    uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}

std::vector<uint16_t> slice_rows(const std::vector<uint16_t> &w, size_t cols, size_t r0, size_t nrows) {
  return std::vector<uint16_t>(w.begin() + (ptrdiff_t)(r0 * cols), w.begin() + (ptrdiff_t)((r0 + nrows) * cols));
}

std::vector<uint16_t> slice_cols(const std::vector<uint16_t> &w, size_t nrows, size_t cols, size_t k0, size_t n) {
  std::vector<uint16_t> v(nrows * n);
  for (size_t r = 0; r < nrows; r++) std::memcpy(&v[r * n], &w[r * cols + k0], n * 2);
  return v;
}

std::vector<uint16_t> concat_bf16(std::initializer_list<std::vector<uint16_t>> parts) {
  size_t total = 0;
  for (const auto &p : parts) total += p.size();
  std::vector<uint16_t> v;
  v.reserve(total);
  for (const auto &p : parts) v.insert(v.end(), p.begin(), p.end());
  return v;
}

}  // namespace engine::shared

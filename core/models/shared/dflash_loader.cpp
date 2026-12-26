#include "models/shared/dflash_loader.h"

#include <fcntl.h>
#include <unistd.h>

#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

#include "util/json.h"

namespace engine::shared {

DflashFile::DflashFile(const std::string &dir, const DflashShape *check_projections)
    : path_(dir + "/" + kDflashWeightsFile), fd_(::open(path_.c_str(), O_RDONLY | O_CLOEXEC)) {
  if (fd_ < 0) throw std::runtime_error("cannot open " + path_);
  uint64_t n = 0;
  if (::pread(fd_, &n, 8, 0) != 8 || n > (64u << 20)) fail("no safetensors header");
  std::string text(n, '\0');
  if (::pread(fd_, text.data(), n, 8) != (ssize_t)n) fail("a short safetensors header");
  const Json header = parse_json(text);
  if (check_projections) {
    const auto &s = *check_projections;
    auto check = [&](const std::string &name, uint32_t rows, uint32_t cols) {
      const Json *t = header.find(name);
      if (!t) return;  // tensor() reports missing weights when requested.
      const Json *shape = t->find("shape");
      if (shape && shape->kind == Json::Kind::Array && shape->array.size() == 2 &&
          shape->array[0].kind == Json::Kind::Number && shape->array[0].number == rows &&
          shape->array[1].kind == Json::Kind::Number && shape->array[1].number == cols)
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
    for (uint32_t l = 0; l < s.layers; l++) {
      const std::string p = "layers." + std::to_string(l) + ".";
      check(p + "self_attn.q_proj.weight", s.heads * s.head_dim, s.embd);
      check(p + "self_attn.k_proj.weight", s.kv_heads * s.head_dim, s.embd);
      check(p + "self_attn.v_proj.weight", s.kv_heads * s.head_dim, s.embd);
      check(p + "self_attn.o_proj.weight", s.embd, s.heads * s.head_dim);
      check(p + "mlp.gate_proj.weight", s.ff, s.embd);
      check(p + "mlp.up_proj.weight", s.ff, s.embd);
      check(p + "mlp.down_proj.weight", s.embd, s.ff);
    }
  }
  for (const auto &[name, t] : header.object) {
    if (name == "__metadata__") continue;
    const Json &off = t.at("data_offsets");
    if (off.array.size() != 2) fail(name + " has no data_offsets pair");
    ranges_[name] = {8 + n + (uint64_t)off.array[0].number, 8 + n + (uint64_t)off.array[1].number,
                     t.at("dtype").string};
  }
}

DflashFile::~DflashFile() {
  if (fd_ >= 0) ::close(fd_);
}

void DflashFile::fail(const std::string &what) const { throw std::runtime_error(path_ + ": " + what); }

std::vector<uint16_t> DflashFile::tensor(const std::string &name, size_t elements) const {
  auto it = ranges_.find(name);
  if (it == ranges_.end()) fail("no tensor " + name);
  const auto &[begin, end, dtype] = it->second;
  if (dtype != "BF16") fail(name + " is " + dtype + ", not BF16");
  if (end - begin != elements * 2) fail("the DFlash 2 tensor " + name + " has the wrong size");
  std::vector<uint16_t> v(elements);
  size_t got = 0;
  while (got < elements * 2) {
    ssize_t r = ::pread(fd_, reinterpret_cast<uint8_t *>(v.data()) + got, elements * 2 - got, (off_t)(begin + got));
    if (r <= 0) fail("a short read of " + name);
    got += (size_t)r;
  }
#ifdef POSIX_FADV_DONTNEED
  ::posix_fadvise(fd_, (off_t)begin, (off_t)(end - begin), POSIX_FADV_DONTNEED);
#endif
  return v;
}

bool is_dflash_dir(const std::string &dir) {
  if (::access((dir + "/" + kDflashWeightsFile).c_str(), R_OK) == 0 &&
      ::access((dir + "/" + kDflashConfigFile).c_str(), R_OK) == 0)
    return true;
  if (::access((dir + "/dflash-manifest.json").c_str(), R_OK) == 0)
    throw std::runtime_error(dir + " holds DFlash 2 split into one file a tensor, which is no longer read: put the "
                                   "drafter's model.safetensors and config.json there (docs/MODEL_FILES.md)");
  return false;
}

DflashConfig read_dflash_config(const std::string &dir, const DflashShape &expected) {
  const std::string path = dir + "/" + kDflashConfigFile;
  std::ifstream f(path);
  if (!f) throw std::runtime_error(path + " is missing");
  const Json config = parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
  std::map<std::string, std::vector<double>> kv;
  auto add = [&](const Json &obj) {
    for (const auto &[key, v] : obj.object) {
      if (v.kind == Json::Kind::Number) kv[key] = {v.number};
      if (v.kind == Json::Kind::Array)
        for (const Json &x : v.array)
          if (x.kind == Json::Kind::Number) kv[key].push_back(x.number);
    }
  };
  add(config);
  add(config.at("dflash_config"));
  add(config.at("rope_parameters"));
  auto one = [&](const char *key) {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error(path + ": no single value for " + key);
    return it->second[0];
  };
  const double hidden = one("hidden_size");
  if (hidden != expected.embd) throw std::runtime_error(path + ": unsupported DFlash 2 hidden_size");
  auto check = [&](const char *key, double want) {
    if (one(key) != want) throw std::runtime_error(path + ": " + key + " differs from the compiled drafter");
  };
  check("num_hidden_layers", expected.layers);
  check("num_attention_heads", expected.heads);
  check("num_key_value_heads", expected.kv_heads);
  check("head_dim", expected.head_dim);
  check("intermediate_size", expected.ff);
  check("conv_group_size", expected.conv_group_size);
  check("sliding_window", expected.sliding_window);
  check("rope_theta", expected.rope_base);
  check("block_size", expected.block_size);
  check("conv_kernel_size", expected.conv_kernel_size);
  if ((float)one("rms_norm_eps") != expected.rms_norm_eps)
    throw std::runtime_error("DFlash 2's rms_norm_eps differs from this build's");

  DflashConfig out{};
  out.embd = (uint32_t)hidden;
  out.heads = (uint32_t)one("num_attention_heads");
  out.kv_heads = (uint32_t)one("num_key_value_heads");
  out.ff = (uint32_t)one("intermediate_size");
  out.rope_base = (float)one("rope_theta");
  const double mask = one("mask_token_id");
  if (!(mask >= 0 && mask <= INT32_MAX && mask == std::trunc(mask)))
    throw std::runtime_error(path + ": mask_token_id must be a non-negative integer");
  out.mask_token = (int32_t)mask;
  if (const Json *causal = config.find("is_causal")) {
    if (causal->kind != Json::Kind::Bool) throw std::runtime_error(path + ": is_causal must be a boolean");
    out.is_causal = causal->boolean;
  }
  const auto &t = kv["target_layer_ids"];
  if (t.size() != expected.layers)
    throw std::runtime_error(path + ": target_layer_ids is not one layer for each of its own");
  out.target_layer_ids.resize(expected.layers);
  for (uint32_t k = 0; k < expected.layers; k++) {
    if (!(t[k] >= 0 && t[k] < UINT32_MAX && t[k] == std::trunc(t[k])) || (k && t[k] <= t[k - 1]))
      throw std::runtime_error(path + ": target_layer_ids must be increasing non-negative integers");
    out.target_layer_ids[k] = (uint32_t)t[k];
  }
  return out;
}

std::vector<uint16_t> read_dflash_tensor(const std::string &dir, const std::string &name, size_t elements,
                                         const DflashShape *check_projections) {
  return DflashFile(dir, check_projections).tensor(name, elements);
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

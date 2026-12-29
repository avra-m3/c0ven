// The native file formats and implementations the core runs (ADR-0061).
#include "models/open.h"

#include <optional>
#include <stdexcept>

#include "api/model.h"
#include "load/gguf.h"
#include "load/safetensors.h"
#include "models/nemochonk/model.h"
#include "models/qwen4/factory.h"
#include "models/qwen4exp/model.h"

namespace engine {
namespace native {

const Factory &select(const Source &source, std::span<const Factory> factories) {
  if (bool(source.gguf) == bool(source.indexed)) throw std::invalid_argument("expected one native header");
  const Factory *found = nullptr;
  for (const auto &entry : factories) {
    if (!entry.matches(source)) continue;
    if (found) throw std::runtime_error(source.path + ": ambiguous architecture: " + found->key + " and " + entry.key);
    found = &entry;
  }
  if (found) return *found;
  if (source.indexed) throw std::runtime_error(source.path + ": unsupported safetensors architecture in params.json");
  throw std::runtime_error(source.path + ": the engine does not run architecture " + source.gguf->architecture);
}

namespace {

bool qwen4_width(const GgufIdentity &id) {
  return id.embedding_length && qwen4::matches_embedding(*id.embedding_length);
}

constexpr Factory factories[] = {
    {"nemochonk",
     [](const Source &s) {
       return s.indexed ? nemochonk::matches_model(*s.indexed) : s.gguf->architecture == "nemochonk";
     },
     [](const Source &s, const Options &opt) {
       return s.indexed ? nemochonk::open(*s.indexed, opt) : nemochonk::open_gguf(s.path, opt);
     }},
    {"qwen4",
     [](const Source &s) { return s.gguf && s.gguf->architecture == "qwen4exp" && qwen4_width(*s.gguf); },
     [](const Source &s, const Options &opt) { return qwen4::open(s.path, opt); }},
    {"qwen4exp",
     [](const Source &s) { return s.gguf && s.gguf->architecture == "qwen4exp" && !qwen4_width(*s.gguf); },
     [](const Source &s, const Options &opt) -> std::unique_ptr<Model> {
       return std::make_unique<qwen4exp::Model>(s.path, opt);
     }},
};

template <class Use>
auto resolve(const std::string &path, Use use) {
  std::optional<SafetensorsSource> indexed;
  std::optional<GgufIdentity> gguf;
  if (safetensors_path(path))
    indexed.emplace(path);
  else
    gguf = gguf_identity(path, "qwen4exp");
  const Source source{path, gguf ? &*gguf : nullptr, indexed ? &*indexed : nullptr};
  return use(select(source, factories), source);
}

}  // namespace
}  // namespace native

std::string model_key(const std::string &path) {
  return native::resolve(path, [](const native::Factory &f, const native::Source &) { return f.key; });
}

std::unique_ptr<Model> open_model(const std::string &path, const Options &opt) {
  return native::resolve(path, [&](const native::Factory &f, const native::Source &s) { return f.open(s, opt); });
}

}  // namespace engine

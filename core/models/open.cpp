// open_model (api/model.h): the one place that names each architecture the core runs (ADR-0061).
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include "api/model.h"
#include "load/gguf.h"
#include "load/safetensors.h"
#include "models/nemochonk/model.h"
#include "models/open.h"
#include "models/qwen4/factory.h"
#include "models/qwen4exp/model.h"

namespace engine {

namespace {
bool safetensors_path(const std::string &path) {
  return std::filesystem::is_directory(path) || path.ends_with(".safetensors.index.json") ||
         path.ends_with(".safetensors");
}
}  // namespace

std::string model_key(const std::string &path) {
  if (safetensors_path(path)) {
    if (nemochonk::matches_model(SafetensorsSource(path))) return "nemochonk";
    throw std::runtime_error(path + ": unsupported safetensors architecture in params.json");
  }
  const auto id = gguf_identity(path, "qwen4exp");
  if (id.architecture == "nemochonk") return id.architecture;
  if (id.architecture != "qwen4exp")
    throw std::runtime_error(path + ": the engine does not run architecture " + id.architecture);
  return id.embedding_length && qwen4::matches_embedding(*id.embedding_length) ? "qwen4" : "qwen4exp";
}

std::unique_ptr<Model> open_model(const std::string &path, const Options &opt) {
  if (safetensors_path(path)) {
    const SafetensorsSource source(path);
    if (nemochonk::matches_model(source)) return nemochonk::open(source, opt);
    throw std::runtime_error(path + ": unsupported safetensors architecture in params.json");
  }
  const auto key = model_key(path);
  if (key == "nemochonk") return nemochonk::open_gguf(path, opt);
  if (key == "qwen4") return qwen4::open(path, opt);
  return std::make_unique<qwen4exp::Model>(path, opt);
}

}  // namespace engine

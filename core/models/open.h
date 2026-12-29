// Select a native model without opening a device.
#pragma once

#include <memory>
#include <span>
#include <string>

namespace engine {

struct GgufIdentity;
struct SafetensorsSource;
struct Options;
class Model;

// Returns the implementation name or throws for an unsupported architecture or invalid header.
std::string model_key(const std::string &path);

namespace native {

// Exactly one header lives through selection and the call to open.
struct Source {
  const std::string &path;
  const GgufIdentity *gguf;
  const SafetensorsSource *indexed;
};

struct Factory {
  const char *key;
  bool (*matches)(const Source &);
  std::unique_ptr<Model> (*open)(const Source &, const Options &);
};

// Borrows the unique matching entry. No match or more than one is a load error.
const Factory &select(const Source &source, std::span<const Factory> factories);

}  // namespace native
}  // namespace engine

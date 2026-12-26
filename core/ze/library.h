// The kernel modules built by kernels/CMakeLists.txt, loaded on each card when first asked for: the binaries built for
// the card's IP version, or, for a chip with none (or ENGINE_KERNEL_TARGET=spirv), the SPIR-V compiled at load.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ze.h"

namespace engine::ze {

// Resolve a build-relative path against the loaded library or executable, independent of the working directory.
std::string build_path(const std::string &path);

// Parses kernels/families.txt ("<family> <relpath>" per line) into family -> relpath.
std::map<std::string, std::string> parse_families_manifest(const std::string &text);

// Returns the SPIR-V directory for card, or throws when the build lacks SPIR-V for its chip family.
std::string select_spirv_dir(const Card &card, const std::map<std::string, std::string> &family_dirs);

// One ADR-0080 decision for all exchanges sharing a two-card library.
class PeerAccess {
 public:
  bool enabled(const std::function<bool(std::string *)> &probe);

 private:
  std::optional<bool> result_;
};

class Library {
 public:
  explicit Library(Runtime &rt);
  // Call during load before choosing exchange buffers. Later calls reuse the result.
  bool peer_access();
  // The kernel `name` from module `module` on `card`.
  ze_kernel_handle_t get(uint32_t card, const std::string &module, const std::string &name);
  // True when `module` exists in the card's native binary or SPIR-V directory.
  bool has_module(uint32_t card, const std::string &module) const;
  // Resolved architecture profile for `card`.
  const ArchProfile &arch(uint32_t card) const { return rt_.cards().at(card).arch; }
  // The card's modules come from SPIR-V compiled at load.
  bool spirv(uint32_t card) const { return spirv_.at(card); }

 private:
  Runtime &rt_;
  PeerAccess peer_;
  std::string dir_;
  std::map<std::string, std::string> family_spirv_dirs_;
  std::vector<bool> spirv_;
  std::map<std::tuple<uint32_t, std::string>, std::unique_ptr<Module>> modules_;
};

}  // namespace engine::ze

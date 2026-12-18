#include "nemochonk_profile.h"

#include <array>
#include <bitset>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "models/nemochonk/router.h"

namespace engine::nemochonk {
namespace {

constexpr uint32_t layers = 28, prompt = 27, decode = 7;
constexpr auto experts = Router::experts, used = Router::used;

// Each layer stores the prompt tensors followed by seven single-row records.
// Only the prompt IDs enter calibration. Skip the weights and all decode records.
void read_layer(std::ifstream &ref, uint32_t layer, std::span<uint32_t> counts) {
  constexpr auto prefix = 2 * (3 * Router::E + 2 * Router::latent) + 4 * experts;
  constexpr auto row_bytes = prefix + 8 * used;
  ref.seekg(prompt * prefix, std::ios::cur);
  std::array<int32_t, prompt * used> ids;
  ref.read(reinterpret_cast<char *>(ids.data()), ids.size() * sizeof(int32_t));
  for (uint32_t row = 0; row < prompt; ++row) {
    std::bitset<experts> seen;
    for (uint32_t k = 0; k < used; ++k) {
      const auto id = static_cast<uint32_t>(ids[row * used + k]);
      if (id >= experts || seen.test(id))
        throw std::runtime_error("invalid short routing IDs at layer " + std::to_string(layer));
      seen.set(id);
      ++counts[id];
    }
  }
  ref.seekg(prompt * used * sizeof(float) + decode * row_bytes, std::ios::cur);
}

}  // namespace

void apply_placement(std::vector<LayerPlan> &plan, const char *short_ref) {
  if (!short_ref || plan.size() != layers) throw std::invalid_argument("expected short trace and 28 placement rows");
  std::ifstream ref(short_ref, std::ios::binary | std::ios::ate);
  ref.exceptions(std::ios::failbit | std::ios::badbit);
  const auto size = ref.tellg();
  ref.seekg(0);
  std::vector<uint32_t> counts(layers * experts);
  for (size_t i = 0; i < plan.size(); ++i)
    read_layer(ref, plan[i].layer, std::span(counts).subspan(i * experts, experts));
  if (ref.tellg() != size) throw std::runtime_error("expected short router ref.bin");
  apply_placement(plan, counts);
  std::cerr << "engine: Nano placement profile=" << short_ref << " prompt=" << prompt << " decode=0\n";
}

}  // namespace engine::nemochonk

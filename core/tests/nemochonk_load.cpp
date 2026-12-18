// Single-card load proof. The Python driver supplies the shared plan and compares GPU results
// against the independent CPU decoder. Sysman probes run in a separate process.
#include <level_zero/zes_api.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

#include "models/nemochonk/residency.h"
#include "nemochonk_hash.h"
#include "nemochonk_products.h"
#include "ze/ze.h"

namespace {
using namespace engine;
using namespace engine::nemochonk;
using Clock = std::chrono::steady_clock;
constexpr uint64_t kExpert = 3342336;

void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

void probe() {
  ZE_CHECK(zesInit(0));
  uint32_t n = 0;
  ZE_CHECK(zesDriverGet(&n, nullptr));
  require(n == 1, "expected a single Sysman driver");
  zes_driver_handle_t driver;
  ZE_CHECK(zesDriverGet(&n, &driver));
  n = 0;
  ZE_CHECK(zesDeviceGet(driver, &n, nullptr));
  require(n == 1, "expected one isolated card");
  zes_device_handle_t dev;
  ZE_CHECK(zesDeviceGet(driver, &n, &dev));
  n = 0;
  ZE_CHECK(zesDeviceEnumMemoryModules(dev, &n, nullptr));
  require(n > 0, "no Sysman memory");
  std::vector<zes_mem_handle_t> modules(n);
  ZE_CHECK(zesDeviceEnumMemoryModules(dev, &n, modules.data()));
  uint64_t total = 0, free = 0;
  for (auto m : modules) {
    zes_mem_state_t state{ZES_STRUCTURE_TYPE_MEM_STATE};
    ZE_CHECK(zesMemoryGetState(m, &state));
    total += state.size;
    free += state.free;
  }
  std::cout << total << ' ' << free << '\n';
}

void sample(ze::Runtime &rt, Residency &load, const std::filesystem::path &out) {
  std::array<std::vector<const ResidentExpert *>, 3> tiers;
  for (const auto &e : load.experts) tiers.at(size_t(e.tier)).push_back(&e);
  for (const auto &v : tiers) require(v.size() >= 2, "need at least two real experts per tier");
  auto &disk = tiers.at(size_t(Tier::disk));
  std::vector<std::vector<DiskSpan>> misses;
  for (size_t i = 0; i < std::min<size_t>(10, disk.size()); ++i)
    misses.emplace_back(disk[i]->spans.begin(), disk[i]->spans.end());
  auto pending = load.backing().prefetch(std::move(misses));
  DiskBacking::Batch batch{};

  ze::Module module(rt, 0, ENGINE_KERNEL_DIR "/" + rt.cards()[0].ip() + "/mxfp4.bin");
  const auto kernel = module.kernel("dequant_mxfp4");
  ze::List queue(rt, 0, ze::List::immediate);
  auto *stage = static_cast<uint8_t *>(rt.alloc_device(0, kExpert));
  constexpr uint32_t values = 4096 * 768;
  auto *result = static_cast<float *>(rt.alloc_device(0, values * sizeof(float)));
  std::vector<uint8_t> packed(kExpert);
  std::vector<float> decoded(values);
  for (Tier tier : {Tier::gpu, Tier::host, Tier::disk}) {
    if (tier == Tier::disk) {
      batch = pending.get();
      const auto bytes = batch.leases.size() * kExpert;
      std::cout << "proof prefetch experts=" << batch.leases.size() << " threads=" << load.reader().pool().size()
                << " payload_B=" << bytes << " seconds=" << batch.seconds
                << " payload_GB/s=" << bytes / batch.seconds / 1e9 << '\n';
    }
    const std::string name = tier == Tier::gpu ? "gpu" : tier == Tier::host ? "host" : "disk";
    const auto &bank = tiers.at(size_t(tier));
    for (size_t i = 0; i < 2; ++i) {
      const auto &e = *bank[tier == Tier::disk || !i ? i : bank.size() - 1];
      const auto stem = out / (name + "-" + std::to_string(e.layer) + "-" + std::to_string(e.id));
      std::ofstream bytes(stem.string() + ".packed", std::ios::binary);
      std::ofstream floats(stem.string() + ".f32", std::ios::binary);
      if (tier == Tier::host) queue.copy(stage, e.data, kExpert);
      if (tier == Tier::disk) {
        size_t at = 0;
        for (size_t part = 0; part < 4; ++part) {
          const auto src = batch.leases.at(i).part(part);
          require(src.size() <= kExpert - at, "disk staging overflow");
          queue.copy(stage + at, src.data(), src.size());
          at += src.size();
        }
        require(at == kExpert, "incomplete expert");
      }
      const auto *base = tier == Tier::gpu ? e.data : stage;
      queue.copy(packed.data(), base, kExpert);
      queue.synchronize();
      bytes.write(reinterpret_cast<const char *>(packed.data()), packed.size());
      for (size_t part : {0u, 2u}) {
        const auto *codes = base + part * kExpert / 4;
        const auto *scales = codes + values / 2;
        queue.launch(kernel, {codes, scales, result, values}, values / 256, 1, 1, 256);
        queue.copy(decoded.data(), result, decoded.size() * sizeof(float));
        queue.synchronize();
        floats.write(reinterpret_cast<const char *>(decoded.data()), decoded.size() * sizeof(float));
      }
      bytes.close();
      floats.close();
      require(bytes.good() && floats.good(), "readback write failed");
      std::cout << "GPU dequant tier=" << name << " layer=" << e.layer << " expert=" << e.id << '\n';
    }
  }
}

void run(const char *path, const char *out, const char *pci, bool matmul) {
  uint64_t budget, trunk, host;
  require(bool(std::cin >> budget >> trunk >> host), "missing plan");
  std::vector<LayerPlan> plan(28);
  std::map<uint32_t, LayerPlan> layers;
  for (auto &p : plan) {
    require(bool(std::cin >> p.layer >> p.gpu >> p.host >> p.disk), "missing layer");
    require(layers.emplace(p.layer, p).second, "duplicate layer");
  }
  ze::Runtime rt;
  require(rt.ncards() == 1 && rt.cards()[0].pci == pci, "unexpected GPU visibility or PCI address");
  std::cout << "device=" << rt.cards()[0].name << " PCI=" << pci << " ZE_physical_B=" << rt.cards()[0].memory
            << " allocated_before_B=" << rt.device_bytes(0) << '\n';
  const auto start = Clock::now();
  const auto weights = load_weights(path);
  auto owner = std::make_unique<Residency>(rt, weights, plan);
  auto &load = *owner;
  const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  std::set<std::pair<uint32_t, uint32_t>> ids;
  uint64_t gpu = 0, arena = 0, disk = 0, dense = 0;
  for (auto &[name, ptr] : load.trunk) {
    require(ptr != nullptr, "missing trunk pointer");
    dense += weights.tensors.at(name).data.bytes;
  }
  for (const auto &e : load.experts) {
    const auto &p = layers.at(e.layer);
    require(e.id < 512 && ids.emplace(e.layer, e.id).second, "invalid or duplicate expert");
    const auto expected = e.id < p.gpu ? Tier::gpu : e.id < p.gpu + p.host ? Tier::host : Tier::disk;
    require(e.tier == expected && bool(e.data) == (e.tier != Tier::disk), "placement mismatch");
    (e.tier == Tier::gpu ? gpu : e.tier == Tier::host ? arena : disk)++;
  }
  require(ids.size() == 14336 && dense == trunk && arena * kExpert == host, "plan totals mismatch");
  require(rt.device_bytes(0) >= trunk + gpu * kExpert && rt.device_bytes(0) <= budget, "device allocation mismatch");
  std::cout << "load_seconds=" << elapsed << " device_B=" << rt.device_bytes(0) << " trunk_B=" << dense
            << " padding_B=" << rt.device_bytes(0) - dense - gpu * kExpert << " gpu=" << gpu << '/' << gpu * kExpert
            << " host=" << arena << '/' << arena * kExpert << " disk=" << disk << '/' << disk * kExpert
            << " total=" << ids.size() << '/' << ids.size() * kExpert << '\n';
  std::cout << "LOADED" << std::endl;
  std::string ack;
  require(bool(std::cin >> ack) && ack == "verify", "missing loaded-memory observation");
  if (matmul) return products(rt, std::move(owner), out);
  sample(rt, load, out);
  std::cout << "device_with_test_scratch_B=" << rt.device_bytes(0) << std::endl;
  verify_resident(rt, weights, load);
}
}  // namespace

int main(int argc, char **argv) try {
  std::cout << std::unitbuf;
  if (argc == 2 && std::string(argv[1]) == "--probe") probe();
  else if (argc == 4 || (argc == 5 && std::string(argv[4]) == "products")) run(argv[1], argv[2], argv[3], argc == 5);
  else throw std::runtime_error("use tools/check_nemochonk_load.py");
  return 0;
} catch (const std::exception &e) {
  std::cerr << "load check failed: " << e.what() << '\n';
  return 1;
}

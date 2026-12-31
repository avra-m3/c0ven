// The Level Zero layer: one driver, one context holding the active cards, memory, modules, kernels, command lists and
// events. Nothing above this file includes ze_api.h except through it. The features the design considered are
// mapped in docs/measurements/LEVEL_ZERO.md.
#pragma once

#include <level_zero/ze_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <initializer_list>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "ze/arch.h"

namespace engine::ze {

// Throws std::runtime_error naming the call and the result code.
void check(ze_result_t r, const char *what);
#define ZE_CHECK(call) ::engine::ze::check((call), #call)

// zeInit, with the cards' VMs out of page-fault mode (ADR-0037). The process's first zeInit fixes the mode, so every
// caller goes through this one.
ze_result_t init();

// True once a list has timed out or a device was lost in this process: the driver's calls, and its teardown at a
// normal exit, would wait on the stuck queue.
bool queue_stuck();
// Marks queues stuck so destructors skip Level Zero teardown after partial submission or device loss.
void mark_stuck();
// Evaluates a peer-probe Level Zero result: returns true on success, marks stuck and throws on
// ZE_RESULT_ERROR_DEVICE_LOST or a timed ZE_RESULT_NOT_READY, and records *why and returns false on other errors.
bool check_peer_probe(ze_result_t r, const std::string &what, std::string *why, bool timed = false);

struct Card {
  ze_device_handle_t device = nullptr;
  std::string name;
  std::string pci;                 // bus address, "0000:03:00.0"
  uint64_t memory = 0;             // device-local memory, bytes: the physical size where the driver reports it
  uint64_t max_alloc = 0;          // maxMemAllocSize
  uint32_t compute_ordinal = 0;    // command queue group with compute
  uint32_t copy_ordinal = UINT32_MAX;  // a copy-only group, if the card has one
  uint64_t timer_hz = 0;          // the global timestamp's ticks per second
  uint64_t timestamp_mask = 0;    // its valid bits
  uint32_t shared_system = 0;     // sharedSystemAllocCapabilities: how the card reaches the host's own memory
  uint32_t device_id = 0;
  uint32_t ip_version = 0;        // ze_device_ip_version_ext_t: architecture << 22 | release << 14 | revision
  std::string ip() const;         // "20.1.0", as ocloc names it; "" when not reported
  ArchProfile arch;
  ArchProfile profile() const {
    return arch.family != ArchFamily::unknown ? arch : build_arch_profile(ip_version, device_id, false);
  }
  bool is_hpg() const { return arch_family_from_ip(ip_version) == ArchFamily::xe_hpg; }
  uint32_t xe_cores = 0;          // slices x subslices per slice
  int32_t pcie_gen = -1, pcie_width = -1;  // the link's most, as the driver reports it; -1: unknown
  int64_t pcie_bytes_per_s = -1;
  // Runtime capabilities derived from ip_version and environment overrides.
  bool host_flag_polling = true;   // EU polling of host-written completion flags during decode
  bool writeback_mapping = false;  // mapped device allocations require cache-line flushes
  bool copy_2d_arena = true;       // copy_rows supports host arena strides above 256 KiB
};

// Flushes CPU cache lines covering [p, p + bytes) and orders them before later stores or PCIe readbacks.
void flush_cpu_writes(const void *p, size_t bytes);
// Issues a memory fence (flushing the line first when writeback is true) and reads one mapped byte over PCIe.
uint8_t readback_mapped_byte(const void *p, bool writeback);

class Library;

// Scoped to the retiring graph's destruction on the control thread. A published
// placement is not proof that the driver let go of the old context.
class Retirement {
 public:
  Retirement() noexcept;
  ~Retirement();
  Retirement(const Retirement &) = delete;
  Retirement &operator=(const Retirement &) = delete;
  // A rejected change can fail before a context exists. Only a committed
  // change must also prove the old context was closed.
  bool failed() const { return failed_ || queue_stuck(); }
  bool confirmed() const { return closed_ && !failed(); }
  static void note(ze_result_t status, bool context = false) noexcept;

 private:
  Retirement *previous_;
  bool failed_ = false, closed_ = false;
};

class Runtime {
 public:
  // Takes the first driver with GPUs. Before context creation, select may narrow the visible GPU count to
  // the first N cards after filtering and ordering by pci (empty: all). Throws if N exceeds the visible count or falls below min_cards.
  explicit Runtime(uint32_t min_cards = 1, std::function<uint32_t(uint32_t)> select = {},
                   const std::vector<std::string> &pci = {});
  // A group has local rank numbers and owns its allocations. The parent owns the shared context and outlives it.
  Runtime(Runtime &parent, const uint32_t *devices, uint32_t count);
  ~Runtime();
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  ze_context_handle_t context() const { return ctx_; }
  const std::vector<Card> &cards() const { return cards_; }
  uint32_t ncards() const { return (uint32_t)cards_.size(); }

  // Model-lifetime suballocations share a contiguous virtual range. Only pages covering actual
  // payload are backed. Calls outside the binding scope retain ordinary, individually freeable USM.
  struct Budget {
    virtual void device(Runtime &rt, uint32_t card, size_t bytes) = 0;
    virtual void pin(size_t bytes) = 0;
   protected:
    ~Budget() = default;
  };
  void budget(Budget *b) { budget_ = b; }
  void charge_host(size_t bytes) { if (budget_) budget_->pin(bytes); }
  void begin_binding();
  void end_binding() { packing_ = false; }
  struct Binding {
    uint8_t *base = nullptr;
    size_t limit = 0, used = 0, backed = 0, page = 0;
  };
  Binding binding(uint32_t card) const { return binding_.empty() ? Binding{} : binding_.at(card); }

  // Device memory on one card; host memory in the context, which every card and the CPU read.
  void *alloc_device(uint32_t card, size_t bytes, size_t align = 256);
  // One USM allocation even inside a binding. A remote kernel must see the whole buffer
  // through the peer import of the allocation containing its pointer.
  void *alloc_usm(uint32_t card, size_t bytes, size_t align = 256);
  void *alloc_host(size_t bytes, size_t align = 4096);
  // Device allocation with a CPU alias at cpu. Throws if export or mapping fails.
  // Touch pages after the first device copy. Before signalling, fence and read back through a
  // write-combining or uncached mapping. A write-back mapping is unsafe (ADR-0065, ADR-0082).
  void *alloc_device_mapped(uint32_t card, size_t bytes, uint8_t *&cpu, size_t align = 256);
  void free(void *p);
  // Destructor path. Check each allocation: freeing one may itself report device loss.
  void release(void *p, const char *owner) noexcept {
    if (!p || queue_stuck()) return;
    try {
      free(p);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "engine: %s release: %s\n", owner, e.what());
    } catch (...) {
      std::fprintf(stderr, "engine: %s release failed\n", owner);
    }
  }
  // Frees every device allocation on the card; host memory stays (a sleep: ADR-0032).
  void free_card(uint32_t card);
  size_t usm_bytes(uint32_t card, void *p) const {
    const auto [owner, bytes] = allocs_.at(p);
    if (owner != static_cast<int>(card)) throw std::logic_error("peer buffer is not local device USM");
    return bytes;
  }
  size_t allocation_size(const void *p) const { return allocs_.at(const_cast<void *>(p)).second; }
  uint64_t device_bytes(uint32_t card) const { return device_bytes_.at(card); }
  uint64_t host_bytes() const { return host_bytes_; }
  // Whether cards a and b transfer device memory directly both ways: checks zeDeviceCanAccessPeer and
  // zeDeviceGetP2PProperties, verifies a kernel's 64-byte stores into the other card's memory each way before a
  // small copy each way on a regular list (constructing a local Library when lib is null). Sets *why on false.
  bool peer_access(uint32_t a, uint32_t b, Library *lib = nullptr, std::string *why = nullptr);
  // Inventory hint only. Unlike peer_access this never submits work or grants permission to copy.
  bool peer_candidate(uint32_t a, uint32_t b) const;
  bool verified_peer(uint32_t card, ze_device_handle_t other) const;

  // Virtual memory (docs/measurements/LEVEL_ZERO.md, row 32): a reserved range of addresses whose blocks are mapped to device
  // memory and unmapped again, while the range stays where it is. vm_block is the granularity of both for large
  // ranges. A block of device memory backs one range at a time; vm_create counts it in device_bytes. free_card
  // unmaps and frees the card's ranges and blocks too.
  uint64_t vm_block(uint32_t card);
  void *vm_reserve(uint32_t card, size_t bytes);
  // Byte offset in a single reservation. Its base need not have the same alignment as a process address.
  size_t vm_offset(void *p, size_t bytes) const {
    auto it = ranges_.upper_bound(p);
    if (it == ranges_.begin()) throw std::logic_error("unreserved virtual address");
    --it;
    const auto offset = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(it->first);
    const auto size = it->second.second;
    if (offset > size || bytes > size - offset) throw std::logic_error("range exceeds device reservation");
    return offset;
  }
  ze_physical_mem_handle_t vm_create(uint32_t card, size_t bytes);
  // Map a block at an unoccupied address. A rejected mapping leaves the prior bindings unchanged.
  void vm_map(void *va, size_t bytes, ze_physical_mem_handle_t block);
  void vm_unmap(void *va, size_t bytes);
  struct Extent {
    uint8_t *va;
    uint32_t dev;
    size_t bytes;
    ze_physical_mem_handle_t handle;
  };
  std::vector<Extent> extents(void *va, size_t bytes) const;
  void retire(const Extent &part);
  void restore(Extent &part);

 private:
  void record_usm(void *p, int card, size_t bytes);
  void unmap_cpu(void *p);
  void *carve(uint32_t card, size_t bytes, size_t align);
  Budget *budget_ = nullptr;
  bool packing_ = false;
  std::vector<Binding> binding_;

  // The bidirectional kernel and copy probe succeeded for these pairs of local device indices.
  std::atomic<uint64_t> verified_{0};
  bool borrowed_ = false;
  ze_driver_handle_t driver_ = nullptr;
  ze_context_handle_t ctx_ = nullptr;
  std::vector<Card> cards_;
  std::vector<uint64_t> device_bytes_;
  uint64_t host_bytes_ = 0;
  std::map<void *, std::pair<int, size_t>> allocs_;  // card (-1: host; -2-card: carved), bytes
  std::map<void *, std::pair<int, size_t>> ranges_;  // reserved: card, bytes
  std::map<ze_physical_mem_handle_t, std::pair<int, size_t>> blocks_;  // card, bytes
  std::map<void *, ze_physical_mem_handle_t> mapped_;  // virtual base -> backing block
  std::map<void *, std::pair<void *, size_t>> cpu_maps_;  // allocation: its CPU mapping, bytes
};

// A module built ahead of time by ocloc, loaded on one card: its native binary, or with spirv_options its SPIR-V,
// which the driver compiles with those build options.
class Module {
 public:
  Module(Runtime &rt, uint32_t card, const std::string &path, const std::string *spirv_options = nullptr);
  ~Module();
  Module(const Module &) = delete;
  Module &operator=(const Module &) = delete;
  ze_kernel_handle_t kernel(const std::string &name);  // created once, owned by the module

 private:
  ze_module_handle_t mod_ = nullptr;
  std::map<std::string, ze_kernel_handle_t> kernels_;
};

// One kernel argument: a value of any size, or a pointer.
struct Arg {
  size_t size;
  const void *value;
  template <class T>
  Arg(const T &v) : size(sizeof(T)), value(&v) {}
};

// A pool of events every card and the host can signal and wait on.
class EventPool {
 public:
  EventPool(Runtime &rt, uint32_t count, bool timestamps = false);
  ~EventPool();
  EventPool(const EventPool &) = delete;
  EventPool &operator=(const EventPool &) = delete;
  ze_event_handle_t operator[](uint32_t i) const { return events_.at(i); }
  uint32_t size() const { return (uint32_t)events_.size(); }
  void synchronize(uint32_t i) const;  // host wait with the list deadline

 private:
  void release() noexcept;
  ze_event_pool_handle_t pool_ = nullptr;
  std::vector<ze_event_handle_t> events_;
};

// A command queue on one card, shared when recording a regular list in parts (List::split).
class Queue {
 public:
  Queue(Runtime &rt, uint32_t card, bool copy_engine = false, bool in_order = true);
  ~Queue();
  Queue(const Queue &) = delete;
  Queue &operator=(const Queue &) = delete;
  ze_command_queue_handle_t handle() const { return queue_; }
  uint32_t card() const { return card_; }
  uint32_t ordinal() const { return ordinal_; }
  bool in_order() const { return in_order_; }

 private:
  uint32_t card_;
  uint32_t ordinal_;
  bool in_order_;
  ze_command_queue_handle_t queue_ = nullptr;
};

// Across lists on this thread, count synchronize() waits and optionally time each launch.
// Supply two host USM ticks per launch, alive through execution. Record and execute each list
// once per trace segment; read the pairs in launch order after synchronization.
struct ListProfile {
  ListProfile(uint64_t *ticks, size_t capacity);
  ~ListProfile();
  ListProfile(const ListProfile &) = delete;
  ListProfile &operator=(const ListProfile &) = delete;
  uint64_t *ticks;
  size_t capacity, waits = 0, dropped = 0;
  double wait_ms = 0;
  double card_wait_ms[2]{};
  size_t card_waits[2]{};
  int group = -1;
  struct Launch {
    int group;
    std::string name;
    uint32_t card;
  };
  std::vector<Launch> launches;

 private:
  ListProfile *previous;
};

// An immediate list runs as appended; a regular list can be replayed. Only an out-of-order list can
// overlap launches within together(true/false). The next command waits for them all.
// The list and fence have one caller at a time (ADR-0077). Debug and ENGINE_CHECK_LISTS builds
// throw on concurrent use.
class List {
 public:
  enum Kind { immediate, regular };
  List(Runtime &rt, uint32_t card, Kind kind, bool copy_engine = false, bool in_order = true);
  List(Runtime &rt, Queue &queue);
  ~List();
  List(const List &) = delete;
  List &operator=(const List &) = delete;

  // Sets the arguments in order and appends the launch. Group counts are in work-groups.
  void launch(ze_kernel_handle_t k, std::initializer_list<Arg> args, uint32_t gx, uint32_t gy, uint32_t gz,
              uint32_t lx, uint32_t ly = 1, uint32_t lz = 1, ze_event_handle_t signal = nullptr,
              std::initializer_list<ze_event_handle_t> wait = {});
  void copy(void *dst, const void *src, size_t bytes, ze_event_handle_t signal = nullptr,
            std::initializer_list<ze_event_handle_t> wait = {});
  Runtime &runtime() const { return rt_; }
  bool same_device(const List &other) const {
    return rt_.cards()[card_].device == other.rt_.cards()[other.card_].device;
  }
  bool can_send(const List &other) const;
  // Only on one physical device. Peer writes use a probed pair in a single context.
  bool copy_from(List &source, void *dst, const void *src, size_t bytes);
  // rows copies of width bytes in one command: row r from src + r * src_pitch to dst + r * dst_pitch.
  void copy_rows(void *dst, size_t dst_pitch, const void *src, size_t src_pitch, size_t width, size_t rows);
  void fill(void *dst, const void *pattern, size_t pattern_size, size_t bytes);
  void wait(std::initializer_list<ze_event_handle_t> events);
  void signal(ze_event_handle_t e);
  void barrier();
  // Not in order only, and not while tracing: launches from together(true) to together(false) may overlap.
  void together(bool on);
  void timestamp(uint64_t *dst);  // the card's global timestamp, written when the list reaches it
  // Tracing (DESIGN.md, section 7): from here on, the card's timestamp after every launch into ts (host memory, cap
  // entries) and the kernel's name in trace_names(). ts[0] is written where trace() is called; launch i ends at
  // ts[i + 1].
  void trace(uint64_t *ts, size_t cap);
  void label(std::string name) { label_ = std::move(name); }  // names the next launch in the trace instead
  const std::vector<std::string> &trace_names() const { return trace_names_; }

  void split();                       // regular lists: close the current part and start another on the same queue
  void close();                       // regular lists: end recording
  void execute();                     // regular lists: submit on the card's queue (does not wait)
  void execute_part(uint32_t part);   // regular lists: submit one part of a split list
  void synchronize();                 // waits for everything submitted so far
  void synchronize_part(uint32_t part);  // waits for one submitted part of a split list
  void reset_list();                  // regular lists: empty it for recording again

  uint32_t card() const { return card_; }

 private:
  friend class Runtime;
  void add_part(ze_event_handle_t wait);
  struct Part {
    ze_command_list_handle_t list = nullptr;
    ze_fence_handle_t fence = nullptr;
    bool submitted = false;
  };
  // Marks the thread inside the list's calls (ENGINE_CHECK_LISTS): another thread's call throws, and the same
  // thread's nested calls pass.
  struct OneUser {
    explicit OneUser(List &l);
    ~OneUser();
    List &l;
    bool outer = false;
  };
  std::atomic<std::thread::id> user_{};

  Runtime &rt_;
  uint32_t card_;
  uint32_t ordinal_;
  Kind kind_;
  bool in_order_, together_ = false, owns_queue_ = true;
  ze_command_list_handle_t list_ = nullptr;
  ze_command_queue_handle_t queue_ = nullptr;
  ze_fence_handle_t fence_ = nullptr;
  bool submitted_ = false;
  std::vector<Part> parts_;
  std::vector<ze_event_pool_handle_t> split_pools_;
  std::vector<ze_event_handle_t> split_events_;
  uint64_t *trace_ = nullptr;
  size_t trace_cap_ = 0;
  std::vector<std::string> trace_names_;
  std::string label_;
};

// One event per sender in card order. Signal on the producer launch for a direct
// write or on the copy for a staged write.
struct Exchange {
  List &list;
  const EventPool *events;  // null for a local producer
  uint32_t base;

  ze_event_handle_t signal() const { return events ? (*events)[base + list.card()] : nullptr; }
  void send(void *dst, const void *src, size_t bytes) const { list.copy(dst, src, bytes, signal()); }
  void wait_from(uint32_t peer) const {
    if (events) list.wait({(*events)[base + peer]});
  }
  // Two-card convenience wrapper.
  void wait_peer() const {
    if (list.card() >= 2) throw std::invalid_argument("Exchange::wait_peer requires a two-card exchange");
    wait_from(1 - list.card());
  }
};

template <class ListAt>
void wait_step(uint32_t count, ListAt list_at) {
  for (uint32_t i = 0; i < count; ++i) list_at(i).synchronize();
}

// Reads a whole file; throws if it cannot.
std::vector<uint8_t> read_file(const std::string &path);

}  // namespace engine::ze

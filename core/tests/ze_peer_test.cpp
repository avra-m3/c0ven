// Peer probes and rollback of partially created objects on a synchronous CPU Level Zero fixture.
#include <numeric>

#include "test_util.h"
#include "ze/library.h"

namespace {
using namespace engine;
unsigned frees, launches, submissions;
unsigned wait_count;
bool lose_device, drop_store;
bool deny_map, mapped;
uint32_t *destination, bias;
uint32_t storage[4][1024];
unsigned allocated;

ze_result_t allocate(size_t bytes, void **p) {
  EXPECT(allocated < 4 && bytes <= sizeof(storage[0]), "unexpected peer buffer");
  *p = storage[allocated++];
  return ZE_RESULT_SUCCESS;
}

void reset() {
  allocated = frees = launches = submissions = 0;
}
}  // namespace

ze_result_t ZE_APICALL zeInit(ze_init_flags_t) { return ZE_RESULT_SUCCESS; }
ze_result_t ZE_APICALL zeDriverGet(uint32_t *n, ze_driver_handle_t *) {
  *n = 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceGet(ze_driver_handle_t, uint32_t *n, ze_device_handle_t *) {
  *n = 2;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t *p) {
  p->type = ZE_DEVICE_TYPE_GPU;
  // Select a family present even in a single-family build.
  const auto manifest = ze::read_file(ze::build_path(ENGINE_KERNEL_DIR "/families.txt"));
  const auto families = ze::parse_families_manifest(std::string(manifest.begin(), manifest.end()));
  if (!families.count("xe2") && families.count("xe_hpg"))
    static_cast<ze_device_ip_version_ext_t *>(p->pNext)->ipVersion = (12u << 22) | (55u << 14);
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t *, ze_device_memory_properties_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceGetMemoryAccessProperties(ze_device_handle_t, ze_device_memory_access_properties_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDevicePciGetPropertiesExt(ze_device_handle_t, ze_pci_ext_properties_t *) {
  return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
ze_result_t ZE_APICALL zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t *n,
                                                             ze_command_queue_group_properties_t *p) {
  *n = 1;
  if (p) p->flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeContextCreateEx(ze_driver_handle_t, const ze_context_desc_t *, uint32_t,
                                         ze_device_handle_t *, ze_context_handle_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceCanAccessPeer(ze_device_handle_t, ze_device_handle_t, ze_bool_t *can) {
  *can = 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeDeviceGetP2PProperties(ze_device_handle_t, ze_device_handle_t, ze_device_p2p_properties_t *p) {
  p->flags = ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeMemAllocDevice(ze_context_handle_t, const ze_device_mem_alloc_desc_t *, size_t bytes,
                                        size_t, ze_device_handle_t, void **p) {
  return allocate(bytes, p);
}
ze_result_t ZE_APICALL zeMemAllocHost(ze_context_handle_t, const ze_host_mem_alloc_desc_t *, size_t bytes,
                                      size_t, void **p) {
  return allocate(bytes, p);
}
ze_result_t ZE_APICALL zeMemFree(ze_context_handle_t, void *) {
  EXPECT(!ze::queue_stuck(), "second free on lost context");
  ++frees;
  return lose_device ? ZE_RESULT_ERROR_DEVICE_LOST : ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeVirtualMemMap(ze_context_handle_t, const void *, size_t, ze_physical_mem_handle_t, size_t,
                                       ze_memory_access_attribute_t) {
  EXPECT(!mapped, "replaced an existing mapping");
  if (deny_map) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
  mapped = true;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeVirtualMemUnmap(ze_context_handle_t, const void *, size_t) {
  EXPECT(mapped, "unmapped an absent block");
  mapped = false;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeModuleCreate(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t *,
                                      ze_module_handle_t *, ze_module_build_log_handle_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeKernelCreate(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeKernelDestroy(ze_kernel_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t ZE_APICALL zeKernelSetArgumentValue(ze_kernel_handle_t, uint32_t i, size_t, const void *value) {
  if (i == 0) std::memcpy(&destination, value, sizeof(destination));
  else std::memcpy(&bias, value, sizeof(bias));
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) {
  return ZE_RESULT_SUCCESS;
}
namespace {
unsigned until_failure, handles;
bool fail_close;

template <class Handle>
ze_result_t create(Handle *out) {
  if (until_failure && --until_failure == 0) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  *out = reinterpret_cast<Handle>(&handles);
  ++handles;
  return ZE_RESULT_SUCCESS;
}

ze_result_t destroy() {
  EXPECT(handles, "destroyed an unowned handle");
  --handles;
  return fail_close ? ZE_RESULT_ERROR_INVALID_ARGUMENT : ZE_RESULT_SUCCESS;
}

void map_retry(ze::Runtime &rt) {
  void *base = storage[0];
  auto block = reinterpret_cast<ze_physical_mem_handle_t>(storage[1]);
  const size_t bytes = sizeof(storage[0]);
  deny_map = true;
  try {
    rt.vm_map(base, bytes, block);
    EXPECT(false, "ignored failed device mapping");
  } catch (const std::runtime_error &) {
    EXPECT(!mapped, "unexpected mapping after rejection");
  }
  deny_map = false;
  rt.vm_map(base, bytes, block);
  try {
    rt.vm_map(base, bytes, block);
    EXPECT(false, "allowed duplicate mapping");
  } catch (const std::logic_error &) {
    EXPECT(mapped, "lost original mapping");
  }
  rt.vm_unmap(base, bytes);
  rt.vm_map(base, bytes, block);
  rt.vm_unmap(base, bytes);
}

void partial_creation(ze::Runtime &rt) {
  auto reject = [](unsigned at, auto make) {
    const unsigned before = handles;
    ze::Retirement retirement;
    until_failure = at;
    try {
      make();
      EXPECT(false, "failed creation %u accepted", at);
    } catch (const std::runtime_error &) {
      EXPECT(!until_failure && handles == before, "leaked a handle at creation %u: %u vs %u", at, handles, before);
      EXPECT(retirement.failed() == fail_close, "wrong cleanup verdict after creation %u", at);
    }
  };
  auto regular = [&] { ze::List list(rt, 0, ze::List::regular); };
  reject(2, regular);  // queue only
  reject(3, regular);  // queue and list
  {
    ze::Queue queue(rt, 0);
    reject(2, [&] { ze::List list(rt, queue); });
  }
  reject(4, [&] { ze::EventPool events(rt, 4); });
  // A split creates an event pool, an event, a second list and a second fence.
  reject(7, [&] {
    ze::List list(rt, 0, ze::List::regular);
    list.split();
  });
  fail_close = true;
  reject(3, regular);
  fail_close = false;
  EXPECT(!handles && !ze::queue_stuck(), "recovery blocked a clean retry");
}
}  // namespace

ze_result_t ZE_APICALL zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t,
                                                    const ze_command_queue_desc_t *, ze_command_list_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *,
                                            ze_command_queue_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeCommandListCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t *,
                                           ze_command_list_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeFenceCreate(ze_command_queue_handle_t, const ze_fence_desc_t *, ze_fence_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t,
                                         ze_device_handle_t *, ze_event_pool_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeEventCreate(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *out) {
  return create(out);
}
ze_result_t ZE_APICALL zeCommandListAppendBarrier(ze_command_list_handle_t, ze_event_handle_t, uint32_t,
                                                 ze_event_handle_t *) {
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandQueueDestroy(ze_command_queue_handle_t) { return destroy(); }
ze_result_t ZE_APICALL zeCommandListDestroy(ze_command_list_handle_t) { return destroy(); }
ze_result_t ZE_APICALL zeFenceDestroy(ze_fence_handle_t) { return destroy(); }
ze_result_t ZE_APICALL zeEventDestroy(ze_event_handle_t) { return destroy(); }
ze_result_t ZE_APICALL zeEventPoolDestroy(ze_event_pool_handle_t) { return destroy(); }
ze_result_t ZE_APICALL zeCommandListAppendMemoryCopy(ze_command_list_handle_t, void *dst, const void *src, size_t n,
                                                     ze_event_handle_t, uint32_t, ze_event_handle_t *) {
  std::memcpy(dst, src, n);
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandListAppendMemoryFill(ze_command_list_handle_t, void *dst, const void *pattern,
                                                     size_t, size_t n, ze_event_handle_t, uint32_t, ze_event_handle_t *) {
  std::memset(dst, *static_cast<const uint8_t *>(pattern), n);
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t,
                                                       const ze_group_count_t *groups, ze_event_handle_t, uint32_t,
                                                       ze_event_handle_t *) {
  ++launches;
  if (!drop_store) std::iota(destination, destination + groups->groupCountX * 64, bias);
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandListAppendWaitOnEvents(ze_command_list_handle_t, uint32_t n, ze_event_handle_t *events) {
  EXPECT(n == ++wait_count, "wrong wait count: %u", n);
  for (uint32_t i = 0; i < n; ++i)
    EXPECT(events[i] == reinterpret_cast<ze_event_handle_t>(uintptr_t(i + 1)), "wrong wait order");
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandListClose(ze_command_list_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t ZE_APICALL zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t *,
                                                        ze_fence_handle_t) {
  ++submissions;
  return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) { return ZE_RESULT_SUCCESS; }
ze_result_t ZE_APICALL zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) { return ZE_RESULT_SUCCESS; }

int main(int argc, char **) {
  unsetenv("ENGINE_NO_P2P");
  ze::Runtime rt(2);
  partial_creation(rt);
  {
    ze::List list(rt, 0, ze::List::regular);
    auto event = [](uintptr_t i) { return reinterpret_cast<ze_event_handle_t>(i); };
    list.wait({event(1)});
    list.wait({event(1), event(2)});
    list.wait({event(1), event(2), event(3)});
    EXPECT(wait_count == 3, "missing wait");
  }
  map_retry(rt);
  ze::Library lib(rt);
  std::string why;
  // Flash-Next and Qwen4 call the runtime directly, including the host fallback.
  for (bool drop : {false, true}) {
    reset();
    drop_store = drop;
    EXPECT(rt.peer_access(0, 1, &lib, &why) == !drop, "wrong peer verdict: %s", why.c_str());
    EXPECT(why.empty() == !drop && !ze::queue_stuck(), "wrong peer status");
    EXPECT(launches == (drop ? 1u : 2u) && submissions == (drop ? 1u : 4u), "wrong transfer sequence");
    EXPECT(!handles, "probe left %u lists, fences or queues", handles);
    EXPECT(frees == 4 && !rt.host_bytes() && !rt.device_bytes(0) && !rt.device_bytes(1), "probe leaked buffers");
  }
  std::puts("direct peer access and dropped-store fallback passed; four buffers freed per probe");
  reset();
  drop_store = argc > 1;
  lose_device = true;
  try {
    const bool ok = lib.peer_access();
    EXPECT(false, "cached peer result %d after device loss on free %u", ok, frees);
  } catch (const std::runtime_error &e) {
    EXPECT(ze::queue_stuck() && frees == 1 && std::strstr(e.what(), "zeMemFree"), "wrong failure: %s", e.what());
  }
}

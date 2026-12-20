// Host USM request and answer, after the producing writes. The acquire fence
// belongs inside the poll (docs/measurements/MEASUREMENTS.md#2026-10-11-doorbell).
#pragma once

static inline void publish_request(__global uint *seq, uint step) {
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  atomic_store_explicit((volatile __global atomic_uint *)seq, step, memory_order_release,
                        memory_scope_all_svm_devices);
}

static inline void await_answer(__global const uint *seq, uint step, __global uint *stuck) {
  for (uint i = 0; i < (1u << 30); i++) {
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    if (*(volatile __global const uint *)seq == step) return;
  }
  *stuck = 1;
}

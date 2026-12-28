// NoPE MQA: projection bytes enter the page pool directly, without Q/K normalization or rotation.
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "plan.h"
#include "attention_cells.h"
#include "kernel_sizes.h"
#define ATT_BF16
#define ATT_HEADS 16
#define ATT_SLOTS 16
#define ATT_KV 1
#define ATT_D 256
#define ATT_CELLS NANO_IDX_TOPK
static inline __global const ushort *nano_kv(__global const ushort *gpu, __global const ushort *host,
                                              uint resident, uint cell) {
  return cell < resident ? gpu + (ulong)cell * ATT_D : host + (ulong)(cell - resident) * ATT_D;
}
#include "attention_decode.inc"
// A two-card decode supplies eight query heads per card.
#undef ATT_HEADS
#define ATT_HEADS 8
#define attn_split attn_split8
#define attn_merge attn_merge8
#include "attention_decode.inc"
#undef attn_split
#undef attn_merge
#undef ATT_HEADS
#define ATT_HEADS 16

__kernel void attn_causal(uint pos, __global uint *cells, __global uint *count, __global const StepPlan *step) {
  uint r = get_group_id(0);
  causal_cells((step ? step->rows[r].pos : pos + r) + 1, get_local_id(0), get_local_size(0),
               cells + (ulong)r * ATT_CELLS, count + r);
}

__kernel void attn_store(__global const ushort *k, __global const ushort *v,
                         __global ushort *kc, __global ushort *vc, __global const uint *pt,
                         uint npp, __global const PromptPlan *prompt, __global const StepPlan *step,
                         __global ushort *host_k, __global ushort *host_v, uint resident,
                         __global const uint *physical) {
  uint r = get_group_id(0), d = get_local_id(0);
  uint slot = prompt ? prompt->slot : step->rows[r].slot;
  uint pos = prompt ? prompt->pos0 + r : step->rows[r].pos;
  uint cell = kv_cell(kv_page(pt, npp, slot, pos), pos);
  if (host_k) {
    ulong row = physical ? kv_cell(kv_page(physical, npp, slot, pos), pos) : pos;
    host_k[row * ATT_D + d] = k[r * ATT_D + d];
    host_v[row * ATT_D + d] = v[r * ATT_D + d];
  }
  if (cell < resident) {
    ulong to = (ulong)cell * ATT_D + d;
    kc[to] = k[r * ATT_D + d];
    vc[to] = v[r * ATT_D + d];
  }
}

__kernel void attn_transpose(__global const ushort *q, __global ushort *qt) {
  uint h = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  uint heads = get_num_groups(0);
  qt[(r * ATT_D + d) * heads + h] = q[(r * heads + h) * ATT_D + d];
}

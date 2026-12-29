// The layout of qwen4exp's per-sequence state and KV cache, and the records the core and the kernels share (C++20 and
// OpenCL C). The model is docs/spec/MODEL_LAYER.md and MODEL_IO.md; how a layer is split
// between the cards is docs/DESIGN.md, section 5.
#ifndef QWEN4EXP_LAYOUT_H
#define QWEN4EXP_LAYOUT_H

#include "qwen-family/index_layout.h"
#include "qwen-family/mtp_rows.h"
#include "step.h"
#include "types.h"
#include "qwen-family/rope_scaling.h"

// The kernels see the sizes in kernel_sizes.h. Model code in the core does not, and reads them from Shape (ADR-0064).
#ifdef __OPENCL_C_VERSION__
#include "kernel_sizes.h"
#endif

#define Q_HC_DIM (Q_HC * Q_EMBD)    // 10,240
#define Q_HC_MEAN (1.0f / Q_HC)     // the streams' mean, and the scale of the hyper-connections' down and inject products
#define Q_ATT_SCALE (1.0f / 16.0f)  // attention's 1 / sqrt(Q_ATT_D); shape.cpp asserts it

#define Q_ATT_SLOTS 16  // p_attn_xmx's query slots a KV head: its 12 heads, rounded up to 8 (prompt_attn.cl)

#define GDN_PARTS 4  // lanes per value column
#define Q_GDN_PROMPT_GR 4  // sub-groups per prompt recurrence work-group
#define Q_GDN_PROMPT_COLS 16  // value columns per prompt recurrence work-group
#define Q_GDN_HIST (Q_GDN_CONV - 1)               // the conv's rows of history: 3
#define Q_PLE_HIST (Q_PLE_DIL * Q_GDN_HIST)       // 9 positions of history

// The decode step's doorbell with the CPU (ADR-0011): the reader does a system-scope acquire fence, then a volatile
// load. Card 0 writes one record per layer in host memory, its step last; the CPU computes the misses and answers by
// its own flag. A layer with no miss is skipped by both.
#define MISS_USED 10    // the experts a record holds: its layout does not follow the file
#define MISS_EMBD 2560  // the values of the block's input it holds, the same way
#ifdef __OPENCL_C_VERSION__
#if Q_USED > MISS_USED
#error "a MissJob holds fewer experts than the kernels route"
#endif
#if Q_EMBD > MISS_EMBD
#error "a MissJob holds fewer values than the kernels' embedding"
#endif
#endif
typedef struct {
  u32 seq;                 // the step, written last, behind a release fence
  u32 nmiss;               // experts not on the cards
  i32 ids[MISS_USED];      // the misses' ids, then their weights
  float w[MISS_USED];
  i32 all[MISS_USED];      // every routed expert's id, for the swaps' counts
  float x[MISS_EMBD];      // the MoE block's input
} MissJob;
SHARED_ASSERT(sizeof(MissJob) == 8 + 12 * MISS_USED + 4 * MISS_EMBD, "MissJob layout");

#ifdef __OPENCL_C_VERSION__
SHARED_ASSERT(KV_PAGE_CELLS == Q_IDX_BLOCK, "a page is one indexer block");  // shape.cpp's static_assert checks this
#endif

#endif

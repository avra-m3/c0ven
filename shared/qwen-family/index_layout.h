// Qwen indexer and KV cell layout shared by host, decode and prompt passes.
#ifndef QWEN_FAMILY_INDEX_LAYOUT_H
#define QWEN_FAMILY_INDEX_LAYOUT_H

#include "types.h"

#define Q_ATT_SPLIT 64  // cells per decode attention split (attn_split's ATT_SPLIT)
#define Q_ATT_XMX_SG 16  // p_attn_xmx's sub-groups a work-group; its queries' local memory is sized for them
#define Q_IDX_CELLS (Q_IDX_TOPK + Q_IDX_BLOCK - 1)  // row stride: whole blocks and an unfinished tail
#define Q_IDX_BLOCKS (Q_IDX_TOPK / Q_IDX_BLOCK)
#define Q_IDX_XMX_ROWS 16  // p_idx_score_xmx's rows per work-group
#define Q_IDX_XMX_TB 2  // p_idx_score_xmx's blocks per sub-group lane
#define Q_IDX_XMX_SG 4  // p_idx_score_xmx's sub-groups per work-group

// A slot's rotation in a decode step (docs/spec/MODEL_VISION.md, section 4.2). With images in the prompt a position is
// three numbers (time, height, width) and no longer the cell: a decode row at cell c turns by c - delta on all three.
// The indexer's block that starts at cell blk turns by (t, h, w), the positions of that cell, which may lie in an
// image; a later block turns by its first cell less delta. Without images delta is 0 and (t, h, w) = (blk, blk, blk).
typedef struct {
  u32 delta;
  u32 blk;
  u32 t, h, w;
  u32 pad[3];
} SlotRope;
SHARED_ASSERT(sizeof(SlotRope) == 32, "SlotRope layout");

// A prompt chunk's positions are (t, h, w, 0) per cell in host memory, from the first cell of the chunk's first block
// (pos0 rounded down to a multiple of 4) to its last row.

// The 8-bit KV cache: Q8_0 blocks of 32 values, 34 bytes (docs/spec/QUANT_FORMATS.md, Q8_0). One head of 256 values
// is 8 blocks, 272 bytes; one indexer key of 128 values is 4 blocks, 136 bytes.
#define Q8_BLOCK 34
#define KV_HEAD_BYTES ((Q_ATT_D / 32) * Q8_BLOCK)
#define IDX_KEY_BYTES ((Q_IDX_D / 32) * Q8_BLOCK)

// The KV cache in pages (docs/DESIGN.md, section 4). A page is 4 cells, one indexer block. Each attention layer of a
// card has one pool of pages; cell 4p + j of the pool is cell j of page p, with K and V for the card's KV heads. A
// slot's row of the page table maps its logical page i (cells 4i .. 4i + 3) to a page of the pool, the same id on
// both cards; Python keeps the table and decides it. The indexer's keys are split by position: with C cards, page p's
// raw and pooled keys live on card p % C at local page p / C, so logical page i maps only to a page with
// p % C == i % C. The draft layer's KV is not paged: its kernels get no table, and slot s's logical page i is page
// s npp + i of its own pool.
#endif

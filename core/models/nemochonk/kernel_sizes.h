// Attention layout and indexer LayerNorm epsilon shared by the target and sequential MTP.
#pragma once

#define NANO_IDX_TOPK 2048
#define NANO_IDX_EPS 1e-6
#define NANO_KV_DIM 256
#define NANO_INDEX_DIM 128
// Each cell holds all E4M3FN codes, followed by one UE8M0 byte per block of 32.
#define NANO_FP8_BYTES(dim) ((dim) + (dim) / 32)

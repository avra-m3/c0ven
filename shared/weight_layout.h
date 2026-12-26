// Device weight layout identifiers shared between C++20 and OpenCL C 3.0 (ADR-0024 item 5, ADR-0108).
#ifndef SHARED_WEIGHT_LAYOUT_H
#define SHARED_WEIGHT_LAYOUT_H

#include "types.h"

#define WL_ROW_MAJOR 0u
#define WL_QUANT_RUNS 1u
#define WL_QUANT_FILE 2u
#define WL_VNNI_8x16 3u

// Bytes required for an 8x16 VNNI-packed 16-bit weight matrix of [rows][cols] (tail rows zero-padded to 8).
SHARED_FN u64 wl_vnni_8x16_bytes(u64 rows, u64 cols) { return ((rows + 7u) / 8u) * 8u * cols * 2u; }

#endif

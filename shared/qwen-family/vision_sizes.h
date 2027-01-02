// Qwen image encoder tiles shared by host launches and OpenCL kernels. Model sizes are kernel arguments.
#ifndef QWEN_FAMILY_VISION_SIZES_H
#define QWEN_FAMILY_VISION_SIZES_H

#define V_EMB_PATCHES 8
#define V_EMB_WI 128
#define V_EMB_COLS 4  // output channels per work-item
#define V_ATTN_TILES 5  // 16-value output tiles per attention group
#define V_PIX_MEAN 0.5f
#define V_PIX_STD 0.5f

#endif

// Xe2 prompt kernels share the paged decode layout.
#include "attention_bf16.h"
#define ATT_TWO_PASS
#include "attention_prompt.inc"
#undef ATT_TWO_PASS
#define ATT_FP32_PV
#include "attention_prompt.inc"
#undef ATT_FP32_PV

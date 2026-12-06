# Qwen4-35B-A3B kernels; each module binds this model's layout and tile sizes.
set(ENGINE_MODEL_HEADER_FAMILY qwen-family)
set(qwen4_sizes -I${CMAKE_SOURCE_DIR}/core/models/qwen4)
set(qwen4_router -DQ_EXPERTS=256 ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b SOURCE kernels/models/qwen4/layer.cl OPTIONS ${qwen4_router})
engine_add_kernel_module(qwen4_35b_r8 SOURCE kernels/models/qwen4/layer.cl OPTIONS ${qwen4_router} -DSTEP_ROWS=8)

# Qwen4-35B-A3B kernels; each module binds this model's layout and tile sizes.
set(ENGINE_MODEL_HEADER_FAMILY qwen-family)
set(qwen4_sizes -I${CMAKE_SOURCE_DIR}/core/models/qwen4)
set(qwen4_router -DQ_IDX_PARTIAL=0 -DRT_EXPERTS=256 ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b SOURCE kernels/shared/qwen-family/layer.cl OPTIONS ${qwen4_router})
engine_add_kernel_module(qwen4_35b_r8 SOURCE kernels/shared/qwen-family/layer.cl OPTIONS ${qwen4_router} -DSTEP_ROWS=8)
engine_add_kernel_module(qwen4_35b_prompt SOURCE kernels/shared/qwen-family/prompt.cl OPTIONS ${qwen4_router})
engine_add_kernel_module(qwen4_35b_attn SOURCE_XE2 kernels/shared/qwen-family/xe2/prompt_attn.cl
                         SOURCE_XE_HPG kernels/shared/qwen-family/xe_hpg/prompt_attn.cl
                         OPTIONS -cl-intel-256-GRF-per-thread ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_gdn SOURCE kernels/shared/qwen-family/prompt_gdn.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_dflash SOURCE kernels/models/qwen4/dflash.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_vision SOURCE kernels/shared/qwen-family/vision.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_vision_attn SOURCE_XE2 kernels/shared/qwen-family/xe2/vision_attn.cl
                         SOURCE_XE_HPG kernels/shared/qwen-family/xe_hpg/vision_attn.cl
                         OPTIONS -cl-intel-256-GRF-per-thread ${qwen4_sizes})

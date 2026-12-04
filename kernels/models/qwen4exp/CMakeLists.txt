# Kernel modules for the models whose GGUF architecture is qwen4exp (ADR-0024 item 3).

# The decode and prompt routers use the model's compiled shape and expert count (shape.cpp).
function(qwen4exp_routers prefix suffix experts)
  set(opts -DQ_EXPERTS=${experts} ${ARGN} -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp
           -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4exp)
  engine_add_kernel_module(${prefix}${suffix} SOURCE kernels/models/qwen4exp/layer.cl OPTIONS ${opts})
  engine_add_kernel_module(${prefix}${suffix}_r8 SOURCE kernels/models/qwen4exp/layer.cl OPTIONS ${opts} -DSTEP_ROWS=8)
  engine_add_kernel_module(${prefix}_prompt${suffix} SOURCE kernels/models/qwen4exp/prompt.cl OPTIONS ${opts})
endfunction()
qwen4exp_routers(qwen4exp "" 512)
qwen4exp_routers(qwen4exp _e256 256)
qwen4exp_routers(qwen4_35b "" 256 -DQWEN4_35B)

function(qwen4exp_attention_and_dflash prefix)
  set(opts ${ARGN} -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
  engine_add_kernel_module(${prefix}_attn SOURCE kernels/models/qwen4exp/prompt_attn.cl
                           SOURCE_HPG kernels/models/qwen4exp/prompt_attn_hpg.cl
                           OPTIONS ${opts} -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4exp)
  engine_add_kernel_module(${prefix}_dflash SOURCE kernels/models/qwen4exp/dflash.cl OPTIONS ${opts})
endfunction()
qwen4exp_attention_and_dflash(qwen4exp)
qwen4exp_attention_and_dflash(qwen4_35b -DQWEN4_35B)

engine_add_kernel_module(qwen4exp_gdn SOURCE kernels/models/qwen4exp/prompt_gdn.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
# The image encoder's steps between its products (docs/spec/MODEL_VISION.md).
engine_add_kernel_module(qwen4exp_vision SOURCE kernels/models/qwen4exp/vision.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
engine_add_kernel_module(qwen4exp_vision_attn SOURCE kernels/models/qwen4exp/vision_attn.cl
                         SOURCE_HPG kernels/models/qwen4exp/vision_attn_hpg.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)

# Kernel modules, built ahead of time by ocloc (cmake/kernels.cmake).

engine_add_kernel_module(smoke SOURCE kernels/smoke.cl)  # Runtime::peer_access
if(BUILD_TESTING)
  set(test_kernels -DENGINE_TEST_KERNELS)
  engine_add_kernel_module(xmx_tiles_test FAMILIES xe2 SOURCE kernels/xmx_tiles_test.cl)

  # The SwiGLU limit (kernels/include/swiglu.h) at 10, for core/tests/swiglu_limit_test.cpp: one variant of each module
  # that computes it, for IQ4_XS gate and up.
  engine_add_kernel_module(common_limit10 SOURCE kernels/common.cl OPTIONS ${test_kernels} -DSWIGLU_LIMIT=10.0f)
  engine_add_kernel_module(matvec_iq4_xs_l16_limit10 SOURCE kernels/quant/matvec.cl
                           OPTIONS -DQTYPE=QT_IQ4_XS -DLANES=16 -DSWIGLU_LIMIT=10.0f -I${CMAKE_SOURCE_DIR}/kernels/quant)
  engine_add_kernel_module(moe_iq4_xs_g2_limit10 SOURCE kernels/quant/moe.cl
                           OPTIONS -DQTYPE=QT_IQ4_XS -DGROUP=2 -DSWIGLU_LIMIT=10.0f -I${CMAKE_SOURCE_DIR}/kernels/quant
                           OPTIONS_XE_HPG -cl-intel-256-GRF-per-thread)
  engine_add_kernel_module(qgemm_iq4_xs_file_limit10 SOURCE kernels/quant/qgemm.cl
                           OPTIONS -DQTYPE=QT_IQ4_XS -DLAYOUT_FILE -DSWIGLU_LIMIT=10.0f -cl-intel-256-GRF-per-thread
                           -I${CMAKE_SOURCE_DIR}/kernels/quant)
endif()

engine_add_kernel_module(common SOURCE kernels/common.cl OPTIONS ${test_kernels})
# The same for the decode steps of up to 8 rows (STEP_NARROW_ROWS, shared/step.h).
engine_add_kernel_module(common_r8 SOURCE kernels/common.cl OPTIONS -DSTEP_ROWS=8)
engine_add_kernel_module(gemm_f16 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -cl-intel-256-GRF-per-thread)
engine_add_kernel_module(gemm_bf16 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -DBF16 -cl-intel-256-GRF-per-thread)
# bf16 with tiles of 4 tokens, for the prompt's products whose K or N is short (kernels/arch/<family>/gemm.cl).
engine_add_kernel_module(gemm_bf16_t4n2 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -DBF16 -DTM=4 -DTN=2)
engine_add_kernel_module(gemm_bf16_t4n1 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -DBF16 -DTM=4 -DTN=1)
# bf16, 32 tokens by 32 rows a sub-group, 11 sub-groups a work-group: one work-group covers the hyper-connections' 324
# columns (kernels/arch/<family>/gemm.cl).
engine_add_kernel_module(gemm_bf16_t4n2s11 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -DBF16 -DTM=4 -DTN=2 -DGEMM_SG=11)
# Nine sub-groups cover Qwen4's 260 columns.
engine_add_kernel_module(gemm_bf16_t4n2s9 SOURCE_XE2 kernels/arch/xe2/gemm.cl SOURCE_XE_HPG kernels/arch/xe_hpg/gemm.cl
                         OPTIONS -DBF16 -DTM=4 -DTN=2 -DGEMM_SG=9)
# Each architecture's own modules (ADR-0061).
add_subdirectory(models/qwen4exp)
add_subdirectory(models/qwen4)
add_subdirectory(models/nemochonk)

engine_add_kernel_module(moe_mxfp4 SOURCE kernels/quant/moe_mxfp4.cl)

# Weight types with matrix-vector and prompt products.
set(ENGINE_QUANT_TYPES Q8_0 Q4_0 Q5_0 Q5_1 Q2_0 IQ4_NL IQ4_XS Q2_K Q3_K Q4_K Q5_K Q6_K IQ1_S IQ1_M IQ2_XXS IQ2_XS
    IQ2_S IQ3_XXS IQ3_S)

# One matrix-vector module per weight type and lanes per row: matvec_<type>_l<lanes>, up to 8 tokens a weight read,
# and matvec_<type>_l<lanes>_t16, up to 16, for the decode steps of more than 8 rows.
foreach(type ${ENGINE_QUANT_TYPES})
  string(TOLOWER ${type} lower)
  foreach(lanes 16 8 4)
    engine_add_kernel_module(matvec_${lower}_l${lanes} SOURCE kernels/quant/matvec.cl
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -I${CMAKE_SOURCE_DIR}/kernels/quant)
    engine_add_kernel_module(matvec_${lower}_l${lanes}_t16 SOURCE kernels/quant/matvec.cl
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DMAXT=16 ${test_kernels}
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
  endforeach()
endforeach()

# The prompt path's quantised products, one module per type in the runs layout (qgemm_<type>), and also in the file's
# layout (qgemm_<type>_file), for the experts streamed to the cards: any type may be an expert type.
foreach(type ${ENGINE_QUANT_TYPES})
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(qgemm_${lower} SOURCE kernels/quant/qgemm.cl
                           OPTIONS -DQTYPE=QT_${type} -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/kernels/quant)
  engine_add_kernel_module(qgemm_${lower}_file SOURCE kernels/quant/qgemm.cl
                           OPTIONS -DQTYPE=QT_${type} -DLAYOUT_FILE -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()

foreach(type Q5_K Q6_K)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(qgemm_${lower}_banded FAMILIES xe2 SOURCE kernels/quant/qgemm.cl
                           OPTIONS -DQTYPE=QT_${type} -DDOWN_BANDS -cl-intel-256-GRF-per-thread
                                   -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()

# Each work-group shares its gate/up codebook on Xe2. The cut must contain whole groups.
function(qgemm_wide suffix width)
  foreach(type IQ2_S IQ3_XXS IQ3_S)
    string(TOLOWER ${type} lower)
    engine_add_kernel_module(qgemm_${lower}_${suffix} FAMILIES xe2 SOURCE kernels/quant/qgemm.cl
                             OPTIONS -DQTYPE=QT_${type} -DQG_WIDTH=${width} -cl-intel-256-GRF-per-thread
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
  endforeach()
  engine_add_kernel_module(qgemm_iq2_s_file_${suffix} FAMILIES xe2 SOURCE kernels/quant/qgemm.cl
                           OPTIONS -DQTYPE=QT_IQ2_S -DQG_WIDTH=${width} -DLAYOUT_FILE -cl-intel-256-GRF-per-thread
                                   -I${CMAKE_SOURCE_DIR}/kernels/quant)
endfunction()
qgemm_wide(wide 160)
qgemm_wide(wide128 128)

# The decode step's expert products for the experts' types, one module per type and largest group: moe_<type>_g<a>.
# Gate/up modules with groups larger than 1 spill under 128 GRFs on Xe-HPG, so request 256 GRFs there only.
set(ENGINE_MOE_GU_TYPES IQ2_S IQ3_XXS IQ3_S IQ4_XS IQ2_XXS IQ2_XS IQ1_S IQ1_M Q2_K)
foreach(type IQ2_S IQ3_XXS IQ3_S IQ4_XS IQ4_NL Q2_0 Q8_0 Q5_1 IQ2_XXS IQ2_XS IQ1_S IQ1_M Q2_K MXFP4)
  string(TOLOWER ${type} lower)
  foreach(a 1 2 3 4 6 8)
    if(type STREQUAL "MXFP4" AND a GREATER 4)
      continue()
    endif()
    set(hpg_opts "")
    if(type IN_LIST ENGINE_MOE_GU_TYPES AND a GREATER 1)
      set(hpg_opts OPTIONS_XE_HPG -cl-intel-256-GRF-per-thread)
    endif()
    engine_add_kernel_module(moe_${lower}_g${a} SOURCE kernels/quant/moe.cl
                             OPTIONS -DQTYPE=QT_${type} -DGROUP=${a} -I${CMAKE_SOURCE_DIR}/kernels/quant
                             ${hpg_opts})
    if(type STREQUAL "MXFP4")
      # Match the standalone activation's tanh rounding without changing split W1, W2 or the draft head.
      engine_add_kernel_module(moe_mxfp4_w1_g${a} SOURCE kernels/quant/moe.cl
                               OPTIONS -DQTYPE=QT_MXFP4 -DGROUP=${a} -DFULL_W1 -cl-mad-enable -DA8_MAD_ENABLE
                                       -I${CMAKE_SOURCE_DIR}/kernels/quant)
    endif()
  endforeach()
endforeach()

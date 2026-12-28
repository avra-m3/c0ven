# The C++20 core: Level Zero, memory, loading, the step, the CPU's expert work (ADR-0022, ADR-0024).

add_library(engine_core STATIC
  api/drafter.cpp
  api/draft_gate.cpp
  api/lookup.cpp
  api/swap_cadence.cpp
  api/sampling.cpp
  cpu/arena.cpp
  cpu/experts.cpp
  cpu/features.cpp
  cpu/multirow.cpp
  cpu/mxfp4.cpp
  load/backing.cpp
  load/codebooks.cpp
  load/direct.cpp
  load/gguf.cpp
  load/mxfp8.cpp
  load/runs.cpp
  load/safetensors.cpp
  load/weight_layout.cpp
  models/open.cpp
  models/shared/dflash_drafter.cpp
  models/shared/dflash_loader.cpp
  models/shared/dflash_record.cpp
  models/shared/dflash_runtime.cpp
  models/shared/expert_movement.cpp
  models/shared/mtp_drafter.cpp
  models/shared/qwen-family/expert_load.cpp
  models/shared/qwen-family/groups.cpp
  models/shared/qwen-family/placement.cpp
  models/shared/qwen-family/mtp_shape.cpp
  models/shared/qwen-family/ngram.cpp
  models/shared/qwen-family/swap_reads.cpp
  models/shared/qwen-family/vision.cpp
  util/host_pool.cpp
  util/json.cpp
  util/parallel.cpp
  ze/arch.cpp
  ze/ze.cpp)
option(ENGINE_STREAM_VISION_WEIGHTS "Stage image weights from spare reserved pages" OFF)
if(ENGINE_STREAM_VISION_WEIGHTS)
  target_compile_definitions(engine_core PRIVATE ENGINE_STREAM_VISION_WEIGHTS)
endif()
option(ENGINE_TERMINAL_FORK "Try a same-page terminal sibling for greedy Qwen4 DFlash verification" OFF)
add_library(engine_core_build INTERFACE)
if(ENGINE_TERMINAL_FORK)
  target_compile_definitions(engine_core_build INTERFACE ENGINE_TERMINAL_FORK)
endif()
target_include_directories(engine_core_build INTERFACE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/shared
                           ${CMAKE_SOURCE_DIR}/include)
target_include_directories(engine_core_build SYSTEM INTERFACE ${ENGINE_GGML_INCLUDE_DIR})
target_include_directories(engine_core PRIVATE ${ENGINE_GGML_SRC_DIR})
# The core links no ggml: each library below links one level's (cmake/ggml.cmake), and the tests the first level's.
target_link_libraries(engine_core_build INTERFACE PkgConfig::LEVEL_ZERO Threads::Threads)
target_link_libraries(engine_core PUBLIC engine_core_build PRIVATE engine_warnings)
target_compile_options(engine_core_build INTERFACE "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.")
target_compile_definitions(engine_core_build INTERFACE ENGINE_KERNEL_DIR="kernels")
target_link_libraries(engine_core PRIVATE ${CMAKE_DL_LIBS})
# A command list called from a second thread while one is inside it throws (ze/ze.h, List). On in builds without NDEBUG.
option(ENGINE_CHECK_LISTS "Check that one thread at a time calls each command list" OFF)

# The same host methods compile against each model's private class and card layout.
foreach(model qwen4exp qwen4)
  add_library(${model}_cache OBJECT
    models/shared/qwen-family/kv_share.cpp
    models/shared/qwen-family/mtp_weights.cpp
    models/shared/qwen-family/state.cpp
    models/shared/qwen-family/swap.cpp)
  target_link_libraries(${model}_cache PRIVATE engine_core_build engine_warnings)
  target_include_directories(${model}_cache PRIVATE models/${model})
  target_compile_definitions(${model}_cache PRIVATE QWEN_MODEL=${model})
  target_sources(engine_core PRIVATE $<TARGET_OBJECTS:${model}_cache>)
endforeach()
if(ENGINE_CHECK_LISTS)
  foreach(target engine_core qwen4exp_cache qwen4_cache)
    target_compile_definitions(${target} PRIVATE ENGINE_CHECK_LISTS)
  endforeach()
endif()

# Each model adds its own sources; models/open.cpp selects by the file's header or params.json.
add_subdirectory(models/nemochonk)
add_subdirectory(models/qwen4exp)
add_subdirectory(models/qwen4)

# The multi-row dots copy ggml's AVX2 paths; multirow.cpp checks the CPU before using them.
set_source_files_properties(cpu/multirow.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")

add_subdirectory(tests)

# The libraries the control plane loads (ctypes): the C ABI over the core, one for each CPU level, libengine-<level>.so.
# libengine.so links to the first level's; the control plane loads, from beside it, the first level the CPU has
# (engine/api/native.py).
foreach(level ${ENGINE_CPU_LEVELS})
  if(level STREQUAL ENGINE_CPU_TEST_LEVEL)
    set(target engine)
  else()
    set(target engine_${level})
  endif()
  add_library(${target} SHARED api/engine_api.cpp)
  target_link_libraries(${target} PRIVATE engine_core ggml_${level} engine_warnings)
  # Only the C ABI is exported: the static libraries' symbols (the core's, ggml's) stay inside.
  target_link_options(${target} PRIVATE -Wl,--exclude-libs,ALL)
  set_target_properties(${target} PROPERTIES OUTPUT_NAME engine-${level} C_VISIBILITY_PRESET hidden
                        CXX_VISIBILITY_PRESET hidden)
  target_compile_definitions(${target} PRIVATE ENGINE_API_EXPORT)
endforeach()
add_custom_command(TARGET engine POST_BUILD
                   COMMAND ${CMAKE_COMMAND} -E create_symlink libengine-${ENGINE_CPU_TEST_LEVEL}.so libengine.so
                   WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)

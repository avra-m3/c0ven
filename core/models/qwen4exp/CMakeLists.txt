# qwen4exp's part of the core (ADR-0024 item 3).

target_sources(engine_core PRIVATE
  dflash.cpp
  model.cpp
  mtp.cpp
  prompt.cpp
  shape.cpp
  ring.cpp
  vision.cpp)
# The profile that chooses the cached experts when Options::routing_profile is not given (tools/route_profile.cpp).
file(RELATIVE_PATH profile "${CMAKE_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/routing_profile.tsv")
target_compile_definitions(engine_core PRIVATE
                           ENGINE_QWEN4EXP_ROUTING_PROFILE="${profile}")

# Qwen4's part of the core (ADR-0024 item 3).

target_sources(engine_core PRIVATE
  dflash.cpp
  model.cpp
  mtp.cpp
  prompt.cpp
  shape.cpp
  ring.cpp
  vision.cpp)

option(ENGINE_STREAM_VISION_WEIGHTS "Read Qwen4 image weights into two host slots per image" OFF)
if(ENGINE_STREAM_VISION_WEIGHTS)
  target_compile_definitions(engine_core PRIVATE ENGINE_STREAM_VISION_WEIGHTS)
endif()

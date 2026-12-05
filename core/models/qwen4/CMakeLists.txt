# Qwen4's part of the core (ADR-0024 item 3).

target_sources(engine_core PRIVATE
  dflash.cpp
  kv_share.cpp
  model.cpp
  mtp.cpp
  prompt.cpp
  shape.cpp
  state.cpp
  swap.cpp
  vision.cpp)

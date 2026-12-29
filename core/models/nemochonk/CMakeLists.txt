target_sources(engine_core PRIVATE weights.cpp gguf.cpp residency.cpp migration.cpp gdp.cpp mqa.cpp ffn.cpp router.cpp
                                   placement.cpp experts.cpp misses.cpp moe.cpp staging.cpp mixers.cpp dflash.cpp model.cpp
                                   vision.cpp pixtral.cpp pixtral_gpu.cpp)

set(nano_include -I${CMAKE_CURRENT_SOURCE_DIR} -I${CMAKE_SOURCE_DIR}/core/models/nemochonk)
set(nano_large ${nano_include} -cl-intel-256-GRF-per-thread)
engine_add_kernel_module(ffn_bf16 SOURCE kernels/models/nemochonk/ffn_bf16.cl)
engine_add_kernel_module(router_bf16 SOURCE kernels/models/nemochonk/router_bf16.cl)
engine_add_kernel_module(index_bf16 SOURCE kernels/models/nemochonk/index_bf16.cl OPTIONS ${nano_include})
engine_add_kernel_module(attention_bf16 SOURCE_XE2 kernels/models/nemochonk/attention_bf16.cl
                         SOURCE_XE_HPG kernels/models/nemochonk/xe_hpg/attention_bf16.cl
                         OPTIONS ${nano_large})
engine_add_kernel_module(gdn_bf16 SOURCE kernels/models/nemochonk/gdn_bf16.cl OPTIONS ${nano_large})
engine_add_kernel_module(gdp_chunk SOURCE_XE2 kernels/models/nemochonk/gdp_chunk.cl
                         SOURCE_XE_HPG kernels/models/nemochonk/xe_hpg/gdp_chunk.cl
                         OPTIONS ${nano_large})
engine_add_kernel_module(nano_dflash SOURCE kernels/models/nemochonk/dflash.cl OPTIONS ${nano_include})
engine_add_kernel_module(pixtral SOURCE kernels/models/nemochonk/pixtral.cl)

# Kernels are OpenCL C, compiled ahead of time by ocloc into native binaries (ADR-0003), one set per chip in
# ENGINE_AOT_DEVICES, each in a directory named for the chip's IP version, which the core matches to each card's. Each
# module compiles to SPIR-V once per chip family under spirv/<family>/, then to each chip's binary via -spirv_input
# (ADR-0081, ADR-0125); the core builds from SPIR-V when no directory matches. The source is built with -cl-std=CL3.0:
# without it ocloc compiles OpenCL C 1.2. Divides and sqrt are rounded correctly, as ggml's CPU code rounds them
# (ADR-0052).

option(ENGINE_PREBUILT_KERNELS "Use kernel binaries and SPIR-V already in ENGINE_KERNEL_DIR" OFF)
if(NOT ENGINE_PREBUILT_KERNELS)
  find_program(ENGINE_OCLOC ocloc)
  if(NOT ENGINE_OCLOC)
    message(FATAL_ERROR "ocloc not found: install intel-ocloc, pinned in docs/adr/0002-pin-the-toolchain.md")
  endif()
endif()
set(ENGINE_AOT_DEVICES "bmg-g21;bmg-g31;acm-g10;acm-g11;acm-g12"
    CACHE STRING "ocloc -device values, one binary set each (ADR-0002, ADR-0057, ADR-0082)")
set(ENGINE_KERNEL_DIR "${CMAKE_BINARY_DIR}/kernels" CACHE INTERNAL "")
file(MAKE_DIRECTORY ${ENGINE_KERNEL_DIR})

# Known device-to-IP mappings let ENGINE_PREBUILT_KERNELS configure without invoking ocloc.
set(_engine_ip_bmg-g21 "20.1.0")
set(_engine_ip_bmg-g31 "20.2.0")
set(_engine_ip_acm-g10 "12.55.8")
set(_engine_ip_acm-g11 "12.56.5")
set(_engine_ip_acm-g12 "12.57.0")

# Map a Level Zero IP version string ("20.1.0", "12.55.8") to its canonical kernel family directory name.
function(_engine_device_family ip out_var)
  string(REGEX MATCH "^[0-9]+" major "${ip}")
  if(ip MATCHES "^12\\.(55|56|57)\\.")
    set(${out_var} "xe_hpg" PARENT_SCOPE)
  elseif(major STREQUAL "20")
    set(${out_var} "xe2" PARENT_SCOPE)
  elseif(major STREQUAL "30")
    set(${out_var} "xe3" PARENT_SCOPE)
  else()
    set(${out_var} "gen${major}" PARENT_SCOPE)
  endif()
endfunction()

set(ENGINE_KERNEL_IPS "")
set(ENGINE_KERNEL_FAMILIES "")
foreach(device ${ENGINE_AOT_DEVICES})
  if(ENGINE_PREBUILT_KERNELS AND DEFINED _engine_ip_${device})
    set(ip "${_engine_ip_${device}}")
  else()
    if(NOT ENGINE_OCLOC)
      find_program(ENGINE_OCLOC ocloc REQUIRED)
    endif()
    execute_process(COMMAND ${ENGINE_OCLOC} ids ${device} OUTPUT_VARIABLE ids RESULT_VARIABLE rc)
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" ip "${ids}")
    if(NOT rc EQUAL 0 OR NOT ip)
      message(FATAL_ERROR "ocloc ids ${device} gave no IP version")
    endif()
  endif()
  list(APPEND ENGINE_KERNEL_IPS ${ip})
  _engine_device_family("${ip}" family)
  if(NOT family IN_LIST ENGINE_KERNEL_FAMILIES)
    list(APPEND ENGINE_KERNEL_FAMILIES ${family})
    set(_spv_dev_${family} ${device})
  endif()
endforeach()

if(ENGINE_PREBUILT_KERNELS)
  if(NOT EXISTS ${ENGINE_KERNEL_DIR}/families.txt)
    message(FATAL_ERROR "ENGINE_PREBUILT_KERNELS=ON missing families.txt in ${ENGINE_KERNEL_DIR}")
  endif()
else()
  # Even an empty IP directory tells the loader to use binaries instead of SPIR-V.
  file(GLOB entries RELATIVE "${ENGINE_KERNEL_DIR}" "${ENGINE_KERNEL_DIR}/[0-9]*")
  foreach(entry IN LISTS entries)
    if(entry MATCHES "^[0-9]+[.][0-9]+[.][0-9]+$" AND IS_DIRECTORY "${ENGINE_KERNEL_DIR}/${entry}"
       AND NOT entry IN_LIST ENGINE_KERNEL_IPS)
      message(FATAL_ERROR "Kernel directory ${entry} is outside ENGINE_AOT_DEVICES. Use a fresh build directory.")
    endif()
  endforeach()
  foreach(ip IN LISTS ENGINE_KERNEL_IPS)
    file(MAKE_DIRECTORY "${ENGINE_KERNEL_DIR}/${ip}")
  endforeach()
  set(_families_manifest "")
  foreach(family ${ENGINE_KERNEL_FAMILIES})
    file(MAKE_DIRECTORY "${ENGINE_KERNEL_DIR}/spirv/${family}")
    string(APPEND _families_manifest "${family} spirv/${family}\n")
  endforeach()
  file(WRITE ${ENGINE_KERNEL_DIR}/families.txt "${_families_manifest}")
  file(GLOB ENGINE_KERNEL_HEADERS CONFIGURE_DEPENDS
       ${CMAKE_SOURCE_DIR}/kernels/include/*.h
       ${CMAKE_SOURCE_DIR}/kernels/shared/*.h
       ${CMAKE_SOURCE_DIR}/kernels/quant/*.h
       ${CMAKE_SOURCE_DIR}/shared/*.h)
endif()

# engine_add_kernel_module(<name> [FAMILIES <family>...] [SOURCE <file.cl>]
#                          [SOURCE_XE2 <file.cl>] [SOURCE_XE_HPG <file.cl>] [SOURCE_XE3 <file.cl>]
#                          [OPTIONS <opts>...] [OPTIONS_XE2 <opts>...] [OPTIONS_XE_HPG <opts>...]
#                          [OPTIONS_XE3 <opts>...])
# Writes spirv/<family>/<name>.{spv,options} once per matching chip family and <ip>/<name>.bin for each device in
# those families. A model module also depends on its private, family, and arch headers.
function(engine_add_kernel_module name)
  cmake_parse_arguments(K "" "SOURCE;SOURCE_XE2;SOURCE_XE_HPG;SOURCE_XE3"
                        "FAMILIES;OPTIONS;OPTIONS_XE2;OPTIONS_XE_HPG;OPTIONS_XE3" ${ARGN})
  set(target_families "")
  foreach(family ${ENGINE_KERNEL_FAMILIES})
    if(NOT K_FAMILIES OR family IN_LIST K_FAMILIES)
      list(APPEND target_families ${family})
    endif()
  endforeach()
  if(NOT target_families)
    add_custom_target(kernel_${name})
    set_property(GLOBAL APPEND PROPERTY ENGINE_KERNEL_TARGETS kernel_${name})
    return()
  endif()

  if(ENGINE_PREBUILT_KERNELS)
    foreach(family ${target_families})
      if(NOT EXISTS ${ENGINE_KERNEL_DIR}/spirv/${family}/${name}.options)
        message(FATAL_ERROR "ENGINE_PREBUILT_KERNELS=ON missing spirv/${family}/${name}.options in ${ENGINE_KERNEL_DIR}")
      endif()
      if(NOT EXISTS ${ENGINE_KERNEL_DIR}/spirv/${family}/${name}.spv)
        message(FATAL_ERROR "ENGINE_PREBUILT_KERNELS=ON missing spirv/${family}/${name}.spv in ${ENGINE_KERNEL_DIR}")
      endif()
    endforeach()
    foreach(ip ${ENGINE_KERNEL_IPS})
      _engine_device_family("${ip}" family)
      if(family IN_LIST target_families)
        if(NOT EXISTS ${ENGINE_KERNEL_DIR}/${ip}/${name}.bin)
          message(FATAL_ERROR "ENGINE_PREBUILT_KERNELS=ON missing ${ip}/${name}.bin in ${ENGINE_KERNEL_DIR}")
        endif()
      endif()
    endforeach()
    add_custom_target(kernel_${name})
    set_property(GLOBAL APPEND PROPERTY ENGINE_KERNEL_TARGETS kernel_${name})
    return()
  endif()

  foreach(family ${target_families})
    string(TOUPPER "${family}" fam_upper)
    set(spv_out ${ENGINE_KERNEL_DIR}/spirv/${family})
    set(src_rel ${K_SOURCE})
    if(K_SOURCE_${fam_upper})
      set(src_rel ${K_SOURCE_${fam_upper}})
    endif()
    if(NOT src_rel)
      message(FATAL_ERROR "kernel module ${name} has no source for family ${family}")
    endif()
    set(fam_opts ${K_OPTIONS} ${K_OPTIONS_${fam_upper}})
    set(native "-cl-fp32-correctly-rounded-divide-sqrt")
    foreach(o ${fam_opts})
      if(o MATCHES "^-cl-")
        string(APPEND native " ${o}")
      endif()
    endforeach()
    set(_native_${family} "${native}")
    file(WRITE ${spv_out}/${name}.options "${native}")

    set(headers ${ENGINE_KERNEL_HEADERS})
    file(GLOB arch_headers CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/arch/${family}/*.h)
    list(APPEND headers ${arch_headers})
    # The module owner supplies the layout even when the whole source is shared.
    if(CMAKE_CURRENT_SOURCE_DIR MATCHES "/kernels/models/([^/]+)$")
      set(model ${CMAKE_MATCH_1})
      file(GLOB_RECURSE private_headers CONFIGURE_DEPENDS
           ${CMAKE_SOURCE_DIR}/kernels/models/${model}/*.h
           ${CMAKE_SOURCE_DIR}/kernels/models/${model}/*.inc
           ${CMAKE_SOURCE_DIR}/core/models/${model}/kernel_sizes.h
           ${CMAKE_SOURCE_DIR}/core/models/${model}/dflash_shape.h
           ${CMAKE_SOURCE_DIR}/core/models/${model}/layout.h)
      list(APPEND headers ${private_headers})
      if(ENGINE_MODEL_HEADER_FAMILY)
        file(GLOB family_headers CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/shared/${ENGINE_MODEL_HEADER_FAMILY}/*.h
             ${CMAKE_SOURCE_DIR}/kernels/shared/${ENGINE_MODEL_HEADER_FAMILY}/*.h)
        list(APPEND headers ${family_headers})
      endif()
    endif()

    list(JOIN fam_opts " " dev_opts)
    string(APPEND dev_opts " -DENGINE_ARCH_${fam_upper}")
    if(family STREQUAL "xe_hpg")
      string(APPEND dev_opts " -DENGINE_HPG")
    endif()
    set(src ${CMAKE_SOURCE_DIR}/${src_rel})
    # A module can compose its private launches with shared entry points (ADR-0141).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
    file(STRINGS "${src}" includes REGEX "^#include \"[^\"]+[.]cl\"")
    foreach(line IN LISTS includes)
      string(REGEX REPLACE "^#include \"([^\"]+)\".*" "\\1" part "${line}")
      list(APPEND headers "${CMAKE_SOURCE_DIR}/kernels/shared/${part}")
    endforeach()
    add_custom_command(
      OUTPUT ${spv_out}/${name}.spv
      COMMAND ${ENGINE_OCLOC} compile -q -spv_only -file ${src} -device ${_spv_dev_${family}}
              -options "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -I${CMAKE_SOURCE_DIR}/kernels/include -I${CMAKE_SOURCE_DIR}/kernels/arch/${family} -I${CMAKE_SOURCE_DIR}/kernels/shared -I${CMAKE_SOURCE_DIR}/shared ${dev_opts}"
              -out_dir ${spv_out} -output ${name} -output_no_suffix
      DEPENDS ${src} ${headers}
      COMMENT "ocloc ${src_rel} -> spirv/${family}/${name}.spv"
      VERBATIM)
  endforeach()

  set(outputs "")
  foreach(device ip IN ZIP_LISTS ENGINE_AOT_DEVICES ENGINE_KERNEL_IPS)
    _engine_device_family("${ip}" family)
    if(NOT family IN_LIST target_families)
      continue()
    endif()
    set(spv ${ENGINE_KERNEL_DIR}/spirv/${family}/${name}.spv)
    set(out ${ENGINE_KERNEL_DIR}/${ip})
    add_custom_command(
      OUTPUT ${out}/${name}.bin
      COMMAND ${ENGINE_OCLOC} compile -q -spirv_input -file ${spv} -device ${device}
              -options "${_native_${family}}"
              -out_dir ${out} -output ${name} -output_no_suffix
      DEPENDS ${spv}
      COMMENT "ocloc spirv/${family}/${name}.spv -> ${ip}/${name}.bin (${device})"
      VERBATIM)
    list(APPEND outputs ${out}/${name}.bin)
  endforeach()
  add_custom_target(kernel_${name} ALL DEPENDS ${outputs})
  set_property(GLOBAL APPEND PROPERTY ENGINE_KERNEL_TARGETS kernel_${name})
endfunction()

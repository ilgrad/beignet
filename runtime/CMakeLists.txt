# libbeignet.so: the compiler and the OpenCL functions

# The kernels that copy and fill memory, compiled to LLVM bitcode at build time
file(GLOB kernels CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/kernels" "kernels/*.cl")
set(names "")
set(table "")
foreach(kernel IN LISTS kernels)
  cmake_path(GET kernel STEM name)
  string(TOUPPER "CL_INTERNAL_${name}" id)
  string(APPEND names "  ${id},\n")
  string(APPEND arrays "static const unsigned char ${name}[] = {\n#embed \"${name}.bc\"\n};\n")
  string(APPEND table "  [${id}] = {${name}, sizeof(${name})},\n")
  set(bitcode "${CMAKE_CURRENT_BINARY_DIR}/${name}.bc")
  list(APPEND kernel_bitcode "${bitcode}")
  add_custom_command(OUTPUT "${bitcode}"
                     COMMAND beignet-cc -o "${bitcode}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${kernel}"
                     DEPENDS beignet-cc beignet_library "kernels/${kernel}" COMMENT "Compiling ${kernel}" VERBATIM)
endforeach()
file(CONFIGURE OUTPUT internal_kernels.h @ONLY CONTENT [[
#pragma once
#include <stddef.h>

enum cl_internal_kernel {
@names@  CL_INTERNAL_KERNEL_NUM
};
extern const struct cl_internal_kernel_code {
  const unsigned char *data;
  size_t size;
} cl_internal_kernels[CL_INTERNAL_KERNEL_NUM];
]])
file(CONFIGURE OUTPUT internal_kernels.c @ONLY CONTENT [[
#include "internal_kernels.h"

@arrays@
const struct cl_internal_kernel_code cl_internal_kernels[CL_INTERNAL_KERNEL_NUM] = {
@table@};
]])
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/internal_kernels.c" PROPERTIES OBJECT_DEPENDS "${kernel_bitcode}")

add_library(beignet SHARED
  cl_accelerator_intel.c
  cl_api.c
  cl_api_command_queue.c
  cl_api_context.c
  cl_api_device_id.c
  cl_api_event.c
  cl_api_intel.c
  cl_api_kernel.c
  cl_api_mem.c
  cl_api_platform_id.c
  cl_api_program.c
  cl_api_sampler.c
  cl_api_unsupported.c
  cl_base_object.c
  cl_command_queue.c
  cl_command_queue_enqueue.c
  cl_context.c
  cl_device_id.c
  cl_enqueue.c
  cl_event.c
  cl_features.c
  cl_image.c
  cl_kernel.c
  cl_khr_icd.c
  cl_mem.c
  cl_ndrange.c
  cl_platform_id.c
  cl_program.c
  cl_sampler.c
  cl_utils.c
  intel/intel_driver.c
  intel/intel_gpgpu.c
  "${CMAKE_CURRENT_BINARY_DIR}/internal_kernels.c")
target_include_directories(beignet PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(beignet PRIVATE CL_TARGET_OPENCL_VERSION=310 CL_USE_DEPRECATED_OPENCL_1_0_APIS
  CL_USE_DEPRECATED_OPENCL_1_1_APIS CL_USE_DEPRECATED_OPENCL_1_2_APIS CL_USE_DEPRECATED_OPENCL_2_0_APIS
  CL_USE_DEPRECATED_OPENCL_2_2_APIS
  CL_USE_DEPRECATED_OPENCL_3_0_APIS BEIGNET_VERSION="${PROJECT_VERSION}" BEIGNET_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
  BEIGNET_VERSION_MINOR=${PROJECT_VERSION_MINOR} BEIGNET_VERSION_PATCH=${PROJECT_VERSION_PATCH})
target_link_libraries(beignet PRIVATE beignet_flags beignet_compiler PkgConfig::DRM Threads::Threads ${CMAKE_DL_LIBS})
if(GL_FOUND)
  target_sources(beignet PRIVATE cl_gl_api.c cl_mem_gl.c)
  target_compile_definitions(beignet PRIVATE HAS_GL_EGL)
  target_include_directories(beignet PRIVATE ${GL_INCLUDE_DIRS}) # the functions are looked up at run time
endif()

# Only the OpenCL functions are visible
set(exports "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
target_link_options(beignet PRIVATE "LINKER:--version-script=${exports}" LINKER:-Bsymbolic)
if(NOT BEIGNET_SANITIZE)
  target_link_options(beignet PRIVATE LINKER:--no-undefined)
endif()
set_target_properties(beignet PROPERTIES C_VISIBILITY_PRESET default LINKER_LANGUAGE CXX LINK_DEPENDS "${exports}"
                      LIBRARY_OUTPUT_DIRECTORY "${BEIGNET_OUT}")
install(TARGETS beignet LIBRARY DESTINATION "${BEIGNET_DIR}")

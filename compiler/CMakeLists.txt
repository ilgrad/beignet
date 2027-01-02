# What the device has, for clang. runtime/cl_features.c tells it to the programs
set(extensions
  cl_khr_fp16 cl_khr_fp64 cl_khr_3d_image_writes cl_khr_byte_addressable_store cl_khr_depth_images
  cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics cl_khr_local_int32_base_atomics
  cl_khr_local_int32_extended_atomics cl_khr_extended_bit_ops cl_khr_integer_dot_product cl_khr_subgroups cl_khr_subgroup_extended_types
  cl_khr_subgroup_rotate cl_khr_subgroup_shuffle cl_khr_subgroup_shuffle_relative
  cl_intel_required_subgroup_size cl_intel_subgroups cl_intel_subgroups_short
  __opencl_c_3d_image_writes __opencl_c_atomic_order_acq_rel __opencl_c_atomic_order_seq_cst
  __opencl_c_atomic_scope_all_devices __opencl_c_atomic_scope_device __opencl_c_fp64 __opencl_c_generic_address_space
  __opencl_c_images __opencl_c_int64
  __opencl_c_integer_dot_product_input_4x8bit __opencl_c_integer_dot_product_input_4x8bit_packed __opencl_c_program_scope_global_variables __opencl_c_pipes
  __opencl_c_read_write_images __opencl_c_subgroups __opencl_c_work_group_collective_functions)
list(TRANSFORM extensions PREPEND "+")
list(JOIN extensions "," extensions)
set(BEIGNET_CL_EXTENSIONS "-all,${extensions}")
add_subdirectory(libocl)

# The precompiled headers are only for the Clang that made them
execute_process(COMMAND "${LLVM_TOOLS_BINARY_DIR}/clang" --version OUTPUT_VARIABLE pch_clang COMMAND_ERROR_IS_FATAL ANY)
string(REGEX REPLACE "\n.*" "" pch_clang "${pch_clang}")
set_source_files_properties(llvm/clang_frontend.cpp PROPERTIES COMPILE_DEFINITIONS
  "BEIGNET_CL_EXTENSIONS=\"${BEIGNET_CL_EXTENSIONS}\";BEIGNET_PCH_CLANG=\"${pch_clang}\"")

# Reads SPIR-V. Each version of LLVM has its own one. Distributions have it as a library
if(NOT BEIGNET_STATIC_LLVM)
  math(EXPR next "${LLVM_VERSION_MAJOR} + 1")
  pkg_check_modules(SPIRV_TRANSLATOR IMPORTED_TARGET "LLVMSPIRVLib>=${LLVM_VERSION_MAJOR}" "LLVMSPIRVLib<${next}")
endif()
if(SPIRV_TRANSLATOR_FOUND)
  pkg_get_variable(translator_include LLVMSPIRVLib includedir)
  target_include_directories(PkgConfig::SPIRV_TRANSLATOR INTERFACE "${translator_include}/LLVMSPIRVLib")
  add_library(spirv_translator ALIAS PkgConfig::SPIRV_TRANSLATOR)
else()
  include(FetchContent)
  if(LLVM_VERSION_MAJOR EQUAL 23)
    set(translator_tag v23.1.4)
  else()
    set(translator_tag main)
  endif()
  FetchContent_Declare(spirv_translator GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git
                       GIT_TAG ${translator_tag} GIT_SHALLOW ON SOURCE_SUBDIR none)
  FetchContent_MakeAvailable(spirv_translator)
  file(STRINGS "${spirv_translator_SOURCE_DIR}/spirv-headers-tag.conf" headers_tag LIMIT_COUNT 1)
  FetchContent_Declare(spirv_headers GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
                       GIT_TAG ${headers_tag} SOURCE_SUBDIR none)
  FetchContent_MakeAvailable(spirv_headers)
  set(translator "${spirv_translator_SOURCE_DIR}")
  file(GLOB translator_sources "${translator}/lib/SPIRV/*.cpp" "${translator}/lib/SPIRV/Mangler/*.cpp"
       "${translator}/lib/SPIRV/libSPIRV/*.cpp")
  list(FILTER translator_sources EXCLUDE REGEX "PassPlugin.cpp$")
  add_library(spirv_translator STATIC EXCLUDE_FROM_ALL ${translator_sources})
  target_include_directories(spirv_translator SYSTEM PUBLIC "${translator}/include" PRIVATE ${LLVM_INCLUDE_DIRS}
    "${spirv_headers_SOURCE_DIR}/include" "${translator}/lib/SPIRV" "${translator}/lib/SPIRV/libSPIRV"
    "${translator}/lib/SPIRV/Mangler")
  target_compile_options(spirv_translator PRIVATE -fno-rtti -w -ffunction-sections -fdata-sections)
endif()

add_library(beignet_llvm OBJECT
  llvm/ExpandConstantExpr.cpp
  llvm/ExpandLargeIntegers.cpp
  llvm/ExpandUtils.cpp
  llvm/PromoteIntegers.cpp
  llvm/StripAttributes.cpp
  llvm/llvm_bitcode_link.cpp
  llvm/llvm_gen_backend.cpp
  llvm/llvm_generic.cpp
  llvm/llvm_double.cpp
  llvm/llvm_half.cpp
  llvm/llvm_int64_div.cpp
  llvm/llvm_intrinsic_lowering.cpp
  llvm/llvm_lane_order.cpp
  llvm/llvm_loadstore_optimization.cpp
  llvm/llvm_passes.cpp
  llvm/llvm_private_arrays.cpp
  llvm/llvm_printf_parser.cpp
  llvm/llvm_scalarize.cpp
  llvm/llvm_to_gen.cpp
  llvm/llvm_unroll.cpp)
add_library(beignet_compiler STATIC
  $<TARGET_OBJECTS:beignet_llvm>
  llvm/clang_frontend.cpp
  llvm/spirv_reader.cpp
  gbe.cpp
  program_cache.cpp
  backend/context.cpp
  backend/gen/gen_mesa_disasm.c
  backend/gen7_encoder.cpp
  backend/gen75_context.cpp
  backend/gen75_encoder.cpp
  backend/gen_context.cpp
  backend/gen_encoder.cpp
  backend/gen_insn_compact.cpp
  backend/gen_insn_scheduling.cpp
  backend/gen_insn_selection.cpp
  backend/gen_insn_selection_if_opt.cpp
  backend/gen_insn_selection_optimize.cpp
  backend/gen_insn_selection_output.cpp
  backend/gen_reg_allocation.cpp
  backend/program.cpp
  ir/constant.cpp
  ir/context.cpp
  ir/copy_coalescing.cpp
  ir/function.cpp
  ir/image.cpp
  ir/instruction.cpp
  ir/liveness.cpp
  ir/lowering.cpp
  ir/printf.cpp
  ir/profile.cpp
  ir/register.cpp
  ir/sampler.cpp
  ir/structurizer.cpp
  ir/type.cpp
  ir/uniform.cpp
  ir/unit.cpp
  ir/value.cpp
  sys/cvar.cpp
  sys/data_file.cpp
  sys/intrusive_list.cpp
  sys/platform.cpp)
separate_arguments(LLVM_DEFINITIONS)
foreach(target IN ITEMS beignet_llvm beignet_compiler)
  target_include_directories(${target} PUBLIC . PRIVATE backend)
  target_include_directories(${target} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
  target_compile_definitions(${target} PRIVATE ${LLVM_DEFINITIONS})
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti -Wno-invalid-offsetof>)
  target_link_libraries(${target} PUBLIC beignet_flags)
endforeach()
target_precompile_headers(beignet_llvm PRIVATE llvm/llvm_includes.hpp)
if(BEIGNET_STATIC_LLVM)
  # What we and the libraries of Clang use, see LLVM_LINK_COMPONENTS in clang/lib/*/CMakeLists.txt
  llvm_map_components_to_libnames(llvm
    abi aggressiveinstcombine analysis binaryformat bitreader bitwriter codegentypes core coroutines coverage demangle
    extensions frontenddriver frontendhlsl frontendoffloading frontendopenmp hipstdpar instcombine instrumentation ipo
    irprinter irreader linker lto mc mcparser objcarcopts object option passes plugins profiledata scalaropts support
    target targetparser transformutils windowsdriver)
  # Clang may have been built with the shared LLVM, then its libraries ask for it
  foreach(library IN LISTS CLANG_EXPORTED_TARGETS)
    if(TARGET ${library})
      get_target_property(needs ${library} INTERFACE_LINK_LIBRARIES)
      list(TRANSFORM needs REPLACE "^LLVM$" "${llvm}")
      set_target_properties(${library} PROPERTIES INTERFACE_LINK_LIBRARIES "${needs}")
    endif()
  endforeach()
  target_link_libraries(spirv_translator PRIVATE ${llvm})
  target_link_libraries(beignet_compiler PRIVATE clangCodeGen clangFrontend ${llvm})
  target_link_options(beignet_compiler INTERFACE LINKER:--as-needed LINKER:--gc-sections)
else()
  if(NOT SPIRV_TRANSLATOR_FOUND)
    target_link_libraries(spirv_translator PRIVATE LLVM)
  endif()
  target_link_libraries(beignet_compiler PRIVATE clang-cpp LLVM)
endif()
target_link_libraries(beignet_compiler PRIVATE spirv_translator Threads::Threads ${CMAKE_DL_LIBS})

add_executable(beignet-cc beignet-cc.cpp)
target_link_libraries(beignet-cc PRIVATE beignet_compiler)
set_target_properties(beignet-cc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${BEIGNET_OUT}")

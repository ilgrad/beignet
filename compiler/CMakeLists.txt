add_subdirectory(libocl)

add_library(beignet_llvm OBJECT
  llvm/ExpandConstantExpr.cpp
  llvm/ExpandLargeIntegers.cpp
  llvm/ExpandUtils.cpp
  llvm/PromoteIntegers.cpp
  llvm/StripAttributes.cpp
  llvm/llvm_bitcode_link.cpp
  llvm/llvm_gen_backend.cpp
  llvm/llvm_double.cpp
  llvm/llvm_int64_div.cpp
  llvm/llvm_intrinsic_lowering.cpp
  llvm/llvm_loadstore_optimization.cpp
  llvm/llvm_passes.cpp
  llvm/llvm_printf_parser.cpp
  llvm/llvm_sampler_fix.cpp
  llvm/llvm_scalarize.cpp
  llvm/llvm_to_gen.cpp
  llvm/llvm_unroll.cpp)
add_library(beignet_compiler STATIC
  $<TARGET_OBJECTS:beignet_llvm>
  llvm/clang_frontend.cpp
  gbe.cpp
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
  target_link_libraries(beignet_compiler PRIVATE clangCodeGen clangFrontend ${llvm})
  target_link_options(beignet_compiler INTERFACE LINKER:--as-needed LINKER:--gc-sections)
else()
  target_link_libraries(beignet_compiler PRIVATE clang-cpp LLVM)
endif()
target_link_libraries(beignet_compiler PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

add_executable(beignet-cc beignet-cc.cpp)
target_link_libraries(beignet-cc PRIVATE beignet_compiler)
set_target_properties(beignet-cc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${BEIGNET_OUT}")

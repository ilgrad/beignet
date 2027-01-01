# utest runs the tests on the GPU. CTest starts it in parts and also the checks in
# python/ if pyopencl is there. Without a supported GPU they are skipped.
file(GLOB sources CONFIGURE_DEPENDS *.cpp)
add_executable(utest ${sources})
target_compile_definitions(utest PRIVATE TEST_KERNELS="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
# The results of the CPU have to wrap around like those of the GPU
target_compile_options(utest PRIVATE -Wno-deprecated-declarations -Wno-sign-compare -fwrapv)
target_precompile_headers(utest PRIVATE utest.hpp)
target_link_libraries(utest PRIVATE beignet beignet_flags Threads::Threads)
if(GL_FOUND)
  target_compile_definitions(utest PRIVATE HAS_GL_EGL)
  target_link_libraries(utest PRIVATE PkgConfig::GL)
endif()

# For people with other hardware: cmake --install ... --component tests, next to the driver
set_target_properties(utest PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS utest DESTINATION "${BEIGNET_DIR}" COMPONENT tests EXCLUDE_FROM_ALL)
install(PROGRAMS report.sh DESTINATION "${BEIGNET_DIR}" COMPONENT tests EXCLUDE_FROM_ALL)
install(DIRECTORY kernels DESTINATION "${BEIGNET_DIR}" COMPONENT tests EXCLUDE_FROM_ALL)

# Needs no GPU
foreach(device IN ITEMS 0x0166 0x0f31 0x0a16) # Ivy Bridge, Bay Trail, Haswell
  add_test(NAME kernels-${device}
           COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/compile_kernels.py" $<TARGET_FILE:beignet-cc> ${device})
  set_tests_properties(kernels-${device} PROPERTIES LABELS compiler)
endforeach()
add_test(NAME full-disk COMMAND beignet-cc -t 0x0166 -o /dev/full "${CMAKE_CURRENT_SOURCE_DIR}/kernels/compiler_if_else.cl")
set_tests_properties(full-disk PROPERTIES LABELS compiler PASS_REGULAR_EXPRESSION "cannot write")

set(parts 8)
foreach(part RANGE 1 ${parts})
  add_test(NAME utest-${part} COMMAND utest -s ${part}/${parts})
endforeach()

execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy, pyopencl" RESULT_VARIABLE missing OUTPUT_QUIET ERROR_QUIET)
if(NOT missing)
  file(WRITE "${PROJECT_BINARY_DIR}/vendors/beignet.icd" "${BEIGNET_OUT}/libbeignet.so\n")
  file(GLOB checks CONFIGURE_DEPENDS python/*.py)
  foreach(check IN LISTS checks)
    cmake_path(GET check STEM name)
    add_test(NAME ${name} COMMAND Python3::Interpreter "${check}")
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "OCL_ICD_VENDORS=${PROJECT_BINARY_DIR}/vendors;PYOPENCL_NO_CACHE=1;OCL_CACHE_DIR=")
  endforeach()
endif()
get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

cmake_minimum_required(VERSION 3.28)
project(beignet VERSION 2.0.0 LANGUAGES C CXX
        DESCRIPTION "OpenCL 1.2 for Intel Ivy Bridge, Bay Trail and Haswell graphics")

# A newer LLVM is accepted. Older ones miss functions that the compiler uses.
set(BEIGNET_LLVM_MIN 23)

option(BEIGNET_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(BEIGNET_STATIC_LLVM "Put LLVM and Clang into the driver, it runs without them" OFF)
option(BEIGNET_WERROR "Treat warnings as errors" OFF)
set(BEIGNET_SANITIZE "" CACHE STRING "Look for errors at run time (slow): address,undefined or thread")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug, Release, RelWithDebInfo or MinSizeRel" FORCE)
endif()
set(CMAKE_C_STANDARD 23)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON) # the build folder can be moved

include(GNUInstallDirs)
enable_testing()

find_package(LLVM REQUIRED CONFIG)
if(LLVM_VERSION_MAJOR LESS BEIGNET_LLVM_MIN)
  message(FATAL_ERROR "LLVM ${BEIGNET_LLVM_MIN} or newer is needed, ${LLVM_DIR} is ${LLVM_VERSION}.\n"
                      "Select another one with -DCMAKE_PREFIX_PATH=/usr/lib/llvm-${BEIGNET_LLVM_MIN}")
endif()
find_package(Clang REQUIRED CONFIG HINTS "${LLVM_DIR}/../clang")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(DRM REQUIRED IMPORTED_TARGET libdrm libdrm_intel)
pkg_check_modules(GL IMPORTED_TARGET gl egl) # for cl_khr_gl_sharing
message(STATUS "LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_DIR}")

# Common flags of our own code
add_library(beignet_flags INTERFACE)
target_compile_options(beignet_flags INTERFACE -Wall $<$<BOOL:${BEIGNET_WERROR}>:-Werror>)
target_compile_definitions(beignet_flags INTERFACE
  _GNU_SOURCE GEN7_SAMPLER_CLAMP_BORDER_WORKAROUND
  GBE_DEBUG=$<IF:$<CONFIG:Debug,RelWithDebInfo>,1,0>)
target_include_directories(beignet_flags INTERFACE include)
if(BEIGNET_SANITIZE)
  target_compile_options(beignet_flags INTERFACE -fsanitize=${BEIGNET_SANITIZE} -fno-omit-frame-pointer)
  target_link_options(beignet_flags INTERFACE -fsanitize=${BEIGNET_SANITIZE})
endif()

# The driver finds its files next to itself, so the build folder looks like the
# installed one: libbeignet.so, beignet.a, beignet-*.pch, include/
set(BEIGNET_OUT "${PROJECT_BINARY_DIR}/beignet")
set(BEIGNET_DIR "${CMAKE_INSTALL_LIBDIR}/beignet" CACHE STRING "Where to install the driver")
set(BEIGNET_ICD_DIR "${CMAKE_INSTALL_SYSCONFDIR}/OpenCL/vendors" CACHE STRING "Where the OpenCL loader looks for drivers, may be empty")

add_subdirectory(compiler)
add_subdirectory(runtime)
if(BEIGNET_TESTS)
  add_subdirectory(tests)
endif()

# Tells the OpenCL loader where the driver is
if(BEIGNET_ICD_DIR)
  cmake_path(ABSOLUTE_PATH BEIGNET_DIR BASE_DIRECTORY "${CMAKE_INSTALL_PREFIX}" OUTPUT_VARIABLE driver_dir)
  file(WRITE "${PROJECT_BINARY_DIR}/beignet.icd" "${driver_dir}/libbeignet.so\n")
  install(FILES "${PROJECT_BINARY_DIR}/beignet.icd" DESTINATION "${BEIGNET_ICD_DIR}")
endif()

# cpack makes beignet-VERSION-Linux-x86_64.tar.xz
install(FILES COPYING DESTINATION "${BEIGNET_DIR}")
install(FILES licenses/Parts.txt DESTINATION "${BEIGNET_DIR}" RENAME COPYING.parts)
if(BEIGNET_STATIC_LLVM)
  install(FILES licenses/LLVM.txt DESTINATION "${BEIGNET_DIR}" RENAME COPYING.LLVM)
endif()
set(CPACK_GENERATOR TXZ)
set(CPACK_PACKAGE_FILE_NAME "beignet-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_STRIP_FILES ON)
set(CPACK_THREADS 0)
include(CPack)

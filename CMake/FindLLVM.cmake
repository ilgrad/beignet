# Find LLVM and Clang 23 or newer
#
# LLVM_INSTALL_DIR    - where llvm-config is, if it is not in the PATH
# LLVM_INCLUDE_DIR    - llvm include files
# LLVM_LIBRARY_DIR    - llvm libraries
# LLVM_CFLAGS         - compiler flags
# LLVM_LDFLAGS        - linker flags
# LLVM_MODULE_LIBS    - the llvm library
# LLVM_SYSTEM_LIBS    - system libraries that llvm needs
# CLANG_LIBRARIES     - the clang library
if (LLVM_INSTALL_DIR)
  set(LLVM_SEARCH PATHS ${LLVM_INSTALL_DIR} NO_DEFAULT_PATH)
endif ()

find_program(LLVM_CONFIG_EXECUTABLE NAMES llvm-config-${LLVM_FIND_VERSION_MAJOR} llvm-config DOC "llvm-config executable" ${LLVM_SEARCH})
if (NOT LLVM_CONFIG_EXECUTABLE)
  message(FATAL_ERROR "llvm-config not found, please add -DLLVM_INSTALL_DIR=/path/of/llvm-config/ to the cmake command")
endif ()

macro(llvm_config variable)
  execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} ${ARGN} OUTPUT_VARIABLE ${variable} OUTPUT_STRIP_TRAILING_WHITESPACE)
endmacro()

llvm_config(LLVM_VERSION --version)
if (LLVM_VERSION VERSION_LESS LLVM_FIND_VERSION)
  message(FATAL_ERROR "LLVM ${LLVM_VERSION} is too old, version ${LLVM_FIND_VERSION} is needed")
endif ()
message(STATUS "LLVM ${LLVM_VERSION}: ${LLVM_CONFIG_EXECUTABLE}")
string(REGEX REPLACE "^([0-9]+).*" "\\1" LLVM_MAJOR ${LLVM_VERSION})

find_program(CLANG_EXECUTABLE NAMES clang-${LLVM_MAJOR} clang ${LLVM_SEARCH})
find_program(LLVM_AS_EXECUTABLE NAMES llvm-as-${LLVM_MAJOR} llvm-as ${LLVM_SEARCH})
find_program(LLVM_LINK_EXECUTABLE NAMES llvm-link-${LLVM_MAJOR} llvm-link ${LLVM_SEARCH})

llvm_config(LLVM_INCLUDE_DIR --includedir)
llvm_config(LLVM_LIBRARY_DIR --libdir)
llvm_config(LLVM_CFLAGS --cppflags)
llvm_config(LLVM_LDFLAGS --ldflags)
llvm_config(LLVM_MODULE_LIBS --libs --link-shared)
llvm_config(LLVM_SYSTEM_LIBS --system-libs --link-static)
string(REGEX REPLACE " *\n" "" LLVM_SYSTEM_LIBS "${LLVM_SYSTEM_LIBS}")

# Distributions ship one shared clang library; llvm-config --libdir may be a private folder
find_library(CLANG_LIBRARIES NAMES clang-cpp PATHS ${LLVM_LIBRARY_DIR} /usr/lib64 /usr/lib)
if (NOT CLANG_LIBRARIES)
  message(FATAL_ERROR "The clang library libclang-cpp.so was not found")
endif ()

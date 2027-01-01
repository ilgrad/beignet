# The functions of OpenCL C: beignet.a with their code, the headers and their
# precompiled versions beignet-*.pch

set(clang "${LLVM_TOOLS_BINARY_DIR}/clang")
set(llvm_ar "${LLVM_TOOLS_BINARY_DIR}/llvm-ar")
set(llvm_as "${LLVM_TOOLS_BINARY_DIR}/llvm-as")
set(include "${BEIGNET_OUT}/include")
set(work "${CMAKE_CURRENT_BINARY_DIR}")
file(MAKE_DIRECTORY "${include}")

# output(FILE COMMENT DEPENDS... COMMAND...): a rule that writes FILE from stdout
function(output file)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "COMMAND;DEPENDS")
  cmake_path(GET file FILENAME name)
  add_custom_command(OUTPUT "${file}" COMMAND ${arg_COMMAND} > "${file}" DEPENDS ${arg_DEPENDS}
                     COMMENT "Generating ${name}" VERBATIM)
endfunction()

# Written by hand
foreach(name IN ITEMS ocl ocl_types ocl_as ocl_float ocl_printf ocl_math_double ocl_math_half)
  list(APPEND headers ${name})
  output("${include}/${name}.h" COMMAND cat "${CMAKE_CURRENT_SOURCE_DIR}/include/${name}.h"
         DEPENDS include/${name}.h)
endforeach()
foreach(name IN ITEMS ocl_workitem ocl_async ocl_sync ocl_memcpy ocl_memset ocl_misc ocl_geometric ocl_image
                      ocl_work_group ocl_vload ocl_atom ocl_atomic ocl_generic ocl_pipe ocl_bits)
  list(APPEND headers ${name})
  list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/src/${name}.cl")
  output("${include}/${name}.h" COMMAND cat "${CMAKE_CURRENT_SOURCE_DIR}/include/${name}.h"
         DEPENDS include/${name}.h)
endforeach()

# The scalar functions, the script adds the ones for vectors
set(gen_vector "${CMAKE_CURRENT_SOURCE_DIR}/script/gen_vector.py")
foreach(name IN ITEMS ocl_common ocl_math_common ocl_relational ocl_integer ocl_simd ocl_math)
  list(APPEND headers ${name})
  list(APPEND sources "${work}/${name}.cl")
  set(def "${CMAKE_CURRENT_SOURCE_DIR}/script/${name}.def")
  foreach(result IN ITEMS "${include}/${name}.h" "${work}/${name}.cl")
    cmake_path(GET result EXTENSION kind)
    set(template "${CMAKE_CURRENT_SOURCE_DIR}/tmpl/${name}.tmpl${kind}")
    output("${result}" COMMAND Python3::Interpreter "${gen_vector}" "${template}" "${def}"
           DEPENDS "${gen_vector}" "${template}" "${def}")
  endforeach()
endforeach()

# Conversions between all types
set(gen_convert "${CMAKE_CURRENT_SOURCE_DIR}/script/gen_convert.py")
set(template "${CMAKE_CURRENT_SOURCE_DIR}/src/ocl_convert.cl")
list(APPEND headers ocl_convert)
list(APPEND sources "${work}/ocl_convert.cl")
output("${include}/ocl_convert.h" COMMAND Python3::Interpreter "${gen_convert}" h DEPENDS "${gen_convert}")
output("${work}/ocl_convert.cl" COMMAND Python3::Interpreter "${gen_convert}" cl "${template}"
       DEPENDS "${gen_convert}" "${template}")

list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/src/ocl_math_half.cl")

# Double. The other files treat 1.0 as float.
set(double_sources ocl_double ocl_math_double)
foreach(name IN LISTS double_sources)
  list(APPEND sources "${CMAKE_CURRENT_SOURCE_DIR}/src/${name}.cl")
endforeach()

# These constants are shared with the compiler
list(APPEND headers ocl_defines)
set(defines "${CMAKE_CURRENT_SOURCE_DIR}/tmpl/ocl_defines.tmpl.h" "${CMAKE_CURRENT_SOURCE_DIR}/../ocl_common_defines.h")
output("${include}/ocl_defines.h" COMMAND cat ${defines} DEPENDS ${defines})

list(TRANSFORM headers PREPEND "${include}/")
list(TRANSFORM headers APPEND ".h")

set(cc1 "${clang}" -cc1 -triple spir -fno-builtin -relaxed-aliasing -ffp-contract=off -cl-kernel-arg-info
        -fdenormal-fp-math-f32=preserve-sign,preserve-sign
        -DGEN7_SAMPLER_CLAMP_BORDER_WORKAROUND -cl-ext=${BEIGNET_CL_EXTENSIONS} "-I${include}" "-I${CMAKE_CURRENT_SOURCE_DIR}/src")

foreach(source IN LISTS sources)
  cmake_path(GET source STEM name)
  list(APPEND bitcode "${work}/${name}.bc")
  if(name IN_LIST double_sources)
    set(constants "")
  else()
    set(constants -cl-single-precision-constant)
  endif()
  if(name MATCHES "^ocl_(atomic|generic|image|pipe)$")
    set(standard CL3.1)
  else()
    set(standard CL1.2)
  endif()
  add_custom_command(OUTPUT "${work}/${name}.bc" COMMAND ${cc1} -cl-std=${standard} ${constants} -emit-llvm-bc -x cl "${source}" -o "${work}/${name}.bc"
                     DEPENDS "${source}" ${headers} src/ocl_double.h src/ocl_half.h src/ocl_generic_space.h ../ocl_pipe_layout.h COMMENT "Compiling ${name}.cl" VERBATIM)
endforeach()
# Not possible in OpenCL C
list(APPEND bitcode "${work}/ocl_sampler.bc")
add_custom_command(OUTPUT "${work}/ocl_sampler.bc"
                   COMMAND "${llvm_as}" "${CMAKE_CURRENT_SOURCE_DIR}/src/ocl_sampler.ll" -o "${work}/ocl_sampler.bc"
                   DEPENDS src/ocl_sampler.ll VERBATIM)

add_custom_command(OUTPUT "${BEIGNET_OUT}/beignet.a"
                   COMMAND "${CMAKE_COMMAND}" -E rm -f "${BEIGNET_OUT}/beignet.a"
                   COMMAND "${llvm_ar}" rcsD "${BEIGNET_OUT}/beignet.a" ${bitcode}
                   DEPENDS ${bitcode} COMMENT "Collecting beignet.a" VERBATIM)
# One for each version that programs ask for. The others read the headers
foreach(standard IN ITEMS CL1.2 CL3.0 CL3.1)
  set(pch "${BEIGNET_OUT}/beignet-${standard}.pch")
  list(APPEND precompiled "${pch}")
  add_custom_command(OUTPUT "${pch}"
                     COMMAND ${cc1} -cl-std=${standard} -emit-pch --relocatable-pch -isysroot "${BEIGNET_OUT}" -fno-pch-timestamp
                             -x cl "${include}/ocl.h" -o "${pch}"
                     DEPENDS ${headers} COMMENT "Compiling the headers for ${standard}" VERBATIM)
endforeach()
add_custom_target(beignet_library ALL DEPENDS "${BEIGNET_OUT}/beignet.a" ${precompiled})

install(FILES ${headers} DESTINATION "${BEIGNET_DIR}/include")
install(FILES "${BEIGNET_OUT}/beignet.a" ${precompiled} DESTINATION "${BEIGNET_DIR}")

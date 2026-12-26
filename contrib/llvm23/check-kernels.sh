#!/usr/bin/bash
# Compile all test kernels for Ivy Bridge in a container. Needs podman, but no graphics unit and no root.
# Usage: contrib/llvm23/check-kernels.sh [-s] [BUILD-DIR] [KERNEL.cl ...]
#   -s   build the compiler with checks for memory errors, undefined behaviour and its own assertions (slow)
# Use another BUILD-DIR for -s than for build.sh. More kernels can be given, like the output of a fuzzer.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); SRC=$(readlink -f "$HERE/../.."); SAN=
if [ "${1:-}" = -s ]; then SAN=1; shift; fi
W=${1:-$(dirname "$SRC")/build-llvm23${SAN:+-sanitize}}; shift || true; mkdir -p "$W/kernels" "$W/log"; W=$(readlink -f "$W")
find "$W/kernels" "$W/log" -type f -delete; cp "$SRC"/kernels/*.cl "$@" "$W/kernels/"
# These need OpenCL 2.0, double, half, another device or build options. They must be rejected without a crash.
REJECT="compiler_atomic_functions_20 compiler_block_motion_estimate_intel compiler_data_types compiler_device_enqueue compiler_double
  compiler_double_3 compiler_double_convert compiler_double_div compiler_gather_register_file compiler_gather_register_file0
  compiler_gather_register_file1 compiler_generic_atomic compiler_generic_pointer compiler_geometric_builtin compiler_half
  compiler_half_convert compiler_half_math compiler_half_relation compiler_intra_prediction compiler_math_builtin compiler_math_constants
  compiler_obread compiler_obwrite compiler_pipe_builtin compiler_preprocessor_macros compiler_program_global compiler_region
  compiler_region0 compiler_region1 compiler_relational_builtin compiler_reqd_sub_group_size compiler_skip_check compiler_type_casting
  compiler_vote_all compiler_vote_any runtime_compile_link_b runtime_fill_gl_image"
podman image exists beignet-llvm23 || podman build -t beignet-llvm23 -f "$HERE/Containerfile" "$HERE"
podman run --rm --security-opt label=disable -v "$SRC:/src:ro" -v "$W:/b" -e SAN=$SAN -e REJECT="$(echo $REJECT)" beignet-llvm23 bash -uc '
  F=-w; R=
  if [ "$SAN" ]; then
    dnf -q -y install libasan libubsan > /dev/null || exit 1
    F="-w -fsanitize=address,undefined -fno-sanitize=vptr,alignment -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS"; R="-O1 -g1 -DGBE_DEBUG=1"
  fi
  export ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1
  { cmake -S /src -B /b/build -G Ninja -Wno-dev -DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_FLAGS=$F" "-DCMAKE_CXX_FLAGS=$F" ${R:+"-DCMAKE_CXX_FLAGS_RELEASE=$R"} \
      -DENABLE_OPENCL_20=OFF -DLLVM_INSTALL_DIR=/usr/bin && ninja -C /b/build backend/src/gbe_bin_generater beignet_bitcode; } > /b/build.log 2>&1 || { tail -30 /b/build.log; exit 1; }
  D=$(dirname "$(find /b/build/backend/src/libocl -name beignet.bc | head -1)"); export OCL_PCH_PATH=$D/beignet.local.pch OCL_BITCODE_LIB_PATH=$D/beignet.bc OCL_HEADER_FILE_DIR=$D/include
  one() {
    n=$(basename "$1" .cl); timeout 300 /b/build/backend/src/gbe_bin_generater "$1" "-p-I/src/kernels" -o/tmp/$n.bin -t0x0166 > /b/log/$n.log 2>&1; r=$?
    want=0; case " $REJECT " in *" $n "*) want=255;; esac
    if grep -q "runtime error:\|AddressSanitizer\|ASSERTION" /b/log/$n.log || [ $r != $want ]; then echo "BAD $n: exit $r, expected $want"; tail -5 /b/log/$n.log; else echo ok; fi
  }
  export -f one; export REJECT
  ls /b/kernels/*.cl | xargs -P $(nproc) -I{} bash -c "one {}" > /b/result; grep -v "^ok$" /b/result; echo "$(ls /b/kernels/*.cl | wc -l) kernels, $(grep -c ^BAD /b/result) bad"; ! grep -q ^BAD /b/result'

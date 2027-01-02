# Development

[Back to the README](../README.md)

## Folders

| Folder | Content |
|---|---|
| `compiler/llvm` | Clang call, LLVM passes, LLVM IR to Gen IR. **Only this folder, `gbe.cpp`, `program_cache.cpp` and `backend/program.cpp` use LLVM** |
| `compiler/ir` | Gen IR: a small language between LLVM and the hardware |
| `compiler/backend` | Instruction selection, scheduling, registers, machine code |
| `compiler/libocl` | The OpenCL C functions, `beignet.a` in the package |
| `runtime` | The OpenCL API; `runtime/intel` talks to the kernel driver |
| `tests` | `utest` (C++), `python/` (exact comparisons, random programs), `programs/` (real programs), `kernels/` |
| `bench` | Speed measurements and the script that draws the charts |

The way of a kernel: `clBuildProgram` → Clang → LLVM IR → link with `beignet.a` → LLVM passes → Gen IR →
instruction selection → registers → machine code → `clEnqueueNDRangeKernel` sends it to the graphics unit.

## Build

C++26, CMake 3.28, Ninja and LLVM 23 or newer. On Ubuntu `sudo scripts/setup-ubuntu.sh` installs everything, on Fedora:

    sudo dnf install clang-devel llvm-devel cmake ninja-build libdrm-devel mesa-libGL-devel mesa-libEGL-devel zlib-devel libzstd-devel libedit-devel

Then choose a preset:

    cmake --preset release && cmake --build --preset release

| Preset | For |
|---|---|
| `release` | daily work, uses the LLVM libraries of the system |
| `debug` | assertions and debug information |
| `sanitize` | memory errors and undefined behaviour |
| `package` | one folder with LLVM inside, warnings are errors |

`cmake --install build/release --prefix /usr/local` installs the driver and tells the OpenCL loader where it is.
`scripts/build.sh` builds the `package` preset in a container and needs nothing but `podman` or `docker`.

## Test

    ctest --preset release                      # everything, on the graphics unit
    ctest --test-dir build/release -L compiler  # only what needs no graphics unit
    build/release/tests/utest -l                # names of the single tests
    scripts/format.sh                           # clang-format

The archive `beignet-VERSION-Linux-x86_64-test.tar.xz` of a release contains the driver, `utest` and
`tests/report.sh`, for people with other hardware.

The checks in `tests/python` need `pyopencl` and `numpy`, the random programs also gcc. Those in `tests/programs` need the
program in their name, each of them says what else. With `--speed` they measure instead.

| Check | What it does |
|---|---|
| `utest` | 773 tests of the API and of single features |
| `kernels-*` | compiles all test kernels for Ivy Bridge, Bay Trail and Haswell, twice, the code must be the same and without a jump to itself |
| `check-api` | buffers, queues, events, threads, binaries, error codes |
| `check-images` | 25 formats, 6 image types, all samplers, copies, fills, maps |
| `check-single-ops`, `check-integer-*`, `check-int64-div` | every integer operation with every type and difficult numbers |
| `check-byte-writes` | `char` and `short` arrays written in order, with gaps, backwards and at odd addresses |
| `check-vstore` | the same for vectors, in global, local and private memory |
| `check-atomics` | every atomic operation with and without a use of its result |
| `check-math` | accuracy of all math functions and conversions (`check-math.py -s 1`: every float) |
| `check-pown` | powers with constant exponents, which have short forms |
| `check-divide` | `float` divided by constants |
| `check-double` | operators, conversions and functions of `double`: exact, or within the limits of the specification |
| `check-half` | the same for `half`, functions of one number with all 65,536 values (`-v 4`: with vectors) |
| `check-lanes` | random programs in which all work items calculate the same: their results must be equal; `check-lanes.py SECONDS SEED` |
| `fuzz`, `fuzz-types`, `fuzz-memory` | random programs against gcc, also with relaxed math; `fuzz.py SECONDS SEED` |
| `tests/programs` | clBLAS, ffmpeg, GEGL, ImageMagick, LightGBM, OpenCV, OpenMM, silx and VkFFT against the processor, [results](programs.md) |

GitHub has no old Intel graphics, so its workflow builds the package, compiles all kernels, looks for memory errors
and checks the format. Run the tests on the graphics unit before a release.

## A new LLVM version

The workflow also builds with the LLVM under development, every week. So a change in LLVM is seen early, long before
its release. To try it in a container, without installing anything:

    LLVM=24 scripts/build.sh

1. Fix what does not compile in `compiler/llvm`. Most changes are renamed functions, `llvm_compat.hpp` hides them.
2. Look at the kernels that fail: a new kind of instruction or intrinsic is reported by name.
   `compiler/llvm/llvm_gen_backend.cpp` translates them.
3. Run all tests on the graphics unit, above all `fuzz-types.py` for some minutes. LLVM may produce correct code that
   the old backend has never seen.
4. Change the default version in `scripts/` and `.github/workflows/ci.yml`. Raise `BEIGNET_LLVM_MIN` in `CMakeLists.txt`
   only if the old version no longer works.

## Look inside

Environment variables, `1` or `0` if the table has no value:

| Variable | Effect |
|---|---|
| `OCL_OUTPUT_KERNEL_SOURCE`, `OCL_OUTPUT_BUILD_LOG` | print the source, the messages of the compiler |
| `OCL_OUTPUT_LLVM_BEFORE_LINK`, `…_AFTER_LINK`, `…_AFTER_GEN` | print the LLVM IR |
| `OCL_OUTPUT_GEN_IR`, `OCL_OUTPUT_SEL_IR`, `OCL_OUTPUT_ASM` | print the Gen IR, the selected instructions, the machine code |
| `OCL_OUTPUT_REG_ALLOC` | print the registers |
| `OCL_CACHE_DIR=` | compile every time, do not take programs from `~/.cache/beignet`. The tests do so, and `OCL_OUTPUT_…` too |
| `OCL_SIMD_WIDTH=8` or `16` | work items per thread |
| `OCL_STRICT_CONFORMANCE=0` | short math functions, like `-cl-fast-relaxed-math` |

If you suspect the compiler, switch the optimization off with `OCL_OPTIMIZE=0`, or `-cl-opt-disable` for one program.
If the result changes, look for the step: `OCL_OPTIMIZE_PHI_MOVES=0`, `OCL_OPTIMIZE_ADDRESS=0`,
`OCL_OPTIMIZE_BRANCH_FLAG=0`, `OCL_OPTIMIZE_IF_BLOCK=0`, `OCL_OPTIMIZE_INT64_DIV=0`, `OCL_REUSE_HOLE_REG=0`,
`OCL_POST_ALLOC_INSN_SCHEDULE=0`.

`beignet-cc` compiles a kernel without a graphics unit:

    OCL_OUTPUT_ASM=1 build/release/beignet/beignet-cc -t 0x0166 -o /tmp/kernel.bin kernel.cl

## Release

1. Set the version in `CMakeLists.txt`, write `docs/releases/vVERSION.md`.
2. `git tag vVERSION && git push origin vVERSION`. The workflow builds, tests and publishes the package.

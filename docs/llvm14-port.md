*Notes of [seantrue](https://github.com/seantrue/beignet) about the port to LLVM 14, the base of this
repository. The current state is in the [README](../README.md).*

Beignet for LLVM 14 and current Linux (Haswell)
================================================

This is a fork of [Beignet](https://gitlab.freedesktop.org/beignet/beignet), Intel's
retired open source OpenCL implementation for Gen7–Gen9 GPUs. It is ported to build
against **LLVM/Clang 14** and run on a **current kernel and distribution** (tested on
Linux 7.0 and Linux Mint 22.3, which is Ubuntu 24.04 based). The work is on branch
`port/debian-llvm14`, on top of upstream's last commit (`fc5f430c`, July 2018).
The upstream README is [docs/Beignet.mdwn](Beignet.mdwn).

Why
---

Haswell (Gen7.5) GPUs have no maintained OpenCL driver. Intel's compute-runtime (NEO)
starts at Gen8, and Mesa's rusticl does not support Gen7.5 either. Beignet did support it,
but upstream development stopped in 2018 at LLVM 7. Debian's last released package
used LLVM 9 (its changelog says "10 did not work"), and current distributions ship
neither that package nor an LLVM old enough to build it.

The motivation was practical: give a Haswell GT3 Mac mini (Iris 5100) working OpenCL
for [yapocis](https://github.com/seantrue/yapocis3), a GPU image-processing library
with OpenCL, CUDA and Metal backends, and test that library against a third,
very different OpenCL implementation. Several of the bugs fixed here were found that way.

The kernel side needed no changes. On Haswell, i915 still checks which registers
user batch buffers may write. Every register beignet writes is still on kernel 7.0's
whitelist with the values beignet uses, including the L3 cache-configuration registers
that were added for beignet's local memory. libdrm_intel 2.4.125 still provides
everything beignet needs.

What changed
------------

| Commit | Change |
|---|---|
| `b300ebe5` | Debian's beignet patch series (from salsa.debian.org/opencl-team/beignet), through its unreleased LLVM 14 patch, skipping what upstream already had. |
| `cec106dc` | Backend ported to the LLVM 11–14 C++ APIs. Changes: `CallSite` → `CallBase`, `VectorType` → `FixedVectorType`, typed `CreateLoad`/`CreateGEP`, `MaybeAlign`, removed passes and types. CMake now parses two-digit LLVM versions (14.0 was read as 4.0). Clang's built-in `cl_intel_device_side_avc_motion_estimation` types are disabled because they clash with libocl's. |
| `2aaaa7b6` | A new `LowerUnaryOps` pass rewrites instructions and intrinsics that LLVM ≥ 8 emits but the Gen backend predates: `fneg`, `freeze`, `llvm.abs`, `llvm.[su]{min,max}`, funnel shifts, `copysign`, `{min,max}num`. In release builds these used to crash or silently give wrong results (`erf`, `sinh`, `sign`). Anything still unsupported now prints the IR and aborts instead of miscompiling. |
| `ac43e010` | Two crashes found by pyopencl's tests: a use-after-free in the load/store merging pass, and a NULL event dereference in `clEnqueueCopyBufferRect` (the latter is an older upstream bug). |
| `14d8d477` | Three printf bugs found by OpenCL-CTS `test_printf`: `%%` printed as `%%`; `%s` strings with an embedded NUL were rejected; 64-bit constant-vector elements above 2^53 were corrupted (not printf-specific). CTS printf went from 13/16 to 16/16. |
| `a10bd7ee` | printf format tables are now saved in program binaries. Before, kernels loaded with `clCreateProgramWithBinary` lost all printf output, which hits pyopencl because it caches binaries. The kernel magic changed (`KERN` → `KERP`), so old binaries are rejected cleanly and rebuilt. |
| `f15a9df5` | `ctpop`/`ctlz`/`cttz` are lowered at every width and on vectors. LLVM 14's InstCombine turns `(n & (n-1)) == 0` and log2 loops into these. |
| `ec0a7308` | Double literals compile as float when the device has no fp64. Clang 14's SPIR target claims `cl_khr_fp64`, so `x * 0.2` became double arithmetic that Gen7.5 can't execute, and release builds silently produced garbage. The fix passes `-cl-single-precision-constant` when built without fp64. |
| `4f2abbc6` | Fixes a reordering race in in-order command queues. A command could bypass the worker thread while an earlier command was still between the worker's lists, and reach the GPU first. In a stress test this lost dependent kernel steps in 38 of 3000 runs before the fix and 0 of 3000 after. |

Each commit message has the details.

Results
-------

On an Iris 5100 (Haswell GT3, 40 EUs), beignet reports an OpenCL 1.2 device. Tested on that hardware:

- beignet's own unit tests: **1001 of 1001 pass**, with no GPU hangs.
- The Khronos OpenCL-CTS was run partly, not to completion. Most suites that ran passed. Most remaining failures are beignet's long-standing behaviour of reporting image width and row pitch padded for tiling, not the port. printf passes 16/16 after the fixes above.
- yapocis's OpenCL test suite passes in full (412 of 412).

Known limits
------------

- **LLVM 14 only.** LLVM 15 and later use opaque pointers, which beignet's backend
  assumes away throughout. Supporting them would be a substantial rework.
- **No fp64.** Haswell has no double precision in hardware. Kernels that use `double`
  explicitly will fail; double *literals* are compiled as float (see above).
- **Long single dispatches get killed.** i915's heartbeat watchdog resets a context
  whose kernel runs longer than about 12 s with the default 2.5 s heartbeat. This is
  the kernel's hang detection, not a beignet bug. You can raise it per boot via
  `/sys/class/drm/card*/engine/rcs0/heartbeat_interval_ms`, at the cost of longer
  desktop freezes when a kernel really hangs.
- Some pyopencl tests still fail: scan and list-builder with offsets,
  `enqueue_copy_array` with `OUT_OF_RESOURCES`, and image row pitch with padding.

Building
--------

On Ubuntu 24.04 or a derivative:

    sudo apt-get install cmake pkg-config python3 ocl-icd-dev ocl-icd-opencl-dev \
        libdrm-dev libxfixes-dev libxext-dev libegl1-mesa-dev zlib1g-dev \
        llvm-14-dev clang-14 libclang-14-dev libtinfo-dev libedit-dev
    mkdir build && cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release -DLLVM_INSTALL_DIR=/usr/lib/llvm-14/bin
    make -j$(nproc)
    make utest && cd utests && . ./setenv.sh && ./utest_run    # optional
    sudo make install    # ICD file goes to /etc/OpenCL/vendors/intel-beignet.icd

The install also puts beignet's older OpenCL headers in `<prefix>/include/CL`. If
they shadow your distribution's OpenCL 3.0 headers, remove them. The ICD loader only
needs the library and the `.icd` file.

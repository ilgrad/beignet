# What is new in the LLVM 23 version

Short version: [README](../README.md). This page lists the fixed bugs, the measurements and the checks.

The port uses the new pass manager, opaque pointers, `target("spirv.Image")` types and shared LLVM libraries.
OpenCL 2.0 device enqueue is left out, because Gen7 cannot run it. Only LLVM 23 is supported, the code for older
versions and for Android was removed.

## Fixed bugs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/wrong-results-dark.svg">
  <img alt="Share of checks with a wrong result, before and now" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/wrong-results-light.svg" width="820">
</picture>

Beignet's own tests passed, but random programs did not: one of six to one of three gave a
wrong result, compared bit by bit with the same code compiled by gcc. Most of these bugs are old and also
exist in the LLVM 14 version.

| Check | failed before | fails now |
|---|---|---|
| Random programs, all types (`fuzz-types.py`) | 58 of 190 | 0 of 1,331 |
| Random programs, uint and ulong (`fuzz.py`) | 22 of 141 | 0 of 1,221 |
| Images (`check-images.py`) | 206 of 4,052 | 0 of 4,494 |
| Integer operations (`check-single-ops.py`) | 17 of 451 | 0 of 451 |
| Math functions (`check-math.py`) | 3 of 168 | 0 of 168 |

The random programs were counted when each generator ran for the first time, on the LLVM 23 port
of that day. The other three rows compare the LLVM 14 version with this one. Its image checks are
fewer because a failed copy ends a test early.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/bugs-dark.svg">
  <img alt="Fixed bugs by part" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/bugs-light.svg" width="820">
</picture>

<!-- bugs -->

| Part | What went wrong | Reason |
|---|---|---|
| Registers and branches | A value was overwritten by another one | Values alive at the same time shared a register (PHI copies) |
| Registers and branches | Values were lost in SIMD lanes that wait | Registers were reused in blocks that some lanes skip or repeat |
| Registers and branches | Loops with a 32-bit multiplication returned 0 | The same free gap of a register was recorded twice |
| Registers and branches | Lanes that had skipped a load got its value | The copy after a predicated load was not predicated |
| Registers and branches | A 64-bit `select` lost half of its lanes | The spill used the predicate of the `select` |
| Registers and branches | A comparison was ignored after a 64-bit operation | The scheduler did not know that the operation writes the flag |
| Registers and branches | Branches longer than about 256 KB did not compile | Their distances have 16 bits, now jumps are used |
| Memory and work-groups | The last, smaller work-group overwrote group 0 | Its group number started at 0 |
| Memory and work-groups | A buffer was not there for the kernel | It was not bound if the kernel did not use its address directly |
| Memory and work-groups | Loads and stores happened in the wrong order | Merged accesses passed others to the same memory |
| Memory and work-groups | A choice between buffers hung the graphics unit | A uniform buffer index was read as one value per lane |
| Integers | Arithmetic with overflow flags gave no code | It was not implemented |
| Integers | `sub_sat(x, constant)` saturated at the wrong place | The negated constant wrapped around |
| Integers | `hadd`, `rhadd`, `abs`, `abs_diff`, `mad_hi`, `mul_hi`, `clz`, `ctz` failed at the edges of their range | Overflow in their own steps, undefined upper halves |
| Integers | `mul_hi`, `mad_hi`, `convert_float` of `long` were wrong inside branches | Only half of the lanes were computed |
| Integers | `mul24`, `mad24` were wrong if the product overflows | They were computed as signed numbers, which must not overflow in C |
| Integers | `0x80000000` was taken for zero, signs were lost | Negations moved into operations that read them differently |
| Vectors and compiler | `char3`, `<256 x i1>` and similar types stopped the compiler or gave wrong results | LLVM makes odd types, they were not split |
| Vectors and compiler | Vector components with a computed number failed | They were not implemented |
| Vectors and compiler | `int3` conditions such as `v.x & 1` could be ignored | Casts to 96 bits were left alone |
| Vectors and compiler | `restrict` pointers could crash the compiler | Hints for the optimizer were not removed |
| Vectors and compiler | Unknown instructions were ignored or stopped the application | Now they are a build error of that program |
| Vectors and compiler | Vectors of 32 bytes and more at an address without alignment had wrong elements | The step from one message to the next was added up twice |
| Vectors and compiler | Vectors of `char` and `short` were stored wrongly at such an address, `long16` crashed the compiler | The message needs a multiple of 4, one instruction can not take 128 values |
| Vectors and compiler | Partly filled vectors could lose elements | The test for an empty element looked at the wrong one |
| Vectors and compiler | Programs with `double`, `half` or 64-bit group functions gave garbage | The device can not do this, now the build log says so |
| Math | Comparisons with NaN were wrong, seen in `frexp` | `FCMP_UEQ` was lowered incorrectly |
| Math | `frexp`, `cbrt`, `pow`, `nextafter` failed for denormal numbers | LLVM did not know that the hardware flushes them to zero |
| Math | `clamp` with a NaN was wrong | Minimum and maximum were taken in the wrong order |
| Math | `lgamma` of tiny negative numbers was infinite | The formula for tiny numbers was used too late |
| Math | `rootn` was up to 15 ulp off, now 4 | `1/n` was rounded before the power, now the difference is corrected |
| Math | `cbrt(-8)` was +2, `logb`, `tanh`, `asinh` failed for negative numbers | The short formulas of `-cl-fast-relaxed-math` only worked for positive numbers |
| Math | `remainder` with a tiny divisor was wrong | Its steps were flushed to zero |
| Math | Zeros of `pow`, `sinpi`, `modf` and others had the wrong sign | The sign was left out |
| Images | Wrong pixels with a constant `CLK_ADDRESS_CLAMP` sampler | A rounding flag was inverted |
| Images | Coordinates just below 0 read a pixel instead of the border | The sampler rounds to 1/256 of a pixel |
| Images | `image1d_buffer_t` had a wrong width, and failed on a part of a large buffer | The width of the whole buffer, rounded up, was used |
| Images | 1D images and arrays could not be copied to and from buffers | There were only kernels for 2D and 3D images |
| Runtime | `clFlush` never returned | It waited for commands that wait for an event of the program itself |
| Runtime | A kernel in a queue without order was complete too early | Its event covered only the last part if the size is no multiple of the group size |
| Runtime | Overlapping copies inside a buffer were accepted | Only copies with equal offsets were compared |
| Runtime | A group size of 0 crashed the application, other wrong sizes gave a wrong error code | They were not checked |
| Runtime | A kernel that could not start returned an unknown error and lost memory | A missing pair of brackets, no cleanup |
| Runtime | Headers with long names overwrote memory, temporary folders stayed behind | Names were copied without a limit, folders were removed only if all went well |
| Runtime | Linking worked although a function was missing | The compiler reported the failure, the driver did not look at it |
| Runtime | A broken program binary crashed the application | The result of loading it was not checked |

<!-- /bugs -->

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/speedup-dark.svg">
  <img alt="Single operations: how many times faster" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/speedup-light.svg" width="820">
</picture>

| Operation | LLVM 14 version | this version | faster |
|---|---|---|---|
| `rotate` of `uint` | 1.2 G/s | 13.6 G/s | 10.9x |
| `ulong / ulong` | 43 M/s | 358 M/s | 8.3x |
| `long / long` | 44 M/s | 312 M/s | 7.1x |
| `uint * uint` to `ulong` | 1.7 G/s | 5.2 G/s | 3.0x |
| `ulong` shift by a constant | 4.3 G/s | 12.3 G/s | 2.9x |
| `ulong` add, subtract | 6.5 G/s | 12.2 G/s | 1.9x |
| `ulong * ulong` | 2.9 G/s | 4.2 G/s | 1.5x |

64-bit division estimates the quotient with float reciprocals instead of a loop over 64 bits,
`rotate` no longer goes through memory, shifts and additions need fewer instructions. Both
versions gave the same results in every row.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/work-groups-dark.svg">
  <img alt="Speed when the program gives no work-group size" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/work-groups-light.svg" width="820">
</picture>

A prime number of work items used to run in groups of one, so 15 of 16 SIMD lanes did nothing.

| Work items | LLVM 14 version | this version | faster |
|---|---|---|---|
| 262,144 | 2.81 G/s | 3.33 G/s | 1.2x |
| 100,000 | 2.17 G/s | 3.40 G/s | 1.6x |
| 100,003 (prime) | 0.07 G/s | 3.39 G/s | 46x |
| 1,021 x 257 | 0.07 G/s | 1.76 G/s | 24x |
| 640 x 480 | 2.80 G/s | 3.19 G/s | 1.1x |
| 1,366 x 768 | 2.83 G/s | 3.43 G/s | 1.2x |

Also faster: kernels with very many instructions compile in linear time (384 divisions took
more than 40 s, now 0.9 s), and the inner loop of an n-body kernel went from 44 to 35 instruction slots.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/processor-dark.svg">
  <img alt="Graphics unit compared with the processor" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/processor-light.svg" width="820">
</picture>

| Task | LLVM 14 version | this version | processor | this version against the processor |
|---|---|---|---|---|
| Mandelbrot 1024 x 1024 | 8.3 ms | 8 ms | 53.3 ms | 6.7x |
| sin, cos, exp, log, sqrt | 824 M values/s | 859 M values/s | 204 M values/s | 4.2x |
| Float multiply and add | 234 GFLOPS | 237 GFLOPS | 99 GFLOPS | 2.4x |
| Matrices 2048 x 2048 | 69 GFLOPS | 82 GFLOPS | 68 GFLOPS | 1.2x |
| 32-bit integers | 40.2 G ops/s | 42 G ops/s | 41.9 G ops/s | 1.0x |
| a*x + y, limited by memory | 20 GB/s | 17.5 GB/s | 17.6 GB/s | 1.0x |
| n-body, 8192 points | 1,516 M pairs/s | 1,425 M pairs/s | 1,766 M pairs/s | 0.8x |

Functions, fractals and filters are worth moving to this graphics unit. Work limited by memory is
not, both share the same memory. General float math was already fast and stayed the same;
differences below 10%, memory and n-body change from run to run. Matrices use `gpu_matmul.py`, the
simple kernel of `bench.py` reaches 2 GFLOPS.

<sub>Measured with `speed.py`, `bench.py`, `gpu_matmul.py` and `cpu.c` from `contrib/llvm23`, best of two or
three runs, on a ThinkPad X230 with DDR3-1600. Every result was checked. "LLVM 14 version" is seantrue's
`port/debian-llvm14` at `f81a3144` plus one fix for registers. `charts.py` draws the charts.</sub>

## Checks

Everything is in `contrib/llvm23` and needs `pyopencl` and `numpy`, the random programs also gcc. The last run:

| Check | What it does | Result |
|---|---|---|
| Beignet's own tests (`utest_run`) | 3 tests of the source tree are not part of this build: `enqueue_built_in_kernels`, `runtime_climage_from_boname`, `test_load_program_from_bin_file` | @UT@ |
| `check-api.py` | buffers, queues, events, threads, binaries, error codes, vectors at any address, group functions | @API@ |
| `fuzz.py 60 1`, `fuzz-types.py 60 1` | random programs against gcc, also with relaxed math and SIMD8 | @FZ@ |
| `check-single-ops.py` | every integer operation with every type and difficult numbers | @SO@ |
| `check-int64-div.py` | 64-bit division | @DIV@ |
| `check-images.py` | 25 formats, 6 image types, all samplers, copies, fills, maps | @IMG@ |
| `check-math.py` | accuracy of all math functions and conversions (`-s 1`: every float) | @MATH@ |
| `check-kernels.sh` | compiles all test kernels in a container, needs no graphics unit; with `-s` it looks for memory errors in the compiler | @KER@ |
| `bench.py HD`, `speed.py`, `gpu_matmul.py` | speed, with checked results | |

GitHub runs `check-kernels.sh` and the whole build after every change.

| Largest error, in ulp | `sin` | `cos` | `exp` | `log` | `sqrt` | `rootn` | `pow` |
|---|---|---|---|---|---|---|---|
| this version | 2.5 | 2.5 | 2.7 | 2.5 | 0.9 | 4 | 13 |
| allowed by OpenCL | 4 | 4 | 3 | 3 | 3 | 16 | 16 |

## Good to know

- Denormal floats are flushed to zero, as the specification allows.
- `-cl-fast-relaxed-math` uses the short instructions of the hardware. `sin` and `cos` are only good for small
  arguments there, `fmod` and `remainder` for small quotients.
- If you suspect the compiler, switch single steps off with environment variables: `OCL_OPTIMIZE_PHI_MOVES=0`,
  `OCL_OPTIMIZE_ADDRESS=0`, `OCL_OPTIMIZE_BRANCH_FLAG=0`, `OCL_OPTIMIZE_IF_BLOCK=0`, `OCL_REUSE_HOLE_REG=0`,
  `OCL_OPTIMIZE_INT64_DIV=0`.

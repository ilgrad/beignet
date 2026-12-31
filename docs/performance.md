# Performance

[Back to the README](../README.md)

Measured on a ThinkPad X230: Core i7-3520M, HD Graphics 4000, DDR3-1600. Every result was compared with the exact one.
"LLVM 14 version" is the branch `port/debian-llvm14` of [seantrue/beignet](https://github.com/seantrue/beignet), where
this version comes from, plus one fix for registers.

## Compared with the LLVM 14 version

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speedup-dark.svg">
  <img alt="Single operations: how many times faster" src="images/speedup-light.svg" width="820">
</picture>

<!-- operations -->

| Operation | LLVM 14 version | this version | faster |
|---|---|---|---|
| `rotate` of `uint` | 1.2 G/s | 13.6 G/s | 11.2x |
| `ulong / ulong` | 42 M/s | 328 M/s | 7.7x |
| `long / long` | 44 M/s | 296 M/s | 6.8x |
| `uint * uint` to `ulong` | 1.7 G/s | 5.0 G/s | 2.9x |
| `ulong` shift by a constant | 4.0 G/s | 11.7 G/s | 2.9x |
| `ulong` add, subtract | 6.3 G/s | 12.0 G/s | 1.9x |
| `ulong * ulong` | 2.7 G/s | 4.0 G/s | 1.5x |

<!-- /operations -->

64-bit division estimates the quotient with float reciprocals instead of a loop over 64 bits, `rotate` no longer goes
through memory, shifts and additions need fewer instructions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/work-groups-dark.svg">
  <img alt="Speed when the program gives no work-group size" src="images/work-groups-light.svg" width="820">
</picture>

<!-- groups -->

| Work items | LLVM 14 version | this version | faster |
|---|---|---|---|
| 262,144 | 2.43 G/s | 3.12 G/s | 1.3x |
| 100,000 | 1.65 G/s | 3.38 G/s | 2.0x |
| 100,003 (prime) | 0.07 G/s | 3.39 G/s | 46x |
| 1,021 x 257 | 0.07 G/s | 1.65 G/s | 22x |
| 640 x 480 | 2.48 G/s | 2.98 G/s | 1.2x |
| 1,366 x 768 | 2.73 G/s | 3.44 G/s | 1.3x |

<!-- /groups -->

A prime number of work items used to run in groups of one, so 15 of 16 SIMD lanes did nothing. Now the last group is
smaller than the others.

Kernels with very many instructions compile in linear time: 384 divisions took more than 40 s, now 0.9 s.

## Compared with the processor

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/processor-dark.svg">
  <img alt="Graphics unit compared with the processor" src="images/processor-light.svg" width="820">
</picture>

<!-- tasks -->

| Task | LLVM 14 version | this version | processor | against the processor |
|---|---|---|---|---|
| Mandelbrot 1024 x 1024 | 8.3 ms | 8 ms | 53.4 ms | 6.7x |
| sin, cos, exp, log, sqrt | 824 M values/s | 878 M values/s | 203 M values/s | 4.3x |
| n-body, 8192 points | 1,419 M pairs/s | 4,810 M pairs/s | 1,762 M pairs/s | 2.7x |
| Float multiply and add | 233 GFLOPS | 237 GFLOPS | 99.5 GFLOPS | 2.4x |
| Matrices 2048 x 2048 | 68.7 GFLOPS | 151 GFLOPS | 67.9 GFLOPS | 2.2x |
| 32-bit integers | 38.9 G ops/s | 41.8 G ops/s | 41.8 G ops/s | 1.0x |
| a*x + y, limited by memory | 16.1 GB/s | 14.6 GB/s | 17.5 GB/s | 0.8x |

<!-- /tasks -->

The processor uses all its cores and AVX: C code (`cpu.c`), NumPy with OpenBLAS for matrices. The matrices use
`gpu_matmul.py`, a simple kernel with three loops reaches 17 GFLOPS. Work limited by memory changes by 20% from run to
run.

The compiler looks at the addresses to decide which 16 work items share a thread: those that read the same or the next
numbers. So programs with rows in dimension 0, `a[get_global_id(0) * n + get_global_id(1)]`, are as fast as the others.
Before, their neighbours were a row apart:

| 1024 x 1024 floats, rows in dimension 0 | before | this version | faster |
|---|---|---|---|
| Copy | 9.1 ms | 0.44 ms | 21x |
| Sum of 5 neighbours | 15.4 ms | 0.95 ms | 16x |
| Sum of 17 numbers of a row | 64 ms | 1.3 ms | 49x |
| Transpose | 3.2 ms | 1.5 ms | 2.1x |
| 96 x 96 x 96, sum of 7 neighbours | 7.6 ms | 0.78 ms | 9.8x |

Without a group size from the program. With groups of 16 x 16 the gain is 3 to 9 times, a transposition loses 6%. Kernels
with images, sub-group or work-group functions keep the old order.

## Double

| Task | `double` | `float` | processor, `double` |
|---|---|---|---|
| Multiply and add | 51 GFLOPS | 237 GFLOPS | 42.5 GFLOPS |
| sin, cos, exp, log, sqrt | 53 M values/s | 878 M values/s | 97 M values/s |
| n-body, 2048 points | 214 M pairs/s | 4,810 M pairs/s | 472 M pairs/s |

The hardware only adds, multiplies and compares numbers of type `double` and calculates `fma` exactly. Division, `sqrt`
and all functions are made from these steps. So `double` on the graphics unit is good for sums and products and for
taking work off the processor, not for speed with functions.

## Accuracy

Largest error of `check-math.py`, in units of the last digit (ulp):

| | `sin` | `cos` | `exp` | `log` | `sqrt` | `rootn` | `pow` |
|---|---|---|---|---|---|---|---|
| this version | 2.5 | 2.5 | 2.1 | 1.9 | 0.9 | 2.3 | 5.2 |
| allowed by OpenCL | 4 | 4 | 3 | 3 | 3 | 16 | 16 |

The same for `double`, largest error of `check-double.py`:

| | `sin` | `cos` | `exp` | `log` | `sqrt` | `rootn` | `pow` |
|---|---|---|---|---|---|---|---|
| this version | 0.76 | 0.75 | 0.79 | 0.51 | 0.5 | 0.79 | 0.80 |
| allowed by OpenCL | 4 | 4 | 3 | 3 | 0.5 | 16 | 16 |

`-cl-fast-relaxed-math` uses the short instructions of the hardware instead. `sin` and `cos` are only good for small
arguments there, `fmod` and `remainder` for small quotients.

## Measure it yourself

    python bench/speed.py          # single operations, work-group sizes
    python bench/bench.py HD       # whole tasks
    python bench/gpu_matmul.py     # matrices, against NumPy
    gcc -O3 -march=native -ffast-math -fopenmp bench/cpu.c -o cpu -lm && ./cpu     # -DDOUBLE: with double

`bench/charts.py` holds the numbers, draws the charts and writes the tables of this page.

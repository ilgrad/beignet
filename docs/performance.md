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
| `rotate` of `uint` | 1.2 G/s | 13.6 G/s | 10.9x |
| `ulong / ulong` | 43 M/s | 358 M/s | 8.3x |
| `long / long` | 44 M/s | 312 M/s | 7.1x |
| `uint * uint` to `ulong` | 1.7 G/s | 5.2 G/s | 3.0x |
| `ulong` shift by a constant | 4.3 G/s | 12.3 G/s | 2.9x |
| `ulong` add, subtract | 6.5 G/s | 12.2 G/s | 1.9x |
| `ulong * ulong` | 2.9 G/s | 4.2 G/s | 1.5x |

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
| 262,144 | 2.81 G/s | 3.33 G/s | 1.2x |
| 100,000 | 2.17 G/s | 3.40 G/s | 1.6x |
| 100,003 (prime) | 0.07 G/s | 3.39 G/s | 46x |
| 1,021 x 257 | 0.07 G/s | 1.76 G/s | 24x |
| 640 x 480 | 2.80 G/s | 3.19 G/s | 1.1x |
| 1,366 x 768 | 2.83 G/s | 3.43 G/s | 1.2x |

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
| Mandelbrot 1024 x 1024 | 8.3 ms | 8 ms | 53.3 ms | 6.7x |
| sin, cos, exp, log, sqrt | 824 M values/s | 859 M values/s | 204 M values/s | 4.2x |
| Float multiply and add | 234 GFLOPS | 237 GFLOPS | 99 GFLOPS | 2.4x |
| Matrices 2048 x 2048 | 69 GFLOPS | 82 GFLOPS | 68 GFLOPS | 1.2x |
| 32-bit integers | 40.2 G ops/s | 42 G ops/s | 41.9 G ops/s | 1.0x |
| a*x + y, limited by memory | 20 GB/s | 17.5 GB/s | 17.6 GB/s | 1.0x |
| n-body, 8192 points | 1,516 M pairs/s | 1,425 M pairs/s | 1,766 M pairs/s | 0.8x |

<!-- /tasks -->

The processor uses all its cores and AVX: C code (`cpu.c`), NumPy with OpenBLAS for matrices. General float math was
already fast and stayed the same. Differences below 10%, memory and n-body change from run to run. The matrices use
`gpu_matmul.py`, a simple kernel with three loops reaches 2 GFLOPS.

## Accuracy

Largest error of `check-math.py`, in units of the last digit (ulp):

| | `sin` | `cos` | `exp` | `log` | `sqrt` | `rootn` | `pow` |
|---|---|---|---|---|---|---|---|
| this version | 2.5 | 2.5 | 2.7 | 2.5 | 0.9 | 4 | 13 |
| allowed by OpenCL | 4 | 4 | 3 | 3 | 3 | 16 | 16 |

`-cl-fast-relaxed-math` uses the short instructions of the hardware instead. `sin` and `cos` are only good for small
arguments there, `fmod` and `remainder` for small quotients.

## Measure it yourself

    python bench/speed.py          # single operations, work-group sizes
    python bench/bench.py HD       # whole tasks
    python bench/gpu_matmul.py     # matrices, against NumPy
    gcc -O3 -march=native -ffast-math -fopenmp bench/cpu.c -o cpu -lm && ./cpu

`bench/charts.py` holds the numbers, draws the charts and writes the tables of this page.

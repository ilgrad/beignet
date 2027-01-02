<h1 align="center">beignet</h1>
<p align="center"><b>OpenCL for the Intel HD Graphics 4000 and its relatives, with today's LLVM</b></p>
<p align="center">
  <a href="https://github.com/ilgrad/beignet/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ilgrad/beignet/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/ilgrad/beignet/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/ilgrad/beignet"></a>
  <img alt="LLVM 23" src="https://img.shields.io/badge/LLVM-23-257de0">
  <img alt="C++26" src="https://img.shields.io/badge/C%2B%2B-26-257de0">
  <a href="COPYING"><img alt="License: LGPL 2.1 or later" src="https://img.shields.io/badge/license-LGPL--2.1--or--later-257de0"></a>
</p>

Laptops of 2012 with an Ivy Bridge processor have a graphics unit that computes, but no OpenCL driver for it is
maintained any more. Intel stopped [beignet](https://gitlab.freedesktop.org/beignet/beignet) in 2018,
[seantrue](https://github.com/seantrue/beignet) brought it to LLVM 14. This version continues from there.

| | LLVM 14 version | this version |
|---|---|---|
| `double` | wrong results | **works**, all functions, 51 GFLOPS |
| Fixed bugs | | **136**, most of them gave wrong results without a message |
| 64-bit division, `rotate` | 1x | **7 to 11 times faster** |
| Matrices 2048 x 2048 | 69 GFLOPS | **148 GFLOPS** |
| 100,003 work items without a group size | 1x | **46 times faster** |
| Source code | 155,000 lines | **88,000 lines**, C++26 |
| Installation | build it with LLVM 14 | **unpack one folder**, LLVM is inside |
| Programs | | darktable, GIMP's engine, ImageMagick, OpenCV, ffmpeg and others: [tested and measured](docs/programs.md) |
| Next LLVM | | **already works with LLVM 24**, built again every week |
| Checks after every change | | build, 654 kernels, memory errors, format |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/wrong-results-dark.svg">
  <img alt="Share of checks with a wrong result, before and now" src="docs/images/wrong-results-light.svg" width="820">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speedup-dark.svg">
  <img alt="Single operations: how many times faster" src="docs/images/speedup-light.svg" width="820">
</picture>

## Install

**Fedora 45 and rawhide**: ready RPM packages are in [Copr](https://copr.fedorainfracloud.org/coprs/ilgrad/beignet/),
updates come with the system.

    sudo dnf copr enable ilgrad/beignet
    sudo dnf install beignet

**Other systems**: one archive for 64-bit x86 with glibc 2.39 or newer: Ubuntu 24.04, Debian 13, Fedora 40 and later.
No root is needed.

    mkdir -p ~/.local/lib ~/.config/OpenCL/vendors
    curl -L https://github.com/ilgrad/beignet/releases/download/v2.1.2/beignet-2.1.2-Linux-x86_64.tar.xz | tar -xJ -C ~/.local/lib
    echo ~/.local/lib/beignet-2.1.2-Linux-x86_64/libbeignet.so > ~/.config/OpenCL/vendors/beignet.icd
    export OCL_ICD_VENDORS=~/.config/OpenCL/vendors     # also put this line into ~/.bashrc

`clinfo -l` now shows the graphics unit. For all users put `beignet.icd` into `/etc/OpenCL/vendors` instead, then the
last line is not needed. If nothing is shown:

- the loader and the library of the kernel driver are missing: `sudo apt install ocl-icd-libopencl1 libdrm-intel1`
  or `sudo dnf install ocl-icd libdrm`
- you may not use the graphics unit: `sudo usermod -aG render $USER`, then log in again

To build it yourself: `scripts/build.sh`, more in [docs/development.md](docs/development.md).

## Testers wanted: Haswell and Bay Trail

The driver is developed on Ivy Bridge. On Haswell all 749 tests of version 2.0.1 pass with the HD Graphics 4400, on Bay
Trail nobody has run it yet. If you have a computer with one of these, a test of a few minutes helps a lot:

- Haswell: Core of the 4th generation, HD Graphics 4200 to 5000, Iris 5100, Iris Pro 5200, other models than the 4400
- Bay Trail: Atom E3800 and Z3700, Celeron N2800 and J1800, Pentium N3500 and J2900

Save your work first, an error in the driver can freeze the desktop. The archive installs nothing and needs no root:

    curl -L https://github.com/ilgrad/beignet/releases/download/v2.1.2/beignet-2.1.2-Linux-x86_64-test.tar.xz | tar -xJ
    beignet-2.1.2-Linux-x86_64-test/report.sh

Then attach `report.txt` to an [issue](https://github.com/ilgrad/beignet/issues), also if everything works. It contains
the names of the processor, the graphics unit and the system, and the result of each test. After a freeze start the
script again: it notes the test and goes on with the next one.

## Is it worth it?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/processor-dark.svg">
  <img alt="Graphics unit compared with the processor" src="docs/images/processor-light.svg" width="820">
</picture>

In real programs it depends on the work, one dot is one operation:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/programs-dark.svg">
  <img alt="Eleven real programs: graphics unit against processor" src="docs/images/programs-light.svg" width="820">
</picture>

Yes for functions, fractals, filters, matrices and float math. No for work that mostly moves memory: the processor and the
graphics unit share the same memory. All numbers: [single tasks](docs/performance.md) and
[each program with its own chart](docs/programs.md#speed).

## Good to know

- Tested on Ivy Bridge GT2 (HD Graphics 4000). On Haswell GT2 (HD Graphics 4400) all 749 tests
  of version 2.0.1 passed. Bay Trail is compiled for, but nobody has run it there yet.
  [Reports](#testers-wanted-haswell-and-bay-trail) are welcome.
- OpenCL 3.1 without the optional shared virtual memory and queues on the device. A program is OpenCL C 1.2
  unless it is built with `-cl-std=CL3.0` or `CL3.1`. The [conformance tests](https://github.com/KhronosGroup/OpenCL-CTS)
  of Khronos are used to find errors, but the driver is not certified.
- `double` (`cl_khr_fp64`) is 4 to 5 times slower than `float`. `+`, `-`, `*`, `/`, `fma` and `sqrt` are correctly
  rounded, functions such as `sin` are within the limits of OpenCL ([measured errors](docs/performance.md#accuracy)).
- `half` (`cl_khr_fp16`): the same operations are correctly rounded. The hardware calculates with `float` and rounds after
  every operation, so `half` saves memory, not time.
- Write `0.5f`, not `0.5`: without the `f` it is a `double`, as in C, and so is everything calculated with it. If you can
  not change a program, build it with `-cl-single-precision-constant`. That also helps if a call like `max(x, 0.0)`
  is "ambiguous".
- Built programs are kept in `~/.cache/beignet`, at most 256 MB, so the next start of an application is faster.
  `OCL_CACHE_DIR` names another folder, an empty value switches this off.
- The same chip draws the desktop. The driver measures the time of a large range and runs it in parts of about 0.05
  seconds, so the desktop keeps working. With less than 32,768 hardware threads (about 500,000 work items) a part may
  last 0.4 seconds. Linux resets the GPU if one launch lasts longer than about 2.5 seconds, and the driver cannot divide
  a work group.
- Denormal floats are flushed to zero, as the specification allows. Denormal doubles are kept.

## More

- [Fixed bugs](docs/fixed-bugs.md): what went wrong, and why
- [Performance](docs/performance.md): all measurements, accuracy of the math functions
- [Programs](docs/programs.md): twelve programs and libraries against the processor, results and speed
- [Development](docs/development.md): folders, build, tests, how to move to the next LLVM

License: LGPL 2.1 or later, see [COPYING](COPYING), and for some parts
[licenses/Parts.txt](licenses/Parts.txt). The port was written with the help of Claude, an AI model, and
tested on real hardware.

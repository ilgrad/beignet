# beignet: OpenCL for old Intel graphics

OpenCL 1.2 driver for the **Intel HD Graphics 4000** and its relatives (Ivy Bridge, 2012),
built with today's **LLVM/Clang 23**. No other maintained driver supports this hardware.

Intel wrote [beignet](https://gitlab.freedesktop.org/beignet/beignet) and stopped in 2018.
[seantrue](https://github.com/seantrue/beignet) brought it to LLVM 14. This repository continues from there:

- works with LLVM 23 and a current Linux (tested with Fedora 45, kernel 7.3)
- 46 bugs fixed, most of them gave **wrong results** without any message
- 64-bit integers up to 11 times faster

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/wrong-results-dark.svg">
  <img alt="Share of checks with a wrong result, before and now" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/wrong-results-light.svg" width="820">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/speedup-dark.svg">
  <img alt="Single operations: how many times faster" src="https://raw.githubusercontent.com/ilgrad/beignet/llvm23/docs/images/speedup-light.svg" width="820">
</picture>

All fixed bugs, tables and measurements: [docs/llvm23.md](docs/llvm23.md).

## Install

You need `podman` and `git`, but no root. The script builds in a container and installs only for you.

    git clone https://github.com/ilgrad/beignet && cd beignet
    contrib/llvm23/build.sh
    mkdir -p ~/.config/OpenCL/vendors
    echo ~/.local/lib/beignet-llvm23/libcl.so > ~/.config/OpenCL/vendors/beignet.icd
    export OCL_ICD_VENDORS=~/.config/OpenCL/vendors     # also put this line into ~/.bashrc

`clinfo -l` now shows "Intel Gen OCL Driver". To remove it, delete `~/.local/lib/beignet-llvm23` and `beignet.icd`.

Without a container, on a system with LLVM 23 (packages: [Containerfile](contrib/llvm23/Containerfile)):

    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENCL_20=OFF -DLLVM_INSTALL_DIR=/usr/bin
    ninja -C build

## Is it worth it?

The graphics unit against all cores of the Core i7-3520M in the same laptop:

| Task | graphics unit |
|---|---|
| Fractals | 6.7 times faster |
| `sin`, `cos`, `exp`, `log`, `sqrt` | 4.2 times faster |
| Float multiply and add | 2.4 times faster |
| Matrix multiplication | 1.2 times faster |
| 32-bit integers, long arrays with little math | the same |

## Limits

- Tested on Ivy Bridge GT2 only. For Haswell, seantrue's branch `port/debian-llvm14` is the tested one.
- OpenCL 1.2, no `double`: the hardware has none. Programs that use it get a build error.
- The same chip draws the desktop. Linux stops kernels that run for many seconds, so split long work.

## Check it

    python contrib/llvm23/check-api.py       # buffers, queues, events, errors: half a minute
    python contrib/llvm23/check-math.py      # accuracy of all math functions
    python contrib/llvm23/fuzz-types.py 60 1 # 60 seconds of random programs against gcc
    python contrib/llvm23/bench.py HD        # speed

They need `pyopencl` and `numpy`. All checks are listed in [docs/llvm23.md](docs/llvm23.md#checks).

## More

- [What was fixed and measured](docs/llvm23.md)
- [Notes about the LLVM 14 port for Haswell](docs/llvm14-port.md)
- [Intel's original README](docs/Beignet.mdwn), [news](docs/NEWS.mdwn)

License: LGPL 2.1 or later, see [COPYING](COPYING). This port was written with the help of Claude, an AI model,
and tested on real hardware.

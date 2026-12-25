#!/usr/bin/bash
# Build beignet in a Fedora container with LLVM 23 and install it for this user. Needs podman, no root.
# Usage: contrib/llvm23/build.sh [BUILD-DIR]     (default: build-llvm23 next to the sources)
# Installs into ~/.local/lib/beignet-llvm23 (or $PREFIX), together with the LLVM and clang libraries it was
# built with, so an LLVM update of the system does not break it.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")"); SRC=$(readlink -f "$HERE/../.."); D=${PREFIX:-$HOME/.local/lib/beignet-llvm23}
W=${1:-$(dirname "$SRC")/build-llvm23}; mkdir -p "$W"; W=$(readlink -f "$W")
podman image exists beignet-llvm23 || podman build -t beignet-llvm23 -f "$HERE/Containerfile" "$HERE"
podman run --rm --security-opt label=disable -v "$SRC:/src" -v "$W:/b" -e D="$D" beignet-llvm23 bash -euc '
  cmake -S /src -B /b/build -G Ninja -Wno-dev -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-w -DCMAKE_CXX_FLAGS=-w \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX=$D -DLIB_INSTALL_DIR=$D -DBEIGNET_INSTALL_DIR=$D \
    -DCMAKE_INSTALL_RPATH=$D/llvm -DENABLE_OPENCL_20=OFF -DLLVM_INSTALL_DIR=/usr/bin
  ninja -C /b/build
  DESTDIR=/b/stage cmake --install /b/build --strip
  mkdir -p /b/stage$D/llvm
  cp -L /usr/lib64/libclang-cpp.so.23.1 /usr/lib64/libLLVM.so.23.1 /b/stage$D/llvm/'
mkdir -p "$D"; cp -a "$W/stage$D/." "$D/"
echo "Installed in $D."
echo "To use it: mkdir -p ~/.config/OpenCL/vendors && echo $D/libcl.so > ~/.config/OpenCL/vendors/beignet.icd"
echo "           export OCL_ICD_VENDORS=~/.config/OpenCL/vendors"

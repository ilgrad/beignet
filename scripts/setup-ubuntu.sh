#!/usr/bin/env bash
# Installs what is needed to build beignet on Ubuntu 24.04 or newer, with LLVM from apt.llvm.org.
# Usage: sudo scripts/setup-ubuntu.sh [LLVM-VERSION]      (default 23)
set -euo pipefail
llvm=${1:-23}
. /etc/os-release
export DEBIAN_FRONTEND=noninteractive

apt-get update -q
apt-get install -qy --no-install-recommends ca-certificates curl
curl -fsS https://apt.llvm.org/llvm-snapshot.gpg.key -o /etc/apt/trusted.gpg.d/apt.llvm.org.asc

# The version under development has no number in the name of its repository
base=https://apt.llvm.org/$VERSION_CODENAME suite=llvm-toolchain-$VERSION_CODENAME-$llvm
curl -fsIo /dev/null "$base/dists/$suite/Release" || suite=llvm-toolchain-$VERSION_CODENAME
echo "deb $base/ $suite main" > /etc/apt/sources.list.d/llvm.list

packages=("clang-$llvm" "clang-format-$llvm" "libclang-$llvm-dev" "llvm-$llvm-dev" "libclang-rt-$llvm-dev" "libpolly-$llvm-dev")
[ "$llvm" -lt 24 ] || packages+=("libmlir-$llvm-dev" "mlir-$llvm-tools") # Clang 24 refers to them
apt-get update -q
apt-get install -qy --no-install-recommends "${packages[@]}" \
  cmake file git g++-14 ninja-build pkg-config python3 xz-utils \
  opencl-c-headers libdrm-dev libedit-dev libegl-dev libgl-dev libzstd-dev zlib1g-dev

# The packages of LLVM 24 forget this program (December 2026), and CMake insists on it
lsp=/usr/lib/llvm-$llvm/bin/cir-lsp-server
[ "$llvm" -lt 24 ] || [ -e "$lsp" ] || ln -s /bin/false "$lsp"

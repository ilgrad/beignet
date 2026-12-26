#!/usr/bin/env bash
# Builds the package of a release in a container. Needs podman or docker, no root.
# Usage: [LLVM=24] scripts/build.sh [OUTPUT-DIR]
set -euo pipefail
source=$(cd "$(dirname "$0")/.." && pwd)
llvm=${LLVM:-23}
output=${1:-$source/build/package-llvm$llvm}
mkdir -p "$output"
output=$(cd "$output" && pwd)
engine=$(command -v podman || command -v docker)

"$engine" build -t "beignet-build:llvm$llvm" --build-arg "LLVM=$llvm" "$source/scripts"
"$engine" run --rm --security-opt label=disable -v "$source:/source:ro" -v "$output:/build" "beignet-build:llvm$llvm" sh -ec '
  cmake -S /source --preset package -B /build
  cmake --build /build
  cd /build && ctest -L compiler --output-on-failure && cpack'
ls -l "$output"/beignet-*.tar.xz

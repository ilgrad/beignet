#!/usr/bin/env bash
# Formats the C and C++ sources. With --check it only reports what is not formatted.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=(-i)
[ "${1:-}" = --check ] && mode=(--dry-run --Werror)
git ls-files '*.c' '*.cpp' '*.h' '*.hpp' ':!compiler/libocl' ':!include/CL' ':!compiler/backend/gen' |
  xargs "${CLANG_FORMAT:-clang-format}" "${mode[@]}"

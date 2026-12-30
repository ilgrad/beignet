#!/usr/bin/env python3
"""Compiles all test kernels, no GPU is needed. A kernel must give the same code twice.

compile_kernels.py BEIGNET-CC DEVICE [KERNEL.cl ...]
"""

import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

compiler, device, *kernels = sys.argv[1:]
folder = pathlib.Path(__file__).parent / "kernels"
kernels = sorted(map(pathlib.Path, kernels)) or sorted(folder.glob("*.cl"))
OPTIONS = {
    "compiler_generic_compare": ["-cl-std=CL3.0"],
    "compiler_reqd_sub_group_size": ["-DSIMD_SIZE=16"],
}
REJECTED = {"runtime_compile_link_b"}  # calls functions of another file


def compile(kernel, output):
    options = " ".join([f"-I{folder}", *OPTIONS.get(kernel.stem, [])])
    command = [compiler, "-t", device, "-p", options, "-o", output, kernel]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    return result.returncode, result.stdout + result.stderr


def check(kernel):
    with tempfile.TemporaryDirectory() as temp:
        outputs = [pathlib.Path(temp, name) for name in "ab"]
        for output in outputs:
            code, log = compile(kernel, output)
            if code != (kernel.stem in REJECTED):
                return f"{kernel.name}: exit code {code}\n{log}"
            if code:
                return None
        if outputs[0].read_bytes() != outputs[1].read_bytes():
            return f"{kernel.name}: the code differs from one run to the next"


with ThreadPoolExecutor(os.cpu_count()) as pool:
    errors = [error for error in pool.map(check, kernels) if error]
print(*errors, f"{len(kernels)} kernels for {device}, {len(errors)} bad", sep="\n")
sys.exit(bool(errors))

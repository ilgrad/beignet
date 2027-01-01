#!/usr/bin/env python3
"""Compiles all test kernels, no GPU is needed. A kernel must give the same code twice, without a jump to itself.

compile_kernels.py BEIGNET-CC DEVICE [KERNEL.cl ...]
"""

import os
import pathlib
import re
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


def compile(kernel, output, **environment):
    options = " ".join([f"-I{folder}", *OPTIONS.get(kernel.stem, [])])
    command = [compiler, "-t", device, "-p", options, "-o", output, kernel]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        env=os.environ | environment,
    )
    return result.returncode, result.stdout + result.stderr


def check(kernel):
    with tempfile.TemporaryDirectory() as temp:
        outputs = [pathlib.Path(temp, name) for name in "ab"]
        for output in outputs:
            code, log = compile(kernel, output, OCL_OUTPUT_ASM="1")
            if code != (kernel.stem in REJECTED):
                return f"{kernel.name}: exit code {code}\n{log}"
            if code:
                return None
            if jump := re.search(r"\b(?:if|else|endif|break|while)\(\d+\) +0 .*", log):
                return f"{kernel.name}: the GPU would hang here: {jump[0]}"
        if outputs[0].read_bytes() != outputs[1].read_bytes():
            return f"{kernel.name}: the code differs from one run to the next"


with ThreadPoolExecutor(os.cpu_count()) as pool:
    errors = [error for error in pool.map(check, kernels) if error]
print(*errors, f"{len(kernels)} kernels for {device}, {len(errors)} bad", sep="\n")
sys.exit(bool(errors))

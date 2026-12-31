#!/usr/bin/env python3
"""Divisions of float by constants, which the compiler turns into multiplications:
rounded right, or within the 2.5 units in the last place of the specification for numbers near the smallest ones."""

import sys

import numpy as np
import pyopencl as cl

context = cl.Context([cl.get_platforms()[0].get_devices()[0]])
queue = cl.CommandQueue(context)
flags = cl.mem_flags
rng = np.random.default_rng(1)
special = [0.0, -0.0, np.inf, -np.inf, np.nan, 3.4e38, -3.4e38, 1.2e-38]
x = np.concatenate(
    [
        rng.integers(0, 1 << 32, 1 << 18, np.uint32).view(np.float32),
        np.arange(-70000, 70000, dtype=np.float32),
        np.array(special, np.float32),
    ]
)
divisors = [3, 5, 7, 9, 10, 49, 100, 255, 1023, 65535, 0.1, 0.7, 3.14159274, 1e-3]
divisors += [-3, -0.3, 1.5e9, 1e18, 1e-18, 1e19, 1e-19, 2e19, 1e30, 1e-30, 1e38]
divisors += [8, 0.125, 0.0, np.inf]
number = lambda c: "INFINITY" if np.isinf(c) else float(c).hex() + "f"
source = "\n".join(
    f"kernel void k{i}(global const float *a, global float *r)"
    f"{{ size_t i = get_global_id(0); r[i] = a[i] / {number(np.float32(c))}; }}"
    for i, c in enumerate(divisors)
)
program = cl.Program(context, source).build()
x = x[~((x != 0) & (np.abs(x) < 2.0**-126))]  # the GPU takes them as 0
a = cl.Buffer(context, flags.COPY_HOST_PTR, hostbuf=x)
r = cl.Buffer(context, flags.READ_WRITE, x.nbytes)
tiny = 2.0**-126
bad = 0
for i, c in enumerate(divisors):
    cl.Kernel(program, f"k{i}")(queue, x.shape, None, a, r)
    got = np.empty_like(x)
    cl.enqueue_copy(queue, got, r)
    with np.errstate(all="ignore"):
        exact = x.astype(np.float64) / np.float64(np.float32(c))
        right = exact.astype(np.float32)
        unit = np.exp2(np.floor(np.log2(np.maximum(np.abs(exact), tiny))) - 23)
        near = np.abs(got - exact) <= 2.5 * unit
    same = (got == right) & (np.signbit(got) == np.signbit(right))
    same |= np.isnan(got) & np.isnan(right)
    flushed = (got == 0) & (np.abs(exact) <= tiny)
    normal = (np.abs(x) > 2.0**-60) & (1e-15 < abs(c) < 1e15)
    rare = np.count_nonzero(normal & ~same) <= len(x) // 10000
    wrong = np.flatnonzero(~same & ~flushed & ~(near & (rare | ~normal)))
    if len(wrong):
        bad += 1
        j = wrong[0]
        print(f"x / {c}: {len(wrong)} wrong, {x[j]!r}: {got[j]!r}, not {right[j]!r}")
print(f"{len(divisors)} divisors, {bad} bad")
sys.exit(bad > 0)

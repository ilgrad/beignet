#!/usr/bin/env python3
"""Runs every atomic operation with and without a use of its result, on global,
local and either kind of memory. Compares the memory and the results with those
of numpy.

The compiler asks the GPU for the old value only when the kernel needs it."""

import sys
import numpy as np, pyopencl as cl

ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx)
N, CELLS = 256, 16
wrap = lambda v: v & 0xFFFFFFFF
signed = lambda v: (v & 0xFFFFFFFF ^ 0x80000000) - 0x80000000
# name: the call, the new value from the old one and the operand
OPS = {
    "add": ("atomic_add(P, v)", lambda a, v: a + v),
    "sub": ("atomic_sub(P, v)", lambda a, v: a - v),
    "inc": ("atomic_inc(P)", lambda a, v: a + 1),
    "dec": ("atomic_dec(P)", lambda a, v: a - 1),
    "and": ("atomic_and(P, v | 0xffff0000)", lambda a, v: a & (v | 0xFFFF0000)),
    "or": ("atomic_or(P, v & 0x11111111)", lambda a, v: a | (v & 0x11111111)),
    "xor": ("atomic_xor(P, v)", lambda a, v: a ^ v),
    "umin": ("atomic_min(P, v)", min),
    "umax": ("atomic_max(P, v)", max),
    "imin": (
        "atomic_min((volatile SPACE int *)P, (int)v)",
        lambda a, v: min(signed(a), signed(v)),
    ),
    "imax": (
        "atomic_max((volatile SPACE int *)P, (int)v)",
        lambda a, v: max(signed(a), signed(v)),
    ),
    "xchg": ("atomic_xchg(P, v)", lambda a, v: v),
    "cmpxchg": (
        "atomic_cmpxchg(P, 7u, v)",
        lambda a, v: v if a == 7 else a,
    ),
}
# Every work-item has its own cell, so that the order does not matter
SRC = """
#define CELLS 16
#define P (p + i)
kernel void unused(global uint *b, global const uint *x, global uint *r) {
  int i = get_global_id(0); uint v = x[i]; volatile global uint *p = b;
#define SPACE global
  %(op)s;
  r[i] = 1;
}
kernel void used(global uint *b, global const uint *x, global uint *r) {
  int i = get_global_id(0); uint v = x[i]; volatile global uint *p = b;
  r[i] = %(op)s;
}
kernel void later(global uint *b, global const uint *x, global uint *r) {
  int i = get_global_id(0); uint v = x[i], old = 1; volatile global uint *p = b;
  if (i & 1) old = %(op)s; else %(op)s;
  for (int j = 0; j < (i & 3); j++) old = old * 3 + j;
  r[i] = old;
}
kernel void either(global uint *b, global const uint *x, global uint *r, global uint *c) {
  int i = get_global_id(0); uint v = x[i]; volatile global uint *p = i & 4 ? b : c;
  %(op)s;
  r[i] = 1;
}
#undef SPACE
#define SPACE local
kernel void in_local(global uint *b, global const uint *x, global uint *r, local uint *l) {
  int i = get_global_id(0); uint v = x[i]; volatile local uint *p = l - get_group_id(0) * get_local_size(0);
  *P = b[i];
  %(op)s;
  r[i] = 1;
  b[i] = *P;
}
kernel void count(global uint *b, global const uint *x, global uint *r) {
  atomic_inc(&b[x[get_global_id(0)] %% CELLS]);
  atomic_add(&b[CELLS + x[get_global_id(0)] %% CELLS], 3);
}
"""
rng = np.random.default_rng(1)
flags = cl.mem_flags
checks = bad = 0
for name, (call, new) in OPS.items():
    for width in ("", "__attribute__((intel_reqd_sub_group_size(8))) "):
        text = SRC % dict(op=call)
        program = cl.Program(ctx, text.replace("kernel void", width + "kernel void"))
        program.build()
        start = rng.integers(0, 1 << 32, N, np.uint32)
        start[::3] = 7
        x = rng.integers(0, 1 << 32, N, np.uint32)
        after = np.array(
            [wrap(new(int(a), int(v))) for a, v in zip(start, x)], np.uint32
        )
        i = np.arange(N)
        old = np.where(i & 1, start, 1).astype(np.uint32)
        for j in range(3):
            old = np.where(j < (i & 3), old * np.uint32(3) + np.uint32(j), old)
        ones = np.ones(N, np.uint32)
        for kernel, result in (
            ("unused", ones),
            ("used", start),
            ("later", old),
            ("either", ones),
            ("in_local", ones),
        ):
            b, c = (cl.Buffer(ctx, flags.COPY_HOST_PTR, hostbuf=start) for _ in "bc")
            r = cl.Buffer(ctx, flags.READ_WRITE, 4 * N)
            xs = cl.Buffer(ctx, flags.COPY_HOST_PTR, hostbuf=x)
            extra = {"either": (c,), "in_local": (cl.LocalMemory(4 * 32),)}
            cl.Kernel(program, kernel)(q, (N,), (32,), b, xs, r, *extra.get(kernel, ()))
            got = [np.empty(N, np.uint32) for _ in range(3)]
            for host, buffer in zip(got, (b, c, r)):
                cl.enqueue_copy(q, host, buffer)
            first = np.where(i & 4, after, start) if kernel == "either" else after
            second = np.where(i & 4, start, after) if kernel == "either" else start
            checks += 1
            if any((g != w).any() for g, w in zip(got, (first, second, result))):
                bad += 1
                print(f"{name} {kernel} {width}: wrong")
b = cl.Buffer(ctx, flags.COPY_HOST_PTR, hostbuf=np.zeros(2 * CELLS, np.uint32))
x = rng.integers(0, 1 << 32, 1 << 16, np.uint32)
xs = cl.Buffer(ctx, flags.COPY_HOST_PTR, hostbuf=x)
cl.Kernel(program, "count")(q, x.shape, None, b, xs, b)
got = np.empty(2 * CELLS, np.uint32)
cl.enqueue_copy(q, got, b)
number = np.bincount(x % CELLS, minlength=CELLS)
checks += 1
if (got != np.concatenate((number, 3 * number))).any():
    bad += 1
    print("count: wrong")
print(f"{checks} checks, {bad} bad")
sys.exit(bad != 0)

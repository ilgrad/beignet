#!/usr/bin/env python3
"""Writes char and short arrays in order, with gaps, backwards, from only some of
the work-items and at odd addresses, and compares every byte of the buffer.

The compiler puts neighbouring lanes together at run time, so the same kernel has
to be right both when that is possible and when it is not."""

import sys
import numpy as np, pyopencl as cl

ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx)
SRC = """
%(attr)s kernel void go(global uchar *bytes, int offset, int stride, int mask, int want) {
  global %(t)s *d = (global %(t)s *)(bytes + 64);
  int i = get_global_id(0);
  %(t)s v = i * 37 + 11;
  if ((i & mask) != want) return;
  d[offset + i * stride] = v;
}
%(attr)s kernel void slm(global uchar *bytes, int offset, int stride, int mask, int want, local %(t)s *l) {
  global %(t)s *d = (global %(t)s *)(bytes + 64);
  int i = get_local_id(0), n = get_local_size(0), g = get_global_id(0);
  l[i] = 0;
  l[n + i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  if ((g & mask) == want) l[(i + offset) %% (2 * n)] = g * 37 + 11;
  barrier(CLK_LOCAL_MEM_FENCE);
  %(t)s v = l[(i + offset) %% (2 * n)];
  if ((g & mask) == want) d[offset + g * stride] = v;
}
"""
checks = bad = 0
for t, dtype in (("uchar", np.uint8), ("ushort", np.uint16)):
    for attr in ("", "__attribute__((intel_reqd_sub_group_size(8)))"):
        prg = cl.Program(ctx, SRC % dict(t=t, attr=attr)).build()
        go, slm = cl.Kernel(prg, "go"), cl.Kernel(prg, "slm")
        for n, group in (
            (256, 64),
            (240, 48),
            (256, 16),
            (35, 7),
            (60, 20),
            (17, 17),
            (1, 1),
        ):
            for offset in (0, 1, 2, 3, 4, 7, 16):
                for stride in (1, 2, 4, 0, -1):
                    for mask, want in ((0, 0), (1, 1), (15, 3), (16, 16), (31, 31)):
                        start = np.random.default_rng(1).integers(
                            0, 256, 4096, np.uint8
                        )
                        first = offset + (n * -stride if stride < 0 else 0)
                        i = np.arange(n)
                        i = i[(i & mask) == want]
                        value = (i * 37 + 11).astype(dtype)
                        for kernel in (go, slm):
                            if stride == 0 and len(i) > 1:
                                continue  # the order is free
                            expected = start.copy()
                            view = expected[64:].view(dtype)
                            view[first + i * stride] = value
                            buf = cl.Buffer(
                                ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=start
                            )
                            args = [
                                buf,
                                np.int32(first),
                                np.int32(stride),
                                np.int32(mask),
                                np.int32(want),
                            ]
                            if kernel is slm:
                                args.append(
                                    cl.LocalMemory(2 * group * dtype().itemsize)
                                )
                            kernel(q, (n,), (group,), *args)
                            got = np.empty_like(start)
                            cl.enqueue_copy(q, got, buf)
                            checks += 1
                            if (got != expected).any():
                                bad += 1
                                if bad < 10:
                                    where = np.flatnonzero(got != expected)
                                    print(
                                        f"{t} {'slm' if kernel is slm else 'global'} {attr[-4:]} n {n}/{group} offset {offset} stride {stride} mask {mask}={want}: {len(where)} bytes wrong, first at {where[0] - 64}"
                                    )
print(f"{checks} checks, {bad} bad")
sys.exit(bad != 0)

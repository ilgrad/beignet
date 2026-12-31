#!/usr/bin/env python3
"""Writes vectors of small values, or of larger ones at odd addresses, to global,
local and private memory: in order, with gaps, backwards and from only some of
the work-items. Compares every byte of the buffer.

The compiler writes up to 4 bytes of a work-item at once and puts the pixels of 3
bytes from neighbouring work-items together at run time."""

import sys
import numpy as np, pyopencl as cl

ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx)
SRC = """
typedef %(t)s T;
#define V %(t)s%(n)d
typedef V __attribute__((aligned(1))) U;
#define STORE(SPACE, p, v) %(store)s
V value(int i) { return as_%(t)s%(n)d((%(raw)s)((%(rawt)s)(i * 41 + 7) * (%(rawt)s)0x9d3b5a17c4e6f381UL)) + (V)(%(steps)s); }
%(attr)s kernel void to_global(global uchar *b, int offset, int stride, int mask, int want) {
  int i = get_global_id(0);
  if ((i & mask) == want) STORE(global, b + offset + i * stride, value(i));
}
%(attr)s kernel void to_either(global uchar *b, int offset, int stride, int mask, int want, global uchar *c) {
  int i = get_global_id(0);
  global uchar *p = (i & 4) ? b : c;
  if ((i & mask) == want) STORE(global, p + offset + i * stride, value(i));
}
%(attr)s kernel void to_local(global uchar *b, int offset, int stride, int mask, int want, local uchar *l) {
  int i = get_global_id(0), k = get_local_id(0), size = %(n)d * sizeof(T);
  for (int j = 0; j < size + 8; j++) l[k * (size + 8) + j] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  local uchar *p = l + k * (size + 8) + (offset & 7);
  STORE(local, p, value(i));
  barrier(CLK_LOCAL_MEM_FENCE);
  if ((i & mask) == want) for (int j = 0; j < size; j++) b[offset + i * stride + j] = p[j];
}
%(attr)s kernel void to_private(global uchar *b, int offset, int stride, int mask, int want) {
  int i = get_global_id(0), size = %(n)d * sizeof(T);
  uchar l[%(n)d * sizeof(T) + 8];
  for (int j = 0; j < size + 8; j++) l[j] = 0;
  uchar *p = l + ((offset + i) & 7);
  STORE(private, p, value(i));
  if ((i & mask) == want) for (int j = 0; j < size; j++) b[offset + i * stride + j] = p[j];
}
"""
checks = bad = 0
raw = {"uchar": "uchar", "ushort": "ushort", "uint": "uint", "ulong": "ulong"}
attrs = ("", "__attribute__((intel_reqd_sub_group_size(8)))")
flags = cl.mem_flags
start = np.random.default_rng(1).integers(0, 256, 1 << 14, np.uint8)
for t, sizes in (
    ("uchar", (2, 3, 4, 8, 16)),
    ("ushort", (2, 4)),
    ("uint", (2, 4)),
    ("ulong", (2,)),
):
    dtype = np.dtype({"uchar": "u1", "ushort": "u2", "uint": "u4", "ulong": "u8"}[t])
    for n in sizes:
        bytes_ = n * dtype.itemsize
        for attr in attrs:
            steps = ", ".join(str(17 * k) for k in range(n))
            store = (
                f"vstore{n}(v, 0, (SPACE T *)(p))"
                if t == "uchar"
                else "*(SPACE U *)(p) = v"
            )
            text = SRC % dict(
                store=store, t=t, n=n, attr=attr, raw=f"{t}{n}", rawt=t, steps=steps
            )
            program = cl.Program(ctx, text.replace(f"as_{t}{n}", "")).build()
            kernels = {
                name: cl.Kernel(program, name)
                for name in ("to_global", "to_either", "to_local", "to_private")
            }
            for count, group in ((128, 32), (35, 7), (17, 17)):
                i = np.arange(count, dtype=np.uint64)[:, None]
                value = (i * 41 + 7) * np.uint64(0x9D3B5A17C4E6F381) + np.uint64(
                    17
                ) * np.arange(n, dtype=np.uint64)
                data = value.astype(dtype).view(np.uint8)
                for offset in (0, 1, 2, 3, 4, 7) if count > 100 else (0, 5):
                    for stride in (bytes_, bytes_ + 1, -bytes_, 2 * bytes_):
                        for mask, want in ((0, 0), (1, 1), (16, 16), (31, 31)):
                            first = offset + (count * -stride if stride < 0 else 0)
                            lanes = np.flatnonzero((np.arange(count) & mask) == want)
                            where = (first + lanes * stride)[:, None] + np.arange(
                                bytes_
                            )
                            for name, kernel in kernels.items():
                                expected = [start.copy(), start.copy()]
                                other = name == "to_either"
                                second = (
                                    (lanes & 4) == 0
                                    if other
                                    else np.zeros(len(lanes), bool)
                                )
                                expected[0][where[~second]] = data[lanes[~second]]
                                expected[1][where[second]] = data[lanes[second]]
                                buffers = [
                                    cl.Buffer(ctx, flags.COPY_HOST_PTR, hostbuf=start)
                                    for _ in range(1 + other)
                                ]
                                args = [buffers[0]] + [
                                    np.int32(v) for v in (first, stride, mask, want)
                                ]
                                if name == "to_local":
                                    args.append(cl.LocalMemory(group * (bytes_ + 8)))
                                kernel(q, (count,), (group,), *args, *buffers[1:])
                                checks += 1
                                for buffer, right in zip(buffers, expected):
                                    got = np.empty_like(start)
                                    cl.enqueue_copy(q, got, buffer)
                                    if (got != right).any():
                                        bad += 1
                                        if bad < 10:
                                            at = np.flatnonzero(got != right)
                                            print(
                                                f"{t}{n} {name} {attr[-4:]} n {count}/{group} offset {offset} stride {stride} mask {mask}={want}: {len(at)} bytes wrong, first at {at[0]}"
                                            )
print(f"{checks} checks, {bad} bad")
sys.exit(bad != 0)

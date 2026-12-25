"""Speed of single operations and of the automatic work-group size, to compare two builds of beignet.

    python speed.py [HD]     prints one JSON object: speed and a checksum of the results
The checksums of two builds must be equal. Needs pyopencl and numpy, takes about 20 seconds.
"""
import json, os, sys, time, zlib
os.environ.setdefault("PYOPENCL_NO_CACHE", "1")
import numpy as np, pyopencl as cl

dev = next(d for p in cl.get_platforms() for d in p.get_devices() if (sys.argv[1:] or ["HD"])[0] in d.name)
ctx = cl.Context([dev]); q = cl.CommandQueue(ctx); out = {"driver": dev.version.strip()}


def best(k, size, local, n=6):
    k(q, size, local, *k.args); q.finish(); t = []
    for _ in range(n): s = time.perf_counter(); k(q, size, local, *k.args); q.finish(); t.append(time.perf_counter() - s)
    return min(t)


# name: type, operations per step, step. x and y change in every step, so nothing can be left out.
OPS = {
    "ulong / ulong": ("ulong", 1, 1, "x = (x | 0x8000000000000000UL) / ((y >> (x & 31)) | 1) + k; y += x ^ i;"),
    "long / long": ("long", 1, 1, "x = (x ^ k) / ((y >> (x & 31)) | 1) + k * 3; y += x ^ i;"),
    "uint * uint -> ulong": ("ulong", 1, 16, "x = (ulong)(uint)x * (uint)(x >> 32) + k;"),
    "ulong * ulong": ("ulong", 1, 16, "x = x * (x + k);"),
    "ulong shift by a constant": ("ulong", 3, 8, "x ^= x << 13; x ^= x >> 7; x ^= x << 17;"),
    "ulong add, subtract": ("ulong", 2, 16, "x += y; y = x - (y ^ k);"),
    "rotate(uint, uint)": ("uint", 2, 8, "x += y; y ^= rotate(x, (T)13); y += rotate(x, y);"),
}
n = 1 << 17
for name, (t, ops, rep, step) in OPS.items():
    src = "kernel void f(global T *o, T k) { T x = (T)get_global_id(0) * k + 1, y = x ^ (k << 3); for (int i = 0; i < 64; i++) { %s } o[get_global_id(0)] = x ^ y; }" % (step * rep)
    k = cl.Program(ctx, src.replace("T ", t + " ").replace("(T)", f"({t})")).build().f
    dt = np.dtype({"ulong": "u8", "long": "i8", "uint": "u4"}[t]); o = cl.Buffer(ctx, 0, n * 8)
    k.args = (o, dt.type(0x9E3779B1 if t == "uint" else 0x1234567890ABCDEF)); s = best(k, (n,), (64,))
    r = np.empty(n, dt); cl.enqueue_copy(q, r, o); out[name] = [n * 64 * rep * ops / s / 1e9, zlib.crc32(r)]

k = cl.Program(ctx, """kernel void f(global float *o) { size_t i = get_global_id(0) + get_global_id(1) * get_global_size(0); float x = i * 1e-6f, s = 0;
  for (int j = 0; j < 200; j++) s += sin(x + j); o[i] = s; }""").build().f
for size in ((262144,), (100000,), (100003,), (1021, 257), (640, 480), (1366, 768)):
    n = int(np.prod(size)); o = cl.Buffer(ctx, 0, 4 * n); k.args = (o,); s = best(k, size, None, 4)
    r = np.empty(n, "f4"); cl.enqueue_copy(q, r, o); out["sin, " + " x ".join(f"{v:,}" for v in size) + " items"] = [n * 200 / s / 1e9, zlib.crc32(r)]
print(json.dumps(out))

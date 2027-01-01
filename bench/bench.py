"""OpenCL math test: speed and correctness of every OpenCL device, compared with NumPy.

    python bench.py          all devices
    python bench.py HD       only devices with HD in the name
Needs pyopencl and numpy. Times include waiting for the result, but not the compilation.
"""
import re, sys, time
import numpy as np, pyopencl as cl

SRC = """
#define M(a) a = a * b + c;
#define M8(a) M(a) M(a) M(a) M(a) M(a) M(a) M(a) M(a)
__kernel void flops(__global float *o, float s) {
  float4 a = (float4)(s, s + 1, s + 2, s + 3) + (float)get_global_id(0) * 1e-6f, b = 0.999f, c = 0.001f;
  M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a) M8(a)
  o[get_global_id(0)] = a.x + a.y + a.z + a.w; }
__kernel void saxpy(__global float *y, __global const float *x, float a) { size_t i = get_global_id(0); y[i] = a * x[i] + y[i]; }
__kernel void trig(__global float *o, __global const float *x) { float v = x[get_global_id(0)];
  o[get_global_id(0)] = sin(v) * cos(v) + exp(-v) + sqrt(v) + log(v + 1.0f); }
__kernel void matmul(__global float *c, __global const float *a, __global const float *b, int n) {
  int i = get_global_id(0), j = get_global_id(1); float s = 0;
  for (int k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];
  c[i * n + j] = s; }
__kernel void nbody(__global float4 *f, __global const float4 *p, int n) {
  float4 me = p[get_global_id(0)]; float3 s = 0.0f;
  for (int j = 0; j < n; j++) { float3 d = p[j].xyz - me.xyz; float r = 1.0f / sqrt(dot(d, d) + 0.01f); s += d * (p[j].w * r * r * r); }
  f[get_global_id(0)] = (float4)(s, 0.0f); }
__kernel void mandel(__global int *o, int w, int m) {
  float x = get_global_id(0) * 3.0f / w - 2.0f, y = get_global_id(1) * 3.0f / w - 1.5f, a = 0, b = 0; int i = 0;
  for (; i < m && a * a + b * b < 4.0f; i++) { float t = a * a - b * b + x; b = 2 * a * b + y; a = t; }
  o[get_global_id(1) * w + get_global_id(0)] = i; }
__kernel void intmix(__global uint *o) { uint x = get_global_id(0);
  for (int i = 0; i < 256; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x *= 2654435761u; }
  o[get_global_id(0)] = x; }
"""
# The same kernels with double
DOUBLE = re.sub(r"(\d)f\b", r"\1", SRC).replace("float", "double")
F, rng = cl.mem_flags, np.random.default_rng(1)
wrong = []


def best(f, n=5):
    f(); t = []
    for _ in range(n):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return min(t)


def run(dev):
    ctx = cl.Context([dev]); q = cl.CommandQueue(ctx); s = time.perf_counter()
    p = cl.Program(ctx, SRC).build(); print(f"  compile              {time.perf_counter() - s:8.2f} s")
    K = {k.function_name: k for k in p.all_kernels()}
    rd = lambda a: cl.Buffer(ctx, F.READ_ONLY | F.COPY_HOST_PTR, hostbuf=a)
    def job(name, shape, out, *args):
        def f(): K[name](q, shape, None, out, *args); q.finish()
        return best(f)
    def get(buf, like): r = np.empty_like(like); cl.enqueue_copy(q, r, buf); return r
    def show(name, value, unit, err, limit):
        print(f"  {name:20} {value:8.1f} {unit:12} {'correct' if err <= limit else 'WRONG'} (largest error {err:.1e})")
        if not err <= limit: wrong.append(name)
    n = 1 << 20; o = cl.Buffer(ctx, F.READ_WRITE, 4 * n); t = job("flops", (n,), o, np.float32(1))
    a = (np.arange(4)[None] + 1 + np.arange(n)[:, None] * 1e-6).astype("f8")
    for _ in range(128): a = a * np.float32(.999).astype("f8") + np.float32(.001).astype("f8")
    r = get(o, np.empty(n, "f4")); show("pure float math", n * 128 * 8 / t / 1e9, "GFLOPS", np.max(abs(r - a.sum(1)) / a.sum(1)), 1e-4)
    n = 1 << 24; x, y = rng.random((2, n), "f4"); bx, by = rd(x), cl.Buffer(ctx, F.READ_WRITE | F.COPY_HOST_PTR, hostbuf=y)
    t = job("saxpy", (n,), by, bx, np.float32(.5)); show("a*x+y, memory bound", 12 * n / t / 1e9, "GB/s", np.max(abs(get(by, y) - (y + 6 * .5 * x))), 1e-5)
    n = 1 << 22; x = rng.random(n, "f4") * 10; o = cl.Buffer(ctx, F.READ_WRITE, 4 * n); t = job("trig", (n,), o, rd(x)); d = x.astype("f8")
    show("sin cos exp log sqrt", n / t / 1e6, "M values/s", np.max(abs(get(o, x) - (np.sin(d) * np.cos(d) + np.exp(-d) + np.sqrt(d) + np.log(d + 1)))), 5e-6)
    n = 512; a, b = rng.random((2, n, n), "f4"); o = cl.Buffer(ctx, F.READ_WRITE, 4 * n * n); t = job("matmul", (n, n), o, rd(a), rd(b), np.int32(n))
    show("matrix 512x512", 2 * n ** 3 / t / 1e9, "GFLOPS", np.max(abs(get(o, a) / (a.astype("f8") @ b) - 1)), 1e-4)
    n = 8192; a = rng.random((n, 4), "f4"); o = cl.Buffer(ctx, F.READ_WRITE, 16 * n); t = job("nbody", (n,), o, rd(a), np.int32(n)); r = get(o, a)[:64, :3]
    d = a[None, :, :3].astype("f8") - a[:64, None, :3]; w = (d * (a[None, :, 3:] * ((d ** 2).sum(2, keepdims=True) + .01) ** -1.5)).sum(1)
    show("n-body, 8192 points", n * n / t / 1e6, "M pairs/s", np.max(abs(r - w)) / np.max(abs(w)), 1e-4)
    w = 1024; o = cl.Buffer(ctx, F.READ_WRITE, 4 * w * w); t = job("mandel", (w, w), o, np.int32(w), np.int32(256)); r = get(o, np.empty(w * w, "i4"))
    print(f"  Mandelbrot 1024x1024 {t * 1e3:8.1f} ms           sum {int(r.sum())}")
    n = 1 << 20; o = cl.Buffer(ctx, F.READ_WRITE, 4 * n); t = job("intmix", (n,), o); x = np.arange(n, dtype="u4")
    for _ in range(256): x ^= x << np.uint32(13); x ^= x >> np.uint32(17); x ^= x << np.uint32(5); x *= np.uint32(2654435761)
    show("integer math", n * 256 * 7 / t / 1e9, "G ops/s", float(np.sum(get(o, x) != x)), 0)
    if "cl_khr_fp64" not in dev.extensions: return
    K.update((k.function_name, k) for k in cl.Program(ctx, DOUBLE).build().all_kernels())
    n = 1 << 18; o = cl.Buffer(ctx, F.READ_WRITE, 8 * n); t = job("flops", (n,), o, np.float64(1)); a = np.arange(4)[None] + 1 + np.arange(n)[:, None] * 1e-6
    for _ in range(128): a = a * .999 + .001
    show("double: pure math", n * 128 * 8 / t / 1e9, "GFLOPS", np.max(abs(get(o, a[:, 0]) / a.sum(1) - 1)), 1e-13)
    n = 1 << 20; x = rng.random(n) * 10; o = cl.Buffer(ctx, F.READ_WRITE, 8 * n); t = job("trig", (n,), o, rd(x))
    show("  sin cos exp log sqrt", n / t / 1e6, "M values/s", np.max(abs(get(o, x) - (np.sin(x) * np.cos(x) + np.exp(-x) + np.sqrt(x) + np.log(x + 1)))), 1e-14)
    n = 8192; a = rng.random((n, 4)); o = cl.Buffer(ctx, F.READ_WRITE, 32 * n); t = job("nbody", (n,), o, rd(a), np.int32(n)); r = get(o, a)[:64, :3]
    d = a[None, :, :3] - a[:64, None, :3]; w = (d * (a[None, :, 3:] * ((d ** 2).sum(2, keepdims=True) + .01) ** -1.5)).sum(1)
    show("  n-body, 8192 points", n * n / t / 1e6, "M pairs/s", np.max(abs(r - w)) / np.max(abs(w)), 1e-13)


found = False
for plat in cl.get_platforms():
    for dev in plat.get_devices():
        if len(sys.argv) < 2 or sys.argv[1] in dev.name:
            found = True
            print(f"{dev.name} | {plat.name} | {dev.version.strip()} | {dev.max_compute_units} units, {dev.max_clock_frequency} MHz, "
                  f"{dev.global_mem_size >> 20} MB, double: {'yes' if 'fp64' in dev.extensions else 'no'}")
            run(dev)
sys.exit(bool(wrong) if found else "no such device")

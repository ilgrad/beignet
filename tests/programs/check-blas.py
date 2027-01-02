"""Matrices and vectors with clBLAS on the GPU against NumPy: check-blas.py libclBLAS.so [--speed]

NumPy calculates the reference with double, for double with long double. The allowed error grows with the number of additions per element.
With --speed it measures instead: GFLOPS on the processor (the BLAS of NumPy or SciPy, all threads) and on the GPU."""
import ctypes, itertools, statistics, sys, time
from ctypes import byref, c_double, c_float, c_size_t, c_uint32, c_void_p

import numpy as np
import pyopencl as cl

context = cl.Context([cl.get_platforms()[0].get_devices()[0]])
queue = cl.CommandQueue(context)
lib = ctypes.CDLL(sys.argv[1])
if lib.clblasSetup(): sys.exit("clblasSetup failed")
r = np.random.default_rng(1)
REAL = {"s": ("f4", c_float, "f8"), "d": ("f8", c_double, "g")}
ROWS, LOWER, LEFT, NON_UNIT = 0, 1, 0, 1


def buffer(x): return cl.Buffer(context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=x)


def call(name, *values):
    """Sizes are int, buffers also stand for their offset 0, everything else has its C type already"""
    arguments = []
    for v in values:
        if isinstance(v, cl.Buffer): arguments += [c_void_p(v.int_ptr), c_size_t(0)]
        else: arguments.append(c_size_t(v) if isinstance(v, int) else v)
    event = c_void_p()
    status = getattr(lib, "clblas" + name)(*arguments, c_uint32(1), byref(c_void_p(queue.int_ptr)), c_uint32(0), None, byref(event))
    if status: raise RuntimeError(f"{name} returned {status}")
    cl.Event.from_int_ptr(event.value, retain=False)


def choice(value): return ctypes.c_int(value)


def result(b, like):
    out = np.empty_like(like)
    cl.enqueue_copy(queue, out, b)
    return out


def random(kind, *shape): return (r.random(shape) * 2 - 1).astype(REAL[kind][0])


def triangle(kind, n):
    a = np.tril(random(kind, n, n)) / n
    a[np.diag_indices(n)] = 1 + r.random(n)
    return a


def gemm(kind, m, n, k, turn_a=0, turn_b=0):
    real, c, wide = REAL[kind]
    a, b, y = random(kind, *((k, m) if turn_a else (m, k))), random(kind, *((n, k) if turn_b else (k, n))), random(kind, m, n)
    by = buffer(y)
    run = lambda ba=buffer(a), bb=buffer(b): call(kind.upper() + "gemm", choice(ROWS), choice(turn_a), choice(turn_b), m, n, k, c(1.5), ba, a.shape[1], bb, b.shape[1], c(-0.5), by, n)
    left, right = (a.T if turn_a else a), (b.T if turn_b else b)
    return run, lambda: (result(by, y), 1.5 * (left.astype(wide) @ right.astype(wide)) - y.astype(wide) / 2), lambda: left @ right, 2 * m * n * k, k


def gemv(kind, m, n, turn=0):
    real, c, wide = REAL[kind]
    a, x, y = random(kind, m, n), random(kind, m if turn else n), random(kind, n if turn else m)
    by = buffer(y)
    run = lambda ba=buffer(a), bx=buffer(x): call(kind.upper() + "gemv", choice(ROWS), choice(turn), m, n, c(2), ba, n, bx, choice(1), c(1), by, choice(1))
    turned = a.T if turn else a
    return run, lambda: (result(by, y), 2 * (turned.astype(wide) @ x.astype(wide)) + y.astype(wide)), lambda: turned @ x, 2 * m * n, m if turn else n


def syrk(kind, n, k):
    real, c, wide = REAL[kind]
    a, y = random(kind, n, k), random(kind, n, n)
    by = buffer(y)
    run = lambda ba=buffer(a): call(kind.upper() + "syrk", choice(ROWS), choice(LOWER), choice(0), n, k, c(1), ba, k, c(0), by, n)
    low = np.tril(np.ones((n, n), bool))
    return run, lambda: (result(by, y), np.where(low, a.astype(wide) @ a.T.astype(wide), y)), lambda: a @ a.T, n * (n + 1) * k, k


def trsm(kind, n, k):
    real, c, wide = REAL[kind]
    a, x = triangle(kind, n), random(kind, n, k)
    bb = buffer((a.astype(wide) @ x.astype(wide)).astype(real))
    run = lambda ba=buffer(a): call(kind.upper() + "trsm", choice(ROWS), choice(LEFT), choice(LOWER), choice(0), choice(NON_UNIT), n, k, c(1), ba, n, bb, k)
    return run, lambda: (result(bb, x), x.astype(wide)), None, n * n * k, 4 * n


def axpy(kind, n):
    real, c, wide = REAL[kind]
    x, y = random(kind, n), random(kind, n)
    by = buffer(y)
    run = lambda bx=buffer(x): call(kind.upper() + "axpy", n, c(0.75), bx, choice(1), by, choice(1))
    return run, lambda: (result(by, y), 0.75 * x.astype(wide) + y.astype(wide)), lambda: 0.75 * x + y, 2 * n, 1


if "--speed" in sys.argv:
    for name, (run, _, on_cpu, flops, _) in (("`sgemm`, 1024 x 1024", gemm("s", 1024, 1024, 1024)), ("`sgemm`, 2048 x 2048", gemm("s", 2048, 2048, 2048)), ("`dgemm`, 1024 x 1024", gemm("d", 1024, 1024, 1024)),
                                             ("`ssyrk`, 1024 x 1024", syrk("s", 1024, 1024)), ("`sgemv`, 4096 x 4096", gemv("s", 4096, 4096)), ("`saxpy`, 16 million numbers", axpy("s", 1 << 24))):
        calls, rates = [1, 1], [[], []]
        for number in range(7):
            for gpu in (0, 1) if number % 2 else (1, 0):
                start = time.perf_counter()
                for i in range(calls[gpu]):
                    run() if gpu else on_cpu()
                    if gpu and i % 2: queue.finish()
                queue.finish()
                one = (time.perf_counter() - start) / calls[gpu]
                if number < 2: calls[gpu] = min(max(int(0.5 / one), 1), 200)
                else: rates[gpu].append(flops / one / 1e9)
        cpu, gpu = map(statistics.median, rates)
        print(f"| {name} | {cpu:.1f} | {gpu:.1f} | {gpu / cpu:.1f} |", flush=True)
    sys.exit()

bad = tested = 0
cases = [(f"gemm {m}x{n}x{k} {ta}{tb}", gemm, (m, n, k, ta, tb)) for (m, n, k), ta, tb in itertools.product(((1, 1, 1), (7, 5, 3), (32, 32, 32), (64, 100, 37), (129, 130, 131), (256, 256, 256), (500, 30, 700)), (0, 1), (0, 1))]
cases += [(f"gemv {m}x{n} {t}", gemv, (m, n, t)) for m, n in ((1, 1), (17, 9), (64, 64), (333, 1000), (1024, 768)) for t in (0, 1)]
cases += [(f"syrk {n}x{k}", syrk, (n, k)) for n, k in ((5, 3), (64, 64), (200, 77), (384, 384))]
cases += [(f"trsm {n}x{k}", trsm, (n, k)) for n, k in ((4, 4), (32, 64), (150, 33), (256, 256))]
cases += [(f"axpy {n}", axpy, (n,)) for n in (1, 15, 1000, 100003)]
for kind in "sd" if "cl_khr_fp64" in context.devices[0].extensions else "s":
    for name, make, sizes in cases:
        try:
            run, compare, _, _, additions = make(kind, *sizes)
            run()
            got, want = compare()
            error = float(np.abs(got - want).max())
            # the numbers are below 1, so the sums are below `additions`
            ok, allowed = None, float(np.finfo(got.dtype).eps) * 4 * (additions + 2)
            ok = error <= allowed
            text = f"error {error:.1e}, allowed {allowed:.1e}"
        except (RuntimeError, cl.Error) as e: ok, text = False, str(e)[:200]
        tested, bad = tested + 1, bad + (not ok)
        print(f"{kind}{name:24} {'ok ' if ok else 'BAD'} {text}", flush=True)
print(f"{tested} results, {bad} bad")
sys.exit(bad > 0)

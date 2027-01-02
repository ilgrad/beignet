"""Fourier transforms of VkFFT on the GPU against NumPy.

Needs pyvkfft (its build needs the OpenCL headers) and pyopencl. NumPy calculates the reference with double, for double with long double.
The allowed error grows with the logarithm of the size, as that of every fast Fourier transform does.
With --speed it measures instead: GFLOPS (5 n log2 n per complex transform) on the processor (FFTW, all threads) and on the GPU."""
import ctypes, statistics, sys, time

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from pyvkfft.opencl import VkFFTApp

context = cl.Context([cl.get_platforms()[0].get_devices()[0]])
queue = cl.CommandQueue(context)
r = np.random.default_rng(1)
BELOW = {"c8": "c16", "c16": "G"}


def data(shape, kind):
    return (r.random(shape) - 0.5 + 1j * (r.random(shape) - 0.5)).astype(kind)


def app(shape, kind, axes):
    # the array and the application have to live as long as the transform runs
    a = cla.to_device(queue, data(shape, kind))
    return a, VkFFTApp(shape, np.dtype(kind), queue, ndim=axes, inplace=True)


def fftw(b, axes):
    """In place, measured plan. FFTW_MEASURE overwrites the array"""
    name = "fftwf" if b.dtype == "c8" else "fftw"
    threads, lib = (ctypes.CDLL(f"lib{name.replace('fftw', 'fftw3')}{more}.so.3", ctypes.RTLD_GLOBAL) for more in ("_threads", ""))
    getattr(threads, f"{name}_init_threads")()
    getattr(threads, f"{name}_plan_with_nthreads")(4)
    make = getattr(lib, f"{name}_plan_many_dft")
    make.restype, at, size = ctypes.c_void_p, b.ctypes.data_as(ctypes.c_void_p), (ctypes.c_int * axes)(*b.shape[-axes:])
    points = int(np.prod(size))
    plan = ctypes.c_void_p(make(axes, size, b.size // points, at, None, 1, points, at, None, 1, points, -1, 0))
    return lambda: getattr(lib, f"{name}_execute")(plan)


SIZES = [((n,), 1) for n in (*(2**k for k in range(3, 21)), 30, 210, 1000, 1001, 2187, 3125, 2401, 14641, 28561, 17, 97, 1009, 10007, 30030, 65537, 100000)]
SIZES += [((7, n), 1) for n in (64, 360, 1024, 4096)] + [((a, b), 2) for a, b in ((8, 8), (64, 64), (100, 60), (256, 512), (1024, 1024), (480, 640), (37, 41))]
SIZES += [((a, b, c), 3) for a, b, c in ((8, 8, 8), (32, 32, 32), (64, 64, 64), (12, 18, 30), (128, 128, 128))]

if "--speed" in sys.argv:
    for name, shape, axes, kind in (("1024 points, 1024 times", (1024, 1024), 1, "c8"), ("65,536 points, 16 times", (16, 65536), 1, "c8"), ("1,048,576 points", (1 << 20,), 1, "c8"),
                                    ("1024 x 1024", (1024, 1024), 2, "c8"), ("2048 x 2048", (2048, 2048), 2, "c8"), ("128 x 128 x 128", (128, 128, 128), 3, "c8"),
                                    ("1024 x 1024, `double`", (1024, 1024), 2, "c16")):
        a, plan = app(shape, kind, axes)
        b = np.empty(int(np.prod(shape)) * np.dtype(kind).itemsize + 64, "u1")
        b = b[-b.ctypes.data % 64:][:b.size - 64].view(kind).reshape(shape)
        transform = fftw(b, axes)
        b[:] = data(shape, kind)
        n = float(np.prod(shape))
        flops, calls, rates = 5 * n * np.log2(np.prod(shape[-axes:])), [1, 1], [[], []]
        for number in range(7):
            for gpu in (0, 1) if number % 2 else (1, 0):
                start = time.perf_counter()
                for i in range(calls[gpu]):
                    # forward and back in turns, so that the numbers stay small
                    if gpu:
                        (plan.ifft if i % 2 else plan.fft)(a)
                        if i % 8 == 7: queue.finish()
                    else: transform()
                queue.finish()
                one = (time.perf_counter() - start) / calls[gpu]
                if number < 2: calls[gpu] = min(max(int(0.4 / one), 1), 400) // 2 * 2 or 2
                else: rates[gpu].append(flops / one / 1e9)
                if not gpu: b[:] = data(shape, kind)
        cpu, gpu = map(statistics.median, rates)
        print(f"| {name} | {cpu:.1f} | {gpu:.1f} | {gpu / cpu:.1f} |", flush=True)
    sys.exit()

bad = tested = 0
for kind in ("c8", "c16"):
    for shape, axes in SIZES:
        a, plan = app(shape, kind, axes)
        x = a.get()
        plan.fft(a)
        queue.finish()
        there = a.get()
        plan.ifft(a)
        queue.finish()
        back = a.get()
        want = np.fft.fftn(x.astype(BELOW[kind]), axes=tuple(range(-axes, 0)))
        scale = np.sqrt((np.abs(want) ** 2).mean())
        error, error2 = float(np.sqrt((np.abs(there - want) ** 2).mean()) / scale), float(np.sqrt((np.abs(back - x) ** 2).mean() / (np.abs(x) ** 2).mean()))
        points = int(np.prod(shape[-axes:]))
        allowed = np.finfo(x.real.dtype).eps * np.log2(points) * 2
        ok = max(error, error2) <= allowed
        tested, bad = tested + 1, bad + (not ok)
        print(f"{'x'.join(map(str, shape)):14} {axes}D {kind:4} {'ok ' if ok else 'BAD'} error {error:.1e}, there and back {error2:.1e}, allowed {allowed:.1e}", flush=True)
print(f"{tested} transforms, {bad} bad")
sys.exit(bad > 0)

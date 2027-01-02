"""Image processing and tomography with silx on the GPU against SciPy and NumPy.

Needs silx, scipy, pyopencl and mako. Most results have to agree with a calculation on the processor. The features (SIFT) of a picture and of its moved
copy have to lie on the same places. With --speed it measures instead: milliseconds on the processor and on the GPU. For the processor, the
median filter of silx is in C++, and everything else is the same OpenCL code with PoCL, its driver is the second platform."""
import statistics, sys, time, warnings

import numpy as np
import pyopencl as cl
from scipy import ndimage, sparse

warnings.simplefilter("ignore")
from silx.opencl.backprojection import Backprojection
from silx.opencl.convolution import Convolution
from silx.opencl.medfilt import MedianFilter2D
from silx.opencl.projection import Projection
from silx.opencl.sift import LinearAlign, MatchPlan, SiftPlan
from silx.opencl.sparse import CSR
from silx.opencl.statistics import Statistics
from silx.math.medianfilter import medfilt2d

contexts = [cl.Context(p.get_devices()[:1]) for p in cl.get_platforms()]
GPU = contexts[0]
r = np.random.default_rng(1)
GAUSS = np.exp(-np.linspace(-2, 2, 15, dtype="f4") ** 2)
GAUSS /= GAUSS.sum()


def picture(height, width):
    """Soft spots of many sizes, 0 to 255"""
    image = np.zeros((height, width))
    for size in (2, 4, 8, 16, 32):
        image += ndimage.gaussian_filter(r.normal(size=(height, width)), size, mode="wrap") * size
    image -= image.min()
    return (image * 255 / image.max()).astype("f4")


def phantom(size):
    """Ellipses, as in the pictures that test tomography"""
    y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    image = np.zeros((size, size), "f4")
    for value, a, b, u, v in ((1, 0.69, 0.9, 0, 0), (-0.8, 0.66, 0.87, 0, -0.02), (-0.2, 0.11, 0.31, 0.22, 0), (-0.2, 0.16, 0.41, -0.22, 0), (0.1, 0.21, 0.25, 0, 0.35)):
        image[((x - u) / a) ** 2 + ((y - v) / b) ** 2 <= 1] += value
    return image


if "--speed" in sys.argv:
    image, big = picture(2048, 2048), phantom(1024)
    small = image[:1024, :1024].copy()
    sinogram = Projection(big.shape, 720, ctx=GPU)(big)
    points = None

    def match(c):
        plan, first = MatchPlan(ctx=c), SiftPlan(template=small, ctx=GPU).keypoints(small)
        return lambda: plan.match(first, first)

    for name, make in {
        "Gaussian blur of 2048 x 2048": lambda c: (lambda p: lambda: p(image))(Convolution(image.shape, GAUSS, ctx=c)),
        "Median 5 x 5 of 2048 x 2048": lambda c: (lambda p: lambda: p.medfilt2d(image))(MedianFilter2D(image.shape, (5, 5), ctx=c)) if c == GPU else lambda: medfilt2d(image, 5),
        "SIFT features of 1024 x 1024": lambda c: (lambda p: lambda: p.keypoints(small))(SiftPlan(template=small, ctx=c)),
        "Matching the features": match,
        "Tomography: projection, 720 angles": lambda c: (lambda p: lambda: p(big))(Projection(big.shape, 720, ctx=c)),
        "Tomography: filtered back projection": lambda c: (lambda p: lambda: p.filtered_backprojection(sinogram))(Backprojection(sinogram.shape, ctx=c)),
        "Statistics of 2048 x 2048": lambda c: (lambda p: lambda: p(image))(Statistics(template=image, ctx=c)),
    }.items():
        calls, times = [make(contexts[1]), make(GPU)], [[], []]
        for number in range(7):
            for gpu in (0, 1) if number % 2 else (1, 0):
                start, count = time.perf_counter(), 0
                while time.perf_counter() - start < (0.3 if number > 1 else 0.05) or count < 2:
                    calls[gpu]()
                    count += 1
                if number > 1: times[gpu].append((time.perf_counter() - start) / count * 1e3)
        cpu, gpu = map(statistics.median, times)
        print(f"| {name} | {cpu:.1f} | {gpu:.1f} | {cpu / gpu:.1f} |", flush=True)
    sys.exit()

bad = tested = 0


def check(name, got, want, allowed):
    """The largest difference in parts of the largest number"""
    global bad, tested
    got, want = np.asarray(got, "f8"), np.asarray(want, "f8")
    error = float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))
    ok = error <= allowed
    tested, bad = tested + 1, bad + (not ok)
    print(f"{name:42} {'ok ' if ok else 'BAD'} error {error:.1e}, allowed {allowed:.0e}", flush=True)


for shape in ((64, 64), (301, 517), (480, 640)):
    image = picture(*shape)
    size = "x".join(map(str, shape))
    for window in ((3, 3), (5, 5), (7, 3), (9, 9))[: 4 if shape[0] < 400 else 3]:  # the last one takes about a second
        check(f"median {window} {size}", MedianFilter2D(shape, window, ctx=GPU).medfilt2d(image), ndimage.median_filter(image, window, mode="nearest"), 0)
    for mode, name in (("periodic", "wrap"), ("reflect", "reflect"), ("nearest", "nearest")):
        two = np.outer(GAUSS[:9], GAUSS[3:12]).astype("f4")
        check(f"convolution 9x9 {mode} {size}", Convolution(shape, two, mode=mode, ctx=GPU)(image), ndimage.convolve(image.astype("f8"), two, mode=name), 1e-6)
        want = ndimage.convolve1d(ndimage.convolve1d(image.astype("f8"), GAUSS, 0, mode=name), GAUSS, 1, mode=name)
        check(f"separable convolution {mode} {size}", Convolution(shape, GAUSS, mode=mode, ctx=GPU)(image), want, 1e-6)
    result = Statistics(template=image, ctx=GPU)(image)
    wide = image.astype("f8")
    for name, want in (("min", wide.min()), ("max", wide.max()), ("mean", wide.mean()), ("std", wide.std(ddof=1))): check(f"{name} {size}", getattr(result, name), want, 1e-6)
    holes = np.where(r.random(shape) < 0.1, image, 0).astype("f4")
    plan, want = CSR(shape, max_nnz=int((holes != 0).sum()), ctx=GPU), sparse.csr_matrix(holes)
    data, indices, rows = plan.sparsify(holes)
    for name, a, b in (("numbers", data, want.data), ("columns", indices, want.indices), ("rows", rows, want.indptr)): check(f"sparse matrix, {name} {size}", a[: len(b)], b, 0)
    check(f"sparse matrix and back {size}", plan.densify(data, indices, rows), holes, 0)

volume = np.stack([picture(40, 50) for _ in range(30)])
want = volume.astype("f8")
for axis in range(3): want = ndimage.convolve1d(want, GAUSS, axis, mode="reflect")
check("separable convolution of a volume", Convolution(volume.shape, GAUSS, mode="reflect", ctx=GPU)(volume), want, 1e-6)

# tomography: NumPy adds up the lines of the sinogram with linear interpolation
size, angles = 256, 360
image = phantom(size)
theta = np.linspace(0, np.pi, angles, endpoint=False)
sinogram = Projection(image.shape, angles, ctx=GPU)(image)
check("projection keeps the sum of the picture", sinogram.sum(1), np.full(angles, image.sum()), 1e-2)
plan = Backprojection(sinogram.shape, angles=theta, ctx=GPU)
line, middle = np.arange(size), (size - 1) / 2
want = np.zeros((size, size))
for angle, row in zip(theta, sinogram.astype("f8")):
    place = middle + (line - middle)[None, :] * np.cos(angle) - (line - middle)[:, None] * np.sin(angle)
    want += np.interp(place, line, row, 0, 0)
inside = np.hypot(*np.meshgrid(line - middle, line - middle)) < middle - 2
# the sampler interpolates with 8 bits of the distance
check("back projection", plan.backprojection(sinogram)[inside], want[inside], 1e-4)
check("filtered back projection shows the picture", ndimage.gaussian_filter(plan.filtered_backprojection(sinogram), 3)[inside], ndimage.gaussian_filter(image, 3)[inside], 5e-2)

# features: the second picture is the first one, moved by 12 and 31 pixels
wide = picture(700, 900)
one, two = wide[40:640, 50:850].copy(), wide[52:652, 81:881].copy()
plan = SiftPlan(template=one, ctx=GPU)
first, second = plan.keypoints(one), plan.keypoints(two)
pairs = MatchPlan(ctx=GPU).match(first, second)
move = np.stack([pairs[:, 0].y - pairs[:, 1].y, pairs[:, 0].x - pairs[:, 1].x], 1)
right = np.abs(move - (12, 31)).max(1) < 0.5
ok = len(pairs) > 0.5 * min(len(first), len(second)) and right.mean() > 0.97
tested, bad = tested + 1, bad + (not ok)
print(f"SIFT {'ok ' if ok else 'BAD'} {len(first)} and {len(second)} features, {len(pairs)} pairs, {right.mean():.1%} at the right place")
aligned = LinearAlign(one, ctx=GPU).align(two, shift_only=True)
check("aligned picture", aligned[40:-40, 40:-40], one[40:-40, 40:-40], 2e-2)
print(f"{tested} checks, {bad} bad")
sys.exit(bad > 0)

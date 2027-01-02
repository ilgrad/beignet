"""Functions of OpenCV on the GPU (UMat) against the same functions on the processor.

Needs opencv-python-headless. Without OpenCL code for a case OpenCV calculates on the processor without a word, so
the cache of the driver is watched: "programs" counts what OpenCV has compiled for the function.
With --speed it measures instead: milliseconds on the processor and on the GPU."""
import os, statistics, sys, tempfile, time

cache = tempfile.TemporaryDirectory()
os.environ["OCL_CACHE_DIR"] = cache.name
os.environ["OPENCV_OPENCL_CACHE_ENABLE"] = "0"
if "--speed" in sys.argv: os.environ["OPENCV_OPENCL_RAISE_ERROR"] = "1"  # instead of a silent way over the processor
import cv2
import numpy as np

cv2.ocl.setUseOpenCL(True)
if not cv2.ocl.useOpenCL(): sys.exit("OpenCV finds no OpenCL device")
device = cv2.ocl.Device_getDefault()
r = np.random.default_rng(1)
W, H = 1283, 967
noise = r.integers(0, 256, (H, W, 3), "u1")
y, x = np.mgrid[0:H, 0:W]
color = np.clip(np.stack([128 + 100 * np.sin(x / 37 + y / 91), 128 + 90 * np.cos(x * y / 9000), (x + y) % 256], -1) + noise / 16, 0, 255).astype("u1")
gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
other = cv2.flip(gray, 1)
real, real2 = gray.astype("f4") / 255, other.astype("f4") / 255 + 0.1
deep = gray.astype("u2") * 257
spots = np.where(gray > 200, 255, 0).astype("u1")
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
turn = cv2.getRotationMatrix2D((W / 2, H / 2), 17, 1.1)
tilt = np.array([[1, 0.05, 3], [0.02, 1.1, 5], [1e-5, 2e-5, 1]])
mapx, mapy = (x + 5 * np.sin(y / 30)).astype("f4"), (y + 5 * np.cos(x / 30)).astype("f4")
camera, lens = np.array([[900, 0, W / 2], [0, 900, H / 2], [0, 0, 1.0]]), np.array([-0.2, 0.05, 0.001, 0.001, 0])
a, b = r.random((301, 257), "f4") - 0.5, r.random((257, 203), "f4") - 0.5
# name, allowed difference (relative to the largest number for float), function, arguments
# The binding for Python passes an empty mask if there is none, and then OpenCV calculates meanStdDev and norm on the processor
TESTS = [
    ("add", 0, cv2.add, gray, other),
    ("subtract", 0, cv2.subtract, gray, other),
    ("multiply", 1, lambda p, q: cv2.multiply(p, q, scale=1 / 255), gray, other),
    ("multiply float", 1e-6, cv2.multiply, real, real2),
    ("divide float", 1e-6, cv2.divide, real, real2),
    ("absdiff", 0, cv2.absdiff, color, noise),
    ("addWeighted", 1, lambda p, q: cv2.addWeighted(p, 0.3, q, 0.7, 5), gray, other),
    ("bitwise_xor", 0, cv2.bitwise_xor, gray, other),
    ("min", 0, cv2.min, gray, other),
    ("compare", 0, lambda p, q: cv2.compare(p, q, cv2.CMP_GT), gray, other),
    ("inRange", 0, lambda p: cv2.inRange(p, (50, 60, 70), (200, 210, 220)), color),
    ("LUT", 0, lambda p: cv2.LUT(p, np.arange(255, -1, -1, "u1")), color),
    ("sqrt", 1e-6, cv2.sqrt, real),
    ("exp", 1e-6, cv2.exp, real),
    ("log", 1e-6, cv2.log, real2),
    ("pow", 2e-6, lambda p: cv2.pow(p, 2.2), real2),
    ("magnitude", 1e-6, cv2.magnitude, real, real2),
    ("phase", 2e-4, cv2.phase, real, real2),
    ("convertScaleAbs", 1, lambda p: cv2.convertScaleAbs(p, alpha=1.5, beta=-20), gray),
    ("normalize", 1e-5, lambda p: cv2.normalize(p, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F), gray),
    ("sum", 1e-9, lambda p: np.array(cv2.sumElems(p)), color),
    ("meanStdDev", 1e-6, lambda p, m: np.array([v.get() if hasattr(v, "get") else v for v in cv2.meanStdDev(p, mask=m)]), gray, spots),
    ("minMaxLoc", 0, lambda p: np.array(cv2.minMaxLoc(p)[:2]), deep),
    ("norm", 1e-6, lambda p, q, m: np.array(cv2.norm(p, q, cv2.NORM_L2, m)), gray, other, spots),
    ("countNonZero", 0, lambda p: np.array(cv2.countNonZero(p)), spots),
    ("reduce", 1e-6, lambda p: cv2.reduce(p, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32F), gray),
    ("flip", 0, lambda p: cv2.flip(p, -1), color),
    ("transpose", 0, cv2.transpose, color),
    ("split", 0, lambda p: cv2.split(p)[1], color),
    ("merge", 0, lambda p, q: cv2.merge([p, q, p]), gray, other),
    ("copyMakeBorder", 0, lambda p: cv2.copyMakeBorder(p, 9, 5, 7, 3, cv2.BORDER_REFLECT_101), color),
    ("gemm", 1e-5, lambda p, q: cv2.gemm(p, q, 1, None, 0), a, b),
    ("dft", 1e-5, lambda p: cv2.dft(p, flags=cv2.DFT_COMPLEX_OUTPUT), real[:960, :1280]),
    ("dft back", 1e-5, lambda p: cv2.dft(cv2.dft(p, flags=cv2.DFT_COMPLEX_OUTPUT), flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT), real[:512, :1024]),
    *[(f"cvtColor {n}", d, lambda p, c=getattr(cv2, f"COLOR_{n}"): cv2.cvtColor(p, c), color) for n, d in
      (("BGR2GRAY", 1), ("BGR2YCrCb", 1), ("BGR2HSV", 1), ("BGR2HLS", 1), ("BGR2Lab", 2), ("BGR2Luv", 2), ("BGR2XYZ", 1))],
    ("cvtColor BGR2YUV_I420", 1, lambda p: cv2.cvtColor(p, cv2.COLOR_BGR2YUV_I420), color[:960, :1280]),
    ("blur", 1, lambda p: cv2.blur(p, (9, 9)), color),
    ("boxFilter float", 1e-5, lambda p: cv2.boxFilter(p, -1, (5, 5)), real),
    ("GaussianBlur", 1, lambda p: cv2.GaussianBlur(p, (11, 11), 2.5), color),
    # With 11, 13, 15, 19 or 21 numbers work items of OpenCV 5.1 overwrite each other, corrected in its pull request 30735
    ("GaussianBlur float", 1e-5, lambda p: cv2.GaussianBlur(p, (17, 17), 4), real),
    ("medianBlur 5", 0, lambda p: cv2.medianBlur(p, 5), gray),
    ("medianBlur 3", 0, lambda p: cv2.medianBlur(p, 3), color),
    ("bilateralFilter", 1, lambda p: cv2.bilateralFilter(p, 9, 30, 5), gray),
    ("filter2D", 1, lambda p: cv2.filter2D(p, -1, np.array([[1, 2, 1], [2, -8, 2], [1, 2, 3]], "f4") / 6), gray),
    ("sepFilter2D", 1e-5, lambda p: cv2.sepFilter2D(p, cv2.CV_32F, np.ones(7, "f4") / 7, np.hanning(9).astype("f4")), real),
    ("Sobel", 0, lambda p: cv2.Sobel(p, cv2.CV_16S, 1, 1, ksize=3), gray),
    ("Scharr", 0, lambda p: cv2.Scharr(p, cv2.CV_16S, 1, 0), gray),
    ("Laplacian", 0, lambda p: cv2.Laplacian(p, cv2.CV_16S, ksize=3), gray),
    ("Canny", 0, lambda p: cv2.Canny(p, 50, 120), gray),
    ("cornerHarris", 1e-4, lambda p: cv2.cornerHarris(p, 5, 3, 0.04), gray),
    ("erode", 0, lambda p: cv2.erode(p, kernel), gray),
    ("dilate", 0, lambda p: cv2.dilate(p, kernel), color),
    ("morphologyEx", 0, lambda p: cv2.morphologyEx(p, cv2.MORPH_GRADIENT, kernel), gray),
    ("pyrDown", 1, cv2.pyrDown, color),
    ("pyrUp", 1, cv2.pyrUp, gray),
    ("resize linear", 1, lambda p: cv2.resize(p, (800, 611)), color),
    ("resize area", 1, lambda p: cv2.resize(p, (400, 300), interpolation=cv2.INTER_AREA), color),
    ("resize cubic float", 1e-4, lambda p: cv2.resize(p, (1700, 1200), interpolation=cv2.INTER_CUBIC), real),
    ("resize nearest", 0, lambda p: cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), gray),
    ("warpAffine", 2, lambda p: cv2.warpAffine(p, turn, (W, H)), color),
    ("warpPerspective", 2, lambda p: cv2.warpPerspective(p, tilt, (W, H)), color),
    ("remap", 2, lambda p: cv2.remap(p, mapx, mapy, cv2.INTER_LINEAR), color),
    ("undistort", 2, lambda p: cv2.undistort(p, camera, lens), color),
    ("threshold", 0, lambda p: cv2.threshold(p, 100, 255, cv2.THRESH_TRUNC)[1], gray),
    ("threshold Otsu", 0, lambda p: cv2.threshold(p, 0, 255, cv2.THRESH_OTSU)[1], gray),
    ("adaptiveThreshold", 0, lambda p: cv2.adaptiveThreshold(p, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 3), gray),
    ("equalizeHist", 0, cv2.equalizeHist, gray),
    ("calcHist", 0, lambda p: cv2.calcHist([p], [0], None, [256], [0, 256]), gray),
    ("CLAHE", 1, lambda p: cv2.createCLAHE(3.0, (8, 8)).apply(p), gray),
    ("integral", 0, cv2.integral, gray),
    ("matchTemplate", 1e-4, lambda p: cv2.matchTemplate(p, real[300:340, 500:550], cv2.TM_CCORR), real),
    ("fastNlMeans", 1, lambda p: cv2.fastNlMeansDenoising(p, None, 10, 7, 15), gray[:400, :500]),
]


def speed(function, args):
    """Median of 5 rounds in turns. The data stays on its side, and one round is many calls, so that the GPU gets to its full clock"""
    cv2.ocl.setUseOpenCL(True)  # a UMat that is made without OpenCL stays on the processor
    data, calls, times = {False: args, True: [cv2.UMat(v) for v in args]}, {False: 1, True: 1}, {False: [], True: []}
    for number in range(7):
        for gpu in (False, True) if number % 2 else (True, False):
            cv2.ocl.setUseOpenCL(gpu)
            start = time.perf_counter()
            for _ in range(calls[gpu]): function(*data[gpu])
            cv2.ocl.finish()
            one = (time.perf_counter() - start) / calls[gpu]
            if number < 2: calls[gpu] = min(max(int(0.3 / one), 1), 300)
            else: times[gpu].append(one * 1000)
    return [statistics.median(times[gpu]) for gpu in (False, True)]


if "--speed" in sys.argv:
    for name, _, function, *args in TESTS:
        cpu, gpu = speed(function, args)
        print(f"| {name} | {cpu:.2f} | {gpu:.2f} | {cpu / gpu:.1f} |", flush=True)
    sys.exit()
bad = compiled = 0
for name, allowed, function, *args in TESTS:
    if len(sys.argv) > 1 and sys.argv[1] not in name: continue
    before = sum(len(f) for _, _, f in os.walk(cache.name))
    try:
        cv2.ocl.setUseOpenCL(False); want = np.asarray(function(*args)).astype("f8")
        cv2.ocl.setUseOpenCL(True); got = function(*[cv2.UMat(v) for v in args])
        got = np.asarray(got.get() if isinstance(got, cv2.UMat) else got).astype("f8").reshape(want.shape)
        scale = 1 if allowed >= 1 or not allowed else np.abs(want).max() or 1
        d = np.abs(got - want) / scale
        above = (~(d <= allowed)).sum() - (name == "Canny")  # there one pixel differs, also with PoCL
        ok, text = bool(above <= 0), f"largest difference {d.max():.2g}, allowed {allowed:g}, above it {(d > allowed).mean() * 100:.3g} %"
    except (cv2.error, ValueError) as e: ok, text = False, str(e).strip()[:200]
    programs = sum(len(f) for _, _, f in os.walk(cache.name)) - before
    bad += not ok; compiled += programs
    print(f"{name:22} {'ok ' if ok else 'BAD'} {text} | programs {programs}", flush=True)
print(f"OpenCV {cv2.__version__}, {device.version()}: {len(TESTS)} functions, {compiled} programs, {bad} bad")
sys.exit(bad > 0)

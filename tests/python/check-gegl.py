"""Operations of GEGL, the engine of GIMP, with OpenCL against the same operations on the processor.

Needs the program gegl and opencv-python-headless (reads the pictures). GEGL calculates on the processor without a word if
a kernel fails, so the cache of the driver is watched: "programs" counts what GEGL has compiled. Two
of them convert colors, so an operation that runs on the GPU has more.

Not here: c2g takes random numbers, gaussian-blur-selective and motion-blur-circular have another algorithm on the
processor (PoCL gives the picture of this driver, apart from the border of the second one), and some operations of
GEGL 0.4.72 have a kernel that is never used.

With --speed it measures instead: milliseconds for 12 megapixels on the processor and on the GPU, as GEGL reports them."""
import os, re, statistics, subprocess, sys, tempfile

import cv2
import numpy as np

OPS = """alien-map cpn-1-frequency=2.0 cpn-2-frequency=1.5
bilateral-filter blur-radius=6 edge-preservation=8
box-blur radius=12
brightness-contrast contrast=1.4 brightness=0.1
cell-noise scale=0.2 crop width=300 height=200
checkerboard x=23 y=17 crop width=400 height=300
color-exchange from-color=rgb(0.5,0.4,0.3) to-color=rgb(0.1,0.8,0.2) red-threshold=0.3 green-threshold=0.3 blue-threshold=0.3
color-temperature original-temperature=5000 intended-temperature=7500
color-to-alpha color=rgb(0.9,0.9,0.9)
diffraction-patterns width=300 height=200 crop width=300 height=200
dropshadow
edge-laplace
exposure exposure=0.8 black-level=0.02
high-pass std-dev=4
hue-chroma hue=40 chroma=10 lightness=-5
invert-linear
levels in-low=0.1 in-high=0.9
mono-mixer red=0.5 green=0.3 blue=0.2
motion-blur-linear length=15 angle=30
noise-hsv seed=3
noise-hurl seed=3 pct-random=30
oilify mask-radius=4
opacity value=0.4
pixelize size-x=9 size-y=7
posterize levels=5
red-eye-removal threshold=0.45
shadows-highlights shadows=40 highlights=-30
simplex-noise scale=0.2 crop width=300 height=200
snn-mean radius=5 pairs=2
stretch-contrast
texturize-canvas depth=8
threshold value=0.4
value-invert
video-degradation
vignette""".splitlines()

r = np.random.default_rng(1)
y, x = np.mgrid[0:421, 0:533]
picture = np.stack([128 + 100 * np.sin(x / 37 + y / 91), 128 + 90 * np.cos(x * y / 9000), (x + y) % 256], -1) + r.integers(-8, 9, (421, 533, 3))


def milliseconds(source, name, settings, opencl):
    """GEGL_DEBUG_TIME prints the total time, and the share of each part in the part above it"""
    done = subprocess.run(["gegl", source, "-o", f"{os.path.dirname(source)}/out.ppm", "--", name, *settings], capture_output=True, text=True,
                          timeout=300, env=os.environ | {"GEGL_USE_OPENCL": opencl, "GEGL_DEBUG_TIME": "yes"}, check=True)
    text = done.stdout + done.stderr
    share = lambda part: float(re.search(rf"^ +{part} +([\d.]+)%", text, re.M)[1]) / 100
    return float(re.search(r"Total time: ([\d.]+)s", text)[1]) * share("process") * share(f"gegl:{name}") * 1000


if "--speed" in sys.argv:
    with tempfile.TemporaryDirectory() as work:
        source = f"{work}/in.png"
        cv2.imwrite(source, cv2.resize(np.clip(picture, 0, 255).astype("u1"), (4000, 3000)))
        for name, *settings in map(str.split, OPS):
            if "crop" in settings or name in ("dropshadow", "high-pass"): continue  # no picture as input, or several operations
            times = {"no": [], "yes": []}
            milliseconds(source, name, settings, "yes")  # compiles the kernels
            for opencl in ("no", "yes", "yes", "no", "no", "yes"): times[opencl].append(milliseconds(source, name, settings, opencl))
            cpu, gpu = (statistics.median(times[opencl]) for opencl in ("no", "yes"))
            print(f"| {name} | {cpu:.0f} | {gpu:.0f} | {cpu / gpu:.1f} |", flush=True)
    sys.exit()
bad = 0
with tempfile.TemporaryDirectory() as work:
    source = f"{work}/in.png"
    cv2.imwrite(source, np.clip(picture, 0, 255).astype("u1"))
    for number, line in enumerate(OPS):
        name, *settings = line.split()
        if len(sys.argv) > 1 and sys.argv[1] not in name: continue
        cache, got = f"{work}/{number}", {}
        os.mkdir(cache)
        for opencl in ("no", "yes"):
            out = f"{work}/{opencl}.png"
            done = subprocess.run(["gegl", source, "-o", out, "--", name, *settings], capture_output=True, text=True, timeout=120,
                                  env=os.environ | {"GEGL_USE_OPENCL": opencl, "OCL_CACHE_DIR": cache})
            result = cv2.imread(out, cv2.IMREAD_UNCHANGED) if done.returncode == 0 else None
            if result is None: break
            got[opencl] = result.astype(float) * 255 / np.iinfo(result.dtype).max
            os.remove(out)
        programs = sum(len(f) for _, _, f in os.walk(cache))
        if len(got) < 2: ok, text = False, f"exit {done.returncode}: {done.stderr.strip()[-200:]}"
        elif got["no"].shape != got["yes"].shape: ok, text = False, f"sizes {got['no'].shape} and {got['yes'].shape}"
        else:
            d = np.abs(got["no"] - got["yes"])
            ok, text = bool(d.max() <= 0.5 and programs > 2), f"largest difference {d.max():.3f} of 255"
        bad += not ok
        print(f"{name:20} {'ok ' if ok else 'BAD'} {text} | programs {programs}", flush=True)
print(f"{len(OPS)} operations, {bad} bad")
sys.exit(bad > 0)

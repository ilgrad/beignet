"""Operations of ImageMagick with OpenCL against the same operations on the processor.

Needs ImageMagick 7 that was configured with --enable-opencl (packages of distributions often are not: see "magick -version"), and numpy.
ImageMagick calculates on the processor without a word if it has no kernel for a case, so its log is read: "kernels" are those that ran.
Several of its kernels calculate something else than its code for the processor. With SECOND_VENDORS=folder (the .icd file of another driver,
such as PoCL) the same kernels run there instead.

With --speed it measures instead: milliseconds of an operation on 12 megapixels on the processor and on the GPU."""
import os, re, statistics, subprocess, sys, tempfile, time

import numpy as np

OPS = """blur -blur 0x5
contrast -contrast
despeckle -despeckle
equalize -equalize
function -function Polynomial 2,-1.5,0.8
grayscale -grayscale Rec709Luma
local-contrast -local-contrast 10x40
modulate -modulate 110,130,120
motion-blur -motion-blur 0x8+30
resize-half -resize 50%
resize-double -resize 200%
rotational-blur -rotational-blur 4
unsharp -unsharp 0x3+1+0
unsharp-wide -unsharp 0x8+1+0
wavelet-denoise -wavelet-denoise 5%""".splitlines()


def picture(w, h):
    r = np.random.default_rng(1)
    y, x = np.mgrid[0:h, 0:w]
    p = np.stack([128 + 100 * np.sin(x / 37 + y / 91), 128 + 90 * np.cos(x * (y % 700) / 9000), (x + y) % 256, np.full(x.shape, 255)], -1) + r.integers(-8, 9, (h, w, 4))
    p[..., 3] = 255
    return np.clip(p, 0, 255).astype("u1").tobytes()


def magick(source, size, settings, gpu, *more):
    env = os.environ | {"MAGICK_OCL_DEVICE": "GPU" if gpu else "OFF", "MAGICK_OPENCL_CACHE_DIR": f"{os.path.dirname(source)}/{gpu}"}
    if second and not gpu: env |= {"OCL_ICD_VENDORS": second, "MAGICK_OCL_DEVICE": "CPU"}
    return subprocess.run(["magick", *more, "-size", size, "-depth", "8", f"rgba:{source}", "-alpha", "on", *settings], capture_output=True, env=env, timeout=300)


def seconds(source, size, settings, gpu, count):
    start = time.perf_counter()
    magick(source, size, [*(["(", "-clone", "0", *settings, "+write", "null:", "+delete", ")"] * count), "null:"], gpu).check_returncode()
    return time.perf_counter() - start


second = None if "--speed" in sys.argv else os.environ.get("SECOND_VENDORS")
bad = 0
with tempfile.TemporaryDirectory() as work:
    w, h = (4000, 3000) if "--speed" in sys.argv else (533, 421)
    source, size = f"{work}/in.rgba", f"{w}x{h}"
    with open(source, "wb") as file: file.write(picture(w, h))
    for name, *settings in map(str.split, OPS):
        if "--speed" in sys.argv:
            times = {False: [], True: []}
            first = {gpu: min(seconds(source, size, settings, gpu, 1) for _ in range(1 + gpu)) for gpu in times}  # the first run compiles the kernels
            for gpu in (False, True, True, False, False, True):
                # without the start and the reading, and several times in one run if the operation is short
                count = 1 if first[gpu] > 5 else 5
                times[gpu].append((seconds(source, size, settings, gpu, count) - seconds(source, size, settings, gpu, 0)) / count * 1000)
            cpu, gpu = (statistics.median(times[gpu]) for gpu in (False, True))
            print(f"| {name} | {cpu:.0f} | {gpu:.0f} | {cpu / gpu:.1f} |", flush=True)
            continue
        got, kernels = [], []
        for gpu in (False, True):
            done = magick(source, size, [*settings, "-depth", "32", "-define", "quantum:format=floating-point", "rgba:-"], gpu, "-debug", "Accelerate")
            log = done.stderr.decode(errors="replace")
            if gpu: kernels = list(dict.fromkeys(re.findall(r"Using kernel: (\w+)", log)))
            got.append(np.frombuffer(done.stdout, "f4").astype("f8") * 255)
        if done.returncode or len(got[0]) != len(got[1]) or not len(got[0]): ok, text = False, f"exit {done.returncode}, {len(got[0])} and {len(got[1])} numbers: {log[-200:]}"
        else:
            d = np.abs(got[0] - got[1])
            # rotational-blur cuts positions down to whole pixels, so rounding can choose the next one
            ok, text = bool((d > 1).mean() <= 1e-3 and kernels), f"largest difference {d.max():.3f} of 255, mean {d.mean():.4f}, above 1: {(d > 1).mean() * 100:.4f} %"
        bad += not ok
        print(f"{name:17} {'ok ' if ok else 'BAD'} {text} | kernels {' '.join(kernels)}", flush=True)
if "--speed" in sys.argv: sys.exit()
print(f"{len(OPS)} operations, {bad} bad")
sys.exit(bad > 0)

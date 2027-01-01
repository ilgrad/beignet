"""The OpenCL filters of ffmpeg against the same filters on the processor.

Needs ffmpeg with OpenCL. Some filters have another algorithm on the processor or none ("-"). They need a second OpenCL
driver to compare with, such as PoCL: SECOND_VENDORS=folder with its .icd file. Then all filters are compared with it.
Values are rounded differently, so a small difference is allowed.
With --speed it measures instead: pictures of 1920 x 1080 per second on the processor and on the GPU."""
import os, statistics, subprocess, sys, tempfile, time

import numpy as np

W, H, FRAMES, BORDER = 640, 360, 5, 24
SOURCE = f"testsrc2=s={W}x{H}:r=25,noise=alls=20:allf=t:all_seed=7"
SECOND = f"mandelbrot=s={W}x{H}:r=25"
BLUR = "1 2 1 2 4 2 1 2 1"
EDGE = "-1 -1 -1 -1 8 -1 -1 -1 -1"
# name, format, filter on the GPU, filter on the processor, allowed difference
TESTS = [
    ("copy", "yuv420p", "null", "null", 0),
    ("avgblur", "yuv420p", "avgblur_opencl=3", "avgblur=3", 1),
    ("avgblur wide", "yuv420p", "avgblur_opencl=sizeX=9:sizeY=4", "avgblur=sizeX=9:sizeY=4", 1),
    ("boxblur", "yuv420p", "boxblur_opencl=4:1:4:1", "boxblur=4:1:4:1", 1),
    ("boxblur twice", "yuv420p", "boxblur_opencl=3:2:3:2", "boxblur=3:2:3:2", 2),
    ("convolution blur", "yuv420p", *[f"convolution{x}='{BLUR}:{BLUR}:{BLUR}:{BLUR}:1/16:1/16:1/16:1/16'" for x in ("_opencl", "")], 1),
    ("convolution edges", "yuv420p", *[f"convolution{x}='{EDGE}:{EDGE}:{EDGE}:{EDGE}:1:1:1:1:128:128:128:128'" for x in ("_opencl", "")], 1),
    ("dilation", "yuv420p", "dilation_opencl", "dilation", 0),
    ("dilation threshold", "yuv420p", "dilation_opencl=threshold0=12:coordinates=90", "dilation=threshold0=12:coordinates=90", 0),
    ("erosion", "yuv420p", "erosion_opencl", "erosion", 0),
    ("prewitt", "gray", "prewitt_opencl", "prewitt", 1),
    ("roberts", "gray", "roberts_opencl", "roberts", 1),
    ("sobel", "gray", "sobel_opencl=scale=0.5:delta=10", "sobel=scale=0.5:delta=10", 1),
    ("unsharp", "yuv420p", "unsharp_opencl=5:5:1.5:5:5:0.5", "-", 1),
    ("nlmeans", "yuv420p", "nlmeans_opencl=s=4:p=5:r=9:pc=5:rc=9", "-", 1),
    ("transpose", "yuv420p", "transpose_opencl=clock", "transpose=clock", 0),
    ("transpose flip", "yuv420p", "transpose_opencl=cclock_flip", "transpose=cclock_flip", 0),
    ("pad", "yuv420p", "pad_opencl=w=iw+64:h=ih+32:x=32:y=16:color=blue", "-", 0),
    ("colorkey", "rgba", "colorkey_opencl=red:0.3:0.2", "-", 1),
    ("overlay", "yuv420p", "overlay_opencl=64:32", "overlay=64:32", 0),
    ("xfade fade", "yuv420p", "xfade_opencl=fade:0.2:0", "-", 1),
    ("xfade wipe", "yuv420p", "xfade_opencl=wipeleft:0.2:0", "-", 1),
    ("xfade slide", "yuv420p", "xfade_opencl=slideleft:0.2:0", "-", 1),
    ("tonemap", "p010le", "tonemap_opencl=tonemap=hable:desat=0:format=p010", "-", 64),  # 1 of 1023, the low 6 bits are empty
    ("remap", "rgba", "remap_opencl=interp=linear", "-", 1),
    ("program", "rgba", "program_opencl=source={cl}:kernel=mirror", "-", 1),
]
TWO = ("overlay", "xfade")
# Not here: deshake_opencl of ffmpeg 9.0 fails with every driver, it keeps the address of a local variable
MIRROR = """kernel void mirror(write_only image2d_t to, unsigned int index, read_only image2d_t from) {
  const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
  int2 p = (int2)(get_global_id(0), get_global_id(1));
  write_imagef(to, p, 1 - read_imagef(from, s, (int2)(get_image_width(from) - 1 - p.x, p.y ^ (index & 7))).zyxw);
}"""



def run(name, form, work, vendors=None, opencl=True):
    up, down = (",hwupload", f",hwdownload,format={form}") if opencl else ("", "")
    # tonemap measures the brightness for the next frame, and the order of the groups changes the result
    source = SOURCE + (",setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc" if name == "tonemap" else "")
    graph = f"{source},format={form}{up}[a];"
    if name.startswith(TWO):
        size = f",scale={W // 2}:{H // 2}" if name == "overlay" else ""
        graph += f"{SECOND}{size},format={form}{up}[b];[a][b]{work}{down}"
    elif name == "remap":
        maps = [f"nullsrc=s={W}x{H}:r=25,format=gray16le,geq=lum='{e}'{up}[{n}];" for n, e in (("x", "X+9*sin(Y/20)"), ("y", "Y+9*cos(X/20)"))]
        graph += "".join(maps) + f"[a][x][y]{work}{down}"
    else:
        graph += f"[a]{work}{down}"
    device = ["-init_hw_device", "opencl=gpu:0.0", "-filter_hw_device", "gpu"] if opencl else []
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *device, "-filter_complex", graph, "-frames:v", "1" if name == "tonemap" else str(FRAMES), "-f", "rawvideo", "-"],
                          capture_output=True, timeout=120, env=os.environ | ({"OCL_ICD_VENDORS": vendors} if vendors else {}))
    if done.returncode or not done.stdout: raise RuntimeError(done.stderr.decode()[-300:].strip())
    return np.frombuffer(done.stdout, "<u2" if form == "p010le" else "u1").astype(int)


def inside(data, name, form):
    """Without the border: the filters of the processor treat it in another way, and remap reads beyond the image"""
    w, h = (H, W) if name.startswith("transpose") else (W, H)
    b = BORDER // 2
    if form != "yuv420p": return data.reshape(-1, h, w, 4 if form == "rgba" else 1)[:, BORDER:-BORDER, BORDER:-BORDER].ravel()
    frames = data.reshape(-1, w * h * 3 // 2)
    return np.concatenate([frames[:, :w * h].reshape(-1, h, w)[:, BORDER:-BORDER, BORDER:-BORDER].ravel(),
                           frames[:, w * h:].reshape(-1, h // 2, w // 2)[:, b:-b, b:-b].ravel()])


def speed(file, form, work, opencl):
    """Pictures per second, with the way to the GPU and back. The difference of a long and a short run leaves out the start"""
    device = ["-init_hw_device", "opencl=gpu:0.0", "-filter_hw_device", "gpu"] if opencl else []
    graph = f"format={form},hwupload,{work},hwdownload,format={form}" if opencl else f"format={form},{work}"
    def seconds(count):
        start = time.perf_counter()
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *device, "-stream_loop", "-1", "-f", "rawvideo", "-pix_fmt", form, "-s", "1920x1080", "-i", file,
                        "-vf", graph, "-frames:v", str(count), "-f", "null", "-"], check=True, timeout=300)
        return time.perf_counter() - start
    return 120 / (seconds(130) - seconds(10))


if "--speed" in sys.argv:
    with tempfile.TemporaryDirectory() as work:
        for name, form, gpu, cpu, _ in TESTS:
            if cpu == "-" or name.startswith(TWO): continue
            file, values = f"{work}/{form}", {False: [], True: []}
            if not os.path.exists(file):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080,noise=alls=20:allf=t", "-pix_fmt", form, "-frames:v", "10", "-f", "rawvideo", file], check=True)
            for opencl in (False, True, True, False, False, True): values[opencl].append(speed(file, form, gpu if opencl else cpu, opencl))
            a, b = (statistics.median(values[opencl]) for opencl in (False, True))
            print(f"| {name} | {a:.0f} | {b:.0f} | {b / a:.1f} |", flush=True)
    sys.exit()
second = os.environ.get("SECOND_VENDORS")
bad = tested = 0
for name, form, gpu, cpu, allowed in TESTS:
    if len(sys.argv) > 1 and sys.argv[1] not in name or cpu == "-" and not second: continue
    tested += 1
    with tempfile.NamedTemporaryFile("w", suffix=".cl") as file:
        file.write(MIRROR); file.flush(); gpu = gpu.replace("{cl}", file.name)
        try:
            a = run(name, form, gpu)
            b = run(name, form, gpu, second) if second else run(name, form, cpu, opencl=False)
            if not second or name == "remap": a, b = (inside(x, name, form) for x in (a, b))
            d = np.abs(a - b)
            ok, text = d.max() <= allowed, f"largest difference {d.max()}, {(d > 0).mean() * 100:.2f} % differ"
        except (RuntimeError, ValueError) as e: ok, text = False, str(e)
    bad += not ok
    print(f"{name:20} {'ok ' if ok else 'BAD'} {text}", flush=True)
print(f"{tested} filters against {'the second driver' if second else 'the processor'}, {bad} bad")
sys.exit(bad > 0)

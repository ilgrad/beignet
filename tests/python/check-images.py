#!/usr/bin/env python3
"""Check OpenCL images against a model written with NumPy.

  check-images.py [-v] [SEED] [WORD ...]     only tests whose name has all the WORDs

All supported formats and image types: transfers with offsets and pitches,
mapping, copies, fills, reads and writes in kernels, samplers.
"""
import itertools, sys, time, warnings
import numpy as np, pyopencl as cl
warnings.filterwarnings("ignore")

args = sys.argv[1:]; verbose = "-v" in args; args = [x for x in args if x != "-v"]
seed = int(args.pop(0)) if args and args[0].isdigit() else 1
rng = np.random.default_rng(seed)
ctx = cl.create_some_context(False); q = cl.CommandQueue(ctx); dev = ctx.devices[0]
C = cl._cl      # pyopencl's enqueue_copy only knows 2d and 3d images
T, O, M = cl.channel_type, cl.channel_order, cl.mem_object_type
NAMES = {T.SNORM_INT8: "snorm8", T.SNORM_INT16: "snorm16", T.UNORM_INT8: "unorm8", T.UNORM_INT16: "unorm16", T.SIGNED_INT8: "int8", T.SIGNED_INT16: "int16", T.SIGNED_INT32: "int32",
         T.UNSIGNED_INT8: "uint8", T.UNSIGNED_INT16: "uint16", T.UNSIGNED_INT32: "uint32", T.HALF_FLOAT: "float16", T.FLOAT: "float32"}
ORDER = {getattr(O, n): k for n, k in dict(R="R", A="A", RG="RG", RA="RA", RGB="RGB", RGBA="RGBA", BGRA="BGRA", ARGB="ARGB", INTENSITY="I", LUMINANCE="L", Rx="Rx", RGx="RGx",
         RGBx="RGBx", sRGBA="sRGBA", sBGRA="sBGRA").items() if hasattr(O, n)}
ORDER[0x10BD] = "DEPTH"   # pyopencl does not know its name
CHANNELS = {"R": "r", "A": "a", "RG": "rg", "RA": "ra", "RGB": "rgb", "RGBA": "rgba", "BGRA": "bgra", "ARGB": "argb", "I": "i", "L": "l", "DEPTH": "i"}   # a float is the same as a float4 with 4 equal parts
TYPES = {"1d": M.IMAGE1D, "1d_buffer": M.IMAGE1D_BUFFER, "1d_array": M.IMAGE1D_ARRAY, "2d": M.IMAGE2D, "2d_array": M.IMAGE2D_ARRAY, "3d": M.IMAGE3D}
TYPE_NAMES, ORDER_NAMES = ({v: k for k, v in vars(x).items() if isinstance(v, int)} for x in (T, O))
ORDER_NAMES[0x10BD] = "DEPTH"
bad, count, skipped = {}, 0, set()

def report(name, ok, text=""):
    global count
    count += 1
    if not ok:
        key = name.split("|")[0]
        bad.setdefault(key, []).append(name + ": " + text)
        if len(bad[key]) <= (99 if verbose else 3): print("BAD", name + ":", text[:300], flush=True)

class Fmt:
    def __init__(self, f):
        self.f = f; self.order = ORDER.get(f.channel_order); self.type = NAMES.get(f.channel_data_type)
        self.ok = self.order in CHANNELS and self.type is not None
        if not self.ok: skipped.add(str(f)); return
        self.ch = CHANNELS[self.order]; self.n = len(self.ch)
        self.dt = np.dtype({"snorm8": "i1", "snorm16": "i2", "unorm8": "u1", "unorm16": "u2"}.get(self.type, self.type))
        self.kind = "i" if self.type.startswith("int") else "ui" if self.type.startswith("uint") else "f"
        self.vec = {"i": np.int32, "ui": np.uint32, "f": np.float32}[self.kind]
        self.name = f"{self.order}/{self.type}"; self.bytes = self.n * self.dt.itemsize
    def random(self, shape):
        if self.dt.kind == "f": return (rng.random(shape + (self.n,)) * 4 - 2).astype(self.dt)
        i = np.iinfo(self.dt); return rng.integers(i.min, i.max, shape + (self.n,), dtype=self.dt, endpoint=True)
    def decode(self, raw):     # what read_image returns
        v = raw.astype(np.float64)
        if "norm" in self.type: v = np.maximum(v / np.iinfo(self.dt).max, -1)
        r = np.zeros(raw.shape[:-1] + (4,)); r[..., 3] = 1
        if self.order == "A": r[..., 3] = 0
        for k, c in enumerate(self.ch):
            if c == "i": r[...] = v[..., k:k+1]
            elif c == "l": r[..., :3] = v[..., k:k+1]
            else: r[..., "rgba".index(c)] = v[..., k]
        return r
    def encode(self, v):       # what write_image stores
        c = np.stack([v[..., 0 if c in "il" else "rgba".index(c)] for c in self.ch], -1)
        if self.dt.kind == "f": return c.astype(self.dt)
        i = np.iinfo(self.dt)
        if "norm" in self.type: c = np.rint(c.astype(np.float64) * i.max)
        return np.clip(c.astype(np.float64), i.min, i.max).astype(self.dt)
    @property
    def border(self): return np.array([0, 0, 0, 1.0 if self.order in ("R", "RG", "RGB", "L") else 0])

def formats(t, flags=cl.mem_flags.READ_WRITE):
    r = [Fmt(f) for f in cl.get_supported_image_formats(ctx, flags, TYPES[t])]
    return [f for f in r if f.ok]

def ctype(t, f): return f"image{t}_depth_t" if f.order == "DEPTH" else f"image{t}_t"

def dims(t, big=False):       # (depth or layers, height, width)
    w, h, d = (int(x) for x in rng.integers(1, 90 if big else 40, 3)); d = d % 9 + 1
    return {"1d": (1, 1, w), "1d_buffer": (1, 1, w), "1d_array": (1, d, w), "2d": (1, h, w), "2d_array": (d, h, w), "3d": (d + 1, h, w)}[t]

def shape_arg(t, s):          # pyopencl order
    d, h, w = s
    return {"1d": (w,), "1d_buffer": (w,), "1d_array": (w, h), "2d": (w, h), "2d_array": (w, h, d), "3d": (w, h, d)}[t]

def desc(t, s, buffer=None, pitch=0):
    d, h, w = s; x = cl.ImageDescriptor(); x.image_type = TYPES[t]; x.shape = (w, 1 if t.startswith("1d") else h, d if t == "3d" else 1)
    x.array_size = h if t == "1d_array" else d if t == "2d_array" else 0
    x.pitches = (pitch, 0); x.num_mip_levels = x.num_samples = 0; x.buffer = buffer
    return x

def image(t, f, s, data=None, flags=cl.mem_flags.READ_WRITE):
    if t == "1d_buffer":
        b = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, s[2] * f.bytes)
        im = cl.Image(ctx, flags, f.f, desc=desc(t, s, b)); im._keep = b
        if data is not None: cl.enqueue_copy(q, b, np.ascontiguousarray(data)); q.finish()
        return im
    im = cl.Image(ctx, flags, f.f, desc=desc(t, s))
    if data is not None: put(t, im, np.ascontiguousarray(data), s)
    return im

def reg(t, s):                # region / origin tuple for the C API: arrays use the next slot
    d, h, w = s; return (w, h, d)

def put(t, im, a, s, origin=(0, 0, 0), pitches=(0, 0)):
    C._enqueue_write_image(q, im, origin, reg(t, s), a, row_pitch=pitches[0], slice_pitch=pitches[1])

def get(t, im, f, s, origin=(0, 0, 0)):
    if t == "1d_buffer":
        a = np.empty((im._keep.size // f.bytes, f.n), f.dt); cl.enqueue_copy(q, a, im._keep); return a[None, None, origin[0]:origin[0] + s[2]].copy()
    a = np.empty(s + (f.n,), f.dt); C._enqueue_read_image(q, im, origin, reg(t, s), a); return a

def same(a, b, tol=0.0):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return False, f"shapes {a.shape} {b.shape}"
    if tol == 0 or a.dtype.kind in "iu":
        ne = a != b if a.dtype.kind != "f" else ~((a == b) | (np.isnan(a) & np.isnan(b)))
    else:
        ne = ~(np.abs(a.astype(np.float64) - b) <= tol)
    if not ne.any(): return True, ""
    i = tuple(int(x[0]) for x in np.nonzero(ne)); p = i[:-1]
    return False, f"{ne.sum()} of {ne.size} values, first at {i}: {a[p]} not {b[p]}"

COORD = {"1d": ("c.x", "x"), "1d_buffer": ("c.x", "x"), "1d_array": ("c.xy", "(int2)(x, y)"), "2d": ("c.xy", "(int2)(x, y)"), "2d_array": ("(float4)(c.xyz, 0)", "(int4)(x, y, z, 0)"), "3d": ("(float4)(c.xyz, 0)", "(int4)(x, y, z, 0)")}
GET = "int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2); size_t n = x + get_global_size(0) * (y + get_global_size(1) * (size_t)z);"
programs = {}
def kernel(name, src):
    if src not in programs: programs[src] = cl.Program(ctx, "#pragma OPENCL EXTENSION cl_khr_3d_image_writes : enable\n" + src).build()
    return cl.Kernel(programs[src], name)
VEC = {"f": "float4", "i": "int4", "ui": "uint4"}

def read_all(t, f, im, s, extra=""):
    k = kernel("r", f"kernel void r(read_only {ctype(t, f)} im, global {VEC[f.kind]} *o) {{ {GET} o[n] = read_image{f.kind}(im, {COORD[t][1]}); }}")
    o = np.empty(s + (4,), f.vec); b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, o.nbytes); k(q, s[::-1], None, im, b); cl.enqueue_copy(q, o, b); return o

def want(name): return all(w in name for w in args)

def box(s):                   # a random part
    o = [int(rng.integers(0, n)) for n in s]; r = [int(rng.integers(1, n - a + 1)) for n, a in zip(s, o)]
    return tuple(o), tuple(r), tuple(slice(a, a + b) for a, b in zip(o, r))

def test_basic(t, f):
    s = dims(t); a = f.random(s); name = f"|{t} {f.name} {s}"
    im = image(t, f, s, a)
    report("host write+read" + name, *same(get(t, im, f, s), a))
    tol = {"unorm8": 2e-7, "unorm16": 2e-7, "snorm8": 2e-7, "snorm16": 2e-7}.get(f.type, 0)
    v = f.decode(a)
    report("kernel read" + name, *same(read_all(t, f, im, s), v.astype(f.vec), tol))
    o, r, sl = box(s); part = f.random(r); pitch = r[2] * f.bytes + int(rng.integers(0, 4)) * f.bytes; sp = pitch * (r[1] + int(rng.integers(0, 3)))
    host = np.zeros((r[0], sp), np.uint8); raw = part.view(np.uint8).reshape(r[0], r[1], r[2] * f.bytes)
    for y in range(r[1]): host[:, y * pitch:y * pitch + r[2] * f.bytes] = raw[:, y]
    put(t, im, host, r, o[::-1], (pitch, sp if t in ("2d_array", "3d", "1d_array") else 0) if t != "1d_array" else (pitch, pitch)) if t not in ("1d", "1d_buffer") else put(t, im, part, r, o[::-1])
    a[sl] = part
    report("host write with offset and pitch" + name, *same(get(t, im, f, s), a))
    o, r, sl = box(s)
    report("host read with offset" + name, *same(get(t, im, f, r, o[::-1]), a[sl]))
    # write in a kernel
    k = kernel("w", f"kernel void w(write_only {ctype(t, f)} im, global const {VEC[f.kind]} *o) {{ {GET} write_image{f.kind}(im, {COORD[t][1]}, o[n]{".x" if f.order == "DEPTH" else ""}); }}")
    if f.kind == "f":
        v = (rng.random(s + (4,)) * 2.6 - 1.3).astype(np.float32); v[rng.random(s + (4,)) < .1] = 1
        if f.type == "float16": v *= rng.choice([1, 1e-3, 1e-6, 100, 40000], s + (4,)).astype(np.float32)
    else:
        i = np.iinfo(f.vec); v = rng.integers(i.min, i.max, s + (4,), dtype=f.vec, endpoint=True) >> rng.integers(0, 31, s + (4,)).astype(f.vec)
    b = cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=v); im2 = image(t, f, s, f.random(s)); k(q, s[::-1], None, im2, b)
    got, exp = get(t, im2, f, s), f.encode(v)
    if "norm" in f.type:      # ties may go either way within the allowed 0.6 of a step
        exact = np.stack([v[..., 0 if c in "il" else "rgba".index(c)] for c in f.ch], -1).astype(np.float64) * np.iinfo(f.dt).max
        fine = np.abs(np.clip(exact, np.iinfo(f.dt).min, np.iinfo(f.dt).max) - got) <= .6; exp = np.where(fine, got, exp)
    if f.type == "float16":   # rounding to zero is allowed for halves
        exp = np.where(np.abs(got.astype(np.float64) - exp) <= np.spacing(np.abs(exp)), got, exp)
    report("kernel write" + name, *same(got, exp))

def test_copy(t, f):
    s1, s2 = dims(t), dims(t); a, b = f.random(s1), f.random(s2); A, B = image(t, f, s1, a), image(t, f, s2, b)
    name = f"|{t} {f.name} {s1} {s2}"
    r = tuple(int(rng.integers(1, min(x, y) + 1)) for x, y in zip(s1, s2)); o1 = tuple(int(rng.integers(0, x - y + 1)) for x, y in zip(s1, r)); o2 = tuple(int(rng.integers(0, x - y + 1)) for x, y in zip(s2, r))
    sl = lambda o: tuple(slice(x, x + y) for x, y in zip(o, r))
    C._enqueue_copy_image(q, A, B, o1[::-1], o2[::-1], reg(t, r)); b[sl(o2)] = a[sl(o1)]
    report("copy image to image" + name, *same(get(t, B, f, s2), b))
    off = int(rng.integers(0, 5)) * f.bytes; buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, off + int(np.prod(r)) * f.bytes)
    C._enqueue_copy_image_to_buffer(q, A, buf, o1[::-1], reg(t, r), off); h = np.empty(r + (f.n,), f.dt); cl.enqueue_copy(q, h, buf, src_offset=off)
    report("copy image to buffer" + name, *same(h, a[sl(o1)]))
    p = f.random(r); cl.enqueue_copy(q, buf, np.ascontiguousarray(p), dst_offset=off); C._enqueue_copy_buffer_to_image(q, buf, B, off, o2[::-1], reg(t, r)); b[sl(o2)] = p
    report("copy buffer to image" + name, *same(get(t, B, f, s2), b))
    # fill
    o, r, sl2 = box(s2)
    if f.kind == "f": c = (rng.random(4) * 2 - 1).astype(np.float32)
    else: c = rng.integers(0, 120, 4).astype(f.vec)
    cl.enqueue_fill_image(q, B, c, o[::-1], reg(t, r)); b[sl2] = f.encode(c[None])[0]
    got = get(t, B, f, s2)
    report("fill" + name, *same(got.astype(np.float64), b.astype(np.float64), 1 if "norm" in f.type else np.abs(b).max() / 1000 if f.type == "float16" else 0))
    # two images of different types: a layer or slice to a 2d image
    if t in ("2d_array", "3d", "1d_array"):
        u = "1d" if t == "1d_array" else "2d"
        if any(x.name == f.name for x in formats(u)):
            k = int(rng.integers(0, s2[1] if t == "1d_array" else s2[0])); s = (1, 1, s2[2]) if u == "1d" else (1,) + s2[1:]
            D = image(u, f, s, f.random(s)); before = get(t, B, f, s2)
            C._enqueue_copy_image(q, B, D, (0, k, 0) if u == "1d" else (0, 0, k), (0, 0, 0), s[::-1])
            report("copy layer to " + u + name, *same(get(u, D, f, s), before[:, k:k+1] if u == "1d" else before[k:k+1]))

def host_memory(t, f, s, a, flag, name):
    line, layers = s[2] * f.bytes, t in ("2d_array", "3d", "1d_array"); row = line + int(rng.integers(0, 3)) * f.bytes; slc = row * (1 if t == "1d_array" else s[1] + int(rng.integers(0, 3))) if layers else 0
    step = slc if t == "1d_array" else row; host = np.full(max(slc * s[0], step * s[1]), 77, np.uint8); x = desc(t, s); x.pitches = (row, slc)
    pixels = lambda m, r, row, slc: np.lib.stride_tricks.as_strided(m, r + (f.bytes,), (slc if t in ("2d_array", "3d") else 0, slc if t == "1d_array" else row, f.bytes, 1))
    raw = lambda v: np.ascontiguousarray(v).view(np.uint8).reshape(v.shape[:3] + (f.bytes,))
    pixels(host, s, row, slc)[...] = raw(a); old = host.copy(); im = cl.Image(ctx, cl.mem_flags.READ_WRITE | flag, f.f, desc=x, hostbuf=host)
    report("image from host memory" + name, *same(get(t, im, f, s), a))
    info = im.get_image_info(cl.image_info.ROW_PITCH), im.get_image_info(cl.image_info.SLICE_PITCH); report("pitches of an image from host memory" + name, info == (row, slc), f"{info} not {(row, slc)}")
    o, r, sl = box(s); m, _, mrow, mslc = cl.enqueue_map_image(q, im, cl.map_flags.READ | cl.map_flags.WRITE, o[::-1], reg(t, r), (1,), np.uint8); v = pixels(m, r, mrow, mslc)
    report("map image from host memory for reading" + name, *same(np.ascontiguousarray(v).view(f.dt).reshape(r + (f.n,)), a[sl]))
    new, b = f.random(r), a.copy(); v[...] = raw(new); b[sl] = new; m.base.release(q); q.finish(); report("map image from host memory" + name, *same(get(t, im, f, s), b))
    if flag == cl.mem_flags.USE_HOST_PTR: pixels(old, s, row, slc)[sl] = raw(new)
    report("host memory after the map" + name, *same(host, old))

def test_map(t, f):
    s = dims(t); a = f.random(s); im = image(t, f, s, a); name = f"|{t} {f.name} {s}"
    for access in (cl.map_flags.READ, cl.map_flags.READ | cl.map_flags.WRITE, cl.map_flags.WRITE_INVALIDATE_REGION):
        o, r, sl = box(s)
        m, _, row, slc = cl.enqueue_map_image(q, im, access, o[::-1], reg(t, r), (1,), np.uint8)
        step = row if t != "1d_array" else (slc or row)
        v = np.lib.stride_tricks.as_strided(m, r + (f.bytes,), (slc if t in ("2d_array", "3d") else 0, step, f.bytes, 1))
        if access != cl.map_flags.WRITE_INVALIDATE_REGION:
            report("map for reading" + name, *same(np.ascontiguousarray(v).view(f.dt).reshape(r + (f.n,)), a[sl]))
        if access != cl.map_flags.READ:
            new = f.random(r); v[...] = np.ascontiguousarray(new).view(np.uint8).reshape(v.shape); a[sl] = new
        m.base.release(q); q.finish()
        report("map" + name, *same(get(t, im, f, s), a))
    # an image in the memory of the program, with pitches
    if t != "1d_buffer":
        for flag in (cl.mem_flags.USE_HOST_PTR, cl.mem_flags.COPY_HOST_PTR): host_memory(t, f, s, a, flag, name)
    # a 2d image on a buffer
    if t == "2d" and "cl_khr_image2d_from_buffer" in dev.extensions:   # any whole number of pixels is a pitch in beignet
        pitch = (s[2] + int(rng.integers(0, 3))) * f.bytes
        host = np.zeros((s[1], pitch), np.uint8); host[:, :s[2] * f.bytes] = np.ascontiguousarray(a).view(np.uint8).reshape(s[1], -1)
        b = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=host); im = cl.Image(ctx, cl.mem_flags.READ_WRITE, f.f, desc=desc(t, s, b, pitch))
        report("image from buffer" + name, *same(read_all(t, f, im, s), f.decode(a).astype(f.vec), 3e-7))

def model(t, f, raw, c, norm, addr, linear):
    """c: (N, 3) x y z as float64. Returns the value and whether a rounding of the coordinate matters."""
    tex = f.decode(raw); d, h, w = raw.shape[:3]; n = len(c); doubt = np.zeros(n, bool)
    size = {"1d": [w], "1d_buffer": [w], "1d_array": [w], "2d": [w, h], "2d_array": [w, h], "3d": [w, h, d]}[t]
    lo, hi, wt = [], [], []
    for k, N in enumerate(size):
        u = c[:, k].copy()
        if addr == "REPEAT": u = (u - np.floor(u)) * N
        elif addr == "MIRRORED_REPEAT": u = np.abs(u - 2 * np.rint(.5 * u)) * N
        elif norm: u = u * N
        eps = 1e-4 * np.maximum(1, np.abs(c[:, k]) * (N if norm else 1) * 1e-2)
        if linear:
            i0 = np.floor(u - .5); a = u - .5 - i0; i1 = i0 + 1
        else:
            i0 = np.floor(u); i1 = i0; a = np.zeros(n); g = np.abs(u - np.rint(u)); doubt |= g < eps
        if addr == "REPEAT":
            i0, i1 = np.where(i0 < 0, i0 + N, i0), np.where(i1 > N - 1, i1 - N, i1); i0 = np.where(i0 > N - 1, i0 - N, i0)
        elif addr in ("MIRRORED_REPEAT", "CLAMP_TO_EDGE", "NONE"): i0, i1 = np.clip(i0, 0, N - 1), np.clip(i1, 0, N - 1)
        else: i0, i1 = np.clip(i0, -1, N), np.clip(i1, -1, N)
        lo.append(i0.astype(int)); hi.append(i1.astype(int)); wt.append(a)
    layer = np.clip(np.rint(c[:, 1 if t == "1d_array" else 2]), 0, (h if t == "1d_array" else d) - 1).astype(int) if t.endswith("array") else None
    if layer is not None: g = c[:, 1 if t == "1d_array" else 2]; doubt |= np.abs(np.abs(g - np.floor(g)) - .5) < 1e-3
    pad = np.empty((d + 2, h + 2, w + 2, 4)); pad[...] = f.border; pad[1:-1, 1:-1, 1:-1] = tex
    out = np.zeros((n, 4))
    for corner in itertools.product((0, 1), repeat=len(size) if linear else 0):
        i = [(hi if b else lo)[k] for k, b in enumerate(corner)] if linear else lo
        p = np.ones(n)
        for k, b in enumerate(corner): p = p * (wt[k] if b else 1 - wt[k])
        x = i[0] + 1; y = (layer if t == "1d_array" else i[1] if len(i) > 1 else np.zeros(n, int)) + 1; z = (layer if t == "2d_array" else i[2] if len(i) > 2 else np.zeros(n, int)) + 1
        out += pad[z, y, x] * p[:, None]
    return out, doubt

def test_sampler(t, f, norm, addr, linear, const, ints):
    if t == "1d_buffer" or (linear and f.kind != "f") or (ints and (linear or norm)): return
    if addr in ("REPEAT", "MIRRORED_REPEAT") and not norm: return
    s = dims(t); a = f.random(s); im = image(t, f, s, a); n = 1500
    size = np.array([s[2], s[1], s[0]], float); out = addr != "NONE"
    u = rng.random((n, 3)) * (3 if out else 1) - (1 if out else 0)
    if out: u[:n // 5] = rng.choice([0, 1, -.001, 1.001, .5, -1e-7, 1 + 1e-6, -5, 7.3], (n // 5, 3))
    if linear and not out: u = np.clip(u, .5 / size, 1 - .5 / size)     # no neighbours outside
    c = u * (1 if norm else size)
    if t == "1d_array": c[:, 1] = u[:, 1] * s[1]
    if t == "2d_array": c[:, 2] = u[:, 2] * s[0]
    if ints: c = np.floor(c)
    c = c.astype(np.float32)
    ty, cc = ("int4", COORD[t][0].replace("float4", "int4")) if ints else ("float4", COORD[t][0])
    arr = np.zeros((n, 4), np.int32 if ints else np.float32); arr[:, :3] = c; b = cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=arr); o = np.empty((n, 4), f.vec); ob = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, o.nbytes)
    head = f"read_only {ctype(t, f)} im, global const {ty} *C, global {VEC[f.kind]} *o"; body = f"{{ size_t i = get_global_id(0); {ty} c = C[i]; o[i] = read_image{f.kind}(im, s, {cc}); }}"
    if const:
        sm = f"CLK_NORMALIZED_COORDS_{'TRUE' if norm else 'FALSE'} | CLK_ADDRESS_{addr} | CLK_FILTER_{'LINEAR' if linear else 'NEAREST'}"
        kernel("t", f"constant sampler_t s = {sm}; kernel void t({head}) {body}")(q, (n,), None, im, b, ob)
    else:
        sm = cl.Sampler(ctx, bool(norm), getattr(cl.addressing_mode, addr), cl.filter_mode.LINEAR if linear else cl.filter_mode.NEAREST)
        kernel("t", f"kernel void t({head}, sampler_t s) {body}")(q, (n,), None, im, b, ob, sm)
    cl.enqueue_copy(q, o, ob)
    x = c.astype(np.float64) + (.5 if ints else 0)
    if ints and t.endswith("array"): x[:, 1 if t == "1d_array" else 2] -= .5
    v, doubt = model(t, f, a, x, norm, addr, linear); rngv = 1 if "norm" in f.type else np.abs(a.astype(np.float64)).max() if f.kind == "f" else 0
    tol = (len(size) * 2.2 / 256 * rngv * (2 if norm else 1.3)) if linear else 3e-7 if "norm" in f.type else 0
    if linear: tol += 3e-4 * rngv * (1 + (np.abs(c).max() if not norm else np.abs(c).max() * size.max()) * 1e-3)
    if ints: doubt[:] = False
    ok = ~doubt; o, v, cs = o[ok], v[ok], c[ok]
    good, text = same(o, v.astype(f.vec), tol)
    if not good: j = int(text.split("(")[1].split(",")[0]) if "(" in text else 0; text += f" at coordinate {cs[j]}"
    report(f"sampler {'linear' if linear else 'nearest'} {addr} {'normalized' if norm else 'pixels'} {'int' if ints else 'float'} {'const' if const else 'arg'}|{t} {f.name} {s}", good, text)

def test_border_weight(t, f):     # a pixel of 1 next to the border of 0: the result is the weight, right to half of 1/256
    axes = {"1d": 1, "1d_array": 1, "2d": 2, "2d_array": 2, "3d": 3}.get(t, 0); s = tuple(16 if k < axes else 1 for k in range(3))[::-1]
    if not axes: return
    im = image(t, f, s, np.ones(s + (f.n,), np.float32).view(f.dt)); x = np.arange(-.5, .5, 1 / 2048); x = np.concatenate([x, 16 - x]); w = np.minimum(x, 16 - x) + .5; n = len(x)
    for axis, norm, const in itertools.product(range(axes), (0, 1), (0, 1)):
        c = np.zeros((n, 4), np.float32); c[:, :axes] = 5.5; c[:, axis] = x; c /= 16 if norm else 1
        o = np.empty((n, 4), np.float32); b = cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=c); ob = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, o.nbytes)
        sm = f"CLK_NORMALIZED_COORDS_{'TRUE' if norm else 'FALSE'} | CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR"
        head, tail = (f"constant sampler_t s = {sm}; ", "") if const else ("", ", sampler_t s"); arg = [] if const else [cl.Sampler(ctx, bool(norm), cl.addressing_mode.CLAMP, cl.filter_mode.LINEAR)]
        kernel("t", f"{head}kernel void t(read_only {ctype(t, f)} im, global const float4 *C, global float4 *o{tail}) {{ size_t i = get_global_id(0); float4 c = C[i]; o[i] = read_imagef(im, s, {COORD[t][0]}); }}")(q, (n,), None, im, b, ob, *arg)
        cl.enqueue_copy(q, o, ob); report(f"weight at the border {'normalized' if norm else 'pixels'}|{t} axis {axis} {'const' if const else 'arg'}", *same(o[:, 0], w, .501 / 256))

def test_info(t, f):
    s = dims(t); im = image(t, f, s); d, h, w = s
    q2 = {"1d": "get_image_width(im), 0, 0, 0", "1d_buffer": "get_image_width(im), 0, 0, 0", "1d_array": "get_image_width(im), get_image_array_size(im), 0, 0", "2d": "get_image_width(im), get_image_height(im), get_image_dim(im)",
          "2d_array": "get_image_dim(im), get_image_array_size(im), get_image_height(im)", "3d": "get_image_width(im), get_image_height(im), get_image_depth(im), get_image_dim(im).z"}[t]
    exp = {"1d": [w, 0, 0, 0], "1d_buffer": [w, 0, 0, 0], "1d_array": [w, h, 0, 0], "2d": [w, h, w, h], "2d_array": [w, h, d, h], "3d": [w, h, d, d]}[t] + [f.f.channel_data_type, f.f.channel_order]
    k = kernel("t", f"kernel void t(read_only {ctype(t, f)} im, global int *o) {{ vstore4((int4)({q2}), 0, o); o[4] = get_image_channel_data_type(im); o[5] = get_image_channel_order(im); o[6] = CLK_{TYPE_NAMES[f.f.channel_data_type]}; o[7] = CLK_{ORDER_NAMES[f.f.channel_order]}; }}")
    o = np.zeros(8, np.int32); b = cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=o); k(q, (1,), None, im, b); cl.enqueue_copy(q, o, b)
    exp += exp[4:]; report(f"queries|{t} {f.name} {s}", list(o) == exp, f"{list(o)} not {exp}")
    got = [im.get_image_info(x) for x in (cl.image_info.ROW_PITCH, cl.image_info.SLICE_PITCH)]; exp = [w * f.bytes, {"1d_array": 1, "2d_array": h, "3d": h}.get(t, 0) * w * f.bytes]
    report(f"pitches|{t} {f.name} {s}", got == exp, f"{got} not {exp}")

def test_large(t, f):
    if t == "1d_buffer":      # wider than a row of the hardware, on a part of the buffer
        n = 60007; pad = 150000; a = f.random((n + pad,)); b = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=a)
        for w in (n, 777):
            im = cl.Image(ctx, cl.mem_flags.READ_WRITE, f.f, desc=desc(t, (1, 1, w), b)); im._keep = b
            report(f"large 1d_buffer|{f.name} {w}", *same(read_all(t, f, im, (1, 1, w)), f.decode(a[None, None, :w]).astype(f.vec), 3e-7))
            k = kernel("t", "kernel void t(read_only image1d_buffer_t im, global int *o) { o[0] = get_image_width(im); }"); o = np.zeros(1, np.int32); ob = cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=o)
            k(q, (1,), None, im, ob); cl.enqueue_copy(q, o, ob); report(f"large 1d_buffer width|{f.name} {w}", o[0] == w and im.width == w, f"{o[0]} {im.width} not {w}")
        im = cl.Image(ctx, cl.mem_flags.READ_WRITE, f.f, desc=desc(t, (1, 1, n), b)); im._keep = b; name = "|" + f.name; o, m = 20001, 30011; p = f.random((1, 1, m)); put(t, im, p, (1, 1, m), (o, 0, 0)); a[o:o + m] = p[0, 0]
        got = np.empty_like(p); C._enqueue_read_image(q, im, (o, 0, 0), (m, 1, 1), got); report("large 1d_buffer transfer" + name, *same(got, p))
        c = np.zeros(4, f.vec) + 1; cl.enqueue_fill_image(q, im, c, (15001, 0, 0), (20000, 1, 1)); a[15001:35001] = f.encode(c[None])[0]
        im2 = image(t, f, (1, 1, n), f.random((1, 1, n))); C._enqueue_copy_image(q, im, im2, (9, 0, 0), (9, 0, 0), (n - 9, 1, 1)); report("large 1d_buffer copy" + name, *same(get(t, im2, f, (1, 1, n - 9), (9, 0, 0))[0, 0], a[9:n]))
        got = np.empty_like(a); cl.enqueue_copy(q, got, b); report("large 1d_buffer keeps the buffer|" + f.name, *same(got, a)); return
    for s in {"2d": [(1, 33, 8192), (1, 5, 8191), (1, 8192, 9)] + ([(1, 6000, 6000)] if f.bytes == 4 else []), "3d": [(3, 5, 2048), (300, 9, 7)], "2d_array": [(3, 5, 2048), (300, 9, 7)], "1d_array": [(1, 300, 2048)], "1d": [(1, 1, 8192), (1, 1, 8191)]}[t]:
        a = f.random(s); im = image(t, f, s, a); name = f"|{t} {f.name} {s}"; big = np.prod(s) > 1e7
        report("large host read" + name, *same(get(t, im, f, s), a))
        if not big: report("large kernel read" + name, *same(read_all(t, f, im, s), f.decode(a).astype(f.vec), 3e-7))
        for off in (0, 4 * f.bytes, 1):
            n = int(np.prod(s)) * f.bytes; buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, off + n); h = np.empty(a.shape, f.dt)
            C._enqueue_copy_image_to_buffer(q, im, buf, (0, 0, 0), reg(t, s), off)
            cl.enqueue_copy(q, h, buf, src_offset=off); report(f"large copy to buffer at {off}" + name, *same(h, a))
            c = f.random(s); cl.enqueue_copy(q, buf, np.ascontiguousarray(c), dst_offset=off); C._enqueue_copy_buffer_to_image(q, buf, im, off, (0, 0, 0), reg(t, s)); a = c
            report(f"large copy from buffer at {off}" + name, *same(get(t, im, f, s), a))
            o, r, sl = box(s); C._enqueue_copy_image_to_buffer(q, im, buf, o[::-1], reg(t, r), off); h = np.empty(tuple(r) + (f.n,), f.dt)
            cl.enqueue_copy(q, h, buf, src_offset=off); report(f"large copy of a part to buffer at {off}" + name, *same(h, a[sl]))
        o, r, sl = box(s); m, _, row, slc = cl.enqueue_map_image(q, im, cl.map_flags.READ | cl.map_flags.WRITE, o[::-1], reg(t, r), (1,), np.uint8)
        v = np.lib.stride_tricks.as_strided(m, r + (f.bytes,), (slc if t in ("2d_array", "3d") else 0, row if t != "1d_array" else (slc or row), f.bytes, 1))
        report("large map for reading" + name, *same(np.ascontiguousarray(v).view(f.dt).reshape(r + (f.n,)), a[sl]))
        new = f.random(r); v[...] = np.ascontiguousarray(new).view(np.uint8).reshape(v.shape); a[sl] = new; m.base.release(q); q.finish()
        report("large map" + name, *same(get(t, im, f, s), a))
    if t == "2d" and f.bytes == 16: host_memory(t, f, (1, 2100, 4096), f.random((1, 2100, 4096)), cl.mem_flags.USE_HOST_PTR, f"|138 MB {f.name}")

def test_pairs(t, f):         # copies between different types of images
    for u in TYPES:
        s1, s2 = dims(t), dims(u); a, b = f.random(s1), f.random(s2); A, B = image(t, f, s1, a), image(u, f, s2, b); name = f"|{t} -> {u} {f.name} {s1} {s2}"
        r = [min(x, y) for x, y in zip(s1, s2)]
        if (t == "1d_array") != (u == "1d_array"):      # their second coordinate means different things
            r[0] = r[1] = 1
        r = tuple(int(rng.integers(1, x + 1)) for x in r); o1 = tuple(int(rng.integers(0, x - y + 1)) for x, y in zip(s1, r)); o2 = tuple(int(rng.integers(0, x - y + 1)) for x, y in zip(s2, r))
        cut = lambda o: tuple(slice(x, x + y) for x, y in zip(o, r))
        C._enqueue_copy_image(q, A, B, o1[::-1], o2[::-1], reg(t, r)); b[cut(o2)] = a[cut(o1)]
        report("copy between types" + name, *same(get(u, B, f, s2), b))

def guarded(fn, *a):
    name = f"{fn.__name__[5:]} {a[0]} {a[1].name}"
    if len(a) > 2: name += " " + " ".join(map(str, a[2:]))
    if not want(name): return
    try: fn(*a)
    except Exception as e: report(f"{type(e).__name__} in {fn.__name__[5:]}|{name}", False, str(e)[:250])

print(cl.get_platforms()[0].version, dev.name, "seed", seed); t0 = time.time()
for t in TYPES:
    fs = formats(t)
    if verbose: print(t, ", ".join(f.name for f in fs))
    for f in fs:
        for fn in (test_basic, test_copy, test_map, test_info): guarded(fn, t, f)
        if f.name in ("R/unorm8", "R/uint16", "RG/uint16", "RGBA/uint16", "RGBA/unorm8", "RGBA/float32", "BGRA/unorm8"):
            for fn in (test_large, test_pairs): guarded(fn, t, f)
        if f.name == "R/float32": guarded(test_border_weight, t, f)
    some = [f for f in fs if f.name in ("RGBA/unorm8", "R/float32", "RGBA/float32", "RGBA/uint8", "R/int32", "BGRA/unorm8", "RG/unorm16", "A/unorm8", "I/float32", "L/unorm8", "RGBA/int16", "R/unorm8", "RGBA/float16", "R/uint16")]
    for f in some:
        for norm, addr, linear, const, ints in itertools.product((0, 1), ("NONE", "CLAMP_TO_EDGE", "CLAMP", "REPEAT", "MIRRORED_REPEAT"), (0, 1), (0, 1), (0, 1)):
            guarded(test_sampler, t, f, norm, addr, linear, const, ints)
if skipped: print("formats not looked at:", "; ".join(sorted(skipped)))
print(f"{count} checks, {sum(map(len, bad.values()))} bad, {time.time() - t0:.0f} s")
for k, v in bad.items(): print(f"  {len(v):5} {k}")
sys.exit(bool(bad))

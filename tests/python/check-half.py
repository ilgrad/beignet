#!/usr/bin/env python3
"""Accuracy of everything OpenCL C can do with half, against the processor.

  check-half.py [-n COUNT] [-o BUILD_OPTIONS] [-v 2|3|4|8|16] [-w 8|16] [-a] [NAME ...]

Functions of one number get all 65536 halves. Operators, conversions and exact
functions must give the same bits; the limits of the others are those of the
OpenCL specification. Prints what is worse, with -a all.
"""
import argparse, math, sys, time
import numpy as np, pyopencl as cl

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("-n", "--count", type=int, default=1 << 19, help="random values for functions of more numbers")
ap.add_argument("-o", "--options", default="")
ap.add_argument("-v", "--vector", type=int, default=1)
ap.add_argument("-w", "--width", type=int, help="items in a hardware thread, usually the compiler decides")
ap.add_argument("-a", "--all", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("names", nargs="*")
a = ap.parse_args()
np.seterr(all="ignore")
rng = np.random.default_rng(a.seed)
V = a.vector if a.vector > 1 else ""
inf, nan = math.inf, math.nan

def single(fn):
    """A function of Python for arrays. Where it raises, the result is what C says: a pole or not a number"""
    def one(*x):
        try: return fn(*x)
        except (ValueError, ZeroDivisionError): return nan
        except OverflowError: return inf
    u = np.frompyfunc(one, fn.__code__.co_argcount if hasattr(fn, "__code__") else 1, 1)
    return lambda *x: u(*[np.asarray(v, np.float64) for v in x]).astype(np.float64)

def rounded(v, mode):
    """double to half"""
    h = v.astype(np.float16); d = h.astype(np.float64)
    up, down = np.nextafter(h, np.float16(inf)), np.nextafter(h, np.float16(-inf))
    if mode == "_rtz": return np.where(np.abs(d) > np.abs(v), np.where(v > 0, down, up), h)
    if mode == "_rtp": return np.where(d < v, up, h)
    if mode == "_rtn": return np.where(d > v, down, h)
    return h

def fma(x, y, z):
    """Rounded to odd first: the sum does not fit into a double"""
    p = x * y; s = p + z; b = s - p; e = (p - (s - b)) + (z - b)
    odd = s.view(np.int64) & 1 | ~np.isfinite(s) | (e == 0) | np.isnan(e)
    return np.where(odd, s, np.nextafter(s, np.where(e > 0, inf, -inf)))

def remquo(x, y):
    r = np.remainder(np.abs(x), np.abs(y)); q = np.floor(np.abs(x) / np.abs(y)) # exact enough for halves
    q = np.rint((np.abs(x) - r) / np.abs(y)); up = (2 * r > np.abs(y)) | ((2 * r == np.abs(y)) & (q % 2 == 1))
    q = np.where(np.isinf(y) | ~np.isfinite(x) | np.isnan(y) | (y == 0), 0, q + up) % 128
    return np.where(np.signbit(x) != np.signbit(y), -q, q) + 0.0

def powr(x, y):
    bad = (x < 0) | np.isnan(x) | np.isnan(y) | ((x == 0) & (y == 0)) | ((x == 1) & np.isinf(y)) | (np.isinf(x) & (y == 0))
    return np.where(bad, nan, np.power(np.abs(x), y))

def rootn(x, n):
    odd = n % 2 == 1; r = np.power(np.abs(x), 1 / n)
    return np.where((n == 0) | ((x < 0) & ~odd), nan, np.where(odd, np.copysign(r, x), r))

F = {}  # name: (arguments, expression, reference, limit in ulp, type of the result)
def f(name, args, limit, ref, expr=None, out="half"):
    F[name] = (args, expr or f"{name}({', '.join('xyz'[:len(args)])})", ref, limit, out)

whole = lambda x: x == np.floor(x)
for n, r in dict(acos=np.arccos, acosh=np.arccosh, asin=np.arcsin, asinh=np.arcsinh, atan=np.arctan, atanh=np.arctanh, cbrt=np.cbrt,
                 cos=np.cos, cosh=np.cosh, exp=np.exp, exp2=np.exp2, expm1=np.expm1, log=np.log, log2=np.log2, log10=np.log10,
                 log1p=np.log1p, sin=np.sin, sinh=np.sinh, tan=np.tan, tanh=np.tanh).items():
    f(n, "x", 2, r)
f("exp10", "x", 2, lambda x: np.power(10., x))
f("erf", "x", 4, single(math.erf)); f("erfc", "x", 4, single(math.erfc))
f("tgamma", "x", 4, lambda x: np.where(x == 0, np.copysign(inf, x), np.where(x == -inf, nan, single(math.gamma)(x))))
f("lgamma", "x", -1, lambda x: np.where(np.isinf(x) | ((x <= 0) & whole(x)), inf, single(math.lgamma)(x)))
f("rsqrt", "x", 1, lambda x: 1 / np.sqrt(x))
f("sinpi", "x", 2, lambda x: np.where(np.isfinite(x) & whole(x), np.copysign(0, x), np.sin(np.fmod(x, 2) * np.pi)))
f("cospi", "x", 2, lambda x: np.where(np.isfinite(x) & ~whole(x) & whole(2 * x), 0, np.cos(np.fmod(x, 2) * np.pi)))
def tanpi(x):
    k = np.mod(np.abs(x), 2)
    r = np.where(k == 0, 0., np.where(k == 1, -0., np.where(k == .5, inf, np.where(k == 1.5, -inf, np.tan(np.fmod(k, 1) * np.pi)))))
    return np.where(np.signbit(x), -r, r)
f("tanpi", "x", 2, tanpi)
f("acospi", "x", 2, lambda x: np.arccos(x) / np.pi)
f("asinpi", "x", 2, lambda x: np.arcsin(x) / np.pi)
f("atanpi", "x", 2, lambda x: np.arctan(x) / np.pi)
f("sincos", "x", 2, np.sin, f"({{half{V} c; sincos(x, &c);}})")
f("sincos.cos", "x", 2, np.cos, f"({{half{V} c; sincos(x, &c); c;}})")
f("degrees", "x", 2, np.degrees); f("radians", "x", 2, np.radians)
for n, r in dict(sqrt=np.sqrt, ceil=np.ceil, floor=np.floor, trunc=np.trunc, rint=np.rint, fabs=np.abs,
                 round=lambda x: np.copysign(np.floor(np.abs(x) + .5), x), sign=lambda x: np.where(np.isnan(x), 0, np.where(x == 0, x, np.sign(x))),
                 logb=lambda x: np.where(x == 0, -inf, np.where(np.isfinite(x), np.frexp(x)[1] - 1., np.abs(x)))).items():
    f(n, "x", 0, r)
f("-x", "x", 0, lambda x: -x, "-x")
f("!x", "x", 0, lambda x: np.where(x == 0, 1 if a.vector == 1 else -1, 0), f"!x", "int" if a.vector == 1 else "short")
low = float(np.float16(1) - np.float16(2**-11))
fr = lambda x: np.where(np.isinf(x), np.copysign(0, x), np.fmin(x - np.floor(x), low) + 0 * x)
f("fract", "x", -2, fr, f"({{half{V} i; fract(x, &i);}})")
f("fract.floor", "x", 0, np.floor, f"({{half{V} i; fract(x, &i); i;}})")
f("modf", "x", 0, lambda x: np.where(np.isinf(x), np.copysign(0, x), np.copysign(x - np.trunc(x), x)), f"({{half{V} i; modf(x, &i);}})")
f("modf.int", "x", 0, np.trunc, f"({{half{V} i; modf(x, &i); i;}})")
f("frexp", "x", 0, lambda x: np.frexp(x)[0], f"({{int{V} e; frexp(x, &e);}})")
f("frexp.exp", "x", 0, lambda x: np.where(np.isfinite(x), np.frexp(x)[1], 0), f"({{int{V} e; frexp(x, &e); select(e, (int{V})0, convert_int{V}(isinf(x) | isnan(x)) {'!= 0' if V else ''});}})", "int")
f("ilogb", "x", 0, lambda x: np.where((x == 0) | np.isnan(x), -2**31, np.where(np.isinf(x), 2**31 - 1, np.frexp(x)[1] - 1)), None, "int")
f("nan", "x", 0, lambda x: x * nan, f"nan(as_ushort{V}(x))")
true = 1 if a.vector == 1 else -1; truth = "int" if a.vector == 1 else "short"
for n, r in dict(isnan=np.isnan, isinf=np.isinf, isfinite=np.isfinite, signbit=np.signbit, isnormal=lambda x: np.isfinite(x) & (np.abs(x) >= 2.**-14)).items():
    f(n, "x", 0, lambda x, r=r: r(x) * true, None, truth)

f("atan2", "xy", 2, np.arctan2); f("atan2pi", "xy", 2, lambda x, y: np.arctan2(x, y) / np.pi)
f("hypot", "xy", 2, np.hypot); f("pow", "xy", 4, np.power); f("powr", "xy", 4, powr)
f("pown", "xi", 4, np.power); f("rootn", "xi", 4, rootn)
f("ldexp", "xi", 0, lambda x, n: np.ldexp(x, np.clip(n, -99, 99).astype(np.int32)))
f("fmod", "xy", 0, np.fmod); f("x%y", "xy", 0, np.fmod, "fmod(x, y)")
f("remainder", "xy", 0, lambda x, y: np.vectorize(lambda p, q: nan if math.isinf(p) or q == 0 or p != p or q != q else math.remainder(p, q))(x, y))
f("remquo", "xy", 0, F["remainder"][2], f"({{int{V} q; remquo(x, y, &q);}})")
f("remquo.quo", "xy", 0, remquo, f"({{int{V} q; remquo(x, y, &q); q;}})", "int")
f("fdim", "xy", 0, lambda x, y: np.where(np.isnan(x) | np.isnan(y), nan, np.where(x > y, x - y, 0.)))
f("copysign", "xy", 0, np.copysign)
f("nextafter", "xy", 0, lambda x, y: np.nextafter(x.astype(np.float16), y.astype(np.float16)))
f("fmin", "xy", -2, np.fmin); f("fmax", "xy", -2, np.fmax)
f("min", "xy", -5, lambda x, y: np.where(y < x, y, x) + 0 * (x + y)); f("max", "xy", -5, lambda x, y: np.where(x < y, y, x) + 0 * (x + y))
mag = lambda big, other: lambda x, y: np.where(big(np.abs(x), np.abs(y)), x, np.where(big(np.abs(y), np.abs(x)), y, other(x, y)))
f("maxmag", "xy", -2, mag(np.greater, np.fmax)); f("minmag", "xy", -2, mag(np.less, np.fmin))
f("step", "xy", 0, lambda x, y: np.where(y < x, 0., 1.))
for op, r in {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}.items():
    f(f"x{op}y", "xy", 0, r, f"x {op} y")
for n, (op, r) in dict(isequal=("==", np.equal), isnotequal=("!=", np.not_equal), isgreater=(">", np.greater), isgreaterequal=(">=", np.greater_equal),
                       isless=("<", np.less), islessequal=("<=", np.less_equal)).items():
    f(n, "xy", 0, lambda x, y, r=r: r(x, y) * true, None, truth)
    f(f"x{op}y", "xy", 0, lambda x, y, r=r: np.where(r(x, y), x, 1), f"x {op} y ? x : (half{V})1")
f("islessgreater", "xy", 0, lambda x, y: ((x < y) | (x > y)) * true, None, truth)
f("isordered", "xy", 0, lambda x, y: ((x == x) & (y == y)) * true, None, truth)
f("isunordered", "xy", 0, lambda x, y: ((x != x) | (y != y)) * true, None, truth)
b16 = lambda x: x.astype(np.float16).view(np.int16)
f("bitselect", "xyz", 0, lambda x, y, z: (b16(x) & ~b16(z) | b16(y) & b16(z)).view(np.float16))
f("select", "xyz", 0, lambda x, y, z: np.where(z > 0, y, x), f"select(x, y, (short{V})(z > 0))" if V else "select(x, y, (short)(z > 0))")
f("fma", "xyz", 0, fma); f("mad", "xyz", 0, lambda x, y, z: fma(x, y, z), "fma(x, y, z)")
f("mix", "xyz", -3, lambda x, y, z: x + (y - x) * z)
f("clamp", "xyz", -5, lambda x, y, z: np.where(z < np.where(x < y, y, x), z, np.where(x < y, y, x)) + 0 * (x + y + z))

MODES = dict(zip(["", "_rte", "_rtz", "_rtp", "_rtn"], [np.trunc, np.rint, np.trunc, np.ceil, np.floor]))
INTS = {t: np.dtype(d) for t, d in dict(char="i1", uchar="u1", short="i2", ushort="u2", int="i4", uint="u4", long="i8", ulong="u8").items()}
for t, d in INTS.items():
    lo, hi = float(np.iinfo(d).min), float(np.iinfo(d).max)
    for m, r in MODES.items():
        f(f"convert_{t}{m}", "x", -4, lambda x, r=r, lo=lo, hi=hi: np.where(np.isnan(x) | (r(x) < lo) | (r(x) > hi), nan, r(x)), f"convert_{t}{V}{m}(x)", t)
        f(f"convert_{t}_sat{m}", "x", -4, lambda x, r=r, lo=lo, hi=hi: np.where(np.isnan(x), 0, np.clip(r(x), lo, hi)), f"convert_{t}{V}_sat{m}(x)", t)
for m in MODES:
    for t in [*INTS, "float", "double"]:
        f(f"convert_half{m}({t})", t, 0, lambda x, m=m: rounded(x.astype(np.float64), m), f"convert_half{V}{m}(x)")
    f(f"vstore_half{m}", "float", 0, lambda x, m=m: rounded(x.astype(np.float64), m), f"({{half{V} h; vstore_half{V}{m}(x, 0, (private half *)&h); h;}})")
for t in "float", "double":
    f(f"convert_{t}", "x", 0, lambda x: x, f"convert_{t}{V}(x)", t)
f("vload_half", "x", 0, lambda x: x, f"vload_half{V}(0, (private half *)&x)", "float")

special = np.array([0, 2**-24, 2**-23, 1023 * 2**-24, 2**-14, 1025 * 2**-24, 2**-12, .1, .5, 1 - 2**-11, 1, 1 + 2**-10, 1.5, 2, 2.5, 3, 7, 10, 11, 16, 127, 128,
                    255, 256, 1023, 1024, 2047, 2048, 32768, 65472, 65504, inf, nan], np.float16)
special = np.concatenate([special, -special])
every = np.arange(65536, dtype=np.uint16).view(np.float16)

def numbers(n):
    """Half of them all bit patterns, half of ordinary size"""
    r = every[rng.integers(0, 65536, n)].copy(); h = n // 2
    r[:h] = ((rng.random(h) + 1) * np.exp2(rng.integers(-6, 6, h)) * rng.choice([-1, 1], h)).astype(np.float16)
    r[np.isnan(r)] = nan  # some functions of C return NaN for a signaling one only
    return rng.permutation(r)

def inputs(name, args):
    if args == "x": return [every]
    n = a.count
    if args in INTS:
        d = INTS[args]; i = np.iinfo(d)
        v = rng.integers(i.min, i.max, n, dtype=d, endpoint=True) >> rng.integers(0, d.itemsize * 8, n).astype(d)
        return [np.concatenate([v, np.array([i.min, i.min + 1, 0, 1, i.max - 1, i.max], d)] + ([np.arange(65400, 65600).astype(d)] if d.itemsize > 2 else []))]
    if args in ("float", "double"):
        d = np.dtype(dict(float="f4", double="f8")[args]); u = d.str.replace("f", "u")
        h = numbers(n).astype(d); mid = h * (1 + np.array(2.**-11, d)) # near and between the halves
        near = (mid.view(u) + rng.integers(-2, 3, n).astype(u)).view(d)
        v = np.concatenate([rng.integers(0, 2**(8 * d.itemsize), n, dtype=u).view(d), h, mid, near, (rng.random(n) * 2.**-22 - 2.**-23).astype(d), (rng.random(n) * 200 + 65400).astype(d),
                            np.array([0., -0., inf, -inf, nan, 65504, 65519.99, 65520, 65536, 1e30, -1e30, 2.**-25, 2.**-26, 1e-30], d)])
        return [np.where(np.abs(v) < np.finfo(np.float32).tiny, np.copysign(0, v), v).astype(d)]  # denormal floats count as 0
    v = [numbers(n) for _ in args]; h = n // 8
    if args[1] == "i": v[1] = np.where(rng.random(n) < .8, rng.integers(-40, 41, n), rng.integers(-2**31, 2**31, n)).astype(np.int32)
    else: v[1][:h] = (b16(v[0][:h]) + rng.integers(-3, 4, h).astype(np.int16)).view(np.float16) * rng.choice([1, 1, -1, .5, 4, 3], h).astype(np.float16)
    if name == "x/y":  # all mantissas: whether the hardware divides well enough
        m = np.arange(1024, 2048).astype(np.float16); v = [np.concatenate([x, g.ravel()]) for x, g in zip(v, np.meshgrid(m, m))]
    if len(args) == 3: v[2][h:3 * h] = (-(v[0].astype(np.float64) * v[1]))[h:3 * h].astype(np.float16)
    grid = [g.ravel() for g in np.meshgrid(*[special if c != "i" else np.array([0, 1, 2, 3, 4, 5, 10, 24, 25, 40, 2**31 - 1, -1, -2, -3, -4, -24, -25, -40, -2**31], np.int32) for c in args])]
    return [np.concatenate([x, g]) for x, g in zip(v, grid)]

ctx = cl.create_some_context(False); q = cl.CommandQueue(ctx); dev = ctx.devices[0]
if "cl_khr_fp16" not in dev.extensions: sys.exit("This device does not calculate with half")
attribute = f"__attribute__((intel_reqd_sub_group_size({a.width}))) " if a.width else ""
TYPES = dict({t: d for t, d in INTS.items()}, half=np.dtype("f2"), float=np.dtype("f4"), double=np.dtype("f8"))

def load(t, c): return f"{t}{V} {c} = " + (f"vload{V}(i, {c.upper()}); " if V else f"{c.upper()}[i]; ")
def error(got, ref, limit, out):
    """In units of the last place of a half. Limits below 0: -1 lgamma, -2 the sign of a zero does not matter, -3 mix, -4 and -5 where the reference is not a number everything is right"""
    if limit == -4: return np.where(np.isnan(ref), 0, got != np.where(np.isnan(ref), 0, ref)) * 1.
    if limit == -5: return np.where(np.isnan(ref), 0, got.astype(np.float64) != ref.astype(np.float16)) * 1.
    if out == "half" and limit in (0, -2): ref = ref.astype(np.float16)
    g, r = got.astype(np.float64), ref.astype(np.float64); same = (g == r) | (np.isnan(g) & np.isnan(r))
    if limit == 0: return ~(same & ((np.signbit(g) == np.signbit(r)) | np.isnan(r) | (out not in ("half", "float", "double")))) * 1.
    if limit == -2: return ~same * 1.
    r16 = ref.astype(np.float16); big = np.isinf(r16) | np.isinf(got)
    ulp = np.exp2(np.maximum(np.frexp(r)[1] - 1, -14) - 10.)
    e = np.abs(np.where(np.isinf(g), np.copysign(65536., g), g) - np.where(np.abs(r) > 65536, np.copysign(65536., r), r)) / np.minimum(ulp, 32)
    e = np.where(same | (r16 == got), 0, e)
    if limit == -1: e = np.where(np.abs(g - r) < 2**-9, 0, e)
    return np.where(np.isnan(g) != np.isnan(r), inf, np.nan_to_num(e, nan=0, posinf=inf))

print(cl.get_platforms()[0].version, dev.name, "| options:", a.options or "none", "| vector", a.vector)
start = time.time(); worse = skipped = tested = 0
for name, (args, expr, reference, limit, out) in F.items():
    if a.names and name not in a.names: continue
    if "double" in (args, out) and "cl_khr_fp64" not in dev.extensions: continue
    kinds = [args] if args in TYPES else ["int" if c == "i" else "half" for c in args]
    text = (f"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n{attribute}kernel void t({', '.join(f'global const {t} *{c}' for t, c in zip(kinds, 'XYZ'))}, global {out} *R) {{ "
            f"size_t i = get_global_id(0); {''.join(load(t, c) for t, c in zip(kinds, 'xyz'))}{out}{V} r = {expr}; {f'vstore{V}(r, i, R)' if V else 'R[i] = r'}; }}")
    try: k = cl.Kernel(cl.Program(ctx, text).build(a.options), "t")
    except cl.Error as e:
        if a.width and "too large" in str(e): skipped += 1; continue
        print(f"{name:24} does not build: {str(e)[:900]}"); worse += 1; continue
    v = inputs(name, args); n = -(-len(v[0]) // a.vector); m = n * a.vector
    v = [np.resize(x, m) for x in v]; got = np.empty(m, TYPES[out])
    b = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x) for x in v]; o = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, got.nbytes)
    k(q, (n,), None, *b, o); cl.enqueue_copy(q, got, o)
    ref = np.asarray(reference(*[x.astype(np.float64) for x in v])); e = error(got, ref, limit, out); tested += 1
    allowed = {-1: 4, -3: 1e9}.get(limit, max(limit, 0)); wrong = e > allowed; worse += bool(wrong.any())
    if wrong.any() or a.all:
        i = np.argmax(e)
        print(f"{name:24} {'BAD ' if wrong.any() else 'ok  '} error {e[i]:8.4g} of {max(limit, 0)} ulp  ({', '.join(repr(x[i].item()) for x in v)}) = {got[i].item()!r}, exact {ref[i].item()!r}"
              + (f"; {wrong.sum()} of {m} too far" if wrong.any() else ""), flush=True)
print(f"{tested} tested, {worse} worse than allowed" + (f", {skipped} too large for this width" if skipped else "") + f", {time.time() - start:.0f} s")
sys.exit(worse > 0)

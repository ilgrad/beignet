#!/usr/bin/env python3
"""Accuracy of the OpenCL math functions against glibc in double precision.

  check-math.py [-s STEP] [-o BUILD_OPTIONS] [-a] [NAME ...]

One-argument functions are tried with every STEPth float (251 unless told
otherwise, 1 = all 4294967296 of them), the others with random and special
values. The limits are those of the OpenCL specification, full profile.
Prints the functions that are worse. With -a prints all and also checks the forms
for vectors of 4, 8 and 16 numbers.
"""
import argparse, ctypes, os, subprocess, sys, tempfile, time
import numpy as np, pyopencl as cl

PI = "3.14159265358979323846"
F = {}  # name: (arguments, OpenCL expression, C expression, limit in ulp)
def f(name, args, limit, ref=None, expr=None):
    F[name] = (args, expr or f"{name}({', '.join('xyz'[:len(args)])})", ref or f"{name}({', '.join('xyz'[:len(args)])})", limit)

for n, l in dict(acos=4, acosh=4, acospi=5, asin=4, asinh=4, asinpi=5, atan=5, atanh=5, atanpi=5, cbrt=2, ceil=0, cos=4, cosh=4,
                 cospi=4, erf=16, erfc=16, exp=3, exp2=3, exp10=3, expm1=3, fabs=0, floor=0, log=3, log2=3, log10=3, log1p=2,
                 logb=0, rint=0, round=0, sin=4, sinh=4, sinpi=4, sqrt=3, tan=5, tanh=5, tanpi=6, tgamma=16, trunc=0).items():
    f(n, "f", l)
f("rsqrt", "f", 2, "1/sqrt(x)")
f("lgamma", "f", 1e9, "lg(x)")
f("lgamma_r.sign", "f", 0, "lgs(x)", "({int s; lgamma_r(x, &s); isfinite(x) && x <= 0 && x == floor(x) ? 0.0f : isfinite(x) ? (float)s : 1.0f;})")
f("degrees", "f", 2, f"x*180/{PI}")
f("radians", "f", 2, f"x*{PI}/180")
f("sign", "f", 0, "isnan(x) ? 0 : x > 0 ? 1 : x < 0 ? -1 : x")
f("1/x", "f", 2.5, "1/x", "1.0f/x")
f("-x", "f", 0, "-x", "-x")
f("fract", "f", 0, "fract(x)", "({float i; fract(x, &i);})")
f("fract.floor", "f", 0, "floor(x)", "({float i; fract(x, &i); i;})")
f("modf", "f", 0, "isinf(x) ? copysign(0, x) : copysign(x-trunc(x), x)", "({float i; modf(x, &i);})")
f("modf.int", "f", 0, "trunc(x)", "({float i; modf(x, &i); i;})")
f("frexp", "f", 0, "({int e; frexp(x, &e);})", "({int e; frexp(x, &e);})")
f("frexp.exp", "f", 0, "({int e; frexp(x, &e); isfinite(x) ? e : 0;})", "({int e; frexp(x, &e); isfinite(x) ? (float)e : 0.0f;})")
f("ilogb", "f", 0, "isfinite(x) && x ? ilogb(x) : 7", "isfinite(x) && (as_int(x) << 1) != 0 ? (float)ilogb(x) : ilogb(x) == (x == 0 ? FP_ILOGB0 : isnan(x) ? FP_ILOGBNAN : INT_MAX) ? 7.0f : -7.0f")
f("sincos", "f", 4, "sin(x)", "({float c; sincos(x, &c);})")
f("sincos.cos", "f", 4, "cos(x)", "({float c; sincos(x, &c); c;})")
for n in "cos exp exp2 exp10 log log2 log10 rsqrt sin sqrt tan recip".split():
    c = {"rsqrt": "1/sqrt(x)", "recip": "1/x"}.get(n, f"{n}(x)")
    f("half_" + n, "f", 8192, c)
    f("native_" + n, "n", *((-2, c) if n in ("sin", "cos") else (8192, c if n != "tan" else "x > .1f && x < 1.4f ? tan(x) : 0",
      n != "tan" and "native_%s(x)" % n or "fabs(x) > .1f && fabs(x) < 1.4f ? native_tan(x) : 0.0f")))
for n in "isnan isinf isfinite isnormal signbit".split():
    f(n, "f", 0, f"!!{n}(x)", f"(float){n}(x)")
for t, lo, hi in (("int", -2**31, 2**31-1), ("uint", 0, 2**32-1), ("short", -2**15, 2**15-1), ("ushort", 0, 65535), ("char", -128, 127), ("uchar", 0, 255)):
    for m, r in (("", "trunc"), ("_rte", "rint"), ("_rtp", "ceil"), ("_rtn", "floor"), ("_rtz", "trunc")):
        f(f"convert_{t}_sat{m}", "f", 0, f"isnan(x) ? 0 : fmin(fmax({r}(x), {lo}.), {hi}.) + 0.",
          f"convert_float(convert_{t}_sat{m}(x))")
f("as int", "f", 0, "(float)as_int(x)", "convert_float(as_int(x))")
f("as uint", "f", 0, "(float)(unsigned)as_int(x)", "convert_float(as_uint(x))")
for m, r in (("rtz", 0), ("rtp", 1), ("rtn", -1), ("rte", 9)):
    f("int " + m, "f", 0, f"dir((double)as_int(x), {r})", f"convert_float_{m}(as_int(x))")
    f("uint " + m, "f", 0, f"dir((double)(unsigned)as_int(x), {r})", f"convert_float_{m}(as_uint(x))")
f("long", "ff", 0, "(float)i64(x, y)", "convert_float(as_long((uint2)(as_uint(x), as_uint(y))))")
f("ulong", "ff", 0, "(float)(unsigned long)i64(x, y)", "convert_float(as_ulong((uint2)(as_uint(x), as_uint(y))))")

for n, l in dict(atan2=6, atan2pi=6, copysign=0, fdim=0, fmax=0, fmin=0, fmod=0, hypot=4, remainder=0, pow=16).items():
    f(n, "ff", l)
f("x+y", "ff", 0, "x+y", "x+y")
f("x-y", "ff", 0, "x-y", "x-y")
f("x*y", "ff", 0, "x*y", "x*y")
f("x/y", "ff", 2.5, "x/y", "x/y")
f("half_divide", "ff", 8192, "x/y")
f("native_divide", "nn", 8192, "x/y")
f("maxmag", "ff", 0, "fabs(x) > fabs(y) ? x : fabs(y) > fabs(x) ? y : fmax(x, y)")
f("minmag", "ff", 0, "fabs(x) < fabs(y) ? x : fabs(y) < fabs(x) ? y : fmin(x, y)")
f("nextafter", "ff", 0, "nextafterf(x, y)")
f("step", "ff", 0, "isnan(x) || isnan(y) ? NAN : y < x ? 0 : 1", "isnan(x) || isnan(y) ? NAN : step(x, y)")
f("powr", "ff", 16, "x < 0 || isnan(x) || isnan(y) ? NAN : (x == 0 && y == 0) || (x == 1 && isinf(y)) || (isinf(x) && y == 0) ? NAN : fabs(pow(x, y))")
f("half_powr", "ff", 8192, F["powr"][2])
f("native_powr", "nn", 8192, "pow(fabs(x), y)", "native_powr(fabs(x), y)")
f("remquo", "ff", 0, "remainder(x, y)", "({int q; remquo(x, y, &q);})")
f("remquo.quo", "ff", 0, "quo(x, y)", "({int q; float r = remquo(x, y, &q); isfinite(r) && fabs(x) < fabs(y)*16777216.0f ? (float)(q < 0 ? -(-q & 127) : (q & 127)) : 0.0f;})")
for n, c in {"isequal": "==", "isnotequal": "!=", "isgreater": ">", "isgreaterequal": ">=", "isless": "<", "islessequal": "<="}.items():
    f(n, "ff", 0, f"x {c} y", f"(float){n}(x, y)")
f("islessgreater", "ff", 0, "x < y || x > y", "(float)islessgreater(x, y)")
f("isordered", "ff", 0, "x == x && y == y", "(float)isordered(x, y)")
f("isunordered", "ff", 0, "x != x || y != y", "(float)isunordered(x, y)")
f("ldexp", "fi", 0, "ldexp(x, as_int(y))", "ldexp(x, as_int(y))")
f("pown", "fi", 16, "pown_(x, as_int(y))", "pown(x, as_int(y))")
f("rootn", "fi", 16, "rootn_(x, as_int(y))", "rootn(x, as_int(y))")

f("fma", "fff", 0, "fabs(x*y+z) < FLT_MIN ? x*y+z : fmaf(x, y, z)")
f("mad", "fff", -1, "x*y+z")
f("mix", "nnu", -2, "x+(y-x)*z")
f("clamp", "fff", 0, "y <= z ? fmin(fmax(x, y), z) : 0", "y <= z ? clamp(x, y, z) : 0")
f("smoothstep", "nnn", -2, "x < y ? ({double t = fmin(fmax((z-x)/(y-x), 0), 1); t*t*(3-2*t);}) : 0", "x < y ? smoothstep(x, y, z) : 0")

C = r"""
#define _GNU_SOURCE
#include <math.h>
#include <string.h>
#include <float.h>
typedef struct { double err; long bad, special, sign; float x[4], sx[4], zx[4]; double ref, sref; } res;
static inline int as_int(double d) { float f = d; int i; memcpy(&i, &f, 4); return i; }
static inline double lg(double x) { int s; return lgamma_r(x, &s); }
static inline double lgs(double x) { int s = 0; if (isnan(x) || isinf(x)) return 1; if (x <= 0 && x == floor(x)) return 0; lgamma_r(x, &s); return s; }
static inline double fract(double x) { if (isinf(x)) return copysign(0, x); double r = x - floor(x); return isnan(x) ? x : r > 0x1.fffffep-1 ? 0x1.fffffep-1 : r; }
static inline long i64(float x, float y) { unsigned a, b; memcpy(&a, &x, 4); memcpy(&b, &y, 4); return (long)((unsigned long)b << 32 | a); }
static inline double dir(double v, int mode) {
  float f = (float)v;
  if (mode == 0) mode = v > 0 ? -1 : 1;
  if (mode == 1 && f < v) f = nextafterf(f, INFINITY);
  if (mode == -1 && f > v) f = nextafterf(f, -INFINITY);
  return f;
}
static inline double quo(double x, double y) {
  double r = remainder(x, y); if (!isfinite(r) || isinf(y) || !(fabs(x) < fabs(y)*16777216.0)) return 0;
  double q = rint((x - r) / y); return copysign(fmod(fabs(q), 128), q) + 0.0;
}
static inline double pown_(double x, int n) { return pow(x, n); }
static inline double rootn_(double x, int n) {
  if (n == 0 || isnan(x) || (x < 0 && !(n & 1))) return NAN;
  if (x == 0) return n > 0 ? (n & 1 ? x : 0.0) : (n & 1 ? copysign(INFINITY, x) : INFINITY);
  long double r = powl(fabsl((long double)x), 1.0L / n); return x < 0 ? -(double)r : (double)r;
}
static inline float ftz(float x) { return fabsf(x) < FLT_MIN ? copysignf(0, x) : x; }
/* < 0: a special value is wrong */
static inline double error(double ref, float got, double lim) {
  if (isnan(ref)) return isnan(got) ? 0 : -1;
  if (isnan(got)) return -1;
  if (got == (float)ref) return isinf(got) || got == ref ? 0 : fabs(got - ref) / ldexp(1, (fabs(ref) < FLT_MIN ? -126 : ilogb(ref)) - 23);
  if (isinf(ref)) return -1;
  if (got == 0 && fabs(ref) < FLT_MIN) return 0;
  double g = isinf(got) ? copysign(0x1p128, got) : got;
  int e = fabs(ref) < FLT_MIN ? -126 : ilogb(ref); if (e > 127) e = 127;
  double err = fabs(g - ref) / ldexp(1, e - 23);
  if (lim == 0) return (fabs(ref) < FLT_MIN && fabs(got) < FLT_MIN) || err > 1 ? err : 1;
  return err;
}
#define CHECK(ID, REF) \
static inline double ref_##ID(float fx, float fy, float fz) { double x = fx, y = fy, z = fz; (void)y; (void)z; return REF; } \
void chk_##ID(const float *X, const float *Y, const float *Z, const float *G, long n, double lim, int ints, res *out) { \
  _Pragma("omp parallel") { res r = {0}; \
  _Pragma("omp for schedule(static, 65536)") for (long i = 0; i < n; i++) { \
    float x = X[i], y = Y[i], z = Z[i], g = G[i]; double v = ref_##ID(x, y, z), l = lim, e; \
    if (lim == -1) { double p = fabs((double)x * y); float a = (float)x * y + z; if (g == a || (isnan(g) && isnan(a)) || p > FLT_MAX || fabs(z) > FLT_MAX) continue; \
      /* the hardware rounds only at the end, or twice */ e = fmin(error(fmaf(x, y, z), g, 0), error(a, g, 0)); l = 0; if (g == 0 && fabs((double)x * y + ftz(z)) < FLT_MIN) e = 0; } \
    else if (lim == -2) { e = fabs(g - v) <= 1e-3 * fmax(1, fmax(fabs(x), fabs(y))) ? 0 : 1e9; l = 0; } \
    else e = error(v, g, lim); \
    if ((e < 0 || e > l) || (lim == 0 && e >= 1)) for (int m = 1; m < 8; m++) { \
      float a = m & 1 ? ftz(x) : x, b = m & 2 && ints < 2 ? ftz(y) : y, c = m & 4 ? ftz(z) : z; \
      if (as_int(a) == as_int(x) && as_int(b) == as_int(y) && as_int(c) == as_int(z)) continue; \
      double w = lim == -1 ? fmaf(a, b, c) : ref_##ID(a, b, c), d = error(w, g, lim); if (d >= 0 && (e < 0 || d < e)) { e = d; v = w; } } \
    if (lim == 0 && e > 0 && e < 1) e = 0; \
    if (e < 0) { if (!r.special++) { r.sx[0] = x; r.sx[1] = y; r.sx[2] = z; r.sx[3] = g; r.sref = v; } continue; } \
    if (g == 0 && v == 0 && !signbit(g) != !signbit(v) && (x == 0 || fabsf(x) >= FLT_MIN)) { if (!r.sign++) { r.zx[0] = x; r.zx[1] = y; r.zx[2] = z; r.zx[3] = g; } } \
    if (e > l) r.bad++; \
    if (e > r.err) { r.err = e; r.x[0] = x; r.x[1] = y; r.x[2] = z; r.x[3] = g; r.ref = v; } } \
  _Pragma("omp critical") { \
    if (r.err > out->err) { out->err = r.err; memcpy(out->x, r.x, 16); out->ref = r.ref; } \
    if (r.special && !out->special) { memcpy(out->sx, r.sx, 16); out->sref = r.sref; } \
    if (r.sign && !out->sign) memcpy(out->zx, r.zx, 16); \
    out->bad += r.bad; out->special += r.special; out->sign += r.sign; } } }
"""

class Res(ctypes.Structure):
    _fields_ = [("err", ctypes.c_double), ("bad", ctypes.c_long), ("special", ctypes.c_long), ("sign", ctypes.c_long),
                ("x", ctypes.c_float*4), ("sx", ctypes.c_float*4), ("zx", ctypes.c_float*4), ("ref", ctypes.c_double), ("sref", ctypes.c_double)]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("-s", "--step", type=int, default=251)
ap.add_argument("-o", "--options", default="")
ap.add_argument("-a", "--all", action="store_true")
ap.add_argument("-n", "--count", type=int, default=1 << 23, help="random values for two and three arguments")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("names", nargs="*")
a = ap.parse_args()
names = [n for n in F if not a.names or n in a.names]

tmp = tempfile.TemporaryDirectory()
src, lib = tmp.name + "/ref.c", tmp.name + "/ref.so"
open(src, "w").write(C + "".join(f"CHECK({i}, ({F[n][2]}))\n" for i, n in enumerate(names)))
subprocess.run(["gcc", "-O2", "-fopenmp", "-ffp-contract=off", "-fno-builtin-lgamma_r", "-shared", "-fPIC", "-w", src, "-o", lib, "-lm"], check=True)
ref = ctypes.CDLL(lib)

ctx = cl.create_some_context(False); q = cl.CommandQueue(ctx)
rng = np.random.default_rng(a.seed)
CH = 1 << 24
special = np.array([0, 1e-45, 1.1754942e-38, 1.1754944e-38, 1e-30, 0.5, 0.99999994, 1, 1.0000001, 1.5, 2, 2.5, 3, 4, 7, 100, 127, 128, 149, 8388607.5, 8388608, 8388609,
                    16777215, 16777216, 2147483648, 4294967296, 1e30, 1.7014118e38, 3.4028235e38, np.inf, np.nan], np.float32)
special = np.concatenate([special, -special])

def floats(n, kind):
    r = rng.integers(0, 1 << 32, n, dtype=np.uint32).view(np.float32).copy()
    if kind == "n":     # ordinary numbers, for native_ functions
        r = (rng.random(n, np.float32) * 2 - 1) * np.exp2(rng.integers(-8, 8, n)).astype(np.float32)
    if kind == "u":
        r = rng.random(n, np.float32)
    if kind == "i":
        r = np.where(rng.random(n) < .7, rng.integers(-40, 41, n), rng.integers(-2**31, 2**31, n) >> rng.integers(0, 31, n)).astype(np.int32).view(np.float32).copy()
    return r

def inputs(name, args):
    if len(args) == 1:
        if args == "n":
            yield [np.abs(floats(a.count, "n"))]; return
        near = (special.view(np.uint32)[:, None] + np.arange(-300, 300, dtype=np.int64)).astype(np.uint32).ravel().view(np.float32)
        whole = np.arange(-70000, 70000, dtype=np.float32)
        yield [np.concatenate([near, whole, whole / 2, whole / 4, whole * np.float32(np.pi / 2)])]
        for s in range(0, 1 << 32, CH * a.step):
            yield [np.arange(s, min(s + CH * a.step, 1 << 32), a.step, dtype=np.uint64).astype(np.uint32).view(np.float32)]
        return
    n = a.count; v = [floats(n, k) for k in args]
    with np.errstate(all="ignore"):
        if args[0] == "f":
            h = n // 2; x, y = v[0], v[1]
            x[:h] = floats(h, "n")
            if args[1] == "f":
                y[:h] = floats(h, "n"); d = h // 4
                y[:d] = (x[:d].view(np.int32) + rng.integers(-9, 10, d, dtype=np.int32)).view(np.float32) * rng.choice(np.array([1, 1, -1, .5, 4], np.float32), d)
                if "pow" in name:
                    x[:h] = np.abs(x[:h]); y[:h] = rng.random(h) * 280 - 150; y[:h] /= np.log2(x[:h]); x[:h:9] *= -1; y[::9] = np.rint(y[::9])
                    y[1:h:9] = np.rint(y[1:h:9] * 2) / 2
            elif name in ("pown",):
                k = v[1].view(np.int32); k[:h] = np.clip(np.nan_to_num((rng.random(h) * 280 - 150) / np.log2(np.abs(x[:h])), nan=1, posinf=1, neginf=1), -2e9, 2e9)
            if args[1] == "f":        # also numbers near the smallest normal one
                e = n // 32; y[-e:] = np.exp2(rng.random(e) * 8 - 128).astype(np.float32); x[-e // 2:] = np.exp2(rng.random(e // 2 + e % 2) * 12 - 128).astype(np.float32)
            if len(args) == 3:
                z = v[2]; z[:h] = floats(h, "n"); z[:d] = (-(x[:d] * y[:d])).view(np.int32) .__add__(rng.integers(-3, 4, d, dtype=np.int32)).view(np.float32)
                z[d:2*d] = -(x[d:2*d] * y[d:2*d]) * np.exp2(rng.integers(-30, 30, d)).astype(np.float32)
                e = 3 * n // 4; z[h:e] = -(x[h:e] * y[h:e])
            yield v
            lists = [special if k == "f" else np.array([0, 1, 2, 3, 4, 5, 23, 24, 126, 127, 128, 149, 150, 151, 254, 300, 2**24 + 1, 2**31 - 1, -1, -2, -3, -4, -23, -126, -127, -149, -150, -278, -2**31, -2**31 + 1], np.int32).view(np.float32) for k in args]
            yield [g.ravel().copy() for g in np.meshgrid(*lists)]
        else:
            yield v

print(cl.get_platforms()[0].version, ctx.devices[0].name, "| options:", a.options or "none", "| step", a.step)
t0 = time.time(); worse = 0
EITHER_ZERO = {"clamp", "minmag"}  # functions that may return a zero of either sign
for i, name in enumerate(names):
    args, expr, _, limit = F[name]
    body = "".join(f"float {c} = {c.upper()}[i]; " for c in "xyz"[:len(args)])
    text = "kernel void t(%s, global float *R) { size_t i = get_global_id(0); %s R[i] = %s; }" % (", ".join(f"global const float *{c.upper()}" for c in "xyz"[:len(args)]), body, expr)
    try:
        k = cl.Kernel(cl.Program(ctx, text).build(a.options), "t")
    except cl.Error as e:
        print(f"{name:20} does not build: {str(e)[:300]}"); worse += 1; continue
    r = Res(); total = 0
    for v in inputs(name, args):
        n = len(v[0]); got = np.empty(n, np.float32); total += n
        b = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x) for x in v]; o = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, 4 * n)
        k(q, (n,), None, *b, o); cl.enqueue_copy(q, got, o)
        w = v + [v[0]] * (3 - len(v)) if len(v) > 2 else v + [np.zeros(n, np.float32)] * (3 - len(v))
        p = [x.ctypes.data_as(ctypes.c_void_p) for x in w + [got]]
        getattr(ref, f"chk_{i}")(*p, ctypes.c_long(n), ctypes.c_double(limit), 2 if "i" in args else 0, ctypes.byref(r))
    bad = r.bad or r.special or (r.sign and name not in EITHER_ZERO); worse += bool(bad)
    if bad or a.all:
        m = len(args); show = lambda x: ", ".join(str(np.array(x[j:j+1], np.float32).view(np.int32)[0]) if args[j] == "i" else "%.9g" % x[j] for j in range(m))
        s = f"{name:20} {'BAD ' if bad else 'ok  '} error {r.err:10.4g} of {limit:g} ulp"
        if r.err: s += f"  ({show(r.x)}) = {r.x[3]:.9g}, exact {r.ref:.10g}"
        if r.bad: s += f"; {r.bad} of {total} too far"
        if r.special: s += f"; {r.special} special: ({show(r.sx)}) = {r.sx[3]:.9g}, not {r.sref:.9g}"
        if r.sign: s += f"; {r.sign} zeros with the other sign: ({show(r.zx)}) = {r.zx[3]:g}"
        print(s, flush=True)

def run(text, n, *arrays, out=1):
    k = cl.Kernel(cl.Program(ctx, text).build(a.options), "t"); o = np.empty((n, out), np.float32); b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, o.nbytes)
    k(q, (n,), None, *[cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=x) for x in arrays], b); cl.enqueue_copy(q, o, b); return o

if not a.names:           # vector forms must give the same as the scalar ones
    N = 16 * 4096; plain = [n for n in names if F[n][1] == f"{n}({', '.join('xyz'[:len(F[n][0])])})"]; forms = 0
    for name in plain:
        args = F[name][0]; v = [floats(N, "n") if j % 2 and k == "f" else floats(N, k) for j, k in enumerate(args)]
        ty = ["int" if k == "i" else "float" for k in args]; par = ", ".join(f"global const {t} *{c}" for t, c in zip(ty, "XYZ"))
        call = lambda w: f"{name}({', '.join(f'vload{w}(i, {c})' if w > 1 else c + '[i]' for c in 'XYZ'[:len(args)])})"
        fold = lambda w: "\n".join(f"R[i*{w}+{j}] = v.s{j:x};" for j in range(w))
        one = run(f"kernel void t({par}, global float *R) {{ size_t i = get_global_id(0); R[i] = {call(1)}; }}", N, *v)
        for w in (2, 3, 4, 8, 16) if a.all else (2, 3):
            n = N // w; got = run(f"kernel void t({par}, global float *R) {{ size_t i = get_global_id(0); float{w} v = {call(w)}; {fold(w)} }}", n, *v, out=w).ravel(); r = one.ravel()[:n * w]; forms += 1
            ne = (got.view(np.int32) != r.view(np.int32)) & ~(np.isnan(got) & np.isnan(r)) & ~((got == 0) & (r == 0))
            if ne.any(): j = np.nonzero(ne)[0][0]; worse += 1; print(f"{name}{w}: {ne.sum()} of {len(ne)} differ from the scalar form: ({', '.join(str(x[j]) for x in v)}) = {got[j]!r}, scalar {r[j]!r}")
    # relational functions: all the results of a kernel are in use at the same time
    x, y = (np.where(np.abs(v) < 2**-126, np.float32(0), v) for v in (floats(N, "f"), floats(N, "f"))); nan = np.isnan(x) | np.isnan(y)
    with np.errstate(invalid="ignore"):
        relational = dict(isequal=x == y, isnotequal=x != y, isgreater=x > y, isgreaterequal=x >= y, isless=x < y, islessequal=x <= y,
                          islessgreater=(x < y) | (x > y), isordered=~nan, isunordered=nan)
    for name, exact in relational.items():
        for w in (2, 3, 4, 8, 16):
            n = N // w; got = run(f"kernel void t(global const float *X, global const float *Y, global float *R) {{ size_t i = get_global_id(0); int{w} v = {name}(vload{w}(i, X), vload{w}(i, Y)); "
                                  + "".join(f"R[i*{w}+{j}] = v.s{j:x};" for j in range(w)) + " }", n, x, y, out=w).ravel(); forms += 1
            ne = got != -exact[:n * w].astype(np.float32)
            if ne.any(): j = np.nonzero(ne)[0][0]; worse += 1; print(f"{name}{w}: {ne.sum()} of {len(ne)} wrong: ({x[j]}, {y[j]}) = {got[j]}")
    # geometric functions
    ulp = lambda x: np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(x), 1e-45))), -126) - 23)
    for w, wide in ((2, 0), (3, 0), (4, 0), (2, 1), (3, 1), (4, 1)):
        n = 1 << 18; scale = np.exp2(rng.integers(-100 if wide else -60, 125 if wide else 61, (n, 1)) * rng.integers(0, 2, (n, 1))).astype(np.float32); u = (rng.random((n, w), np.float32) * 2 - 1) * scale; v = (rng.random((n, w), np.float32) * 2 - 1) * scale
        d, e = u.astype(np.float64), v.astype(np.float64); L = np.sqrt((d * d).sum(1)); big = np.maximum(np.abs(d).max(1), np.abs(e).max(1))
        kern = lambda x, o=1: run(f"kernel void t(global const float *X, global const float *Y, global float *R) {{ size_t i = get_global_id(0); float{w} x = vload{w}(i, X), y = vload{w}(i, Y); " + (f"R[i] = {x};" if o == 1 else f"float{w} r = {x}; " + "".join(f"R[i*{w}+{j}] = r.s{j};" for j in range(w))) + " }", n, u, v, out=o).astype(np.float64)
        diff = (u - v).astype(np.float64); D = np.sqrt((diff * diff).sum(1))
        tests = [("length", kern("length(x)")[:, 0], L, (2.75 + .5 * w) * ulp(L)), ("distance", kern("distance(x, y)")[:, 0], D, (2.5 + 2 * w) * ulp(D)), ("dot", kern("dot(x, y)")[:, 0], (d * e).sum(1), big * big * (2 * w - 1) * 1.1920929e-7 + 1.2e-38 * 2 * w),
                 ("normalize", kern("normalize(x)", w), d / L[:, None], (2 + w) * ulp(d / L[:, None]))]
        if wide: tests = [t for t in tests if t[0] != "dot"]   # products of these numbers are too large
        elif w > 2: c = np.cross(d[:, :3], e[:, :3]); tests.append(("cross", kern("cross(x, y)", w)[:, :3], c, (big * big * 3 * 1.1920929e-7 + 1.2e-38 * 2 * w)[:, None] * np.ones(3)))
        for name, got, exact, tol in tests:
            wrong = ~(np.abs(got - exact) <= tol); forms += 1
            if wrong.any(): j = np.nonzero(wrong)[0][0]; worse += 1; print(f"{name} float{w}: {wrong.sum()} of {wrong.size} too far: x {u[j]}, y {v[j]}: {got[j]}, exact {exact[j]}")
    print(f"{forms} vector forms checked")
print(f"{len(names)} functions, {worse} worse than allowed, {time.time() - t0:.0f} s")
sys.exit(bool(worse))

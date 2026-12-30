#!/usr/bin/env python3
"""Accuracy of everything OpenCL C can do with double, against glibc.

  check-double.py [-n COUNT] [-o BUILD_OPTIONS] [-w 8|16] [-a] [NAME ...]

Operators, conversions and exact functions must give the same bits as the
processor. The others are compared with long double; the limits are those of the
OpenCL specification. Prints the functions that are worse, with -a all.
"""
import argparse, ctypes, itertools, os, subprocess, sys, tempfile, time
import numpy as np, pyopencl as cl

EXACT = 0
F = {}  # name: (arguments, OpenCL expression, C expression, limit in ulp)
def f(name, args, limit, ref=None, expr=None):
    call = f"{name}({', '.join('xyz'[:len(args)])})"
    F[name] = (args, expr or call, ref or (call if limit == EXACT else call.replace("(", "l(", 1)), limit)

for n, l in dict(acos=4, acosh=4, asin=4, asinh=4, atan=5, atanh=5, cbrt=2, cos=4, cosh=4, erf=16, erfc=16, exp=3, exp2=3,
                 expm1=3, log=3, log2=3, log10=3, log1p=2, sin=4, sinh=4, tan=5, tanh=5, tgamma=16).items():
    f(n, "x", l)
f("exp10", "x", 3, "exp10l(x)")
f("rsqrt", "x", 2, "x == 0 ? copysignl(INFINITY, x) : 1/sqrtl(x)")
f("sinpi", "x", 4, "sin_pi(x)")
f("cospi", "x", 4, "cos_pi(x)")
f("tanpi", "x", 6, "tan_pi(x)")
f("acospi", "x", 5, "acosl(x)/PI")
f("asinpi", "x", 5, "asinl(x)/PI")
f("atanpi", "x", 5, "atanl(x)/PI")
f("sincos", "x", 4, "sinl(x)", "({double c; sincos(x, &c);})")
f("sincos.cos", "x", 4, "cosl(x)", "({double c; sincos(x, &c); c;})")
f("lgamma", "x", -1, "lg(x)")
f("lgamma_r.sign", "x", EXACT, "lgs(x)", "({int s; lgamma_r(x, &s); isfinite(x) ? (double)s : 1.0;})")
f("degrees", "x", 2, "x*(180/PI)")
f("radians", "x", 2, "x*(PI/180)")
for n in "sqrt ceil floor trunc rint round fabs logb".split():
    f(n, "x", EXACT)
f("sign", "x", EXACT, "isnan(x) ? 0 : x > 0 ? 1 : x < 0 ? -1 : x")
f("-x", "x", EXACT, "-x", "-x")
f("fract", "x", EXACT, "fract(x)", "({double i; fract(x, &i);})")
f("fract.floor", "x", EXACT, "floor(x)", "({double i; fract(x, &i); i;})")
f("modf", "x", EXACT, "isinf(x) ? copysign(0, x) : copysign(x - trunc(x), x)", "({double i; modf(x, &i);})")
f("modf.int", "x", EXACT, "trunc(x)", "({double i; modf(x, &i); i;})")
f("frexp", "x", EXACT, "({int e; frexp(x, &e);})", "({int e; frexp(x, &e);})")
f("frexp.exp", "x", EXACT, "({int e; frexp(x, &e); isfinite(x) ? e : 0;})", "({int e; frexp(x, &e); isfinite(x) ? (double)e : 0;})")
f("ilogb", "x", EXACT, "x == 0 || isnan(x) ? INT_MIN : isinf(x) ? INT_MAX : ilogb(x)", "(double)ilogb(x)")
f("nan", "x", EXACT, "NAN", "nan(as_ulong(x))")
for n in "isnan isinf isfinite isnormal signbit".split():
    f(n, "x", EXACT, f"!!{n}(x)", f"(double){n}(x)")

for n, l in dict(atan2=6, hypot=4).items():
    f(n, "xy", l)
f("pow", "xy", 16, "isinf(x) ? pow(x, y) : powl(x, y)")  # powl(-inf, -2^63) is wrong in glibc
f("atan2pi", "xy", 6, "atan2l(x, y)/PI")
f("powr", "xy", 16, "x < 0 || isnan(x) || isnan(y) || (x == 0 && y == 0) || (x == 1 && isinf(y)) || (isinf(x) && y == 0) ? NAN : powl(fabsl(x), y)")
f("pown", "xi", 16, "powl(x, (int)y)", "pown(x, (int)y)")
f("rootn", "xi", 16, "root(x, (int)y)", "rootn(x, (int)y)")
f("ldexp", "xi", EXACT, "ldexp(x, (int)y)", "ldexp(x, (int)y)")
for n in "fmod remainder fdim copysign nextafter".split():
    f(n, "xy", EXACT)
f("fmin", "xy", EXACT, "isnan(x) || y < x ? y : x")
f("fmax", "xy", EXACT, "isnan(x) || y > x ? y : x")
f("min", "xy", EXACT, "y < x ? y : x")
f("max", "xy", EXACT, "x < y ? y : x")
f("maxmag", "xy", EXACT, "fabs(x) > fabs(y) ? x : fabs(y) > fabs(x) ? y : isnan(x) || y > x ? y : x")
f("minmag", "xy", EXACT, "fabs(x) < fabs(y) ? x : fabs(y) < fabs(x) ? y : isnan(x) || y < x ? y : x")
f("step", "xy", EXACT, "y < x ? 0 : 1")
f("remquo", "xy", EXACT, "remainder(x, y)", "({int q; remquo(x, y, &q);})")
f("remquo.quo", "xy", EXACT, "quo(x, y)", "({int q; remquo(x, y, &q); (double)q;})")
for op in "+-*/":
    f(f"x{op}y", "xy", EXACT, f"x{op}y", f"x{op}y")
f("x%y", "xy", EXACT, "fmod(x, y)", "fmod(x, y)")
for n, c in {"isequal": "==", "isnotequal": "!=", "isgreater": ">", "isgreaterequal": ">=", "isless": "<", "islessequal": "<="}.items():
    f(n, "xy", EXACT, f"x {c} y", f"(double){n}(x, y)")
    f(f"x{c}y", "xy", EXACT, f"x {c} y ? x : 1", f"x {c} y ? x : 1")
f("islessgreater", "xy", EXACT, "x < y || x > y", "(double)islessgreater(x, y)")
f("isordered", "xy", EXACT, "x == x && y == y", "(double)isordered(x, y)")
f("isunordered", "xy", EXACT, "x != x || y != y", "(double)isunordered(x, y)")
f("bitselect", "xyz", EXACT, "bits((l(x) & ~l(z)) | (l(y) & l(z)))")
f("select", "xyz", EXACT, "l(z) < 0 ? y : x", "select(x, y, (long)(as_long(z) < 0))")
f("fma", "xyz", EXACT)
f("mad", "xyz", EXACT, "fma(x, y, z)")
f("mix", "xyz", EXACT, "fma(y - x, z, x)")
f("clamp", "xyz", EXACT, "({double a = x < y ? y : x; z < a ? z : a;})")

# Conversions. The integer comes from the bits of y, so all sizes occur.
MODES = {"": None, "_rte": "FE_TONEAREST", "_rtz": "FE_TOWARDZERO", "_rtp": "FE_UPWARD", "_rtn": "FE_DOWNWARD"}
for t, bits in dict(char=8, uchar=8, short=16, ushort=16, int=32, uint=32, long=64, ulong=64).items():
    c = ("u" if t[0] == "u" else "") + f"int{bits}_t"
    low = 0 if t[0] == "u" else -2**(bits - 1)
    high = 2**(bits - (t[0] != "u"))
    for m, r in dict(zip(MODES, "trunc rint trunc ceil floor".split())).items():
        inside = f"({{double r = {r}(x); r >= {high}. || r < {low}. || isnan(r) ? 0 : (double)({c})r;}})"
        f(f"convert_{t}{m}", "x", EXACT, inside, f"({{double r = {r}(x); r >= {float(high).hex()} || r < {float(low).hex()} || isnan(r) ? 0 : convert_double(convert_{t}{m}(x));}})")
        f(f"convert_{t}_sat{m}", "x", EXACT, f"isnan(x) ? 0 : {r}(x) >= {high}. ? (double)({c})({high}ull - 1) : {r}(x) <= {low}. ? {low}. : (double)({c}){r}(x)", f"convert_double(convert_{t}_sat{m}(x))")
    if bits < 64:
        f(f"double({t})", "x", EXACT, f"({c})l(x)", f"convert_double(({t})as_long(x))")
for m, r in MODES.items():
    r = r or "FE_TONEAREST"
    f(f"convert_float{m}", "x", EXACT, f"rounded({r}, (float)v, x)", f"(double)convert_float{m}(x)")
    f(f"convert_double{m}(long)", "xi", EXACT, f"rounded({r}, (double)v, l(x) >> ((int)y & 63))", f"convert_double{m}(as_long(x) >> ((int)y & 63))")
    f(f"convert_double{m}(ulong)", "xi", EXACT, f"rounded({r}, (double)v, (unsigned long)l(x) >> ((int)y & 63))", f"convert_double{m}(as_ulong(x) >> ((int)y & 63))")
    f(f"vstore_half{m}", "x", EXACT, f"rounded({r}, (double)(_Float16)v, x)", f"({{private short s; vstore_half{m}(x, 0, (private half *)&s); (double)vload_half(0, (private half *)&s);}})")
f("double(float)", "x", EXACT, "(double)as_float(l(x) >> 32)", "(double)as_float((uint)(as_ulong(x) >> 32))")

C = r"""
#define _GNU_SOURCE
#include <math.h>
#include <string.h>
#include <float.h>
#include <fenv.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#define PI 3.14159265358979323846264338327950288L
typedef struct { double err; long bad; double x[4]; double ref; } res;
static inline long l(double x) { long r; memcpy(&r, &x, 8); return r; }
static inline double bits(long x) { double r; memcpy(&r, &x, 8); return r; }
static inline float as_float(unsigned x) { float r; memcpy(&r, &x, 4); return r; }
#define rounded(MODE, TO, X) ({ volatile __typeof__(X) v = X; fesetround(MODE); volatile double r = TO; fesetround(FE_TONEAREST); r; })
static inline long double turn(double x, int *n) { double a = fmod(fabs(x), 2), k = rint(2 * a); *n = (int)k & 3; return (a - k / 2) * PI; }
static inline long double sin_n(long double r, int n) { long double v = n & 1 ? cosl(r) : sinl(r); return v == 0 ? 0 : n & 2 ? -v : v; }
static inline long double sin_pi(double x) { int n; long double r = turn(x, &n); return copysignl(1, x) * sin_n(r, n); }
static inline long double cos_pi(double x) { int n; long double r = turn(x, &n); return sin_n(r, (n + 1) & 3); }
static inline long double tan_pi(double x) { return sin_pi(x) / cos_pi(x); }
static inline long double lg(double x) { int s; return lgammal_r(x, &s); }
static inline double lgs(double x) { int s = 1; if (!isfinite(x)) return 1; if (x < 0 && x == floor(x)) return 0; if (x == 0) return signbit(x) ? -1 : 1; lgamma_r(x, &s); return s; }
static inline double fract(double x) { if (isinf(x)) return copysign(0, x); if (x == 0) return x; double r = x - floor(x); return r >= 1 ? 0x1.fffffffffffffp-1 : r; }
static inline double quo(double x, double y) { int q = 0; double r = remquo(x, y, &q); if (isnan(r)) return 0;
  /* glibc gives 3 bits only */ unsigned long m = 0; double a = fabs(x), b = fabs(y); if (isinf(b)) return 0;
  if (b <= DBL_MAX / 256) { a = fmod(a, 128 * b); for (int i = 6; i >= 0; i--) if (a >= ldexp(b, i)) { a -= ldexp(b, i); m |= 1ul << i; } }
  else for (; a >= b; m++) a -= b;
  if (a > b - a || (a == b - a && m & 1)) m++;
  m &= 127; return signbit(x) != signbit(y) ? -(double)m + 0.0 : m; }
static inline long double root(double x, int n) {
  if (n == 0 || isnan(x) || (x < 0 && !(n & 1))) return NAN;
  if (x == 0) return n > 0 ? (n & 1 ? x : 0.0) : (n & 1 ? copysign(INFINITY, x) : INFINITY);
  if (isinf(x)) return n > 0 ? x : copysign(0, x);
  long double r = powl(fabsl((long double)x), 1.0L / n); /* 1/n is rounded: one step of Newton */
  if (abs(n) < 1 << 20) r *= 1 + (fabsl((long double)x) / powl(r, n) - 1) / n;
  return copysignl(r, x);
}
static inline double error(long double ref, double got, double lim) {
  /* lgamma: near its zeros only the absolute error is small */
  if (lim == -1 && fabsl(got - ref) < 0x1p-48) return 0;
  if (isnan(ref) || isnan(got)) return isnan(ref) && isnan(got) ? 0 : INFINITY;
  if (got == (double)ref && (isinf(got) || got != 0)) return isinf(got) ? 0 : fabsl(got - ref) / ldexpl(1, (fabsl(ref) < DBL_MIN ? -1022 : ilogbl(ref)) - 52);
  if (got == 0 && ref == 0) return !signbit(got) == !signbit(ref) ? 0 : INFINITY;
  if (isinf(ref) && fabsl(ref) > DBL_MAX) return INFINITY;
  long double g = isinf(got) ? copysignl(0x1p1024L, got) : got;
  int e = fabsl(ref) < DBL_MIN ? -1022 : ilogbl(ref); if (e > 1023) e = 1023;
  double err = fabsl(g - ref) / ldexpl(1, e - 52);
  return err;
}
#define CHECK(ID, TYPE, REF) \
static inline TYPE ref_##ID(double x, double y, double z) { return REF; } \
void chk_##ID(const double *X, const double *Y, const double *Z, const double *G, long n, double lim, res *out) { \
  _Pragma("omp parallel") { res r = {0}; \
  _Pragma("omp for schedule(static, 65536)") for (long i = 0; i < n; i++) { \
    double x = X[i], y = Y[i], z = Z[i], g = G[i], e; TYPE v = ref_##ID(x, y, z); \
    if (lim == 0) e = l(g) == l((double)v) || (isnan(g) && isnan(v)) ? 0 : 1; else e = error(v, g, lim); \
    if (e > (lim == -1 ? 16 : lim)) r.bad++; \
    if (e > r.err) { r.err = e; r.x[0] = x; r.x[1] = y; r.x[2] = z; r.x[3] = g; r.ref = v; } } \
  _Pragma("omp critical") { if (r.err > out->err) { long b = out->bad; *out = (res){r.err, b, {r.x[0], r.x[1], r.x[2], r.x[3]}, r.ref}; } out->bad += r.bad; } } }
"""

class Res(ctypes.Structure):
    _fields_ = [("err", ctypes.c_double), ("bad", ctypes.c_long), ("x", ctypes.c_double * 4), ("ref", ctypes.c_double)]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("-n", "--count", type=int, default=1 << 18, help="random values for each function")
ap.add_argument("-o", "--options", default="")
ap.add_argument("-a", "--all", action="store_true")
ap.add_argument("-w", "--width", type=int, help="items in a hardware thread, usually the compiler decides")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("names", nargs="*")
a = ap.parse_args()
names = [n for n in F if not a.names or n in a.names]

tmp = tempfile.TemporaryDirectory()
src, lib = tmp.name + "/ref.c", tmp.name + "/ref.so"
with open(src, "w") as file:
    file.write(C + "".join(f"CHECK({i}, {'double' if F[n][3] == EXACT else 'long double'}, ({F[n][2]}))\n" for i, n in enumerate(names)))
subprocess.run(["gcc", "-O2", "-fopenmp", "-ffp-contract=off", "-frounding-math", "-fno-builtin", "-shared", "-fPIC", "-w", src, "-o", lib, "-lm"], check=True)
ref = ctypes.CDLL(lib)
ctx = cl.create_some_context(False); q = cl.CommandQueue(ctx)
if "cl_khr_fp64" not in ctx.devices[0].extensions and not os.environ.get("BEIGNET_FORCE_DOUBLE"):
    sys.exit("This device does not calculate with double")
rng = np.random.default_rng(a.seed)

special = np.array([0, 5e-324, 1e-310, 2.2250738585072009e-308, 2.2250738585072014e-308, 1e-200, 1e-30, 1e-9, 0.125, 0.5, 0.85, 1 - 2**-53, 1, 1 + 2**-52,
                    1.25, 1.5, 2, 2.5, 3, 4, 7, 8, 20, 28, 40, 100, 127, 128, 170.6, 171.7, 184, 255, 256, 32767, 32768, 65535, 65536, 708, 709.78, 710.4, 745.1,
                    1022, 1023, 1024, 1074, 2**30, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2.**52 - .5, 2.**52, 2.**53 - 1, 2.**53, 2.**53 + 2, 2.**63, 2.**64,
                    2.**63 - 1024, 2.**64 - 2048, 1e30, 3.4028234e38, 3.5e38, 1e154, 1.4e154, 1e200, 1.7976931348623157e308, np.inf, np.nan])
special = np.concatenate([special, -special])

def numbers(n, name=""):
    """All bit patterns, numbers of ordinary size, whole ones, near k and near k pi/2"""
    part = [n // 4, n // 3, n // 12, n // 6]; part.append(n - sum(part))
    ordinary = (rng.random(part[1]) + 1) * np.exp2(rng.integers(-30, 11, part[1]))
    whole = rng.integers(0, 2000, part[2]) / 2
    near = rng.integers(0, 60, part[3]) / 2 + np.exp2(rng.random(part[3]) * -50) * rng.choice([-1, 1], part[3])
    k = np.floor(np.exp2(rng.random(part[4]) * 60)) * (np.pi / 2)
    r = np.concatenate([ordinary, whole, near, k]); r *= rng.choice([-1, 1], r.size)
    r = np.concatenate([rng.integers(0, 2**64, part[0], dtype=np.uint64).view(np.float64), r])
    return rng.permutation(r)

def inputs(name, args):
    n = a.count
    v = [numbers(n) for _ in args]
    with np.errstate(all="ignore"):
        if args == "x":
            near = (special.view(np.int64)[:, None] + np.arange(-40, 41)).ravel().view(np.float64)
            yield [np.concatenate([near, v[0]])]; return
        if "i" in args:
            v[1] = np.where(rng.random(n) < .7, rng.integers(-70, 71, n), rng.integers(-2**31, 2**31, n) >> rng.integers(0, 31, n)).astype(np.float64)
        if "pow" in name:  # results that are neither 0 nor infinite
            h = n // 2
            y = (rng.random(h) * 2140 - 1080) / np.log2(np.abs(v[0][:h]))
            v[1][:h] = np.nan_to_num(np.clip(np.rint(y), -2**31, 2**31 - 1), nan=1) if "i" in args else np.where(rng.random(h) < .2, np.rint(y), y)
        else:              # equal, near and simple multiples, results near the ends
            h = n // 8; i = slice(0, h)
            if "i" not in args:
                v[1][i] = (v[0][i].view(np.int64) + rng.integers(-3, 4, h)).view(np.float64) * rng.choice([1, 1, -1, .5, 4, 3], h)
                i = slice(h, 2 * h); v[1][i] = np.ldexp(rng.random(h) + 1, np.frexp(v[0][i])[1] + rng.integers(-1080, 1080, h) * (rng.random(h) < .5) + rng.integers(-60, 60, h))
            if len(args) == 3:
                i = slice(0, n // 4); v[2][i] = -(v[0][i] * v[1][i]) * rng.choice([1, 1, 1 + 2**-52, 1 - 2**-53, 2], n // 4)
    yield v
    lists = [special if k != "i" else np.array([0, 1, 2, 3, 4, 5, 52, 53, 1022, 1023, 1024, 1074, 1075, 2098, 2**31 - 1, -1, -2, -3, -4, -52, -1022, -1023, -1074, -1075, -2200, -2**31], np.float64) for k in args]
    yield [g.ravel().copy() for g in np.meshgrid(*lists)]

attribute = f"__attribute__((intel_reqd_sub_group_size({a.width}))) " if a.width else ""
def build(text): return cl.Kernel(cl.Program(ctx, "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" + attribute + text).build(a.options), "t")

print(cl.get_platforms()[0].version, ctx.devices[0].name, "| options:", a.options or "none")
start = time.time(); worse = skipped = 0
for i, name in enumerate(names):
    args, expr, _, limit = F[name]
    par = ", ".join(f"global const double *{c.upper()}" for c in "xyz"[:len(args)])
    body = "".join(f"double {c} = {c.upper()}[i]; " for c in "xyz"[:len(args)])
    try:
        k = build(f"kernel void t({par}, global double *R) {{ size_t i = get_global_id(0); {body} R[i] = {expr}; }}")
    except cl.Error as e:
        if a.width and "too large" in str(e): skipped += 1; continue
        print(f"{name:24} does not build: {str(e)[:600]}"); worse += 1; continue
    r = Res()
    for v in inputs(name, args):
        n = len(v[0]); got = np.empty(n)
        b = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x) for x in v]; o = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, 8 * n)
        k(q, (n,), None, *b, o); cl.enqueue_copy(q, got, o)
        w = v + [np.zeros(n)] * (3 - len(v))
        getattr(ref, f"chk_{i}")(*[x.ctypes.data_as(ctypes.c_void_p) for x in w + [got]], ctypes.c_long(n), ctypes.c_double(limit), ctypes.byref(r))
    worse += bool(r.bad)
    if r.bad or a.all:
        s = f"{name:24} {'BAD ' if r.bad else 'ok  '} error {r.err:10.4g} of {limit:g} ulp"
        if r.err: s += f"  ({', '.join(repr(r.x[j]) for j in range(len(args)))}) = {r.x[3]!r}, exact {r.ref!r}"
        if r.bad: s += f"; {r.bad} too far"
        print(s, flush=True)

def run(text, n, *arrays, out=1):
    o = np.empty((n, out)); b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, o.nbytes)
    k = build(text)
    k(q, (n,), None, *[cl.Buffer(ctx, cl.mem_flags.COPY_HOST_PTR, hostbuf=x) for x in arrays], b); cl.enqueue_copy(q, o, b); return o

def report(name, wrong, text=""):
    global worse, forms
    forms += 1; worse += bool(wrong)
    if wrong or a.all: print(f"{name:24} {'BAD ' if wrong else 'ok  '} {wrong} of the results are wrong{text}", flush=True)

if not a.names:           # the forms for vectors must give the same as the one for a number
    N = 16 * 1024; forms = 0
    same = lambda x, y: (x == y) | (np.isnan(x) & np.isnan(y))
    for name in [n for n in names if n.isidentifier() and "(" in F[n][1] and F[n][1].startswith(n) and n not in ("nan", "select")]:
        args = F[name][0]; v = [numbers(N) if k != "i" else rng.integers(-70, 71, N).astype(np.float64) for k in args]
        if "is" == name[:2] or name == "signbit": part = lambda w: f"convert_double{w}(-{name}(ARGS))" if w else f"(double){name}(ARGS)"
        elif name == "ilogb": part = lambda w: f"convert_double{w or ''}(ilogb(ARGS))"
        else: part = lambda w: F[name][1].split("(")[0] + "(ARGS)"
        par = ", ".join(f"global const double *{c}" for c in "XYZ"[:len(args)])
        def text(w):
            load = [f"vload{w}(i, {c})" if w else f"{c}[i]" for c in "XYZ"[:len(args)]]
            load = [f"convert_int{w or ''}({e})" if k == "i" else e for e, k in zip(load, args)]
            store = f"vstore{w}(r, i, R)" if w else "R[i] = r"
            return f"kernel void t({par}, global double *R) {{ size_t i = get_global_id(0); double{w or ''} r = {part(w).replace('ARGS', ', '.join(load))}; {store}; }}"
        one = run(text(0), N, *v).ravel()
        for w in (2, 3, 4, 8, 16) if a.all else (2, 3):
            try: got = run(text(w), N // w, *v, out=w).ravel()
            except cl.Error as e:
                if a.width and "too large" in str(e): skipped += 1; continue
                raise
            report(f"{name} double{w}", int((~same(got, one[:got.size])).sum()))
    ints = "char uchar short ushort int uint long ulong float".split()
    for t in ints:        # conversions, vload and vstore, shuffle
        x = rng.integers(-100, 100, N).astype(np.float64) if t[0] != "u" else rng.integers(0, 100, N).astype(np.float64)
        for w in (2, 3, 4, 8, 16):
            got = run(f"""kernel void t(global const double *X, global double *R) {{ size_t i = get_global_id(0); {t} p[{w}]; vstore{w}(convert_{t}{w}(vload{w}(i, X)), 0, p);
              vstore{w}(convert_double{w}_rtz(vload{w}(0, p)), i, R); }}""", N // w, x, out=w).ravel()
            report(f"{t}{w} and double{w}", int((got != x[:got.size]).sum()))
    x = numbers(N)
    for w in (2, 4, 8, 16):
        order = rng.integers(0, 2 * w, w)
        got = run(f"""kernel void t(global const double *X, global double *R) {{ size_t i = get_global_id(0); double{w} v = vload{w}(i, X);
          vstore{w}(shuffle2(v, -v, (ulong{w})({", ".join(map(str, order))})), i, R); }}""", N // w, x, out=w)
        v = x.reshape(-1, w); report(f"shuffle2 double{w}", int((~same(got, np.concatenate([v, -v], 1)[:, order])).sum()))
    calls = "".join(f"prefetch((global const double{w} *)X, 2); " for w in ("", 2, 3, 4, 8, 16))
    got = run(f"kernel void t(global const double *X, global double *R) {{ {calls} size_t i = get_global_id(0); R[i] = X[i]; }}", N, x).ravel()
    report("prefetch", int((~same(got, x)).sum()))
    # Geometric functions, also where the squares are too large or too small
    for w in (2, 3, 4):
        n = 1 << 14; size = np.exp2(rng.integers(-1070, 1020, (n, 1)) * rng.integers(0, 2, (n, 1)).astype(float))
        u, v = [(rng.random((n, w)) * 2 - 1) * size for _ in range(2)]; e = 2.0 ** -52; u[0] = 0
        d, m = [z.astype(np.longdouble) for z in (u, v)]; L = np.sqrt((d * d).sum(1)); small = np.longdouble(1e-323)
        def geometric(name, call, exact, tolerance, out=1):
            r = f"vstore{out}({call}, i, R)" if out > 1 else f"R[i] = {call}"
            got = run(f"kernel void t(global const double *X, global const double *Y, global double *R) {{ size_t i = get_global_id(0); double{w} x = vload{w}(i, X), y = vload{w}(i, Y); {r}; }}", n, u, v, out=out)
            exact = exact.reshape(n, out); wrong = ~(np.abs(got - exact) <= tolerance.reshape(n, -1)) & (np.abs(exact) < 1.7e308); report(f"{name} double{w}", int(wrong.sum()))
        with np.errstate(all="ignore"):
            D = np.sqrt(((u - v).astype(np.longdouble) ** 2).sum(1)); unit = np.where(L[:, None] > 0, d / np.where(L > 0, L, 1)[:, None], 0)
            geometric("length", "length(x)", L, L * 5 * e + small); geometric("distance", "distance(x, y)", D, D * 5 * e + small)
            geometric("normalize", "normalize(x)", unit, np.maximum(6 * e, small / np.maximum(L, small))[:, None], w)
            u, v = u / size, v / size; d, m = [z.astype(np.longdouble) for z in (u, v)]
            geometric("dot", "dot(x, y)", (d * m).sum(1), np.full(n, 8 * e))
            if w > 2:
                c = np.zeros((n, w), np.longdouble); c[:, :3] = np.cross(d[:, :3], m[:, :3]); geometric("cross", "cross(x, y)", c, np.full(n, 4 * e), w)
            u = v = (rng.random((n, w)) * 2 - 1) * np.exp2(rng.integers(-1070, 1020, (n, w)).astype(float)); d = u.astype(np.longdouble); unit = d / np.sqrt((d * d).sum(1))[:, None]
            geometric("normalize, small and large parts,", "normalize(x)", unit, np.abs(unit) * 6 * e + small, w)
    print(f"{forms} forms for vectors checked")
print(f"{len(names)} functions, {worse} worse than allowed, {skipped} too large for this width, {time.time() - start:.0f} s")
sys.exit(bool(worse))

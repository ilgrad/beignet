"""Random kernels with all types, vectors, private/local/global memory, barriers and atomics, against C (gcc).
Usage: fuzz-types.py [SECONDS] [SEED]     or     fuzz-types.py -k SEED[,SEED...]   (these kernels again, with details)
Every kernel has its own seed. FT_SIZE=n: number of statements. FT_NOFLOAT=1: integers only. FT_OPT="...": options for the compiler."""
import ctypes, itertools, os, random, subprocess, sys, tempfile, time
import numpy as np, pyopencl as cl
os.environ.setdefault("PYOPENCL_NO_CACHE", "1")
N, IN, REG = 64, 64, 32                       # items, input words per item, elements of the global scratch per item and type
INTS = {"char": 8, "uchar": 8, "short": 16, "ushort": 16, "int": 32, "uint": 32, "long": 64, "ulong": 64}
FLOATS = {"float": 32, "double": 64}
NOFLOAT = os.environ.get("FT_NOFLOAT") == "1"
SKIP = set(os.environ.get("FT_SKIP", "").split(","))
number = itertools.count()     # dlopen() never loads the same name twice
bits = lambda t: FLOATS.get(t) or INTS[t]
signed = lambda t: t not in FLOATS and t[0] != "u"
uns = lambda t: t if t[0] == "u" else "u" + t
sgn = lambda t: t[1:] if t[0] == "u" else t
ty = lambda t, n: t if n == 1 else f"{t}{n}"
HEAD = """#include <math.h>
#include <string.h>
#include <xmmintrin.h>
typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned int uint; typedef unsigned long ulong;
typedef __int128 sw; typedef unsigned __int128 uw;
#define CLAMP(x,lo,hi) ((x)<(lo)?(lo):(x)>(hi)?(hi):(x))
static float fsat(float x,float lo,float hi){return x!=x?0:x;}
static float bitsf(uint x){float f;memcpy(&f,&x,4);return f;}
static uint fbits(float x){uint f;memcpy(&f,&x,4);return f;}
/* The GPU takes subnormal floats for 0, but not subnormal doubles. The compiler must not move calculations across. */
#define KEEP(ON) do{asm volatile("":::"memory");_mm_setcsr((_mm_getcsr()&~0x8040)|(ON?0:0x8040));asm volatile("":::"memory");}while(0)
"""
LIM = {t: ((-(1 << b - 1), (1 << b - 1) - 1) if t[0] != "u" else (0, (1 << b) - 1)) for t, b in INTS.items()}


def wrap(a, o, b, t, n):
    """OpenCL text of a o b that wraps: overflow of signed numbers is undefined, and small ones become int first"""
    if o not in "+-*": return f"({a} {o} {b})"
    if n > 1: return f"as_{t}{n}(as_{uns(t)}{n}({a}) {o} as_{uns(t)}{n}({b}))" if signed(t) else f"({a} {o} {b})"
    w = "ulong" if bits(t) == 64 else "uint"; return f"({t})(({w})({a}) {o} ({w})({b}))"


def lit(v, t):
    w = "uw" if t[0] == "u" else "sw"
    if t == "long" and v == LIM["long"][0]: return "((sw)(-9223372036854775807L-1))"
    return f"(({w}){v}{'UL' if v > 2**63 - 1 else 'L'})"


class Gen:
    keep = False        # True: the next lines belong together, see reduce()

    def __init__(self, seed):
        self.r = random.Random(seed); self.vars, self.cl, self.c, self.grp, self.g, self.hide, self.depth, self.n = [], [], [], [], 0, set(), 0, 0
        self.kinds = [t for t in INTS] + ([] if NOFLOAT else ["float", "float", "double", "double"])
        for _ in range(self.r.randrange(5, 10)): self.new()
        for v in self.vars: self.load(v)
        for _ in range(int(os.environ.get("FT_SIZE", 0)) or self.r.randrange(4, 30)): self.stmt()

    def new(self):
        self.vars.append((f"v{len(self.vars)}", self.r.choice(self.kinds), self.r.choice([1, 1, 1, 2, 3, 4, 8, 16])))

    def emit(self, a, b):
        pad = "  " * (self.depth + 1); self.cl.append(pad + a); self.c.append(pad + b); self.g += not self.keep; self.grp.append(self.g)

    def lanes(self, d, f, keep=False):      # C: all lanes from the old values first, then write
        n, t = d[2], d[1]
        text = "".join(f"t_[{l}]={f(l)};" for l in range(n))
        if keep: return "{" + f"volatile {t} t_[{n}];KEEP(1);{text}KEEP(0);memcpy(S->{d[0]},(void*)t_,sizeof t_);" + "}"
        return "{" + f"{t} t_[{n}];{text}memcpy(S->{d[0]},t_,sizeof t_);" + "}"

    def load(self, v):
        nm, t, n = v; off = self.r.randrange(0, IN * 4 * 8 // bits(t) // (n if n != 3 else 3))
        if t in FLOATS:
            s = 12 if t == "float" else 0; off %= IN // n
            self.emit(f"{nm} = convert_{ty(t, n)}({f'vload{n}({off}, x)' if n > 1 else f'x[{off}]'} >> {s}) * 0.0009765625f;",
                      self.lanes(v, lambda l: f"({t})(x[{off * n + l}]>>{s})*0.0009765625f")); return
        e = f"vload{n}({off}, (__global const {t}*)x)" if n > 1 else f"((__global const {t}*)x)[{off}]"
        self.emit(f"{nm} = {e};", self.lanes(v, lambda l: f"((const {t}*)x)[{off * n + l}]"))

    def pick(self, t=None, n=None, small=False):
        c = [v for v in self.vars if (t is None or v[1] == t) and (n is None or v[2] == n)]
        return self.r.choice(c) if c else None

    def operand(self, t, n):
        """(OpenCL text, C text of lane l) of type t with n lanes"""
        r = self.r; v = self.pick(t, n)
        if v and r.random() < .75: return v[0], lambda l, v=v: f"S->{v[0]}[{l}]"
        u = self.pick(t)
        if u and u[2] > 1 and r.random() < .6:      # swizzle
            ix = [r.randrange(u[2]) for _ in range(n)]
            return f"{u[0]}.s{''.join('%x' % i for i in ix)}", lambda l, u=u, ix=ix: f"S->{u[0]}[{ix[l]}]"
        if u and u[2] == 1 and r.random() < .7: return f"({ty(t, n)})({u[0]})", lambda l, u=u: f"S->{u[0]}[0]"
        if t == "double" and r.random() < .5:
            k = r.choice([1 / 3, 1e-9, -1e200, 5e-324, 2e-308, 4503599627370497.5, -2147483648.5]); return f"({ty(t, n)})({k!r})", lambda l: f"({k!r})"
        if t in FLOATS:
            k = r.choice([0.5, 1.0, 2.0, -1.5, 3.25, 100.0, -0.125]); return f"({ty(t, n)})({k}f)", lambda l: f"(({t}){k})"
        lo, hi = LIM[t]; k = r.choice([0, 1, 2, 3, 7, hi, lo, hi // 2, r.randint(lo, hi), r.randint(0, 100)])
        s = f"{k}{'UL' if t[0] == 'u' else 'L'}" if k != LIM["long"][0] else "(-9223372036854775807L-1)"
        return f"({ty(t, n)})(({t}){s})", lambda l: f"(({t}){s})"

    def scalar(self, mask):
        """a small index"""
        v = self.r.choice([v for v in self.vars if v[1] not in FLOATS] or [None])
        if v is None: return (str(self.r.randrange(mask + 1)),) * 2
        l = self.r.randrange(v[2])
        return f"(int)({v[0]}{'.s%x' % l if v[2] > 1 else ''} & {mask})", f"(int)(S->{v[0]}[{l}]&{mask})"

    def cond(self):
        r = self.r; v = r.choice(self.vars); l = r.randrange(v[2]); u = self.pick(v[1]); m = r.randrange(u[2])
        e = lambda v, l: (f"{v[0]}{'.s%x' % l if v[2] > 1 else ''}", f"S->{v[0]}[{l}]")
        (a, ca), (b, cb) = e(v, l), e(u, m); o = r.choice(["<", ">", "<=", ">=", "==", "!="])
        if v[1] not in FLOATS and r.random() < .4: return f"({a} & 1)", f"({ca}&1)"
        if v[1] == "double": return f"({a} {o} {b})", f"(({{volatile int c_;KEEP(1);c_={ca}{o}{cb};KEEP(0);c_;}}))"
        return f"({a} {o} {b})", f"({ca}{o}{cb})"

    def stmt(self):
        r = self.r; k = r.random()
        if self.depth < 3 and k < .13: return self.branch()
        if self.depth < 2 and k < .22: return self.loop()
        if k < .30: return self.private()
        if k < .38: return self.glob()
        if k < .42 and self.depth == 0: return self.local()
        if k < .435: return self.component()
        if k < .45: return self.atomic()
        d = r.choice(self.vars); (self.fassign if d[1] in FLOATS else self.iassign)(d)

    def block(self, k):
        self.depth += 1
        for _ in range(self.r.randrange(1, k)): self.stmt()
        self.depth -= 1

    def branch(self):
        a, b = self.cond(); self.emit(f"if {a} {{", f"if {b} {{"); self.block(5)
        if self.r.random() < .5: self.emit("} else {", "} else {"); self.block(5)
        self.emit("}", "}")

    def loop(self):
        self.n += 1; i = f"i{self.n}"
        a, b = (str(self.r.randrange(1, 7)),) * 2 if self.r.random() < .5 else self.scalar(7)
        self.emit(f"for (int {i} = 0, e{i} = {a}; {i} < e{i}; {i}++) {{", f"for (int {i} = 0, e{i} = {b}; {i} < e{i}; {i}++) {{")
        self.block(5)
        if self.r.random() < .35:
            a, b = self.cond(); w = self.r.choice(["break", "continue"]); self.emit(f"  if {a} {w};", f"  if {b} {w};"); self.block(3)
        self.emit("}", "}")

    def private(self):
        v = self.r.choice(self.vars); a, b = self.scalar(15 // v[2] if v[2] != 3 else 3); nm, t, n = v
        if "private" in SKIP: return
        n2 = 1 if n == 1 else n
        if self.r.random() < .5:
            self.emit(f"p_{t}[{a}] = {nm};" if n == 1 else f"vstore{n}({nm}, {a}, p_{t});", "{int j_=" + b + ";" + "".join(f"S->p_{t}[j_*{n2}+{l}]=S->{nm}[{l}];" for l in range(n)) + "}")
        else:
            self.emit(f"{nm} = p_{t}[{a}];" if n == 1 else f"{nm} = vload{n}({a}, p_{t});", "{int j_=" + b + ";" + self.lanes(v, lambda l: f"S->p_{t}[j_*{n2}+{l}]") + "}")

    def glob(self):
        v = self.r.choice(self.vars); nm, t, n = v; a, b = self.scalar(REG // n - 1 if n != 3 else 7)
        if "global" in SKIP: return
        aligned = n in (2, 4, 8, 16) and self.r.random() < .5
        if n == 1: w, rd = f"g_{t}[{a}] = {nm};", f"{nm} = g_{t}[{a}];"
        elif aligned: w, rd = f"((__global {t}{n}*)g_{t})[{a}] = {nm};", f"{nm} = ((__global {t}{n}*)g_{t})[{a}];"
        else: w, rd = f"vstore{n}({nm}, {a}, g_{t});", f"{nm} = vload{n}({a}, g_{t});"
        if self.r.random() < .5: self.emit(w, "{int j_=" + b + ";" + "".join(f"g_{t}[j_*{n}+{l}]=S->{nm}[{l}];" for l in range(n)) + "}")
        else: self.emit(rd, "{int j_=" + b + ";" + self.lanes(v, lambda l: f"g_{t}[j_*{n}+{l}]") + "}")

    def local(self):
        """write an own slot, barrier, read the slot of a neighbour"""
        v = self.r.choice(self.vars); nm, t, n = v; s = self.r.randrange(0, 9)
        if "local" in SKIP: return
        self.g += 1; self.keep = True
        self.emit(f"l_{t}[lid * 16] = {nm};" if n == 1 else f"vstore{n}({nm}, 0, l_{t} + lid * 16);", "".join(f"l_{t}[lid*16+{l}]=S->{nm}[{l}];" for l in range(n)))
        self.emit("barrier(CLK_LOCAL_MEM_FENCE);", "BARRIER")
        self.emit(f"{nm} = l_{t}[(lid + {s}) % ls * 16];" if n == 1 else f"{nm} = vload{n}(0, l_{t} + (lid + {s}) % ls * 16);", self.lanes(v, lambda l: f"l_{t}[(lid+{s})%ls*16+{l}]"))
        self.emit("barrier(CLK_LOCAL_MEM_FENCE);", "BARRIER"); self.keep = False

    def component(self):
        """read or write the vector component with a computed number"""
        v = self.r.choice([v for v in self.vars if v[2] in (2, 4, 8, 16)] or [None]); u = v and self.pick(v[1], 1)
        if not u or "component" in SKIP: return
        a, b = self.scalar(v[2] - 1)
        if self.r.random() < .5: self.emit(f"{v[0]}[{a}] = {u[0]};", f"S->{v[0]}[{b}]=S->{u[0]}[0];")
        else: self.emit(f"{u[0]} = {v[0]}[{a}];", f"S->{u[0]}[0]=S->{v[0]}[{b}];")

    def atomic(self):
        v = self.pick(self.r.choice(["int", "uint"]), 1)
        if not v or "atomic" in SKIP: return
        nm, t, _ = v; a, b = self.scalar(REG - 1); f, e = self.r.choice([("add", "o_+x_"), ("sub", "o_-x_"), ("and", "o_&x_"), ("or", "o_|x_"), ("xor", "o_^x_"), ("min", "o_<x_?o_:x_"), ("max", "o_>x_?o_:x_"), ("xchg", "x_"), ("inc", "o_+1"), ("dec", "o_-1")])
        arg = "" if f in ("inc", "dec") else f", {nm}"
        self.emit(f"{nm} = atomic_{f}(&g_{t}[{a}]{arg});", f"{{int j_={b};{t} o_=g_{t}[j_],x_=S->{nm}[0];g_{t}[j_]={e};S->{nm}[0]=o_;}}")

    def fassign(self, d):
        r = self.r; nm, t, n = d; (a, ca), (b, cb), (c, cc) = [self.operand(t, n) for _ in range(3)]; T = ty(t, n); F = "f" if t == "float" else ""
        double = t == "double"; k = r.randrange(16 if double else 13)
        if k < 4: o = "+-*+"[k]; e, f = f"{a} {o} {b}", lambda l: f"{ca(l)}{o}{cb(l)}"
        elif k == 4: q = r.choice(["fabs", "floor", "ceil", "trunc", "rint"]); e, f = f"{q}({a})", lambda l: f"{q}{F}({ca(l)})"
        elif k == 5: q = r.choice(["fmin", "fmax"]); e, f = f"{q}({a}, {b}) + 0.0f", lambda l: f"{q}{F}({ca(l)},{cb(l)})+0.0f"
        elif k == 6: e, f = f"copysign({a}, {b} != {b} ? fabs({b}) : {b})", lambda l: f"copysign{F}({ca(l)},{cb(l)}!={cb(l)}?1:{cb(l)})"      # the sign of NaN is open
        elif k in (7, 8):
            u = self.pick(n=n)
            if not u or u[1] == t: return
            if u[1] in ("long", "ulong") and "l2f" in SKIP: return
            e, f = f"convert_{T}({u[0]})", lambda l: f"({t})S->{u[0]}[{l}]"; double = double or u[1] == "double"
        elif k in (9, 10):
            o = r.choice(["<", ">", "<=", ">=", "==", "!="]); e = f"({a} {o} {b}) ? {c} : {a}"; f = lambda l: f"{ca(l)}{o}{cb(l)}?{cc(l)}:{ca(l)}"
        elif k == 11: e, f = f"-({a})", lambda l: f"-({ca(l)})"
        elif k == 12: e, f = f"{a} * {b} + {c}", lambda l: f"{ca(l)}*{cb(l)}+{cc(l)}"
        elif k == 13: e, f = f"fma({a}, {b}, {c})", lambda l: f"fma({ca(l)},{cb(l)},{cc(l)})"
        elif k == 14: e, f = f"{a} / {b}", lambda l: f"{ca(l)}/{cb(l)}"
        else: e, f = f"sqrt(fabs({a}))", lambda l: f"sqrt(fabs({ca(l)}))"
        self.emit(f"{nm} = {e};", self.lanes(d, f, double))

    def iassign(self, d):
        r = self.r; nm, t, n = d; T, B = ty(t, n), bits(t); (a, ca), (b, cb), (c, cc) = [self.operand(t, n) for _ in range(3)]
        W = "uw" if t[0] == "u" else "sw"; lo, hi = (lit(x, t) for x in LIM[t]); keep = False; k = r.choice("arith arith arith shift shift cmp tern conv conv conv sat as div mod min abs diff asat hadd mulhi mad clz pop rot up bsel neg fconv mix m24".split())
        if k in SKIP: return
        w = lambda s: f"({W})({s})"
        if k == "arith": o = r.choice("+-*&|^"); e, f = wrap(a, o, b, t, n), lambda l: f"{ca(l)}{o}{cb(l)}"
        elif k == "mix": o, p = r.choice("+-*&|^"), r.choice("+-*&|^"); e, f = wrap(wrap(a, o, b, t, n), p, c, t, n), lambda l: f"({ca(l)}{o}{cb(l)}){p}{cc(l)}"
        elif k == "shift":
            o = r.choice(["<<", ">>"]); s = r.randrange(B)
            if r.random() < .5: e, f = f"{a} {o} ({T})({s})", lambda l: f"{ca(l)}{o}{s}"
            else: e, f = f"{a} {o} ({b} & ({T})({B - 1}))", lambda l: f"{ca(l)}{o}({cb(l)}&{B - 1})"
        elif k == "cmp":
            u = self.pick(n=n) or d; (p, cp), (q, cq) = self.operand(u[1], n), self.operand(u[1], n); o = r.choice(["<", ">", "<=", ">=", "==", "!="])
            keep = u[1] == "double"
            if n == 1: e, f = f"{p} {o} {q}", lambda l: f"{cp(l)}{o}{cq(l)}"
            else: e, f = f"convert_{T}({p} {o} {q})", lambda l: f"-({cp(l)}{o}{cq(l)})"
        elif k == "tern": o = r.choice(["<", ">", "<=", ">=", "==", "!="]); e = f"({a} {o} {b}) ? {c} : {a}"; f = lambda l: f"{ca(l)}{o}{cb(l)}?{cc(l)}:{ca(l)}"
        elif k in ("conv", "sat"):
            u = self.pick(n=n)
            if not u or u[1] in FLOATS: return
            if k == "conv": e, f = f"convert_{T}({u[0]})", lambda l: f"S->{u[0]}[{l}]"
            else:
                L, H = LIM[t]; x = lambda l: f"S->{u[0]}[{l}]"
                e, f = f"convert_{T}_sat({u[0]})", lambda l: f"({t})CLAMP((sw){x(l)},(sw){L if L != LIM['long'][0] else '(-9223372036854775807L-1)'},(sw){H}{'UL' if H > 2**63 - 1 else 'L'})"
        elif k == "fconv":
            u = self.pick(r.choice(["float", "double"]), n)
            if not u: return
            keep = u[1] == "double"
            L, H = LIM[t]; q = t if B < 64 else "int"; L, H = LIM[q]; x = lambda l: f"S->{u[0]}[{l}]"
            e = f"convert_{ty(q, n)}_sat({u[0]})"; e = e if q == t else f"convert_{T}({e})"
            f = lambda l: f"({x(l)}!={x(l)}?0:{x(l)}<={L}.0{'' if keep else 'f'}?({q})({L}):{x(l)}>={H}.0{'' if keep else 'f'}?({q}){H}u:({q}){x(l)})"
        elif k == "as":
            u = [v for v in self.vars if v[1] not in FLOATS and bits(v[1]) * v[2] == B * n and v[2] != 3 and n != 3]
            if not u: return
            u = r.choice(u); e = f"as_{T}({u[0]})"; self.emit(f"{nm} = {e};", f"{{char t_[{B * n // 8}];memcpy(t_,S->{u[0]},sizeof t_);memcpy(S->{nm},t_,sizeof t_);}}"); return
        elif k in ("div", "mod"):
            o = "/" if k == "div" else "%"; m = r.choice([7, 127, 1 << B - 2, LIM[sgn(t)][1]]); m = m | (m - 1) if m == 1 << B - 2 else m
            e, f = f"{a} {o} (({b} & ({T})({m}L)) | ({T})(1))", lambda l: f"{ca(l)}{o}(({cb(l)}&{m}L)|1)"
            f = lambda l: f"{ca(l)}{o}({t})(({cb(l)}&{m}L)|1)"
        elif k == "min": q = r.choice(["min", "max"]); o = "<" if q == "min" else ">"; e, f = f"{q}({a}, {b})", lambda l: f"{ca(l)}{o}{cb(l)}?{ca(l)}:{cb(l)}"
        elif k == "abs": e, f = f"convert_{T}(abs({a}))", lambda l: f"{ca(l)}<0?-{ca(l)}:{ca(l)}"
        elif k == "diff": e, f = f"convert_{T}(abs_diff({a}, {b}))", lambda l: f"{w(ca(l))}>{w(cb(l))}?{w(ca(l))}-{w(cb(l))}:{w(cb(l))}-{w(ca(l))}"
        elif k == "asat":
            if r.random() < .5: e, f = f"add_sat({a}, {b})", lambda l: f"CLAMP({w(ca(l))}+{w(cb(l))},{lo},{hi})"
            else: e, f = f"sub_sat({a}, {b})", (lambda l: f"CLAMP({w(ca(l))}-{w(cb(l))},{lo},{hi})") if W == "sw" else (lambda l: f"{ca(l)}<{cb(l)}?0:{ca(l)}-{cb(l)}")
        elif k == "hadd": q, p = r.choice([("hadd", 0), ("rhadd", 1)]); e, f = f"{q}({a}, {b})", lambda l: f"({w(ca(l))}+{w(cb(l))}+{p})>>1"
        elif k == "mulhi":
            if r.random() < .6: e, f = f"mul_hi({a}, {b})", lambda l: f"({w(ca(l))}*{w(cb(l))})>>{B}"
            else: e, f = f"mad_hi({a}, {b}, {c})", lambda l: f"(({w(ca(l))}*{w(cb(l))})>>{B})+{cc(l)}"
        elif k == "mad": e, f = f"mad_sat({a}, {b}, {c})", lambda l: f"CLAMP({w(ca(l))}*{w(cb(l))}+{w(cc(l))},{lo},{hi})"
        elif k == "m24":
            if B != 32: return
            q = (lambda x: f"({x}&0xffffff)") if t == "uint" else (lambda x: f"((int)({x}<<8)>>8)"); g = lambda x: f"({x} & ({T})(0xffffff))" if t == "uint" else f"(({x} << ({T})(8)) >> ({T})(8))"
            if r.random() < .5: e, f = f"mul24({g(a)}, {g(b)})", lambda l: f"{q(ca(l))}*{q(cb(l))}"
            else: e, f = f"mad24({g(a)}, {g(b)}, {c})", lambda l: f"{q(ca(l))}*{q(cb(l))}+{cc(l)}"
        elif k == "clz": e, f = f"clz({a})", lambda l: f"(({uns(t)}){ca(l)})==0?{B}:__builtin_clzl((ulong)({uns(t)}){ca(l)})-{64 - B}"
        elif k == "pop": e, f = f"popcount({a})", lambda l: f"__builtin_popcountl((ulong)({uns(t)}){ca(l)})"
        elif k == "rot": x = lambda l: f"(uw)({uns(t)}){ca(l)}"; e, f = f"rotate({a}, {b})", lambda l: f"(({x(l)})<<({cb(l)}&{B - 1}))|(({x(l)})>>(({B}-({cb(l)}&{B - 1}))))"
        elif k == "up":
            if B == 8: return
            h = {16: "char", 32: "short", 64: "int"}[B]; h = h if signed(t) else "u" + h; u = "u" + h.lstrip("u"); (p, cp), (q, cq) = self.operand(h, n), self.operand(u, n)
            e, f = f"upsample({p}, {q})", lambda l: f"(({uns(t)}){cp(l)}<<{B // 2})|({uns(t)}){cq(l)}"
        elif k == "bsel": e, f = f"bitselect({a}, {b}, {c})", lambda l: f"({ca(l)}&~{cc(l)})|({cb(l)}&{cc(l)})"
        else: o = r.choice("-~"); e, f = f"~({a})" if o == "~" else wrap(f"({T})(0)", "-", a, t, n), lambda l: f"{o}({ca(l)})"
        if n == 1: e = f"({t})({e})"
        self.emit(f"{nm} = {e};", self.lanes(d, lambda l: f"({t})({f(l)})", keep))

    def source(self):
        T = list(dict.fromkeys(v[1] for v in self.vars)) + ["int", "uint"]; T = list(dict.fromkeys(T)); off, out, cout = 0, [], []
        for nm, t, n in self.vars:
            z = bits(t) // 8; off = -(-off // z) * z
            if nm in self.hide: off += z * n; continue
            out.append(f"  vstore{n}({nm}, 0, (__global {t}*)(o + i * STRIDE + {off}));" if n > 1 else f"  *(__global {t}*)(o + i * STRIDE + {off}) = {nm};"); cout.append(f"memcpy(o+i*STRIDE+{off},S->{nm},{z * n});"); off += z * n
        self.stride = -(-off // 8) * 8; self.layout = off
        k = f"#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n__kernel void f(__global uchar *o, __global const uint *x0" + "".join(f", __global {t} *g0_{t}, __local {t} *l_{t}" for t in T) + ") {\n  const int i = get_global_id(0), lid = get_local_id(0), ls = get_local_size(0);\n  __global const uint *x = x0 + i * " + f"{IN};\n"
        k += "".join(f"  __global {t} *g_{t} = g0_{t} + i * {REG}; {t} p_{t}[16]; for (int j = 0; j < 16; j++) p_{t}[j] = j;\n" for t in T) + "".join(f"  {ty(t, n)} {nm} = 0;\n" for nm, t, n in self.vars) + "\n".join(self.cl + out) + "\n}\n"
        c = HEAD + "typedef struct {" + "".join(f"{t} {nm}[{n}];" for nm, t, n in self.vars) + "".join(f"{t} p_{t}[16];" for t in T) + "} St; static St st[%d];\n" % N + f"#define STRIDE {self.stride}\n"
        ph, cur = [], []
        for s in self.c:
            if s.strip() == "BARRIER": ph.append(cur); cur = []
            else: cur.append(s)
        ph.append(cur); par = "uchar*o,const uint*x0" + "".join(f",{t}*g0_{t},{t}*l_{t}" for t in T); arg = "o,x0" + "".join(f",g0_{t},l_{t}" for t in T)
        pre = f"St*S=&st[i];const uint*x=x0+i*{IN};" + "".join(f"{t}*g_{t}=g0_{t}+i*{REG};" for t in T)
        for j, p in enumerate(ph):
            c += f"static void ph{j}(int i,int lid,int ls,{par}){{{pre}\n" + ("".join(f"for(int j=0;j<16;j++)S->p_{t}[j]=j;" for t in T) if j == 0 else "") + "\n".join(p) + ("\n" + "".join(cout) if j == len(ph) - 1 else "") + "}\n"
        c += f"void run(int ls,{par}){{_mm_setcsr(_mm_getcsr()|0x8040);for(int g=0;g<{N};g+=ls){{" + "".join(f"for(int k=0;k<ls;k++)ph{j}(g+k,k,ls,{arg});" for j in range(len(ph))) + "}_mm_setcsr(_mm_getcsr()&~0x8040);}\n"
        self.types = T
        return k.replace("STRIDE", str(self.stride)), c


NP = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "long": "i8", "ulong": "u8", "float": "f4", "double": "f8"}


def check(seed, g=None):
    g = g or Gen(seed); k, c = g.source(); rng = np.random.default_rng(seed); x = rng.integers(0, 2**32, N * IN, dtype="u4"); x[rng.random(N * IN) < .3] &= 0xff; e = rng.random(N * IN) < .15; x[e] = rng.choice(np.array([0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0x80008000, 0x7fff7fff, 0x80808080, 0x7f7f7f7f], "u4"), int(e.sum()))
    ls = random.Random(seed).choice([8, 16, 32, 64]); open(last, "w").write(f"seed {seed} local size {ls}\n{k}")
    lib = os.path.join(tmp, f"{seed}-{next(number)}.so"); subprocess.run(["gcc", "-w", "-O1", "-fwrapv", "-fno-strict-aliasing", "-ffp-contract=off", "-shared", "-fPIC", "-xc", "-", "-o", lib, "-lm"], check=True, text=True, input=c, stderr=subprocess.DEVNULL)
    f = ctypes.CDLL(lib).run; os.remove(lib); P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    o = np.zeros(N * g.stride, "u1"); G = {t: np.arange(N * REG).astype(NP[t]) for t in g.types}; G0 = {t: a.copy() for t, a in G.items()}; L = {t: np.zeros(16 * ls, NP[t]) for t in g.types}
    f(ls, P(o), P(x), *[P(z[t]) for t in g.types for z in (G, L)])
    M = cl.mem_flags; bo = cl.Buffer(ctx, M.READ_WRITE | M.COPY_HOST_PTR, hostbuf=np.zeros_like(o)); bx = cl.Buffer(ctx, M.READ_ONLY | M.COPY_HOST_PTR, hostbuf=x); bg = {t: cl.Buffer(ctx, M.READ_WRITE | M.COPY_HOST_PTR, hostbuf=a) for t, a in G0.items()}
    try:
        p = cl.Program(ctx, k).build(os.environ.get("FT_OPT", "").split()); p.f(q, (N,), (ls,), bo, bx, *[z for t in g.types for z in (bg[t], cl.LocalMemory(L[t].nbytes))]); r = np.empty_like(o); cl.enqueue_copy(q, r, bo)
    except cl.Error as e: m = [l for l in str(e).splitlines() if "error" in l or "unsupported" in l]; return "ERROR " + " | ".join(m[:3] or [str(e)])[:300]
    bad, off = [], 0
    same = lambda a, b: (a == b) | ((a != a) & (b != b))
    for nm, t, n in g.vars:
        z = bits(t) // 8; off = -(-off // z) * z; get = lambda a: a.reshape(N, -1)[:, off:off + z * n].copy().view(NP[t]); a, b = get(r), get(o); w = ~same(a, b)
        if w.any(): i, l = np.argwhere(w)[0]; bad.append(f"{t}{n} {nm}: {w.any(1).sum()} items, item {i} lane {l}: gpu {a[i, l]!r} right {b[i, l]!r}")
        off += z * n
    for t in g.types:
        a = np.empty_like(G[t]); cl.enqueue_copy(q, a, bg[t]); w = ~same(a, G[t])
        if w.any(): j = np.flatnonzero(w)[0]; bad.append(f"global {t}: {w.sum()} wrong, item {j // REG} [{j % REG}]: gpu {a[j]!r} right {G[t][j]!r}")
    return "; ".join(bad[:4]) if bad else ""


def reduce(seed, seconds):
    """make a failing kernel smaller: leave out statements, blocks, braces and results while it still fails"""
    end = time.time() + seconds; g = Gen(seed); crash = "-x" in sys.argv; n = 0

    def fails():
        nonlocal n; n += 1
        if crash:           # the compiler dies: try it in another process
            pid = os.fork()
            if pid == 0:
                os.dup2(os.open(os.devnull, os.O_WRONLY), 2); connect(); check(seed, g); os._exit(0)
            return os.waitpid(pid, 0)[1] != 0
        e = check(seed, g); return bool(e) and not e.startswith("ERROR")

    def parts():
        out, st = [], []
        for i, l in enumerate(g.cl):
            l = l.strip()
            if l.startswith("}"): st[-1].append(i)
            if l.endswith("{") and not l.startswith("}"): st.append([i])
            if l == "}": b = st.pop(); out += [list(range(b[0], b[-1] + 1)), b] + ([list(range(b[1], b[2]))] if len(b) == 3 else [])
            elif "{" not in l: out.append([j for j in range(len(g.cl)) if g.grp[j] == g.grp[i]])
        return sorted(out, key=len, reverse=True)
    if not fails(): return print("does not fail")
    again = True
    while again and time.time() < end:
        again = False
        for w in parts():
            if time.time() > end: break
            if w[-1] >= len(g.cl): continue
            old = g.cl, g.c, g.grp; w = set(w)
            g.cl, g.c, g.grp = [[x for i, x in enumerate(a) if i not in w] for a in old]
            try: ok = sum(l.count("{") - l.count("}") for l in g.cl) == 0 and fails()
            except subprocess.CalledProcessError: ok = False      # a break without its loop
            if ok: again = True; break
            g.cl, g.c, g.grp = old
        if not again:
            for v in g.vars:
                if v[0] not in g.hide:
                    g.hide.add(v[0])
                    if fails(): again = True
                    else: g.hide.discard(v[0])
    k = g.source()[0]; used = " ".join(g.cl)
    print("\n".join(l for l in k.splitlines() if not (l.strip().endswith(" = 0;") and l.split()[1] not in used)), "\n", n, "tries:", "crash" if crash else check(seed, g))


def connect():
    global tmp, last, ctx, q
    tmp = tempfile.mkdtemp(prefix="fuzzt"); last = os.path.join(tmp, "last.cl")
    gpu = next(d for p in cl.get_platforms() for d in p.get_devices() if "Intel(R) HD" in d.name); ctx = cl.Context([gpu]); q = cl.CommandQueue(ctx)


if __name__ == "__main__":
    if "-k" in sys.argv:
        connect()
        for s in map(int, sys.argv[sys.argv.index("-k") + 1].split(",")):
            e = check(s); print(s, e or "ok", flush=True)
            if e and "-v" in sys.argv: print(open(last).read())
    elif "-r" in sys.argv:      # -r SEED [SECONDS] [-x]: make a failing kernel smaller, -x: one that crashes
        a = sys.argv[sys.argv.index("-r") + 1:]
        if "-x" not in a: connect()
        else: tmp = tempfile.mkdtemp(prefix="fuzzt"); last = os.path.join(tmp, "last.cl"); open(last, "w").close()
        reduce(int(a[0]), float(a[1]) if len(a) > 1 and a[1] != "-x" else 60)
    elif "-c" in sys.argv:      # child: check kernels from this seed on until the time is over
        connect(); s, end = int(sys.argv[2]), float(sys.argv[3])
        while time.time() < end: print(s, check(s) or "ok", flush=True); s += 1
    else:                       # a crash of the compiler must not stop the test
        end = time.time() + (float(sys.argv[1]) if len(sys.argv) > 1 else 40); s = int(sys.argv[2]) * 1000000 if len(sys.argv) > 2 else 0; n = bad = 0
        while time.time() < end:
            c = subprocess.run([sys.executable, __file__, "-c", str(s), str(end)], text=True, capture_output=True)
            for l in c.stdout.splitlines():
                if not l.split()[0].isdigit(): continue
                n += 1; s = int(l.split()[0]) + 1
                if not l.endswith(" ok"): bad += 1; print(l, flush=True)
            if c.returncode: n += 1; bad += 1; print(s, "CRASH", c.returncode, " | ".join(c.stderr.strip().splitlines()[-3:])[:300], flush=True); s += 1
        print(n, "random kernels,", bad, "bad"); sys.exit(bad > 0)
    if os.path.exists(last): os.remove(last)
    os.rmdir(tmp)

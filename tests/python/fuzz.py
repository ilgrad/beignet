"""Random integer kernels, the graphics unit against the same code compiled as C with gcc: every bit must match.
Usage: fuzz.py [SECONDS] [SEED]      or      fuzz.py FILE     (one kernel per line, as printed for a difference)"""
import ctypes, os, random, subprocess, sys, tempfile, time
import numpy as np, pyopencl as cl
files = [a for a in sys.argv[1:] if os.path.exists(a)]
limit, seed = float(sys.argv[1]) if len(sys.argv) > 1 and not files else 40, int(sys.argv[2]) if len(sys.argv) > 2 else 1
R = random.Random(seed); N = 256
gpu = next(d for p in cl.get_platforms() for d in p.get_devices() if "Intel(R) HD" in d.name)
SHIM = """typedef unsigned int uint; typedef unsigned long ulong; static uint item;
#define __kernel
#define __global
#define restrict
#define get_global_id(d) item
static uint rotate(uint a, uint b) { b &= 31; return b ? a << b | a >> (32 - b) : a; }
static uint mul_hi(uint a, uint b) { return (ulong)a * b >> 32; }
static uint convert_ushort_sat(uint a) { return a > 65535 ? 65535 : a; }
typedef unsigned char uchar; typedef unsigned short ushort;
static uint clz(uint a) { return a ? __builtin_clz(a) : 32; }
static uint popcount(uint a) { return __builtin_popcount(a); }
static uint min(uint a, uint b) { return a < b ? a : b; }
static uint max(uint a, uint b) { return a > b ? a : b; }
static uint add_sat(uint a, uint b) { return a + b < a ? ~0u : a + b; }
static uint sub_sat(uint a, uint b) { return a < b ? 0 : a - b; }
static uint hadd(uint a, uint b) { return ((ulong)a + b) >> 1; }
static uint abs_diff(uint a, uint b) { return a < b ? b - a : a - b; }
static uint bitselect(uint a, uint b, uint c) { return (a & ~c) | (b & c); }
"""
tmp = tempfile.mkdtemp(prefix="fuzz"); last = os.path.join(tmp, "last.cl")   # the kernel to look at after a crash
V = ["a", "b", "c", "d"]
U = ["u", "w"]   # only get values that are the same for all items, but may get them in different iterations
WIDE = os.environ.get("FUZZ_BASIC") != "1"   # 1: only the operations of the first version


def MORE(e):
    small = R.choice(["char", "short", "uchar", "ushort"])
    return [lambda: f"(uint)({small})({e()})", lambda: f"((uint)({small})({e()})*({small})({e()}))", lambda: f"(uint)(({small})({e()})<({small})({e()}))",
            lambda: f"(({e()})%({e()}|1u))", lambda: f"(uint)((int)({e()})/(int)(({e()}&1023u)|1u))", lambda: f"(uint)((int)({e()})%(int)(({e()}&1023u)|1u))",
            lambda: f"(uint)((int)({e()})<(int)({e()}))", lambda: f"clz({e()})", lambda: f"popcount({e()})",
            lambda: f"{R.choice(['min', 'max', 'add_sat', 'sub_sat', 'hadd', 'abs_diff'])}((uint)({e()}),(uint)({e()}))",
            lambda: f"bitselect((uint)({e()}),(uint)({e()}),(uint)({e()}))",
            lambda: f"(uint)((((ulong){e()}<<{R.randrange(1, 40)})+{e()})>>{R.randrange(1, 60)})",
            lambda: f"(uint)((((ulong){e()}<<{R.randrange(1, 32)})|{e()})/(((ulong){e()}<<{R.randrange(1, 20)})|1u))",
            lambda: f"(uint)((((ulong){e()}<<32)-{e()})<(((ulong){e()}<<32)|{e()}))",
            lambda: f"(uint)((long)(((ulong){e()}<<32)|{e()})>>{R.randrange(1, 63)})"]



def expr(depth):
    if depth == 0:
        return R.choice(V + U + ["i", "k", str(R.randrange(1, 2**31)) + "u", "x[%s]" % index(), "y[%s]" % index()])
    e = lambda: expr(depth - 1)
    return R.choice([lambda: f"({e()}{R.choice('+-*^&|')}{e()})", lambda: f"({e()}{R.choice(['<<', '>>'])}{R.randrange(1, 31)})",
                     lambda: f"(({e()}<{e()})?{e()}:{e()})", lambda: f"rotate({e()},{R.randrange(1, 31)}u)", lambda: f"mul_hi({e()},{e()})",
                     lambda: f"(uint)((int)({e()})>>{R.randrange(1, 31)})", lambda: f"({e()}/({e()}|1u))", lambda: f"(uint)convert_ushort_sat({e()})",
                     lambda: f"(uint)(((ulong){e()}*{e()})>>{R.randrange(1, 40)})", *(MORE(e) if WIDE else [])])()


def same(depth):
    if depth == 0: return R.choice(U + ["z", str(R.randrange(1, 2**31)) + "u", f"x[({R.choice(U)}+{R.randrange(9)})&255]"])
    e = lambda: same(depth - 1)
    return R.choice([lambda: f"({e()}{R.choice('+-*^&|')}{e()})", lambda: f"({e()}>>{R.randrange(1, 31)})", lambda: f"(({e()}<{e()})?{e()}:{e()})"])()


def index():
    return R.choice(["i", "(i+%d)&255" % R.randrange(1, 9), "(i^k)&255", "k&255", "(a+k)&255", "(i*4+k)&255", "%d" % R.randrange(256)])


def test(cond):
    """a comparison, or a row of them of which some are only looked at after others"""
    one = lambda: f"{cond(1)}{R.choice(['<', '==', '>', '!='])}{cond(1)}" if R.random() < .5 else f"({cond(1)}&{R.choice([1, 3, 7])})!=0"
    if not WIDE or R.random() < .6: return one()
    group = lambda: R.choice(["&&", "||"]).join(f"({one()})" for _ in range(R.randrange(1, 4)))
    return R.choice(["&&", "||"]).join(f"({group()})" for _ in range(R.randrange(1, 4)))


def block(depth, loops, labels=()):
    out = []
    for _ in range(R.randrange(1, 4)):
        if WIDE and R.random() < .3: out.append(f"{R.choice(U)}{R.choice(['=', '+=', '^='])}{same(R.randrange(1, 3))};")
        cond = same if WIDE and R.random() < .3 else expr; pick = lambda: R.choice(V + U if WIDE else V)
        r = R.random(); s = lambda: f"{R.choice(V)}{R.choice(['=', '+=', '^=', '*='])}{expr(R.randrange(1, 3))};"
        if depth and r < .3:
            out.append(f"if({test(cond)}){{{block(depth - 1, loops, labels)}}}else{{{block(depth - 1, loops, labels)}}}")
        elif WIDE and depth and r < .37:   # numbers in a row, several numbers for one part, some parts run on into the next
            n = R.choice([3, 7, 15]); numbers = R.sample(range(n + 1), R.randrange(1, n + 1)); parts = ["" for _ in range(R.randrange(1, 9))]
            for v in numbers: parts[R.randrange(len(parts))] += f"case {v}:"
            parts[R.randrange(len(parts))] += R.choice(["default:", "case 99:"])
            out.append(f"switch({cond(1)}&{n}){{" + "".join(f"{p}{{{block(depth - 1, loops, labels)}}}{R.choice(['break;', 'break;', ''])}" for p in parts if p) + "}")
        elif depth and r < .6 and loops < 2:
            v = f"n{loops}{R.randrange(10**6)}"; limit = R.choice([str(R.randrange(1, 20)), f"({pick()}&15)"])
            stop = R.choice(["", f"if(({pick()}&{R.choice([7, 15, 31])})==3)break;", f"if({pick()}&1)continue;"])
            out.append(f"for(uint {v}=0,e{v}={limit};{v}<e{v};{v}++){{k={v};{block(depth - 1, loops + 1, labels)}{stop}{s()}}}")
        elif WIDE and depth and r < .65 and loops < 2:   # the only way out is in the middle
            v = f"n{loops}{R.randrange(10**6)}"
            out.append(f"for(uint {v}=0,m{v}=0;;){{if({v}++<({pick()}&15)){{{s()}continue;}}{block(depth - 1, loops + 1, labels)}"
                       f"{R.choice(U)}+={same(1)};if(++m{v}>{R.randrange(4)})break;{s()}}}")
        elif WIDE and labels and r < .7:   # leaves some blocks and loops at once, like a "return" in a function
            out.append(f"if({test(cond)}){{{s()}goto {R.choice(labels)};}}")
        elif WIDE and depth > 1 and r < .72:
            label = f"l{R.randrange(10**6)}"
            out.append(f"{{{block(depth, loops, labels + (label,))}}}{label}:;")
        elif r < .77:
            out.append(f"p[i&15]={expr(1)};{R.choice(V)}^=p[{R.choice(V)}&15];")
        elif r < .84:
            out.append(f"o[i*4+{R.randrange(4)}]={expr(1)};{R.choice(V)}+=o[i*4+{R.randrange(4)}];")
        else:
            out.append(s())
    return "".join(out)


def source():
    return ("__kernel void f(__global uint*restrict o,__global const uint*x,__global const uint*y,uint z){uint i=get_global_id(0),k=0,p[16];"
            "for(int j=0;j<16;j++)p[j]=j*z;uint a=x[i],b=y[i],c=z,d=i*z,u=z,w=1;for(int j=0;j<4;j++)o[i*4+j]=j;"
            + block(3, 0) + "o[i*4]^=a+u;o[i*4+1]+=b^w;o[i*4+2]^=c;o[i*4+3]+=d^p[a&15];}")


def on_gpu(src, x, y, local):
    F = cl.mem_flags; q = cl.CommandQueue(ctx); k = cl.Program(ctx, src).build().f; o = cl.Buffer(ctx, F.READ_WRITE, 16 * N)
    b = [cl.Buffer(ctx, F.READ_ONLY | F.COPY_HOST_PTR, hostbuf=v) for v in (x, y)]
    k(q, (N,), local, o, *b, np.uint32(2654435761)); r = np.empty(4 * N, "u4"); cl.enqueue_copy(q, r, o); return r


def in_c(src, x, y, n):
    lib = f"{tmp}/{n}.so"
    subprocess.run(["gcc", "-w", "-O1", "-fwrapv", "-shared", "-fPIC", "-xc", "-", "-o", lib], check=True, text=True,
                   input=SHIM + src + f"void all(uint*o,uint*x,uint*y,uint z){{for(item=0;item<{N};item++)f(o,x,y,z);}}")
    r = np.empty(4 * N, "u4"); p = lambda v: v.ctypes.data_as(ctypes.c_void_p)
    ctypes.CDLL(lib).all(p(r), p(x), p(y), ctypes.c_uint(2654435761)); os.remove(lib); return r


rng = np.random.default_rng(seed); end = time.time() + limit; n = bad = 0; ctx = cl.Context([gpu])
given = [l.strip() for f in files for l in open(f) if l.strip()]
while n < len(given) if files else time.time() < end:
    src = given[n] if files else source(); x, y = rng.integers(0, 2**32, (2, N), dtype="u4"); y[::3] &= 31; x[::5] &= 63; n += 1
    open(last, 'w').write(src + '\n'); c = in_c(src, x, y, n)
    for local in [None, (8,), (32,)] if files else [R.choice([None, (8,), (32,)])]:
        try:
            g = on_gpu(src, x, y, local)
        except cl.Error as e:
            bad += 1; print("FAILED TO RUN", str(e)[:200], src); break
        if (g != c).any():
            bad += 1; print(f"DIFFERENT in {np.count_nonzero(g != c)} of {4 * N}: {src}"); break
os.remove(last); os.rmdir(tmp); print(f"{n} random kernels, {bad} bad"); sys.exit(bad > 0)

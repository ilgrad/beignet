"""Random loads and stores of all integer types at related addresses, the graphics unit against the same code compiled as C
with gcc: every byte must match.    Usage: fuzz-memory.py [SECONDS] [SEED]"""

import ctypes, os, random, subprocess, sys, tempfile, time
import numpy as np, pyopencl as cl

limit, seed = (
    float(sys.argv[1]) if len(sys.argv) > 1 else 40,
    int(sys.argv[2]) if len(sys.argv) > 2 else 1,
)
R = random.Random(seed)
W, H, OWN, PAD = (
    32,
    8,
    64,
    4096,
)  # items, bytes of the output that belong to one item, bytes around the input
SIZES = {
    "uchar": 1,
    "char": 1,
    "ushort": 2,
    "short": 2,
    "uint": 4,
    "int": 4,
    "ulong": 8,
}
SHIM = """typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned int uint; typedef unsigned long ulong;
#define global
#define constant const
#define local
#define kernel
static uint gx, gy;
#define get_global_id(d) ((d) ? gy : gx)
"""
# The sum of a vector, and a vector of n, n + 1, ...
VECTORS = {
    "OpenCL": "".join(
        f"uint load{n}_{s}_{t}({s} const {t}*p){{{t}{n} v=vload{n}(0,p);return {'+'.join(f'(uint)v.s{k}*{k + 1}u' for k in range(n))};}}\n"
        for t in SIZES
        for n in (2, 3, 4)
        for s in ("global", "constant")
    )
    + "".join(
        f"void store{n}_{t}(global {t}*p,uint x){{vstore{n}(({t}{n})({','.join(f'({t})(x+{k}u)' for k in range(n))}),0,p);}}\n"
        for t in SIZES
        for n in (2, 3, 4)
    ),
    "C": "".join(
        f"static uint load{n}_{s}_{t}(const {t}*p){{return {'+'.join(f'(uint)p[{k}]*{k + 1}u' for k in range(n))};}}\n"
        for t in SIZES
        for n in (2, 3, 4)
        for s in ("global", "constant")
    )
    + "".join(
        f"static void store{n}_{t}({t}*p,uint x){{{''.join(f'p[{k}]=({t})(x+{k}u);' for k in range(n))}}}\n"
        for t in SIZES
        for n in (2, 3, 4)
    ),
}


def kernel(name):
    own = R.sample(list(SIZES), 2)
    bases = R.sample(
        [
            "x",
            "y*32+x",
            "y*32+x*3",
            "x*4",
            "(x^5)",
            "(x*7+y)%61",
            "y",
            "x*8+y",
            "3",
            "(int)(s&63)",
            "x/2",
        ],
        3,
    )

    def read(k=None):
        space, t = (
            R.choice(["global", "global", "constant"]),
            R.choice(list(SIZES)[:6] if R.random() < 0.9 else ["ulong"]),
        )
        p = "a" if space == "global" else "c"
        at = f"(({space} const {t}*){p})+{R.choice(bases)}+{R.randrange(-9, 10)}{f'+{k}*{R.choice([1, 1, 2, 32])}' if k and R.random() < 0.8 else ''}"
        n = R.choice([1, 1, 1, 1, 2, 3, 4])
        return f"(uint)*({at})" if n == 1 else f"load{n}_{space}_{t}({at})"

    def mine():
        """A place that only this item uses"""
        t = R.choice(own)
        n = R.choice([1, 1, 1, 2, 3, 4])
        return (
            t,
            n,
            f"((global {t}*)(o+(y*32+x)*{OWN}))+{R.randrange(0, OWN // SIZES[t] - n - 3 + 1)}",
        )

    def statement(depth, k=None):
        c = R.random()
        if c < 0.45:
            return f"s=s*{R.choice([1, 3, 31, 0x9E3779B1])}u+{read(k)};"
        if c < 0.55:
            return f"r^={read(k)}-{read(k)};"
        if c < 0.72:
            t, n, p = mine()
            p += f"+{k}" if k and SIZES[t] < 8 and R.random() < 0.5 else ""
            return f"*({p})=({t})(s^r);" if n == 1 else f"store{n}_{t}({p},s+r);"
        if c < 0.85:
            t, n, p = mine()
            return f"r+=(uint)*({p});" if n == 1 else f"r=r*5u+load{n}_global_{t}({p});"
        if depth and c < 0.93:
            v = "ijk"[depth]
            return f"for(int {v}=0;{v}<{R.randrange(1, 4)};{v}++){{{''.join(statement(depth - 1, v) for _ in range(R.randrange(1, 4)))}}}"
        if depth:
            return f"if({R.choice(['(s&1u)', '(x&1)', 'r<s', '(y>3)'])}){{{''.join(statement(depth - 1, k) for _ in range(R.randrange(1, 4)))}}}"
        return "s=(s<<7)|(s>>25);"

    body = "".join(statement(2) for _ in range(R.randrange(4, 14)))
    return (
        f"kernel void {name}(global uchar*a,constant uchar*c,global uchar*o,global uint*e){{int x=get_global_id(0),y=get_global_id(1);"
        f"uint s=x+1,r=y;a+={PAD};c+={PAD};{body}e[y*32+x]=s^r;}}"
    )


gpu = next(
    d for p in cl.get_platforms() for d in p.get_devices() if "Intel(R) HD" in d.name
)
context = cl.Context([gpu])
queue = cl.CommandQueue(context)
F = cl.mem_flags
tmp = tempfile.mkdtemp(prefix="fuzz-memory")
data = np.random.default_rng(seed)
start, count, bad = time.time(), 0, 0
while time.time() - start < limit and bad < 5:
    names = [f"k{count + n}" for n in range(16)]
    kernels = [kernel(n) for n in names]
    source = os.path.join(tmp, "k.c")
    with open(source, "w") as file:
        file.write(SHIM + VECTORS["C"] + "\n".join(kernels) + "\n")
        for n in names:
            file.write(
                f"void run_{n}(uchar*a,uchar*c,uchar*o,uint*e){{for(gy=0;gy<{H};gy++)for(gx=0;gx<{W};gx++){n}(a,c,o,e);}}\n"
            )
    library = os.path.join(tmp, f"k{count}.so")
    subprocess.run(
        [
            "gcc",
            "-O1",
            "-w",
            "-fwrapv",
            "-fno-strict-aliasing",
            "-shared",
            "-fPIC",
            "-o",
            library,
            source,
        ],
        check=True,
    )
    host = ctypes.CDLL(library)
    a, c = (data.integers(0, 256, 3 * PAD, np.uint8) for _ in range(2))
    A, C = (
        cl.Buffer(context, F.READ_ONLY | F.COPY_HOST_PTR, hostbuf=v) for v in (a, c)
    )
    program = cl.Program(context, VECTORS["OpenCL"] + "\n".join(kernels)).build(
        "-cl-std=CL3.0" if R.random() < 0.5 else ""
    )
    for n, text in zip(names, kernels):
        first = data.integers(0, 256, W * H * OWN, np.uint8)
        o, e = first.copy(), np.zeros(W * H, np.uint32)
        getattr(host, f"run_{n}")(
            *(ctypes.c_void_p(v.ctypes.data) for v in (a, c, o, e))
        )
        O, E = (
            cl.Buffer(context, F.READ_WRITE | F.COPY_HOST_PTR, hostbuf=first),
            cl.Buffer(context, F.READ_WRITE, e.nbytes),
        )
        getattr(program, n)(
            queue,
            (W, H),
            R.choice([None, (16, 8), (32, 1), (8, 8), (4, 4)]),
            A,
            C,
            O,
            E,
        )
        got_o, got_e = np.empty_like(o), np.empty_like(e)
        cl.enqueue_copy(queue, got_o, O)
        cl.enqueue_copy(queue, got_e, E)
        count += 1
        if not (np.array_equal(o, got_o) and np.array_equal(e, got_e)):
            bad += 1
            print(
                f"DIFFERENT: {np.sum(o != got_o)} bytes, {np.sum(e != got_e)} items\n{text}",
                flush=True,
            )
print(f"{count} random kernels, {bad} bad")
sys.exit(bad > 0)

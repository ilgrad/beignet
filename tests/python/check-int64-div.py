"""64-bit / and % on the graphics unit against the processor, with edge values and all magnitudes. Usage: check-int64-div.py [SECONDS] [SEED]"""
import sys, time
import numpy as np, pyopencl as cl
dev = next(d for p in cl.get_platforms() for d in p.get_devices() if d.type & cl.device_type.GPU); ctx = cl.Context([dev]); F = cl.mem_flags
q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); print(dev.name, dev.version)
seconds, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 20, int(sys.argv[2]) if len(sys.argv) > 2 else 1
S = """__kernel void both(__global T*o,__global const T*a,__global const T*b){int i=get_global_id(0);T x=a[i],y=b[i];o[2*i]=x/y;o[2*i+1]=x%y;}
__kernel void branch(__global T*o,__global const T*a,__global const T*b){int i=get_global_id(0);T x=a[i],y=b[i],r=7,s=9;if(x&1){r=x/y;if(y&2)s=y%(x|1);}o[2*i]=r;o[2*i+1]=s;}
__kernel void small(__global T*o,__global const T*a,__global const T*b){int i=get_global_id(0);T x=a[i]>>33,y=(b[i]>>33)|1;o[2*i]=x/y;o[2*i+1]=x%y;}
__kernel void fixed(__global T*o,__global const T*a,__global const T*b){int i=get_global_id(0);T x=a[i],y=b[i];o[2*i]=x/10+(x^y)%1000000007+x/3;o[2*i+1]=y%7+y/(T)0x123456789abcdL+100000000000000L/(x|1);}"""
def div(x, y):            # C rounds to zero, NumPy down
    if x.dtype == np.uint64: return x // y, x % y
    qu = x // y; r = x - qu * y; fix = (r != 0) & ((x < 0) != (y < 0)); return qu + fix, r - np.where(fix, y, 0)
def reference(name, a, b):
    t = a.dtype.type; one = t(1)
    if name == "both": return div(a, b)
    if name == "branch": x = div(a, b)[0]; y = div(b, a | one)[1]; c = (a & one) != 0; return np.where(c, x, t(7)), np.where(c & ((b & t(2)) != 0), y, t(9))
    if name == "small": return div(a >> t(33), (b >> t(33)) | one)
    k = lambda v: np.full_like(a, v)
    return div(a, k(10))[0] + div(a ^ b, k(1000000007))[1] + div(a, k(3))[0], div(b, k(7))[1] + div(b, k(0x123456789abcd))[0] + div(k(10**14), a | one)[0]
rng = np.random.default_rng(seed); n = 1 << 17; tested = bad = 0; end = time.time() + seconds; np.seterr(all="ignore")
edges = np.array(sorted({(v + d) % 2**64 for e in range(65) for v in (2**e, 2**64 - 2**e, 3 * 2**e // 2) for d in (-2, -1, 0, 1, 2)}), "u8")
progs = {t: cl.Program(ctx, S.replace("T", t)).build() for t in ("ulong", "long")}
while time.time() < end:
    for t, d in (("ulong", "u8"), ("long", "i8")):
        a, b = (rng.integers(0, 2**64, n, "u8") >> rng.integers(0, 64, n, "u8") for _ in range(2))
        c = rng.random(n) < .2; a[c] = rng.choice(edges, c.sum()); c = rng.random(n) < .2; b[c] = rng.choice(edges, c.sum())
        c = rng.random(n) < .2; a[c] = b[c] * (rng.integers(0, 2**64, c.sum(), "u8") >> rng.integers(0, 64, c.sum(), "u8")) + rng.integers(0, 3, c.sum(), "u8") - 1   # near a multiple
        if d == "i8": c = rng.random(n) < .5; a[c] = -a[c]; c = rng.random(n) < .5; b[c] = -b[c]
        b[b == 0] = 1; a, b = a.astype(d), b.astype(d)
        if d == "i8": b[(b == -1) & (a == -2**63)] = 1; a[(a == -1)] = 5; a[((a | 1) == -1)] = 6
        A, B = (cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x) for x in (a, b)); O = cl.Buffer(ctx, 0, 16 * n)
        for name in ("both", "branch", "small", "fixed"):
            getattr(progs[t], name)(q, (n,), (64,), O, A, B); o = np.empty((n, 2), d); cl.enqueue_copy(q, o, O); w = np.stack(reference(name, a, b), 1); e = np.nonzero((o != w).any(1))[0]; tested += 2 * n; bad += len(e)
            for i in e[:2]: print("WRONG", t, name, a[i], b[i], "got", o[i], "want", w[i])
print(f"{tested/1e6:.0f} million results, {bad} wrong")
for t in ("ulong", "long"):   # speed
    p = cl.Program(ctx, "__kernel void s(__global T*o,T k){T x=get_global_id(0)*k,s=0;for(int i=1;i<=16;i++){s+=x/(k+i);x+=s^k;}o[get_global_id(0)]=s;}".replace("T", t)).build().s; O = cl.Buffer(ctx, 0, 8 << 16); best = 9
    for _ in range(4): e = p(q, (1 << 16,), (64,), O, np.dtype("u8" if t[0] == "u" else "i8").type(0x123456789ab)); q.finish(); best = min(best, (e.profile.end - e.profile.start) * 1e-9)
    print(f"{t} division: {(16 << 16) / best / 1e6:.0f} million/s")

"""Fast float32 matrix product on the HD Graphics 4000 (beignet, cl_intel_subgroups).

    from gpu_matmul import MatMul
    mul = MatMul(); c = mul(a, b)          # NumPy arrays of any size, float32

Run as a program it checks and measures itself against NumPy: gpu_matmul.py [SIZE...]

How it works: a thread keeps an 8x32 block of C in its registers, so every number read from memory is used
8 or 32 times. B is cut into pieces of 64 columns x 256 rows (64 KB) that stay in the L3 cache of the graphics
unit (128 KB for data) while all of A streams past. Both matrices are first copied into the order of use."""
import sys, time
import numpy as np, pyopencl as cl
MR, NR, KC, BLOCK = 8, 32, 256, 2

def source():
    s = """#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define RD8(p) as_float8(intel_sub_group_block_read8((__global const uint*)(p)))
/* 16 numbers of row y from column x on; zeros outside of the matrix */
float16 line(__global const float*m,int rows,int cols,int y,int x){
  if(y<rows && x+16<=cols) return vload16(0,m+y*cols+x);
  int4 i=x+(int4)(0,1,2,3); if(y>=rows) return 0.0f; m+=y*cols; /* short lines: the last number again, then masked */
#define PART(d) select((float4)(0),(float4)(m[min(i.x+d,cols-1)],m[min(i.y+d,cols-1)],m[min(i.z+d,cols-1)],m[min(i.w+d,cols-1)]),i+d<cols)
  return (float16)(PART(0),PART(4),PART(8),PART(12));}
/* A: strips of 8 rows, [strip][k/16][row][16]    B: panels of 32 columns, [panel][k][32]    K: k rounded up to 16 */
__kernel void packa(__global float*o,__global const float*a,int m,int k,int K){int x=get_global_id(0),y=get_global_id(1);
  vstore16(line(a,m,k,y,x*16),0,o+(y/8)*8*K+x*128+y%8*16);}
__kernel void packb(__global float*o,__global const float*b,int k,int n,int K){int x=get_global_id(0),y=get_global_id(1);
  vstore16(line(b,k,n,y,x*16),0,o+(x/2)*32*K+y*32+x%2*16);}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mul(__global float*c,__global const float*A,__global const float*P,int N,int K,int k0,int k1){
"""
    s += f" int i=get_group_id(1)*{MR}, j=(get_group_id(0)+get_group_id(2)*{BLOCK})*{NR}, l=get_sub_group_local_id();\n if(j>=N) return;\n"
    s += " A+=i*K; P+=j*K; __global float*C=c+i*N+j+l;\n float " + ",".join(f"c{r}{v}=0" for r in range(MR) for v in "ab") + ";\n"
    s += " for(int k=k0;k<k1;k+=16){\n  float8 a=RD8(A+k*8);\n"
    for h in range(0, 16, 4):
        s += f"  {{ float8 b=RD8(P+k*32+{h*32});\n"
        for t in range(4):
            for r in range(MR): s += f"   c{r}a=mad(intel_sub_group_shuffle(a.s{r},{h+t}),b.s{2*t},c{r}a); c{r}b=mad(intel_sub_group_shuffle(a.s{r},{h+t}),b.s{2*t+1},c{r}b);\n"
        s += "  }\n"
    s += " }\n"
    for op, c in (("+=", "if(k0)"), ("=", "else")): s += f" {c}{{" + "".join(f"C[{r}*N]{op}c{r}a;C[{r}*N+16]{op}c{r}b;" for r in range(MR)) + "}\n"
    return s + "}\n"

up = lambda x, y: -(-x // y) * y

class MatMul:
    def __init__(self, ctx=None, queue=None):
        if ctx is None:
            dev = next(d for p in cl.get_platforms() for d in p.get_devices() if "cl_intel_subgroups" in d.extensions)
            ctx = cl.Context([dev])
        self.ctx, self.q = ctx, queue or cl.CommandQueue(ctx)
        p = cl.Program(ctx, source()).build(); self.packa, self.packb, self.mul = p.packa, p.packb, p.mul; self.tmp = {}
    def buffer(self, name, size):   # keep the work buffers, making them is slow
        b = self.tmp.get(name)
        if b is None or b.size < size: b = self.tmp[name] = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size)
        return b
    def run(self, C, A, B, m, k, n):
        """Buffers: A is m x k, B is k x n, C needs up(m, 8) x up(n, 32) floats, its rows are up(n, 32) apart."""
        M, K, N = up(m, MR), up(k, 16), up(n, NR); i = np.int32
        PA, PB = self.buffer("pa", 4*M*K), self.buffer("pb", 4*K*N)
        self.packa(self.q, (K//16, M), None, PA, A, i(m), i(k), i(K)); self.packb(self.q, (N//16, K), None, PB, B, i(k), i(n), i(K))
        for k0 in range(0, K, KC):
            e = self.mul(self.q, (16*BLOCK, M//MR, up(N//NR, BLOCK)//BLOCK), (16, 1, 1), C, PA, PB, i(N), i(K), i(k0), i(min(K, k0+KC)))
            self.q.flush()
        return e
    def __call__(self, a, b):
        a, b = np.ascontiguousarray(a, "f4"), np.ascontiguousarray(b, "f4"); (m, k), (k2, n) = a.shape, b.shape
        if k != k2: raise ValueError(f"shapes {a.shape} and {b.shape} do not fit")
        if 0 in (m, k, n): return np.zeros((m, n), "f4")
        A, B, C = self.buffer("a", a.nbytes), self.buffer("b", b.nbytes), self.buffer("c", 4*up(m, MR)*up(n, NR))
        cl.enqueue_copy(self.q, A, a, is_blocking=False); cl.enqueue_copy(self.q, B, b, is_blocking=False)
        self.run(C, A, B, m, k, n)
        out, _ = cl.enqueue_map_buffer(self.q, C, cl.map_flags.READ, 0, (m, up(n, NR)), "f4"); r = out[:, :n].copy(); del out
        return r

if __name__ == "__main__":
    mul, r = MatMul(), np.random.default_rng(1); print(mul.ctx.devices[0].name); worst = 0
    sizes = [(1, 1, 1), (8, 16, 32), (7, 15, 31), (9, 17, 33), (100, 300, 50), (257, 511, 1023), (640, 1, 640), (1, 700, 1)] + [tuple(map(int, r.integers(1, 600, 3))) for _ in range(40)]
    for m, k, n in sizes:
        a, b = r.standard_normal((m, k), "f4"), r.standard_normal((k, n), "f4"); w = a.astype("f8") @ b
        worst = np.maximum(worst, np.max(abs(mul(a, b) - w) / (abs(a.astype("f8")) @ abs(b) + 1e-30)))
    print(f"{len(sizes)} sizes, largest error {worst:.1e} of the sum of |a||b|", "ok" if worst < 1e-6 else "WRONG")
    for n in map(int, sys.argv[1:] or (256, 512, 1024, 1536, 2048, 3072)):
        a, b = r.random((2, n, n), "f4"); g = 2*n**3/1e9; F = cl.mem_flags
        A, B = (cl.Buffer(mul.ctx, F.READ_ONLY | F.COPY_HOST_PTR, hostbuf=x) for x in (a, b)); C = cl.Buffer(mul.ctx, F.READ_WRITE, 4*up(n, MR)*up(n, NR)); t = [9.]*3
        for _ in range(5):
            s = time.perf_counter(); mul.run(C, A, B, n, n, n); mul.q.finish(); t[0] = min(t[0], time.perf_counter()-s)
            s = time.perf_counter(); c = mul(a, b); t[1] = min(t[1], time.perf_counter()-s)
        time.sleep(1)
        for _ in range(5): s = time.perf_counter(); w = a @ b; t[2] = min(t[2], time.perf_counter()-s)
        print(f"{n:5}: {g/t[0]:6.1f} GFLOPS on the graphics unit, {g/t[1]:6.1f} with copies from and to NumPy, {g/t[2]:6.1f} NumPy on the processor, error {np.max(abs(c/w-1)):.0e}", flush=True)
    sys.exit(not worst < 1e-6)

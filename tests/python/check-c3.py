#!/usr/bin/env python3
"""Check what OpenCL C 3.x has and 1.2 does not: generic pointers, pointers in memory, atomic types.

  check-c3.py [WORD ...]     only tests whose name has one of the WORDs
"""
import os, sys, traceback, warnings
import numpy as np
os.environ.setdefault("PYOPENCL_NO_CACHE", "1"); warnings.filterwarnings("ignore")
import pyopencl as cl

ctx = cl.create_some_context(False); q = cl.CommandQueue(ctx); F = cl.mem_flags
rng = np.random.default_rng(1); bad = []; count = 0

def build(src): return cl.Program(ctx, src).build("-cl-std=CL3.0")
def buf(a): return cl.Buffer(ctx, F.READ_WRITE | F.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))
def read(b, n, dt): r = np.empty(n, dt); cl.enqueue_copy(q, r, b); return r
def check(name, got, want):
    global count
    count += 1; got, want = np.asarray(got), np.asarray(want)
    if not np.array_equal(got, want):
        j = np.argwhere(got != want); bad.append(name)
        print("BAD", name, f"{len(j)} of {got.size}, first {j[0]}: {got[tuple(j[0])]} not {want[tuple(j[0])]}")

N, G = 1024, 16
VALUES = {t: rng.integers(-100, 100, N * 16).astype(d) for t, d in
          dict(char="i1", short="i2", int="i4", long="i8", float="f4", double="f8").items()}

def test_spaces():
    """one function gets pointers to the three memories, known only when the kernel runs"""
    for t, v in VALUES.items():
        for n in (1, 2, 3, 4, 8, 16):
            T = t if n == 1 else f"{t}{n}"; w = 4 if n == 3 else n
            p = build(f"""__attribute__((noinline)) void twice(generic {T} *p) {{ *p = *p + *p; }}
            kernel void f(global {T} *g, local {T} *l, global const int *which) {{
              size_t i = get_global_id(0), j = get_local_id(0); {T} x[2]; x[0] = x[1] = g[i]; l[j] = g[i];
              generic {T} *p = which[i] == 0 ? (generic {T} *)&g[i] : which[i] == 1 ? (generic {T} *)&l[j] : (generic {T} *)&x[i & 1];
              twice(p); {T} r = *p;
              g[i] = r + (which[i] == 1 ? l[j] : ({T})0) + (which[i] == 2 ? x[~i & 1] : ({T})0); }}""")
            which = rng.integers(0, 3, N).astype("i4"); a = v[:N * w].reshape(N, w); b = buf(a)
            p.f(q, (N,), (G,), b, cl.LocalMemory(G * a.itemsize * w), buf(which))
            with np.errstate(over="ignore"): want = a * np.array([2, 4, 3], a.dtype)[which][:, None]
            check(f"{T} in three memories", read(b, a.shape, a.dtype)[:, :n], want[:, :n])

def test_vload():
    """vloadn and vstoren through generic pointers"""
    for t, v in VALUES.items():
        for n in (2, 3, 4, 8, 16):
            p = build(f"""kernel void f(global {t} *g, global {t} *out, local {t} *l, global const int *which) {{
              size_t i = get_global_id(0); int k = which[i]; {t} x[{n}]; for (int c = 0; c < {n}; ++c) x[c] = l[get_local_id(0) * {n} + c] = g[i * {n} + c];
              generic {t} *p = k == 0 ? (generic {t} *)g : k == 1 ? (generic {t} *)l : (generic {t} *)x;
              size_t at = k == 0 ? i : k == 1 ? get_local_id(0) : 0; {t}{n} r = vload{n}(at, p); vstore{n}(r + r, at, p);
              for (int c = 0; c < {n}; ++c) out[i * {n} + c] = p[at * {n} + c]; }}""")
            which = rng.integers(0, 3, N).astype("i4"); a = v[:N * n]; out = buf(a)
            p.f(q, (N,), (G,), buf(a), out, cl.LocalMemory(G * n * a.itemsize), buf(which))
            with np.errstate(over="ignore"): check(f"vload {t}{n}", read(out, N * n, a.dtype), a + a)

def test_queries():
    """to_global() and its friends, get_fence(), null"""
    p = build("""int kind(generic int *p) {
      return (to_global(p) != 0) | (to_local(p) != 0) << 1 | (to_private(p) != 0) << 2 | (p == 0) << 3 |
             ((get_fence(p) & CLK_LOCAL_MEM_FENCE) != 0) << 4; }
    kernel void f(global int *out, global int *g, local int *l, global const int *which) {
      size_t i = get_global_id(0); int x = 0, k = which[i];
      private int *none = k == 4 ? 0 : &x;
      out[i * 4] = kind(k == 0 ? (generic int *)&g[i] : k == 1 ? (generic int *)&l[0] : k == 2 ? (generic int *)&x : k == 3 ? (generic int *)0 : (generic int *)none);
      out[i * 4 + 1] = kind(l); out[i * 4 + 2] = kind(&x);
      generic int *p = k == 0 ? (generic int *)&g[i] : (generic int *)&x; *p = 5;
      global int *back = to_global(p); if (back) *back += 1; private int *own = to_private(p); if (own) *own += 2;
      out[i * 4 + 3] = k == 0 ? g[i] : x; }""")
    which = rng.integers(0, 5, N).astype("i4"); out = buf(np.zeros(N * 4, "i4")); g = buf(np.zeros(N, "i4"))
    p.f(q, (N,), (G,), out, g, cl.LocalMemory(64), buf(which)); r = read(out, (N, 4), "i4")
    check("kind of memory", r[:, 0], np.array([1, 18, 4, 8, 8])[which])
    check("known local", r[:, 1], np.full(N, 18)); check("known private", r[:, 2], np.full(N, 4))
    check("back from generic", r[:, 3], np.where(which == 0, 6, 7))

def test_pointers_in_memory():
    """lists and tables with pointers in buffers, the kernel does not know which buffer they mean"""
    p = build("""struct node { global struct node *next; int value; };
    kernel void link(global struct node *n, global struct node *m, global const int *order, int count) {
      int i = get_global_id(0); global struct node *me = i & 1 ? &m[i] : &n[i]; int j = order[i];
      me->value = i * 3; me->next = i == count - 1 ? 0 : j & 1 ? &m[j] : &n[j]; }
    kernel void sum(global struct node *n, global int *out) {
      int s = 0, k = 0; for (global struct node *p = n; p; p = p->next) { s += p->value ^ k; ++k; p->value = k; } out[0] = s; out[1] = k; }""")
    order = np.arange(1, N + 1).astype("i4"); n, m = buf(np.zeros(N * 2, "i4")), buf(np.zeros(N * 2, "i4")); out = buf(np.zeros(2, "i4"))
    p.link(q, (N,), None, n, m, buf(order), np.int32(N)); p.sum(q, (1,), None, n, out)
    check("linked list over two buffers", read(out, 2, "i4"), [sum((i * 3) ^ i for i in range(N)), N])
    both = [read(x, (N, 2), "i4")[:, 1] for x in (n, m)]
    check("writes to the list", np.where(np.arange(N) & 1, both[1], both[0]), np.arange(1, N + 1))

def test_atomics():
    """atomic types in global, local and generic memory"""
    p = build("""void add(generic atomic_int *p, int v) { atomic_fetch_add_explicit(p, v, memory_order_relaxed, memory_scope_work_group); }
    kernel void f(global atomic_int *g, local atomic_int *l, global int *out, global const int *v) {
      size_t i = get_global_id(0); if (get_local_id(0) == 0) atomic_init(l, 0); work_group_barrier(CLK_LOCAL_MEM_FENCE);
      add(v[i] & 1 ? (generic atomic_int *)g : (generic atomic_int *)l, v[i]);
      int old = atomic_load(g + 1), mine = v[i]; while (!atomic_compare_exchange_strong(g + 1, &old, old ^ mine)) ;
      atomic_fetch_max(g + 2, v[i]); atomic_fetch_min(g + 3, v[i]); atomic_fetch_or(g + 4, v[i]);
      work_group_barrier(CLK_LOCAL_MEM_FENCE); if (get_local_id(0) == 0) out[get_group_id(0)] = atomic_load(l); }""")
    v = rng.integers(0, 1 << 20, N).astype("i4"); g = buf(np.array([0, 0, 0, 1 << 30, 0], "i4")); out = buf(np.zeros(N // G, "i4"))
    p.f(q, (N,), (G,), g, cl.LocalMemory(4), out, buf(v))
    check("global atomics", read(g, 5, "i4"), [v[v & 1 == 1].sum(), np.bitwise_xor.reduce(v), v.max(), v.min(), np.bitwise_or.reduce(v)])
    check("local atomics", read(out, N // G, "i4"), np.where(v & 1, 0, v).reshape(-1, G).sum(1))

def test_structures():
    """structures copied as a whole, through generic pointers too"""
    p = build("""typedef struct { char a; int b[3]; double c; short3 d; } S;
    void copy(generic S *to, generic const S *from) { *to = *from; }
    kernel void f(global S *in, global S *out, local S *l) { size_t i = get_global_id(0); S x; copy(&x, &in[i]); x.b[1] += 1;
      copy(&l[get_local_id(0)], &x); copy(&out[i], &l[get_local_id(0)]); }""")
    dt = np.dtype(dict(names=list("abcd"), formats=["i1", ("i4", 3), "f8", ("i2", 3)], offsets=[0, 4, 16, 24], itemsize=32))
    a = np.zeros(N, dt); a["a"] = rng.integers(-99, 99, N); a["b"] = rng.integers(-99, 99, (N, 3)); a["c"] = rng.random(N); a["d"] = rng.integers(-99, 99, (N, 3))
    out = buf(np.zeros(N, dt)); p.f(q, (N,), (G,), buf(a), out, cl.LocalMemory(G * 32)); r = read(out, N, dt); a["b"][:, 1] += 1
    for k in "abcd": check(f"structure member {k}", r[k], a[k])

def test_variables():
    """variables of the program in global memory keep their values between kernels"""
    src = """typedef struct { int n; float f[3]; global int *p; } S;
    global int counter = 5; global atomic_int hits; static global short table[4] = {1, -2, 3, -4}; const global long big = 1L << 40;
    global int other[8] = {10, 11, 12}; constant char text[] = "ab"; global int zero;
    global S s = {7, {1.5f, 2.5f, 3.5f}, &other[2]}; global int *constant link = &other[1]; global int *global last = &counter; constant char *global word = text + 1;
    kernel void work(global int *mine) { static global int runs = 100; atomic_fetch_add(&hits, 1);
      if (get_global_id(0) == 0) { counter += 2; ++runs; mine[0] = runs; s.p = mine; other[3] = zero--; } }
    kernel void show(global long *o) { o[0] = counter; o[1] = atomic_load(&hits); o[2] = table[1] + table[2]; o[3] = big; o[4] = other[3]; o[5] = s.n + (int)(s.f[2] * 2);
      o[6] = *link; o[7] = *last; o[8] = *word; o[9] = s.p == &other[2] ? *s.p : -1; }
    kernel void none(global int *a) { a[get_global_id(0)] = 3; }"""
    first = build(src)
    for p in (first, cl.Program(ctx, ctx.devices, [first.binaries[0]]).build()):
        k = p.show; out = buf(np.zeros(10, "i8")); m = buf(np.zeros(N, "i4"))
        def show(): k(q, (1,), None, out); return read(out, 10, "i8")
        check("first values", show(), [5, 0, 1, 1 << 40, 0, 14, 11, 5, ord("b"), 12])
        for i in range(3): p.work(q, (N,), (G,), m)
        check("after three kernels", show(), [11, 3 * N, 1, 1 << 40, -2, 14, 11, 11, ord("b"), -1])
        check("static in a function", read(m, 1, "i4"), [103])
        check("size of the variables", p.get_build_info(ctx.devices[0], 0x1185) >= 84, True) # all but big, a constant that needs no memory

for name, f in list(globals().items()):
    if name.startswith("test_") and (len(sys.argv) < 2 or any(w in name for w in sys.argv[1:])):
        try: f()
        except Exception: bad.append(name); print("BAD", name, "\n".join(traceback.format_exc().splitlines()[-12:])[:1500])
        print(name, "done", flush=True)
print(f"{count} checks, {len(bad)} bad"); sys.exit(bool(bad))

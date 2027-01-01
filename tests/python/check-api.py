#!/usr/bin/env python3
"""Check the runtime of an OpenCL driver: buffers, queues, events, arguments, binaries, threads, error codes.

  check-api.py [-v] [SEED] [WORD ...]     only tests whose name has one of the WORDs

Random commands run on the device and on NumPy arrays, then everything is compared. Takes about half a minute.
"""
import os, sys, tempfile, threading, time, traceback, warnings
import numpy as np
os.environ.setdefault("PYOPENCL_NO_CACHE", "1"); warnings.filterwarnings("ignore")
import pyopencl as cl

args = sys.argv[1:]; verbose = "-v" in args; args = [x for x in args if x != "-v"]
seed = int(args.pop(0)) if args and args[0].isdigit() else 1
ctx = cl.create_some_context(False); dev = ctx.devices[0]; q = cl.CommandQueue(ctx); F = cl.mem_flags
rng = np.random.default_rng(seed); bad, count = [], 0
gpu = "Intel(R) HD" in dev.name

def check(name, got, want):
    global count
    count += 1; got, want = np.asarray(got), np.asarray(want)
    ok = got.shape == want.shape and np.array_equal(got, want)
    if not ok:
        bad.append(name); where = ""
        if got.shape == want.shape and got.ndim: j = np.argwhere(got != want); where = f" ({len(j)} of {got.size} differ, first at {j[0]}: {got[tuple(j[0])]} not {want[tuple(j[0])]})"
        if len(bad) < 40 or verbose: print("BAD", name + (where or f": {got} not {want}"), flush=True)

def raises(name, code, f):
    try: f(); got = "no error"
    except cl.Error as e: got = cl.status_code.to_string(e.code, "unknown error %d")
    check(name, got in code.split("|") and code or got, code)

def build(src, opt=""): return cl.Program(ctx, src).build(opt)
def new(size, flags=0): return cl.Buffer(ctx, F.READ_WRITE | flags, size)
def read(b, n, dt="u1", queue=None): r = np.empty(n, dt); cl.enqueue_copy(queue or q, r, b); return r

ADD = """kernel void add(global uchar *b, uchar v) { b[get_global_id(0)] += v; }
kernel void mix(global const uchar *a, global uchar *b) { size_t i = get_global_id(0); b[i] = a[i] * 3 + b[i]; }"""

def test_commands():
    """random reads, writes, copies, fills, rectangles, maps and kernels on buffers and parts of buffers"""
    p = build(ADD)
    for run in range(12):
        N = int(rng.choice([4096, 5000, 65536, 100003])); align = dev.mem_base_addr_align // 8; ooo = run % 3 == 2
        queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE if ooo else 0); last = []; log = []
        mem = [rng.integers(0, 256, N, "u1") for _ in range(3)]; views = []; keep = []
        for k, m in enumerate(mem):
            flag = [F.COPY_HOST_PTR, F.COPY_HOST_PTR | F.ALLOC_HOST_PTR, F.USE_HOST_PTR][k]; host = np.copy(m); keep.append(host)
            b = cl.Buffer(ctx, F.READ_WRITE | flag, hostbuf=host); views.append((b, m))
            o = int(rng.integers(0, N // 2 // align + 1)) * align; n = int(rng.integers(1, N - o + 1)); views.append((b.get_sub_region(o, n, F.READ_WRITE), m[o:o + n]))
        def go(e): last[:] = [e] if ooo else []
        for step in range(60):
            b, m = views[rng.integers(6)]; n = int(rng.integers(1, len(m) + 1)); o = int(rng.integers(0, len(m) - n + 1)); w = list(last); op = rng.integers(8); log.append((int(op), o, n))
            if op == 0: r = np.empty(n, "u1"); go(cl.enqueue_copy(queue, r, b, src_offset=o, wait_for=w)); check(f"commands: read after {log[-3:]}", r, m[o:o + n])
            elif op == 1: d = rng.integers(0, 256, n, "u1"); keep.append(d); go(cl.enqueue_copy(queue, b, d, dst_offset=o, is_blocking=bool(rng.integers(2)), wait_for=w)); m[o:o + n] = d
            elif op == 2:
                c, l = views[rng.integers(6)]; s = int(rng.integers(0, max(1, len(l) - n + 1))); n = min(n, len(l) - s)
                if np.shares_memory(m, l): continue       # the parts may overlap
                go(cl.enqueue_copy(queue, b, c, src_offset=s, dst_offset=o, byte_count=n, wait_for=w)); m[o:o + n] = l[s:s + n]
            elif op == 3:
                z = 1 << int(rng.integers(0, 8)); o = o // z * z; n = n // z * z
                if not n: continue
                pat = rng.integers(0, 256, z, "u1"); go(cl.enqueue_fill_buffer(queue, b, pat, o, n, wait_for=w)); m[o:o + n] = np.tile(pat, n // z)
            elif op == 4:
                fl = int(rng.integers(1, 4)); a, e = cl.enqueue_map_buffer(queue, b, fl, o, (n,), "u1", wait_for=w)
                if fl & 1: check("commands: map", a, m[o:o + n])
                if fl & 2: d = rng.integers(0, 256, n, "u1"); a[:] = d; m[o:o + n] = d
                go(a.base.release(queue))
            elif op == 5: v = int(rng.integers(256)); k = cl.Kernel(p, "add"); go(k(queue, (n,), None, b, np.uint8(v), global_offset=(o,), wait_for=w)); m[o:o + n] += np.uint8(v)
            elif op == 6:
                c, l = views[rng.integers(6)]; n = min(len(l), len(m))
                if np.shares_memory(m, l): continue
                k = cl.Kernel(p, "mix"); go(k(queue, (n,), None, c, b, wait_for=w)); m[:n] = l[:n] * np.uint8(3) + m[:n]
            else:
                pitch = int(rng.integers(1, 200)); rows = min(len(m) // pitch, 40)
                if rows < 1: continue
                x = int(rng.integers(0, pitch)); wd = int(rng.integers(1, pitch - x + 1)); y = int(rng.integers(0, rows)); h = int(rng.integers(1, rows - y + 1)); a = m[:pitch * rows].reshape(rows, pitch)
                if rng.integers(2): d = rng.integers(0, 256, (h, wd), "u1"); keep.append(d); go(cl.enqueue_copy(queue, b, d, buffer_origin=(x, y), host_origin=(0, 0), region=(wd, h), buffer_pitches=(pitch,), host_pitches=(wd,), wait_for=w)); a[y:y + h, x:x + wd] = d
                else: r = np.zeros((h, wd), "u1"); go(cl.enqueue_copy(queue, r, b, buffer_origin=(x, y), host_origin=(0, 0), region=(wd, h), buffer_pitches=(pitch,), host_pitches=(wd,), wait_for=w)); check("commands: read a rectangle", r, a[y:y + h, x:x + wd])
        queue.finish()
        for k in range(3): check(f"commands: buffer {k} after run {run}, {N} bytes", read(views[2 * k][0], N, queue=queue), mem[k])

def test_rect():
    """copies of boxes between buffers"""
    for _ in range(60):
        s, d = [tuple(int(v) for v in rng.integers(1, 30, 3)) for _ in range(2)]; r = [int(rng.integers(1, min(a, b) + 1)) for a, b in zip(s, d)]
        so, do = [[int(rng.integers(0, a - b + 1)) for a, b in zip(z, r)] for z in (s, d)]; a, b = rng.integers(0, 256, s, "u1"), rng.integers(0, 256, d, "u1")
        A, B = [cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=v) for v in (a, b)]
        cl.enqueue_copy(q, B, A, src_origin=so[::-1], dst_origin=do[::-1], region=r[::-1], src_pitches=(s[2], s[1] * s[2]), dst_pitches=(d[2], d[1] * d[2]))
        b[tuple(slice(o, o + n) for o, n in zip(do, r))] = a[tuple(slice(o, o + n) for o, n in zip(so, r))]; check(f"rect {s} {so} to {d} {do} size {r}", read(B, d), b)

def test_ids():
    """work item numbers for all dimensions, offsets and group sizes"""
    p = build("""kernel void ids(global uint *o) { uint d = get_work_dim(), i;
      i = (get_global_id(2) - get_global_offset(2)) * get_global_size(1); i = (i + get_global_id(1) - get_global_offset(1)) * get_global_size(0) + get_global_id(0) - get_global_offset(0);
      global uint *r = o + i * 16; r[0] = d; vstore3((uint3)(get_global_id(0), get_global_id(1), get_global_id(2)), 0, r + 1); vstore3((uint3)(get_local_id(0), get_local_id(1), get_local_id(2)), 1, r + 1); vstore3((uint3)(get_group_id(0), get_group_id(1), get_group_id(2)), 2, r + 1);
      vstore3((uint3)(get_local_size(0), get_local_size(1), get_local_size(2)), 3, r + 1); vstore3((uint3)(get_num_groups(0), get_num_groups(1), get_num_groups(2)), 4, r + 1); }""").ids
    for t in range(50):
        d = t % 3 + 1; l = [int(rng.choice([1, 2, 3, 4, 7, 8, 16])) for _ in range(d)]
        if t % 4 == 3: l = None; g = [int(v) for v in rng.integers(1, [4000, 60, 14][d - 1], d)]
        else:
            while np.prod(l) > min(dev.max_work_group_size, 512): l[int(np.argmax(l))] = 1
            g = [v * int(rng.integers(1, [90, 9, 5][d - 1])) for v in l]
        o = [int(v) for v in rng.integers(0, 1000, d)] if t % 2 else None; n = int(np.prod(g)); b = new(64 * n); cl.enqueue_fill_buffer(q, b, np.uint32(7), 0, 64 * n)
        p(q, g, l, b, global_offset=o); r = read(b, (n, 16), "u4"); name = f"ids: size {g} local {l} offset {o}"
        i = [np.unravel_index(np.arange(n), g[::-1])[d - 1 - k] if k < d else np.zeros(n, int) for k in range(3)]; w = np.zeros((n, 16), "u4"); w[:, 0] = d
        L = [int(v) for v in r[0, 10:13]] if l is None else l + [1] * (3 - d)
        if l is None and any(v < 1 for v in L): check(name, L, "a group size"); continue
        full = np.all([gk % lk == 0 for gk, lk in zip(g, L)])
        for k in range(3): w[:, 1 + k] = i[k] + (o[k] if o and k < d else 0); w[:, 4 + k] = i[k] % L[k]; w[:, 7 + k] = i[k] // L[k]; w[:, 10 + k] = L[k]; w[:, 13 + k] = -(-(g[k] if k < d else 1) // L[k])
        if full: check(name, r, w)
        else: check(name + " (uneven groups, numbers only)", r[:, :4], w[:, :4])

def test_arguments():
    """arguments of all types, structures, local memory; changed after the kernel was started"""
    ty = [("char", "i1"), ("uchar", "u1"), ("short", "i2"), ("ushort", "u2"), ("int", "i4"), ("uint", "u4"), ("long", "i8"), ("ulong", "u8"), ("float", "f4")]
    for t, dt in ty:
        for v in (1, 2, 3, 4, 8, 16):
            vec, real = t + (str(v) if v > 1 else ""), 4 if v == 3 else v; a = rng.integers(0, 100, real, "u1").astype(dt)
            k = build(f"kernel void f(char p, {vec} x, uchar r, global {t} *o, {vec} y) {{ " + (f"vstore{v}(x, 0, o); vstore{v}(y, 1, o);" if v > 1 else "o[0] = x; o[1] = y;") + " o[40] = p + r; }").f
            o = new(64 * 8); cl.enqueue_fill_buffer(q, o, np.uint8(0), 0, 512); k.set_arg(0, np.int8(5)); k.set_arg(1, a.tobytes()); k.set_arg(2, np.uint8(6)); k.set_arg(3, o); k.set_arg(4, (a + a.dtype.type(1)).tobytes())
            cl.enqueue_nd_range_kernel(q, k, (1,), None); r = read(o, 41, dt); check(f"arguments: {vec}", r[[*range(2 * v), 40]], np.concatenate([a[:v], a[:v] + a.dtype.type(1), [a.dtype.type(11)]]))
    k = build("typedef struct { char a; int b; short c; float d[3]; long e; } S; kernel void f(S s, global float *o, local int *t, constant int *c, int n) { int i = get_local_id(0); t[i] = i * c[n]; barrier(CLK_LOCAL_MEM_FENCE); o[get_global_id(0)] = s.a + s.b + s.c + s.d[2] + s.e + t[get_local_size(0) - 1 - i]; }").f
    s = np.zeros((), np.dtype([("a", "i1"), ("b", "i4"), ("c", "i2"), ("d", "f4", 3), ("e", "i8")], align=True)); s["a"], s["b"], s["c"], s["d"], s["e"] = -3, 1000, -20, (1, 2, .5), 1 << 20
    o = new(4 * 64); c = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=np.arange(16, dtype="i4") * 10); k(q, (64,), (16,), s, o, cl.LocalMemory(64), c, np.int32(3)); check("arguments: structure and local memory", read(o, 64, "f4"), np.tile(977.5 + (1 << 20) + np.arange(15, -1, -1) * 30, 4).astype("f4"))
    k = build("kernel void f(global uint *o, uint i, uint v) { o[i] = v; }").f; o = new(4 * 2000)
    for i in range(2000): k(q, (1,), None, o, np.uint32(i), np.uint32(i * i))
    check("arguments: 2000 small kernels", read(o, 2000, "u4"), np.arange(2000, dtype="u4") ** 2)

def test_programs():
    """binaries, separate compilation, headers, options, constants of the program"""
    src = "constant float T[5] = {1, 2, 4, 8, 16}; constant uchar U[3] = {7, 8, 9}; kernel void f(global float *o, int k) { size_t i = get_global_id(0); o[i] = T[(i + k) % 5] * X + U[i % 3]; } kernel void g(global float *o) { o[get_global_id(0)] = T[4]; }"
    i = np.arange(1000); want = (np.array([1, 2, 4, 8, 16.])[(i + 3) % 5] * 3 + np.array([7, 8, 9])[i % 3]).astype("f4"); o = new(4000)
    p = build(src, "-DX=3"); p.f(q, (1000,), None, o, np.int32(3)); check("programs: constants and options", read(o, 1000, "f4"), want); b = p.get_info(cl.program_info.BINARIES)[0]
    for k in range(3):
        z = cl.Program(ctx, [dev], [b]).build(); cl.enqueue_fill_buffer(q, o, np.float32(0), 0, 4000); z.f(q, (1000,), None, o, np.int32(3)); check(f"programs: binary, generation {k}", read(o, 1000, "f4"), want)
        check("programs: names in a binary", sorted(x.function_name for x in z.all_kernels()), ["f", "g"]); b = z.get_info(cl.program_info.BINARIES)[0]
    a = cl.Program(ctx, '#include "h.h"\nint twice(int x) { return ADD(x, x); }').compile(headers=[("h.h", cl.Program(ctx, "#define ADD(a, b) ((a) + (b))\n"))])
    c = cl.Program(ctx, "int twice(int x); kernel void f(global int *o) { o[get_global_id(0)] = twice(get_global_id(0)); }").compile()
    cl.link_program(ctx, [a, c]).f(q, (1000,), None, o); check("programs: compile and link", read(o, 1000, "i4"), 2 * i)
    with tempfile.TemporaryDirectory() as d:
        open(d + "/inc.h", "w").write("#define V 42\n"); build('#include "inc.h"\nkernel void f(global int *o) { o[0] = V; }', f"-I {d}").f(q, (1,), None, o); check("programs: include folder", read(o, 1, "i4"), [42])
    e = cl.Program(ctx, "kernel void f(global int *o) { o[0] = unknown_name; }")
    raises("programs: a wrong program is not built", "BUILD_PROGRAM_FAILURE", lambda: e.build(cache_dir=False)); check("programs: the message names the mistake", "unknown_name" in e.get_build_info(dev, cl.program_build_info.LOG), True)
    k = p.f; check("programs: number of arguments", k.num_args, 2); u = cl.Program(ctx, "kernel void f() {}")
    for what in "NUM_KERNELS", "KERNEL_NAMES": raises("programs: kernels before the build", "INVALID_PROGRAM_EXECUTABLE", lambda: u._get_prg().get_info(getattr(cl.program_info, what)))
    build("#ifndef cl_khr_subgroups\n#error\n#endif\nkernel void f(global int *o) { o[0] = 1; }").f(q, (1,), None, o); check("programs: extensions have macros", read(o, 1, "i4"), [1])
    build("kernel void f(global uint *o) { uint4 v = (uint4)(1, 2, 3, 4); uint *p = &v; o[0] = p[2]; }").f(q, (1,), None, o); check("programs: a pointer to a vector as one to its elements", read(o, 1, "u4"), [3])
    for opt, want in ("", [0, 0]), ("-cl-fast-relaxed-math", [1, 1]):
        p = cl.Program(ctx, "#ifndef __FAST_RELAXED_MATH__\n#define __FAST_RELAXED_MATH__ 0\n#endif\nkernel void f(global int *o) { o[0] = __FAST_RELAXED_MATH__; o[1] = __FINITE_MATH_ONLY__; }").build(opt, cache_dir=False)
        p.f(q, (1,), None, o); check(f"programs: macros of relaxed math, '{opt}'", read(o, 2, "i4"), want); check(f"programs: no messages, '{opt}'", p.get_build_info(dev, cl.program_build_info.LOG), "")

def test_events():
    """states, times, user events, markers, waiting"""
    pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); p = build(ADD); b = new(1 << 20); cl.enqueue_fill_buffer(pq, b, np.uint8(1), 0, 1 << 20)
    for what, f in dict(kernel=lambda: p.add(pq, (1 << 20,), None, b, np.uint8(1)), fill=lambda: cl.enqueue_fill_buffer(pq, b, np.uint8(3), 0, 1 << 20), read=lambda: cl.enqueue_copy(pq, np.empty(1 << 20, "u1"), b), marker=lambda: cl.enqueue_marker(pq)).items():
        e = f(); e.wait(); check(f"events: {what} is complete", e.command_execution_status, 0); t = [e.profile.queued, e.profile.submit, e.profile.start, e.profile.end]; check(f"events: times of a {what} are in order", t == sorted(t) and t[0] > 0, True)
    for n in range(20):
        u = cl.UserEvent(ctx); cl.enqueue_fill_buffer(q, b, np.uint8(5), 0, 1 << 20); q.finish(); e = p.add(q, (1000,), None, b, np.uint8(n), wait_for=[u]); r = np.zeros(1000, "u1"); f = cl.enqueue_copy(q, r, b, is_blocking=False, wait_for=[e])
        q.flush(); check("events: a kernel waits for its user event", e.command_execution_status > 0, True); done = []
        f.set_callback(0, lambda s: done.append(s)); threading.Timer(.002, lambda: u.set_status(0)).start(); f.wait(); check("events: result after the user event", r, np.full(1000, 5 + n, "u1"))
        for _ in range(200):
            if done: break
            time.sleep(.005)
        check("events: callback", done, [0])
    oq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE); slow = build("kernel void f(global uint *o) { uint i = get_global_id(0), v = i; for (int j = 0; j < 20000; j++) v = v * 3 + 1; o[i] = v ? i + 1 : 1; }", "-cl-std=CL3.0" if dev.version >= "OpenCL 3" else "").f; o = new(4 * 4099)
    for n in range(5):
        cl.enqueue_fill_buffer(oq, o, np.uint32(0), 0, 4 * 4099).wait(); slow(oq, (4099,), (16,) if gpu else None, o).wait(); r = np.empty(4099, "u4"); cl.enqueue_copy(oq, r, o); check("events: a kernel with uneven groups is complete", r, np.arange(1, 4100))
    u = cl.UserEvent(ctx); e = p.add(q, (10,), None, b, np.uint8(1), wait_for=[u]); u.set_status(-5); raises("events: a failed event stops what waits for it", "EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST", e.wait); check("events: status after a failed event", e.command_execution_status < 0, True)

def test_threads():
    """several threads build and run programs, each with its own queue"""
    errors = []
    def work(k):
        try:
            r = np.random.default_rng(k); lq = cl.CommandQueue(ctx)
            for j in range(12):
                m = int(r.integers(3, 1000)); p = cl.Program(ctx, f"kernel void f(global uint *o, global const uint *x) {{ size_t i = get_global_id(0); uint v = x[i]; for (int j = 0; j < {j + 3}; j++) v = v * {m}u + (v >> 7); o[i] = v; }}").build()
                n = int(r.integers(100, 50000)); x = r.integers(0, 1 << 32, n, "u4"); o = cl.Buffer(ctx, 0, 4 * n); p.f(lq, (n,), None, o, cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x)); g = np.empty(n, "u4"); cl.enqueue_copy(lq, g, o)
                for _ in range(j + 3): x = x * np.uint32(m) + (x >> np.uint32(7))
                if not np.array_equal(g, x): errors.append((k, j))
        except Exception as e: errors.append((k, str(e)[:200]))
    t = [threading.Thread(target=work, args=(k,)) for k in range(6)]; [x.start() for x in t]; [x.join() for x in t]; check("threads: 6 threads", errors, [])

def test_language():
    """asynchronous copies, atomics, half, long vectors, printf"""
    p = build("""kernel void a(global const int *x, global int *y, local int *t) { event_t e = async_work_group_copy(t, x + get_group_id(0) * 32, 32, 0); wait_group_events(1, &e); int i = get_local_id(0); t[i] += i; barrier(CLK_LOCAL_MEM_FENCE);
        e = async_work_group_copy(y + get_group_id(0) * 32, t, 32, 0); wait_group_events(1, &e); }
      kernel void s(global const int *x, global int *y, local int *t) { event_t e = async_work_group_strided_copy(t, x + get_group_id(0), 32, 5, 0); wait_group_events(1, &e); e = async_work_group_strided_copy(y + get_group_id(0) * 64, t, 32, 2, 0); wait_group_events(1, &e); }
      kernel void c(global int *o, global const uint *x) { uint v = x[get_global_id(0)]; atomic_add(o, v & 15); atomic_inc(o + 1); atomic_max(o + 2, (int)(v >> 1)); atomic_min(o + 3, (int)(v >> 1)); atomic_xor(o + 4, (int)v); atomic_or(o + 5, 1 << (v & 31)); atomic_sub(o + 6, 3); o[8 + atomic_inc(o + 7)] = get_global_id(0); }
      kernel void h(global const half *x, global float *f, global half *z) { size_t i = get_global_id(0); float v = vload_half(i, x); f[i] = v; vstore_half(v * 0.5f, i, z); }
      kernel void p(int a, float f, uint4 v) { printf("%d|%5.2f|%v4hlu|%s|%x|%c%%\\n", a, f, v, "text", 255, 'z'); }""")
    x = rng.integers(-1000, 1000, 1024, "i4"); X = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x); y = new(8192); cl.enqueue_fill_buffer(q, y, np.int32(0), 0, 8192); p.a(q, (1024,), (32,), X, y, cl.LocalMemory(128)); check("language: async copy", read(y, 1024, "i4"), x + np.tile(np.arange(32), 32))
    cl.enqueue_fill_buffer(q, y, np.int32(0), 0, 8192); p.s(q, (512,), (32,), X, y, cl.LocalMemory(128)); w = np.zeros((16, 32, 2), "i4"); w[..., 0] = x[np.arange(16)[:, None] + 5 * np.arange(32)]; check("language: async strided copy", read(y, 1024, "i4"), w.ravel())
    n = 5000; x = rng.integers(0, 1 << 32, n, "u4"); o = np.zeros(8 + n, "i4"); o[3] = 2**31 - 1; O = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=o); p.c(q, (n,), None, O, cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x)); r = read(O, 8 + n, "i4")
    check("language: atomics", r[:8], np.array([(x & 15).sum(), n, (x >> 1).max(), (x >> 1).min(), np.bitwise_xor.reduce(x), np.bitwise_or.reduce(np.uint32(1) << (x & 31)), -3 * n, n]).astype("u4").view("i4")); check("language: atomic numbers are unique", np.sort(r[8:]), np.arange(n))
    x = np.arange(65536, dtype="u2").view("f2"); X = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x); f, z = new(4 * 65536), new(2 * 65536); p.h(q, (65536,), None, X, f, z); ok = ~np.isnan(x); v = x.astype("f4"); check("language: half to float", read(f, 65536, "f4")[ok], v[ok]); check("language: float to half", read(z, 65536, "f2")[ok], (v * np.float32(.5)).astype("f2")[ok])
    with tempfile.TemporaryFile() as t:
        sys.stdout.flush(); old = os.dup(1); os.dup2(t.fileno(), 1)
        try: p.p(q, (1,), None, np.int32(-5), np.float32(3.14159), np.array([1, 2, 3, 4], "u4")); q.finish(); import ctypes; ctypes.CDLL(None).fflush(None)
        finally: os.dup2(old, 1); os.close(old)
        t.seek(0); check("language: printf", t.read().decode(), "-5| 3.14|1,2,3,4|text|ff|z%\n")

def test_vectors():
    """vectors at any address and vectors that are only partly filled"""
    types = dict(char="i1", short="i2", int="i4", float="f4", long="i8"); offsets = (0, 1, 2, 3, 4, 7); n = 40
    for t, dt in types.items():
        size = np.dtype(dt).itemsize; parts = [(w, s, list(range(16)[i])) for w in (4, 8, 16) for s, i in (("lo", slice(w // 2)), ("hi", slice(w // 2, w)), ("odd", slice(1, w, 2)), (f"s{w - 1:x}", slice(w - 1, w)))]
        p = build("".join(f"""struct __attribute__((packed)) s{w} {{ {t}{w} v; }};
              kernel void a{w}(global const uchar *x, global uchar *y, uint o) {{ size_t i = get_global_id(0) * sizeof(struct s{w}) + o; ((global struct s{w} *)(y + i))->v = ((global const struct s{w} *)(x + i))->v + ({t})1; }}""" for w in (2, 4, 8, 16)) +
            "".join(f"kernel void {s}_{w}(global const {t}{len(i) if len(i) > 1 else ''} *x, global {t}{w} *y) {{ {t}{w} v; v.{s} = x[get_global_id(0)]; y[get_global_id(0)] = v; }}\n" for w, s, i in parts))
        for w in (2, 4, 8, 16):
            for o in offsets:
                x = rng.integers(-100, 100, n * w).astype(dt); m = np.full(n * w * size + 16, 7, "u1"); h = m.copy(); h[o:o + x.nbytes] = x.view("u1"); m[o:o + x.nbytes] = (x + x.dtype.type(1)).view("u1")
                y = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=np.full(len(m), 7, "u1")); getattr(p, f"a{w}")(q, (n,), None, cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=h), y, np.uint32(o)); check(f"vectors: {t}{w} at offset {o}", read(y, len(m)), m)
        for w, s, i in parts:
            x = rng.integers(-100, 100, n * len(i)).astype(dt); y = new(n * w * size); getattr(p, f"{s}_{w}")(q, (n,), None, cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x), y); check(f"vectors: only .{s} of {t}{w}", read(y, n * w, dt).reshape(n, w)[:, i].ravel(), x)

def test_groups():
    """functions over a whole group; what the device can not do has to be a build error, not a wrong result"""
    if not gpu: return
    for t, dt in dict(int="i4", uint="u4", float="f4", long="i8", ulong="u8", double="f8").items():
        x = rng.integers(0, 100, 256).astype(dt); X = cl.Buffer(ctx, F.COPY_HOST_PTR, hostbuf=x)
        for level, size in ("work", 64), ("sub", 16):
            g = x.reshape(-1, size); names = [a + b for a in ("reduce_", "scan_inclusive_") for b in ("add", "min", "max")]; p = build("".join(f"kernel void {f}(global const {t} *x, global {t} *y) {{ size_t i = get_global_id(0); y[i] = {level}_group_{f}(x[i]); }}\n" for f in names))
            for f in names: y = new(x.nbytes); getattr(p, f)(q, (256,), (64,), X, y); w = dict(add=np.add, min=np.minimum, max=np.maximum)[f[-3:]].accumulate(g, 1); check(f"groups: {level}_group_{f} {t}", read(y, 256, dt), (np.repeat(w[:, -1], size) if "reduce" in f else w.ravel()))
    for name, src in dict(int128="kernel void f(global ulong *x) { x[0] = ((unsigned __int128)x[1] * x[2]) >> 64; }").items():
        raises(f"groups: {name} is a build error", "BUILD_PROGRAM_FAILURE", lambda: cl.Program(ctx, src).build(cache_dir=False))

def test_errors():
    """wrong calls must give the error code of the specification and leave the driver working"""
    b = new(100); p = build(ADD); r = np.empty(200, "u1"); k = cl.Kernel(p, "add")
    raises("errors: kernel without arguments", "INVALID_KERNEL_ARGS", lambda: cl.enqueue_nd_range_kernel(q, cl.Kernel(p, "add"), (1,), None))
    raises("errors: read past the end", "INVALID_VALUE", lambda: cl.enqueue_copy(q, r, b)); raises("errors: copy past the end", "INVALID_VALUE", lambda: cl.enqueue_copy(q, new(100), b, byte_count=50, src_offset=80))
    raises("errors: fill with a wrong offset", "INVALID_VALUE", lambda: cl.enqueue_fill_buffer(q, b, np.uint32(1), 2, 8)); raises("errors: buffer of size 0", "INVALID_BUFFER_SIZE", lambda: new(0)); raises("errors: buffer too large", "INVALID_BUFFER_SIZE|MEM_OBJECT_ALLOCATION_FAILURE", lambda: new(1 << 45) if dev.max_mem_alloc_size < 1 << 45 else None)
    big = 2 * dev.max_work_group_size; B = new(big); k.set_args(B, np.uint8(1)); raises("errors: group too large", "INVALID_WORK_GROUP_SIZE|INVALID_WORK_ITEM_SIZE", lambda: cl.enqueue_nd_range_kernel(q, k, (big,), (big,)))
    raises("errors: group does not divide the size", "INVALID_WORK_GROUP_SIZE|no error", lambda: cl.enqueue_nd_range_kernel(q, k, (10,), (3,))); raises("errors: argument of a wrong size", "INVALID_ARG_SIZE", lambda: k.set_arg(1, np.uint32(1))); raises("errors: argument number", "INVALID_ARG_INDEX", lambda: k.set_arg(2, np.uint8(1)))
    raises("errors: unknown kernel", "INVALID_KERNEL_NAME", lambda: cl.Kernel(p, "nothing")); raises("errors: overlapping copy", "MEM_COPY_OVERLAP", lambda: cl.enqueue_copy(q, b, b, byte_count=50, src_offset=0, dst_offset=20))
    raises("errors: unknown option", "INVALID_BUILD_OPTIONS|BUILD_PROGRAM_FAILURE", lambda: cl.Program(ctx, ADD).build("-no-such-option", cache_dir=False))
    raises("errors: broken binary", "INVALID_BINARY", lambda: cl.Program(ctx, [dev], [b"not a program"]).build()); raises("errors: part of a part", "INVALID_MEM_OBJECT", lambda: b.get_sub_region(0, 50).get_sub_region(0, 10))
    raises("errors: global size 0", "INVALID_GLOBAL_WORK_SIZE" if dev.version < "OpenCL 2.1" else "no error", lambda: cl.enqueue_nd_range_kernel(q, k, (0,), None).wait()); raises("errors: group size 0", "INVALID_WORK_GROUP_SIZE|INVALID_WORK_ITEM_SIZE", lambda: cl.enqueue_nd_range_kernel(q, k, (8,), (0,)))
    raises("errors: group size of the kernel", "INVALID_WORK_GROUP_SIZE", lambda: cl.enqueue_nd_range_kernel(q, build("__attribute__((reqd_work_group_size(8, 1, 1))) kernel void f() {}").f, (8,), (4,)))
    raises("errors: header with a very long name", "COMPILE_PROGRAM_FAILURE", lambda: cl.Program(ctx, "int x;").compile(headers=[("a" * 5000, cl.Program(ctx, "\n"))]))
    x = np.arange(100, dtype="u1"); cl.enqueue_copy(q, b, x); k(q, (100,), None, b, np.uint8(1)); check("errors: the driver still works", read(b, 100), x + 1)

def test_memory():
    """no memory is lost when objects are made and released again"""
    rss = lambda: int(open("/proc/self/statm").read().split()[1]) * 4096 >> 10; k = build(ADD).add    # pyopencl itself loses memory for every new kernel object
    def once(n):
        for i in range(n):
            b = new(70000); e = k(q, (100,), None, b, np.uint8(1)); s = b[0:4096]; e.wait(); cl.enqueue_copy(q, np.empty(64, "u1"), s); e = cl.UserEvent(ctx); e.set_status(0); del b, s, e
    once(500); a = rss(); once(3000); check("memory: 3000 rounds of buffer, part and event need less than 3 MB more", max(0, rss() - a - 3072), 0)
    def programs(n):
        for i in range(n): cl.Program(ctx, ADD + f"// {n} {i}").build(cache_dir=False)
    programs(20); a = rss(); programs(40); check("memory: 40 programs need less than 20 MB more", max(0, rss() - a - 20480), 0)

print(cl.get_platforms()[0].version, dev.name, "seed", seed); t0 = time.time()
for name, f in [(k[5:], v) for k, v in list(globals().items()) if k.startswith("test_")]:
    if args and not any(w in name for w in args): continue
    rng = np.random.default_rng(seed); t = time.time()
    try: f()
    except Exception as e: check(f"{name}: {type(e).__name__} {str(e)[:300]}", "stopped", "finished"); verbose and traceback.print_exc()
    if verbose: print(f"{name}: {time.time() - t:.1f} s", flush=True)
print(f"{count} checks, {len(bad)} bad, {time.time() - t0:.0f} s"); sys.exit(bool(bad))

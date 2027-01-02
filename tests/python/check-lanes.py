"""All work items get the same numbers, so all of them have to give the same result. Needs no other reference.

The items of a thread share the decisions of its branches. If a comparison is not ready for some of them, they take the wrong way, but only
sometimes: so every kernel runs for many items, several times. The bounds and conditions come from calculations right before they are used."""
import random, sys, time

import numpy as np
import pyopencl as cl

ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
queue = cl.CommandQueue(ctx)
double = "cl_khr_fp64" in ctx.devices[0].extensions
ITEMS, STEPS = 16384, 48
TYPES = ["float", "int", "uint", "short", "uchar", "long"] + ["double"] * double
# numbers that are the same for all items: u is known to be, v is not (the compiler cannot know that x is always 0)
VALUES = ["({t})(i & 7)", "({t})(in[i].y * 5)", "({t})(in[i].z * 9 / m)", "({t})sqrt((float)i)", "({t})({a} + 1)", "({t})({a} * ({t})2)", "({t})(in[i].x * 7 + x)", "({t})(v * 4)"]
BODIES = ["c += one;", "s += v;", "s = s * 0.5f + v / m;", "c ^= i * 3 + one;", "s += sqrt(v);", "{ float w = v * v; s -= w; c += (int)w; }", "s += native_exp2(-v);"]


def condition(r):
    t = r.choice(TYPES)
    a = r.choice(VALUES[:4]).format(t=t, a="1")
    return f"{a} {r.choice(['<', '<=', '>', '!=', '=='])} {r.choice(VALUES).format(t=t, a=a)}"


def statement(r, depth, names):
    body = lambda: "{ " + " ".join(statement(r, depth - 1, names) for _ in range(r.randint(1, 2))) + " }"
    kind = r.choice(["body", "if", "else", "for", "while", "choice", "break"]) if depth else "body"
    if kind == "body": return r.choice(BODIES)
    if kind == "if": return f"if ({condition(r)}) {body()}"
    if kind == "else": return f"if ({condition(r)}) {body()} else {body()}"
    if kind == "choice": return f"s += {condition(r)} ? v : m;"
    j, t = f"j{len(names)}", r.choice([t for t in TYPES if t != "uchar"])
    names.append(j)
    bound = r.choice(["in[i].y * 5", "in[i].z * 9 / m", "(i & 3)", "e", "in[i].x * 4 + x"])
    if kind == "for": return f"for ({t} {j} = 0; {j} < {bound}; {j} += 1) {body()}"
    if kind == "while": return f"{{ {t} {j} = 0; do {{ {j} += 1; {body()} }} while ({j} < {bound}); }}"
    return f"for (int {j} = 0; {j} < 6; {j}++) {{ {r.choice(BODIES)} if ({j} >= {bound}) break; {r.choice(BODIES)} }}"


def check(body, name):
    """In how many threads was the result of an item another one than that of most items?"""
    text = ("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" if double else "") + f"""kernel void k(global const float4 *in, global float2 *out, int n, float e, float m) {{
  size_t g = get_global_id(0); int x = g >> 31, one = 1 + x, c = 0; float s = 0;
  for (int i = 0; i < n; i++) {{ float v = in[i].x + x; {body} }}
  out[g] = (float2)(s, c);
}}"""
    kernel = cl.Program(ctx, text).build().k
    kernel.set_args(numbers, results, np.int32(STEPS), np.float32(3), np.float32(1.5))
    got, wrong = np.empty((ITEMS, 2), "u4"), 0
    for _ in range(4):
        cl.enqueue_copy(queue, results, np.arange(2 * ITEMS, dtype="u4"))  # a thread that ends too early leaves its numbers there
        cl.enqueue_nd_range_kernel(queue, kernel, (ITEMS,), (16,))
        cl.enqueue_copy(queue, got, results)
        values, counts = np.unique(got, axis=0, return_counts=True)
        wrong += len(np.unique(np.nonzero((got != values[counts.argmax()]).any(1))[0] // 16))
    if wrong: print(f"BAD {name}: {wrong} of {4 * ITEMS // 16} threads\n{body}", flush=True)
    return bool(wrong)


numbers = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.random.default_rng(1).random((STEPS, 4), "f4"))
results = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, ITEMS * 8)
limit, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 40, int(sys.argv[2]) if len(sys.argv) > 2 else 1
bad = sum([
    check("float q = v / m, w = 1; for (int j = 0; j < e; j++) { w *= q; c += one; } s += w;", "loop after a division"),
    check("float q = v / m; if ((float)(i & 7) < e) c += one; else s += q * q; s += q;", "else after a division"),
])
count, start = 2, time.time()
while time.time() - start < limit:
    r = random.Random(seed * 1000000 + count)
    bad += check(" ".join(statement(r, 2, []) for _ in range(r.randint(1, 3))), f"program {count}")
    count += 1
print(f"{count} programs, {bad} bad")
sys.exit(bad > 0)

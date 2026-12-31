"""pown, and all the power functions with exponents that are constants: the library has short forms for some of them"""

import sys

import numpy as np
import pyopencl as cl

context = cl.create_some_context(False)
queue = cl.CommandQueue(context)
flags = cl.mem_flags
exponents = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, -0.5, 0.5, 1.5, 2.2, -2.5]
kernels, cases = "", []
for y in exponents:
    for function in ("pow", "powr", "native_powr", "pown"):
        if function == "pown" and y != int(y):
            continue
        constant = f"({y})" if function == "pown" else f"({float(y)}f)"
        name = f"k{len(cases)}"
        kernels += f"kernel void {name}(global float *r, global float *a) {{ int i = get_global_id(0); r[i] = {function}(a[i], {constant}); }}\n"
        cases.append((name, function, y))
kernels += "kernel void variable(global float *r, global float *a, int n) { r[get_global_id(0)] = pown(a[get_global_id(0)], n); }\n"

rng = np.random.default_rng(1)
special = np.array(
    [
        0.0,
        -0.0,
        1,
        -1,
        2,
        -2,
        np.inf,
        -np.inf,
        np.nan,
        2.0**64,
        -(2.0**-63.5),
        2.0**-63.5,
        2.0**126,
        3e38,
        -3e38,
        1.2e-38,
    ]
)
some = np.exp2(rng.uniform(-126, 128, 6000)) * rng.choice([-1, 1], 6000)
near = rng.uniform(-4, 4, 4000)
x = np.concatenate([special, some, near]).astype(np.float32)
program = cl.Program(context, kernels).build()
source = cl.Buffer(context, flags.COPY_HOST_PTR, hostbuf=x)
target = cl.Buffer(context, flags.WRITE_ONLY, x.nbytes)
tiny = 2.0**-126


def expected(function, y):
    with np.errstate(all="ignore"):
        r = np.float_power(x.astype(np.float64), np.float64(np.float32(y)))
        if function.endswith("powr"):
            r = np.where(x < 0, np.nan, np.where((x == 0) & (y != 0), np.abs(r), r))
            r = np.where(np.isnan(x) | ((y == 0) & ((x == 0) | np.isinf(x))), np.nan, r)
    return r


def check(name, function, y, got):
    with np.errstate(all="ignore"):
        want, got = expected(function, y), got.astype(np.float64)
    use = np.ones(len(x), bool)
    if function == "native_powr":  # only defined for x >= 0, with any error
        use = (x > 0) & (np.abs(want) < 1e38) & (np.abs(want) > tiny) & (x < 1e38)
    with np.errstate(all="ignore"):
        rounded = want.astype(np.float32).astype(np.float64)
        ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(want), tiny))) - 23)
        close = np.abs(got - want) <= 16 * ulp * (8 if function == "native_powr" else 1)
    good = close | (np.isnan(got) & np.isnan(want)) | (got == rounded)
    good |= (np.abs(want) < tiny) & (got == 0)  # flushed
    good |= (
        (np.abs(want) > 2.0**128 * (1 - 2.0**-19))
        & np.isinf(got)
        & (np.sign(got) == np.sign(want))
    )
    same_sign = (
        (np.signbit(got) == np.signbit(want))
        | np.isnan(want)
        | (function == "native_powr")
    )
    wrong = np.flatnonzero(use & ~(good & same_sign))
    for i in wrong[:2]:
        print(f"{name} {function}({x[i]!r}, {y}) = {got[i]!r}, expected {want[i]!r}")
    return len(wrong) > 0


bad = 0
result = np.empty_like(x)
for name, function, y in cases:
    cl.Kernel(program, name)(queue, x.shape, None, target, source)
    cl.enqueue_copy(queue, result, target)
    bad += check(name, function, y, result)
for n in range(-6, 7):
    cl.Kernel(program, "variable")(queue, x.shape, None, target, source, np.int32(n))
    cl.enqueue_copy(queue, result, target)
    bad += check("variable", "pown", n, result)
print(f"{len(cases) + 13} powers, {bad} bad")
sys.exit(bad > 0)

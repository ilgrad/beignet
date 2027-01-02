"""Training of decision trees with LightGBM on the GPU against the processor.

Needs lightgbm (the package from PyPI has OpenCL) and numpy. The GPU adds up the gradients of all rows in histograms with float, the processor
with double, so the trees may differ in the last places: the quality of the model on rows that it has not seen has to be the same.
With --speed it measures instead: seconds of the training on the processor and on the GPU."""
import statistics, sys, time

import lightgbm as lgb
import numpy as np

r = np.random.default_rng(1)


def table(rows, columns):
    x = r.normal(size=(rows, columns)).astype("f4")
    y = x[:, 0] * x[:, 1] + np.sin(3 * x[:, 2]) + x[:, 3] ** 2 - 1 + 0.3 * r.normal(size=rows)
    return x, y


def train(data, objective, leaves, bins, trees, gpu):
    settings = {"objective": objective, "num_leaves": leaves, "max_bin": bins, "verbosity": -1, "seed": 1, "device_type": "gpu" if gpu else "cpu", "num_threads": 4}
    start = time.perf_counter()
    return lgb.train(settings, data, trees), time.perf_counter() - start


if "--speed" in sys.argv:
    for name, rows, columns, bins in (("200,000 rows, 28 columns", 200000, 28, 63), ("1,000,000 rows, 28 columns", 1000000, 28, 63), ("200,000 rows, 200 columns", 200000, 200, 63)):
        x, y = table(rows, columns)
        times = {False: [], True: []}
        for gpu in (True, False, True, True, False, False, True):
            data = lgb.Dataset(x, y, params={"max_bin": bins, "device_type": "gpu" if gpu else "cpu", "verbosity": -1}).construct()
            # the difference leaves out the compilation of the kernels
            first, all = (train(data, "regression", 63, bins, trees, gpu)[1] for trees in (2, 22))
            times[gpu].append(all - first)
        cpu, gpu = (statistics.median(times[gpu]) for gpu in (False, True))
        print(f"| {name} | {cpu:.2f} | {gpu:.2f} | {cpu / gpu:.1f} |", flush=True)
    sys.exit()

bad = tested = 0
x, y = table(120000, 20)
for objective in ("regression", "regression_l1", "binary", "multiclass"):
    for leaves, bins in ((31, 63), (127, 255), (15, 15)):
        target = {"binary": y > 0, "multiclass": np.digitize(y, (-1, 1))}.get(objective, y).astype("f4")
        extra = {"num_class": 3} if objective == "multiclass" else {}
        loss = []
        for gpu in (False, True):
            settings = {"objective": objective, "num_leaves": leaves, "max_bin": bins, "verbosity": -1, "seed": 1, "device_type": "gpu" if gpu else "cpu", "num_threads": 4} | extra
            data = lgb.Dataset(x[:80000], target[:80000], params=settings)
            test = lgb.Dataset(x[80000:], target[80000:], reference=data)
            result = {}
            lgb.train(settings, data, 20, valid_sets=[test], callbacks=[lgb.record_evaluation(result)])
            loss.append(next(iter(result["valid_0"].values()))[-1])
        ok = abs(loss[0] - loss[1]) <= 2e-3 * loss[0]
        tested, bad = tested + 1, bad + (not ok)
        print(f"{objective:14} {leaves:3} leaves, {bins:3} bins {'ok ' if ok else 'BAD'} loss {loss[0]:.6f} on the processor, {loss[1]:.6f} on the GPU", flush=True)
print(f"{tested} models, {bad} bad")
sys.exit(bad > 0)

"""Benchmark warm CPU reductions on an in-memory contiguous float32 matrix."""

from statistics import median
from time import perf_counter

import numpy as np
from molamodel import MolaModel, Report
from rich import print

a = np.random.default_rng(42).standard_normal((4096, 4096), dtype=np.float32)
model = MolaModel({"matrix": a})


def numpy_stats():
    return (
        np.mean(a, dtype=np.float64),
        np.std(a, dtype=np.float64),
        a.min(),
        a.max(),
        np.sqrt(np.einsum("ij,ij->", a, a, dtype=np.float64)),
        np.count_nonzero(a == 0),
        np.isnan(a).sum(),
        np.isinf(a).sum(),
    )


def model_stats():
    r = model.weights().rows[0]
    return (
        r["mean"],
        r["std"],
        r["min"],
        r["max"],
        r["l2"],
        r["zero_pct"] * a.size / 100,
        r["nan"],
        r["inf"],
    )


if __name__ == "__main__":
    np.testing.assert_allclose(numpy_stats(), model_stats(), rtol=1e-8, atol=1e-9)
    rows = []
    for run in (numpy_stats, model_stats):
        times = []
        for _ in range(7):
            start = perf_counter()
            run()
            times.append(perf_counter() - start)
        t = median(times)
        rows.append({"method": run.__name__, "median_ms": t * 1000, "million_values_s": a.size / 1e6 / t})
    print(Report("CPU · 64 MiB", rows, {"runs": 7, "dtype": "float32"}))

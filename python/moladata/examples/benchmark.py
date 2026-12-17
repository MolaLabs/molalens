"""CPU benchmark for a complete in-memory numeric profile."""

from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa
from moladata import Dataset

rng = np.random.default_rng(42)
table = pa.table({f"x{i}": rng.normal(size=2_000_000).astype(np.float32) for i in range(8)})
dataset = Dataset(table)
p = dataset.profile()
for name in table.column_names:
    x = table[name].chunk(0).to_numpy()
    np.testing.assert_allclose(
        [p[name]["mean"], p[name]["std"]], [x.mean(dtype=float), x.std(dtype=float)], rtol=1e-8
    )
times = []
for _ in range(7):
    start = perf_counter()
    dataset.profile()
    times.append(perf_counter() - start)
t = median(times)
print(
    f"{table.num_rows:,} rows × {table.num_columns} float32 columns. Median of 7 runs: {1000 * t:.2f} ms, {table.num_rows * table.num_columns / t / 1e6:.1f} million values/s"
)

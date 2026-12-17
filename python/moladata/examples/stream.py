"""Stream 1 GiB of generated float32 batches. Run in a fresh Unix process."""

import resource
import sys
from time import perf_counter

import numpy as np
import pyarrow as pa
from moladata import Dataset

rows = 65536
chunks = 512
schema = pa.schema([(f"x{i}", pa.float32()) for i in range(8)])


def batches():
    rng = np.random.default_rng(42)
    for _ in range(chunks):
        yield pa.record_batch([rng.random(rows, dtype=np.float32) for _ in schema], schema=schema)


if __name__ == "__main__":
    reader = pa.RecordBatchReader.from_batches(schema, batches())
    start = perf_counter()
    result = Dataset(reader).profile()
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    assert result.rows == chunks * rows
    assert all(
        f["finite"] == chunks * rows and abs(f["mean"] - 0.5) < 0.001 for f in result.columns.values()
    )
    print(
        f"{result.rows:,} rows × {len(schema)} columns · {elapsed:.2f} s including data generation · {peak:.1f} MiB peak process RSS"
    )

"""Measure in-memory RGB and mask scanning separately from decoding and preview export."""

from statistics import median
from time import perf_counter

import numpy as np
from moladata import Dataset

rng = np.random.default_rng(42)
records = [
    {
        "image": rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
        "mask": rng.integers(0, 8, (720, 1280), dtype=np.uint8),
    }
    for _ in range(8)
]
dataset = Dataset(records * 8)
if __name__ == "__main__":
    times = []
    for i in range(6):
        start = perf_counter()
        profile = dataset.profile(mask="mask")
        if i:
            times.append(perf_counter() - start)
    n = 64 * 720 * 1280
    assert profile.images["pixels"] == profile.masks["pixels"] == n
    assert sum(profile.images["brightness"]) == n
    assert sum(c["pixels"] for c in profile.masks["classes"]) == n
    print(
        f"64 RGB + mask pairs · 1280 × 720 · {median(times) * 1000:.1f} ms · {n / median(times) / 1e6:.1f} megapixels/s"
    )

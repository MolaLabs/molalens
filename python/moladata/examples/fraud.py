"""Generate and profile synthetic data locally."""

from pathlib import Path

import numpy as np
import pyarrow as pa
from moladata import Dataset


def transactions(n=160_000):
    rng = np.random.default_rng(42)
    new = rng.random(n) < 0.18
    amount = rng.lognormal(3.9, 0.86, n).round(2)
    country = rng.choice(["US", "DE", "FR", "CZ", "GB", "PT"], size=n, p=[0.35, 0.2, 0.13, 0.12, 0.1, 0.1])
    split = np.repeat(
        ["Train", "Validation", "Test"], [int(0.7 * n), int(0.15 * n), n - int(0.7 * n) - int(0.15 * n)]
    )
    risk = 0.003 + new * 0.013 + (amount > 170) * 0.037 + (split == "Test") * 0.006
    fraud = pa.array(rng.random(n) < risk, mask=rng.random(n) < 0.006)
    distance = pa.array(rng.gamma(2, 12, n).round(1), mask=rng.random(n) < 0.034)
    return pa.table(
        {
            "amount_usd": amount,
            "account_age_days": rng.integers(1, 1825, n),
            "distance_km": distance,
            "attempts_24h": rng.poisson(2.6, n),
            "new_device": new,
            "country": country,
            "is_fraud": fraud,
            "split": split,
        }
    )


if __name__ == "__main__":
    report = Dataset(transactions(), name="Card transactions · Synthetic").profile(
        target="is_fraud", positive=True, split="split"
    )
    report.show()
    report.export(Path("fraud.html"))
    report.export(Path("fraud.json"))

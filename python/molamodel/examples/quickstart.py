"""Run locally with python examples/quickstart.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from molamodel import MolaModel, html
from rich.console import Console
from sklearn.linear_model import LogisticRegression


def examples():
    rng = np.random.default_rng(42)
    fields = ["Amount", "Recent transactions", "New device", "Account age", "Distance", "Usual time"]
    features = pd.DataFrame(rng.normal(size=(1200, len(fields))), columns=fields)
    margin = features.values @ [1.4, 1.1, 0.65, -0.5, 0.3, -0.2] + rng.normal(size=len(features))
    labels = np.where(margin > 1.8, "Flag", "Pass")
    model = LogisticRegression().fit(features[:900], labels[:900])
    m = MolaModel(model)
    transaction = features.iloc[[950]]
    result = m.explain(transaction, target="Flag")
    result.details["example"] = "synthetic • 950"
    return [
        result,
        result.validate(),
        m.feature_importance(features[900:], labels[900:], metric="accuracy"),
        m.weights(bins=16),
    ]


if __name__ == "__main__":
    reports = examples()
    console = Console()
    for r in reports:
        console.print(r)
    Path("example.html").write_text(html(*reports), encoding="utf-8")
    reports[0].export("example.json")

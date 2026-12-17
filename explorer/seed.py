"""Create reproducible local examples. Reads the previously exported Qwen run."""

import json
import re
import shutil
from pathlib import Path

import numpy as np
from alpine import CLASSES, records
from fraud import transactions
from moladata import Dataset
from molamodel import MolaModel
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
MOLA = HERE.parent
MODEL = MOLA / "python/molamodel/preview"
LIB = HERE / "library"


def add(key, name, kind, source, order, report, view=None, version=1, info=""):
    path = LIB / key
    path.mkdir(parents=True, exist_ok=True)
    (path / "mola.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":"))
    )
    files = ["mola.json"]
    if view:
        shutil.copyfile(MODEL / (view + ".html"), path / "view.html")
        files.append("view.html")
    if key == "qwen":
        shutil.copyfile(MODEL / "qwen-heads.npz", path / "heads.npz")
        files.append("heads.npz")
    meta = {
        "name": name,
        "kind": kind,
        "source": source,
        "version": version,
        "created": order,
        "files": files,
        "info": info,
        "demo": True,
    }
    if view:
        meta["panels"] = re.findall(
            r'<label><input id="mm[^>]+>([^<]+)</label>',
            (path / "view.html").read_text(),
        )
    (path / "meta.json").write_text(json.dumps(meta))


def fraud():
    t = transactions()
    x = np.array(
        [
            t[col].to_numpy(zero_copy_only=False)
            for col in ["amount_usd", "new_device", "attempts_24h"]
        ],
        dtype=float,
    ).T
    y = np.array(t["is_fraud"].to_pylist())
    train = (np.arange(len(t)) < 112000) & (y != None)
    test = np.arange(136000, len(t))
    for v, n in [(1, 32000), (2, 112000)]:
        ids = np.where(train)[0][:n]
        clf = LogisticRegression(class_weight="balanced").fit(
            x[ids], y[ids].astype(int)
        )
        pred = clf.predict_proba(x[test])[:, 1]
        effect = x[test] * clf.coef_[0]
        if v == 2:
            fields = ["amount_usd", "new_device", "attempts_24h"]
            selected = np.linspace(0, len(test) - 1, 400, dtype=int)
            # Retain rare positives, plus evenly spaced rows from all splits.
            sample = np.unique(
                np.r_[
                    np.linspace(0, len(t) - 1, 500, dtype=int),
                    test[selected],
                    test[y[test] == True],
                ]
            )
            predictions = {
                str(i + 1): {
                    "score": round(float(pred[i - 136000]), 6),
                    "baseline": float(clf.intercept_[0]),
                    "effects": dict(zip(fields, effect[i - 136000].tolist())),
                }
                for i in sample
                if i >= 136000
            }
        w = MolaModel(clf).weights(bins=16).to_dict()
        w["details"].update(
            model="Logistic regression",
            training_rows=len(ids),
            target="is_fraud",
            class_weight="balanced",
        )
        add(
            "risk-" + str(v),
            "Transaction risk",
            "models",
            "Synthetic · scikit-learn",
            8 + v,
            w,
            version=v,
            info="Logistic regression",
        )
    for v, data in [(1, t.slice(0, 136000)), (2, t)]:
        r = (
            Dataset(data)
            .profile(target="is_fraud", positive=True, split="split")
            .to_dict()
        )
        indices = sample[sample < len(data)]
        r.update(
            examples=data.take(indices).to_pylist(),
            rowIds=(indices + 1).tolist(),
            sampling="Evenly spaced rows and all test positives",
        )
        if v == 2:
            r.update(
                predictions=predictions,
                evaluation="Transaction risk @2",
                modelId="risk-2",
            )
        add(
            "transactions-" + str(v),
            "Card transactions",
            "datasets",
            "Synthetic · Arrow",
            30 + v,
            r,
            version=v,
            info="Tabular",
        )


def link_qwen():
    from molamodel import Report, html
    from molamodel.language import AttentionReport

    def load(path):
        data = json.loads(path.read_bytes())
        data.pop("schema")
        return Report(**data)

    graph, modules = [
        load(MOLA / "target" / f"qatt_{key}.json") for key in ("graph", "modules")
    ]
    tags, details, rows = json.loads((MOLA / "target/qatt_labels.json").read_bytes())
    folder = LIB / "qwen"
    values = np.load(folder / "heads.npz")["attention"]
    report = AttentionReport("Self-attention", rows, details, values, preview=tags)
    weights = load(folder / "mola.json")
    for row in graph.rows:
        if "lm_head.weight" in row.get("tensors", {}):
            # The output head shares the embedding weights.
            weights.values["lm_head.weight"] = weights.values[
                "model.embed_tokens.weight"
            ]
    (folder / "view.html").write_text(html(report, graph, modules, weights))
    path = folder / "meta.json"
    meta = json.loads(path.read_bytes())
    meta["panels"] = ["Attention heads", "Graph", "Modules", "Weights"]
    path.write_text(json.dumps(meta))


def seed():
    fraud()
    r = Dataset(records(), name="Alpine lakes").profile(
        id="id",
        image="image",
        mask="mask",
        classes=CLASSES,
        prompt="question",
        answer="answer",
        previews=10,
    )
    add(
        "alpine",
        "Alpine lakes",
        "datasets",
        "Synthetic · RGB + masks",
        24,
        r.to_dict() | {"examples": r.examples},
        info="Vision + language",
    )
    weights = json.loads((MOLA / "target/qwen-weights.json").read_bytes())
    weights["details"].update(
        model="Qwen3-0.6B",
        parameters=596049920,
        layers=28,
        heads=16,
        checkpoint="Qwen/Qwen3-0.6B",
    )
    add(
        "qwen",
        "Qwen3-0.6B",
        "models",
        "Qwen/Qwen3-0.6B",
        29,
        weights,
        "qwen-heads",
        info="Transformer",
    )
    for i, (key, name, detail) in enumerate(
        [
            ("points", "FurnitureNet", "Point cloud"),
            ("video", "MotionNet", "Video"),
            ("audio", "ChimeNet", "Audio"),
        ]
    ):
        reports = json.loads((MOLA / "target" / (key + ".json")).read_bytes())
        add(
            key,
            name,
            "models",
            "Synthetic · PyTorch",
            25 - i,
            reports[-1],
            key,
            info=detail,
        )
    from planets import examples

    add(
        "planets",
        "PlanetNet",
        "models",
        "Synthetic · PyTorch",
        20,
        examples()[2].to_dict(),
        "planets",
        info="Grad-CAM",
    )
    add(
        "linear",
        "Card classifier",
        "models",
        "Synthetic · scikit-learn",
        7,
        json.loads((MODEL / "example.json").read_bytes()),
        "example",
        info="Contributions",
    )


if __name__ == "__main__":
    seed()
    link_qwen()

"""Local and population explanations for fitted predictors."""

import numpy as np

from .report import Report, completeness, effects, spark


def names(m, x):
    if hasattr(m, "feature_names_in_"):
        expected = list(m.feature_names_in_)
        if hasattr(x, "columns") and list(x.columns) != expected:
            raise ValueError("Pass columns in fitted feature order")
        return expected
    return list(x.columns) if hasattr(x, "columns") else [f"x{i}" for i in range(np.shape(x)[-1])]


def is_tree(m):
    return any(hasattr(m, k) for k in ("get_booster", "booster_", "tree_", "feature_importances_")) or type(
        m
    ).__name__.startswith("HistGradientBoosting")


def prepare(m, x):
    if hasattr(m, "feature_names_in_") and not hasattr(x, "columns"):
        import pandas as pd

        return pd.DataFrame(x, columns=m.feature_names_in_)
    return x


def index(m, x, target):
    if not hasattr(m, "classes_"):
        return 0 if target is None else int(target)
    if target is None:
        return list(m.classes_).index(m.predict(prepare(m, x[:1]))[0])
    labels = list(m.classes_)
    if target not in labels:
        raise ValueError(f"Choose one class from {labels}")
    return labels.index(target)


def predict(m, x, t):
    data = prepare(m, x)
    if hasattr(m, "predict_proba"):
        v = m.predict_proba(data)
    elif hasattr(m, "decision_function"):
        values = m.decision_function(data)
        if values.ndim == 1:
            return values if t else -values
        v = values
    elif hasattr(m, "predict"):
        v = m.predict(data)
    else:
        v = m(data)
    y = np.asarray(v, dtype=float)
    return y if y.ndim == 1 else y[:, t]


def explain(
    m, x, *, target=None, method="auto", baseline=None, background=None, max_evaluations=256, seed=0
):
    features = names(m, x)
    a = np.atleast_2d(np.asarray(x, dtype=float))
    if len(a) != 1:
        raise ValueError("Select exactly one row")
    t = index(m, a, target)
    d = a.shape[1]
    if method == "auto":
        method = "linear" if hasattr(m, "coef_") else ("treeshap" if is_tree(m) else "ablation")
    meta = {"method": method, "target": getattr(m, "classes_", [t])[t] if hasattr(m, "classes_") else t}
    if method in ("linear", "kernelshap", "lime", "ablation"):
        meta["reference"] = (
            "background"
            if method == "kernelshap" and background is not None
            else ("zero" if baseline is None else "provided")
        )
    if method == "linear":
        c = np.atleast_2d(m.coef_)
        binary = len(c) == 1 and hasattr(m, "classes_") and len(m.classes_) == 2
        j = 0 if binary else t
        sign = -1 if binary and t == 0 else 1
        ref = np.broadcast_to(0 if baseline is None else baseline, a.shape)
        bias = float(np.atleast_1d(m.intercept_)[j])
        base = sign * (bias + ref[0] @ c[j])
        attr = (a[0] - ref[0]) * c[j] * sign
        score = sign * (bias + a[0] @ c[j])
        meta["units"] = "linear score"
    elif method in ("treeshap", "interactions"):
        import shap

        ex = shap.TreeExplainer(
            m,
            data=background,
            feature_perturbation="tree_path_dependent" if background is None else "interventional",
        )
        if method == "interactions" and background is not None:
            raise ValueError("Use tree-path interactions without background")
        meta["reference"] = "tree paths" if background is None else "background"
        interactions = method == "interactions"
        attr = np.asarray(ex.shap_interaction_values(a) if interactions else ex.shap_values(a))[0]
        expected = np.atleast_1d(ex.expected_value)
        multi = attr.ndim == (3 if interactions else 2)
        if multi:
            attr = attr[..., t]
        base = float(expected[t if multi else 0])
        score = float(ex.model.predict(a).reshape(-1)[t if multi else 0])
        # A single binary margin describes the second class.
        if not multi and hasattr(m, "classes_") and t == 0:
            if ex.model.tree_output == "probability":
                score, base = 1 - score, 1 - base
            else:
                score, base = -score, -base
            attr = -attr
        meta["units"] = ex.model.tree_output or "raw"
        if interactions:
            rows = [
                {
                    "first": features[i],
                    "second": features[j],
                    "effect": float(attr[i, j]) * (1 if i == j else 2),
                }
                for i in range(d)
                for j in range(i, d)
            ]
            return Report(
                "Tree interactions",
                sorted(rows, key=lambda r: -abs(r["effect"])),
                meta | {"score": score, "baseline": base},
                attr,
                lambda: completeness(score, base, attr),
            )
    else:

        def f(z):
            return predict(m, z, t)

        ref = np.broadcast_to(0 if baseline is None else baseline, a.shape)
        score = float(f(a)[0])
        meta["units"] = "probability" if hasattr(m, "predict_proba") else "output"
        if method == "ablation":
            if d > max_evaluations:
                raise ValueError("Too many features for max_evaluations")
            delta = np.empty(d)
            for i in range(d):
                changed = a.copy()
                changed[0, i] = ref[0, i]
                delta[i] = score - f(changed)[0]
            return effects(
                "Feature ablation",
                features,
                delta,
                meta | {"score": score, "reference": "zero" if baseline is None else "provided"},
            )
        if method == "kernelshap":
            import shap

            bg = np.ascontiguousarray(
                np.atleast_2d(background) if background is not None else ref, dtype=float
            )
            n = max_evaluations // len(bg) - 1
            if n < 2 * d:
                raise ValueError("Reduce background size or increase max_evaluations")
            ex = shap.KernelExplainer(f, bg)
            state = np.random.get_state()
            try:
                np.random.seed(seed)
                attr = ex.shap_values(a, nsamples=n, silent=True, l1_reg=0)[0]
            finally:
                np.random.set_state(state)
            base = float(ex.expected_value)
        elif method == "lime":
            from sklearn.linear_model import Ridge

            if max_evaluations < d + 2:
                raise ValueError("Increase max_evaluations for the local surrogate")
            masks = np.random.default_rng(seed).integers(0, 2, (max_evaluations, d))
            masks[0] = 1
            y = f(np.where(masks, a, ref))
            w = np.exp(-np.mean(1 - masks, axis=1) / 0.25)
            estimator = Ridge(alpha=1e-3).fit(masks, y, sample_weight=w)
            meta["weighted_r2"] = estimator.score(masks, y, sample_weight=w)
            attr, base = estimator.coef_, estimator.intercept_
        else:
            raise ValueError(f"Unknown tabular method {method}")
    return effects(
        "Feature contributions",
        features,
        attr,
        meta | {"baseline": base, "score": score},
        label="contribution",
        check=lambda: completeness(score, base, attr),
    )


def decision_path(m, x):
    if not hasattr(m, "tree_"):
        raise ValueError("Choose a single fitted sklearn decision tree")
    cols = names(m, x)
    a = np.atleast_2d(np.asarray(x, dtype=float))
    if len(a) != 1:
        raise ValueError("Select exactly one row")
    data = prepare(m, a)
    path = m.decision_path(data).indices
    tree = m.tree_
    rows = []
    for i, node in enumerate(path):
        j = tree.feature[node]
        if tree.children_left[node] == -1:
            rows.append({"node": node, "feature": "leaf", "value": str(m.predict(data)[0])})
            break
        left = path[i + 1] == tree.children_left[node]
        rows.append(
            {
                "node": node,
                "feature": cols[j],
                "value": a[0, j],
                "branch": "left" if left else "right",
                "threshold": tree.threshold[node],
            }
        )
    return Report("Decision path", rows, {"left": "≤ threshold", "right": "> threshold"})


def importance(m, x, y, *, metric=None, repeats=5, seed=0, groups=None):
    from sklearn.inspection import permutation_importance

    if groups is not None:
        from sklearn.metrics import check_scoring

        score = check_scoring(m, scoring=metric)
        base = score(m, x, y)
        rng = np.random.default_rng(seed)
        cols = names(m, x)
        a = np.asarray(x)
        if not groups or repeats < 1:
            raise ValueError("Pass named groups and positive repeats")
        drops = np.empty((len(groups), repeats))
        for i, group in enumerate(groups.values()):
            ids = [cols.index(j) if isinstance(j, str) else j for j in group]
            if not ids:
                raise ValueError("Feature groups cannot be empty")
            for rep in range(repeats):
                b = a.copy()
                b[:, ids] = a[rng.permutation(len(a))][:, ids]
                drops[i, rep] = base - score(m, prepare(m, b), y)
        rows = [{"group": name, "drop": d.mean(), "std": d.std()} for name, d in zip(groups, drops)]
        return Report(
            "Grouped permutation importance",
            rows,
            {"metric": str(metric or "estimator score"), "repeats": repeats, "rows": len(a)},
            drops,
        )

    r = permutation_importance(m, x, y, n_repeats=repeats, scoring=metric, random_state=seed)
    rows = [
        {"feature": nm, "drop": mean, "std": std}
        for nm, mean, std in zip(names(m, x), r.importances_mean, r.importances_std)
    ]
    return Report(
        "Permutation importance",
        sorted(rows, key=lambda r: -r["drop"]),
        {"metric": metric or "estimator score", "repeats": repeats, "rows": len(x)},
        r.importances,
    )


def dependence(m, x, feature, *, grid=None, target=None, points=15):
    cols = names(m, x)
    a = np.asarray(x, dtype=float)
    j = cols.index(feature) if isinstance(feature, str) else feature
    if grid is None:
        grid = np.unique(np.quantile(a[:, j], np.linspace(0, 1, points)))
    t = index(m, a, target)

    def at(v):
        b = a.copy()
        b[:, j] = v
        return predict(m, b, t)

    ice = np.stack([at(v) for v in grid], axis=1)
    return Report(
        "Partial dependence · ICE",
        [
            {str(cols[j]): v, "mean": row.mean(), "std": row.std(), "min": row.min(), "max": row.max()}
            for v, row in zip(grid, ice.T)
        ],
        {"rows": len(a), "target_index": t, "trend": spark(ice.mean(0))},
        ice,
    )


def counterfactual(
    m, x, candidates, *, target, locked=(), valid=None, scale=None, limit=5, generate=0, seed=0
):
    """Rank valid observed alternatives. Example: counterfactual(m, row, test, target=1)."""
    cols = names(m, x)
    row = np.asarray(x, dtype=float).reshape(-1)
    if hasattr(candidates, "columns") and list(candidates.columns) != cols:
        raise ValueError("Pass candidates in input feature order")
    data = np.atleast_2d(np.asarray(candidates, dtype=float))
    if data.shape[1] != len(row) or not len(data) or generate < 0 or limit < 1:
        raise ValueError("Check candidate shape and search limits")
    fixed = [cols.index(k) if isinstance(k, str) else k for k in locked]
    observed = len(data)
    scale = np.std(data, axis=0) if scale is None else np.asarray(scale)
    if generate:
        rng = np.random.default_rng(seed)
        donors = data[rng.integers(len(data), size=generate)]
        edits = np.where(rng.random(donors.shape) < 0.5, donors, row)
        edits[:, fixed] = row[fixed]
        data = np.vstack((data, np.unique(edits, axis=0)))
    keep = np.any(data != row, axis=1)
    for i in fixed:
        keep &= data[:, i] == row[i]
    if valid:
        keep &= np.array([valid(v) for v in data], dtype=bool)
    if keep.any():
        ids = np.flatnonzero(keep)
        keep[ids] = m.predict(prepare(m, data[ids])) == target
    distance = np.abs((data - row) / np.where(scale > 0, scale, 1)).sum(1)
    indices = np.flatnonzero(keep)
    _, unique = np.unique(data[indices], axis=0, return_index=True)
    indices = indices[unique]
    idx = indices[np.argsort(distance[indices])[:limit]]
    rows = [
        {
            "candidate": int(i) if i < observed else "generated",
            "distance": distance[i],
            "changes": ", ".join(f"{n} → {v:g}" for n, u, v in zip(cols, row, data[i]) if u != v),
        }
        for i in idx
    ]
    return Report(
        "Counterfactual candidates",
        rows,
        {"target": target, "search": "observed + random edits" if generate else "provided rows only"},
        data[idx],
    )

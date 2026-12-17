import numpy as np
import pytest
from lightgbm import LGBMClassifier
from molamodel import MolaModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBClassifier

rng = np.random.default_rng(42)
x = rng.normal(size=(90, 5))
y = (2 * x[:, 0] - x[:, 2] > 0.5).astype(int)


@pytest.mark.parametrize(
    "model",
    [
        LogisticRegression(),
        RandomForestClassifier(n_estimators=5, random_state=0),
        XGBClassifier(n_estimators=5, n_jobs=1),
        LGBMClassifier(n_estimators=5, n_jobs=1, verbosity=-1),
    ],
)
@pytest.mark.parametrize("label", [0, 1])
def test_scores(model, label):
    m = MolaModel(model.fit(x, y))
    r = m.explain(x[0], target=label)
    assert abs(r.validate().rows[0]["residual"]) < 1e-5
    assert len(r.rows) == 5
    if not hasattr(model, "coef_"):
        assert (
            abs(m.explain(x[0], target=label, method="interactions").validate().rows[0]["residual"]) < 1e-5
        )


@pytest.mark.parametrize("method", ["linear", "kernelshap", "ablation", "lime"])
def test_known_effect(method):
    m = MolaModel(LinearRegression().fit(x, x[:, 0] * 3 - x[:, 2]))
    r = m.explain(x[0], method=method)
    np.testing.assert_allclose(r.values, x[0] * [3, 0, -1, 0, 0], atol=0.005)


def test_behavior():
    m = MolaModel(LogisticRegression().fit(x, y))
    assert m.feature_importance(x, y).rows[0]["feature"] == "x0"
    assert m.dependence(x, 0).values.shape == (len(x), 15)
    target = 1 - m.model.predict(x[:1])[0]
    r = m.counterfactual(x[0], x, target=target)
    assert len(r.values) > 0 and (m.model.predict(r.values) == target).all()
    assert not m.counterfactual(x[0], x, target=target, locked=[0]).rows


def test_groups_paths_and_references():
    from sklearn.tree import DecisionTreeClassifier

    tree = DecisionTreeClassifier(random_state=7).fit(x, y)
    m = MolaModel(tree)
    assert m.decision_path(x[1]).rows[-1]["node"] == tree.apply(x[1:2])[0]
    grouped = m.feature_importance(x, y, groups={"signal": [0, 2], "noise": [4]})
    assert grouped.rows[0]["drop"] > grouped.rows[1]["drop"]
    linear = MolaModel(LinearRegression().fit(x, x[:, 0]))
    r = linear.references(x[1], [0, 1], target=0)
    assert r.rows[1]["mean_change_from_first"] == pytest.approx(0.2)


def test_generated_alternatives():
    m = MolaModel(LogisticRegression().fit(x, y))
    label = 1 - m.model.predict(x[:1])[0]
    r = m.counterfactual(
        x[0], x[1:], target=label, generate=300, locked=[4], valid=lambda row: row[3] == x[0, 3]
    )
    assert len(r.rows) > 0 and all(row["candidate"] == "generated" for row in r.rows)
    assert (r.values[:, 4] == x[0, 4]).all() and (m.model.predict(r.values) == label).all()


def test_aggregate():
    m = MolaModel(LinearRegression().fit(x, 3 * x[:, 0]))
    r = m.aggregate(x, target=0)
    assert r.rows[0]["mean_abs"] == pytest.approx(np.abs(3 * x[:, 0]).mean())
    assert "Running score" in m.explain(x[0])._repr_html_()

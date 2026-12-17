import json

import numpy as np
import pytest
from molamodel import MolaModel, inspect_file


def test_stats_and_files(tmp_path):
    from safetensors.numpy import save_file

    x = np.arange(539000, dtype=np.float32).reshape(-1, 5)
    x[:1, 1:3] = np.nan, np.inf
    m = MolaModel({"a": x})
    rep = m.weights(bins=12)
    row = rep.rows[0]
    valid = x[np.isfinite(x)].astype(float)
    assert row["mean"] == pytest.approx(valid.mean())
    assert row["std"] == pytest.approx(valid.std())
    assert row["nan"] == row["inf"] == 1
    assert row["zero_pct"] == pytest.approx(100 / len(valid))
    assert sum(rep.values["a"]["counts"]) == len(valid)
    assert rep.export(tmp_path / "report.html").exists()
    assert json.loads(rep.export(tmp_path / "report.json").read_text())["rows"][0]["nan"] == 1
    save_file({"a": x}, tmp_path / "a.safetensors")
    assert inspect_file(tmp_path).details["elements"] == x.size
    assert m.compare({"a": x.copy()}).rows[0]["pairs"] == valid.size


def test_noncontiguous():
    import torch

    x = torch.arange(300000).view(300, 1000).T
    m = MolaModel({"x": x})
    assert m.weights().rows[0]["mean"] == pytest.approx(149999.5)
    assert m.compare({"x": x.contiguous()}).rows[0]["l2_delta"] == 0
    assert m.compare({"x": x + 1}).rows[0]["max_delta"] == 1


def test_matrix():
    model = MolaModel({"matrix": np.diag([2.0, 2.0, 0.0])})
    assert model.weights("matrix", svd=True).rows[0]["effective_rank"] == pytest.approx(2)
    assert len(model.weights("matrix", axis=0).rows) == 3
    assert model.compare({"other": np.zeros(1)}).rows[0]["status"] == "removed"


def test_onnx(tmp_path):
    import onnx
    from onnx import helper as h

    graph = h.make_graph(
        [h.make_node("Relu", ["x"], ["y"])],
        "demo",
        [h.make_tensor_value_info("x", 1, [1])],
        [h.make_tensor_value_info("y", 1, [1])],
    )
    onnx.save(h.make_model(graph), tmp_path / "m.onnx")
    report = inspect_file(tmp_path / "m.onnx")
    assert report.rows[0]["operator"] == "Relu"
    assert [n["parents"] for n in report.values] == [[], [0], [1]]
    assert 'class="node"' in report._repr_html_()

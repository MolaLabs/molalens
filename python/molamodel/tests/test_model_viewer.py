from http.client import HTTPConnection
from urllib.parse import urlsplit

import numpy as np
import pytest
import torch
from molamodel import MolaModel, Report, html
from molamodel.cli import main
from molamodel.report import effects
from molamodel.viewer import Viewer
from torch import nn


class Fork(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(3, 3)
        self.right = nn.Linear(3, 3)

    def forward(self, x):
        return self.left(x) + self.right(x)


def test_trace():
    net = Fork()
    net.left.eval()
    m = MolaModel(net)
    x = torch.rand(1, 3)
    graph = m.graph(x)
    assert graph.rows[3]["parents"] == [1, 2]
    assert graph.rows[1]["shape"] == [1, 3]
    assert graph.rows[1]["tensors"]["left.weight"] == [3, 3]
    assert "shape" not in m.graph().rows[1]
    assert net.training and not net.left.training
    assert graph.details["parameters"] == 24
    assert "image" not in graph.to_dict()
    page = html(graph, m.architecture(), m.weights(bins=8))
    assert "Find a layer" in page and 'class="hist"' in page and "<details" in page
    assert 'type="module"' in page
    cell = graph.inline(m.weights(bins=8))._repr_html_()
    assert "<script" not in cell and "127.0.0.1" not in cell and 'class="node"' in cell
    assert "MolaGeist" in cell and "data:font/woff2" in cell
    assert cell != graph.inline(m.weights(bins=8))._repr_html_()


def test_graph_failure():
    class Dynamic(nn.Module):
        def forward(self, x):
            return x if x.sum() > 0 else -x

    m = MolaModel(Dynamic())
    with pytest.raises(ValueError, match="architecture"):
        m.graph()
    assert m.architecture().rows[0]["type"] == "Dynamic"


def test_graph_limit_and_escaping():
    m = MolaModel(nn.Sequential(*[nn.Identity() for _ in range(201)]))
    page = m.graph()._html()
    assert 'class="hierarchy"' in page and "interactive limit" not in page
    assert "Operations 1" in page and "Identity" in page
    m = MolaModel(nn.Sequential())
    m.model.add_module("<unsafe>", nn.Linear(2, 2))
    assert "&lt;unsafe&gt;" in m.architecture()._repr_html_()
    assert "<unsafe>" not in m.graph()._html()


def test_maps():
    r = Report("Attribution", [{"minimum": -1}], {}, np.array([[-1.0, 0.0], [0.5, 1.0]]))
    assert "signed" in r._html() and 'aria-label="Input"' not in r._html()
    r.preview = np.ones((3, 2, 2))
    cell = r._repr_html_()
    assert "Overlay" in cell and "<script" not in cell and "Opacity" not in cell
    assert cell.count("data:image/png;base64,") == 2
    assert "Opacity" in r._html() and "preview" not in r.to_dict()
    assert "Zero attribution" in Report("Attribution", [], {}, np.zeros((1, 5, 7)))._html()


def test_token_order():
    r = effects("Context ablation", ["0 · abc", "1 · <xyz>"], [0.1, -0.8], {"group": "token"}, key="input")
    page = r._repr_html_()
    assert page.index(">abc<") < page.index(">&lt;xyz&gt;<")
    assert "<xyz>" not in page
    attn = Report("Self-attention", [], {}, np.ones((2, 3, 2, 2)) * 0.5)
    attn.preview = ["<blue>", "box"]
    assert "&lt;blue&gt; → box" in attn._repr_html_() and "preview" not in attn.to_dict()


def test_local_viewer(tmp_path, monkeypatch):
    graph = MolaModel(Fork()).graph()
    with graph.serve() as viewer:
        url = urlsplit(viewer.url)
        assert url.hostname == "127.0.0.1"
        client = HTTPConnection(url.hostname, url.port, timeout=3)
        client.request("GET", "/")
        response = client.getresponse()
        assert response.status == 200 and b"PyTorch FX" in response.read()
        client.close()
    visited = []
    monkeypatch.setattr(Viewer, "wait", lambda v: visited.append(v._http.report))
    path = graph.export(tmp_path / "local.html")
    main(["view", str(path)])
    assert visited == [path.read_bytes()]


def test_deletion():
    r = Report(
        "Deletion check",
        [{"selected_drop": -1.0, "random_mean": 0.5, "random_std": 0.2}],
        {"random_controls": 5, "fraction": 0.1},
    )
    assert "10.0%" in r._html() and "Random mean" in r._repr_html_()


def test_fallback(monkeypatch):
    monkeypatch.setattr("rich.console._is_jupyter", lambda: True)
    assert "Weights" in repr(MolaModel({"a": np.ones(3)}).weights())

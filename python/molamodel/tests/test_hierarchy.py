import json

import torch
from molamodel import MolaModel, Report
from molamodel.hierarchy import WIDTH, build
from torch import nn


def test_export_scopes_and_residual():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(4, 4)

        def forward(self, x):
            return self.projection(x) + x

    net = nn.Sequential(Block(), Block())
    net[1].eval()
    graph = MolaModel(net).graph(torch.ones(1, 4), backend="export")
    assert net.training and not net[1].training
    rows = graph.rows
    assert rows[1]["module"] == "0.projection"
    assert rows[1]["tensors"]["0.projection.weight"] == [4, 4]
    assert set(rows[2]["parents"]) == {0, 1}
    assert rows[-1]["parents"] == [4]
    assert graph.details["parameters"] == 40


def test_nested_ranges():
    nodes = [{"name": "in", "parents": [], "operator": "Input"}]
    for layer in range(64):
        for j in range(80):
            i = len(nodes)
            nodes.append(
                {
                    "module": f"net.layers.{layer}.attention",
                    "name": f"op{i}",
                    "parents": [i - 1],
                    "operator": "<unsafe>" if j == 0 else "linear",
                }
            )
    nodes.append({"name": "end", "parents": [len(nodes) - 1, 0], "operator": "Output"})
    groups = build(nodes)

    def walk(i):
        if i < len(nodes):
            return [i]
        g = groups[i - len(nodes)]
        assert len(g["children"]) <= WIDTH
        leaves = [leaf for child in g["children"] for leaf in walk(child)]
        assert leaves == list(range(g["start"], g["end"]))
        return leaves

    assert walk(len(nodes) + len(groups) - 1) == list(range(len(nodes)))
    graph = Report("Graph", nodes)
    page = graph._html()
    assert "<unsafe>" not in page
    payload = json.loads(page.split('<script type="application/json">')[1].split("</script>")[0])
    assert payload["nodes"] == nodes
    assert payload["groups"] == groups
    inline = graph._repr_html_()
    assert "<script" not in inline and "<details>" in inline and "op5120" in inline
    assert "&lt;unsafe&gt;" in inline


def test_repeated_scope():
    nodes = [{"name": f"op{i}", "module": scope} for i, scope in enumerate(["a", "a", "b", "a", "a"])]
    groups = build(nodes)
    assert [(g["start"], g["end"]) for g in groups if g["path"] == "a"] == [(0, 2), (3, 5)]


def test_onnx_paths():
    nodes = [
        {"name": path}
        for path in ["/encoder/left/MatMul", "/encoder/left/Add", "/encoder/right/Mul", "/head/Conv"]
    ]
    groups = build(nodes)
    assert any(g["path"] == "encoder.left" for g in groups)

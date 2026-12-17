import numpy as np
import pytest
import torch
from molamodel import MolaModel, multimodal, similarity, sparse_autoencoder, tracin
from molamodel.vision import CAM, GRAD
from torch import nn


@pytest.fixture
def net():
    torch.manual_seed(7)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2)
    )


@pytest.mark.parametrize("method", [*sorted(CAM | GRAD), "occlusion", "auto"])
def test_vision(net, method):
    net[2].eval()
    param = next(net.parameters())
    param.grad = torch.ones_like(param)
    before = param.clone()
    x = torch.rand(1, 1, 8, 8)
    m = MolaModel(net)
    r = m.explain(x, method=method, steps=6)
    assert np.isfinite(r.values).all()
    assert r.values.shape[-2:] == (8, 8)
    if method != "eigencam":
        assert len(r.validate().rows)
    assert (param.grad == 1).all() and torch.equal(param, before)
    assert net.training and not net[2].training
    assert not any(mod._forward_hooks for mod in net.modules())
    assert m.summary().details["parameters"] == 50


def test_limits(net):
    with pytest.raises(ValueError):
        MolaModel(net).explain(torch.rand(1, 1, 8, 8), method="scorecam", max_evaluations=1)
    assert not net[0]._forward_hooks and net.training


def test_spatial(net):
    m = MolaModel(net)
    x = torch.rand(1, 1, 8, 8)
    y = torch.rand(6, 1, 8, 8)
    assert m.activations(x, "0").shape == (1, 4, 6, 6)
    assert len(m.diagnose(x).rows) == 5
    assert 0 <= m.tcav(y, 0, "0", y[:3], y[3:]).rows[0]["positive_share"] <= 1
    assert m.nearest(y[:1], y, "0").rows[0]["example"] == 0
    assert len(m.sanity(x, 0).rows) == 4
    assert m.patch(x, "0", 0, source=x).rows[0]["delta"] == 0
    assert len(m.heads(x, "4", 0, width=4, num_heads=2).rows) == 2
    assert len(m.concepts(x, "3", 0).rows) == 4
    assert similarity(y, y) == pytest.approx(1)
    _auto, r = sparse_autoencoder(y, width=7, steps=6)
    assert r.values.shape == (6, 7)
    assert m.patch(x, "0", 0).rows


def test_maps():
    def score(image, parts):
        return image.sum().item() * len(parts)

    z = multimodal(score, torch.ones(1, 4, 4), ["a", "b"], grid=(2, 2), interactions=True)
    np.testing.assert_allclose(z.values["image"], 8)
    np.testing.assert_allclose(z.values["text"], 16)


def test_influence():
    net = nn.Linear(2, 1, bias=False).double()
    x = torch.eye(2, dtype=torch.double)
    y = torch.ones((2, 1), dtype=torch.double)
    loss = nn.MSELoss()
    train = (x, y)
    query = (x[:1], y[:1])
    v = MolaModel(net).influence(train, query, loss, damping=1)
    ref = tracin([(net, 1.0)], train, query, loss)
    np.testing.assert_allclose(v.values, -ref.values / 2, atol=1e-7)
    assert v.values[0] < 0 and v.values[1] == 0


def test_explicit_preview(net):
    m = MolaModel(net)
    x = torch.rand(1, 1, 8, 8)
    assert 'aria-label="Input"' not in m.explain(x)._repr_html_()
    assert 'aria-label="Input"' in m.explain(x, include_input=True)._repr_html_()

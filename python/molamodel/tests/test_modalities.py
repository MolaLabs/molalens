import numpy as np
import pytest
import torch
from molamodel import MolaModel, Report, detection, html, intervals, segments, voxels
from torch import nn


def test_mask():
    m = MolaModel(nn.Conv2d(1, 2, 1))
    inputs = torch.rand(1, 1, 6, 6)
    result = m.explain(inputs, target=segments(0, torch.ones(6, 6)), method="gradcam")
    assert result.values.shape == (6, 6)


def test_detector():
    det = detection(4, [0, 0, 2, 2])
    sample = {
        "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]]),
        "labels": torch.tensor([4, 4]),
        "scores": torch.tensor([0.9, 0.7]),
    }
    assert det([sample]).item() == pytest.approx(0.7)
    with pytest.raises(ValueError):
        detection(3, [0, 0, 1, 1])([sample])


@pytest.mark.parametrize(
    "shape,axis", [((1, 1, 30), 2), ((1, 1, 6, 4), 2), ((1, 3, 6, 4, 4), 2), ((1, 10, 3), 1)]
)
def test_windows(shape, axis):
    class Sum(nn.Module):
        def forward(self, x):
            return x.flatten(1).sum(-1)

    x = torch.ones(shape)
    result = MolaModel(Sum()).explain(x, groups=intervals(x, 2, axis))
    np.testing.assert_allclose(result.values, 2 * x.numel() / x.shape[axis])


def test_cloud():
    x = torch.tensor([[[0.0, 0.0, 1.0], [0.2, 0.2, 1.0], [1, 1, 0.0]]])
    groups = voxels(x, 1)
    assert groups[0] == groups[1] and groups[1] != groups[2]


def test_quantized():
    x = torch.quantize_per_tensor(torch.arange(16).float(), scale=0.25, zero_point=3, dtype=torch.quint8)
    row = MolaModel({"q": x}).weights().rows[0]
    assert row["mean"] == 7.5 and row["zero_point"] == 3


def test_html():
    result = Report("Attribution", [{"name": "<script>", "effect": -0.1}], {}, np.ones((2, 2)))
    assert "<script>" not in html(result)
    assert "<svg" in result._repr_html_()


def test_adapter():
    from sklearn.svm import LinearSVC

    m = MolaModel(LinearSVC().fit([[0], [1], [2]], [1, 0, 0]))
    assert m.explain([1]).values.shape == (1,)

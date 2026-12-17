from types import SimpleNamespace

import numpy as np
import pytest
import torch
from molamodel import MolaModel
from torch import nn


class Sum(nn.Module):
    def forward(self, x):
        return x.flatten(1).sum(-1)


class Attention(nn.Module):
    def forward(self, input_ids, output_attentions):
        matrix = torch.eye(input_ids.size(1)).repeat(1, 2, 1, 1)
        return SimpleNamespace(attentions=(matrix, matrix.flip(-1)))


def test_heads(tmp_path):
    tok = SimpleNamespace(convert_ids_to_tokens=lambda ids: ["</script>", "A", "B"])
    m = MolaModel(Attention(), tokenizer=tok)
    report = m.attention({"input_ids": torch.tensor([[2, 3, 4]])}, include_input=True)
    assert report.values.shape == (2, 2, 3, 3)
    chosen = report.head(1, 1)
    np.testing.assert_array_equal(chosen.values[0, 0], report.values[1, 1])
    with np.load(chosen.export(tmp_path / "one.npz"), allow_pickle=False) as data:
        assert set(data.files) == {"layers", "heads", "attention"}
        assert data["layers"].tolist() == [1] and data["heads"].tolist() == [1]
        np.testing.assert_array_equal(data["attention"], chosen.values)
    with np.load(report.export(tmp_path / "all.npz")) as data:
        np.testing.assert_array_equal(data["attention"], report.values)
    cell = chosen._repr_html_()
    assert "<script" not in cell and "Head 1" in cell
    assert "Download CSV" in report._html()
    assert '"</script>"' not in report._html()
    with pytest.raises(IndexError):
        report.head(-1, 0)


def test_points():
    m = MolaModel(Sum())
    cloud = torch.tensor([[[0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    result = m.explain_points(cloud, voxel_size=1, include_input=True)
    np.testing.assert_allclose(result.values, [0.75, 1.0])
    assert [row["points"] for row in result.rows] == [2, 1]
    assert "Point cloud" in result._html() and "<canvas" in result._html()
    assert "data:image/png" in result._repr_html_() and "<script" not in result._repr_html_()
    assert "preview" not in result.to_dict()
    assert "<canvas" not in m.explain_points(cloud, voxel_size=1)._html()


def test_audio():
    m = MolaModel(Sum())
    wave = torch.tensor([[[1.0, 1.0, -1.0, -1.0, 0.5], [1.0, 1.0, -1.0, -1.0, 0.5]]])
    result = m.explain_audio(wave, sample_rate=8000, window=2, include_input=True)
    np.testing.assert_array_equal(result.values, [4, -4, 1])
    assert result.rows[-1]["end_s"] == 5 / 8000
    assert "data:audio/wav" in result._html()
    assert "Spectrogram" in result._repr_html_()
    assert "<script" not in result._repr_html_()
    assert "data:audio" not in m.explain_audio(wave, sample_rate=8000)._html()


def test_video():
    net = Sum()
    x = torch.arange(36, dtype=torch.float).reshape(1, 3, 3, 2, 2)
    result = MolaModel(net).explain_video(x, fps=2, include_input=True, baseline=2, batch_size=2)
    np.testing.assert_allclose(result.values, (x - 2).sum((0, 1, 3, 4)).numpy())
    assert len(result.preview) == 3 and result.rows[1]["start_s"] == 0.5
    assert net.training
    assert 'class="movie"' in result._html()
    assert 'class="contact"' in result._repr_html_()
    assert "preview" not in result.to_dict()


def test_limits():
    m = MolaModel(Sum())
    with pytest.raises(ValueError):
        m.explain_audio(torch.zeros(1, 1, 8), sample_rate=0)
    with pytest.raises(ValueError):
        m.explain_video(torch.ones(1, 1, 5, 4, 4), fps=5, max_evaluations=3)
    with pytest.raises(ValueError):
        m.explain_points(torch.ones(1, 5, 2), voxel_size=1)
    with pytest.raises(ValueError):
        m.explain_points(torch.ones(1, 5, 3), voxel_size=1, baseline=float("inf"))
    with pytest.raises(ValueError):
        m.explain_audio(torch.ones(2, 1, 8), sample_rate=8)

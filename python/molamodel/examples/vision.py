"""Grad-CAM on a tiny offline image classifier. No downloads."""

from pathlib import Path

import torch
from molamodel import MolaModel, html
from torch import nn


def examples():
    # A two-class dataset with squares and crosses at random positions.
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x = torch.randn(180, 1, 32, 32) * 0.07
    labels = torch.arange(len(x)) % 2
    for sample, label in zip(x, labels):
        i, j = torch.randint(0, 20, (2,)).tolist()
        patch = sample[0, i : i + 12, j : j + 12]
        if label:
            patch[4:8, :] += 1
            patch[:, 4:8] += 1
            patch[4:8, 4:8] -= 1
        else:
            patch += 1
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 12, 3),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(12, 2),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    for step in range(60):
        ids = torch.randperm(160)[:32]
        loss = nn.functional.cross_entropy(net(x[ids]), labels[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m = MolaModel(net)
    example = x[-2:-1]
    result = m.explain(example, target=0, include_input=True)
    result.details["class"] = "square"
    result.details["data"] = "synthetic"
    return [result, result.validate(), m.summary(), m.weights(bins=16), m.diagnose(example, target=0)]


if __name__ == "__main__":
    reports = examples()
    for r in reports:
        r.show()
    Path("vision.html").write_text(html(*reports), encoding="utf-8")

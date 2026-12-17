"""Train a small two-branch classifier on synthetic planets. No downloads."""

from pathlib import Path

import torch
from molamodel import MolaModel, html
from torch import nn


class PlanetNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 5, stride=2, padding=2)
        self.edges = nn.Conv2d(8, 8, 3, padding=1)
        self.context = nn.Conv2d(8, 8, 5, padding=2)
        self.features = nn.Sequential(nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 16, 3), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(16, 2)

    def forward(self, image):
        x = self.stem(image)
        both = torch.cat([self.edges(x), self.context(x)], dim=1)
        return self.classifier(self.pool(self.features(both)).flatten(1))


def planets(n, size=80):
    grid = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(grid, grid, indexing="ij")

    def rand():
        return torch.rand(n, 1, 1)

    angle = 0.2 + rand() * 0.35
    x = x + (rand() - 0.5) * 0.24
    y = y + (rand() - 0.5) * 0.55
    r = 0.36 + rand() * 0.105
    u, v = (x * angle.cos() - y * angle.sin()) / r, (x * angle.sin() + y * angle.cos()) / r
    disk = u.square() + v.square()
    z = (1 - disk).clamp(min=0).sqrt()
    shade = (0.51 * z - 0.56 * u - 0.65 * v).clamp(0, 1)
    bands = 0.88 + 0.08 * (v * 27).sin() + 0.04 * (v * 81).cos()
    color = torch.tensor([1.0, 0.75, 0.48])[None, :, None, None]
    sky = torch.tensor([0.045, 0.066, 0.132])[None, :, None, None]
    stars = torch.rand(n, size, size)
    background = (
        sky * (1 + 0.6 * torch.exp(-disk[:, None]))
        + (stars > 0.987)[:, None] * torch.rand(n, 1, size, size) * 0.66
    )
    surface = color * ((0.09 + 0.91 * shade) * bands)[:, None] + sky * (1 - z[:, None])
    image = torch.where((disk <= 1)[:, None], surface, background)
    label = torch.arange(n) % 2
    distance = (u.square() + (v / 0.31).square()).sqrt()
    ring = (distance > 1.26) & (distance < 2.1) & ((distance - 1.82).abs() > 0.06) & ((disk > 1) | (v > 0))
    dust = 0.68 + 0.14 * (distance * 37).sin() + 0.05 * torch.randn_like(u)
    rings = torch.tensor([0.87, 0.81, 0.72])[None, :, None, None] * dust[:, None]
    return torch.where((ring & label[:, None, None].bool())[:, None], rings, image).clamp(0, 1), label


def train():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x, y = planets(162)
    net = PlanetNet()
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(75):
        ids = torch.randperm(160)[:16]
        loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return MolaModel(net.eval()), x[-1:]


def examples():
    m, image = train()
    cam = m.explain(image, target=1, include_input=True)
    cam.details.update({"class": "Ringed planet", "data": "Synthetic"})
    return [m.graph(image), m.architecture(), m.weights(bins=24), cam, cam.validate()]


if __name__ == "__main__":
    reports = examples()
    print(reports[-2])
    print(reports[-1])
    Path("planets.html").write_text(html(*reports), encoding="utf-8")

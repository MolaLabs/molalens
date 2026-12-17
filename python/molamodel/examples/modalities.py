"""Train three small classifiers and inspect one held-out example from each."""

from pathlib import Path

import numpy as np
import torch
from molamodel import MolaModel, html
from torch import nn


class FurnitureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 24), nn.ReLU(), nn.Linear(24, 32), nn.ReLU())
        self.classifier = nn.Linear(64, 2)

    def forward(self, xyz):
        features = self.points(xyz)
        pooled = torch.cat([features.amax(1), features.mean(1)], dim=1)
        return self.classifier(pooled)


def furniture(rng, chair, n):
    # Sample each board by surface area, with Y pointing up.
    boards = [(0, 0, 0, 1.4, 0.13, 1.28)]
    for x in (-0.58, 0.58):
        for z in (-0.53, 0.53):
            boards.append((x, -0.66, z, 0.105, 1.25, 0.105))
        if chair:
            boards.append((x, 0.68, -0.54, 0.105, 1.35, 0.105))
    if chair:
        boards.append((0, 1.28, -0.54, 1.27, 0.22, 0.11))
        for x in np.linspace(-0.37, 0.37, 4):
            boards.append((x, 0.61, -0.54, 0.075, 1.14, 0.065))
    else:
        for x in (-0.58, 0.58):
            boards.append((x, -0.84, 0, 0.065, 0.07, 1.08))
    boxes = np.asarray(boards)
    dims = boxes[:, 3:]
    areas = np.prod(dims, axis=1)[:, None] / dims
    ids = rng.choice(areas.size, n, p=(areas / areas.sum()).ravel())
    index, axis = ids // 3, ids % 3
    coords = rng.random((n, 3)) - 0.5
    coords[np.arange(n), axis] = rng.choice([-0.5, 0.5], n)
    return (coords * dims[index] + boxes[index, :3]) * rng.uniform(0.9, 1.1, 3)


class MotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = nn.Sequential(
            nn.Conv3d(3, 8, (3, 5, 5), stride=(1, 3, 3)),
            nn.ReLU(),
            nn.Conv3d(8, 12, 3, stride=(1, 2, 2)),
            nn.ReLU(),
            nn.AdaptiveMaxPool3d(1),
        )
        self.output = nn.Linear(12, 2)

    def forward(self, clip):
        return self.output(self.motion(clip).flatten(1))


def meteor(rng, rising, h=36, w=60, frames=16):
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    sky = np.array([0.035, 0.07, 0.19]) + y[..., None] ** 1.8 * np.array([0.68, 0.37, 0.31])
    stars = rng.random((h, w))
    sky += ((stars > 0.985) * rng.random((h, w)) * 0.42)[..., None]
    for j in range(3):
        ridge = (
            0.68
            + j * 0.095
            + 0.04 * np.sin(x * 11 + 2 * j)
            + 0.033 * np.sin(x * 26 + j)
            + 0.012 * rng.normal(size=w)
        )
        sky[y > ridge] = [0.13 - 0.043 * j, 0.14 - 0.038 * j, 0.26 - 0.055 * j]
    t = np.linspace(0, 1, frames)[:, None, None]
    cx = 0.13 + 0.73 * t
    cy = (0.54 - 0.37 * t if rising else 0.17 + 0.37 * t) + rng.uniform(-0.045, 0.045)
    r = ((x - cx) * w / h) ** 2 + (y - cy) ** 2
    star = np.exp(-r / 0.0028) + 0.4 * np.exp(-r / 0.013)
    clip = sky + star[..., None] * np.array([1.5, 1.04, 0.5])
    return clip.clip(0, 1).transpose(3, 0, 1, 2)


class ChimeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 12, 65, stride=16),
            nn.ReLU(),
            nn.AvgPool1d(12),
            nn.Conv1d(12, 16, 5),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Linear(64, 2)

    def forward(self, wave):
        return self.classifier(self.encoder(wave).flatten(1))


RATE = 8000


def chime(rng, rising):
    time = np.arange(RATE * 2) / RATE
    audio = np.zeros_like(time)
    notes = np.array([293.66, 369.99, 440, 587.33, 739.99, 880]) * rng.uniform(0.96, 1.04)
    for i, freq in enumerate(notes if rising else notes[::-1]):
        t = np.maximum(time - i * 0.29 - 0.05, 0)
        envelope = np.minimum(1, t * 110) * np.exp(-5 * t)
        for partial, amount in [(1, 0.58), (2, 0.18), (3.01, 0.07)]:
            audio += amount * envelope * np.sin(2 * np.pi * partial * freq * t)
    return audio[None, :]


def train(kind):
    torch.manual_seed(12)
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    if kind == "points":
        net = FurnitureNet()

        def sample(i, full=False):
            return furniture(rng, i % 2, 9500 if full else 384)

        classes = ["Stool", "Chair"]
    elif kind == "video":
        net = MotionNet()

        def sample(i, full=False):
            return meteor(rng, i % 2, 90, 150, 24) if full else meteor(rng, i % 2)

        classes = ["Descending", "Ascending"]
    elif kind == "audio":
        net = ChimeNet()

        def sample(i, full=False):
            return chime(rng, i % 2)

        classes = ["Falling scale", "Rising scale"]
    else:
        raise ValueError("Choose points, video or audio")
    x = torch.tensor(np.stack([sample(i) for i in range(80)]), dtype=torch.float32)
    y = torch.arange(len(x)) % 2
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(90):
        ids = torch.randperm(72)[:10]
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
        loss.backward()
        opt.step()
    net.eval()
    example = torch.tensor(sample(81, True)[None], dtype=torch.float32)
    m = MolaModel(net)
    options = {"include_input": True, "target": 1}
    if kind == "points":
        result = m.explain_points(example, voxel_size=0.24, **options)
    elif kind == "video":
        result = m.explain_video(example, fps=12, **options)
    else:
        result = m.explain_audio(example, sample_rate=RATE, window=800, **options)
    result.details.update(label=classes[1], data="Synthetic")
    return [result, m.graph(example), m.architecture(), m.weights(bins=24)]


if __name__ == "__main__":
    for kind in ("points", "video", "audio"):
        reports = train(kind)
        Path(kind + ".html").write_text(html(*reports), encoding="utf-8")
        reports[0].export(kind + ".json")

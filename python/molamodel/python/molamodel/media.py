"""Measure score changes once per spatial or temporal group."""

import math

import numpy as np

from .groups import voxels
from .report import Report
from .vision import evaluation, resolve_target, scores


def _check(x, ndim):
    import torch

    if (
        not torch.is_tensor(x)
        or x.ndim != ndim
        or len(x) != 1
        or not x.is_floating_point()
        or not x.numel()
    ):
        raise ValueError(f"Expected one nonempty floating tensor with {ndim} dimensions including batch")
    if not torch.isfinite(x).all():
        raise ValueError("Inputs must be finite")


def _measure(
    model, x, ids, n, title, details, *, baseline=0, target=None, batch_size=4, max_evaluations=256
):
    import torch

    if not 0 < n <= max_evaluations or batch_size < 1:
        raise ValueError(f"Use positive batch_size and at most {max_evaluations} groups (received {n})")
    base = torch.as_tensor(baseline, device=x.device, dtype=x.dtype).expand_as(x)
    if not torch.isfinite(base).all():
        raise ValueError("The replacement baseline must be finite")
    results = []
    with evaluation(model), torch.no_grad():
        y = model(x)
        target = resolve_target(y, target)
        score = scores(y, target)[0].float()
        for start in range(0, n, batch_size):
            indices = torch.arange(start, min(start + batch_size, n), device=x.device)
            mask = indices.view(-1, *([1] * ids.ndim)) == ids
            out = scores(model(torch.where(mask, base, x)), target)
            if len(out) != len(indices):
                raise ValueError("The target must return one score per example")
            results.append(score - out.float())
        values = torch.cat(results).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Model returned nonfinite scores")
    meta = {
        "model": type(model).__name__,
        "target": getattr(target, "__name__", str(target)),
        "score": float(score),
        "baseline": float(baseline) if isinstance(baseline, (int, float)) else "provided",
        **details,
    }
    return Report(title, [], meta, values)


def points(model, x, *, voxel_size, include_input=False, **options):
    _check(x, 3)
    ids = voxels(x, voxel_size)
    counts = ids.flatten().bincount().tolist()
    report = _measure(
        model,
        x,
        ids,
        len(counts),
        "Point cloud",
        {"points": x.size(1), "voxel_size": float(voxel_size)},
        **options,
    )
    report.rows = [
        {"voxel": i, "points": counts[i], "drop": float(value)} for i, value in enumerate(report.values)
    ]
    if include_input:
        # Keep at least one point per voxel in the bounded display sample.
        xyz = x.detach()[0, :, :3]
        if len(xyz) > 20000:
            groups = ids.flatten().cpu().numpy()
            first = np.unique(groups, return_index=True)[1]
            budget = max(0, 20000 - len(first))
            keep = np.unique(np.r_[first, np.linspace(0, len(xyz) - 1, budget, dtype=int)])
            xyz = xyz[keep]
            ids = ids[keep]
        report.preview = (xyz.float().cpu().numpy().copy(), ids.flatten().cpu().numpy().copy())
    return report


def temporal(model, x, *, video, rate, size, include_input=False, **options):
    import torch

    _check(x, 5 if video else 3)
    if not math.isfinite(rate) or rate <= 0 or not isinstance(size, int) or size < 1:
        raise ValueError("Use a positive rate and a positive integer window")
    if include_input:
        if video and (x.size(1) not in (1, 3) or x.size(2) > 240):
            raise ValueError("Preview a clip of at most 240 RGB or grayscale frames")
        if not video and (not isinstance(rate, int) or rate > 192000 or x.size(2) > rate * 60):
            raise ValueError("Preview up to one minute at an integer sample rate up to 192000 Hz")
    length = x.size(2)
    ids = (torch.arange(length, device=x.device) // size).view((1, -1, 1, 1) if video else (1, -1))
    details = (
        {"frames": length, "fps": float(rate)} if video else {"samples": length, "sample_rate": int(rate)}
    )
    report = _measure(
        model, x, ids, math.ceil(length / size), "Video" if video else "Audio", details, **options
    )
    for i, value in enumerate(report.values):
        start = i * size
        end = min(length, start + size)
        report.rows.append(
            {
                "frame" if video else "window": start if video else i,
                "start_s": start / rate,
                "end_s": end / rate,
                "drop": float(value),
            }
        )
    if include_input:
        if video:
            from .maps import input_image, reduce_image

            report.preview = []
            for frame in x.detach()[0].transpose(0, 1):
                small = reduce_image(frame.float().cpu().numpy().transpose(1, 2, 0), 384)
                report.preview.append(input_image(small.transpose(2, 0, 1)))
        else:
            report.preview = x.detach()[0].float().mean(0).cpu().numpy().copy()
    return report

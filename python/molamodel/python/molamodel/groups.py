"""Input group and output selectors for dense PyTorch predictions."""

import math

from .vision import output_of


def segments(label, mask):
    """Explain one class over a fixed region. Example: m.explain(x, target=segments(2,mask))."""
    import torch

    def region(y):
        logits = y["out"] if isinstance(y, dict) and "out" in y else output_of(y)
        region = torch.as_tensor(mask, device=logits.device, dtype=torch.bool)
        if tuple(region.shape) != tuple(logits.shape[2:]) or not region.any():
            raise ValueError("Provide a nonempty mask matching the output resolution")
        return logits[:, label][:, region].mean(-1)

    return region


def detection(label, box, *, min_iou=0.5):
    """Follow a detection by class and overlap. Example: detection(2,[x1,y1,x2,y2])."""
    import torch

    def match(predictions):
        matches = []
        for pred in predictions:
            valid = pred["labels"] == label
            b = pred["boxes"][valid]
            if not len(b):
                raise ValueError("The chosen detection disappeared")
            ref = torch.as_tensor(box, device=b.device, dtype=b.dtype)
            intersection = (
                (torch.minimum(ref[2:], b[:, 2:]) - torch.maximum(ref[:2], b[:, :2])).clamp_min(0).prod(-1)
            )
            union = (ref[2:] - ref[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(-1) - intersection
            overlap = intersection / union.clamp_min(1e-8)
            best = overlap.argmax()
            if overlap[best] < min_iou:
                raise ValueError("Could not match the selected box after perturbation")
            matches.append(pred["scores"][valid][best])
        return torch.stack(matches)

    return match


def intervals(x, size, axis=-1):
    """Group time windows, frames or frequency bands. Example: intervals(video, 4, axis=2)."""
    import torch

    if not isinstance(size, int) or size < 1:
        raise ValueError("Use a positive integer interval")
    axis = axis % x.ndim
    if axis == 0:
        raise ValueError("Axis zero is the batch")
    dims = [1] * (x.ndim - 1)
    dims[axis - 1] = x.shape[axis]
    return (torch.arange(x.shape[axis], device=x.device) // size).view(dims)


def voxels(points, size):
    """Group a [1, points, features] tensor by its first three coordinates. Example: voxels(x,0.2)."""
    import torch

    if (
        points.ndim != 3
        or points.size(0) != 1
        or points.size(2) < 3
        or not math.isfinite(size)
        or size <= 0
    ):
        raise ValueError("Use one cloud of XYZ points and a positive voxel size")
    coords = torch.floor(points[0, :, :3] / size)
    return torch.unique(coords, dim=0, return_inverse=True)[1][:, None]
